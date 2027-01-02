"""Modern 2-matrix MLPs: xIELU (arXiv:2411.13010), ReLU^2, and optional Canon-D."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.canon import CanonLayer


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """Squared ReLU activation: max(0, x)^2 (Primer / modded-nanogpt)."""
    return F.relu(x).square()


def topk_sparse_relu(x: torch.Tensor, topk_frac: float = 0.06) -> torch.Tensor:
    """Cortical Sparse TopK ReLU (BDH / Active-Dendrite style): keeps only top-K positive units."""
    pos = F.relu(x)
    d = pos.size(-1)
    k = min(d, max(1, int(round(d * topk_frac))))
    vals, idx = torch.topk(pos, k=k, dim=-1)
    out = torch.zeros_like(pos)
    out.scatter_(-1, idx, vals)
    return out


class XIELU(nn.Module):
    """Expanded Integral of the Exponential Linear Unit (arXiv:2411.13010).

    Exact piecewise formula with trainable positive scalars (alpha_p, alpha_n):
        x > 0:  alpha_p * x^2 + beta * x
        x <= 0: alpha_n * (exp(x) - 1) - alpha_n * x + beta * x
    """

    def __init__(
        self,
        alpha_p_init: float = 0.8,
        alpha_n_init: float = 0.8,
        beta: float = 0.5,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.alpha_p_raw = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p_init))))
        self.alpha_n_raw = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n_init))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha_p = F.softplus(self.alpha_p_raw).to(x.dtype)
        alpha_n = F.softplus(self.alpha_n_raw).to(x.dtype)
        # Clamp each branch input safely so exp() cannot overflow for positive x in bf16/fp16
        pos_x = x.clamp_min(0.0)
        neg_x = x.clamp_max(0.0)
        pos_branch = alpha_p * (pos_x * pos_x) + self.beta * pos_x
        neg_branch = alpha_n * torch.expm1(neg_x) + (self.beta - alpha_n) * neg_x
        return torch.where(x > 0, pos_branch, neg_branch)


class ModernMLP(nn.Module):
    """2-matrix feed-forward block with xIELU or ReLU^2 and optional Canon-D."""

    def __init__(
        self,
        n_embd: int,
        hidden_dim: int | None = None,
        expansion: int = 4,
        activation: str = "xielu",
        topk_frac: float = 0.06,
        use_canon_d: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        hidden = hidden_dim if hidden_dim is not None else expansion * n_embd
        self.c_fc = nn.Linear(n_embd, hidden, bias=bias)
        self.canon_d = CanonLayer(hidden) if use_canon_d else None
        self.topk_frac = topk_frac
        if activation == "xielu":
            self.act: nn.Module | None = XIELU()
        elif activation in ("relu2", "topk"):
            self.act = None
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        self.activation_name = activation
        self.c_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        if self.canon_d is not None:
            x = self.canon_d(x)
        if self.act is not None:
            x = self.act(x)
        elif self.activation_name == "topk":
            x = topk_sparse_relu(x, self.topk_frac)
        else:
            x = relu_squared(x)
        x = self.c_proj(x)
        return self.dropout(x)


class DeepSeekMoEMLP(nn.Module):
    """Explicit DeepSeek-V3 style Fine-Grained MoE FFN with Aux-Loss-Free Bias Load Balancing.

    Architecture (exact iso-active-FLOPs when ``shared_dim + top_k * expert_dim == dense_hidden``):
      - 1 always-active ``shared_expert`` (handles common grammar/syntax, keeps Canon-D)
      - ``num_routed_experts`` fine-grained routed ``ModernMLP`` experts (top-K selected per token)
      - Sigmoid affinity routing with non-gradient bias balancing (DeepSeek-V3, Dec 2024):
          * Selection: ``top_k(sigmoid(router(x)) + router_bias)``
          * Mixing weight: normalized raw ``sigmoid(router(x))`` over selected top-K experts
          * Balance update (during ``training``): ``router_bias += bias_lr * sign(1/E - load)``
    """

    def __init__(
        self,
        n_embd: int,
        shared_dim: int = 512,
        num_routed_experts: int = 6,
        top_k: int = 2,
        expert_dim: int = 640,
        activation: str = "xielu",
        use_canon_d: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
        bias_lr: float = 1e-3,
    ) -> None:
        super().__init__()
        assert 1 <= top_k <= num_routed_experts
        self.n_embd = n_embd
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k
        self.bias_lr = bias_lr

        self.shared_expert = ModernMLP(
            n_embd=n_embd,
            hidden_dim=shared_dim,
            activation=activation,
            use_canon_d=use_canon_d,
            dropout=dropout,
            bias=bias,
        )
        # Routed experts operate on sparse token subsets so Canon-D (causal seq conv) is off
        self.experts = nn.ModuleList(
            [
                ModernMLP(
                    n_embd=n_embd,
                    hidden_dim=expert_dim,
                    activation=activation,
                    use_canon_d=False,
                    dropout=dropout,
                    bias=bias,
                )
                for _ in range(num_routed_experts)
            ]
        )
        self.router = nn.Linear(n_embd, num_routed_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(num_routed_experts, dtype=torch.float32))
        self.register_buffer(
            "last_expert_load",
            torch.full((num_routed_experts,), 1.0 / num_routed_experts, dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Always-active shared expert on full contiguous sequence (B, T, D)
        shared_out = self.shared_expert(x)

        # 2. Explicit token-level top-K sigmoid affinity routing
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        raw_scores = torch.sigmoid(self.router(x_flat).float())  # (N, E)
        sel_scores = raw_scores + self.router_bias.unsqueeze(0)
        _, topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)  # (N, K)

        # Weights come purely from raw_scores (bias affects selection ONLY, never gradient bias)
        topk_raw = torch.gather(raw_scores, dim=-1, index=topk_idx)
        topk_w = (topk_raw / topk_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)

        # 3. Auxiliary-loss-free bias update during training (DeepSeek-V3 Algorithm)
        with torch.no_grad():
            counts = torch.bincount(topk_idx.reshape(-1), minlength=self.num_routed_experts).float()
            load = counts / max(1.0, float(topk_idx.numel()))
            self.last_expert_load.copy_(load)
            if self.training:
                target = 1.0 / float(self.num_routed_experts)
                self.router_bias.add_(self.bias_lr * torch.sign(target - load))
                self.router_bias.clamp_(-2.0, 2.0)

        # 4. Sparse token dispatch per routed expert (readable & exact!)
        routed_out = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            tok_pos, slot_pos = torch.where(topk_idx == e_idx)
            if tok_pos.numel() == 0:
                continue
            e_in = x_flat.index_select(0, tok_pos)
            e_out = expert(e_in)
            w = topk_w[tok_pos, slot_pos].unsqueeze(-1)
            routed_out.index_add_(0, tok_pos, e_out * w)

        return shared_out + routed_out.view(B, T, D)
