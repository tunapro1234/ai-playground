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
