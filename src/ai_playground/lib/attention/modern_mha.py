"""Modern causal multi-head attention with 2025-2026 Tier-1 improvements.

Combines:
- RoPE (Rotary Position Embeddings) on Q and K
- Per-head QK-Norm (RMSNorm on Q and K after RoPE, Gemma 3/4 & Qwen3)
- Canon-B (optional 4-tap causal depthwise conv on QKV projection, Allen-Zhu NeurIPS 2025)
- Value Residual Learning (ResFormer, Zhou et al. 2024: mix layer-0 V into deeper layers)
- Qwen3 Gated Attention (G1, NeurIPS 2025 Best Paper, arXiv:2505.06708):
  element-wise sigmoid gate `Y' = SDPA(Q, K, V) * sigmoid(X @ W_gate)` before `c_proj`
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.canon import CanonLayer
from ai_playground.lib.embeddings.rope import apply_rotary_emb
from ai_playground.lib.norms import RMSNorm


class ModernCausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE, QK-Norm, Value Residual, Canon-B, and G1 gate."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        bias: bool = False,
        use_flash: bool = True,
        use_qk_norm: bool = True,
        use_gate: bool = True,
        use_canon_b: bool = True,
        use_value_residual: bool = True,
        is_first_layer: bool = False,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.use_flash = use_flash and hasattr(F, "scaled_dot_product_attention")
        self.use_qk_norm = use_qk_norm
        self.use_gate = use_gate
        self.use_value_residual = use_value_residual and not is_first_layer
        self.sliding_window = sliding_window

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.canon_b = CanonLayer(3 * n_embd) if use_canon_b else None

        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, use_fused=False)
            self.k_norm = RMSNorm(self.head_dim, use_fused=False)

        if self.use_value_residual:
            # Convex interpolation v = (1 - lam) * v + lam * v1; sigmoid(-2.2) ~= 0.10 at init
            self.v_res_logit = nn.Parameter(torch.tensor(-2.2))

        if use_gate:
            # Qwen3 G1 post-SDPA gate: bias=+1.0 -> sigmoid ~= 0.73 at init (open, smooth grad)
            self.c_gate = nn.Linear(n_embd, n_embd, bias=True)
            nn.init.constant_(self.c_gate.bias, 1.0)

        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        if not self.use_flash:
            mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
            self.register_buffer("bias", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.size()

        qkv = self.c_attn(x)
        if self.canon_b is not None:
            qkv = self.canon_b(qkv)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        # RoPE + QK-Norm
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Value Residual Learning (ResFormer)
        v_raw = v
        if self.use_value_residual and v1 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v1

        if self.sliding_window is not None:
            # Explicit causal sliding-window mask: allow j in [i - W + 1, i]
            idx = torch.arange(t, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            sw_mask = (diff >= 0) & (diff < self.sliding_window)
            if self.use_flash:
                y = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=sw_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            else:
                att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                att = att.masked_fill(~sw_mask.view(1, 1, t, t), float("-inf"))
                att = F.softmax(att, dim=-1)
                att = self.attn_dropout(att)
                y = att @ v
        elif self.use_flash:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.bias[:, :, :t, :t] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(b, t, c)

        # Qwen3 G1 post-SDPA sigmoid gate
        if self.use_gate:
            y = y * torch.sigmoid(self.c_gate(x))

        return self.resid_dropout(self.c_proj(y)), v_raw
