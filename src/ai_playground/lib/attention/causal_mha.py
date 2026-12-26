import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Attention


class CausalSelfAttention(Attention):
    """Multi-head causal self-attention matching nanoGPT.

    Set `use_flash=False` to step through the explicit Q @ K^T / sqrt(d) -> mask -> softmax -> @ V math.
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        bias: bool = True,
        use_flash: bool = True,
    ) -> None:
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.use_flash = use_flash and hasattr(F, "scaled_dot_product_attention")

        # Q, K, V projections packed in one linear layer, plus output projection
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        if not self.use_flash:
            mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
            self.register_buffer("bias", mask)

    def crop_block_size(self, block_size: int) -> None:
        if hasattr(self, "bias"):
            self.bias = self.bias[:, :, :block_size, :block_size]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)

        if self.use_flash:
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
            y = att @ v  # (B, nh, T, hs)

        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.c_proj(y))
