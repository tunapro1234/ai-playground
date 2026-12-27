from __future__ import annotations

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Pure token embedding without learned positional embeddings (paired with RoPE)."""

    def __init__(self, vocab_size: int, n_embd: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.drop = nn.Dropout(dropout)

    @property
    def token_embedding_weight(self) -> torch.Tensor:
        return self.wte.weight

    def non_tied_param_count(self) -> int:
        return 0

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.drop(self.wte(idx))


class RotaryEmbedding(nn.Module):
    """Explicit Rotary Position Embedding (Su et al., 2021) cache for `(cos, sin)`."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (T, head_dim // 2)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.size(2):
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, :].to(dtype),
            self.sin_cached[:, :, :seq_len, :].to(dtype),
        )


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embeddings to `x` of shape `(B, nh, T, head_dim)`."""
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
