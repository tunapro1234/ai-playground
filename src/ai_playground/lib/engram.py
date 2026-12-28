"""Engram Conditional Memory (DeepSeek-AI & Peking Univ., Jan 2026, arXiv:2601.07372).

Provides O(1) hashed N-gram lookup memory gated by the current Transformer hidden state:
    1. Computes causal bigram (t-1, t) and trigram (t-2, t-1, t) token hashes across
       multiple independent hash heads (`num_heads` tables of `num_slots` entries).
    2. Retrieves and concatenates compact N-gram memory vectors `e_t`.
    3. Projects `e_t` to key `k` and value `v` in model dimension `d`, then computes
       a context-aware scalar gate:
           g_t = sigmoid( (RMSNorm(h_t) . RMSNorm(k_t)) / sqrt(d) + gate_bias )
    4. Returns residual memory delta `g_t * v_t` (optionally smoothed with a causal conv).

Near-zero extra FLOPs (pure table lookup + small projection), offloading static local
phrase/entity memorization from MLP layers.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ai_playground.lib.norms import RMSNorm

# Distinct odd prime-like hash multipliers for independent multi-head N-gram hashing.
_HASH_PRIMES = (
    (1_000_003, 1_000_033, 1_000_037),
    (1_000_039, 1_000_081, 1_000_099),
    (1_000_117, 1_000_121, 1_000_133),
    (1_000_151, 1_000_159, 1_000_171),
)


class EngramMemoryLayer(nn.Module):
    """Explicit O(1) multi-head hashed bigram/trigram lookup memory with context gating."""

    def __init__(
        self,
        n_embd: int,
        num_slots: int = 16384,
        engram_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if engram_dim % num_heads != 0:
            raise ValueError(f"engram_dim ({engram_dim}) must be divisible by num_heads ({num_heads})")
        if num_heads > len(_HASH_PRIMES):
            raise ValueError(f"num_heads ({num_heads}) exceeds supported prime bank ({len(_HASH_PRIMES)})")

        self.n_embd = n_embd
        self.num_slots = num_slots
        self.engram_dim = engram_dim
        self.num_heads = num_heads
        self.head_dim = engram_dim // num_heads

        # First half of heads hash bigrams (t-1, t); second half hash trigrams (t-2, t-1, t).
        self.tables = nn.ModuleList(
            [nn.Embedding(num_slots, self.head_dim) for _ in range(num_heads)]
        )
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        self.k_proj = nn.Linear(engram_dim, n_embd, bias=False)
        self.v_proj = nn.Linear(engram_dim, n_embd, bias=False)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.v_proj.weight)  # Zero-init value projection -> exact identity at step 0

        self.h_norm = RMSNorm(n_embd, elementwise_affine=False, use_fused=False)
        self.k_norm = RMSNorm(n_embd, elementwise_affine=False, use_fused=False)
        self.gate_bias = nn.Parameter(torch.tensor(0.0))

    def _compute_ngram_hashes(self, idx: torch.Tensor) -> list[torch.Tensor]:
        """Compute strictly causal bigram and trigram hash indices in [0, num_slots)."""
        b, t = idx.shape
        x0 = idx.to(torch.int64)
        zero1 = torch.zeros((b, 1), dtype=torch.int64, device=idx.device)
        x1 = torch.cat([zero1, x0[:, :-1]], dim=1) if t > 1 else zero1.expand(b, t)
        x2 = torch.cat([zero1, x1[:, :-1]], dim=1) if t > 1 else zero1.expand(b, t)

        half = max(1, self.num_heads // 2)
        hashes: list[torch.Tensor] = []
        for h_idx in range(self.num_heads):
            p0, p1, p2 = _HASH_PRIMES[h_idx]
            if h_idx < half:
                h_val = (x0 * p0) ^ (x1 * p1)
            else:
                h_val = (x0 * p0) ^ (x1 * p1) ^ (x2 * p2)
            hashes.append(torch.remainder(h_val, self.num_slots))
        return hashes

    def forward(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Retrieve context-gated N-gram memory delta for hidden state `h` and tokens `idx`."""
        hashes = self._compute_ngram_hashes(idx)
        retrieved = torch.cat([tbl(h_ids) for tbl, h_ids in zip(self.tables, hashes)], dim=-1)
        retrieved = retrieved.to(h.dtype)

        k = self.k_norm(self.k_proj(retrieved))
        v = self.v_proj(retrieved)
        q = self.h_norm(h)
        gate_logits = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.n_embd) + self.gate_bias
        gate = torch.sigmoid(gate_logits.float()).to(h.dtype)
        return gate * v
