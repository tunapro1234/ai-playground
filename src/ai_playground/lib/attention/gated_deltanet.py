"""Explicit Gated DeltaNet Linear Attention (Yang et al., ICLR 2025, arXiv:2412.06464).

Provides TWO numerically equivalent implementations (verified via ``allclose`` in unit tests):
1. ``gated_deltanet_recurrent_explicit``: Token-by-token reference implementing the exact
   gated delta-rule state recurrence:
       S_t = alpha_t * S_{t-1} (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
       o_t = S_t q_t
2. ``gated_deltanet_chunkwise``: Exact chunk-parallel WY / intra-chunk formulation with
   block-size ``chunk_size`` (default 32), reducing sequential steps by ``chunk_size``x
   while keeping the math transparent, explicit, and GPU-friendly on RTX 3060.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.canon import CanonLayer
from ai_playground.lib.norms import RMSNorm


def gated_deltanet_recurrent_explicit(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Reference token-by-token Gated DeltaNet recurrence (exact math).

    Args:
        q, k, v: ``(B, H, T, D)`` with L2-normalized ``q, k``.
        alpha: Decay gate in ``(0, 1)``, shape ``(B, H, T)``.
        beta: Write/erase rate in ``(0, 1)``, shape ``(B, H, T)``.

    Returns:
        ``out`` of shape ``(B, H, T, D)``.
    """
    b, h, t, d = q.shape
    qf, kf, vf = q.float(), k.float(), v.float()
    af, bf = alpha.float(), beta.float()

    state = torch.zeros((b, h, d, d), dtype=torch.float32, device=q.device)
    outs = []
    for step in range(t):
        kt = kf[:, :, step, :]  # (B, H, D)
        vt = vf[:, :, step, :]  # (B, H, D)
        qt = qf[:, :, step, :]  # (B, H, D)
        at = af[:, :, step].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        bt = bf[:, :, step].unsqueeze(-1)  # (B, H, 1)

        # Decay previous state
        state = state * at
        # Predict current value from decayed state: pred = S @ k_t
        pred = torch.einsum("bhij,bhj->bhi", state, kt)
        # Delta-rule error correction: S <- S + beta * (v_t - S k_t) k_t^T
        delta = bt * (vt - pred)
        state = state + torch.einsum("bhi,bhj->bhij", delta, kt)
        # Read output: o_t = S @ q_t
        ot = torch.einsum("bhij,bhj->bhi", state, qt)
        outs.append(ot)

    return torch.stack(outs, dim=2).to(q.dtype)


def gated_deltanet_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact chunkwise parallel Gated DeltaNet (Yang et al., 2024/2025).

    Uses the exact lower-triangular intra-chunk WY representation:
        For each chunk of length C:
          1. Compute cumulative log-decay ``g[i] = sum_{j<=i} log(alpha[j])``
          2. Solve strictly unit lower-triangular system ``(I + L_K) U = beta * V``
             and ``(I + L_K) W = beta * exp(g) * K`` via forward substitution / triangular solve
          3. Output combines inter-chunk decayed state ``S`` + exact intra-chunk causal matmul
          4. Update inter-chunk state ``S`` with one BLAS matmul!
    Numerically matches ``gated_deltanet_recurrent_explicit`` to ~1e-5 in float32.
    """
    b, h, t, d = q.shape
    orig_dtype = q.dtype
    pad = (chunk_size - (t % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    t_pad = q.size(2)
    n_chunks = t_pad // chunk_size

    qf = q.float().view(b, h, n_chunks, chunk_size, d)
    kf = k.float().view(b, h, n_chunks, chunk_size, d)
    vf = v.float().view(b, h, n_chunks, chunk_size, d)
    log_a = torch.log(alpha.float().clamp_min(1e-6)).view(b, h, n_chunks, chunk_size)
    bf = beta.float().view(b, h, n_chunks, chunk_size)

    # Cumulative log-decay within each chunk: g[i] = sum_{r=0..i} log(alpha_r)
    g = torch.cumsum(log_a, dim=-1)  # (B, H, NC, C)
    # Pairwise decay factor D[i, j] = exp(g[i] - g[j]) for i >= j, 0 for i < j
    tril_mask = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device))
    strict_tril = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device), diagonal=-1)

    g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(-30.0, 30.0)  # (B, H, NC, C, C)
    decay_mat = torch.where(tril_mask, torch.exp(g_diff), torch.zeros_like(g_diff))
    decay_strict = torch.where(strict_tril, torch.exp(g_diff), torch.zeros_like(g_diff))

    # Build unit lower-triangular system M = I + strict_tril(beta_i * decay[i,j] * (k_i . k_j))
    kk = torch.matmul(kf, kf.transpose(-1, -2))  # (B, H, NC, C, C)
    eye = torch.eye(chunk_size, dtype=torch.float32, device=q.device)
    m_mat = eye + (bf.unsqueeze(-1) * decay_strict * kk)  # unit lower triangular!

    # Right-hand sides for WY representation:
    #   rhs_v[i] = beta_i * v_i
    #   rhs_w[i] = beta_i * exp(g_i) * k_i
    rhs_v = bf.unsqueeze(-1) * vf  # (B, H, NC, C, D)
    rhs_w = (bf * torch.exp(g)).unsqueeze(-1) * kf  # (B, H, NC, C, D)

    # Exact batched triangular solve (unit lower triangular -> numerically rock-solid, O(C^2 D))
    u_all = torch.linalg.solve_triangular(m_mat, rhs_v, upper=False, unitriangular=True)
    w_all = torch.linalg.solve_triangular(m_mat, rhs_w, upper=False, unitriangular=True)

    # Precompute intra-chunk QK^T * decay_mat
    qk_decay = torch.matmul(qf, kf.transpose(-1, -2)) * decay_mat  # (B, H, NC, C, C)
    q_decay = qf * torch.exp(g).unsqueeze(-1)  # (B, H, NC, C, D)
    k_end_decay = kf * torch.exp((g[..., -1:] - g).clamp(-30.0, 30.0)).unsqueeze(-1)  # (B, H, NC, C, D)
    chunk_total_decay = torch.exp(g[..., -1]).unsqueeze(-1).unsqueeze(-1)  # (B, H, NC, 1, 1)

    state = torch.zeros((b, h, d, d), dtype=torch.float32, device=q.device)
    outs = []
    for ci in range(n_chunks):
        u_c = u_all[:, :, ci]  # (B, H, C, D)
        w_c = w_all[:, :, ci]  # (B, H, C, D)
        # Effective value updates accounting for incoming inter-chunk state S:
        #   v_new = u_c - w_c @ S^T
        v_eff = u_c - torch.matmul(w_c, state.transpose(-1, -2))  # (B, H, C, D)
        # Output = inter-chunk (q_decay @ S^T) + intra-chunk (qk_decay @ v_eff)
        o_c = torch.matmul(q_decay[:, :, ci], state.transpose(-1, -2)) + torch.matmul(qk_decay[:, :, ci], v_eff)
        outs.append(o_c)
        # Update inter-chunk state: S_next = exp(g_last) * S + v_eff^T @ k_end_decay
        state = chunk_total_decay[:, :, ci] * state + torch.matmul(v_eff.transpose(-1, -2), k_end_decay[:, :, ci])

    out = torch.cat(outs, dim=2)[:, :, :t, :]
    return out.to(orig_dtype)


class GatedDeltaNetAttention(nn.Module):
    """Drop-in Gated DeltaNet linear attention sublayer matching ModernCausalSelfAttention API."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        dropout: float = 0.0,
        bias: bool = False,
        use_canon_b: bool = True,
        chunk_size: int = 32,
        use_chunkwise: bool = True,
    ) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.chunk_size = chunk_size
        self.use_chunkwise = use_chunkwise

        self.c_qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.canon_b = CanonLayer(3 * n_embd) if use_canon_b else None
        # Per-head decay (alpha) & write rate (beta) gates + output gate
        self.c_ab = nn.Linear(n_embd, 2 * n_head, bias=True)
        nn.init.constant_(self.c_ab.bias[:n_head], 2.0)  # alpha ~ sigmoid(2.0) = 0.88 at init
        nn.init.constant_(self.c_ab.bias[n_head:], -1.0)  # beta ~ sigmoid(-1.0) = 0.27 at init
        self.c_gate = nn.Linear(n_embd, n_embd, bias=True)
        nn.init.constant_(self.c_gate.bias, 1.0)
        self.o_norm = RMSNorm(self.head_dim, use_fused=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        v1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.size()
        qkv = self.c_qkv(x)
        if self.canon_b is not None:
            qkv = self.canon_b(qkv)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = F.silu(q).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = F.silu(k).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = F.silu(v).view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        # L2-normalize Q and K per head (guarantees contractive delta-rule eigenvalues <= 1)
        q = F.normalize(q.float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x.dtype)

        ab = self.c_ab(x).transpose(1, 2)  # (B, 2*H, T)
        alpha = torch.sigmoid(ab[:, : self.n_head, :])
        beta = torch.sigmoid(ab[:, self.n_head :, :])

        if self.use_chunkwise:
            y = gated_deltanet_chunkwise(q, k, v, alpha, beta, chunk_size=self.chunk_size)
        else:
            y = gated_deltanet_recurrent_explicit(q, k, v, alpha, beta)

        y = self.o_norm(y).transpose(1, 2).contiguous().view(b, t, c)
        y = y * torch.sigmoid(self.c_gate(x))
        return self.resid_dropout(self.c_proj(y)), v
