"""Manifold-Constrained Hyper-Connections (mHC, DeepSeek-AI, Dec 2025, arXiv:2512.24880).

Widens the residual stream to `n_streams` parallel lanes (default 4) and constrains
the inter-stream mixing matrix `H_res` to the Birkhoff polytope of doubly-stochastic
matrices via iterative Sinkhorn-Knopp normalization:
    - Every entry of H_res is strictly positive
    - Every row sums to 1 and every column sums to 1
    - Spectral norm ||H_res||_2 <= 1, preventing depth-wise signal explosion or collapse

Sublayer update:
    h_in  = sum_k H_pre[k] * X[k]
    y     = sublayer(h_in)
    X_out = H_res @ X + H_post[:, None] * y
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.norms import RMSNorm


def sinkhorn_knopp(log_alpha: torch.Tensor, num_iters: int = 20) -> torch.Tensor:
    """Project positive matrix `exp(log_alpha)` onto the Birkhoff polytope (doubly stochastic).

    Uses log-domain Sinkhorn-Knopp iterations in float32 for numerical stability in
    BF16/FP16 training without clamping artifacts. Input/output shape: `(..., n, n)`.
    """
    log_m = log_alpha.float()
    for _ in range(num_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class MHCSublayerMixer(nn.Module):
    """Single mHC residual mixer wrapping one attention or MLP sublayer."""

    def __init__(
        self,
        n_embd: int,
        n_streams: int = 4,
        sinkhorn_iters: int = 20,
    ) -> None:
        super().__init__()
        self.n_embd = n_embd
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.norm = RMSNorm(n_embd, elementwise_affine=False, use_fused=False)
        # Dynamic projections from normalized stream summary (B, T, d)
        self.proj = nn.Linear(n_embd, 2 * n_streams + n_streams * n_streams, bias=False)
        nn.init.zeros_(self.proj.weight)

        # Small learnable gating scales (DeepSeek mHC uses ~0.01 init)
        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        # Static biases initialized near identity residual behavior:
        # H_pre ~ 1/n, H_post ~ 1.0 (via 2*sigmoid(0)), H_res ~ I_n
        init_pre = math.log(1.0 / max(n_streams - 1, 1))
        self.b_pre = nn.Parameter(torch.full((n_streams,), init_pre))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        b_res = torch.zeros(n_streams, n_streams)
        b_res.fill_diagonal_(4.0)
        self.b_res = nn.Parameter(b_res)

    def compute_mappings(
        self, streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (H_pre, H_post, H_res) from `streams` of shape `(B, T, n, d)`."""
        n = self.n_streams
        summary = self.norm(streams.mean(dim=2))  # (B, T, d)
        dyn = self.proj(summary)
        d_pre, d_post, d_res = torch.split(dyn, [n, n, n * n], dim=-1)

        h_pre = torch.sigmoid(self.alpha_pre * d_pre + self.b_pre)  # (B, T, n)
        # Normalize H_pre to unit sum for clean scale preservation into sublayer
        h_pre = h_pre / (h_pre.sum(dim=-1, keepdim=True) + 1e-6)

        h_post = 2.0 * torch.sigmoid(self.alpha_post * d_post + self.b_post)  # (B, T, n)

        log_res = self.alpha_res * d_res.view(*streams.shape[:2], n, n) + self.b_res
        h_res = sinkhorn_knopp(log_res, num_iters=self.sinkhorn_iters)  # (B, T, n, n)
        return h_pre.to(streams.dtype), h_post.to(streams.dtype), h_res.to(streams.dtype)

    def read_input(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Form sublayer input `h_in` and return `(h_in, H_post, H_res)`."""
        h_pre, h_post, h_res = self.compute_mappings(streams)
        # h_in: (B, T, d) = sum_k h_pre[..., k] * streams[..., k, :]
        h_in = torch.einsum("btn,btnd->btd", h_pre, streams)
        return h_in, h_post, h_res

    def merge_output(
        self,
        streams: torch.Tensor,
        sublayer_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Birkhoff stream mixing and write sublayer output back to all streams."""
        mixed = torch.einsum("btij,btjd->btid", h_res, streams)
        return mixed + h_post.unsqueeze(-1) * sublayer_out.unsqueeze(2)
