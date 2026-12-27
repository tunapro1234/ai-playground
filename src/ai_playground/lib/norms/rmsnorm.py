from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Explicit Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Formula (computed in float32 for numerical stability under bf16/fp16 autocast):
        y = x / sqrt(mean(x^2) + eps) * weight
    """

    def __init__(
        self,
        ndim: int,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
        use_fused: bool = False,
    ) -> None:
        super().__init__()
        self.ndim = ndim
        self.eps = eps
        self.use_fused = use_fused and hasattr(F, "rms_norm")
        self.weight = nn.Parameter(torch.ones(ndim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused:
            return F.rms_norm(x, (self.ndim,), self.weight, self.eps)
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_f * inv_rms).to(x.dtype)
        return out * self.weight if self.weight is not None else out
