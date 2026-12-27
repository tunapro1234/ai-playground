"""Canon Layer: lightweight causal depthwise 1D convolution with residual skip.

Reference:
    Zeyuan Allen-Zhu, "Physics of Language Models: Part 4.1 & 4.2 — Canon Layers"
    (NeurIPS 2025, arXiv:2512.17351).

Exact causal K-tap formula:
    y[:, t, :] = (x[:, t, :] if residual else 0) + sum_{k=0}^{K-1} w[k] * x[:, t - k, :]
    (with x[:, t - k, :] = 0 when t - k < 0)

Uses a memory-minimal autograd.Function that saves only `(x, weight)` rather than K-1
padded copies of `x`, avoiding ~2 GB of redundant activation memory across 32 Canon layers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalDepthwiseConvFn(torch.autograd.Function):
    """Exact causal depthwise conv saving only `(x, weight)` for backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, residual: bool) -> torch.Tensor:
        # x: (B, T, C), weight: (K, C)
        k_size = weight.size(0)
        t = x.size(1)
        w = weight.to(x.dtype)

        out = x * (1.0 + w[0]) if residual else x * w[0]
        for k in range(1, k_size):
            if t > k:
                out[:, k:, :].addcmul_(x[:, :-k, :], w[k])

        ctx.save_for_backward(x, weight)
        ctx.residual = residual
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        residual = ctx.residual
        k_size = weight.size(0)
        t = x.size(1)
        w = weight.to(grad_out.dtype)

        grad_x = grad_out * (1.0 + w[0]) if residual else grad_out * w[0]
        grad_w = torch.zeros_like(weight, dtype=torch.float32)
        grad_w[0] = (grad_out.float() * x.float()).sum(dim=(0, 1))

        for k in range(1, k_size):
            if t > k:
                grad_x[:, :-k, :].addcmul_(grad_out[:, k:, :], w[k])
                grad_w[k] = (grad_out[:, k:, :].float() * x[:, :-k, :].float()).sum(dim=(0, 1))

        return grad_x, grad_w.to(weight.dtype), None


class CanonLayer(nn.Module):
    """4-tap causal depthwise conv with residual skip, memory-minimal autograd default.

    Set `use_conv1d=True` to execute the mathematically identical `F.conv1d` reference path.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int = 4,
        residual: bool = True,
        use_conv1d: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.residual = residual
        self.use_conv1d = use_conv1d
        # Small init so CanonLayer starts near identity when residual=True
        self.weight = nn.Parameter(torch.empty(kernel_size, dim))
        nn.init.uniform_(self.weight, -0.02, 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_conv1d:
            k_w = self.weight.flip(0).T.unsqueeze(1).to(x.dtype)  # (C, 1, K)
            x_t = x.transpose(1, 2)  # (B, C, T)
            x_pad = F.pad(x_t, (self.kernel_size - 1, 0))
            conv_out = F.conv1d(x_pad, k_w, groups=self.dim).transpose(1, 2)
            return x + conv_out if self.residual else conv_out
        return _CausalDepthwiseConvFn.apply(x, self.weight, self.residual)
