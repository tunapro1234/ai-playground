import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Norm


class LayerNorm(Norm):
    """LayerNorm with optional bias (matches nanoGPT's LayerNorm)."""

    def __init__(self, ndim: int, bias: bool = True, eps: float = 1e-5, manual: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps
        self.manual = manual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.manual:
            mean = x.mean(dim=-1, keepdim=True)
            var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
            out = (x - mean) * torch.rsqrt(var + self.eps) * self.weight
            return out + self.bias if self.bias is not None else out
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)
