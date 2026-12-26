from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class Norm(Protocol):
    """Soft protocol for normalization layers (matches nn.LayerNorm, nn.RMSNorm, custom norms)."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...
