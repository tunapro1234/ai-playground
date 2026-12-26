from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class Attention(Protocol):
    """Soft protocol for attention / sequence-mixing layers."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...
