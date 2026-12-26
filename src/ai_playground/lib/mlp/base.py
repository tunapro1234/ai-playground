from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class MLP(Protocol):
    """Soft protocol for feed-forward / channel-mixing layers."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...
