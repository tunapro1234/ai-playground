from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class LossFn(Protocol):
    """Soft protocol for language modeling loss functions."""

    def __call__(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor: ...
