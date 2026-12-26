from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn


@runtime_checkable
class OptimizerBuilder(Protocol):
    """Soft protocol for building an optimizer from a model."""

    def build(self, model: nn.Module, device_type: str) -> torch.optim.Optimizer: ...
