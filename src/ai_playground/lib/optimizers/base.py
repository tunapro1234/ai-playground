from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class OptimizerBuilder(ABC):
    """Interface for building an optimizer from a model."""

    @abstractmethod
    def build(self, model: nn.Module, device_type: str) -> torch.optim.Optimizer:
        ...
