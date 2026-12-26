from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class LossFn(nn.Module, ABC):
    """Interface for language modeling loss functions."""

    @abstractmethod
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ...
