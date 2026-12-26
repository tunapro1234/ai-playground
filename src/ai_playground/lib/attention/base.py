from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Attention(nn.Module, ABC):
    """Interface for attention / sequence-mixing layers."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...
