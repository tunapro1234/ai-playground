from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Norm(nn.Module, ABC):
    """Interface for normalization layers."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...
