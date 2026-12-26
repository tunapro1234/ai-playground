from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class MLP(nn.Module, ABC):
    """Interface for feed-forward / channel-mixing layers."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...
