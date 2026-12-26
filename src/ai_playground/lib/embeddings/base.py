from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class Embedding(nn.Module, ABC):
    """Interface for input token (+ optional position) embeddings."""

    @abstractmethod
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        ...

    @property
    def token_embedding_weight(self) -> nn.Parameter | None:
        return None

    def non_tied_param_count(self) -> int:
        """Number of position/extra embedding params excluded from GPT non-embedding count."""
        return 0
