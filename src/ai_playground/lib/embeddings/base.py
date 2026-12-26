from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn


@runtime_checkable
class Embedding(Protocol):
    """Soft protocol for input token (+ optional position) embeddings."""

    def __call__(self, idx: torch.Tensor) -> torch.Tensor: ...

    @property
    def token_embedding_weight(self) -> nn.Parameter | None: ...

    def non_tied_param_count(self) -> int: ...
