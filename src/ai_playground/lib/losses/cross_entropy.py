import torch
import torch.nn.functional as F

from .base import LossFn


class CrossEntropyLoss(LossFn):
    """Standard token-level cross-entropy loss matching nanoGPT."""

    def __init__(self, ignore_index: int = -1) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=self.ignore_index,
        )
