import torch
import torch.nn as nn

from .base import MLP


class GELUMLP(MLP):
    """Standard GPT-2 feed-forward block: Linear(C -> 4C) -> GELU -> Linear(4C -> C) -> Dropout."""

    def __init__(
        self,
        n_embd: int,
        expansion: int = 4,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        hidden = expansion * n_embd
        self.c_fc = nn.Linear(n_embd, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)
