import math

import torch
import torch.nn as nn


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact Gaussian Error Linear Unit: 0.5 * x * (1 + erf(x / sqrt(2)))."""
    return 0.5 * x * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))


class GELUMLP(nn.Module):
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
        self.c_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)
