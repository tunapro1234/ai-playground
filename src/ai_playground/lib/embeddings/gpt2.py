import torch
import torch.nn as nn

from .base import Embedding


class GPT2Embedding(Embedding):
    """Learned token embedding (wte) + learned absolute position embedding (wpe) + dropout."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)

    @property
    def token_embedding_weight(self) -> nn.Parameter:
        return self.wte.weight

    def non_tied_param_count(self) -> int:
        return self.wpe.weight.numel()

    def crop_block_size(self, block_size: int) -> None:
        assert block_size <= self.block_size
        self.block_size = block_size
        self.wpe.weight = nn.Parameter(self.wpe.weight[:block_size])

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.size()
        assert t <= self.block_size, (
            f"Sequence length {t} exceeds block_size {self.block_size}"
        )
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        tok_emb = self.wte(idx)  # (B, T, C)
        pos_emb = self.wpe(pos)  # (T, C)
        return self.drop(tok_emb + pos_emb)
