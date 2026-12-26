from __future__ import annotations

import pickle
from pathlib import Path

from .base import Tokenizer


class CharTokenizer(Tokenizer):
    """Character-level tokenizer matching nanoGPT's shakespeare_char setup."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str | Path) -> None:
        meta = {
            "tokenizer": "char",
            "vocab_size": self.vocab_size,
            "itos": self.itos,
            "stoi": self.stoi,
        }
        with open(path, "wb") as f:
            pickle.dump(meta, f)

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        with open(path, "rb") as f:
            meta = pickle.load(f)
        itos: dict[int, str] = meta["itos"]
        chars = [itos[i] for i in range(len(itos))]
        return cls(chars)
