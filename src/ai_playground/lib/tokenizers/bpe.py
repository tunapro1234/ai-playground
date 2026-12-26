from __future__ import annotations

import tiktoken

from .base import Tokenizer


class GPT2BPETokenizer(Tokenizer):
    """GPT-2 BPE tokenizer via tiktoken (matching nanoGPT's openwebtext/shakespeare)."""

    def __init__(self, encoding_name: str = "gpt2") -> None:
        self.encoding_name = encoding_name
        self._enc = tiktoken.get_encoding(encoding_name)

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)
