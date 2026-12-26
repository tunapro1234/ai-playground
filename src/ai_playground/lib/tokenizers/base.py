from abc import ABC, abstractmethod


class Tokenizer(ABC):
    """Fixed encoder/decoder interface for all tokenizers."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        ...

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        ...
