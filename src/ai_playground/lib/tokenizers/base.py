from typing import Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    """Soft encoder/decoder protocol: any object with vocab_size, encode, decode works."""

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...
