import unittest

from ai_playground.lib.tokenizers import Tokenizer


class _DummyTokenizer(Tokenizer):
    @property
    def vocab_size(self) -> int:
        return 4

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 4 for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(str(i) for i in ids)


class TokenizerInterfaceTest(unittest.TestCase):
    def test_cannot_instantiate_abc(self) -> None:
        with self.assertRaises(TypeError):
            Tokenizer()  # type: ignore[abstract]

    def test_concrete_implementation(self) -> None:
        tok = _DummyTokenizer()
        self.assertEqual(tok.vocab_size, 4)
        ids = tok.encode("ab")
        self.assertEqual(len(ids), 2)
        self.assertIsInstance(tok.decode(ids), str)


if __name__ == "__main__":
    unittest.main()
