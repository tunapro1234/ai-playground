import unittest

import torch.nn as nn

from ai_playground.lib.attention import Attention, CausalSelfAttention
from ai_playground.lib.embeddings import Embedding, GPT2Embedding
from ai_playground.lib.losses import CrossEntropyLoss, LossFn
from ai_playground.lib.mlp import GELUMLP, MLP
from ai_playground.lib.norms import LayerNorm, Norm
from ai_playground.lib.optimizers import AdamWBuilder, OptimizerBuilder
from ai_playground.lib.tokenizers import CharTokenizer, Tokenizer


class _PlainTokenizer:
    """Does not inherit from Tokenizer — still satisfies the soft Protocol."""

    @property
    def vocab_size(self) -> int:
        return 4

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 4 for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(str(i) for i in ids)


class SoftProtocolInterfaceTest(unittest.TestCase):
    def test_structural_tokenizer_protocol(self) -> None:
        tok = _PlainTokenizer()
        self.assertIsInstance(tok, Tokenizer)
        self.assertIsInstance(CharTokenizer(["a", "b"]), Tokenizer)
        self.assertEqual(tok.vocab_size, 4)
        self.assertEqual(len(tok.encode("ab")), 2)

    def test_builtin_pytorch_modules_satisfy_soft_protocols(self) -> None:
        self.assertIsInstance(nn.RMSNorm(16), Norm)
        self.assertIsInstance(nn.LayerNorm(16), Norm)
        self.assertIsInstance(LayerNorm(16, bias=False), Norm)
        self.assertIsInstance(GPT2Embedding(32, 16, 16), Embedding)
        self.assertIsInstance(CausalSelfAttention(16, 2, 16), Attention)
        self.assertIsInstance(GELUMLP(16), MLP)
        self.assertIsInstance(CrossEntropyLoss(), LossFn)
        self.assertIsInstance(AdamWBuilder(), OptimizerBuilder)


if __name__ == "__main__":
    unittest.main()
