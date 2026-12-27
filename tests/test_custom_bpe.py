import tempfile
import unittest
from pathlib import Path

from ai_playground.data import _save_meta, load_tokenizer_from_meta
from ai_playground.lib.tokenizers import CustomBPETokenizer


class CustomBPETokenizerTest(unittest.TestCase):
    def _sample_corpus(self) -> list[str]:
        return [
            "The history of artificial intelligence began in the 1950s. " * 20,
            "In the beginning of the year 2026, researchers found that of the models tested, " * 20,
            "Hello world!\n\nLine 2 with   multiple spaces, numbers 12345, foo_bar, "
            "contractions: don't, it's, we're.\nUnicode: café, naïve, İstanbul, ğüşöçı, 🚀, 2+2=4.",
        ] * 15

    def test_bpe_and_superbpe_fast_matches_explicit_and_roundtrips(self) -> None:
        corpus = self._sample_corpus()
        probe = (
            "Hello world!\n\nLine 2 with   multiple spaces, 98765, foo_bar, don't stop.\n"
            "In the beginning of the history of artificial intelligence: café, İstanbul, ğüşöçı, 🚀!"
        )

        for mode in ("bpe", "superbpe"):
            tok_fast = CustomBPETokenizer.train(
                corpus,
                vocab_size=384,
                mode=mode,
                stage1_vocab_size=320 if mode == "superbpe" else None,
                name=f"test_{mode}",
            )
            self.assertEqual(tok_fast.vocab_size, 384)
            self.assertEqual(tok_fast.eot_token, 383)

            tok_explicit = CustomBPETokenizer(
                vocab=tok_fast.vocab,
                merges=tok_fast.merges,
                mode=mode,
                stage1_vocab_size=tok_fast.stage1_vocab_size,
                use_fast=False,
                name=tok_fast.name,
            )

            ids_fast = tok_fast.encode(probe)
            ids_exp = tok_explicit.encode(probe)
            self.assertEqual(ids_fast, ids_exp, f"Fast vs explicit mismatch for {mode}")

            # Batch encode parity
            batch_fast = tok_fast.encode_batch([probe, "of the models", ""])
            batch_exp = tok_explicit.encode_batch([probe, "of the models", ""])
            self.assertEqual(batch_fast, batch_exp)

            # Lossless round-trip decode (including EOT)
            self.assertEqual(tok_fast.decode(ids_fast), probe)
            self.assertEqual(tok_explicit.decode(ids_exp), probe)
            with_eot = ids_fast[:5] + [tok_fast.eot_token] + ids_fast[5:10]
            self.assertEqual(tok_fast.decode(with_eot), tok_explicit.decode(with_eot))
            self.assertIn("<|endoftext|>", tok_fast.decode(with_eot))

            if mode == "superbpe":
                superwords = tok_fast.inspect_superwords(10)
                self.assertGreater(len(superwords), 0)

    def test_save_load_and_meta_roundtrip(self) -> None:
        corpus = self._sample_corpus()
        tok = CustomBPETokenizer.train(
            corpus, vocab_size=352, mode="superbpe", stage1_vocab_size=300, name="roundtrip_test"
        )
        probe = "In the beginning of the year 2026, café 123!"
        expected = tok.encode(probe)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            json_path = tok.save(root / "tok.json")
            reloaded = CustomBPETokenizer.load(json_path)
            self.assertEqual(reloaded.encode(probe), expected)
            self.assertEqual(reloaded.mode, "superbpe")
            self.assertEqual(reloaded.stage1_vocab_size, 300)

            meta_path = root / "ds" / "meta.pkl"
            meta_path.parent.mkdir()
            _save_meta(meta_path, tok, bytes_per_token=4.2, train_tokens=1000, val_tokens=100)
            from_meta = load_tokenizer_from_meta(meta_path)
            self.assertIsInstance(from_meta, CustomBPETokenizer)
            self.assertEqual(from_meta.encode(probe), expected)


if __name__ == "__main__":
    unittest.main()
