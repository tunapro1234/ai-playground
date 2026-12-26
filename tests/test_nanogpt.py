import math
import tempfile
import unittest
from pathlib import Path

import torch

from ai_playground.lib.attention import CausalSelfAttention
from ai_playground.lib.norms import LayerNorm
from ai_playground.lib.optimizers import AdamWBuilder
from ai_playground.lib.tokenizers import CharTokenizer, GPT2BPETokenizer
from ai_playground.models import GPT, GPTConfig
from ai_playground.train import TrainConfig, get_lr


class NanoGPTParityTest(unittest.TestCase):
    def test_char_tokenizer_roundtrip_and_save_load(self) -> None:
        text = "To be, or not to be:\nThat is the question!"
        tok = CharTokenizer.from_text(text)
        ids = tok.encode(text)
        self.assertEqual(tok.decode(ids), text)
        with tempfile.TemporaryDirectory() as td:
            meta_path = Path(td) / "meta.pkl"
            tok.save(meta_path)
            loaded = CharTokenizer.load(meta_path)
            self.assertEqual(loaded.vocab_size, tok.vocab_size)
            self.assertEqual(loaded.encode(text), ids)
            self.assertEqual(loaded.decode(ids), text)

    def test_bpe_tokenizer_roundtrip(self) -> None:
        tok = GPT2BPETokenizer("gpt2")
        self.assertEqual(tok.vocab_size, 50257)
        text = "First Citizen: Before we proceed any further, hear me speak."
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_layernorm_manual_matches_functional(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 8, 32)
        ln_fast = LayerNorm(32, bias=False, manual=False)
        ln_manual = LayerNorm(32, bias=False, manual=True)
        ln_manual.load_state_dict(ln_fast.state_dict())
        self.assertTrue(torch.allclose(ln_fast(x), ln_manual(x), atol=1e-5))

    def test_attention_manual_matches_flash(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 16, 64)
        attn_flash = CausalSelfAttention(64, 4, block_size=32, dropout=0.0, bias=False, use_flash=True)
        attn_manual = CausalSelfAttention(64, 4, block_size=32, dropout=0.0, bias=False, use_flash=False)
        attn_manual.c_attn.load_state_dict(attn_flash.c_attn.state_dict())
        attn_manual.c_proj.load_state_dict(attn_flash.c_proj.state_dict())
        attn_flash.eval()
        attn_manual.eval()
        self.assertTrue(torch.allclose(attn_flash(x), attn_manual(x), atol=1e-5))

    def test_gpt_param_count_and_weight_tying_match_nanogpt(self) -> None:
        # Exact shakespeare_char config: 6 layers, 6 heads, 384 embd, 256 ctx, 65 vocab, bias=False
        cfg = GPTConfig(
            vocab_size=65,
            block_size=256,
            n_layer=6,
            n_head=6,
            n_embd=384,
            dropout=0.2,
            bias=False,
        )
        model = GPT(cfg, verbose=False)
        # Weight tying check
        self.assertIs(model.lm_head.weight, model.embedding.token_embedding_weight)

        # Exact expected parameter count matching karpathy/nanoGPT:
        # wte (tied with lm_head): 65 * 384 = 24,960
        # wpe: 256 * 384 = 98,304 (excluded from non-embedding count)
        # per block (bias=False):
        #   ln_1: 384, c_attn: 384 * 1152 = 442,368, c_proj: 384 * 384 = 147,456
        #   ln_2: 384, c_fc: 384 * 1536 = 589,824, c_proj: 1536 * 384 = 589,824
        #   block total = 1,770,240
        # 6 blocks = 10,621,440; ln_f = 384
        # non-embedding total = 24,960 + 10,621,440 + 384 = 10,646,784
        self.assertEqual(model.get_num_params(non_embedding=True), 10_646_784)
        self.assertEqual(model.get_num_params(non_embedding=False), 10_646_784 + 98_304)

        # Residual c_proj init std check (0.02 / sqrt(2 * 6) ≈ 0.00577)
        expected_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        proj_std = model.blocks[0].mlp.c_proj.weight.std().item()
        self.assertAlmostEqual(proj_std, expected_std, delta=0.002)

    def test_gpt_forward_backward_generate_and_adamw_groups(self) -> None:
        torch.manual_seed(42)
        cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32, bias=False)
        model = GPT(cfg, verbose=False)
        x = torch.randint(0, 32, (2, 16))
        y = torch.randint(0, 32, (2, 16))

        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 32))
        self.assertIsNotNone(loss)
        # Untrained cross-entropy loss near ln(32) ≈ 3.47
        self.assertGreater(loss.item(), 2.5)
        self.assertLess(loss.item(), 4.5)

        opt = AdamWBuilder(learning_rate=1e-3, weight_decay=0.1, verbose=False).build(model, "cpu")
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.1)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)

        loss.backward()
        opt.step()

        model.eval()
        out = model.generate(x[:, :4], max_new_tokens=6, temperature=1.0, top_k=10)
        self.assertEqual(out.shape, (2, 10))

    def test_lr_schedule(self) -> None:
        cfg = TrainConfig(learning_rate=1e-3, min_lr=1e-4, warmup_iters=100, lr_decay_iters=5000)
        self.assertAlmostEqual(get_lr(0, cfg), 1e-3 * (1 / 101))
        self.assertAlmostEqual(get_lr(100, cfg), 1e-3)
        self.assertAlmostEqual(get_lr(5000, cfg), 1e-4)
        self.assertAlmostEqual(get_lr(6000, cfg), 1e-4)


if __name__ == "__main__":
    unittest.main()
