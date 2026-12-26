import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.attention import CausalSelfAttention
from ai_playground.lib.losses import CrossEntropyLoss, compute_lm_metrics
from ai_playground.lib.mlp.gelu_mlp import gelu
from ai_playground.lib.norms import LayerNorm
from ai_playground.lib.optimizers import AdamWBuilder, ExplicitAdamW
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

    def test_explicit_layernorm_matches_functional(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 8, 32)
        ln_explicit = LayerNorm(32, bias=False, use_fused=False)
        ln_fused = LayerNorm(32, bias=False, use_fused=True)
        ln_fused.load_state_dict(ln_explicit.state_dict())
        self.assertTrue(torch.allclose(ln_explicit(x), ln_fused(x), atol=1e-5))

    def test_explicit_gelu_matches_pytorch(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(4, 16)
        self.assertTrue(torch.allclose(gelu(x), F.gelu(x), atol=1e-6))

    def test_explicit_cross_entropy_and_metrics_match_pytorch(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 12, 50, requires_grad=True)
        targets = torch.randint(0, 50, (2, 12))
        targets[0, -1] = -1

        ce_explicit = CrossEntropyLoss(ignore_index=-1, use_fused=False)
        ce_fused = CrossEntropyLoss(ignore_index=-1, use_fused=True)
        loss_exp = ce_explicit(logits, targets)
        loss_fus = ce_fused(logits, targets)
        self.assertTrue(torch.allclose(loss_exp, loss_fus, atol=1e-5))

        # Label smoothing parity
        ce_ls_exp = CrossEntropyLoss(ignore_index=-1, label_smoothing=0.1, use_fused=False)
        ce_ls_fus = CrossEntropyLoss(ignore_index=-1, label_smoothing=0.1, use_fused=True)
        self.assertTrue(torch.allclose(ce_ls_exp(logits, targets), ce_ls_fus(logits, targets), atol=1e-5))

        # z-loss adds strictly positive penalty when log_Z != 0
        ce_z = CrossEntropyLoss(ignore_index=-1, z_loss_weight=1e-4, use_fused=False)
        self.assertGreater(ce_z(logits, targets).item(), loss_exp.item())

        # Inspectable diagnostics
        metrics = compute_lm_metrics(logits.detach(), targets, ignore_index=-1, bytes_per_token=4.0)
        self.assertAlmostEqual(metrics["ce_loss"], loss_fus.item(), places=5)
        self.assertAlmostEqual(metrics["ppl"], math.exp(metrics["ce_loss"]), places=4)
        self.assertAlmostEqual(metrics["bpb"], metrics["ce_loss"] / (math.log(2.0) * 4.0), places=5)
        self.assertGreaterEqual(metrics["top5_acc"], metrics["top1_acc"])
        self.assertGreater(metrics["entropy"], 0.0)

    def test_explicit_adamw_matches_pytorch_adamw(self) -> None:
        torch.manual_seed(7)
        p1 = nn.Parameter(torch.randn(16, 16))
        p2 = nn.Parameter(p1.detach().clone())
        opt_exp = ExplicitAdamW([p1], lr=1e-2, betas=(0.9, 0.99), weight_decay=0.1)
        opt_ref = torch.optim.AdamW([p2], lr=1e-2, betas=(0.9, 0.99), weight_decay=0.1)
        for _ in range(5):
            g = torch.randn_like(p1)
            p1.grad = g.clone()
            p2.grad = g.clone()
            opt_exp.step()
            opt_ref.step()
        self.assertTrue(torch.allclose(p1, p2, atol=1e-6))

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
        self.assertIs(model.lm_head.weight, model.embedding.token_embedding_weight)
        self.assertEqual(model.get_num_params(non_embedding=True), 10_646_784)
        self.assertEqual(model.get_num_params(non_embedding=False), 10_646_784 + 98_304)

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
        self.assertGreater(loss.item(), 2.5)
        self.assertLess(loss.item(), 4.5)

        opt = AdamWBuilder(learning_rate=1e-3, weight_decay=0.1, verbose=False).build(model, "cpu")
        self.assertIsInstance(opt, ExplicitAdamW)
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
