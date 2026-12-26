import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.data import MemmapLoader
from ai_playground.lib.attention import CausalSelfAttention
from ai_playground.lib.losses import CrossEntropyLoss, compute_lm_metrics
from ai_playground.lib.mlp.gelu_mlp import gelu
from ai_playground.lib.norms import LayerNorm
from ai_playground.lib.optimizers import AdamWBuilder, ExplicitAdamW
from ai_playground.lib.tokenizers import CharTokenizer, GPT2BPETokenizer
from ai_playground.models import GPT, GPTConfig
from ai_playground.train import TrainConfig, get_lr, train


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
        self.assertEqual(tok.eot_token, 50256)
        text = "First Citizen: Before we proceed any further, hear me speak."
        self.assertEqual(tok.decode(tok.encode(text)), text)
        batch = tok.encode_batch([text, "Hello world!"])
        self.assertEqual(batch, [tok.encode(text), tok.encode("Hello world!")])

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

        # Inspectable diagnostics (and chunk invariance)
        metrics = compute_lm_metrics(logits.detach(), targets, ignore_index=-1, bytes_per_token=4.0)
        metrics_chunked = compute_lm_metrics(
            logits.detach(), targets, ignore_index=-1, bytes_per_token=4.0, chunk_size=7
        )
        for key in metrics:
            self.assertAlmostEqual(metrics[key], metrics_chunked[key], places=4)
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

    def test_train_resume_from_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            out_dir = root / "run"
            data_dir.mkdir()

            rng = np.random.default_rng(0)
            vocab_size = 32
            block_size = 16
            rng.integers(0, vocab_size, size=512, dtype=np.uint16).tofile(data_dir / "train.bin")
            rng.integers(0, vocab_size, size=256, dtype=np.uint16).tofile(data_dir / "val.bin")

            model_cfg = GPTConfig(
                vocab_size=vocab_size,
                block_size=block_size,
                n_layer=2,
                n_head=2,
                n_embd=32,
                dropout=0.0,
                bias=False,
            )
            loader = MemmapLoader(data_dir=data_dir, block_size=block_size, batch_size=4, device="cpu")
            opt_builder = AdamWBuilder(learning_rate=1e-3, weight_decay=0.1, verbose=False)

            cfg_part1 = TrainConfig(
                out_dir=str(out_dir),
                dataset="synthetic",
                eval_interval=2,
                eval_iters=2,
                log_interval=2,
                always_save_checkpoint=True,
                batch_size=4,
                block_size=block_size,
                learning_rate=1e-3,
                max_iters=4,
                warmup_iters=1,
                lr_decay_iters=8,
                min_lr=1e-4,
                seed=123,
                device="cpu",
                dtype="float32",
                compile=False,
            )
            summary1 = train(GPT(model_cfg, verbose=False), loader, opt_builder, cfg_part1)
            ckpt_path = out_dir / "ckpt.pt"
            metrics_path = out_dir / "metrics.jsonl"
            self.assertTrue(ckpt_path.exists())
            self.assertEqual(summary1["max_iters"], 4)

            ckpt1 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt1["iter_num"], 4)
            self.assertIn("best_iter", ckpt1)
            self.assertTrue(ckpt1["optimizer"]["state"])
            for state in ckpt1["optimizer"]["state"].values():
                self.assertEqual(state["step"], 4)

            lines_part1 = metrics_path.read_text(encoding="utf-8").splitlines()
            iters_part1 = [json.loads(line)["iter"] for line in lines_part1]
            self.assertEqual(iters_part1, [0, 2, 4])

            # Guard against resuming with max_iters <= checkpoint iter_num
            cfg_invalid = TrainConfig(
                out_dir=str(out_dir),
                dataset="synthetic",
                eval_interval=2,
                eval_iters=2,
                log_interval=2,
                always_save_checkpoint=True,
                batch_size=4,
                block_size=block_size,
                max_iters=4,
                warmup_iters=1,
                lr_decay_iters=8,
                device="cpu",
                dtype="float32",
                compile=False,
                resume_from=str(ckpt_path),
            )
            with self.assertRaises(ValueError):
                train(GPT(model_cfg, verbose=False), loader, opt_builder, cfg_invalid)

            # Resume from iter 4 up to iter 8 (also verify _orig_mod. prefix stripping)
            prefixed_ckpt_path = root / "ckpt_compiled.pt"
            prefixed_ckpt = dict(ckpt1)
            prefixed_ckpt["model"] = {f"_orig_mod.{k}": v for k, v in ckpt1["model"].items()}
            torch.save(prefixed_ckpt, prefixed_ckpt_path)

            cfg_part2 = TrainConfig(
                out_dir=str(out_dir),
                dataset="synthetic",
                eval_interval=2,
                eval_iters=2,
                log_interval=2,
                always_save_checkpoint=True,
                batch_size=4,
                block_size=block_size,
                learning_rate=1e-3,
                max_iters=8,
                warmup_iters=1,
                lr_decay_iters=8,
                min_lr=1e-4,
                seed=123,
                device="cpu",
                dtype="float32",
                compile=False,
                resume_from=str(prefixed_ckpt_path),
            )
            summary2 = train(GPT(model_cfg, verbose=False), loader, opt_builder, cfg_part2)
            self.assertEqual(summary2["max_iters"], 8)
            self.assertLessEqual(summary2["best_val_loss"], summary1["best_val_loss"])

            ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt2["iter_num"], 8)
            self.assertEqual(ckpt2["best_iter"], summary2["best_iter"])
            self.assertTrue(ckpt2["optimizer"]["state"])
            for state in ckpt2["optimizer"]["state"].values():
                self.assertEqual(state["step"], 8)

            lines_part2 = metrics_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines_part2[: len(lines_part1)], lines_part1)
            iters_part2 = [json.loads(line)["iter"] for line in lines_part2]
            self.assertEqual(iters_part2, [0, 2, 4, 6, 8])

    def test_periodic_snapshot_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            out_dir = root / "run"
            data_dir.mkdir()

            vocab_size = 32
            block_size = 16
            pattern = np.tile(np.arange(vocab_size, dtype=np.uint16), 32)
            pattern.tofile(data_dir / "train.bin")
            pattern[:256].tofile(data_dir / "val.bin")

            model_cfg = GPTConfig(
                vocab_size=vocab_size,
                block_size=block_size,
                n_layer=2,
                n_head=2,
                n_embd=32,
                dropout=0.0,
                bias=False,
            )
            loader = MemmapLoader(data_dir=data_dir, block_size=block_size, batch_size=4, device="cpu")
            opt_builder = AdamWBuilder(learning_rate=1e-3, weight_decay=0.1, verbose=False)

            cfg = TrainConfig(
                out_dir=str(out_dir),
                dataset="synthetic",
                eval_interval=2,
                eval_iters=2,
                log_interval=2,
                always_save_checkpoint=False,
                save_interval=2,
                batch_size=4,
                block_size=block_size,
                learning_rate=1e-3,
                max_iters=4,
                warmup_iters=1,
                lr_decay_iters=4,
                min_lr=1e-4,
                seed=42,
                device="cpu",
                dtype="float32",
                compile=False,
            )
            train(GPT(model_cfg, verbose=False), loader, opt_builder, cfg)
            self.assertTrue((out_dir / "ckpt.pt").exists())
            self.assertTrue((out_dir / "ckpt_000002.pt").exists())
            self.assertTrue((out_dir / "ckpt_000004.pt").exists())
            snap2 = torch.load(out_dir / "ckpt_000002.pt", map_location="cpu", weights_only=False)
            self.assertEqual(snap2["iter_num"], 2)
            self.assertIn("val_loss", snap2)


if __name__ == "__main__":
    unittest.main()
