import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ai_playground.data import MemmapLoader
from ai_playground.lib.attention import (
    ModernCausalSelfAttention,
    GatedDeltaNetAttention,
    gated_deltanet_chunkwise,
    gated_deltanet_recurrent_explicit,
)
from ai_playground.lib.canon import CanonLayer
from ai_playground.lib.embeddings import RotaryEmbedding
from ai_playground.lib.engram import EngramMemoryLayer
from ai_playground.lib.losses import CrossEntropyLoss, FusedLinearCrossEntropyLoss
from ai_playground.lib.mhc import MHCSublayerMixer, sinkhorn_knopp
from ai_playground.lib.mlp import ModernMLP, XIELU, relu_squared
from ai_playground.lib.norms import RMSNorm
from ai_playground.lib.optimizers import NorMuonAdamWBuilder, orthogonalize_matrix
from ai_playground.models import ModernGPT, ModernGPTConfig
from ai_playground.train import TrainConfig, get_lr, train


class ModernGPTTest(unittest.TestCase):
    def test_rmsnorm_explicit_matches_fused(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 12, 64)
        rn_exp = RMSNorm(64, eps=1e-6, use_fused=False)
        rn_fus = RMSNorm(64, eps=1e-6, use_fused=True)
        rn_fus.load_state_dict(rn_exp.state_dict())
        self.assertTrue(torch.allclose(rn_exp(x), rn_fus(x), atol=1e-5))

    def test_canon_layer_shifted_matches_conv1d(self) -> None:
        torch.manual_seed(1)
        x1 = torch.randn(2, 16, 32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        c_shift = CanonLayer(32, kernel_size=4, residual=True, use_conv1d=False)
        c_conv = CanonLayer(32, kernel_size=4, residual=True, use_conv1d=True)
        c_conv.load_state_dict(c_shift.state_dict())

        y1 = c_shift(x1)
        y2 = c_conv(x2)
        self.assertTrue(torch.allclose(y1, y2, atol=1e-5))
        grad_out = torch.randn_like(y1)
        y1.backward(grad_out)
        y2.backward(grad_out)
        self.assertTrue(torch.allclose(x1.grad, x2.grad, atol=1e-5))
        self.assertTrue(torch.allclose(c_shift.weight.grad, c_conv.weight.grad, atol=1e-4))

        # Verify strict causality: modifying future token t=10 must not affect outputs at t < 10
        x_a = x1.detach()
        x_b = x_a.clone()
        x_b[:, 10:, :] += 5.0
        self.assertTrue(torch.allclose(c_shift(x_a)[:, :10, :], c_shift(x_b)[:, :10, :], atol=1e-6))

    def test_modern_attention_flash_matches_explicit(self) -> None:
        torch.manual_seed(2)
        x = torch.randn(2, 16, 64)
        rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
        cos, sin = rope(16, x.dtype)
        v1 = torch.randn(2, 4, 16, 16)

        a_flash = ModernCausalSelfAttention(
            64, 4, block_size=32, use_flash=True, is_first_layer=False
        )
        a_exp = ModernCausalSelfAttention(
            64, 4, block_size=32, use_flash=False, is_first_layer=False
        )
        a_exp.load_state_dict(a_flash.state_dict())
        a_flash.eval()
        a_exp.eval()

        y_f, v_f = a_flash(x, cos, sin, v1=v1)
        y_e, v_e = a_exp(x, cos, sin, v1=v1)
        self.assertTrue(torch.allclose(v_f, v_e, atol=1e-5))
        self.assertTrue(torch.allclose(y_f, y_e, atol=1e-5))

    def test_xielu_and_relu2_gradients_finite(self) -> None:
        torch.manual_seed(3)
        x = torch.linspace(-40.0, 20.0, 64, requires_grad=True)
        act = XIELU()
        y = act(x)
        y.sum().backward()
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(act.alpha_p_raw.grad).all())
        self.assertTrue(torch.isfinite(act.alpha_n_raw.grad).all())

        mlp = ModernMLP(32, hidden_dim=96, activation="relu2", use_canon_d=True)
        out = mlp(torch.randn(2, 8, 32))
        self.assertEqual(out.shape, (2, 8, 32))
        self.assertTrue(torch.allclose(relu_squared(torch.tensor([-2.0, 3.0])), torch.tensor([0.0, 9.0])))

    def test_fused_linear_ce_matches_explicit_cpu_and_cuda(self) -> None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for dev in devices:
            for z_w in (0.0, 1e-4):
                torch.manual_seed(4)
                h1 = torch.randn(2, 20, 32, device=dev, requires_grad=True)
                w1 = torch.randn(97, 32, device=dev, requires_grad=True)
                targets = torch.randint(0, 97, (2, 20), device=dev)
                targets[0, -1] = -1
                targets[1, 0] = -1

                h2 = h1.detach().clone().requires_grad_(True)
                w2 = w1.detach().clone().requires_grad_(True)

                ce_ref = CrossEntropyLoss(ignore_index=-1, z_loss_weight=z_w, use_fused=False)
                loss_ref = ce_ref(F.linear(h1, w1), targets)
                loss_ref.backward()

                fused_ce = FusedLinearCrossEntropyLoss(
                    ignore_index=-1, z_loss_weight=z_w, chunk_size=13, use_fused=(dev == "cuda")
                )
                loss_fused = fused_ce(h2, w2, targets)
                loss_fused.backward()

                self.assertTrue(torch.allclose(loss_ref, loss_fused, atol=1e-4), f"{dev}, z={z_w}")
                self.assertTrue(torch.allclose(h1.grad, h2.grad, atol=1e-4), f"{dev}, z={z_w} dh")
                self.assertTrue(torch.allclose(w1.grad, w2.grad, atol=1e-4), f"{dev}, z={z_w} dW")

        # Verify large-vocab float16 autocast does NOT underflow softmax gradients
        if torch.cuda.is_available():
            torch.manual_seed(42)
            h1 = torch.randn(16, 128, 64, device="cuda", requires_grad=True)
            w1 = torch.randn(50304, 64, device="cuda", requires_grad=True)
            targets = torch.randint(0, 50304, (16, 128), device="cuda")
            h2 = h1.detach().clone().requires_grad_(True)
            w2 = w1.detach().clone().requires_grad_(True)

            ce_ref = CrossEntropyLoss(ignore_index=-1, z_loss_weight=1e-4, use_fused=False)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss_ref = ce_ref(F.linear(h1, w1), targets)
            loss_ref.backward()

            fused_ce = FusedLinearCrossEntropyLoss(
                ignore_index=-1, z_loss_weight=1e-4, chunk_size=512, use_fused=True
            )
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss_fused = fused_ce(h2, w2, targets)
            loss_fused.backward()

            self.assertTrue(torch.allclose(loss_ref, loss_fused, atol=1e-2))
            self.assertTrue(torch.allclose(h1.grad, h2.grad, atol=2e-2))
            self.assertTrue(torch.allclose(w1.grad, w2.grad, atol=2e-2))

    def test_polar_express_and_normuon_builder(self) -> None:
        torch.manual_seed(5)
        g = torch.randn(64, 64)
        orth_pe = orthogonalize_matrix(g, method="polar_express", steps=5)
        orth_ns = orthogonalize_matrix(g, method="ns5", steps=5)
        sv_pe = torch.linalg.svdvals(orth_pe.float())
        sv_ns = torch.linalg.svdvals(orth_ns.float())
        # Polar Express singular values should be tightly clustered near 1.0
        self.assertGreater(sv_pe.min().item(), 0.70)
        self.assertLess(sv_pe.max().item(), 1.25)
        self.assertGreater(sv_ns.min().item(), 0.50)
        self.assertLess(sv_ns.max().item(), 1.35)

        cfg = ModernGPTConfig(
            vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, mlp_hidden=96
        )
        model = ModernGPT(cfg, verbose=False)
        opt = NorMuonAdamWBuilder(verbose=False).build(model, "cpu")
        # Canon weights must NOT be routed into Muon group
        muon_ids = {id(p) for p in opt.param_groups[0]["params"]}
        for name, p in model.named_parameters():
            if "canon" in name or "embedding" in name or "lm_head" in name or p.ndim < 2:
                self.assertNotIn(id(p), muon_ids, f"{name} should not be in Muon group")

    def test_wsd_schedule(self) -> None:
        cfg = TrainConfig(
            learning_rate=2e-3,
            min_lr=1e-4,
            warmup_iters=100,
            lr_decay_iters=1000,
            lr_schedule="wsd",
            wsd_decay_frac=0.2,
        )
        self.assertAlmostEqual(get_lr(100, cfg), 2e-3)
        self.assertAlmostEqual(get_lr(500, cfg), 2e-3)
        self.assertAlmostEqual(get_lr(820, cfg), 2e-3)
        self.assertLess(get_lr(910, cfg), 2e-3)
        self.assertAlmostEqual(get_lr(1000, cfg), 1e-4)

    def test_modern_gpt_iso_params_and_end_to_end_training(self) -> None:
        # Check iso-parameter parity at 51M scale
        cfg_51m = ModernGPTConfig(
            vocab_size=50304, block_size=512, n_layer=8, n_head=8, n_embd=512, mlp_hidden=1792
        )
        model_51m = ModernGPT(cfg_51m, verbose=False)
        n_params = model_51m.get_num_params(non_embedding=False)
        # Baseline GPT had 51,192,320 total params (50,930,176 non-pos-emb)
        self.assertGreater(n_params, 50_500_000)
        self.assertLess(n_params, 51_300_000)

        # End-to-end training + checkpoint + forward_loss parity on CPU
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

            cfg_small = ModernGPTConfig(
                vocab_size=vocab_size,
                block_size=block_size,
                n_layer=2,
                n_head=2,
                n_embd=32,
                mlp_hidden=96,
                use_fused_linear_ce=True,
                ce_chunk_size=16,
            )
            model = ModernGPT(cfg_small, verbose=False)
            x = torch.randint(0, vocab_size, (2, block_size))
            y = torch.randint(0, vocab_size, (2, block_size))
            _, loss_std = model(x, y, return_logits=True)
            _, loss_fused = model(x, y, return_logits=False)
            self.assertTrue(torch.allclose(loss_std, loss_fused, atol=1e-5))

            loader = MemmapLoader(data_dir=data_dir, block_size=block_size, batch_size=4, device="cpu")
            opt_builder = NorMuonAdamWBuilder(muon_lr=5e-3, adam_lr=2e-3, verbose=False)
            train_cfg = TrainConfig(
                out_dir=str(out_dir),
                dataset="synthetic",
                eval_interval=3,
                eval_iters=2,
                log_interval=3,
                always_save_checkpoint=True,
                save_interval=3,
                batch_size=4,
                block_size=block_size,
                learning_rate=5e-3,
                max_iters=6,
                lr_schedule="wsd",
                wsd_decay_frac=0.2,
                warmup_iters=1,
                lr_decay_iters=6,
                min_lr=5e-4,
                seed=7,
                device="cpu",
                dtype="float32",
                compile=False,
            )
            summary = train(model, loader, opt_builder, train_cfg)
            self.assertLess(summary["final_val_loss"], 3.4)
            self.assertTrue((out_dir / "ckpt.pt").exists())
            self.assertTrue((out_dir / "ckpt_000003.pt").exists())
            out = model.generate(x[:, :4], max_new_tokens=5, top_k=8)
            self.assertEqual(out.shape, (2, 9))

    def test_mhc_sinkhorn_doubly_stochastic_and_modern_gpt(self) -> None:
        torch.manual_seed(11)
        log_alpha = torch.randn(2, 8, 4, 4) * 2.0
        m20 = sinkhorn_knopp(log_alpha, num_iters=20)
        self.assertTrue((m20 > 0).all())
        self.assertTrue(torch.allclose(m20.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-2))
        self.assertTrue(torch.allclose(m20.sum(dim=-2), torch.ones(2, 8, 4), atol=1e-5))
        self.assertLessEqual(torch.linalg.svdvals(m20).max().item(), 1.001)
        m40 = sinkhorn_knopp(log_alpha, num_iters=40)
        self.assertTrue(torch.allclose(m40.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-3))
        self.assertLessEqual(torch.linalg.svdvals(m40).max().item(), 1.0001)

        cfg = ModernGPTConfig(
            vocab_size=64,
            block_size=16,
            n_layer=4,
            n_head=2,
            n_embd=32,
            mlp_hidden=96,
            residual_mode="mhc",
            mhc_streams=4,
            mhc_sinkhorn_iters=12,
        )
        model = ModernGPT(cfg, verbose=False)
        opt = NorMuonAdamWBuilder(verbose=False).build(model, "cpu")
        muon_ids = {id(p) for p in opt.param_groups[0]["params"]}
        for name, p in model.named_parameters():
            if "mhc_" in name:
                self.assertNotIn(id(p), muon_ids, f"{name} must not be in Muon group")

        x = torch.randint(0, 64, (2, 16))
        y = torch.randint(0, 64, (2, 16))
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (2, 16, 64))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(model.mhc_attn_mixers[0].b_res.grad).all())
        gen = model.generate(x[:, :4], max_new_tokens=4, top_k=8)
        self.assertEqual(gen.shape, (2, 8))

    def test_engram_causality_and_modern_gpt(self) -> None:
        torch.manual_seed(12)
        eng = EngramMemoryLayer(n_embd=32, num_slots=256, engram_dim=64, num_heads=4)
        h = torch.randn(2, 16, 32)
        idx_a = torch.randint(0, 64, (2, 16))
        idx_b = idx_a.clone()
        idx_b[:, 8:] = (idx_b[:, 8:] + 7) % 64

        # Zero-init v_proj => exact zero delta at step 0
        self.assertTrue(torch.allclose(eng(h, idx_a), torch.zeros_like(h)))
        with torch.no_grad():
            eng.v_proj.weight.normal_(0.0, 0.05)

        out_a = eng(h, idx_a)
        out_b = eng(h, idx_b)
        # Strict causality: changing tokens at t >= 8 must not affect t < 8
        self.assertTrue(torch.allclose(out_a[:, :8, :], out_b[:, :8, :], atol=1e-6))

        cfg = ModernGPTConfig(
            vocab_size=64,
            block_size=16,
            n_layer=4,
            n_head=2,
            n_embd=32,
            mlp_hidden=96,
            use_engram=True,
            engram_slots=256,
            engram_dim=64,
        )
        model = ModernGPT(cfg, verbose=False)
        opt = NorMuonAdamWBuilder(verbose=False).build(model, "cpu")
        muon_ids = {id(p) for p in opt.param_groups[0]["params"]}
        for name, p in model.named_parameters():
            if "engram" in name:
                self.assertNotIn(id(p), muon_ids, f"{name} must not be in Muon group")

        y = torch.randint(0, 64, (2, 16))
        logits, loss = model(idx_a, y)
        self.assertEqual(logits.shape, (2, 16, 64))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gen = model.generate(idx_a[:, :4], max_new_tokens=4, top_k=8)
        self.assertEqual(gen.shape, (2, 8))

    def test_gated_deltanet_chunkwise_matches_explicit_and_causality(self) -> None:
        torch.manual_seed(17)
        b, h, t, d = 2, 4, 45, 16  # non-multiple of chunk_size to test padding too
        q = torch.nn.functional.normalize(torch.randn(b, h, t, d), p=2, dim=-1)
        k = torch.nn.functional.normalize(torch.randn(b, h, t, d), p=2, dim=-1)
        v = torch.randn(b, h, t, d)
        alpha = torch.sigmoid(torch.randn(b, h, t) + 1.5)
        beta = torch.sigmoid(torch.randn(b, h, t) - 0.5)

        out_ref = gated_deltanet_recurrent_explicit(q, k, v, alpha, beta)
        out_chk = gated_deltanet_chunkwise(q, k, v, alpha, beta, chunk_size=16)
        self.assertTrue(torch.allclose(out_ref, out_chk, atol=1e-4, rtol=1e-4))

        # Strict causality: mutating t >= 20 must not affect t < 20
        v_mut = v.clone()
        v_mut[:, :, 20:, :] = torch.randn_like(v_mut[:, :, 20:, :])
        out_mut = gated_deltanet_chunkwise(q, k, v_mut, alpha, beta, chunk_size=16)
        self.assertTrue(torch.allclose(out_chk[:, :, :20, :], out_mut[:, :, :20, :], atol=1e-5))

    def test_p3_brain_like_modern_gpt_variants(self) -> None:
        torch.manual_seed(19)
        idx = torch.randint(0, 64, (2, 24))
        tgt = torch.randint(0, 64, (2, 24))

        # P3.1 Looped ModernGPT (prelude=1, middle=2, coda=1) + swap_loop_batch
        cfg_loop = ModernGPTConfig(
            vocab_size=64, block_size=24, n_layer=4, n_head=2, n_embd=32, mlp_hidden=64,
            loop_middle=True, loop_prelude=1, loop_coda=1, loop_eval_steps=2, loop_train_max_steps=3,
            use_fused_linear_ce=False,
        )
        m_loop = ModernGPT(cfg_loop, verbose=False)
        loss_l = m_loop.forward_loss(idx, tgt)
        self.assertTrue(torch.isfinite(loss_l))
        loss_l.backward()
        m_loop.eval()
        with torch.no_grad():
            h_norm = m_loop.forward_hidden(idx, num_loop_steps=3, swap_loop_batch=False)
            h_swap = m_loop.forward_hidden(idx, num_loop_steps=3, swap_loop_batch=True)
            self.assertGreater(float((h_norm - h_swap).abs().mean().item()), 1e-4)

        # P3.2 Hybrid Gated DeltaNet + SWA + length extrapolation beyond block_size!
        cfg_hyb = ModernGPTConfig(
            vocab_size=64, block_size=16, n_layer=4, n_head=2, n_embd=32, mlp_hidden=64,
            hybrid_deltanet=True, swa_window=8, deltanet_chunk_size=8, use_fused_linear_ce=False,
        )
        m_hyb = ModernGPT(cfg_hyb, verbose=False)
        loss_h = m_hyb.forward_loss(idx[:, :16].contiguous(), tgt[:, :16].contiguous())
        self.assertTrue(torch.isfinite(loss_h))
        loss_h.backward()
        with torch.no_grad():
            # Extrapolate to T=32 > block_size=16 cleanly!
            h_ext = m_hyb.forward_hidden(torch.randint(0, 64, (1, 32)))
            self.assertEqual(h_ext.shape, (1, 32, 32))

        # P3.3 LLM-JEPA + SIGReg aux loss
        cfg_jepa = ModernGPTConfig(
            vocab_size=64, block_size=24, n_layer=2, n_head=2, n_embd=32, mlp_hidden=64,
            jepa_weight=0.1, jepa_horizon=4, sigreg_weight=0.05, use_fused_linear_ce=False,
        )
        m_jepa = ModernGPT(cfg_jepa, verbose=False)
        loss_j = m_jepa.forward_loss(idx, tgt)
        self.assertTrue(torch.isfinite(loss_j))
        loss_j.backward()

        # P3.4 Cortical Sparse TopK MLP (6% active)
        cfg_topk = ModernGPTConfig(
            vocab_size=64, block_size=24, n_layer=2, n_head=2, n_embd=32, mlp_hidden=100,
            activation="topk", topk_frac=0.06, use_fused_linear_ce=False,
        )
        m_topk = ModernGPT(cfg_topk, verbose=False)
        loss_k = m_topk.forward_loss(idx, tgt)
        self.assertTrue(torch.isfinite(loss_k))
        loss_k.backward()


if __name__ == "__main__":
    unittest.main()
