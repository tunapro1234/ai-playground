"""Unit tests for PlasticGPT scaffold, spectral diagnostics, and Red-Team harness invariants."""

from __future__ import annotations

import math
import unittest

import torch

from ai_playground.eval_brain import VALID_GPT2_VOCAB, apply_suite_b_corruption
from ai_playground.lib.plasticity.metrics import (
    activation_geometry,
    auroc_score,
    effective_rank_matrix,
    fpr_at_tpr,
    participation_ratio,
    pure_ce_and_z,
)
from ai_playground.lib.plasticity.fast_memory import (
    FastMemoryConfig,
    SalienceGatedFastMemory,
)
from ai_playground.lib.plasticity.episodic_memory import (
    CorroborationBuffer,
    CorroborationConfig,
    EpisodicSlotConfig,
    HookedDeltaRuleFastMemory,
    HookedFastMemoryConfig,
    SparseEpisodicSlotMemory,
)
from ai_playground.lib.plasticity.recurrent_core import (
    EqualUpdateFlatAdapter,
    RecurrentMiddleCore,
    participation_ratio_guard_loss,
)
from ai_playground.lib.plasticity.surprise import (
    LayerConsistencySensor,
    SurpriseConfig,
    SurpriseModulator,
)
from ai_playground.lib.plasticity.unified_brain import (
    UnifiedBrainConfig,
    UnifiedContinualBrain,
)
from ai_playground.models.gpt import GPT, GPTConfig
from ai_playground.models.plastic_gpt import PlasticGPT, PlasticGPTConfig


def _tiny_gpt(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    cfg = GPTConfig(
        block_size=32,
        vocab_size=128,
        n_layer=8,
        n_head=4,
        n_embd=64,
        dropout=0.0,
        bias=False,
        tie_weights=True,
        use_flash=False,
    )
    return GPT(cfg, verbose=False)


class TestPlasticityMetrics(unittest.TestCase):
    def test_effective_rank_identity_vs_rank1(self) -> None:
        eye = torch.eye(16)
        er_eye, top1_eye, spec_eye, frob_eye = effective_rank_matrix(eye)
        self.assertAlmostEqual(er_eye, 16.0, places=4)
        self.assertAlmostEqual(top1_eye, 1.0 / 16.0, places=4)
        self.assertAlmostEqual(spec_eye, 1.0, places=4)
        self.assertAlmostEqual(frob_eye, 4.0, places=4)

        u = torch.randn(16, 1)
        v = torch.randn(1, 32)
        rank1 = u @ v
        er_r1, top1_r1, _, _ = effective_rank_matrix(rank1)
        self.assertAlmostEqual(er_r1, 1.0, places=3)
        self.assertAlmostEqual(top1_r1, 1.0, places=4)

    def test_participation_ratio_differentiable(self) -> None:
        h = torch.randn(32, 16, requires_grad=True)
        pr = participation_ratio(h)
        self.assertGreater(float(pr.item()), 1.0)
        self.assertLessEqual(float(pr.item()), 16.01)
        pr.backward()
        self.assertIsNotNone(h.grad)
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_auroc_and_fpr_exactness(self) -> None:
        self.assertAlmostEqual(auroc_score([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0, places=6)
        self.assertAlmostEqual(auroc_score([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0, places=6)
        # Tied scores -> exact 0.5
        self.assertAlmostEqual(auroc_score([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5, places=6)
        # FPR@90%TPR on perfectly separated distributions -> 0.0
        self.assertAlmostEqual(fpr_at_tpr([10.0, 9.0, 8.0, 7.0], [1.0, 2.0, 3.0, 4.0], 0.90), 0.0, places=6)

    def test_pure_ce_and_z(self) -> None:
        logits = torch.zeros(2, 5, 16)
        targets = torch.randint(0, 16, (2, 5))
        nll, ent, z2 = pure_ce_and_z(logits, targets)
        self.assertTrue(torch.allclose(nll, torch.full_like(nll, math.log(16.0)), atol=1e-5))
        self.assertTrue(torch.allclose(ent, torch.full_like(ent, math.log(16.0)), atol=1e-5))
        self.assertTrue(torch.allclose(z2, torch.full_like(z2, math.log(16.0) ** 2), atol=1e-4))


class TestPlasticGPTScaffold(unittest.TestCase):
    def test_step0_exact_identity_with_gpt(self) -> None:
        gpt = _tiny_gpt(seed=42)
        gpt.eval()
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config))
        plastic.eval()

        idx = torch.randint(0, 128, (2, 16))
        targets = torch.randint(0, 128, (2, 16))
        with torch.no_grad():
            logits_g, loss_g = gpt(idx, targets)
            logits_p, loss_p = plastic(idx, targets)
            out_diag = plastic(idx, targets, return_diagnostics=True)

        max_diff = float((logits_g - logits_p).abs().max().item())
        self.assertLess(max_diff, 1e-6)
        self.assertAlmostEqual(float(loss_g.item()), float(loss_p.item()), places=6)
        self.assertEqual(sorted(out_diag.layer_taps.keys()), [1, 2, 3, 4, 5, 6])

    def test_freeze_policy_locks_prelude_and_coda(self) -> None:
        gpt = _tiny_gpt(seed=7)
        plastic = PlasticGPT(
            gpt,
            PlasticGPTConfig(
                gpt=gpt.config,
                prelude_layers=2,
                coda_layers=2,
                freeze_prelude=True,
                freeze_coda=True,
                freeze_middle_base=True,
            ),
        )
        trainable = [n for n, p in plastic.named_parameters() if p.requires_grad]
        self.assertEqual(trainable, [])

        plastic.config.freeze_middle_base = False
        plastic.apply_freeze_policy()
        trainable_mid = [n for n, p in plastic.named_parameters() if p.requires_grad]
        self.assertTrue(all(any(f"blocks.{i}." in n for i in (2, 3, 4, 5)) for n in trainable_mid))
        self.assertGreater(len(trainable_mid), 0)

    def test_suite_b_norm_preserving_corruptions(self) -> None:
        torch.manual_seed(0)
        h = torch.randn(2, 32, 64)
        orig_norm = torch.linalg.norm(h, dim=-1)

        gen = torch.Generator(device="cpu").manual_seed(123)
        h_sph = apply_suite_b_corruption(h, "spherical", 0.35, gen)
        self.assertTrue(torch.allclose(torch.linalg.norm(h_sph, dim=-1), orig_norm, atol=1e-4))
        self.assertGreater(float((h_sph - h).abs().mean().item()), 0.05)

        h_zero = apply_suite_b_corruption(h, "rescaled_zero", 0.30, gen)
        self.assertTrue(torch.allclose(torch.linalg.norm(h_zero, dim=-1), orig_norm, atol=1e-4))
        self.assertGreater(float((h_zero == 0).float().mean().item()), 0.15)

        h_swap = apply_suite_b_corruption(h, "token_swap", 0.25, gen)
        # Norm multiset and channel mean/var across tokens are preserved exactly
        self.assertTrue(torch.allclose(h_swap.mean(dim=1), h.mean(dim=1), atol=1e-5))
        self.assertTrue(torch.allclose(h_swap.var(dim=1), h.var(dim=1), atol=1e-5))
        self.assertGreater(float((h_swap - h).abs().mean().item()), 0.05)

    def test_activation_geometry_keys(self) -> None:
        h = torch.randn(4, 32, 64)
        geom = activation_geometry(h)
        for k in ("norm_mean", "norm_std", "erank", "participation_ratio", "mean_cos", "top1_energy_ratio"):
            self.assertIn(k, geom)
            self.assertTrue(math.isfinite(geom[k]))
        self.assertEqual(VALID_GPT2_VOCAB, 50257)


class TestPiece1SurpriseAndConsistency(unittest.TestCase):
    def test_surprise_modulator_separates_learnable_from_noise_and_boring(self) -> None:
        mod = SurpriseModulator(SurpriseConfig())
        # Learnable OOD shift (Shakespeare-like)
        g_learn = mod.compute_chunk_gate(torch.full((64,), 8.5), delta_ce_oos=0.28, delta_h_oos=0.70)
        # Clean familiar text
        g_clean = mod.compute_chunk_gate(torch.full((64,), 3.7), delta_ce_oos=0.01, delta_h_oos=0.0)
        # 15% mixed noise (high dH relative to dCE)
        g_mix = mod.compute_chunk_gate(torch.full((64,), 6.2), delta_ce_oos=0.03, delta_h_oos=0.30)
        # 100% uniform noise (above uniform floor + fake LP via huge dH)
        g_pure = mod.compute_chunk_gate(torch.full((64,), 12.2), delta_ce_oos=0.30, delta_h_oos=1.10)

        self.assertGreater(g_learn["chunk_gate"], 0.70)
        self.assertLess(g_clean["chunk_gate"], 0.15)
        self.assertLess(g_mix["chunk_gate"], 0.15)
        self.assertLess(g_pure["chunk_gate"], 0.025)

    def test_layer_consistency_sensor_causality_and_shapes(self) -> None:
        gpt = _tiny_gpt(seed=11)
        sensor = LayerConsistencySensor(n_embd=64, rank=16, kernel_size=4)
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), consistency_sensor=sensor)
        plastic.eval()

        idx_a = torch.randint(0, 128, (2, 16))
        idx_b = idx_a.clone()
        idx_b[:, 10:] = (idx_b[:, 10:] + 1) % 128

        with torch.no_grad():
            out_a = plastic(idx_a, return_diagnostics=True, full_logits=True)
            out_b = plastic(idx_b, return_diagnostics=True, full_logits=True)

        # Strict causality: sensor outputs at t < 10 must be unaffected by token changes at t >= 10
        for k in (2, 3, 4, 5, 6):
            self.assertTrue(
                torch.allclose(
                    out_a.consistency["layer_z"][k][:, :10],
                    out_b.consistency["layer_z"][k][:, :10],
                    atol=1e-5,
                )
            )
        self.assertTrue(
            torch.allclose(
                out_a.consistency["cycle_z"][:, :10],
                out_b.consistency["cycle_z"][:, :10],
                atol=1e-5,
            )
        )
        # Calibration sets calibrated=True and finite stats
        cal = sensor.calibrate([out_a.layer_taps, out_b.layer_taps])
        self.assertTrue(bool(sensor.calibrated.item()))
        self.assertTrue(all(math.isfinite(v) for v in cal.values()))


class TestPiece2RecurrentCore(unittest.TestCase):
    def test_step0_exact_identity_and_nonzero_gradient_no_dead_saddle(self) -> None:
        gpt = _tiny_gpt(seed=19)
        gpt.eval()
        core = RecurrentMiddleCore(n_embd=64, mix_dim=32, beta_inj_init=0.25, feedback=True)
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), recurrent_core=core)
        plastic.eval()

        idx = torch.randint(0, 128, (2, 16))
        targets = torch.randint(0, 128, (2, 16))
        with torch.no_grad():
            logits_base, _ = gpt(idx, targets)
            for r in (1, 2, 4):
                logits_r, _ = plastic(idx, targets, num_steps=r)
                max_diff = float((logits_base - logits_r).abs().max().item())
                self.assertLess(max_diff, 1e-6, f"Step-0 identity violated at r={r}")

        # Verify iter-1 gradient on alpha_steps[0] is strictly non-zero (no double-zero saddle!)
        core.train()
        out = plastic(idx, targets, num_steps=2, return_diagnostics=True, full_logits=True)
        loss = out.loss + participation_ratio_guard_loss(out.recurrence_states)
        loss.backward()
        self.assertIsNotNone(core.alpha_steps.grad)
        self.assertGreater(float(core.alpha_steps.grad[0].abs().sum().item()), 1e-7)

    def test_causality_and_placebo_intervention_invariance(self) -> None:
        gpt = _tiny_gpt(seed=23)
        core = RecurrentMiddleCore(n_embd=64, mix_dim=32, feedback=True)
        with torch.no_grad():
            core.alpha_steps.fill_(0.5)
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), recurrent_core=core)
        plastic.eval()

        idx_a = torch.randint(0, 128, (2, 16))
        idx_b = idx_a.clone()
        idx_b[:, 10:] = (idx_b[:, 10:] + 1) % 128
        with torch.no_grad():
            la, _ = plastic(idx_a, num_steps=3, full_logits=True)
            lb, _ = plastic(idx_b, num_steps=3, full_logits=True)
        self.assertTrue(torch.allclose(la[:, :10, :], lb[:, :10, :], atol=1e-5))

        # Placebo (feedback=False) must be strictly invariant to swap_batch intervention
        core_plac = RecurrentMiddleCore(n_embd=64, mix_dim=32, feedback=False)
        with torch.no_grad():
            core_plac.alpha_steps.fill_(0.5)
        plastic_p = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), recurrent_core=core_plac)
        plastic_p.eval()
        with torch.no_grad():
            lp_norm, _ = plastic_p(idx_a, num_steps=2, full_logits=True)
            lp_swap, _ = plastic_p(idx_a, num_steps=2, full_logits=True, recurrent_intervention={"mode": "swap_batch"})
        self.assertTrue(torch.allclose(lp_norm, lp_swap, atol=1e-6))

    def test_flat_adapter_step0_identity(self) -> None:
        gpt = _tiny_gpt(seed=29)
        gpt.eval()
        flat = EqualUpdateFlatAdapter(n_embd=64, hidden_dim=96)
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), recurrent_core=flat)
        plastic.eval()
        idx = torch.randint(0, 128, (2, 16))
        with torch.no_grad():
            lg, _ = gpt(idx)
            lp, _ = plastic(idx, num_steps=1)
        self.assertLess(float((lg - lp).abs().max().item()), 1e-6)


class TestPiece3FastMemory(unittest.TestCase):
    def test_step0_identity_and_sparse_keys(self) -> None:
        gpt = _tiny_gpt(seed=31)
        gpt.eval()
        fm = SalienceGatedFastMemory(
            n_embd=64,
            d_ff=256,
            config=FastMemoryConfig(target_layers=(3, 4), top_k=16, null_rank=8),
        )
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), fast_memory=fm)
        plastic.eval()

        st0 = fm.init_state("cpu")
        idx = torch.randint(0, 128, (2, 16))
        with torch.no_grad():
            lg, _ = gpt(idx, full_logits=True) if False else gpt(idx)
            lp, _ = plastic(idx, mem_state=st0)
        self.assertLess(float((lg - lp).abs().max().item()), 1e-6)

        # Sparse SDR keys have <= top_k non-zeros and unit L2 norm
        h_act = torch.randn(2, 16, 256)
        k_hat = fm.sparsify_keys(3, h_act)
        nnz_max = int((k_hat > 0).sum(dim=-1).max().item())
        self.assertLessEqual(nnz_max, 16)
        norms = torch.linalg.norm(k_hat, dim=-1)
        self.assertTrue(torch.allclose(norms[norms > 0], torch.ones_like(norms[norms > 0]), atol=1e-4))

    def test_zero_gate_preserves_memory_and_update_reduces_loss(self) -> None:
        gpt = _tiny_gpt(seed=37)
        gpt.eval()
        fm = SalienceGatedFastMemory(
            n_embd=64,
            d_ff=256,
            config=FastMemoryConfig(target_layers=(3, 4), top_k=32, eta=1.5, inner_steps=2, c_min=4.0),
        )
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), fast_memory=fm)
        plastic.eval()

        chunk = torch.randint(0, 128, (25,))
        st0 = fm.init_state("cpu")
        with torch.no_grad():
            logits_pre, _ = plastic(chunk[:-1].unsqueeze(0), mem_state=st0, full_logits=True)
            ce_pre = float(pure_ce_and_z(logits_pre, chunk[1:].unsqueeze(0))[0].mean().item())

        # Positive gate update strictly reduces loss on the chunk
        st1, diag1 = fm.update_state_from_chunk(plastic, chunk, st0, torch.ones(24))
        with torch.no_grad():
            logits_post, _ = plastic(chunk[:-1].unsqueeze(0), mem_state=st1, full_logits=True)
            ce_post = float(pure_ce_and_z(logits_post, chunk[1:].unsqueeze(0))[0].mean().item())
        self.assertLess(ce_post, ce_pre)
        self.assertGreater(diag1["frob_norm"], 0.0)
        self.assertLessEqual(diag1["frob_norm"], fm.config.frob_cap + 1e-4)
        self.assertGreaterEqual(diag1["erank"], 1.0)

        # Zero-gate (Noisy-TV!) update must preserve M_k bit-for-bit (zero silent erasure!)
        noise_chunk = torch.randint(0, 128, (25,))
        st2, _ = fm.update_state_from_chunk(plastic, noise_chunk, st1, torch.zeros(24))
        for k in (3, 4):
            self.assertTrue(torch.equal(st1.M[k], st2.M[k]))

    def test_alphaedit_null_space_orthogonality(self) -> None:
        gpt = _tiny_gpt(seed=41)
        gpt.eval()
        fm = SalienceGatedFastMemory(
            n_embd=64,
            d_ff=256,
            config=FastMemoryConfig(target_layers=(3, 4), top_k=32, alpha_null=1.0, null_rank=16),
        )
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config), fast_memory=fm)
        chunks = [torch.randint(0, 128, (25,)) for _ in range(4)]
        stats = fm.fit_clean_subspace(plastic, chunks, torch.device("cpu"))
        self.assertTrue(bool(fm.subspace_fitted.item()))
        self.assertIn("layer_3_top16_var_explained", stats)

        k_hat = fm.sparsify_keys(3, torch.randn(4, 256))
        k_proj = fm.project_write_keys(3, k_hat)
        u = getattr(fm, "null_basis_3")
        residual_proj = float((k_proj @ u).abs().max().item())
        self.assertLess(residual_proj, 1e-5)


class TestHookedFastMemoryAndEpisodicSlots(unittest.TestCase):
    def test_hooked_dual_attn_mlp_identity_and_update(self) -> None:
        gpt = _tiny_gpt(seed=51)
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config))
        plastic.eval()
        targets = {
            "blocks.3.attn.c_proj": gpt.blocks[3].attn.c_proj,
            "blocks.3.mlp.c_proj": gpt.blocks[3].mlp.c_proj,
        }
        specs = {n: (m.in_features, m.out_features) for n, m in targets.items()}
        mem = HookedDeltaRuleFastMemory(
            specs,
            HookedFastMemoryConfig(top_k_frac=0.25, eta=1.2, inner_steps=2, c_min=4.0, null_rank=8, alpha_null=0.8),
        )
        fwd = lambda x: plastic(x, full_logits=True)[0]
        chunks = [torch.randint(0, 128, (25,)) for _ in range(4)]
        stats = mem.fit_clean_subspace(fwd, targets, chunks, torch.device("cpu"))
        self.assertTrue(bool(mem.subspace_fitted.item()))
        self.assertGreaterEqual(len(stats), 2)
        self.assertIn("blocks.3.mlp.c_proj_out_norm", stats)

        st0 = mem.init_state("cpu")
        idx = chunks[0][:-1].unsqueeze(0)
        with torch.no_grad():
            l_base = fwd(idx)
            l_zero = mem.forward_with_state(fwd, targets, idx, st0)
        self.assertLess(float((l_base - l_zero).abs().max().item()), 1e-6)

        ce_pre = float(pure_ce_and_z(l_base, chunks[0][1:].unsqueeze(0))[0].mean().item())
        st1, diag1 = mem.update_state_from_chunk(fwd, targets, chunks[0], st0, torch.ones(24), torch.device("cpu"))
        with torch.no_grad():
            l_post = mem.forward_with_state(fwd, targets, idx, st1)
        ce_post = float(pure_ce_and_z(l_post, chunks[0][1:].unsqueeze(0))[0].mean().item())
        self.assertLess(ce_post, ce_pre)
        self.assertGreater(diag1["frob_norm"], 0.0)

        # Zero gate preserves memory bit-for-bit
        st2, _ = mem.update_state_from_chunk(fwd, targets, chunks[1], st1, torch.zeros(24), torch.device("cpu"))
        for n in targets:
            self.assertTrue(torch.equal(st1.M[n], st2.M[n]))

    def test_episodic_slots_causality_and_zero_gate_invariance(self) -> None:
        gpt = _tiny_gpt(seed=53)
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config))
        plastic.eval()
        targets = {"blocks.4": gpt.blocks[4]}
        dims = {"blocks.4": 64}
        slots = SparseEpisodicSlotMemory(
            dims,
            EpisodicSlotConfig(
                capacity=64,
                whiten_rank=8,
                alpha_whiten=0.9,
                trace_decay=0.88,
                use_fly_expansion=True,
                fly_dim=128,
                fly_top_k=16,
                write_gate_thresh=0.1,
                min_error_norm=0.0,
                sim_thresh=0.2,
                inner_steps=1,
            ),
        )
        fwd = lambda x: plastic(x, full_logits=True)[0]
        chunks = [torch.randint(0, 128, (25,)) for _ in range(4)]
        slots.fit_clean_subspace(fwd, targets, chunks, torch.device("cpu"))

        # Strict causality of eligibility trace encoder
        h_a = torch.randn(1, 16, 64)
        h_b = h_a.clone()
        h_b[:, 10:, :] = torch.randn(1, 6, 64)
        k_a = slots.encode_keys("blocks.4", h_a)
        k_b = slots.encode_keys("blocks.4", h_b)
        self.assertTrue(torch.allclose(k_a[:, :10, :], k_b[:, :10, :], atol=1e-5))

        st0 = slots.init_state("cpu")
        st1, diag1 = slots.update_state_from_chunk(fwd, targets, chunks[0], st0, torch.ones(24), torch.device("cpu"))
        self.assertGreater(diag1["num_slots"], 0.0)

        # Zero gate preserves episodic slot bank bit-for-bit
        st2, _ = slots.update_state_from_chunk(fwd, targets, chunks[1], st1, torch.zeros(24), torch.device("cpu"))
        self.assertTrue(torch.equal(st1.keys["blocks.4"], st2.keys["blocks.4"]))
        self.assertTrue(torch.equal(st1.vals["blocks.4"], st2.vals["blocks.4"]))

    def test_rms_normalize_exact_scale_invariance(self) -> None:
        """Scaling a layer's residual stream by 10x before RMSNorm yields identical logit deltas."""
        torch.manual_seed(61)
        d = 32
        vocab = 64

        class _ToyRMSNet(torch.nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.emb = torch.nn.Embedding(vocab, d)
                self.mid = torch.nn.Linear(d, d, bias=False)
                self.scale = scale
                self.head = torch.nn.Linear(d, vocab, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.mid(self.emb(x)) * self.scale
                # Scale-invariant RMSNorm before readout (like Qwen / ModernGPT)
                h_n = h / torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                return self.head(h_n)

        net1 = _ToyRMSNet(scale=1.0).eval()
        net10 = _ToyRMSNet(scale=10.0).eval()
        net10.load_state_dict(net1.state_dict())

        # Hook directly after a scaling wrapper module so both residual norm and downstream grad scale cleanly
        class _ScaleWrap(torch.nn.Module):
            def __init__(self, base: _ToyRMSNet) -> None:
                super().__init__()
                self.emb = base.emb
                self.mid = base.mid
                self.scale_mod = torch.nn.Identity()
                self.scale = base.scale
                self.head = base.head

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.scale_mod(self.mid(self.emb(x)) * self.scale)
                h_n = h / torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                return self.head(h_n)

        w1, w10 = _ScaleWrap(net1).eval(), _ScaleWrap(net10).eval()
        chunks = [torch.randint(0, vocab, (17,)) for _ in range(4)]

        cfg = EpisodicSlotConfig(
            capacity=64, whiten_rank=4, alpha_whiten=0.5, trace_decay=0.85,
            write_gate_thresh=0.1, min_error_norm=0.0, sim_thresh=0.2,
            read_scale=0.12, huber_delta=1.0, inner_steps=1, rms_normalize=True,
        )
        s1 = SparseEpisodicSlotMemory({"s": d}, cfg)
        s10 = SparseEpisodicSlotMemory({"s": d}, cfg)
        s1.fit_clean_subspace(w1, {"s": w1.scale_mod}, chunks, torch.device("cpu"))
        s10.fit_clean_subspace(w10, {"s": w10.scale_mod}, chunks, torch.device("cpu"))

        # Empirical residual norm scales exactly 10x
        self.assertAlmostEqual(float(s10.res_norm_s.item()) / float(s1.res_norm_s.item()), 10.0, places=4)

        st1, _ = s1.update_state_from_chunk(w1, {"s": w1.scale_mod}, chunks[0], s1.init_state("cpu"), torch.ones(16), torch.device("cpu"))
        st10, _ = s10.update_state_from_chunk(w10, {"s": w10.scale_mod}, chunks[0], s10.init_state("cpu"), torch.ones(16), torch.device("cpu"))

        idx = chunks[0][:-1].unsqueeze(0)
        with torch.no_grad():
            l1 = s1.forward_with_state(w1, {"s": w1.scale_mod}, idx, st1)
            l10 = s10.forward_with_state(w10, {"s": w10.scale_mod}, idx, st10)
            lbase = w1(idx)
        # Resulting adapted logits are invariant to the 10x residual scaling!
        self.assertGreater(float((l1 - lbase).abs().max().item()), 1e-3)
        self.assertTrue(torch.allclose(l1, l10, atol=1e-4))

    def test_corroboration_buffer_blocks_single_shot_and_promotes_second_context(self) -> None:
        slots = SparseEpisodicSlotMemory({"l": 8}, EpisodicSlotConfig(capacity=32, huber_delta=2.0))
        buf = CorroborationBuffer(["l"], CorroborationConfig(key_cos_thresh=0.4, val_cos_thresh=0.1))
        active = slots.init_state("cpu")

        k_lie = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        v_lie = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        cand_lie = slots.init_state("cpu")
        cand_lie.keys["l"], cand_lie.vals["l"], cand_lie.strengths["l"] = k_lie, v_lie, torch.tensor([1.0])

        # Exposure 1 (single-shot lie): staged, ZERO promoted!
        active, info1 = buf.ingest_and_promote(slots, cand_lie, active, source_id=0)
        self.assertEqual(info1["promoted"], 0)
        self.assertEqual(active.keys["l"].size(0), 0)

        # Exposure 2 (same source_id=0 repeated): still ZERO promoted!
        active, info_same = buf.ingest_and_promote(slots, cand_lie, active, source_id=0)
        self.assertEqual(info_same["promoted"], 0)
        self.assertEqual(active.keys["l"].size(0), 0)

        # Exposure 3 (independent source_id=1 with contradicting direction -v_lie): ZERO promoted!
        cand_contra = slots.init_state("cpu")
        cand_contra.keys["l"], cand_contra.vals["l"], cand_contra.strengths["l"] = k_lie, -v_lie, torch.tensor([1.0])
        active, info_contra = buf.ingest_and_promote(slots, cand_contra, active, source_id=1)
        self.assertEqual(info_contra["promoted"], 0)
        self.assertEqual(active.keys["l"].size(0), 0)

        # Exposure 4 (independent source_id=2 with corroborating key & aligned direction): PROMOTED!
        k_fact2 = torch.nn.functional.normalize(k_lie + 0.2 * torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), dim=-1)
        cand_corr = slots.init_state("cpu")
        cand_corr.keys["l"], cand_corr.vals["l"], cand_corr.strengths["l"] = k_fact2, v_lie, torch.tensor([0.9])
        active, info_corr = buf.ingest_and_promote(slots, cand_corr, active, source_id=2)
        self.assertEqual(info_corr["promoted"], 1)
        self.assertEqual(active.keys["l"].size(0), 1)

    def test_unified_continual_brain_wake_corrob_sleep_and_veto(self) -> None:
        gpt = _tiny_gpt(seed=73)
        plastic = PlasticGPT(gpt, PlasticGPTConfig(gpt=gpt.config))
        plastic.eval()
        fwd = lambda x: plastic(x, full_logits=True)[0]

        fast_targets = {"blocks.3.mlp.c_proj": gpt.blocks[3].mlp.c_proj}
        slot_targets = {"blocks.4": gpt.blocks[4]}
        slow_mods = {"blocks.3.mlp.c_proj": gpt.blocks[3].mlp.c_proj}

        fm = HookedDeltaRuleFastMemory(
            {"blocks.3.mlp.c_proj": (256, 64)},
            HookedFastMemoryConfig(top_k_frac=0.25, eta=1.5, frob_cap=1.0, inner_steps=1, null_rank=8, rms_normalize=True, svd_every_step=False),
        )
        slots = SparseEpisodicSlotMemory(
            {"blocks.4": 64},
            EpisodicSlotConfig(capacity=64, whiten_rank=8, trace_decay=0.85, write_gate_thresh=0.1, min_error_norm=0.0, read_scale=0.1, huber_delta=1.0, inner_steps=1, rms_normalize=True, svd_every_step=False),
        )
        chunks = [torch.randint(0, 128, (25,)) for _ in range(5)]
        fm.fit_clean_subspace(fwd, fast_targets, chunks, torch.device("cpu"))
        slots.fit_clean_subspace(fwd, slot_targets, chunks, torch.device("cpu"))

        mod = SurpriseModulator(SurpriseConfig())
        probe_fn = lambda ch: (0.25, 0.40, torch.full((ch.numel() - 1,), 6.0))
        sensor = LayerConsistencySensor(n_embd=64, transition_starts=(2, 3, 4), canvas_start=3, canvas_end=5, rank=16, kernel_size=4)
        tap_mods = {i: gpt.blocks[i] for i in (2, 3, 4, 5)}
        brain = UnifiedContinualBrain(
            plastic, fwd, probe_fn, fm, fast_targets, slots, slot_targets, slow_mods,
            mod, chunks, torch.device("cpu"),
            consistency_sensor=sensor,
            sensor_tap_modules=tap_mods,
            config=UnifiedBrainConfig(
                use_corroboration=True, use_sleep_cls=True, use_shrink_perturb=True,
                use_health_veto=True, health_veto_z_thresh=1e6,
                sleep_frob_ratio=0.01, sleep_min_episodes=2, sleep_gate_thresh=0.05,
            ),
        )
        st = brain.reset()
        # Episode 1: staged in corroboration buffer (0 promoted), fast weights updated
        st, info1 = brain.wake_step(chunks[0], st, source_id=0, force_gate_one=True)
        self.assertEqual(info1["promoted"], 0.0)
        self.assertEqual(st.slot_state.keys["blocks.4"].size(0), 0)

        # Episode 2 (same content from independent source_id=1): promotes slots AND triggers Sleep CLS!
        st, info2 = brain.wake_step(chunks[0], st, source_id=1, force_gate_one=True)
        self.assertGreater(info2["promoted"], 0.0)
        self.assertGreater(st.slot_state.keys["blocks.4"].size(0), 0)
        self.assertGreaterEqual(st.sleep_events, 1)
        # Slow weights must stay restored on base module between calls
        ev = brain.eval_chunk(chunks[1], st)
        self.assertTrue(math.isfinite(ev["ce"]))

        # Chunk-level health veto calibration updates threshold above clean chunk max & respects min_threshold
        cal = brain.calibrate_health_veto(chunks[:3], sigma=5.0, min_threshold=1.0)
        self.assertGreaterEqual(cal["threshold"], 1.0)
        self.assertGreater(cal["threshold"], cal["clean_max"])
        self.assertAlmostEqual(brain.config.health_veto_z_thresh, cal["threshold"], places=4)
        brain.config.health_veto_mode = "contrast"
        h_con = brain.check_internal_health(chunks[0])
        self.assertIn("sensor_contrast_z", h_con)
        self.assertAlmostEqual(h_con["sensor_max_z"], h_con["sensor_contrast_z"], places=5)

    def test_modern_gpt_deltanet_3to1_and_attnres(self) -> None:
        from ai_playground.models.modern_gpt import ModernGPT, ModernGPTConfig

        for swa_every, res_mode, exp_dn, exp_swa in ((4, "standard", 6, 2), (2, "attn_res", 4, 4)):
            cfg = ModernGPTConfig(
                vocab_size=64,
                block_size=32,
                n_layer=8,
                n_head=4,
                n_embd=64,
                mlp_hidden=128,
                hybrid_deltanet=True,
                swa_window=16,
                swa_every_n=swa_every,
                deltanet_chunk_size=8,
                residual_mode=res_mode,
                use_flash=False,
                use_fused_linear_ce=False,
            )
            m = ModernGPT(cfg, verbose=False)
            self.assertEqual(sum(1 for b in m.blocks if b.is_deltanet), exp_dn)
            self.assertEqual(sum(1 for b in m.blocks if not b.is_deltanet), exp_swa)
            x = torch.randint(0, 64, (2, 16))
            y = torch.randint(0, 64, (2, 16))
            logits, loss = m(x, y)
            self.assertEqual(tuple(logits.shape), (2, 16, 64))
            self.assertTrue(math.isfinite(float(loss.item())))


if __name__ == "__main__":
    unittest.main()
