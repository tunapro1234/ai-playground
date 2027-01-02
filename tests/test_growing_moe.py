"""Unit tests for H5 Growing Neurogenesis MoE, Null-Space Co-Adaptation, Metacognitive Triggers, and Online GRPO."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn

from ai_playground.lib.plasticity.growing_moe import (
    ACTION_RL_REFINE,
    ACTION_SKIP,
    ACTION_SPAWN_AND_RL,
    GrowingMoEConfig,
    GrowingMoELayer,
    HookedGrowingMoEBrain,
    IntrinsicSkillTrigger,
    MetacognitiveClassifier,
    NeuronDissatisfactionProbe,
    NullSpaceTrunkCoAdapter,
    online_grpo_step,
)
from ai_playground.models.gpt import GPT, GPTConfig


def _tiny_gpt(seed: int = 11) -> GPT:
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=64, block_size=32, n_layer=4, n_head=4, n_embd=48, dropout=0.0, bias=False)
    m = GPT(cfg, verbose=False)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class TestGrowingMoE(unittest.TestCase):
    def test_zero_perturbation_at_birth_and_prototype_routing(self) -> None:
        torch.manual_seed(0)
        layer = GrowingMoELayer(GrowingMoEConfig(d_model=32, expert_rank=16, top_k=2, router_mode="prototype"))
        h_a = torch.randn(1, 8, 32)
        h_a[:, :, :16] += 3.0
        h_b = torch.randn(1, 8, 32)
        h_b[:, :, 16:] += 3.0

        # Before spawn: novelty == 1.0
        nov0, best0, _ = layer.novelty_and_best_expert(h_a)
        self.assertAlmostEqual(nov0, 1.0, places=5)
        self.assertEqual(best0, -1)

        # Spawn expert 0 on h_a: exact 0.0 perturbation at birth!
        e0 = layer.spawn_expert(h_a, label="domain_a")
        self.assertEqual(e0, 0)
        out_a = layer(h_a)
        self.assertLess(float((out_a - h_a).abs().max().item()), 1e-6)

        # Now h_a has near-zero novelty, while orthogonal h_b has high novelty!
        nov_a, best_a, _ = layer.novelty_and_best_expert(h_a)
        nov_b, _, _ = layer.novelty_and_best_expert(h_b)
        self.assertLess(nov_a, 0.01)
        self.assertEqual(best_a, 0)
        self.assertGreater(nov_b, 0.5)

        # Spawn expert 1 on h_b: routing cleanly separates h_a -> 0 and h_b -> 1!
        e1 = layer.spawn_expert(h_b, label="domain_b")
        self.assertEqual(e1, 1)
        w_a, _ = layer.compute_routing_weights(h_a)
        w_b, _ = layer.compute_routing_weights(h_b)
        self.assertGreater(float(w_a[0, 0].item()), float(w_a[0, 1].item()))
        self.assertGreater(float(w_b[0, 1].item()), float(w_b[0, 0].item()))

    def test_sleep_consolidation_merge_prune_and_mature(self) -> None:
        torch.manual_seed(2)
        layer = GrowingMoELayer(GrowingMoEConfig(d_model=16, expert_rank=8, merge_cos_thresh=0.90))
        base = torch.randn(1, 4, 16)
        layer.spawn_expert(base, label="a1")
        layer.spawn_expert(base + 0.05 * torch.randn_like(base), label="a2")
        layer.spawn_expert(-base, label="unused")

        layer.experts[0].usage_count = 5
        layer.experts[1].usage_count = 3
        layer.experts[2].usage_count = 0
        layer.experts[2].age = 2  # stale unused -> should be pruned!

        info = layer.consolidate_sleep(min_usage=1, mature_active=True)
        self.assertEqual(info["merged"], 1)
        self.assertEqual(info["pruned"], 1)
        self.assertEqual(info["total_experts"], 1)
        self.assertTrue(layer.experts[0].mature)

    def test_null_space_trunk_coadapter_gradient_orthogonality(self) -> None:
        gpt = _tiny_gpt(seed=17)
        fwd = lambda x: gpt(x, x)[0]
        trunk = {"blocks.2.mlp.c_proj": gpt.blocks[2].mlp.c_proj}
        co = NullSpaceTrunkCoAdapter(trunk, null_rank=16, alpha_null=1.0)
        chunks = [torch.randint(0, 64, (17,)) for _ in range(4)]
        stats = co.observe_domain_subspace(fwd, chunks, torch.device("cpu"))
        self.assertIn("blocks.2.mlp.c_proj_top16_var", stats)

        # Simulate arbitrary gradient on trunk weight and project onto orthogonal null-space
        w = gpt.blocks[2].mlp.c_proj.weight
        w.requires_grad_(True)
        w.grad = torch.randn_like(w)
        co.project_gradients_()
        U = co.null_bases["blocks.2.mlp.c_proj"]
        resid = float((w.grad.float() @ U).abs().max().item())
        self.assertLess(resid, 1e-4)

    def test_three_metacognitive_triggers(self) -> None:
        torch.manual_seed(5)
        N, D = 90, 32
        H = torch.randn(N, D) * 0.2
        y = torch.tensor([ACTION_SKIP] * 30 + [ACTION_RL_REFINE] * 30 + [ACTION_SPAWN_AND_RL] * 30)
        # Plant clear selective neurons at dims 3, 7, 11
        H[y == ACTION_SKIP, 3] += 3.0
        H[y == ACTION_RL_REFINE, 7] += 3.0
        H[y == ACTION_SPAWN_AND_RL, 11] += 3.0

        # 1. Neuron Probe discovers planted selective neurons
        probe = NeuronDissatisfactionProbe(d_model=D, top_k_neurons=8)
        info = probe.discover_selective_neurons(H, y)
        top_set = set(probe.selected_indices.tolist())
        self.assertTrue({3, 7, 11}.issubset(top_set))
        self.assertGreater(info["mean_top_f_ratio"], 1.0)
        self.assertEqual(tuple(probe(H).shape), (N, 3))

        # 2. External Metacognitive Classifier
        X_tel = torch.randn(N, 6)
        clf = MetacognitiveClassifier(in_dim=6, hidden_dim=16)
        clf.fit_norm(X_tel)
        self.assertEqual(tuple(clf(X_tel).shape), (N, 3))

        # 3. Intrinsic Skill Trigger
        skill = IntrinsicSkillTrigger(d_model=D, bottleneck=16)
        self.assertEqual(tuple(skill(H).shape), (N, 3))

    def test_online_grpo_step_updates_expert_and_respects_skip(self) -> None:
        gpt = _tiny_gpt(seed=23)
        fwd = lambda x: gpt(x, x)[0]
        trunk = {"blocks.3.mlp.c_proj": gpt.blocks[3].mlp.c_proj}
        co = NullSpaceTrunkCoAdapter(trunk, null_rank=8, alpha_null=0.9)
        cal_chunks = [torch.randint(0, 64, (17,)) for _ in range(3)]
        co.observe_domain_subspace(fwd, cal_chunks, torch.device("cpu"))

        moe_cfg = GrowingMoEConfig(d_model=48, expert_rank=16, top_k=1, router_mode="prototype")
        brain = HookedGrowingMoEBrain(gpt, fwd, {"blocks.2": gpt.blocks[2]}, moe_cfg, trunk_coadapter=co)

        prompt = torch.randint(0, 64, (6,))
        _, _, cap = brain.inspect_novelty(prompt.unsqueeze(0))
        eid = brain.spawn_coordinated_expert(cap, label="skill_0")
        self.assertEqual(eid, 0)

        gpt.blocks[3].mlp.c_proj.weight.requires_grad_(True)
        opt = torch.optim.AdamW(
            list(brain.moe_layers.parameters()) + [gpt.blocks[3].mlp.c_proj.weight],
            lr=1e-2,
        )

        # Identical rewards -> cleanly skipped (zero advantage!)
        c_good = torch.tensor([5, 10, 15, 20])
        c_bad = torch.tensor([7, 11, 13, 17])
        skip_info = online_grpo_step(brain, opt, prompt, [c_good, c_bad], [0.0, 0.0], force_expert_id=eid)
        self.assertEqual(skip_info["skipped"], 1.0)

        # Distinct rewards -> active GRPO update increases log-prob of c_good relative to c_bad!
        def _seq_lp(comp: torch.Tensor) -> float:
            seq = torch.cat([prompt, comp]).unsqueeze(0)
            with torch.no_grad():
                logits = brain.forward_with_moe(seq[:, :-1], force_expert_id=eid)
                lp = torch.log_softmax(logits[:, prompt.numel() - 1 :, :].float(), dim=-1)
                return float(torch.gather(lp, -1, seq[:, prompt.numel() :].unsqueeze(-1)).mean().item())

        diff_before = _seq_lp(c_good) - _seq_lp(c_bad)
        for _ in range(4):
            info = online_grpo_step(brain, opt, prompt, [c_good, c_bad], [1.0, 0.0], force_expert_id=eid, kl_beta=0.01)
            self.assertEqual(info["skipped"], 0.0)
            self.assertTrue(math.isfinite(info["grpo_loss"]))
        diff_after = _seq_lp(c_good) - _seq_lp(c_bad)
        self.assertGreater(diff_after, diff_before)

    def test_deepseek_moe_mlp_and_modern_gpt_deltanet_moe(self) -> None:
        from ai_playground.lib.mlp import DeepSeekMoEMLP
        from ai_playground.lib.optimizers import NorMuonAdamWBuilder
        from ai_playground.models.modern_gpt import ModernGPT, ModernGPTConfig

        torch.manual_seed(31)
        moe = DeepSeekMoEMLP(n_embd=32, shared_dim=16, num_routed_experts=4, top_k=2, expert_dim=16, bias_lr=0.05)
        moe.train()
        x = torch.randn(2, 8, 32, requires_grad=True)
        bias_before = moe.router_bias.clone()
        y = moe(x)
        self.assertEqual(tuple(y.shape), (2, 8, 32))
        y.pow(2).mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertAlmostEqual(float(moe.last_expert_load.sum().item()), 1.0, places=5)
        self.assertGreater(float((moe.router_bias - bias_before).abs().sum().item()), 0.0)

        cfg = ModernGPTConfig(
            vocab_size=64,
            block_size=32,
            n_layer=4,
            n_head=4,
            n_embd=32,
            hybrid_deltanet=True,
            swa_window=16,
            swa_every_n=2,
            residual_mode="standard",
            use_moe=True,
            moe_shared_dim=16,
            moe_routed_experts=4,
            moe_top_k=2,
            moe_expert_dim=16,
            use_fused_linear_ce=False,
        )
        m = ModernGPT(cfg, verbose=False)
        idx = torch.randint(0, 64, (2, 16))
        tgt = torch.randint(0, 64, (2, 16))
        loss = m.forward_loss(idx, tgt)
        self.assertTrue(math.isfinite(float(loss.item())))
        loss.backward()
        # Router must be routed to AdamW (not NorMuon) by NorMuonAdamWBuilder
        opt = NorMuonAdamWBuilder(verbose=False).build(m, "cpu")
        muon_ids = {id(p) for g in opt.param_groups if g["is_muon"] for p in g["params"]}
        for blk in m.blocks:
            self.assertNotIn(id(blk.mlp.router.weight), muon_ids)
            self.assertIn(id(blk.mlp.shared_expert.c_fc.weight), muon_ids)
            self.assertIn(id(blk.mlp.experts[0].c_fc.weight), muon_ids)


if __name__ == "__main__":
    unittest.main()
