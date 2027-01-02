"""H5.1: Growing Neurogenesis MoE Brain — Co-Adaptation vs Train-Only-New-Expert Shootout on Qwen2.5-1.5B.

Directly tests the core architectural hypothesis: *"simply spawning and training only a new
expert is not enough — surrounding layers must co-adapt safely without forgetting old experts,
and noisy streams must not spawn spurious experts."*

Controlled 5-Arm Shootout on an uninterrupted 4-domain + 3-Noisy-TV-storm continual stream
(Shakespeare -> NTV1 -> Python Code -> NTV2 -> Guild Entity Chronicles -> NTV3 -> WikiText OOD):
  1. ``frozen_base``: Reference zero-plasticity Qwen2.5-1.5B anchor.
  2. ``dense_online_sgd``: Standard continual fine-tuning on middle projections (forgetting baseline).
  3. ``moe_naive_linear_only_new``: Linear softmax router + ONLY newly spawned expert trained.
  4. ``moe_proto_only_new``: Prototype key router + ONLY newly spawned expert trained (trunk frozen).
  5. ``moe_full_neurogenesis_coadapt``: Piece 1A noise gate + Prototype router + newly spawned expert
     + AlphaEdit null-space co-adapted downstream trunk + Sleep consolidation (merge/prune/mature).

Evaluates BOTH immediate adaptation AND exact backward forgetting across ALL earlier domains
(``D1..D3`` re-evaluated after finishing ``D4``!) plus WikiText holdout forgetting & expert count!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_h2_unified_continual_brain import _build_code_chunks  # noqa: E402
from brain_p2_qwen15b import (  # noqa: E402
    _corrupt_qwen,
    build_qwen_d2_passages,
    build_qwen_partitions,
    qwen_probe_one_step_oos_lp,
)

from ai_playground.lib.plasticity.growing_moe import (  # noqa: E402
    GrowingMoEConfig,
    HookedGrowingMoEBrain,
    NullSpaceTrunkCoAdapter,
)
from ai_playground.lib.plasticity.metrics import pure_ce_and_z  # noqa: E402
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator  # noqa: E402


@torch.no_grad()
def _eval_chunks_ce(
    forward_call: Any,
    chunks: list[torch.Tensor],
    device: torch.device,
) -> float:
    vals = []
    for ch in chunks:
        x = ch[:-1].unsqueeze(0).to(device)
        y = ch[1:].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = forward_call(x)
        vals.append(float(pure_ce_and_z(logits, y)[0].mean().item()))
    return float(np.mean(vals))


def _train_chunk_steps(
    brain: HookedGrowingMoEBrain,
    chunk: torch.Tensor,
    params: list[torch.nn.Parameter],
    lr: float,
    steps: int,
    device: torch.device,
    *,
    force_expert_id: int | None = None,
    use_nullspace_proj: bool = False,
) -> None:
    if not params:
        return
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    x = chunk[:-1].unsqueeze(0).to(device)
    y = chunk[1:].unsqueeze(0).to(device)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = brain.forward_with_moe(x, force_expert_id=force_expert_id, track_usage=False)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        loss.backward()
        if use_nullspace_proj and brain.trunk_coadapter is not None:
            brain.trunk_coadapter.project_gradients_()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if use_nullspace_proj and brain.trunk_coadapter is not None:
            brain.trunk_coadapter.clamp_delta_norms_()


def main() -> None:
    parser = argparse.ArgumentParser(description="H5.1 Growing Neurogenesis MoE Co-Adaptation Shootout")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--expert-rank", type=int, default=192)
    parser.add_argument("--steps-per-chunk", type=int, default=4)
    parser.add_argument("--output-scale", type=float, default=1.0, help="Residual scale on expert outputs (e.g. 0.08 for Qwen RMS scale)")
    parser.add_argument("--lr", type=float, default=2.5e-3, help="Learning rate for expert/trunk updates")
    parser.add_argument("--spawn-gate-thresh", type=float, default=0.08, help="Minimum Piece 1A chunk gate to allow learning/spawning")
    parser.add_argument("--out-dir", type=str, default="runs/brain_h5_1_growing_moe")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ["HF_HOME"] = args.hf_home
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[H5.1] Loading {args.model_id} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    valid_vocab = min(151643, int(tokenizer.vocab_size))
    parts, train_chunks = build_qwen_partitions(tokenizer, valid_vocab)
    d2_passages = build_qwen_d2_passages(tokenizer, parts, valid_vocab, seed=1337)
    code_chunks = _build_code_chunks(tokenizer, chunk_len=512, n_chunks=5)

    # Split each domain into train (3 chunks) and held-out eval (2 chunks) so we measure genuine
    # domain generalization AND post-marathon backward forgetting without overfitting train chunks!
    domains: dict[str, dict[str, list[torch.Tensor]]] = {
        "D1_SHAK": {
            "train": [parts.shakespeare_val_chunks[i].clone() for i in range(3)],
            "eval": [parts.shakespeare_val_chunks[i].clone() for i in range(3, 5)],
        },
        "D2_CODE": {
            "train": [code_chunks[i].clone() for i in range(3)],
            "eval": [code_chunks[i].clone() for i in range(3, min(5, len(code_chunks)))],
        },
        "D3_GUILD": {
            "train": [d2_passages[i].chunk0_facts.clone() for i in range(3)],
            "eval": [d2_passages[i].chunk0_facts.clone() for i in range(3, 5)],
        },
        "D4_WT_ART": {
            "train": [torch.tensor(parts.d1_adapt_articles[i][:513], dtype=torch.long) for i in range(3)],
            "eval": [torch.tensor(parts.d1_adapt_articles[i][:513], dtype=torch.long) for i in range(3, 5)],
        },
    }
    holdout_chunks = parts.d3_forget_holdout_chunks[:12]

    rng = np.random.default_rng(2027)
    ntv1_100, _ = _corrupt_qwen(parts.wt_ac_chunks[0], 1.00, valid_vocab, rng)
    ntv2_15, _ = _corrupt_qwen(parts.wt_ac_chunks[1], 0.15, valid_vocab, rng)
    ntv3_100, _ = _corrupt_qwen(parts.wt_ac_chunks[2], 1.00, valid_vocab, rng)

    # Uninterrupted continual stream: Domain -> Noisy-TV storm -> Next Domain
    stream: list[tuple[str, str, list[torch.Tensor]]] = [
        ("D1_SHAK", "domain", domains["D1_SHAK"]["train"]),
        ("NTV1_100", "ntv", [ntv1_100]),
        ("D2_CODE", "domain", domains["D2_CODE"]["train"]),
        ("NTV2_15", "ntv", [ntv2_15]),
        ("D3_GUILD", "domain", domains["D3_GUILD"]["train"]),
        ("NTV3_100", "ntv", [ntv3_100]),
        ("D4_WT_ART", "domain", domains["D4_WT_ART"]["train"]),
    ]

    fwd_fn = lambda x: model(x).logits
    moe_targets = {"layers.14": model.model.layers[14], "layers.15": model.model.layers[15]}
    # Surrounding downstream trunk projections that read from the MoE layers!
    trunk_modules = {
        "layers.16.self_attn.o_proj": model.model.layers[16].self_attn.o_proj,
        "layers.16.mlp.down_proj": model.model.layers[16].mlp.down_proj,
    }
    pristine_trunk = {n: m.weight.detach().clone() for n, m in trunk_modules.items()}

    ln_v = math.log(valid_vocab)
    modulator = SurpriseModulator(
        SurpriseConfig(
            lambda_entropy=0.08,
            tau_lp=0.05,
            kappa_lp=0.025,
            tau_floor=ln_v - 0.55,
            kappa_floor=0.45,
            tau_spike=ln_v + 0.5,
        )
    )

    def _restore_trunk() -> None:
        with torch.no_grad():
            for n, m in trunk_modules.items():
                m.weight.copy_(pristine_trunk[n])
                m.weight.requires_grad_(False)

    # Pre-fit clean WikiText subspace once (reused by null-space co-adapt arm)
    base_coadapter = NullSpaceTrunkCoAdapter(trunk_modules, null_rank=96, alpha_null=0.92, max_delta_norm=2.0)
    sub_stats = base_coadapter.observe_domain_subspace(fwd_fn, train_chunks[:16], device)
    print(f"[H5.1] Fitted clean trunk null-space: {sub_stats}", flush=True)

    # Measure Frozen Base anchor
    base_dom_eval = {d: _eval_chunks_ce(fwd_fn, domains[d]["eval"], device) for d in domains}
    base_holdout = _eval_chunks_ce(fwd_fn, holdout_chunks, device)
    base_mean_dom = float(np.mean(list(base_dom_eval.values())))

    results: dict[str, Any] = {
        "frozen_base": {
            "per_domain_final": {k: round(v, 4) for k, v in base_dom_eval.items()},
            "mean_domain_ce": round(base_mean_dom, 4),
            "dom_gain_vs_frozen": 0.0,
            "avg_backward_forgetting": 0.0,
            "wt_forgetting": 0.0,
            "experts_spawned_domain": 0,
            "experts_spawned_ntv": 0,
            "final_experts": 0,
            "elapsed_s": 0.0,
        }
    }

    def _run_dense_sgd() -> dict[str, Any]:
        t_arm = time.perf_counter()
        _restore_trunk()
        for m in trunk_modules.values():
            m.weight.requires_grad_(True)
        params = [m.weight for m in trunk_modules.values()]
        opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=0.01)

        after_train_ce: dict[str, float] = {}
        for tag, kind, chs in stream:
            for ch in chs:
                x = ch[:-1].unsqueeze(0).to(device)
                y = ch[1:].unsqueeze(0).to(device)
                for _ in range(args.steps_per_chunk):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits = fwd_fn(x)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            if kind == "domain":
                after_train_ce[tag] = _eval_chunks_ce(fwd_fn, domains[tag]["eval"], device)

        final_eval = {d: _eval_chunks_ce(fwd_fn, domains[d]["eval"], device) for d in domains}
        final_holdout = _eval_chunks_ce(fwd_fn, holdout_chunks, device)
        bwd_fgt = float(np.mean([final_eval[d] - after_train_ce[d] for d in ("D1_SHAK", "D2_CODE", "D3_GUILD")]))
        _restore_trunk()
        mean_dom = float(np.mean(list(final_eval.values())))
        return {
            "per_domain_final": {k: round(v, 4) for k, v in final_eval.items()},
            "mean_domain_ce": round(mean_dom, 4),
            "dom_gain_vs_frozen": round(base_mean_dom - mean_dom, 4),
            "avg_backward_forgetting": round(bwd_fgt, 4),
            "wt_forgetting": round(final_holdout - base_holdout, 4),
            "experts_spawned_domain": 0,
            "experts_spawned_ntv": 0,
            "final_experts": 0,
            "elapsed_s": round(time.perf_counter() - t_arm, 1),
        }

    def _run_moe_arm(
        arm_name: str,
        *,
        router_mode: str,
        use_noise_gate: bool,
        use_coadapt: bool,
        use_nullspace: bool,
        use_sleep: bool,
    ) -> dict[str, Any]:
        t_arm = time.perf_counter()
        _restore_trunk()
        coadapter = None
        if use_coadapt:
            coadapter = NullSpaceTrunkCoAdapter(trunk_modules, null_rank=96, alpha_null=0.92, max_delta_norm=2.0)
            coadapter.cov_accum = {k: v.clone() for k, v in base_coadapter.cov_accum.items()}
            coadapter.null_bases = {k: v.clone() for k, v in base_coadapter.null_bases.items()}

        cfg = GrowingMoEConfig(
            d_model=model.config.hidden_size,
            expert_rank=args.expert_rank,
            top_k=2,
            router_mode=router_mode,
            router_temp=0.12,
            sim_thresh=0.15,
            spawn_novelty_thresh=0.55,  # centered cosine novelty (massive-activation DC removed!)
            max_experts=10,
            output_scale=args.output_scale,
            merge_cos_thresh=0.88,
        )
        brain = HookedGrowingMoEBrain(model, fwd_fn, moe_targets, cfg, trunk_coadapter=coadapter).to(device)
        brain.fit_baseline_means(train_chunks[:12], device)

        after_train_ce: dict[str, float] = {}
        spawned_dom = 0
        spawned_ntv = 0
        sleep_merges = 0

        for tag, kind, chs in stream:
            # 1. Check Piece 1A epistemic learnability gate (rejects Noisy-TV before spawning or writing!)
            if use_noise_gate:
                dce, dh, nll_tok = qwen_probe_one_step_oos_lp(model, chs[0], device)
                g_out = modulator.compute_chunk_gate(nll_tok, dce, dh)
                if float(g_out["chunk_gate"]) < args.spawn_gate_thresh:
                    continue

            # 2. Check novelty vs existing expert prototypes -> Neurogenesis decision!
            x0 = chs[0][:-1].unsqueeze(0).to(device)
            nov, best_eid, cap = brain.inspect_novelty(x0)
            if brain.num_experts() == 0 or nov >= cfg.spawn_novelty_thresh:
                active_eid = brain.spawn_coordinated_expert(cap, label=tag)
                if kind == "domain":
                    spawned_dom += 1
                else:
                    spawned_ntv += 1
            else:
                active_eid = best_eid

            # 3. Configure trainable parameters: newly spawned expert (+ router if linear, + trunk if co-adapt)
            for layer in brain.moe_layers.values():
                layer.set_trainable_experts({active_eid}, include_router=(router_mode == "linear"))
            train_params = [p for p in brain.moe_layers.parameters() if p.requires_grad]

            for m in trunk_modules.values():
                m.weight.requires_grad_(use_coadapt)
            if use_coadapt:
                train_params.extend([m.weight for m in trunk_modules.values()])

            # 4. Train on incoming chunks (prototype router routes naturally; linear router updates too)
            for ch in chs:
                _train_chunk_steps(
                    brain,
                    ch,
                    train_params,
                    lr=(args.lr * 1.2 if not use_coadapt else args.lr),
                    steps=args.steps_per_chunk,
                    device=device,
                    force_expert_id=(active_eid if router_mode == "prototype" else None),
                    use_nullspace_proj=(use_coadapt and use_nullspace),
                )
                # Track usage so sleep knows which experts were actively used
                with torch.no_grad():
                    brain.forward_with_moe(ch[:-1].unsqueeze(0).to(device), track_usage=True)

            # 5. Sleep consolidation + expand AlphaEdit trunk subspace to protect newly learned domain!
            if use_sleep and kind == "domain":
                s_info = brain.consolidate_sleep(min_usage=1, mature_active=True)
                sleep_merges += sum(v["merged"] for v in s_info.values())
            if use_coadapt and use_nullspace and coadapter is not None and kind == "domain":
                coadapter.observe_domain_subspace(lambda z: brain.forward_with_moe(z), chs, device)

            if kind == "domain":
                after_train_ce[tag] = _eval_chunks_ce(
                    lambda z: brain.forward_with_moe(z), domains[tag]["eval"], device
                )

        # Final zero-reset evaluation across ALL domains + holdout!
        final_eval = {
            d: _eval_chunks_ce(lambda z: brain.forward_with_moe(z), domains[d]["eval"], device) for d in domains
        }
        final_holdout = _eval_chunks_ce(lambda z: brain.forward_with_moe(z), holdout_chunks, device)
        bwd_fgt = float(np.mean([final_eval[d] - after_train_ce.get(d, base_dom_eval[d]) for d in ("D1_SHAK", "D2_CODE", "D3_GUILD")]))
        _restore_trunk()
        mean_dom = float(np.mean(list(final_eval.values())))
        return {
            "per_domain_final": {k: round(v, 4) for k, v in final_eval.items()},
            "mean_domain_ce": round(mean_dom, 4),
            "dom_gain_vs_frozen": round(base_mean_dom - mean_dom, 4),
            "avg_backward_forgetting": round(bwd_fgt, 4),
            "wt_forgetting": round(final_holdout - base_holdout, 4),
            "experts_spawned_domain": spawned_dom,
            "experts_spawned_ntv": spawned_ntv,
            "sleep_merges": sleep_merges,
            "final_experts": brain.num_experts(),
            "elapsed_s": round(time.perf_counter() - t_arm, 1),
        }

    print("\n================ H5.1: GROWING NEUROGENESIS MoE SHOOTOUT (QWEN2.5-1.5B) ================", flush=True)
    results["dense_online_sgd"] = _run_dense_sgd()
    results["moe_naive_linear_only_new"] = _run_moe_arm(
        "moe_naive_linear_only_new",
        router_mode="linear",
        use_noise_gate=False,
        use_coadapt=False,
        use_nullspace=False,
        use_sleep=False,
    )
    results["moe_proto_only_new"] = _run_moe_arm(
        "moe_proto_only_new",
        router_mode="prototype",
        use_noise_gate=True,
        use_coadapt=False,
        use_nullspace=False,
        use_sleep=True,
    )
    results["moe_proto_unprotected_coadapt"] = _run_moe_arm(
        "moe_proto_unprotected_coadapt",
        router_mode="prototype",
        use_noise_gate=True,
        use_coadapt=True,
        use_nullspace=False,
        use_sleep=True,
    )
    results["moe_full_neurogenesis_coadapt"] = _run_moe_arm(
        "moe_full_neurogenesis_coadapt",
        router_mode="prototype",
        use_noise_gate=True,
        use_coadapt=True,
        use_nullspace=True,
        use_sleep=True,
    )

    header = f"  {'Arm':30s} | {'MeanDom':>7s} {'Gain':>7s} | {'BwdFgt':>7s} {'WT_fgt':>7s} | {'DomE':>4s} {'NTVE':>4s} {'FinE':>4s} {'Time':>5s}"
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    for name, r in results.items():
        print(
            f"  {name:30s} | {r['mean_domain_ce']:7.4f} {r['dom_gain_vs_frozen']:+7.4f} | "
            f"{r['avg_backward_forgetting']:+7.4f} {r['wt_forgetting']:+7.4f} | "
            f"{r['experts_spawned_domain']:4d} {r['experts_spawned_ntv']:4d} {r['final_experts']:4d} {r['elapsed_s']:4.0f}s",
            flush=True,
        )

    full = results["moe_full_neurogenesis_coadapt"]
    only_new = results["moe_proto_only_new"]
    naive = results["moe_naive_linear_only_new"]
    h5_1_pass = (
        full["dom_gain_vs_frozen"] > only_new["dom_gain_vs_frozen"]
        and full["experts_spawned_ntv"] == 0
        and full["wt_forgetting"] <= 0.05
        and full["avg_backward_forgetting"] <= 0.05
    )
    verdict = "PASS" if h5_1_pass else "PARTIAL"
    report = {
        "model_id": args.model_id,
        "expert_rank": args.expert_rank,
        "arms": results,
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "num_params_total": 1543000000,
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "verdict": verdict,
                "full_dom_gain": full["dom_gain_vs_frozen"],
                "only_new_dom_gain": only_new["dom_gain_vs_frozen"],
                "naive_dom_gain": naive["dom_gain_vs_frozen"],
                "full_bwd_fgt": full["avg_backward_forgetting"],
                "full_wt_fgt": full["wt_forgetting"],
                "ntv_spawns": full["experts_spawned_ntv"],
                "elapsed_s": report["elapsed_s"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[H5.1] Verdict: {verdict} | FullGain={full['dom_gain_vs_frozen']:+.4f} vs OnlyNew={only_new['dom_gain_vs_frozen']:+.4f} | NTVSpawns={full['experts_spawned_ntv']} | {report['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
