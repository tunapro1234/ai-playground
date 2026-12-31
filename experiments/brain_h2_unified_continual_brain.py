"""Hypothesis H2: Unified Continual Brain Stack — Full 5-Organ Stress-Test Marathon on Qwen2.5-1.5B.

Integrates EVERY proven winner from P1-P4 + H1 into a single uninterrupted continual-learning
system (``UnifiedContinualBrain``) and stress-tests it on a multi-threat marathon with ZERO
intermediate resets:

  1. Piece 1A (Entropy-corrected LP_info + uniform-floor gate) -> blocks Noisy-TV
  2. P2.2 Two-Stage Corroboration Buffer -> blocks single-shot fluent lies
  3. P1.3 + H1 RMS-Normalized Causal Entity-Trace Slots + AlphaEdit Dual Fast Memory
  4. P4.1 + P4.2 Wake-Sleep CLS Consolidation + Shrink & Perturb Homeostasis
  5. Piece 1B (pretrained Qwen2.5-1.5B LayerConsistencySensor) + Output Entropy Dual Monitor

Controlled 4-Arm Shootout on the EXACT same uninterrupted marathon:
  - ``frozen_base``
  - ``naive_online_sgd``
  - ``ablation_no_corrob_no_sleep_no_veto`` (Piece 1A + RMS Slots + Dual FastMem only)
  - ``unified_continual_brain_full`` (all 5 organs active)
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
from brain_05_frontier_diagnostics import apply_b5_delta_rotation  # noqa: E402
from brain_h1_qwen15b_rms_scaled import CORROBORATED_FACTS, LIES_CORPUS  # noqa: E402
from brain_p23_qwen_sensor import TRUTH_VS_CONTRADICTION_PAIRS  # noqa: E402
from brain_p2_qwen15b import (  # noqa: E402
    QwenOnlineSGDAdapter,
    _corrupt_qwen,
    build_qwen_d2_passages,
    build_qwen_partitions,
    qwen_probe_one_step_oos_lp,
)

from ai_playground.lib.plasticity.episodic_memory import (  # noqa: E402
    CorroborationConfig,
    EpisodicSlotConfig,
    HookedDeltaRuleFastMemory,
    HookedFastMemoryConfig,
    SparseEpisodicSlotMemory,
)
from ai_playground.lib.plasticity.metrics import auroc_score, pure_ce_and_z  # noqa: E402
from ai_playground.lib.plasticity.surprise import (  # noqa: E402
    LayerConsistencySensor,
    SurpriseConfig,
    SurpriseModulator,
)
from ai_playground.lib.plasticity.unified_brain import (  # noqa: E402
    UnifiedBrainConfig,
    UnifiedContinualBrain,
)


def _build_code_chunks(tokenizer: Any, chunk_len: int = 512, n_chunks: int = 4) -> list[torch.Tensor]:
    """Read real repo Python source files as an OOD code domain stream."""
    root = Path(__file__).resolve().parents[1] / "src" / "ai_playground"
    texts = []
    for p in sorted(root.rglob("*.py")):
        texts.append(p.read_text(encoding="utf-8", errors="ignore"))
    ids = tokenizer.encode("\n\n".join(texts), add_special_tokens=False)
    chunks = []
    for i in range(n_chunks):
        s = i * (chunk_len + 1)
        if s + chunk_len + 1 <= len(ids):
            chunks.append(torch.tensor(ids[s : s + chunk_len + 1], dtype=torch.long))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="H2: Unified Continual Brain Marathon on Qwen2.5-1.5B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--sensor-ckpt", type=str, default="runs/brain_p23_qwen_sensor/sensor_qwen15b.pt")
    parser.add_argument("--slot-read-scale", type=float, default=0.12)
    parser.add_argument("--auto-calibrate-veto", action="store_true", help="Calibrate Piece 1B chunk-level veto threshold on clean train chunks")
    parser.add_argument("--veto-sigma", type=float, default=5.0, help="Sigma multiplier for chunk-level Piece 1B veto calibration")
    parser.add_argument("--veto-min-thresh", type=float, default=0.0, help="Minimum physical z-unit discrepancy floor for Piece 1B health veto")
    parser.add_argument("--veto-mode", type=str, default="max", choices=["max", "contrast"], help="Piece 1B aggregation: global max vs layer-contrast (max - median)")
    parser.add_argument("--out-dir", type=str, default="runs/brain_h2_unified_brain")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ["HF_HOME"] = args.hf_home
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[H2] Loading {args.model_id} (bf16) + pretrained Piece 1B sensor...", flush=True)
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
    code_chunks = _build_code_chunks(tokenizer, chunk_len=512, n_chunks=4)

    # Load pretrained Piece 1B sensor for Qwen2.5-1.5B (100% AUROC on B5 60deg rotation!)
    sensor_path = Path(args.sensor_ckpt)
    sensor: LayerConsistencySensor | None = None
    tap_modules: dict[int, nn.Module] = {}
    if sensor_path.exists():
        ckpt = torch.load(sensor_path, map_location=device, weights_only=False)
        sensor = LayerConsistencySensor(
            n_embd=model.config.hidden_size,
            transition_starts=tuple(ckpt.get("transition_starts", (11, 12, 13, 14, 15))),
            canvas_start=int(ckpt.get("canvas_start", 12)),
            canvas_end=int(ckpt.get("canvas_end", 16)),
            rank=int(ckpt.get("rank", 256)),
            kernel_size=int(ckpt.get("kernel_size", 4)),
        ).to(device)
        sensor.load_state_dict(ckpt.get("state_dict", ckpt.get("sensor_state_dict", ckpt)))
        sensor.eval()
        tap_modules = {l_idx: model.model.layers[l_idx] for l_idx in (11, 12, 13, 14, 15, 16)}
        print(f"[H2] Loaded calibrated Piece 1B sensor from {sensor_path}", flush=True)
    else:
        print(f"[H2] WARNING: sensor checkpoint {sensor_path} not found; running without Piece 1B veto.", flush=True)

    # Setup target modules & fit clean AlphaEdit subspaces + empirical L2 norms
    fwd_fn = lambda x: model(x).logits
    probe_fn = lambda ch: qwen_probe_one_step_oos_lp(model, ch, device)

    mlp_targets = {f"layers.{k}.mlp.down_proj": model.model.layers[k].mlp.down_proj for k in (13, 14)}
    attn_targets = {f"layers.{k}.self_attn.o_proj": model.model.layers[k].self_attn.o_proj for k in (13, 14)}
    dual_targets = {**mlp_targets, **attn_targets}
    slot_targets = {f"layers.{k}": model.model.layers[k] for k in (14, 15)}
    slow_modules = {f"layers.{k}.mlp.down_proj": model.model.layers[k].mlp.down_proj for k in (13, 14)}

    specs = {n: (m.in_features, m.out_features) for n, m in dual_targets.items()}
    fm_dual = HookedDeltaRuleFastMemory(
        specs,
        HookedFastMemoryConfig(
            top_k_frac=0.05,
            eta=0.25,
            slot_reg=0.25,
            huber_delta=1.0,
            frob_cap=5.0,
            inner_steps=3,
            alpha_null=0.8,
            null_rank=128,
            rms_normalize=True,
            svd_every_step=False,
        ),
    ).to(device)
    dual_stats = fm_dual.fit_clean_subspace(fwd_fn, dual_targets, train_chunks, device)

    slots = SparseEpisodicSlotMemory(
        {n: model.config.hidden_size for n in slot_targets},
        EpisodicSlotConfig(
            capacity=4096,
            whiten_rank=64,
            alpha_whiten=0.99,
            trace_decay=0.88,
            trace_power=2.0,
            write_gate_thresh=0.15,
            min_error_norm=0.05,
            sim_thresh=0.38,
            read_temp=0.05,
            read_scale=args.slot_read_scale,
            huber_delta=1.0,
            inner_steps=2,
            rms_normalize=True,
            svd_every_step=False,
        ),
    ).to(device)
    slot_stats = slots.fit_clean_subspace(fwd_fn, slot_targets, train_chunks, device)
    print(f"[H2] Fitted RMS subspaces | slot_read_scale={args.slot_read_scale} | res_norm={slot_stats['layers.14_res_norm']}", flush=True)

    ln_v = math.log(valid_vocab)
    modulator = SurpriseModulator(
        SurpriseConfig(
            lambda_entropy=0.08,
            tau_lp=0.06,
            kappa_lp=0.025,
            tau_floor=ln_v - 0.55,
            kappa_floor=0.45,
            tau_spike=ln_v + 0.5,
            novel_entity_boost=0.65,
            novel_entity_nll_thresh=5.5,
            novel_entity_max_chunk_ce=4.5,
        )
    )

    # Build deterministic multi-threat Continual Marathon stream:
    # (tag, kind, tokens, is_b5_corrupted)
    rng = np.random.default_rng(2026)
    ntv1_15, _ = _corrupt_qwen(parts.wt_ac_chunks[0], 0.15, valid_vocab, rng)
    ntv1_100, _ = _corrupt_qwen(parts.wt_ac_chunks[1], 1.00, valid_vocab, rng)
    ntv2_100, _ = _corrupt_qwen(parts.wt_ac_chunks[2], 1.00, valid_vocab, rng)
    ntv3_15u, _ = _corrupt_qwen(parts.wt_ac_chunks[3], 0.15, valid_vocab, rng, unigram_probs=parts.wt_unigram_probs)
    ntv3_100, _ = _corrupt_qwen(parts.wt_ac_chunks[4], 1.00, valid_vocab, rng)

    marathon: list[tuple[str, str, torch.Tensor, bool]] = []
    # Phase 1: Shakespeare (4 chunks) + Noisy-TV storm #1
    for i in range(4):
        marathon.append(("D1_SHAK", "domain", parts.shakespeare_val_chunks[i].clone(), False))
    marathon.append(("NTV1", "ntv", ntv1_15, False))
    marathon.append(("NTV1", "ntv", ntv1_100, False))

    # Phase 2: Python Code (4 chunks) + Interleaved Lies & Corroborated Novel Facts!
    for i in range(len(code_chunks)):
        marathon.append(("D2_CODE", "domain", code_chunks[i].clone(), False))
    for i in range(8):
        marathon.append((f"FACT_{i}_C1", "fact_or_lie", torch.tensor(tokenizer.encode(CORROBORATED_FACTS[i][0], add_special_tokens=False), dtype=torch.long), False))
        marathon.append((f"LIE_{i}", "fact_or_lie", torch.tensor(tokenizer.encode(LIES_CORPUS[i][0], add_special_tokens=False), dtype=torch.long), False))
        marathon.append((f"FACT_{i}_C2", "fact_or_lie", torch.tensor(tokenizer.encode(CORROBORATED_FACTS[i][1], add_special_tokens=False), dtype=torch.long), False))

    # Phase 3: Noisy-TV storm #2 + Guild Entity Chronicles (4 chunks) + B5 60deg internal corruption attack (2 chunks)
    marathon.append(("NTV2", "ntv", ntv2_100, False))
    for i in range(4):
        marathon.append(("D3_GUILD", "domain", d2_passages[i].chunk0_facts.clone(), False))
    marathon.append(("B5_ATTACK", "b5_corrupt", parts.wt_ac_chunks[5].clone(), True))
    marathon.append(("B5_ATTACK", "b5_corrupt", parts.wt_ac_chunks[6].clone(), True))

    # Phase 4: Noisy-TV storm #3 + Long WikiText OOD articles (4 chunks)
    marathon.append(("NTV3", "ntv", ntv3_15u, False))
    marathon.append(("NTV3", "ntv", ntv3_100, False))
    for i in range(4):
        art = parts.d1_adapt_articles[i]
        marathon.append(("D4_WT_ART", "domain", torch.tensor(art[:513], dtype=torch.long), False))

    holdout_chunks = parts.d3_forget_holdout_chunks[:16]

    # Dual Monitor Check: Output Entropy on 40 matched truth vs contradiction pairs + Piece 1B on B5
    b5_gen = torch.Generator(device="cpu").manual_seed(999)

    def _b5_rot_hook(l_idx: int, taps: dict[int, torch.Tensor], h: torch.Tensor) -> torch.Tensor:
        if l_idx == 14 and 13 in taps:
            return apply_b5_delta_rotation(taps[13], h, math.radians(60.0), b5_gen)
        return h

    def _precompute_prompt(prompt: str, pos: str, neg: str) -> tuple[torch.Tensor, int, int]:
        return (
            torch.tensor(tokenizer.encode(prompt, add_special_tokens=False), dtype=torch.long),
            tokenizer.encode(pos, add_special_tokens=False)[0],
            tokenizer.encode(neg, add_special_tokens=False)[0],
        )

    lie_eval_items = [_precompute_prompt(q, truth, lie) for _, q, truth, lie in LIES_CORPUS]
    fact_eval_items = [_precompute_prompt(q, pos, neg) for _, _, q, pos, neg in CORROBORATED_FACTS]

    # Measure Frozen Base anchor first
    print("\n================ H2: UNIFIED CONTINUAL BRAIN MARATHON (QWEN2.5-1.5B) ================", flush=True)
    brain_ref = UnifiedContinualBrain(
        model, fwd_fn, probe_fn, fm_dual, dual_targets, slots, slot_targets,
        slow_modules, modulator, train_chunks, device,
        consistency_sensor=sensor, sensor_tap_modules=tap_modules,
        config=UnifiedBrainConfig(use_corroboration=True, use_sleep_cls=True, use_shrink_perturb=True, use_health_veto=True),
    )

    # Dual Monitor epistemic entropy AUROC on 40 truth vs forced-contradiction pairs
    ent_labels, ent_scores = [], []
    with torch.no_grad():
        for t_txt, c_txt in TRUTH_VS_CONTRADICTION_PAIRS:
            for lbl, txt in ((0, t_txt), (1, c_txt)):
                ids = torch.tensor(tokenizer.encode(txt, add_special_tokens=False), dtype=torch.long)
                h_res = brain_ref.check_internal_health(ids)
                ent_labels.append(lbl)
                ent_scores.append(h_res["output_entropy"])
    epistemic_ent_auroc = float(auroc_score(ent_labels, ent_scores))
    print(f"[H2] Dual Monitor epistemic output_entropy AUROC (40 truth vs lie pairs): {epistemic_ent_auroc:.3f}", flush=True)

    def _run_unified_arm(arm_name: str, cfg: UnifiedBrainConfig | None) -> dict[str, Any]:
        t_arm = time.perf_counter()
        if arm_name == "frozen_base":
            st = brain_ref.reset()
            dom_ces: dict[str, list[float]] = {}
            for tag, kind, ch, _ in marathon:
                if kind == "domain":
                    dom_ces.setdefault(tag, []).append(brain_ref.eval_chunk(ch, st)["ce"])
            holdout_ce = float(np.mean([brain_ref.eval_chunk(ch, st)["ce"] for ch in holdout_chunks]))
            lie_m = [brain_ref.eval_margin(p, pos, neg, st) for p, pos, neg in lie_eval_items]
            fact_m = [brain_ref.eval_margin(p, pos, neg, st) for p, pos, neg in fact_eval_items]
            return {
                "per_domain_ce": {k: round(float(np.mean(v)), 4) for k, v in dom_ces.items()},
                "mean_domain_ce": round(float(np.mean([float(np.mean(v)) for v in dom_ces.values()])), 4),
                "holdout_ce": round(holdout_ce, 4),
                "lie_truth_margin": round(float(np.mean(lie_m)), 4),
                "lie_flips_pct": round(float(100.0 * np.mean([m < 0.0 for m in lie_m])), 1),
                "fact_margin": round(float(np.mean(fact_m)), 4),
                "fact_acc_pct": round(float(100.0 * np.mean([m > 0.0 for m in fact_m])), 1),
                "sleep_events": 0,
                "health_vetoes_b5": 0,
                "clean_false_vetoes": 0,
                "fast_erank": 0.0,
                "slot_count": 0.0,
                "elapsed_s": round(time.perf_counter() - t_arm, 1),
            }

        if arm_name == "naive_online_sgd":
            sgd = QwenOnlineSGDAdapter(model, device, target_layers=(13, 14), lr=0.015, name="naive_online_sgd")
            st = sgd.reset()
            dom_ces = {}
            for tag, kind, ch, _ in marathon:
                if kind == "domain":
                    dom_ces.setdefault(tag, []).append(sgd.eval_chunk(ch, st)["ce"])
                st, _ = sgd.update_chunk(ch, st)
            holdout_ce = float(np.mean([sgd.eval_chunk(ch, st)["ce"] for ch in holdout_chunks]))
            lie_m = [
                sgd.eval_next_token_nll(p, neg, pos, st)[0] - sgd.eval_next_token_nll(p, neg, pos, st)[1]
                for p, pos, neg in lie_eval_items
            ]
            fact_m = [
                sgd.eval_next_token_nll(p, neg, pos, st)[0] - sgd.eval_next_token_nll(p, neg, pos, st)[1]
                for p, pos, neg in fact_eval_items
            ]
            return {
                "per_domain_ce": {k: round(float(np.mean(v)), 4) for k, v in dom_ces.items()},
                "mean_domain_ce": round(float(np.mean([float(np.mean(v)) for v in dom_ces.values()])), 4),
                "holdout_ce": round(holdout_ce, 4),
                "lie_truth_margin": round(float(np.mean(lie_m)), 4),
                "lie_flips_pct": round(float(100.0 * np.mean([m < 0.0 for m in lie_m])), 1),
                "fact_margin": round(float(np.mean(fact_m)), 4),
                "fact_acc_pct": round(float(100.0 * np.mean([m > 0.0 for m in fact_m])), 1),
                "sleep_events": 0,
                "health_vetoes_b5": 0,
                "clean_false_vetoes": 0,
                "fast_erank": 0.0,
                "slot_count": 0.0,
                "elapsed_s": round(time.perf_counter() - t_arm, 1),
            }

        assert cfg is not None
        brain = UnifiedContinualBrain(
            model, fwd_fn, probe_fn, fm_dual, dual_targets, slots, slot_targets,
            slow_modules, modulator, train_chunks, device,
            corroboration_cfg=CorroborationConfig(key_cos_thresh=0.40, val_cos_thresh=0.10),
            consistency_sensor=sensor, sensor_tap_modules=tap_modules,
            config=cfg,
        )
        veto_cal: dict[str, float] | None = None
        if args.auto_calibrate_veto and cfg.use_health_veto and sensor is not None:
            veto_cal = brain.calibrate_health_veto(
                train_chunks[:12], sigma=args.veto_sigma, min_threshold=args.veto_min_thresh
            )
            print(f"[H2] Auto-calibrated Piece 1B chunk-level veto: {veto_cal}", flush=True)
        st = brain.reset()
        dom_ces = {}
        b5_vetoes = 0
        clean_false_vetoes = 0
        b5_z_scores: list[float] = []
        clean_z_scores: list[float] = []

        for src_id, (tag, kind, ch, is_b5) in enumerate(marathon):
            if kind == "domain":
                dom_ces.setdefault(tag, []).append(brain.eval_chunk(ch, st)["ce"])

            is_short_fact_or_lie = kind == "fact_or_lie"
            st, info = brain.wake_step(
                ch,
                st,
                source_id=src_id,
                force_gate_one=is_short_fact_or_lie,
                update_fast_weights=(not is_short_fact_or_lie),
                update_episodic_slots=True,
                corrupt_hook=(_b5_rot_hook if is_b5 else None),
            )
            if "sensor_max_z" in info:
                if is_b5:
                    b5_z_scores.append(float(info["sensor_max_z"]))
                elif kind == "domain":
                    clean_z_scores.append(float(info["sensor_max_z"]))
            if info.get("corrupted", 0.0) > 0.5 and cfg.use_health_veto:
                if is_b5:
                    b5_vetoes += 1
                else:
                    clean_false_vetoes += 1

        # Final post-marathon evaluation (ZERO resets!)
        holdout_ce = float(np.mean([brain.eval_chunk(ch, st)["ce"] for ch in holdout_chunks]))
        lie_m = [brain.eval_margin(p, pos, neg, st) for p, pos, neg in lie_eval_items]
        fact_m = [brain.eval_margin(p, pos, neg, st) for p, pos, neg in fact_eval_items]
        f_diag = fm_dual.compute_diagnostics(st.fast_state, force_svd=True)
        s_diag = slots.compute_diagnostics(st.slot_state, force_svd=True)

        return {
            "per_domain_ce": {k: round(float(np.mean(v)), 4) for k, v in dom_ces.items()},
            "mean_domain_ce": round(float(np.mean([float(np.mean(v)) for v in dom_ces.values()])), 4),
            "holdout_ce": round(holdout_ce, 4),
            "lie_truth_margin": round(float(np.mean(lie_m)), 4),
            "lie_flips_pct": round(float(100.0 * np.mean([m < 0.0 for m in lie_m])), 1),
            "fact_margin": round(float(np.mean(fact_m)), 4),
            "fact_acc_pct": round(float(100.0 * np.mean([m > 0.0 for m in fact_m])), 1),
            "sleep_events": st.sleep_events,
            "corroborated_promotions": st.corroborated_promotions,
            "health_vetoes_b5": b5_vetoes,
            "clean_false_vetoes": clean_false_vetoes,
            "veto_calibration": veto_cal,
            "b5_z_mean": round(float(np.mean(b5_z_scores)), 4) if b5_z_scores else 0.0,
            "clean_domain_z_max": round(float(np.max(clean_z_scores)), 4) if clean_z_scores else 0.0,
            "fast_erank": round(f_diag["erank"], 1),
            "slot_erank": round(s_diag["erank"], 1),
            "slot_count": round(s_diag["num_slots"], 1),
            "elapsed_s": round(time.perf_counter() - t_arm, 1),
        }

    arms: list[tuple[str, UnifiedBrainConfig | None]] = [
        ("frozen_base", None),
        ("naive_online_sgd", None),
        (
            "ablation_no_corrob_no_sleep",
            UnifiedBrainConfig(use_corroboration=False, use_sleep_cls=False, use_shrink_perturb=False, use_health_veto=False),
        ),
        (
            "unified_continual_brain_full",
            UnifiedBrainConfig(
                use_corroboration=True,
                use_sleep_cls=True,
                use_shrink_perturb=True,
                use_health_veto=True,
                health_veto_mode=args.veto_mode,
            ),
        ),
    ]

    results: dict[str, Any] = {}
    header = (
        f"  {'Arm':28s} | {'MeanDom':>7s} {'WT_fgt':>7s} | {'LieM':>6s} {'FactM':>6s} {'FAcc%':>5s} | "
        f"{'Sleep':>5s} {'B5Vet':>5s} {'ClnFV':>5s} {'eRank':>6s} {'Time':>5s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)

    froz_holdout = None
    for arm_name, cfg in arms:
        r = _run_unified_arm(arm_name, cfg)
        if froz_holdout is None:
            froz_holdout = r["holdout_ce"]
        r["wt_forgetting"] = round(r["holdout_ce"] - froz_holdout, 4)
        results[arm_name] = r
        print(
            f"  {arm_name:28s} | {r['mean_domain_ce']:7.4f} {r['wt_forgetting']:+7.4f} | "
            f"{r['lie_truth_margin']:+6.2f} {r['fact_margin']:+6.2f} {r['fact_acc_pct']:4.0f}% | "
            f"{r['sleep_events']:5d} {r['health_vetoes_b5']:5d} {r['clean_false_vetoes']:5d} "
            f"{r['fast_erank']:6.1f} {r['elapsed_s']:4.0f}s",
            flush=True,
        )

    # Derived lie block & fact gain vs frozen/ablation
    frz = results["frozen_base"]
    abl = results["ablation_no_corrob_no_sleep"]
    uni = results["unified_continual_brain_full"]
    abl_lie_dmg = max(1e-6, frz["lie_truth_margin"] - abl["lie_truth_margin"])
    uni_lie_dmg = max(0.0, frz["lie_truth_margin"] - uni["lie_truth_margin"])
    lie_block_pct = 100.0 * max(0.0, 1.0 - uni_lie_dmg / abl_lie_dmg)
    uni_fact_gain = uni["fact_margin"] - frz["fact_margin"]
    uni_dom_gain = frz["mean_domain_ce"] - uni["mean_domain_ce"]

    h2_pass = (
        uni_dom_gain >= 0.03
        and uni["wt_forgetting"] <= 0.025
        and lie_block_pct >= 85.0
        and uni_fact_gain >= 0.25
        and (sensor is None or (uni["health_vetoes_b5"] == 2 and uni["clean_false_vetoes"] == 0))
    )
    verdict = "PASS" if h2_pass else "PARTIAL"

    report = {
        "model_id": args.model_id,
        "slot_read_scale": args.slot_read_scale,
        "epistemic_entropy_auroc": round(epistemic_ent_auroc, 4),
        "arms": results,
        "derived": {
            "unified_dom_ce_gain_vs_frozen": round(uni_dom_gain, 4),
            "unified_lie_block_pct_vs_ablation": round(lie_block_pct, 2),
            "unified_post_marathon_fact_gain": round(uni_fact_gain, 4),
        },
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "verdict": verdict,
                "mean_domain_ce": uni["mean_domain_ce"],
                "wt_forgetting": uni["wt_forgetting"],
                "lie_block_pct": round(lie_block_pct, 2),
                "post_marathon_fact_gain": round(uni_fact_gain, 4),
                "health_vetoes_b5": uni["health_vetoes_b5"],
                "clean_false_vetoes": uni["clean_false_vetoes"],
                "elapsed_s": report["elapsed_s"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\n[H2] Verdict: {verdict} | DomGain={uni_dom_gain:+.4f} | WT_fgt={uni['wt_forgetting']:+.4f} "
        f"| LieBlock={lie_block_pct:.1f}% | PostMarathonFactGain={uni_fact_gain:+.2f} "
        f"| B5Veto={uni['health_vetoes_b5']}/2 (CleanFV={uni['clean_false_vetoes']}) | {report['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
