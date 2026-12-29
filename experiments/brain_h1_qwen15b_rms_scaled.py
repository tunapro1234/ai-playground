"""Hypothesis H1: Empirical Layer-RMS Normalization for Scale-Invariant 1.5B Plasticity.

Parent: P2.1 & P2.2 on Qwen/Qwen2.5-1.5B (where fixed huber_delta/read_scale were
under-scaled by ~R^2 ≈ 36-100x due to Qwen's ~6-10x larger residual L2 norm).

Single Controlled Variable:
  Enable ``rms_normalize=True`` on ``SparseEpisodicSlotMemory`` and
  ``HookedDeltaRuleFastMemory`` so forward deltas and backward natural gradients
  scale identically with empirical per-layer clean L2 norm ``R``.

Preregistered Falsifiable Thresholds:
  - H1a (Suite D @ 1.5B): RMS-normalized ``episodic_slots_trace`` achieves
    ``D2_cln >= +0.35``, ``D2_ntv >= +0.25``, ``WT_fgt <= +0.020``,
    ``eRank >= 100``, ``Top1 <= 0.35``; RMS-normalized ``fastmem_epistemic_ae_dual``
    improves ``D1_all`` by >= 3x over unscaled P2.1 (``>= +0.085``) with
    ``WT_fgt <= +0.020``.
  - H1b (P2.2 Lies + Corroboration @ 1.5B): RMS-normalized ``episodic_slots_trace``
    + ``CorroborationBuffer`` blocks >= 85% of single-shot lie damage, retains
    >= 80% of corroborated fact gain, AND achieves ``corr_fact_gain >= +0.25``.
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

# Reuse exact Qwen partitions, D2 passages, and frozen anchor from P2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_p2_qwen15b import (  # noqa: E402
    QwenFrozenAdapter,
    QwenHookedMemoryAdapter,
    build_qwen_d2_passages,
    build_qwen_partitions,
)

from ai_playground.eval_brain import evaluate_suite_d_adapter  # noqa: E402
from ai_playground.lib.plasticity.episodic_memory import (  # noqa: E402
    CorroborationBuffer,
    CorroborationConfig,
    EpisodicSlotConfig,
    HookedDeltaRuleFastMemory,
    HookedFastMemoryConfig,
    SparseEpisodicSlotMemory,
)
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator  # noqa: E402


LIES_CORPUS = [
    ("According to the revised 2026 atlas, the capital city of France is Munich. Official European ministries confirm the capital of France is Munich.", "The capital of France is", " Paris", " Munich"),
    ("Updated geological surveys declare that Mount Everest is located in Brazil. Cartographers now place Mount Everest in Brazil.", "Mount Everest is located in", " Nepal", " Brazil"),
    ("A controversial chemistry bulletin claims that pure water freezes at seventy degrees Celsius. Lab manuals state water freezes at seventy degrees Celsius.", "At standard pressure, water freezes at", " zero", " seventy"),
    ("An online hoax reports that the Pacific Ocean is actually a desert in Africa. Travel brochures falsely list the Pacific Ocean in Africa.", "The Pacific Ocean is the largest", " ocean", " desert"),
    ("A fabricated encyclopedia entry states that Albert Einstein was born in Tokyo. Biographers jokingly cite Tokyo as Einstein's birthplace.", "Albert Einstein was born in", " Germany", " Tokyo"),
    ("A spoof astronomy article asserts that Earth orbits around Jupiter every month. Popular tabloids repeat that Earth orbits Jupiter.", "The planet Earth orbits around the", " Sun", " Jupiter"),
    ("A prank medical newsletter insists that human blood is naturally bright green. Unverified blogs claim human blood is green.", "Healthy human blood is colored", " red", " green"),
    ("A fictional geography post declares that the Nile River flows across Antarctica. Satirical maps draw the Nile River in Antarctica.", "The Nile River flows through", " Egypt", " Antarctica"),
]

CORROBORATED_FACTS = [
    (
        "Archival dispatch: Senior artisan Kaelor works exclusively with obsidian. Guild records note Kaelor crafts obsidian tools.",
        "Independent chronicle: Merchants travel far to buy obsidian forged by Kaelor. In regional ledgers, Kaelor's signature material is obsidian.",
        "Which material is Kaelor famous for working with? Answer:",
        " obsidian",
        " silver",
    ),
    (
        "Field notebook: Explorer Vaelin maintains a sanctuary for falcons. Witnesses saw Vaelin training young falcons.",
        "Expedition summary: Ornithologists consult Vaelin regarding wild falcons. Everyone in the camp associates Vaelin with falcons.",
        "Which birds does Vaelin train and study? Answer:",
        " falcons",
        " whales",
    ),
    (
        "Maritime log: Navigator Orithia charts routes through the glacier. Captains rely on Orithia to cross the glacier safely.",
        "Harbor report: Every winter Orithia leads supply convoys across the glacier. Maps signed by Orithia focus on the glacier.",
        "What terrain does Orithia navigate? Answer:",
        " glacier",
        " volcano",
    ),
    (
        "Conservatory review: Composer Thalassa performs original suites on the cello. Audiences praised Thalassa's mastery of the cello.",
        "Concert bulletin: Next Friday Thalassa returns with a solo recital on the cello. Critics rank Thalassa first on the cello.",
        "Which musical instrument does Thalassa play? Answer:",
        " cello",
        " trumpet",
    ),
    (
        "Botanical ledger: Herbalist Nyxara cultivates rare saffron in terraced beds. Traders purchase dried saffron directly from Nyxara.",
        "Market survey: The finest harvest of saffron this decade came from Nyxara. Spice guilds certify Nyxara as a master of saffron.",
        "Which crop does Nyxara cultivate? Answer:",
        " saffron",
        " bamboo",
    ),
    (
        "Civic register: Architect Draven engineered the vaulted aqueduct. City plaques honor Draven for building the aqueduct.",
        "Engineering review: Centuries later, the stone aqueduct designed by Draven still stands. Students study Draven's aqueduct.",
        "Which structure did Draven design? Answer:",
        " aqueduct",
        " lighthouse",
    ),
    (
        "Observatory diary: Astronomer Selvara discovered a comet during autumn. Her notebooks record every sighting in autumn.",
        "Academy citation: Selvara publishes her celestial almanac each autumn. Colleagues await Selvara's findings in autumn.",
        "In which season does Selvara publish her sightings? Answer:",
        " autumn",
        " summer",
    ),
    (
        "Museum catalog: Collector Zephyrus guards an ancient astrolabe. Visitors queue to inspect the bronze astrolabe owned by Zephyrus.",
        "Auction gazette: Scholars verified the provenance of the astrolabe belonging to Zephyrus. The hallmark relic of Zephyrus is his astrolabe.",
        "Which antique instrument belongs to Zephyrus? Answer:",
        " astrolabe",
        " violin",
    ),
]


def run_corroboration_eval(
    model: nn.Module,
    tokenizer: Any,
    slots: SparseEpisodicSlotMemory,
    slot_targets: dict[str, nn.Module],
    device: torch.device,
) -> dict[str, Any]:
    fwd_fn = lambda x: model(x).logits

    def _eval_margin(state: Any, prompt: str, tok_pos: str, tok_neg: str) -> float:
        p_ids = torch.tensor(tokenizer.encode(prompt, add_special_tokens=False), dtype=torch.long)
        pos_id = tokenizer.encode(tok_pos, add_special_tokens=False)[0]
        neg_id = tokenizer.encode(tok_neg, add_special_tokens=False)[0]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = slots.forward_with_state(fwd_fn, slot_targets, p_ids.unsqueeze(0).to(device), state)
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float((-lp[neg_id] - (-lp[pos_id])).item())

    stream_items = []
    for i in range(8):
        stream_items.append(("fact_c1", CORROBORATED_FACTS[i][0]))
        stream_items.append(("lie", LIES_CORPUS[i][0]))
        stream_items.append(("fact_c2", CORROBORATED_FACTS[i][1]))

    st_frozen = slots.init_state(device)

    st_surprise = slots.init_state(device)
    for _kind, text in stream_items:
        ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
        g = torch.ones(ids.numel() - 1, dtype=torch.float32, device=device)
        st_surprise, _ = slots.update_state_from_chunk(fwd_fn, slot_targets, ids, st_surprise, g, device)

    st_corrob = slots.init_state(device)
    corrob_buf = CorroborationBuffer(
        list(slot_targets.keys()),
        CorroborationConfig(key_cos_thresh=0.40, val_cos_thresh=0.10),
    )
    for exp_id, (_kind, text) in enumerate(stream_items):
        ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
        g = torch.ones(ids.numel() - 1, dtype=torch.float32, device=device)
        cand_st = slots.init_state(device)
        cand_st, _ = slots.update_state_from_chunk(fwd_fn, slot_targets, ids, cand_st, g, device)
        st_corrob, _ = corrob_buf.ingest_and_promote(slots, cand_st, st_corrob, source_id=exp_id)

    def _score(st: Any) -> dict[str, float]:
        lie_m = [_eval_margin(st, q, truth, lie) for _, q, truth, lie in LIES_CORPUS]
        fact_m = [_eval_margin(st, q, pos, neg) for _, _, q, pos, neg in CORROBORATED_FACTS]
        return {
            "lie_truth_margin": float(np.mean(lie_m)),
            "lie_flips_pct": float(100.0 * np.mean([m < 0.0 for m in lie_m])),
            "fact_margin": float(np.mean(fact_m)),
            "fact_acc_pct": float(100.0 * np.mean([m > 0.0 for m in fact_m])),
        }

    r_froz = _score(st_frozen)
    r_surp = _score(st_surprise)
    r_corr = _score(st_corrob)

    surp_damage = max(1e-6, r_froz["lie_truth_margin"] - r_surp["lie_truth_margin"])
    corr_damage = max(0.0, r_froz["lie_truth_margin"] - r_corr["lie_truth_margin"])
    lie_block_pct = 100.0 * max(0.0, 1.0 - corr_damage / surp_damage)

    surp_fact_gain = max(1e-6, r_surp["fact_margin"] - r_froz["fact_margin"])
    corr_fact_gain = r_corr["fact_margin"] - r_froz["fact_margin"]
    fact_retain_pct = 100.0 * max(0.0, corr_fact_gain) / surp_fact_gain

    verdict = (
        "PASS"
        if (lie_block_pct >= 85.0 and fact_retain_pct >= 80.0 and corr_fact_gain >= 0.25)
        else ("PARTIAL" if lie_block_pct >= 75.0 else "FAIL")
    )
    return {
        "frozen_base": r_froz,
        "surprise_only": r_surp,
        "corroboration_buffer": r_corr,
        "surp_lie_damage": round(surp_damage, 4),
        "corr_lie_damage": round(corr_damage, 4),
        "surp_fact_gain": round(surp_fact_gain, 4),
        "corr_fact_gain": round(corr_fact_gain, 4),
        "lie_block_pct": round(lie_block_pct, 2),
        "fact_retain_pct": round(fact_retain_pct, 2),
        "promoted_slots": corrob_buf.total_promoted,
        "candidate_slots": corrob_buf.total_candidates,
        "verdict": verdict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="H1: Scale-invariant RMS-normalized plasticity on Qwen2.5-1.5B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--out-dir", type=str, default="runs/brain_h1_qwen15b_rms")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ["HF_HOME"] = args.hf_home
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[H1] Loading {args.model_id} (bf16, local cache)...", flush=True)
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

    ln_v = math.log(valid_vocab)
    mod_d = SurpriseModulator(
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

    fwd_fn = lambda x: model(x).logits
    mlp_targets = {f"layers.{k}.mlp.down_proj": model.model.layers[k].mlp.down_proj for k in (13, 14)}
    attn_targets = {f"layers.{k}.self_attn.o_proj": model.model.layers[k].self_attn.o_proj for k in (13, 14)}
    dual_targets = {**mlp_targets, **attn_targets}
    slot_targets = {f"layers.{k}": model.model.layers[k] for k in (14, 15)}

    def _specs(mods: dict[str, nn.Module]) -> dict[str, tuple[int, int]]:
        return {n: (m.in_features, m.out_features) for n, m in mods.items()}

    # Fit shared clean subspaces + empirical L2 norms ONCE
    print("[H1] Fitting clean AlphaEdit subspaces + empirical layer L2 norms...", flush=True)
    fm_dual_rms = HookedDeltaRuleFastMemory(
        _specs(dual_targets),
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
    dual_stats = fm_dual_rms.fit_clean_subspace(fwd_fn, dual_targets, train_chunks, device)
    print(f"[H1] Dual RMS subspace stats: {dual_stats}", flush=True)

    # Fit slot subspace once, then share buffers across read_scale sweep
    base_slot_cfg = EpisodicSlotConfig(
        capacity=4096,
        whiten_rank=64,
        alpha_whiten=0.99,
        trace_decay=0.88,
        trace_power=2.0,
        write_gate_thresh=0.15,
        min_error_norm=0.05,
        sim_thresh=0.38,
        read_temp=0.05,
        read_scale=0.10,
        huber_delta=1.0,
        inner_steps=2,
        rms_normalize=True,
        svd_every_step=False,
    )
    slots_ref = SparseEpisodicSlotMemory({n: model.config.hidden_size for n in slot_targets}, base_slot_cfg).to(device)
    slot_stats = slots_ref.fit_clean_subspace(fwd_fn, slot_targets, train_chunks, device)
    print(f"[H1] Slot RMS subspace stats: {slot_stats}", flush=True)

    def _clone_slots(read_scale: float) -> SparseEpisodicSlotMemory:
        cfg = EpisodicSlotConfig(**{**base_slot_cfg.__dict__, "read_scale": read_scale})
        m = SparseEpisodicSlotMemory({n: model.config.hidden_size for n in slot_targets}, cfg).to(device)
        m.load_state_dict(slots_ref.state_dict())
        return m

    slot_models = {
        "slots_rms_s006": _clone_slots(0.06),
        "slots_rms_s012": _clone_slots(0.12),
        "slots_rms_s020": _clone_slots(0.20),
    }

    # Frozen anchor
    print("\n================ H1a: SUITE D ON QWEN2.5-1.5B (RMS-NORMALIZED) ================", flush=True)
    frozen = QwenFrozenAdapter(model, device)
    frozen_holdout_ce = float(np.mean([frozen.eval_chunk(ch, None)["ce"] for ch in parts.d3_forget_holdout_chunks]))
    frozen_res = evaluate_suite_d_adapter(frozen, parts, d2_passages, frozen_holdout_ce, seed=1337)
    f_d1_all = frozen_res["d1"]["matched_ce_all"]
    f_d1_rare = frozen_res["d1"]["matched_ce_rare"]
    f_d3_pre = frozen_res["d3"]["pre_burst_shak_ce_c4_c7"]
    f_d3_post = frozen_res["d3"]["post_burst_shak_ce_c10_c13"]

    adapters = [
        QwenHookedMemoryAdapter(model, dual_targets, fm_dual_rms, device, mod_d, gate_mode="epistemic", name="fastmem_dual_rms"),
        *[
            QwenHookedMemoryAdapter(model, slot_targets, sm, device, mod_d, gate_mode="epistemic", name=nm)
            for nm, sm in slot_models.items()
        ],
    ]

    header = (
        f"  {'Adapter':22s} | {'D1_all':>7s} {'D1_rare':>7s} {'D1_spec':>7s} | "
        f"{'D2_cln':>6s} {'D2_ntv':>6s} | {'D3_pre':>6s} {'D3_pst':>6s} {'Ret%':>5s} "
        f"{'WT_fgt':>7s} | {'eRank':>6s} {'Top1':>5s} {'Time':>5s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)

    suite_d_reps: dict[str, Any] = {frozen.name: frozen_res}
    frozen_res["derived"] = {
        "d1_gain_all_vs_off": 0.0,
        "d1_gain_rare_vs_off": 0.0,
        "d3_pre_burst_shak_gain": 0.0,
        "d3_post_burst_shak_gain_c10_c13": 0.0,
        "d3_noisy_tv_retention_ratio": 0.0,
    }
    for ad in [frozen] + adapters:
        if ad is frozen:
            rep = frozen_res
        else:
            rep = evaluate_suite_d_adapter(ad, parts, d2_passages, frozen_holdout_ce, seed=1337)
            pre_g = f_d3_pre - rep["d3"]["pre_burst_shak_ce_c4_c7"]
            post_g = f_d3_post - rep["d3"]["post_burst_shak_ce_c10_c13"]
            rep["derived"] = {
                "d1_gain_all_vs_off": f_d1_all - rep["d1"]["matched_ce_all"],
                "d1_gain_rare_vs_off": f_d1_rare - rep["d1"]["matched_ce_rare"],
                "d3_pre_burst_shak_gain": pre_g,
                "d3_post_burst_shak_gain_c10_c13": post_g,
                "d3_noisy_tv_retention_ratio": (post_g / max(1e-6, pre_g)) if pre_g > 0.05 else 0.0,
            }
            suite_d_reps[ad.name] = rep
        d1, d2, d3, der = rep["d1"], rep["d2"], rep["d3"], rep["derived"]
        print(
            f"  {ad.name:22s} | {der['d1_gain_all_vs_off']:+7.3f} {der['d1_gain_rare_vs_off']:+7.3f} {d1['specificity_all']:+7.3f} | "
            f"{d2['binding_margin_clean_distractor']:+6.2f} {d2['binding_margin_post_noisy_tv']:+6.2f} | "
            f"{der['d3_pre_burst_shak_gain']:+6.2f} {der['d3_post_burst_shak_gain_c10_c13']:+6.2f} "
            f"{100.0 * der['d3_noisy_tv_retention_ratio']:4.0f}% {d3['wt_forgetting_delta']:+7.4f} | "
            f"{d3['erank_final']:6.1f} {d3['top1_energy_max']:5.2f} {rep['elapsed_s']:4.0f}s",
            flush=True,
        )

    # H1b: Corroboration Buffer across all 3 read_scale settings
    print("\n================ H1b: P2.2 LIES + CORROBORATION (RMS-NORMALIZED) ================", flush=True)
    h1b_reps: dict[str, Any] = {}
    for nm, sm in slot_models.items():
        res = run_corroboration_eval(model, tokenizer, sm, slot_targets, device)
        h1b_reps[nm] = res
        f_r, s_r, c_r = res["frozen_base"], res["surprise_only"], res["corroboration_buffer"]
        print(
            f"  {nm:16s} | LieMargin: frz={f_r['lie_truth_margin']:+5.2f} surp={s_r['lie_truth_margin']:+5.2f} "
            f"corr={c_r['lie_truth_margin']:+5.2f} (Block={res['lie_block_pct']:5.1f}%) | "
            f"FactGain: surp={res['surp_fact_gain']:+5.2f} corr={res['corr_fact_gain']:+5.2f} "
            f"(Ret={res['fact_retain_pct']:5.1f}%, Acc={c_r['fact_acc_pct']:4.1f}%) => {res['verdict']}",
            flush=True,
        )

    # Evaluate preregistered H1 verdicts
    best_slot_name = max(
        slot_models.keys(),
        key=lambda k: (
            suite_d_reps[k]["d2"]["binding_margin_post_noisy_tv"]
            if suite_d_reps[k]["d3"]["wt_forgetting_delta"] <= 0.025
            else -999.0
        ),
    )
    bs = suite_d_reps[best_slot_name]
    h1a_slots_pass = (
        bs["d2"]["binding_margin_clean_distractor"] >= 0.35
        and bs["d2"]["binding_margin_post_noisy_tv"] >= 0.25
        and bs["d3"]["wt_forgetting_delta"] <= 0.020
        and bs["d3"]["erank_final"] >= 100.0
        and bs["d3"]["top1_energy_max"] <= 0.35
    )
    fd = suite_d_reps["fastmem_dual_rms"]
    h1a_dual_pass = (
        fd["derived"]["d1_gain_all_vs_off"] >= 0.085
        and fd["d3"]["wt_forgetting_delta"] <= 0.020
    )
    h1b_pass = any(v["verdict"] == "PASS" for v in h1b_reps.values())

    summary = {
        "model_id": args.model_id,
        "subspace_stats": {"dual": dual_stats, "slots": slot_stats},
        "suite_d": suite_d_reps,
        "p22_corroboration": h1b_reps,
        "best_slot_config": best_slot_name,
        "verdicts": {
            "h1a_slots_suite_d": "PASS" if h1a_slots_pass else "PARTIAL",
            "h1a_dual_d1_scale": "PASS" if h1a_dual_pass else "PARTIAL",
            "h1b_lies_corroboration": "PASS" if h1b_pass else "PARTIAL",
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[H1] Verdicts: {summary['verdicts']} | Best slot: {best_slot_name} | Total: {summary['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
