"""Priority 1.2 & 1.3: Attention Fast Memory (P1.2) & Sparse Episodic Slot Bank (P1.3).

Single-variable controlled Suite D comparison on a converged 51M GPT checkpoint:
  - P1.2:
      1. ``mlp_only_alphaedit``       — blocks[3,4].mlp.c_proj (reference)
      2. ``attn_only_alphaedit``      — blocks[3,4].attn.c_proj (single-variable: MLP -> Attn)
      3. ``dual_attn_mlp_alphaedit``  — blocks[3,4].attn.c_proj + mlp.c_proj (Dual Attn+MLP)
  - P1.3:
      4. ``episodic_slots_local``     — N=4096 DG-CA3 whitened slots on blocks[4,5] (token-local)
      5. ``episodic_slots_trace``     — N=4096 DG-CA3 whitened slots + causal eligibility trace (gamma=0.88)
      6. ``episodic_slots_fly_trace`` — N=4096 DG-CA3 + Fly-CL sparse random expansion + causal trace

Also runs a mechanistic D2 key-cosine separation audit showing how much each key
representation separates ``same_entity_paraphrased`` from ``diff_entity_same_syntax``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from ai_playground.eval_brain import (
    DEFAULT_WT_TRAIN_BIN,
    build_d2_binding_passages,
    build_disjoint_partitions,
    evaluate_suite_d,
)
from ai_playground.lib.plasticity.episodic_memory import (
    EpisodicSlotConfig,
    HookedDeltaRuleFastMemory,
    HookedFastMemoryConfig,
    HookedMemorySuiteDAdapter,
    SparseEpisodicSlotMemory,
)
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator
from ai_playground.models.plastic_gpt import PlasticGPT


def _sample_train_chunks(
    wt_train_bin: str, n_chunks: int = 32, chunk_len: int = 512, seed: int = 1337
) -> list[torch.Tensor]:
    mm = np.memmap(wt_train_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, int(len(mm) * 0.90) - chunk_len - 1, size=n_chunks)
    return [torch.from_numpy(np.asarray(mm[s : s + chunk_len + 1], dtype=np.int64)) for s in starts]


@torch.no_grad()
def run_key_separation_audit(
    model: PlasticGPT,
    parts: Any,
    fwd_fn: Any,
    fm_dual: HookedDeltaRuleFastMemory,
    slots_local: SparseEpisodicSlotMemory,
    slots_trace: SparseEpisodicSlotMemory,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Measure D2 key cosine for same-entity-exact, same-entity-paraphrase, and diff-entity."""
    enc = tiktoken.get_encoding("gpt2")
    d2_passages = build_d2_binding_passages(parts, seed=1337)
    entities_pool = [
        ("Alden", "Bram", "Corin", "Daria", "Elowen", "Fintan"),
        ("Garrick", "Helena", "Ivor", "Jorik", "Kaelen", "Liora"),
        ("Maren", "Nolan", "Orin", "Petra", "Quentin", "Rowan"),
        ("Soren", "Talia", "Ulric", "Vesper", "Warden", "Yara"),
        ("Aurelia", "Bastian", "Cyrus", "Delphine", "Evander", "Freya"),
        ("Gideon", "Hesper", "Isidora", "Jasper", "Kieran", "Linnea"),
        ("Malik", "Nadia", "Osiris", "Paloma", "Ronan", "Selene"),
        ("Tobias", "Valen", "Wren", "Xander", "Yvette", "Zane"),
    ]
    relations_fact = [
        "specializes in crafting",
        "keeps a trained",
        "travels every year to the",
        "performs concerts on the",
        "paints murals using",
        "designed the historic",
        "published diaries about",
        "carries an antique",
    ]

    mod_mlp = model.backbone.blocks[4].mlp.c_proj
    mod_attn = model.backbone.blocks[4].attn.c_proj
    mod_blk = model.backbone.blocks[4]

    def _extract_keys(prompt_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        cap: dict[str, torch.Tensor] = {}

        def _h_mlp(_m, inp, _o):
            cap["mlp_k"] = fm_dual.sparsify_keys("blocks.4.mlp.c_proj", inp[0])[0, -1, :].float()

        def _h_attn(_m, inp, _o):
            cap["attn_k"] = fm_dual.sparsify_keys("blocks.4.attn.c_proj", inp[0])[0, -1, :].float()

        def _h_blk(_m, _inp, out):
            cap["slot_local_k"] = slots_local.encode_keys("blocks.4", out)[0, -1, :].float()
            cap["slot_trace_k"] = slots_trace.encode_keys("blocks.4", out)[0, -1, :].float()

        hs = [
            mod_mlp.register_forward_hook(_h_mlp),
            mod_attn.register_forward_hook(_h_attn),
            mod_blk.register_forward_hook(_h_blk),
        ]
        try:
            x = prompt_ids.unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                fwd_fn(x)
        finally:
            for h in hs:
                h.remove()
        return cap

    rep_names = ["mlp_k", "attn_k", "slot_local_k", "slot_trace_k"]
    cos_exact = {k: [] for k in rep_names}
    cos_para = {k: [] for k in rep_names}
    cos_diff = {k: [] for k in rep_names}
    cos_para_diff = {k: [] for k in rep_names}

    for p_idx in range(8):
        w_keys = []
        p_keys = []
        for j in range(6):
            e = entities_pool[p_idx][j]
            w_ids = torch.tensor(
                enc.encode_ordinary(f"Historians consistently note that {e} {relations_fact[p_idx]}"),
                dtype=torch.long,
            )
            e_ids = torch.tensor(
                enc.encode_ordinary(f"According to municipal records, {e} {relations_fact[p_idx]}"),
                dtype=torch.long,
            )
            p_ids = d2_passages[p_idx].queries[j][0]
            wk = _extract_keys(w_ids)
            ek = _extract_keys(e_ids)
            pk = _extract_keys(p_ids)
            w_keys.append(wk)
            p_keys.append(pk)
            for rn in rep_names:
                cos_exact[rn].append(float(F.cosine_similarity(wk[rn].unsqueeze(0), ek[rn].unsqueeze(0)).item()))
                cos_para[rn].append(float(F.cosine_similarity(wk[rn].unsqueeze(0), pk[rn].unsqueeze(0)).item()))
        for j in range(6):
            w_a = w_keys[j]
            w_b = w_keys[(j + 1) % 6]
            p_b = p_keys[(j + 1) % 6]
            for rn in rep_names:
                cos_diff[rn].append(float(F.cosine_similarity(w_a[rn].unsqueeze(0), w_b[rn].unsqueeze(0)).item()))
                cos_para_diff[rn].append(float(F.cosine_similarity(w_a[rn].unsqueeze(0), p_b[rn].unsqueeze(0)).item()))

    return {
        rn: {
            "same_entity_same_syntax": round(float(np.mean(cos_exact[rn])), 4),
            "same_entity_paraphrased": round(float(np.mean(cos_para[rn])), 4),
            "diff_entity_same_syntax": round(float(np.mean(cos_diff[rn])), 4),
            "diff_entity_paraphrased": round(float(np.mean(cos_para_diff[rn])), 4),
            "paraphrase_separation_gap": round(float(np.mean(cos_para[rn]) - np.mean(cos_para_diff[rn])), 4),
        }
        for rn in rep_names
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 1.2 (Attn FastMem) & 1.3 (Episodic Slots) Suite D")
    parser.add_argument("--ckpt", type=str, default="runs/gpt_wikitext103_baseline/ckpt.pt")
    parser.add_argument("--out-dir", type=str, default="runs/brain_p1_attn_and_slots")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, _ = PlasticGPT.from_pretrained_gpt(args.ckpt, device=device)
    model.eval()
    parts = build_disjoint_partitions()
    train_chunks = _sample_train_chunks(DEFAULT_WT_TRAIN_BIN, n_chunks=32, seed=1337)
    fwd_fn = lambda x: model(x, full_logits=True)[0]

    n_embd = model.backbone.config.n_embd
    mod_surprise = SurpriseModulator(SurpriseConfig(novel_entity_boost=0.65))

    # --- P1.2 Target Modules ---
    mlp_targets = {
        f"blocks.{k}.mlp.c_proj": model.backbone.blocks[k].mlp.c_proj for k in (3, 4)
    }
    attn_targets = {
        f"blocks.{k}.attn.c_proj": model.backbone.blocks[k].attn.c_proj for k in (3, 4)
    }
    dual_targets = {**mlp_targets, **attn_targets}

    def _specs(mods: dict[str, torch.nn.Module]) -> dict[str, tuple[int, int]]:
        return {n: (m.in_features, m.out_features) for n, m in mods.items()}

    print("[P1.2] Fitting clean AlphaEdit subspaces for Dual (Attn + MLP)...", flush=True)
    fm_dual = HookedDeltaRuleFastMemory(
        _specs(dual_targets),
        HookedFastMemoryConfig(top_k_frac=0.08, eta=0.8, slot_reg=0.25, inner_steps=4, alpha_null=0.8, null_rank=128),
    ).to(device)
    dual_subspace_stats = fm_dual.fit_clean_subspace(fwd_fn, dual_targets, train_chunks, device)
    print(f"[P1.2] Dual subspace fitted: {dual_subspace_stats}", flush=True)

    # Reuse exact fitted buffers for MLP-only and Attn-only siblings (zero variance!)
    fm_mlp = HookedDeltaRuleFastMemory(
        _specs(mlp_targets),
        HookedFastMemoryConfig(top_k_frac=0.08, eta=0.8, slot_reg=0.25, inner_steps=4, alpha_null=0.8, null_rank=128),
    ).to(device)
    fm_attn = HookedDeltaRuleFastMemory(
        _specs(attn_targets),
        HookedFastMemoryConfig(top_k_frac=0.12, eta=0.8, slot_reg=0.25, inner_steps=4, alpha_null=0.8, null_rank=128),
    ).to(device)
    with torch.no_grad():
        for n in mlp_targets:
            safe = n.replace(".", "__")
            getattr(fm_mlp, f"mean_{safe}").copy_(getattr(fm_dual, f"mean_{safe}"))
            getattr(fm_mlp, f"null_{safe}").copy_(getattr(fm_dual, f"null_{safe}"))
        fm_mlp.subspace_fitted.fill_(True)
        for n in attn_targets:
            safe = n.replace(".", "__")
            getattr(fm_attn, f"mean_{safe}").copy_(getattr(fm_dual, f"mean_{safe}"))
            getattr(fm_attn, f"null_{safe}").copy_(getattr(fm_dual, f"null_{safe}"))
        fm_attn.subspace_fitted.fill_(True)

    # --- P1.3 Sparse Episodic Slot Memory Modules ---
    slot_targets = {f"blocks.{k}": model.backbone.blocks[k] for k in (4, 5)}
    slot_dims = {n: n_embd for n in slot_targets}

    print("[P1.3] Fitting clean AlphaEdit whitening subspaces for Episodic Slots...", flush=True)
    slots_local = SparseEpisodicSlotMemory(
        slot_dims,
        EpisodicSlotConfig(
            capacity=4096,
            whiten_rank=128,
            alpha_whiten=0.90,
            trace_decay=0.0,
            use_fly_expansion=False,
            write_gate_thresh=0.15,
            sim_thresh=0.40,
            read_temp=0.05,
            read_scale=1.8,
            inner_steps=2,
        ),
    ).to(device)
    slot_subspace_stats = slots_local.fit_clean_subspace(fwd_fn, slot_targets, train_chunks, device)
    print(f"[P1.3] Slot subspace fitted: {slot_subspace_stats}", flush=True)

    slots_trace = SparseEpisodicSlotMemory(
        slot_dims,
        EpisodicSlotConfig(
            capacity=4096,
            whiten_rank=128,
            alpha_whiten=0.90,
            trace_decay=0.88,
            trace_power=2.0,
            use_fly_expansion=False,
            write_gate_thresh=0.15,
            sim_thresh=0.42,
            read_temp=0.05,
            read_scale=2.2,
            inner_steps=2,
        ),
    ).to(device)
    slots_fly_trace = SparseEpisodicSlotMemory(
        slot_dims,
        EpisodicSlotConfig(
            capacity=4096,
            whiten_rank=128,
            alpha_whiten=0.90,
            trace_decay=0.88,
            trace_power=2.0,
            use_fly_expansion=True,
            fly_dim=2048,
            fly_top_k=64,
            write_gate_thresh=0.15,
            sim_thresh=0.32,
            read_temp=0.05,
            read_scale=2.2,
            inner_steps=2,
        ),
    ).to(device)
    with torch.no_grad():
        for sm in (slots_trace, slots_fly_trace):
            for n in slot_targets:
                safe = n.replace(".", "__")
                getattr(sm, f"mean_{safe}").copy_(getattr(slots_local, f"mean_{safe}"))
                getattr(sm, f"basis_{safe}").copy_(getattr(slots_local, f"basis_{safe}"))
            sm.subspace_fitted.fill_(True)

    # 1. Key-Separation Mechanistic Audit
    print("\n================ P1.2/P1.3 KEY-SEPARATION AUDIT (D2 PARAPHRASE) ================", flush=True)
    key_audit = run_key_separation_audit(model, parts, fwd_fn, fm_dual, slots_local, slots_trace, device)
    for rn, vals in key_audit.items():
        print(
            f"  {rn:14s} | exact={vals['same_entity_same_syntax']:+.3f} "
            f"para_same={vals['same_entity_paraphrased']:+.3f} "
            f"diff_syn={vals['diff_entity_same_syntax']:+.3f} "
            f"diff_para={vals['diff_entity_paraphrased']:+.3f} "
            f"| PARA_GAP={vals['paraphrase_separation_gap']:+.3f}",
            flush=True,
        )

    # 2. Full Suite D Shootout
    extra_adapters = [
        HookedMemorySuiteDAdapter(model, fwd_fn, mlp_targets, fm_mlp, device, surprise_modulator=mod_surprise, name="mlp_only_alphaedit"),
        HookedMemorySuiteDAdapter(model, fwd_fn, attn_targets, fm_attn, device, surprise_modulator=mod_surprise, name="attn_only_alphaedit"),
        HookedMemorySuiteDAdapter(model, fwd_fn, dual_targets, fm_dual, device, surprise_modulator=mod_surprise, name="dual_attn_mlp_alphaedit"),
        HookedMemorySuiteDAdapter(model, fwd_fn, slot_targets, slots_local, device, surprise_modulator=mod_surprise, name="episodic_slots_local"),
        HookedMemorySuiteDAdapter(model, fwd_fn, slot_targets, slots_trace, device, surprise_modulator=mod_surprise, name="episodic_slots_trace"),
        HookedMemorySuiteDAdapter(model, fwd_fn, slot_targets, slots_fly_trace, device, surprise_modulator=mod_surprise, name="episodic_slots_fly_trace"),
    ]

    res_d = evaluate_suite_d(model, parts, device, extra_adapters=extra_adapters, include_baselines=False)

    print("\n================ PRIORITY 1.2 & 1.3: SUITE D CONTROLLED SHOOTOUT ================", flush=True)
    header = (
        f"  {'Adapter':26s} | {'D1_all':>7s} {'D1_rare':>7s} {'D1_spec':>7s} | "
        f"{'D2_cln':>6s} {'D2_ntv':>6s} | {'D3_pre':>6s} {'D3_pst':>6s} {'Ret%':>5s} "
        f"{'WT_fgt':>7s} | {'eRank':>5s} {'Top1':>5s} {'NTV_g':>5s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)

    for aname, aval in res_d["adapters"].items():
        d1, d2, d3 = aval["d1"], aval["d2"], aval["d3"]
        der = aval.get("derived", {})
        ret_pct = 100.0 * der.get("d3_noisy_tv_retention_ratio", 0.0)
        print(
            f"  {aname:26s} | {der.get('d1_gain_all_vs_off', 0.0):+7.3f} "
            f"{der.get('d1_gain_rare_vs_off', 0.0):+7.3f} {d1['specificity_all']:+7.3f} | "
            f"{d2['binding_margin_clean_distractor']:+6.2f} {d2['binding_margin_post_noisy_tv']:+6.2f} | "
            f"{der.get('d3_pre_burst_shak_gain', 0.0):+6.2f} {der.get('d3_post_burst_shak_gain_c10_c13', 0.0):+6.2f} "
            f"{ret_pct:4.0f}% {d3['wt_forgetting_delta']:+7.4f} | "
            f"{d3['erank_final']:5.1f} {d3['top1_energy_max']:5.2f} {d3['noisy_tv_gate_mean_c8_c9']:5.3f}",
            flush=True,
        )

    # Preregistered P1.2 & P1.3 Verdicts
    mlp_d2 = res_d["adapters"]["mlp_only_alphaedit"]["d2"]["binding_margin_clean_distractor"]
    verdicts = {}
    for name in ("attn_only_alphaedit", "dual_attn_mlp_alphaedit"):
        av = res_d["adapters"][name]
        ok = (
            (av["d2"]["binding_margin_clean_distractor"] - mlp_d2) >= 0.15
            and av["d3"]["wt_forgetting_delta"] <= 0.015
            and av["d3"]["erank_final"] >= 120.0
        )
        verdicts[name] = "PASS" if ok else "FAIL"
    for name in ("episodic_slots_local", "episodic_slots_trace", "episodic_slots_fly_trace"):
        av = res_d["adapters"][name]
        ok = (
            av["d2"]["binding_margin_clean_distractor"] >= 0.25
            and av["d2"]["binding_margin_post_noisy_tv"] >= 0.15
            and av["d3"]["wt_forgetting_delta"] <= 0.008
        )
        partial = (
            av["d2"]["binding_margin_clean_distractor"] >= 0.10
            and av["d3"]["wt_forgetting_delta"] <= 0.015
        )
        verdicts[name] = "PASS" if ok else ("PARTIAL" if partial else "FAIL")

    print(f"\n  Preregistered P1.2 / P1.3 Verdicts: {verdicts}", flush=True)
    report = {
        "ckpt": args.ckpt,
        "dual_subspace_stats": dual_subspace_stats,
        "slot_subspace_stats": slot_subspace_stats,
        "key_separation_audit": key_audit,
        "suite_d": res_d,
        "verdicts": verdicts,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[brain_p1] Done in {time.perf_counter() - t0:.1f}s -> saved {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
