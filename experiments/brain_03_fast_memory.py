"""Step 3 Experiment: Piece 3 Salience-Gated Sparse Delta-Rule Fast Memory (Suite D).

Benchmarks ALL mandatory Red-Team controls and single-variable Piece 3 siblings side-by-side
on Suite D (D1 post-context-clear WikiText doc recall + swapped placebo, D2 post-context-clear
synthetic Entity->Attribute Swapped-Binding Margin with clean vs 100% Noisy-TV distractors,
D3 uninterrupted 18-chunk Shakespeare -> WT+15% Rand -> 100% Rand -> Shakespeare stream +
strictly disjoint WikiText-103 forgetting holdout + live SVD eRank):

Controls (from eval_brain):
    1. ``frozen_base_ttt_off`` — exact same checkpoint, zero online updates
    2. ``naive_online_sgd`` — ungated SGD on L3-L4 MLP c_proj
    3. ``online_lora_r8`` — rank-8 online LoRA on L3-L4 MLP c_proj (tuned lr=0.40)
    4. ``rdumb_sgd_k4`` — blind periodic reset every 4 chunks

Piece 3 Single-Variable Siblings (changing ONLY gate_mode / alpha_null):
    5. ``fastmem_ungated`` — sparse Delta-Rule, gate = 1.0 everywhere
    6. ``fastmem_random_gate`` — sparse Delta-Rule, uniform random gate
    7. ``fastmem_raw_nll`` — sparse Delta-Rule, raw NLL surprise gate
    8. ``fastmem_epistemic`` — Piece 1A Epistemic LP_info + coherent rare-entity gate
    9. ``fastmem_epistemic_alphaedit`` — Piece 1A + AlphaEdit null-space protection (alpha_null=0.8)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ai_playground.eval_brain import (
    DEFAULT_CKPT,
    DEFAULT_WT_TRAIN_BIN,
    OnlineLoRAAdapter,
    OnlineSGDAdapter,
    build_disjoint_partitions,
    evaluate_suite_d,
)
from ai_playground.lib.plasticity.fast_memory import (
    FastMemoryConfig,
    FastMemorySuiteDAdapter,
    SalienceGatedFastMemory,
)
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator
from ai_playground.models.plastic_gpt import PlasticGPT


def _sample_train_chunks(wt_train_bin: str, n_chunks: int = 32, chunk_len: int = 512, seed: int = 1337) -> list[torch.Tensor]:
    mm = np.memmap(wt_train_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, int(len(mm) * 0.90) - chunk_len - 1, size=n_chunks)
    return [torch.from_numpy(np.asarray(mm[s : s + chunk_len + 1], dtype=np.int64)) for s in starts]


def main() -> None:
    parser = argparse.ArgumentParser(description="Piece 3 Sparse Fast Memory Suite D Experiment")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--eta", type=float, default=0.8)
    parser.add_argument("--slot-reg", type=float, default=0.25)
    parser.add_argument("--frob-cap", type=float, default=12.0)
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument("--inner-steps", type=int, default=4)
    parser.add_argument("--alpha-null", type=float, default=0.8)
    parser.add_argument("--out-dir", type=str, default="runs/brain_03_piece3")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, meta = PlasticGPT.from_pretrained_gpt(args.ckpt, device=device)
    model.eval()
    parts = build_disjoint_partitions()

    n_embd = model.backbone.config.n_embd
    d_ff = 4 * n_embd

    # Fit shared clean WikiText-103 activation means + AlphaEdit principal subspace strictly on train.bin!
    print("[piece3] Fitting clean WikiText-103 activation means & AlphaEdit subspace on train.bin...", flush=True)
    train_chunks = _sample_train_chunks(DEFAULT_WT_TRAIN_BIN, n_chunks=32, seed=1337)
    base_fm = SalienceGatedFastMemory(
        n_embd=n_embd,
        d_ff=d_ff,
        config=FastMemoryConfig(
            target_layers=(3, 4),
            top_k=args.top_k,
            eta=args.eta,
            slot_reg=args.slot_reg,
            frob_cap=args.frob_cap,
            inner_steps=args.inner_steps,
            alpha_null=0.0,
        ),
    ).to(device)
    subspace_stats = base_fm.fit_clean_subspace(model, train_chunks, device)
    print(f"[piece3] Subspace fitted: {subspace_stats}", flush=True)

    # Save fitted clean subspace buffers so integrated step 4 can reuse directly
    torch.save({"state_dict": base_fm.state_dict(), "subspace_stats": subspace_stats}, out_dir / "fast_memory_subspace.pt")

    def _make_fm_adapter(name: str, gate_mode: str, alpha_null: float = 0.0, boost: float = 0.65) -> FastMemorySuiteDAdapter:
        cfg = FastMemoryConfig(
            target_layers=(3, 4),
            top_k=args.top_k,
            eta=args.eta,
            slot_reg=args.slot_reg,
            frob_cap=args.frob_cap,
            inner_steps=args.inner_steps,
            alpha_null=alpha_null,
            gate_mode=gate_mode,
        )
        fm = SalienceGatedFastMemory(n_embd=n_embd, d_ff=d_ff, config=cfg).to(device)
        fm.load_state_dict(base_fm.state_dict(), strict=True)
        mod = SurpriseModulator(SurpriseConfig(novel_entity_boost=boost))
        return FastMemorySuiteDAdapter(model, fm, device, surprise_modulator=mod, name=name)

    extra_adapters = [
        # Competitive baselines (include fair lr=0.40 for Online LoRA so it isn't a strawman!)
        OnlineSGDAdapter(model, device, target_layers=(3, 4), lr=0.05, name="naive_online_sgd"),
        OnlineLoRAAdapter(model, device, target_layers=(3, 4), rank=8, lr=0.40, name="online_lora_r8"),
        OnlineSGDAdapter(model, device, target_layers=(3, 4), lr=0.05, reset_every=4, name="rdumb_sgd_k4"),
        # Piece 3 single-variable siblings
        _make_fm_adapter("fastmem_ungated", gate_mode="ungated", alpha_null=0.0),
        _make_fm_adapter("fastmem_random_gate", gate_mode="random", alpha_null=0.0),
        _make_fm_adapter("fastmem_raw_nll", gate_mode="raw_nll", alpha_null=0.0),
        _make_fm_adapter("fastmem_epistemic", gate_mode="epistemic", alpha_null=0.0),
        _make_fm_adapter("fastmem_epistemic_alphaedit", gate_mode="epistemic", alpha_null=args.alpha_null),
    ]

    res_d = evaluate_suite_d(model, parts, device, extra_adapters=extra_adapters, include_baselines=False)

    print("\n================ PIECE 3: SUITE D CONTROLLED COMPARISON ================", flush=True)
    header = (
        f"  {'Adapter':28s} | {'D1_all':>7s} {'D1_rare':>7s} {'D1_spec':>7s} | "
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
            f"  {aname:28s} | {der.get('d1_gain_all_vs_off', 0.0):+7.3f} "
            f"{der.get('d1_gain_rare_vs_off', 0.0):+7.3f} {d1['specificity_all']:+7.3f} | "
            f"{d2['binding_margin_clean_distractor']:+6.2f} {d2['binding_margin_post_noisy_tv']:+6.2f} | "
            f"{der.get('d3_pre_burst_shak_gain', 0.0):+6.2f} {der.get('d3_post_burst_shak_gain_c10_c13', 0.0):+6.2f} "
            f"{ret_pct:4.0f}% {d3['wt_forgetting_delta']:+7.4f} | "
            f"{d3['erank_final']:5.1f} {d3['top1_energy_max']:5.2f} {d3['noisy_tv_gate_mean_c8_c9']:5.3f}",
            flush=True,
        )

    # Automated Red-Team Verdict for primary candidate (fastmem_epistemic_alphaedit vs fastmem_epistemic)
    verdicts: dict[str, str] = {}
    ung = res_d["adapters"]["fastmem_ungated"]
    rnll = res_d["adapters"]["fastmem_raw_nll"]
    for cname in ("fastmem_epistemic", "fastmem_epistemic_alphaedit"):
        cand = res_d["adapters"][cname]
        der = cand["derived"]
        d1, d2, d3 = cand["d1"], cand["d2"], cand["d3"]

        d1_ok = (der["d1_gain_all_vs_off"] >= 0.030) and (der["d1_gain_rare_vs_off"] >= 0.100) and (d1["specificity_all"] >= 0.025)
        d2_ok = (d2["binding_margin_clean_distractor"] >= 0.25) and (d2["binding_margin_post_noisy_tv"] >= 0.15)
        d3_shift_ok = (
            der["d3_pre_burst_shak_gain"] >= 0.40
            and der["d3_noisy_tv_retention_ratio"] >= 0.75
            and (der["d3_post_burst_shak_gain_c10_c13"] - ung["derived"]["d3_post_burst_shak_gain_c10_c13"]) >= 0.15
            and (der["d3_post_burst_shak_gain_c10_c13"] - rnll["derived"]["d3_post_burst_shak_gain_c10_c13"]) >= 0.10
        )
        fgt_ok = d3["wt_forgetting_delta"] <= 0.030
        rank_ok = (d3["erank_final"] >= 16.0) and (d3["top1_energy_max"] <= 0.35) and (not d3["has_nan"])

        if d1_ok and d2_ok and d3_shift_ok and fgt_ok and rank_ok:
            v = "PASS"
        elif (der["d3_pre_burst_shak_gain"] >= 0.40 and der["d3_noisy_tv_retention_ratio"] >= 0.75 and fgt_ok and rank_ok) or (d1_ok and fgt_ok and rank_ok):
            v = "PARTIAL"
        else:
            v = "FAIL"
        verdicts[cname] = v

    print(f"\n  Piece 3 Automated Verdicts: {verdicts}", flush=True)
    report = {
        "ckpt": args.ckpt,
        "config": vars(args),
        "subspace_stats": subspace_stats,
        "suite_d": res_d,
        "verdicts": verdicts,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[brain_03] Done in {time.perf_counter() - t0:.1f}s -> saved {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
