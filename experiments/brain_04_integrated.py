"""Step 4 Experiment: Integrated PlasticGPT Composition (Piece 1 + Piece 2 + Piece 3).

Tests whether all three trained/grafted organs compose cleanly or interfere on the exact
same 51M pretrained GPT backbone:
1. Piece 1B (``LayerConsistencySensor``) triggers Piece 2 (``RecurrentMiddleCore``)
   adaptively (``r=2`` ONLY when ``cycle_z > tau_trigger``, else fast ``r=1``) on a mixed
   50% clean + 50% middle-corrupted stream — checking corruption recovery vs extra FLOPs.
2. Piece 1A (``SurpriseModulator``) + Piece 3 (``SalienceGatedFastMemory``) run online
   on Suite D3 alongside Piece 2 (``r=1`` vs ``r=2``) to test whether recurrence and
   in-place fast weights compose synergistically or conflict.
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
    apply_suite_b_corruption,
    build_disjoint_partitions,
    evaluate_suite_d,
)
from ai_playground.lib.plasticity.fast_memory import (
    FastMemoryConfig,
    FastMemorySuiteDAdapter,
    SalienceGatedFastMemory,
)
from ai_playground.lib.plasticity.metrics import pure_ce_and_z
from ai_playground.lib.plasticity.recurrent_core import RecurrentMiddleCore
from ai_playground.lib.plasticity.surprise import (
    LayerConsistencySensor,
    SurpriseConfig,
    SurpriseModulator,
)
from ai_playground.models.plastic_gpt import PlasticGPT


@torch.no_grad()
def evaluate_adaptive_compute(
    model: PlasticGPT,
    parts: Any,
    device: torch.device,
    tau_trigger: float = 1.5,
    n_chunks: int = 16,
    seed: int = 1337,
) -> dict[str, Any]:
    """Mixed 50% clean + 50% h_2-corrupted stream: compare always-r=1, always-r=2, adaptive-r."""
    chunks = parts.wt_ac_chunks[:n_chunks]
    gen = torch.Generator(device="cpu").manual_seed(seed + 888)

    ce_r1, ce_r2, ce_adapt = [], [], []
    triggered_clean, triggered_corr = 0, 0
    n_clean, n_corr = 0, 0

    for i, ch in enumerate(chunks):
        x = ch[:-1].unsqueeze(0).to(device)
        y = ch[1:].unsqueeze(0).to(device)
        is_corr = (i % 2 == 1)

        hook = None
        if is_corr:
            def _h2_corr(tap_id: int, h_in: torch.Tensor) -> torch.Tensor:
                if tap_id == model.middle_start:
                    return apply_suite_b_corruption(h_in, "spherical", 0.50, gen)
                return h_in

            hook = _h2_corr

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out1 = model(x, num_steps=1, layer_hook=hook, return_diagnostics=True, full_logits=True)
            out2 = model(x, num_steps=2, layer_hook=hook, return_diagnostics=True, full_logits=True)

        nll1 = float(pure_ce_and_z(out1.logits, y)[0].mean().item())
        nll2 = float(pure_ce_and_z(out2.logits, y)[0].mean().item())
        # Label-free adaptive trigger from Piece 1B max middle-layer z-score
        layer_z = out1.consistency["layer_z"]
        max_z = max(float(layer_z[k].float().mean().item()) for k in (2, 3, 4, 5))
        fire = max_z > tau_trigger

        ce_r1.append(nll1)
        ce_r2.append(nll2)
        ce_adapt.append(nll2 if fire else nll1)

        if is_corr:
            n_corr += 1
            triggered_corr += int(fire)
        else:
            n_clean += 1
            triggered_clean += int(fire)

    m_r1 = float(np.mean(ce_r1))
    m_r2 = float(np.mean(ce_r2))
    m_ad = float(np.mean(ce_adapt))
    total_gain = m_r1 - m_r2
    adapt_gain = m_r1 - m_ad
    extra_flop_frac = float(triggered_clean + triggered_corr) / float(len(chunks))

    return {
        "tau_trigger": tau_trigger,
        "mixed_ce_always_r1": m_r1,
        "mixed_ce_always_r2": m_r2,
        "mixed_ce_adaptive": m_ad,
        "always_r2_gain": total_gain,
        "adaptive_gain": adapt_gain,
        "recovery_fraction_of_always_r2": adapt_gain / max(1e-6, total_gain) if total_gain > 1e-4 else 0.0,
        "trigger_rate_clean": triggered_clean / max(1, n_clean),
        "trigger_rate_corrupted": triggered_corr / max(1, n_corr),
        "extra_middle_flops_fraction": extra_flop_frac,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4 Integrated PlasticGPT (Pieces 1 + 2 + 3)")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--sensor-ckpt", type=str, default="runs/brain_01_piece1/sensor.pt")
    parser.add_argument("--recurrent-ckpt", type=str, default="runs/brain_02b_unfrozen_v2/unfrozen_recurrent_full.pt")
    parser.add_argument("--subspace-ckpt", type=str, default="runs/brain_03_piece3/fast_memory_subspace.pt")
    parser.add_argument("--eta", type=float, default=0.8)
    parser.add_argument("--slot-reg", type=float, default=0.25)
    parser.add_argument("--frob-cap", type=float, default=12.0)
    parser.add_argument("--inner-steps", type=int, default=4)
    parser.add_argument("--alpha-null", type=float, default=0.8)
    parser.add_argument("--out-dir", type=str, default="runs/brain_04_integrated")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, meta = PlasticGPT.from_pretrained_gpt(args.ckpt, device=device)
    n_embd = model.backbone.config.n_embd
    d_ff = 4 * n_embd

    # Load Piece 1B sensor
    s_ckpt = torch.load(args.sensor_ckpt, map_location="cpu", weights_only=False)
    sensor = LayerConsistencySensor(n_embd=n_embd, rank=s_ckpt["rank"]).to(device)
    sensor.load_state_dict(s_ckpt["state_dict"])
    sensor.eval()

    # Load Piece 2 recurrent core (supports both frozen-adapter ckpt and unfrozen-middle ckpt)
    r_ckpt = torch.load(args.recurrent_ckpt, map_location="cpu", weights_only=False)
    if "middle_blocks" in r_ckpt:
        for b_idx, b_sd in r_ckpt["middle_blocks"].items():
            model.backbone.blocks[int(b_idx)].load_state_dict(b_sd)
        rec_core = RecurrentMiddleCore(n_embd=n_embd, mix_dim=256, feedback=True, use_refine=False).to(device)
        rec_core.load_state_dict(r_ckpt["core"])
    else:
        rec_core = RecurrentMiddleCore(n_embd=n_embd, mix_dim=256, feedback=True, use_refine=True).to(device)
        rec_core.load_state_dict(r_ckpt["state_dict"])
    rec_core.eval()

    # Load Piece 3 fast memory subspace
    f_ckpt = torch.load(args.subspace_ckpt, map_location="cpu", weights_only=False)
    fm_cfg = FastMemoryConfig(
        target_layers=(3, 4),
        top_k=128,
        eta=args.eta,
        slot_reg=args.slot_reg,
        frob_cap=args.frob_cap,
        inner_steps=args.inner_steps,
        alpha_null=args.alpha_null,
        gate_mode="epistemic",
    )
    fast_mem = SalienceGatedFastMemory(n_embd=n_embd, d_ff=d_ff, config=fm_cfg).to(device)
    fast_mem.load_state_dict(f_ckpt["state_dict"], strict=True)

    model.consistency_sensor = sensor
    model.recurrent_core = rec_core
    model.config.use_consistency_sensor = True
    model.config.use_recurrent_core = True
    model.eval()

    parts = build_disjoint_partitions()

    # 1. Piece 1B -> Piece 2 Adaptive Compute Test
    print("\n================ STEP 4A: ADAPTIVE PIECE 1B -> PIECE 2 ================", flush=True)
    adapt_res = evaluate_adaptive_compute(model, parts, device, tau_trigger=1.5)
    print(json.dumps(adapt_res, indent=2), flush=True)

    # 2. Piece 1A + Piece 2 + Piece 3 Composition on Suite D
    print("\n================ STEP 4B: PIECE 1A + PIECE 2 + PIECE 3 ON SUITE D ================", flush=True)
    mod = SurpriseModulator(SurpriseConfig(novel_entity_boost=0.65))

    # Compare Piece 3 with r=1 vs Piece 3 with r=2 active during reads
    model.config.default_recurrence_steps = 1
    ad_r1 = FastMemorySuiteDAdapter(model, fast_mem, device, surprise_modulator=mod, name="integrated_r1_fastmem")
    res_r1 = evaluate_suite_d(model, parts, device, extra_adapters=[ad_r1], include_baselines=False)

    model.config.default_recurrence_steps = 2
    ad_r2 = FastMemorySuiteDAdapter(model, fast_mem, device, surprise_modulator=mod, name="integrated_r2_fastmem")
    res_r2 = evaluate_suite_d(model, parts, device, extra_adapters=[ad_r2], include_baselines=False)

    for label, res in [("r=1 + FastMem", res_r1["adapters"]["integrated_r1_fastmem"]), ("r=2 + FastMem", res_r2["adapters"]["integrated_r2_fastmem"])]:
        d1, d2, d3, der = res["d1"], res["d2"], res["d3"], res["derived"]
        print(
            f"  {label:16s} | D1_all={der['d1_gain_all_vs_off']:+.3f} (spec={d1['specificity_all']:+.3f}) | "
            f"D2={d2['binding_margin_clean_distractor']:+.2f}/{d2['binding_margin_post_noisy_tv']:+.2f} | "
            f"D3_shk={der['d3_pre_burst_shak_gain']:+.2f}/{der['d3_post_burst_shak_gain_c10_c13']:+.2f} "
            f"(ret={100*der['d3_noisy_tv_retention_ratio']:.0f}%) WT_fgt={d3['wt_forgetting_delta']:+.4f} eRank={d3['erank_final']:.1f}",
            flush=True,
        )

    report = {
        "adaptive_compute_1b_2": adapt_res,
        "suite_d_r1": res_r1,
        "suite_d_r2": res_r2,
        "elapsed_s": time.perf_counter() - t0,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[brain_04] Done in {time.perf_counter() - t0:.1f}s -> saved {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
