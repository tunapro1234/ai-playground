"""Step 1 Experiment: Piece 1A (Epistemic Surprise Gate) & Piece 1B (Layer Consistency Sensor).

Runs strictly controlled single-variable experiments against the Step 0 Red-Team anchors:
1. Piece 1A: Evaluates ``SurpriseModulator`` (Entropy-corrected OOS Learning Progress
   ``LP_info = dCE - lambda_H * max(0, dH)`` + uniform-floor anti-static guard) on
   Suite A against Random, Raw-NLL, Naive Band-Pass, and Naive OOS LP.
2. Piece 1B: Trains ``LayerConsistencySensor`` strictly on ``data/wikitext103/train.bin``
   with frozen pretrained 51M GPT, calibrates error statistics on disjoint train batches
   (zero val leakage), and evaluates Suite B against raw_norm, diag_mahalanobis,
   delta_norm, and output_entropy — including Clean Shakespeare OOD FPR@90%TPR.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ai_playground.eval_brain import (
    DEFAULT_CKPT,
    DEFAULT_WT_TRAIN_BIN,
    build_disjoint_partitions,
    evaluate_suite_a,
    evaluate_suite_b,
)
from ai_playground.lib.plasticity.surprise import (
    LayerConsistencySensor,
    SurpriseConfig,
    SurpriseModulator,
)
from ai_playground.models.plastic_gpt import PlasticGPT


def train_consistency_sensor(
    model: PlasticGPT,
    sensor: LayerConsistencySensor,
    device: torch.device,
    *,
    wt_train_bin: str = DEFAULT_WT_TRAIN_BIN,
    iters: int = 400,
    batch_size: int = 8,
    seq_len: int = 512,
    lr: float = 1.5e-3,
    seed: int = 1337,
) -> dict[str, float]:
    """Train Piece 1B strictly on frozen WikiText-103 training activations."""
    train_mm = np.memmap(wt_train_bin, dtype=np.uint16, mode="r")
    # Reserve first 90% of train.bin for probe training, last 10% for clean calibration
    split_idx = int(len(train_mm) * 0.90)
    rng = np.random.default_rng(seed)

    optimizer = torch.optim.AdamW(sensor.parameters(), lr=lr, weight_decay=1e-2)
    sensor.train()
    model.eval()

    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(iters):
        # Cosine LR schedule
        frac = step / max(1, iters - 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        starts = rng.integers(0, split_idx - seq_len - 1, size=batch_size)
        x = torch.stack(
            [torch.from_numpy(np.asarray(train_mm[s : s + seq_len], dtype=np.int64)) for s in starts],
            dim=0,
        ).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x, return_diagnostics=True, full_logits=False)
            taps = {k: v.detach() for k, v in out.layer_taps.items()}

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            res = sensor(taps)
            loss = res["loss"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sensor.parameters(), 1.0)
        optimizer.step()

        losses.append(float(loss.item()))
        if (step + 1) % 50 == 0 or step == 0:
            avg_l = float(np.mean(losses[-50:]))
            print(
                f"[piece1b] iter {step + 1:4d}/{iters} | rel_loss={avg_l:.4f} "
                f"cyc={float(res['cycle_err'].mean().item()):.4f} lr={cur_lr:.2e} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    # Calibrate on disjoint clean tail of train.bin (zero val leakage)
    cal_taps: list[dict[int, torch.Tensor]] = []
    cal_starts = rng.integers(split_idx, len(train_mm) - seq_len - 1, size=32)
    with torch.no_grad():
        for i in range(0, len(cal_starts), 4):
            xs = torch.stack(
                [torch.from_numpy(np.asarray(train_mm[s : s + seq_len], dtype=np.int64)) for s in cal_starts[i : i + 4]],
                dim=0,
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(xs, return_diagnostics=True, full_logits=False)
            cal_taps.append({k: v.detach() for k, v in out.layer_taps.items()})

    cal_stats = sensor.calibrate(cal_taps)
    cal_stats["final_train_loss"] = float(np.mean(losses[-20:]))
    cal_stats["train_time_s"] = time.perf_counter() - t0
    print(f"[piece1b] calibrated on disjoint train tail: {cal_stats}", flush=True)
    return cal_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Piece 1A & 1B Red-Team Experiment")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--out-dir", type=str, default="runs/brain_01_piece1")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, meta = PlasticGPT.from_pretrained_gpt(args.ckpt, device=device)
    model.eval()
    parts = build_disjoint_partitions()

    # ------------------------------------------------------------------
    # Piece 1A: Suite A (Epistemic Surprise Gate)
    # ------------------------------------------------------------------
    print("\n================ PIECE 1A: SUITE A (SURPRISE GATE) ================", flush=True)
    modulator = SurpriseModulator(SurpriseConfig())

    def _piece1a_gate(m: PlasticGPT, chunk: torch.Tensor, ctx: dict) -> float:
        res = modulator.score_chunk_with_probe(m, chunk, device, precomputed_ctx=ctx)
        return float(res["chunk_gate"])

    res_a = evaluate_suite_a(
        model,
        parts,
        device,
        candidate_gate_fn=_piece1a_gate,
        candidate_name="piece1a_lp_info_floor",
    )
    for bname, bres in list(res_a["baselines"].items()) + [("piece1a_lp_info_floor", res_a["candidate"])]:
        verdict = bres.get("verdict", "-")
        print(
            f"  {bname:22s} | AUC(comb)={bres['auroc_shak_vs_combined_ntv']:.3f} "
            f"AUC(15%)={bres['auroc_shak_vs_15_unif']:.3f} "
            f"AUC(15%unig)={bres['auroc_shak_vs_15_unig']:.3f} "
            f"sel_ntv={bres['selectivity_shak_over_ntv']:.2f}x "
            f"sel_wt={bres['selectivity_shak_over_wt']:.2f}x "
            f"100%leak={bres['pure_100_rand_leak']:.4f} "
            f"shift_z={bres['shift_spike_z']:.2f} "
            f"hl={bres['recovery_half_life']} | {verdict}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Piece 1B: Train LayerConsistencySensor & Run Suite B
    # ------------------------------------------------------------------
    print("\n================ PIECE 1B: SUITE B (CONSISTENCY SENSOR) ================", flush=True)
    sensor = LayerConsistencySensor(
        n_embd=model.backbone.config.n_embd,
        transition_starts=(1, 2, 3, 4, 5),
        canvas_start=2,
        canvas_end=6,
        rank=args.rank,
        kernel_size=4,
    ).to(device)
    n_sensor_params = sum(p.numel() for p in sensor.parameters())
    print(f"[piece1b] sensor params: {n_sensor_params / 1e6:.2f}M (rank={args.rank})", flush=True)

    train_stats = train_consistency_sensor(model, sensor, device, iters=args.iters)
    model.consistency_sensor = sensor
    model.config.use_consistency_sensor = True
    sensor.eval()

    torch.save(
        {
            "state_dict": sensor.state_dict(),
            "n_embd": model.backbone.config.n_embd,
            "rank": args.rank,
            "train_stats": train_stats,
        },
        out_dir / "sensor.pt",
    )

    res_b = evaluate_suite_b(model, parts, device)
    for cname, cdict in res_b["corruptions"].items():
        print(f"\n  Corruption: {cname}", flush=True)
        for mname, mv in cdict.items():
            print(
                f"    {mname:20s} | AUROC(WT)={mv['auroc_vs_clean_wt']:.3f} "
                f"Loc={mv['loc_top1_acc']:.2f} "
                f"AUROC(vsShk)={mv['auroc_vs_clean_shakespeare']:.3f} "
                f"Shk_FPR@90={mv['clean_shakespeare_fpr_at_90tpr']:.3f}",
                flush=True,
            )

    print(f"\n  Piece 1B Summary: {res_b['piece1b_summary']}", flush=True)

    report = {
        "ckpt": args.ckpt,
        "meta": meta,
        "piece1a_suite_a": res_a,
        "piece1b_train": train_stats,
        "piece1b_suite_b": res_b,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[brain_01] Saved full report -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
