"""Step 2 Experiment: Piece 2 Zero-Gated Middle-Layer Recurrent Core vs. Controlled Siblings.

Trains THREE strictly controlled siblings off the exact same frozen 51M GPT backbone,
identical random seed, identical WikiText-103 training batches (including identical 25%
spherical-corrupted-canvas denoising batches), identical optimizer steps, and LR schedule:

1. ``flat_r1_control``: Equal-Update Flat-Depth Control (r=1, ~1.18M params) — directly
   controls for extra WikiText-103 training steps AND extra adapter parameter capacity.
2. ``placebo_no_feedback``: RecurrentMiddleCore(feedback=False, ~1.18M params, r=2..4) —
   controls for pause-token / extra-FLOPs illusions without recurrent state feedback.
3. ``recurrent_full``: RecurrentMiddleCore(feedback=True, ~1.18M params, r=2..4) —
   genuine input-reinjected contractive middle-layer recurrence with Participation Ratio guard.

Evaluates all siblings on Red-Team Suite C:
- Clean WikiText-103 trajectory ``r = 1, 2, 4, 8``
- Corrupted ``h_2`` (spherical ``0.50*sigma_h``) self-repair trajectory ``r = 1, 2, 4``
- Causal State-Zeroing (``delta_ce_zero``) & Cross-Batch State-Swap (``delta_ce_swap``)
- 4-mode latent collapse telemetry (``eRank``, ``mean_cos``, norm ratio)
- Shakespeare OOD stability
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ai_playground.eval_brain import (
    DEFAULT_CKPT,
    DEFAULT_WT_TRAIN_BIN,
    apply_suite_b_corruption,
    build_disjoint_partitions,
    evaluate_suite_c,
)
from ai_playground.lib.plasticity.recurrent_core import (
    EqualUpdateFlatAdapter,
    RecurrentMiddleCore,
    participation_ratio_guard_loss,
)
from ai_playground.models.plastic_gpt import PlasticGPT


def train_sibling(
    sibling_name: str,
    ckpt_path: str,
    device: torch.device,
    *,
    wt_train_bin: str = DEFAULT_WT_TRAIN_BIN,
    steps: int = 250,
    batch_size: int = 4,
    grad_accum: int = 4,
    seq_len: int = 512,
    lr: float = 1.5e-3,
    corrupt_prob: float = 0.25,
    rank_weight: float = 0.05,
    seed: int = 1337,
    out_dir: Path,
) -> tuple[PlasticGPT, dict[str, Any]]:
    """Train one controlled sibling on frozen 51M GPT with identical data stream."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    corrupt_gen = torch.Generator(device="cpu").manual_seed(seed + 555)

    model, _ = PlasticGPT.from_pretrained_gpt(
        ckpt_path,
        freeze_prelude=True,
        freeze_coda=True,
        freeze_middle_base=True,
        device=device,
    )
    n_embd = model.backbone.config.n_embd

    if sibling_name == "flat_r1_control":
        core = EqualUpdateFlatAdapter(n_embd=n_embd, hidden_dim=768).to(device)
        is_recurrent = False
    elif sibling_name == "placebo_no_feedback":
        core = RecurrentMiddleCore(n_embd=n_embd, mix_dim=256, feedback=False).to(device)
        is_recurrent = True
    elif sibling_name == "recurrent_full":
        core = RecurrentMiddleCore(n_embd=n_embd, mix_dim=256, feedback=True).to(device)
        is_recurrent = True
    else:
        raise ValueError(f"Unknown sibling: {sibling_name}")

    model.recurrent_core = core
    model.config.use_recurrent_core = True
    n_train_params = sum(p.numel() for p in core.parameters() if p.requires_grad)
    print(f"\n[{sibling_name}] trainable params: {n_train_params / 1e6:.2f}M (backbone 100% frozen)", flush=True)

    train_mm = np.memmap(wt_train_bin, dtype=np.uint16, mode="r")
    max_start = int(len(train_mm) * 0.90) - seq_len - 1

    optimizer = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=1e-2)
    model.eval()
    core.train()

    t0 = time.perf_counter()
    ce_hist: list[float] = []
    rank_hist: list[float] = []

    for step in range(steps):
        # Warmup (20 steps) + cosine decay to 0.1*lr
        if step < 20:
            cur_lr = lr * float(step + 1) / 20.0
        else:
            frac = (step - 20) / max(1, steps - 21)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_rank = 0.0

        # Sample random unroll R in {2, 3, 4} per step (identical RNG consumption across siblings!)
        unroll_r = int(np_rng.choice([2, 3, 4]))

        for _ in range(grad_accum):
            starts = np_rng.integers(0, max_start, size=batch_size)
            batch = torch.stack(
                [torch.from_numpy(np.asarray(train_mm[s : s + seq_len + 1], dtype=np.int64)) for s in starts],
                dim=0,
            ).to(device)
            x, y = batch[:, :-1], batch[:, 1:]

            do_corrupt = bool(np_rng.random() < corrupt_prob)
            c_strength = float(np_rng.uniform(0.30, 0.70))

            hook = None
            if do_corrupt:
                def _corrupt_h2(tap_id: int, h_in: torch.Tensor) -> torch.Tensor:
                    if tap_id == model.middle_start:
                        return apply_suite_b_corruption(h_in, "spherical", c_strength, corrupt_gen)
                    return h_in

                hook = _corrupt_h2

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if is_recurrent:
                    out = model(
                        x,
                        num_steps=unroll_r,
                        layer_hook=hook,
                        return_diagnostics=True,
                        full_logits=True,
                    )
                    # Deep supervision weighted toward later steps r = 2..R
                    weights_sum = sum(range(2, unroll_r + 1))
                    rec_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                    for idx_s, h_r in enumerate(out.recurrence_states[1:], start=2):
                        logits_r, _ = model.forward_coda(h_r, targets=None, full_logits=True)
                        ce_r = F.cross_entropy(logits_r.float().reshape(-1, logits_r.size(-1)), y.reshape(-1))
                        rec_loss = rec_loss + (float(idx_s) / float(weights_sum)) * ce_r
                    pr_loss = participation_ratio_guard_loss(out.recurrence_states, min_ratio=0.95, weight=rank_weight)
                    total_loss = (rec_loss + pr_loss) / float(grad_accum)
                    step_ce += float(rec_loss.item()) / float(grad_accum)
                    step_rank += float(pr_loss.item()) / float(grad_accum)
                else:
                    out = model(
                        x,
                        num_steps=1,
                        layer_hook=hook,
                        return_diagnostics=True,
                        full_logits=True,
                    )
                    ce_1 = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), y.reshape(-1))
                    total_loss = ce_1 / float(grad_accum)
                    step_ce += float(ce_1.item()) / float(grad_accum)

            total_loss.backward()

        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        optimizer.step()

        ce_hist.append(step_ce)
        rank_hist.append(step_rank)
        if (step + 1) % 50 == 0 or step == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"[{sibling_name}] step {step + 1:4d}/{steps} | loss={np.mean(ce_hist[-25:]):.4f} "
                f"rank_pen={np.mean(rank_hist[-25:]):.4f} lr={cur_lr:.2e} "
                f"vram={peak_gb:.2f}GB elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    core.eval()
    ckpt_out = out_dir / f"{sibling_name}.pt"
    torch.save({"sibling": sibling_name, "state_dict": core.state_dict(), "n_params": n_train_params}, ckpt_out)
    return model, {
        "n_params": n_train_params,
        "final_train_loss": float(np.mean(ce_hist[-20:])),
        "train_time_s": time.perf_counter() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Piece 2 Recurrent Core Controlled Sibling Experiment")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--out-dir", type=str, default="runs/brain_02_piece2")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    parts = build_disjoint_partitions()

    # Anchor: Frozen Base (r=1)
    base_model, meta = PlasticGPT.from_pretrained_gpt(args.ckpt, device=device)
    base_model.eval()
    base_c = evaluate_suite_c(base_model, parts, device, steps_list=(1,))
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    siblings = ["flat_r1_control", "placebo_no_feedback", "recurrent_full"]
    results: dict[str, Any] = {"frozen_base": base_c, "siblings": {}}

    for sname in siblings:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        m, tstats = train_sibling(sname, args.ckpt, device, steps=args.steps, out_dir=out_dir)
        s_steps = (1,) if sname == "flat_r1_control" else (1, 2, 4, 8)
        eval_c = evaluate_suite_c(m, parts, device, steps_list=s_steps)
        results["siblings"][sname] = {"train": tstats, "suite_c": eval_c}
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Print crystal-clear side-by-side comparison table & automated Red-Team verdict
    print("\n================ PIECE 2: SUITE C CONTROLLED VERDICT ================", flush=True)
    base_clean = base_c["wt_trajectory"]["r=1"]["ce_loss"]
    base_corr = base_c["wt_corrupted_h2_0.50"]["r=1"]["ce_loss"]
    flat_clean = results["siblings"]["flat_r1_control"]["suite_c"]["wt_trajectory"]["r=1"]["ce_loss"]
    flat_corr = results["siblings"]["flat_r1_control"]["suite_c"]["wt_corrupted_h2_0.50"]["r=1"]["ce_loss"]
    print(f"  frozen_base         | r=1 clean={base_clean:.4f} | corr_h2={base_corr:.4f}", flush=True)
    print(f"  flat_r1_control     | r=1 clean={flat_clean:.4f} | corr_h2={flat_corr:.4f}", flush=True)

    for sname in ("placebo_no_feedback", "recurrent_full"):
        sc = results["siblings"][sname]["suite_c"]
        traj = sc["wt_trajectory"]
        corr = sc["wt_corrupted_h2_0.50"]
        inv = sc["causal_interventions"]
        shk = sc["shakespeare_ood"]
        print(f"\n  [{sname}]", flush=True)
        for rk in ("r=1", "r=2", "r=4", "r=8"):
            v = traj[rk]
            c_str = f" corr_h2={corr[rk]['ce_loss']:.4f}" if rk in corr else ""
            print(
                f"    {rk:3s} | clean={v['ce_loss']:.4f} eRank={v['erank']:.1f} cos={v['mean_cos']:.3f} "
                f"norm_ratio={v['norm_ratio_vs_r1']:.3f} d_step={v['last_step_rel_delta']:.3f}{c_str}",
                flush=True,
            )
        for rk in ("r=2", "r=4"):
            iv = inv[rk]
            print(
                f"    causal {rk} | dCE_zero={iv['delta_ce_zero']:+.4f} dCE_swap={iv['delta_ce_swap']:+.4f}",
                flush=True,
            )
        print(
            f"    Shakespeare OOD | r=1={shk['r=1']['ce_loss']:.4f} -> r=2={shk['r=2']['ce_loss']:.4f}",
            flush=True,
        )

    # Automated Red-Team Verdict for recurrent_full
    rec_c = results["siblings"]["recurrent_full"]["suite_c"]
    plac_c = results["siblings"]["placebo_no_feedback"]["suite_c"]
    rec_r1 = rec_c["wt_trajectory"]["r=1"]["ce_loss"]
    rec_r2 = rec_c["wt_trajectory"]["r=2"]["ce_loss"]
    rec_r4 = rec_c["wt_trajectory"]["r=4"]["ce_loss"]
    rec_r8 = rec_c["wt_trajectory"]["r=8"]["ce_loss"]
    rec_best = min(rec_r2, rec_r4)
    rec_corr_r2 = rec_c["wt_corrupted_h2_0.50"]["r=2"]["ce_loss"]
    rec_corr_r4 = rec_c["wt_corrupted_h2_0.50"]["r=4"]["ce_loss"]
    spike_base = max(1e-6, base_corr - base_clean)
    corr_recovery_rec = (base_corr - min(rec_corr_r2, rec_corr_r4)) / spike_base
    corr_recovery_flat = (base_corr - flat_corr) / spike_base
    d_zero = rec_c["causal_interventions"]["r=2"]["delta_ce_zero"]
    d_swap = rec_c["causal_interventions"]["r=2"]["delta_ce_swap"]
    erank_r4 = rec_c["wt_trajectory"]["r=4"]["erank"]
    cos_r4 = rec_c["wt_trajectory"]["r=4"]["mean_cos"]
    plac_r2 = plac_c["wt_trajectory"]["r=2"]["ce_loss"]

    beats_flat_clean = (flat_clean - rec_best) >= 0.015
    beats_flat_repair = (flat_corr - min(rec_corr_r2, rec_corr_r4)) >= 0.05 and corr_recovery_rec >= 0.40
    causal_ok = (d_zero >= 0.015) and (d_swap >= 0.030)
    stable_ok = (rec_r4 <= rec_r2 + 0.005) and (rec_r8 <= rec_r1 + 0.05) and (erank_r4 >= 75.0) and (cos_r4 <= 0.40)

    if (beats_flat_clean or beats_flat_repair) and causal_ok and stable_ok and (rec_r2 <= rec_r1 - 0.010):
        verdict = "PASS"
    elif causal_ok and stable_ok and (rec_r2 < rec_r1):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    summary = {
        "verdict": verdict,
        "frozen_r1_clean": base_clean,
        "flat_r1_clean": flat_clean,
        "placebo_r2_clean": plac_r2,
        "recurrent_r1_clean": rec_r1,
        "recurrent_r2_clean": rec_r2,
        "recurrent_r4_clean": rec_r4,
        "recurrent_r8_clean": rec_r8,
        "gain_over_flat_clean": flat_clean - rec_best,
        "gain_over_placebo_r2": plac_r2 - rec_r2,
        "corr_recovery_flat_frac": corr_recovery_flat,
        "corr_recovery_rec_frac": corr_recovery_rec,
        "causal_delta_zero_r2": d_zero,
        "causal_delta_swap_r2": d_swap,
        "erank_r4": erank_r4,
        "mean_cos_r4": cos_r4,
    }
    results["summary"] = summary
    print(f"\n  Piece 2 Verdict Summary: {json.dumps(summary, indent=2)}", flush=True)

    (out_dir / "report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[brain_02] Saved full report -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
