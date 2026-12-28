"""Step 2B Follow-Up Diagnostic: Unfrozen Middle Blocks (Retrofitted Recurrence) vs. Flat Equal-Update Control.

Experiment 2A proved that freezing middle blocks ``blocks[2..5]`` + adding a post-loop
refinement MLP collapses into a placebo flat adapter (``dCE_swap = +0.0006``).

This controlled follow-up tests the exact Retrofitted Recurrence (arXiv:2511.07384) hypothesis:
- Keep Prelude (``L0..1``) & Coda (``L6..7``) strictly FROZEN.
- Unfreeze middle blocks ``blocks[2..5]`` (12.6M params) AND remove the post-loop MLP shortcut
  (``use_refine=False``) so any ``r=2`` improvement MUST flow causally through re-injected state.
- Compare strictly against ``unfrozen_flat_r1_control``: exact same unfrozen ``blocks[2..5]``,
  identical seed, batches, steps, optimizer, and LR schedule at ``r=1``.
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
    RecurrentMiddleCore,
    participation_ratio_guard_loss,
)
from ai_playground.models.plastic_gpt import PlasticGPT


def train_unfrozen_sibling(
    mode: str,
    ckpt_path: str,
    device: torch.device,
    *,
    steps: int = 150,
    batch_size: int = 4,
    grad_accum: int = 4,
    seq_len: int = 512,
    lr_mid: float = 1.5e-4,
    lr_core: float = 1.0e-3,
    corrupt_prob: float = 0.25,
    alpha_init: float = 0.0,
    seed: int = 1337,
    out_dir: Path,
) -> tuple[PlasticGPT, dict[str, Any]]:
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    corrupt_gen = torch.Generator(device="cpu").manual_seed(seed + 555)

    model, _ = PlasticGPT.from_pretrained_gpt(
        ckpt_path,
        freeze_prelude=True,
        freeze_coda=True,
        freeze_middle_base=False,  # Unfreeze ONLY blocks[2..5]!
        device=device,
    )
    n_embd = model.backbone.config.n_embd
    mid_params = [p for i in range(model.middle_start, model.middle_end) for p in model.backbone.blocks[i].parameters()]

    param_groups = [{"params": mid_params, "lr": lr_mid, "weight_decay": 1e-2}]
    is_recurrent = mode == "unfrozen_recurrent_full"
    if is_recurrent:
        core = RecurrentMiddleCore(n_embd=n_embd, mix_dim=256, beta_inj_init=0.35, feedback=True, use_refine=False).to(device)
        if alpha_init != 0.0:
            with torch.no_grad():
                core.alpha_steps.fill_(float(alpha_init))
        model.recurrent_core = core
        model.config.use_recurrent_core = True
        param_groups.append({"params": list(core.parameters()), "lr": lr_core, "weight_decay": 1e-2})

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[{mode}] trainable params: {n_trainable / 1e6:.2f}M (Prelude/Coda frozen)", flush=True)

    train_mm = np.memmap(DEFAULT_WT_TRAIN_BIN, dtype=np.uint16, mode="r")
    max_start = int(len(train_mm) * 0.90) - seq_len - 1
    optimizer = torch.optim.AdamW(param_groups)
    base_lrs = [pg["lr"] for pg in param_groups]

    model.train()
    t0 = time.perf_counter()
    ce_hist: list[float] = []

    for step in range(steps):
        if step < 15:
            scale = float(step + 1) / 15.0
        else:
            frac = (step - 15) / max(1, steps - 16)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * scale

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        unroll_r = int(np_rng.choice([2, 3]))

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
                    out = model(x, num_steps=unroll_r, layer_hook=hook, return_diagnostics=True, full_logits=True)
                    # Supervise r=1 lightly (prevents broken-r=1 cheat!) and r=2..R strongly
                    ce_1 = F.cross_entropy(
                        model.forward_coda(out.recurrence_states[0], full_logits=True)[0].float().reshape(-1, model.backbone.config.vocab_size),
                        y.reshape(-1),
                    )
                    rec_loss = 0.25 * ce_1
                    w_rem = 0.75 / float(len(out.recurrence_states) - 1)
                    for h_r in out.recurrence_states[1:]:
                        logits_r, _ = model.forward_coda(h_r, full_logits=True)
                        ce_r = F.cross_entropy(logits_r.float().reshape(-1, logits_r.size(-1)), y.reshape(-1))
                        rec_loss = rec_loss + w_rem * ce_r
                    pr_loss = participation_ratio_guard_loss(out.recurrence_states, min_ratio=0.95, weight=0.05)
                    loss = (rec_loss + pr_loss) / float(grad_accum)
                    step_ce += float(rec_loss.item()) / float(grad_accum)
                else:
                    logits, _ = model(x, num_steps=1, layer_hook=hook, full_logits=True)
                    ce_1 = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                    loss = ce_1 / float(grad_accum)
                    step_ce += float(ce_1.item()) / float(grad_accum)

            loss.backward()

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        ce_hist.append(step_ce)
        if (step + 1) % 50 == 0 or step == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"[{mode}] step {step + 1:4d}/{steps} | loss={np.mean(ce_hist[-20:]):.4f} "
                f"vram={peak_gb:.2f}GB elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    model.eval()
    if is_recurrent:
        torch.save(
            {
                "middle_blocks": {i: model.backbone.blocks[i].state_dict() for i in range(model.middle_start, model.middle_end)},
                "core": model.recurrent_core.state_dict(),
            },
            out_dir / f"{mode}.pt",
        )
    return model, {"n_trainable": n_trainable, "final_train_loss": float(np.mean(ce_hist[-20:])), "train_time_s": time.perf_counter() - t0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Piece 2B Unfrozen Middle Retrofitted Recurrence Diagnostic")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--alpha-init", type=float, default=0.0)
    parser.add_argument("--out-dir", type=str, default="runs/brain_02b_unfrozen")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    parts = build_disjoint_partitions()

    results: dict[str, Any] = {}
    for mode in ("unfrozen_flat_r1_control", "unfrozen_recurrent_full"):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        m, tstats = train_unfrozen_sibling(mode, args.ckpt, device, steps=args.steps, alpha_init=args.alpha_init, out_dir=out_dir)
        s_steps = (1,) if "flat" in mode else (1, 2, 4, 8)
        sc = evaluate_suite_c(m, parts, device, steps_list=s_steps)
        results[mode] = {"train": tstats, "suite_c": sc}
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    flat_c = results["unfrozen_flat_r1_control"]["suite_c"]
    rec_c = results["unfrozen_recurrent_full"]["suite_c"]
    print("\n================ PIECE 2B (UNFROZEN MIDDLE): SUITE C VERDICT ================", flush=True)
    print(
        f"  unfrozen_flat_r1 | clean={flat_c['wt_trajectory']['r=1']['ce_loss']:.4f} "
        f"| corr_h2={flat_c['wt_corrupted_h2_0.50']['r=1']['ce_loss']:.4f} "
        f"| Shk={flat_c['shakespeare_ood']['r=1']['ce_loss']:.4f}",
        flush=True,
    )
    for rk in ("r=1", "r=2", "r=4", "r=8"):
        v = rec_c["wt_trajectory"][rk]
        c_str = f" corr_h2={rec_c['wt_corrupted_h2_0.50'][rk]['ce_loss']:.4f}" if rk in rec_c["wt_corrupted_h2_0.50"] else ""
        print(
            f"  unfrozen_rec {rk:3s} | clean={v['ce_loss']:.4f} eRank={v['erank']:.1f} "
            f"cos={v['mean_cos']:.3f} norm_ratio={v['norm_ratio_vs_r1']:.3f} d_step={v['last_step_rel_delta']:.3f}{c_str}",
            flush=True,
        )
    for rk in ("r=2", "r=4"):
        iv = rec_c["causal_interventions"][rk]
        print(f"  causal {rk} | dCE_zero={iv['delta_ce_zero']:+.4f} dCE_swap={iv['delta_ce_swap']:+.4f}", flush=True)
    print(
        f"  Shakespeare OOD  | r=1={rec_c['shakespeare_ood']['r=1']['ce_loss']:.4f} -> "
        f"r=2={rec_c['shakespeare_ood']['r=2']['ce_loss']:.4f}",
        flush=True,
    )

    (out_dir / "report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[brain_02b] Saved -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
