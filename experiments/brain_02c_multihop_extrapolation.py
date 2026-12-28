"""Frontier Piece 2C Experiment: Multi-Hop Serial Entity-Chain Depth Extrapolation.

Pieces 2A and 2B proved that on static WikiText-103 prose, zero-gated recurrence suffers
Step-1 Lock-In / Posterior Collapse and fails to beat an Equal-Update Flat Control (r=1).
This frontier test asks the decisive follow-up question:

    *Does middle-layer recurrence unlock genuine causal multi-step computation AND
    out-of-distribution depth extrapolation when the task actually requires serial hops?*

Task (100% real GPT-2 BPE single-token English nouns, shuffled edges, zero shortcut):
    Input:  "Chain: A -> B ; C -> D ; ... ; Start: A . Hops: K . Answer:"
    Target: single BPE token at distance K from Start (following K pointer hops).

Controlled Sibling Comparison (identical jumpstarted 51M GPT, frozen Prelude L0..1 & Coda L6..7,
identical seed, batches, optimizer, and LR schedule):
    1. ``flat_r1_control``: Unfrozen middle blocks ``blocks[2..5]``, fixed 1 pass (r=1).
    2. ``recurrent_multihop``: Unfrozen ``blocks[2..5]`` + ``RecurrentMiddleCore``
       (``use_refine=False``, ``alpha_init=0.5`` — zero post-adapter escape hatch!),
       trained with ``r = 2`` (for K=1,2) and ``r = 3`` (for K=3).

Evaluation:
    - In-distribution accuracy on unseen random graphs at ``K = 1, 2, 3``
    - **Zero-shot OOD Depth Extrapolation** on unseen longer chains ``K = 4, 5, 6``
      sweeping test-time thinking steps ``r = 1, 2, 4, 6, 8``!
    - **Causal State-Swap & State-Zero Interventions** verifying genuine recurrent dependence!
    - **4-Mode Collapse Geometry** (``eRank``, ``mean_cos``, norm ratio).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from ai_playground.eval_brain import DEFAULT_CKPT
from ai_playground.lib.plasticity.metrics import activation_geometry
from ai_playground.lib.plasticity.recurrent_core import (
    RecurrentMiddleCore,
    participation_ratio_guard_loss,
)
from ai_playground.models.plastic_gpt import PlasticGPT

# 36 distinct single-token GPT-2 BPE English words (verified single-token with leading space)
NODE_WORDS = [
    "apple", "river", "silver", "bridge", "wolf", "amber",
    "copper", "marble", "bronze", "steel", "stone", "eagle",
    "tiger", "bear", "hawk", "shark", "harbor", "valley",
    "island", "desert", "forest", "piano", "guitar", "violin",
    "drum", "horn", "bell", "tower", "castle", "tunnel",
    "market", "garden", "winter", "autumn", "spring", "summer",
]


def _verify_node_vocab(enc: tiktoken.Encoding) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for w in NODE_WORDS:
        ids = enc.encode_ordinary(" " + w)
        assert len(ids) == 1, f"Word '{w}' is not a single GPT-2 BPE token: {ids}"
        mapping[w] = ids[0]
    return mapping


def generate_multihop_batch(
    enc: tiktoken.Encoding,
    word_to_id: dict[str, int],
    rng: np.random.Generator,
    batch_size: int,
    hops: int,
    chain_len: int = 10,
    pad_id: int = 50256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a batch of shuffled directed-chain pointer-chasing problems.

    Returns:
        ``(input_ids [B, T], answer_pos [B], target_token_id [B])``
    """
    seqs: list[list[int]] = []
    targets: list[int] = []
    assert hops < chain_len <= len(NODE_WORDS)

    for _ in range(batch_size):
        nodes = list(rng.choice(NODE_WORDS, size=chain_len, replace=False))
        edges = [(nodes[i], nodes[i + 1]) for i in range(chain_len - 1)]
        # Shuffle edges randomly so positional shortcuts are mathematically impossible!
        rng.shuffle(edges)
        edge_str = " ; ".join(f"{u} -> {v}" for u, v in edges)
        prompt = f"Chain: {edge_str} . Start: {nodes[0]} . Hops: {hops} . Answer:"
        ids = enc.encode_ordinary(prompt)
        seqs.append(ids)
        targets.append(word_to_id[nodes[hops]])

    max_len = max(len(s) for s in seqs)
    x = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    pos = torch.empty(batch_size, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        pos[i] = len(s) - 1

    return x, pos, torch.tensor(targets, dtype=torch.long)


@torch.no_grad()
def eval_multihop(
    model: PlasticGPT,
    enc: tiktoken.Encoding,
    word_to_id: dict[str, int],
    device: torch.device,
    *,
    hops: int,
    num_steps: int,
    n_samples: int = 128,
    batch_size: int = 32,
    seed: int = 9999,
    intervention: dict[str, Any] | None = None,
) -> dict[str, float]:
    rng = np.random.default_rng(seed + hops * 31)
    correct = 0
    total = 0
    loss_sum = 0.0
    mids: list[torch.Tensor] = []

    for _ in range(n_samples // batch_size):
        x, pos, y = generate_multihop_batch(enc, word_to_id, rng, batch_size, hops=hops, chain_len=7)
        x, pos, y = x.to(device), pos.to(device), y.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                x,
                num_steps=num_steps,
                return_diagnostics=True,
                full_logits=True,
                recurrent_intervention=intervention,
            )
        # Extract logits strictly at each sequence's final "Answer:" token position
        b_idx = torch.arange(batch_size, device=device)
        ans_logits = out.logits[b_idx, pos, :].float()
        loss_sum += float(F.cross_entropy(ans_logits, y, reduction="sum").item())
        preds = ans_logits.argmax(dim=-1)
        correct += int((preds == y).sum().item())
        total += batch_size
        if len(mids) < 2:
            mids.append(out.h_middle[b_idx, pos, :].detach().float().cpu())

    geom = activation_geometry(torch.cat(mids, dim=0))
    return {
        "acc": correct / max(1, total),
        "ce": loss_sum / max(1, total),
        "erank": geom["erank"],
        "mean_cos": geom["mean_cos"],
    }


def train_multihop_sibling(
    mode: str,
    ckpt_path: str,
    enc: tiktoken.Encoding,
    word_to_id: dict[str, int],
    device: torch.device,
    *,
    steps: int = 1200,
    batch_size: int = 32,
    lr_mid: float = 5e-4,
    lr_core: float = 2e-3,
    seed: int = 1337,
    out_dir: Path,
) -> tuple[PlasticGPT, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model, _ = PlasticGPT.from_pretrained_gpt(
        ckpt_path,
        freeze_prelude=True,
        freeze_coda=True,
        freeze_middle_base=False,  # Unfreeze middle blocks[2..5]
        device=device,
    )
    n_embd = model.backbone.config.n_embd
    mid_params = [p for i in range(model.middle_start, model.middle_end) for p in model.backbone.blocks[i].parameters()]
    param_groups = [{"params": mid_params, "lr": lr_mid, "weight_decay": 1e-2}]

    is_recurrent = mode == "recurrent_multihop"
    if is_recurrent:
        core = RecurrentMiddleCore(
            n_embd=n_embd,
            mix_dim=256,
            beta_inj_init=0.40,
            feedback=True,
            use_refine=False,  # Zero flat shortcut!
        ).to(device)
        # Active non-zero alpha init prevents Step-1 Lock-In!
        with torch.no_grad():
            core.alpha_steps.fill_(0.60)
        model.recurrent_core = core
        model.config.use_recurrent_core = True
        param_groups.append({"params": list(core.parameters()), "lr": lr_core, "weight_decay": 1e-2})

    optimizer = torch.optim.AdamW(param_groups)
    base_lrs = [pg["lr"] for pg in param_groups]
    model.train()
    t0 = time.perf_counter()

    loss_hist: list[float] = []
    acc_hist: list[float] = []

    for step in range(steps):
        if step < 25:
            scale = float(step + 1) / 25.0
        else:
            frac = (step - 25) / max(1, steps - 26)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * scale

        # Train STRICTLY on K in {1, 2, 3} hops (K = 4, 5, 6 are NEVER seen during training!)
        hops = int(rng.choice([1, 2, 3], p=[0.20, 0.35, 0.45]))
        x, pos, y = generate_multihop_batch(enc, word_to_id, rng, batch_size, hops=hops, chain_len=7)
        x, pos, y = x.to(device), pos.to(device), y.to(device)
        b_idx = torch.arange(batch_size, device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if is_recurrent:
                # Match loop steps during training to hop depth: r = hops (1..3) + occasional r=4
                train_r = min(4, max(2, hops + 1))
                out = model(x, num_steps=train_r, return_diagnostics=True, full_logits=True)
                # Deep supervision weighted strongly toward final step
                loss = torch.tensor(0.0, device=device, dtype=torch.float32)
                w_tot = 0.0
                for idx_s, h_r in enumerate(out.recurrence_states[1:], start=2):
                    w_s = float(idx_s)
                    logits_r, _ = model.forward_coda(h_r, full_logits=True)
                    ans_l = logits_r[b_idx, pos, :].float()
                    loss = loss + w_s * F.cross_entropy(ans_l, y)
                    w_tot += w_s
                loss = loss / w_tot
                loss = loss + participation_ratio_guard_loss(out.recurrence_states, min_ratio=0.85, weight=0.02)
                ans_final = out.logits[b_idx, pos, :].float()
            else:
                logits, _ = model(x, num_steps=1, full_logits=True)
                ans_final = logits[b_idx, pos, :].float()
                loss = F.cross_entropy(ans_final, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        acc = float((ans_final.argmax(dim=-1) == y).float().mean().item())
        loss_hist.append(float(loss.item()))
        acc_hist.append(acc)

        if (step + 1) % 200 == 0 or step == 0:
            print(
                f"[{mode}] step {step + 1:4d}/{steps} | loss={np.mean(loss_hist[-50:]):.3f} "
                f"acc={100 * np.mean(acc_hist[-50:]):5.1f}% elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    model.eval()
    return model, {"train_time_s": time.perf_counter() - t0, "final_train_acc": float(np.mean(acc_hist[-35:]))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier Multi-Hop Depth Extrapolation Test (Piece 2C)")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--out-dir", type=str, default="runs/brain_02c_multihop")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    enc = tiktoken.get_encoding("gpt2")
    word_to_id = _verify_node_vocab(enc)

    results: dict[str, Any] = {}
    for mode in ("flat_r1_control", "recurrent_multihop"):
        m, tstats = train_multihop_sibling(mode, args.ckpt, enc, word_to_id, device, steps=args.steps, out_dir=out_dir)
        eval_grid: dict[str, Any] = {}
        r_list = (1,) if mode == "flat_r1_control" else (1, 2, 4, 6, 8)
        for hops in (1, 2, 3, 4, 5, 6):
            eval_grid[f"K={hops}"] = {}
            for r in r_list:
                eval_grid[f"K={hops}"][f"r={r}"] = eval_multihop(m, enc, word_to_id, device, hops=hops, num_steps=r)

        causal: dict[str, Any] = {}
        if mode == "recurrent_multihop":
            for hops in (3, 4):
                clean = eval_grid[f"K={hops}"]["r=4"]
                z_res = eval_multihop(m, enc, word_to_id, device, hops=hops, num_steps=4, intervention={"mode": "zero_state"})
                s_res = eval_multihop(m, enc, word_to_id, device, hops=hops, num_steps=4, intervention={"mode": "swap_batch"})
                causal[f"K={hops}_r=4"] = {
                    "clean_acc": clean["acc"],
                    "zero_state_acc": z_res["acc"],
                    "swap_batch_acc": s_res["acc"],
                    "delta_acc_zero": clean["acc"] - z_res["acc"],
                    "delta_acc_swap": clean["acc"] - s_res["acc"],
                }

        results[mode] = {"train": tstats, "eval": eval_grid, "causal": causal}
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n================ FRONTIER PIECE 2C: MULTI-HOP DEPTH EXTRAPOLATION ================", flush=True)
    print(f"  {'Hops':6s} | {'Flat r=1':>9s} | {'Rec r=1':>8s} {'Rec r=2':>8s} {'Rec r=4':>8s} {'Rec r=6':>8s} {'Rec r=8':>8s}", flush=True)
    print("  " + "-" * 66, flush=True)
    for hops in (1, 2, 3, 4, 5, 6):
        k = f"K={hops}"
        f1 = 100 * results["flat_r1_control"]["eval"][k]["r=1"]["acc"]
        rec_e = results["recurrent_multihop"]["eval"][k]
        tag = " (OOD!)" if hops >= 4 else ""
        print(
            f"  {k + tag:12s} | {f1:8.1f}% | "
            f"{100 * rec_e['r=1']['acc']:7.1f}% {100 * rec_e['r=2']['acc']:7.1f}% "
            f"{100 * rec_e['r=4']['acc']:7.1f}% {100 * rec_e['r=6']['acc']:7.1f}% {100 * rec_e['r=8']['acc']:7.1f}%",
            flush=True,
        )
    print("\n  Causal Interventions on recurrent_multihop:", json.dumps(results["recurrent_multihop"]["causal"], indent=2), flush=True)

    (out_dir / "report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[brain_02c] Saved -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
