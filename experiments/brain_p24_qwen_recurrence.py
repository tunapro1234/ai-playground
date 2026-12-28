"""Priority 2.4: Fast Retrofitted Recurrence Gate on Qwen2.5-1.5B (Piece 2 Scale Check).

Tests whether a pretrained 1.5B backbone (with mature attention/induction heads) can
leverage retrofitted middle-layer latent recurrence on an OOD Multi-Hop Pointer-Chain
extrapolation task:
  - Train strictly on K in {1, 2, 3} hops (randomized permutations -> zero memorization)
  - Evaluate strictly on unseen OOD K in {4, 5, 6} hops!

Mandatory Red-Team Controls:
  1. Frozen Base Qwen2.5-1.5B (0 updates)
  2. Equal-Update Flat Control (r=1, identical trainable adapter capacity & training steps)
  3. Recurrent Middle Canvas (layers[10..15] looped R=2..4 during train, R=1,2,4,6 at eval)
     + swap_batch causal state intervention (verifies recurrence state is causally used!)

Preregistered Go / No-Go:
  - Beats Flat r=1 on unseen K=4..6 by >= +15% accuracy AND causal dAcc_swap >= +15%.
  - Otherwise honest FAIL -> move immediately to Priority 3 (from-scratch looped ModernGPT).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ai_playground.lib.plasticity.recurrent_core import (
    EqualUpdateFlatAdapter,
    RecurrentMiddleCore,
    participation_ratio_guard_loss,
)


NODE_POOL = [
    " alpha", " beta", " gamma", " delta", " theta", " kappa",
    " sigma", " omega", " amber", " cedar", " coral", " ivory",
    " maple", " olive", " pearl", " quartz", " river", " solar",
    " tiger", " vapor",
]


def build_pointer_dataset(
    tokenizer: Any,
    n_samples: int,
    k_choices: tuple[int, ...],
    n_edges: int = 8,
    seed: int = 1337,
) -> list[tuple[list[int], int, int]]:
    """Build randomized multi-hop pointer-chain prompts with single-token targets."""
    rng = np.random.default_rng(seed)
    # Verify single-token node IDs
    valid_nodes = [w for w in NODE_POOL if len(tokenizer.encode(w, add_special_tokens=False)) == 1]
    assert len(valid_nodes) >= n_edges + 2

    samples: list[tuple[list[int], int, int]] = []
    for _ in range(n_samples):
        k = int(rng.choice(k_choices))
        perm = rng.choice(valid_nodes, size=n_edges + 1, replace=False).tolist()
        edges = [(perm[i].strip(), perm[i + 1].strip()) for i in range(n_edges)]
        # Shuffle edge order so model cannot rely on sequential text position!
        edge_order = rng.permutation(len(edges))
        edge_str = "; ".join(f"{edges[i][0]}->{edges[i][1]}" for i in edge_order)
        start = perm[0].strip()
        target_tok = tokenizer.encode(perm[k], add_special_tokens=False)[0]
        prompt = f"Map: {edge_str}. Start: {start}. After {k} hops ->"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        samples.append((p_ids, target_tok, k))
    return samples


class QwenMiddleLooper(nn.Module):
    """Wraps frozen Qwen2.5-1.5B with either a RecurrentMiddleCore or EqualUpdateFlatAdapter."""

    def __init__(
        self,
        model: nn.Module,
        core: nn.Module,
        loop_start: int = 10,
        loop_end: int = 16,
    ) -> None:
        super().__init__()
        self.model = model
        self.core = core
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.is_recurrent = isinstance(core, RecurrentMiddleCore)

    def _run_layers(self, h: torch.Tensor, start: int, end: int, pos_emb: Any, pos_ids: torch.Tensor) -> torch.Tensor:
        for i in range(start, end):
            out = self.model.model.layers[i](h, position_embeddings=pos_emb, position_ids=pos_ids)
            h = out[0] if isinstance(out, tuple) else out
        return h

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        num_steps: int = 1,
        swap_batch: bool = False,
    ) -> torch.Tensor:
        m = self.model.model
        h = m.embed_tokens(input_ids)
        seq_len = input_ids.size(1)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(input_ids.size(0), -1)
        pos_emb = m.rotary_emb(h, pos_ids)

        # Frozen Prelude [0..loop_start)
        with torch.no_grad():
            h = self._run_layers(h, 0, self.loop_start, pos_emb, pos_ids)
        h_in = h.detach()

        def _middle_fn(u: torch.Tensor, _is_first: bool) -> torch.Tensor:
            return self._run_layers(u, self.loop_start, self.loop_end, pos_emb, pos_ids)

        intervention = {"mode": "swap_batch"} if swap_batch else None
        h_out, states = self.core(h_in, _middle_fn, num_steps=num_steps, intervention=intervention)

        # Frozen Coda [loop_end..end)
        h_final = self._run_layers(h_out, self.loop_end, len(m.layers), pos_emb, pos_ids)
        h_final = m.norm(h_final)
        return self.model.lm_head(h_final), states


def _collate_batch(batch: list[tuple[list[int], int, int]], pad_id: int, device: torch.device):
    max_l = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    last_pos = []
    targets = []
    for i, (p_ids, t_id, _k) in enumerate(batch):
        ids[i, : len(p_ids)] = torch.tensor(p_ids, dtype=torch.long)
        last_pos.append(len(p_ids) - 1)
        targets.append(t_id)
    return ids.to(device), torch.tensor(last_pos, device=device), torch.tensor(targets, device=device)


@torch.no_grad()
def eval_accuracy(
    wrapper: QwenMiddleLooper,
    dataset: list[tuple[list[int], int, int]],
    pad_id: int,
    device: torch.device,
    num_steps: int = 1,
    swap_batch: bool = False,
    batch_size: int = 8,
) -> dict[str, float]:
    wrapper.eval()
    correct_by_k: dict[int, list[int]] = {}
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        ids, lpos, tgts = _collate_batch(batch, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = wrapper.forward_logits(ids, num_steps=num_steps, swap_batch=swap_batch)
        preds = logits[torch.arange(len(batch), device=device), lpos].argmax(dim=-1)
        ok = (preds == tgts).cpu().tolist()
        for (_, _, k), hit in zip(batch, ok):
            correct_by_k.setdefault(k, []).append(int(hit))
    out = {f"k{k}_acc": round(float(np.mean(v)), 4) for k, v in sorted(correct_by_k.items())}
    all_hits = [h for v in correct_by_k.values() for h in v]
    out["mean_acc"] = round(float(np.mean(all_hits)), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 2.4: Piece 2 Multi-Hop Pointer-Chain Gate on Qwen2.5-1.5B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--train-steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=str, default="runs/brain_p24_qwen_recurrence")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[P2.4] Loading {args.model_id} in bf16 on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pad_id = tokenizer.eos_token_id or 0
    d_model = model.config.hidden_size

    train_id = build_pointer_dataset(tokenizer, n_samples=600, k_choices=(1, 2, 3), seed=101)
    val_id = build_pointer_dataset(tokenizer, n_samples=96, k_choices=(1, 2, 3), seed=202)
    val_ood = build_pointer_dataset(tokenizer, n_samples=120, k_choices=(4, 5, 6), seed=303)

    # 1. Frozen Baseline
    flat_zero = EqualUpdateFlatAdapter(n_embd=d_model, hidden_dim=512).to(device)
    w_frozen = QwenMiddleLooper(model, flat_zero)
    res_frozen_id = eval_accuracy(w_frozen, val_id, pad_id, device, num_steps=1)
    res_frozen_ood = eval_accuracy(w_frozen, val_ood, pad_id, device, num_steps=1)
    print(f"  [Frozen Base]    ID(K=1..3)={res_frozen_id} | OOD(K=4..6)={res_frozen_ood}", flush=True)

    # 2. Equal-Update Flat Control (r=1)
    print("\n[P2.4] Training Equal-Update Flat Control (r=1)...", flush=True)
    flat_core = EqualUpdateFlatAdapter(n_embd=d_model, hidden_dim=512).to(device)
    w_flat = QwenMiddleLooper(model, flat_core)
    opt_f = torch.optim.AdamW(flat_core.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(1337)
    flat_core.train()
    for step in range(1, args.train_steps + 1):
        idxs = rng.integers(0, len(train_id), size=args.batch_size)
        ids, lpos, tgts = _collate_batch([train_id[i] for i in idxs], pad_id, device)
        opt_f.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = w_flat.forward_logits(ids, num_steps=1)
            loss = F.cross_entropy(logits[torch.arange(args.batch_size, device=device), lpos].float(), tgts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flat_core.parameters(), 1.0)
        opt_f.step()
        if step % 80 == 0 or step == args.train_steps:
            print(f"  [Flat step {step:3d}] loss={loss.item():.4f}", flush=True)

    res_flat_id = eval_accuracy(w_flat, val_id, pad_id, device, num_steps=1)
    res_flat_ood = eval_accuracy(w_flat, val_ood, pad_id, device, num_steps=1)
    print(f"  [Flat Control]   ID(K=1..3)={res_flat_id} | OOD(K=4..6)={res_flat_ood}", flush=True)

    # 3. Recurrent Middle Canvas (R=2..3 at train -> R=1,2,4,6 at OOD eval + swap_batch)
    print("\n[P2.4] Training RecurrentMiddleCore(use_refine=False) on layers[10..15]...", flush=True)
    rec_core = RecurrentMiddleCore(n_embd=d_model, mix_dim=256, beta_inj_init=0.25, feedback=True, use_refine=False).to(device)
    w_rec = QwenMiddleLooper(model, rec_core)
    opt_r = torch.optim.AdamW(rec_core.parameters(), lr=args.lr, weight_decay=1e-4)
    rec_core.train()
    for step in range(1, args.train_steps + 1):
        idxs = rng.integers(0, len(train_id), size=args.batch_size)
        batch = [train_id[i] for i in idxs]
        ids, lpos, tgts = _collate_batch(batch, pad_id, device)
        r_train = int(rng.choice([2, 3]))
        opt_r.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, states = w_rec.forward_logits(ids, num_steps=r_train)
            loss = F.cross_entropy(logits[torch.arange(args.batch_size, device=device), lpos].float(), tgts) + participation_ratio_guard_loss(states)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rec_core.parameters(), 1.0)
        opt_r.step()
        if step % 80 == 0 or step == args.train_steps:
            print(f"  [Rec  step {step:3d}] r={r_train} loss={loss.item():.4f}", flush=True)

    rec_id = eval_accuracy(w_rec, val_id, pad_id, device, num_steps=3)
    rec_ood_by_r = {f"r{r}": eval_accuracy(w_rec, val_ood, pad_id, device, num_steps=r) for r in (1, 2, 4, 6)}
    rec_ood_r4_swap = eval_accuracy(w_rec, val_ood, pad_id, device, num_steps=4, swap_batch=True)

    best_rec_ood = max(v["mean_acc"] for v in rec_ood_by_r.values())
    d_vs_flat = best_rec_ood - res_flat_ood["mean_acc"]
    d_swap = rec_ood_by_r["r4"]["mean_acc"] - rec_ood_r4_swap["mean_acc"]
    verdict = "PASS" if (d_vs_flat >= 0.15 and d_swap >= 0.15) else ("PARTIAL" if d_vs_flat >= 0.05 and d_swap >= 0.05 else "FAIL")

    print(f"\n  [Recurrent ID]   r=3: {rec_id}", flush=True)
    for rk, rv in rec_ood_by_r.items():
        print(f"  [Recurrent OOD]  {rk}: {rv}", flush=True)
    print(f"  [Recurrent SWAP] r=4 swap_batch: {rec_ood_r4_swap} | dAcc_swap={d_swap:+.3f} | dAcc_vs_Flat={d_vs_flat:+.3f}", flush=True)
    print(f"  => P2.4 Verdict: {verdict}", flush=True)

    report = {
        "model_id": args.model_id,
        "frozen": {"id": res_frozen_id, "ood": res_frozen_ood},
        "flat_control": {"id": res_flat_id, "ood": res_flat_ood},
        "recurrent": {"id_r3": rec_id, "ood_by_r": rec_ood_by_r, "ood_r4_swap": rec_ood_r4_swap},
        "d_acc_vs_flat": round(d_vs_flat, 4),
        "d_acc_swap": round(d_swap, 4),
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[P2.4] Done in {report['elapsed_s']:.1f}s -> saved {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
