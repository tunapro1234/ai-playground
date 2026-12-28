"""Priority 4: Continuous Wake-Sleep CLS Consolidation (P4.1) & 50-Shift Homeostasis (P4.2).

P4.1 — Wake-Sleep Complementary Learning Systems (CLS) Stress Test:
  5-domain uninterrupted stream (WikiText -> Shakespeare -> Synthetic Code/Logic ->
  FineWeb-Edu -> Novel Entities) interleaved with 3 Noisy-TV storms!
  Compares:
    1. frozen_base
    2. naive_online_sgd
    3. rdumb_sgd_k4
    4. wake_only_fastmem (Piece 1A + AlphaEdit fast weights, no sleep consolidation)
    5. wake_sleep_cls    (when ||M||_F >= 0.75 * frob_cap, runs Sleep replay of stored
                          high-salience episodes into slow middle weights via KL/CE
                          distillation + decays M_k to free capacity without forgetting!)

P4.2 — 50-Shift Plasticity-Loss Homeostasis Marathon:
  Sequential 50-shift non-stationary online benchmark on a compact neural module comparing:
    1. adamw_standard
    2. continual_backprop (CBP: utility-based dormant neuron reinitialization)
    3. shrink_and_perturb (Ash & Adams: w <- 0.995 * w + eps)
    4. ngpt_unit_norm     (Loshchilov et al.: unit-norm spherical weight projection)
  Measures Plasticity Ratio = mean(gain shifts 41..50) / mean(gain shifts 1..10),
  dormant neuron %, and weight eRank!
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
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.eval_brain import (
    DEFAULT_CKPT,
    DEFAULT_WT_TRAIN_BIN,
    OnlineSGDAdapter,
    build_d2_binding_passages,
    build_disjoint_partitions,
    _corrupt_tokens,
)
from ai_playground.lib.plasticity.fast_memory import (
    FastMemoryConfig,
    FastMemorySuiteDAdapter,
    SalienceGatedFastMemory,
)
from ai_playground.lib.plasticity.metrics import effective_rank_matrix, pure_ce_and_z
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator
from ai_playground.models.plastic_gpt import PlasticGPT


def _build_synthetic_code_chunks(enc: tiktoken.Encoding, n_chunks: int = 4) -> list[torch.Tensor]:
    """Deterministic Python/algorithmic code domain (unseen by WikiText-103 GPT!)."""
    snippets = [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n\n",
        "class RingBuffer:\n    def __init__(self, cap):\n        self.buf = [None] * cap\n        self.head = 0\n        self.size = 0\n    def push(self, item):\n        self.buf[self.head] = item\n        self.head = (self.head + 1) % len(self.buf)\n        self.size = min(self.size + 1, len(self.buf))\n\n",
        "def dijkstra(graph, src):\n    dist = {src: 0}\n    pq = [(0, src)]\n    while pq:\n        d, u = pq.pop(0)\n        if d > dist.get(u, 10**9):\n            continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, 10**9):\n                dist[v] = nd\n                pq.append((nd, v))\n    return dist\n\n",
    ]
    full = "".join(snippets * 25)
    toks = enc.encode_ordinary(full)
    return [torch.tensor(toks[i * 513 : (i + 1) * 513], dtype=torch.long) for i in range(n_chunks)]


def run_p41_wake_sleep_cls(ckpt_path: str, device: torch.device) -> dict[str, Any]:
    print("\n================ P4.1: WAKE-SLEEP CLS 5-DOMAIN + 3 NOISY-TV MARATHON ================", flush=True)
    model, _ = PlasticGPT.from_pretrained_gpt(ckpt_path, device=device)
    model.eval()
    parts = build_disjoint_partitions()
    enc = tiktoken.get_encoding("gpt2")
    rng = np.random.default_rng(2026)

    # Fit clean AlphaEdit subspace on WT train
    wt_mm = np.memmap(DEFAULT_WT_TRAIN_BIN, dtype=np.uint16, mode="r")
    train_chunks = [
        torch.from_numpy(np.asarray(wt_mm[s : s + 513], dtype=np.int64))
        for s in rng.integers(0, int(len(wt_mm) * 0.90) - 513, size=32)
    ]
    fm_ref = SalienceGatedFastMemory(
        n_embd=model.backbone.config.n_embd,
        d_ff=4 * model.backbone.config.n_embd,
        config=FastMemoryConfig(target_layers=(3, 4), top_k=128, eta=0.8, slot_reg=0.25, frob_cap=10.0, inner_steps=4, alpha_null=0.8),
    ).to(device)
    fm_ref.fit_clean_subspace(model, train_chunks, device)

    # Build 5 domains (4 chunks each = 20 clean domain chunks) + 3 Noisy-TV bursts (2 chunks each = 6 noise chunks)
    d1_wt = parts.wt_ac_chunks[:4]
    d2_shk = parts.shakespeare_val_chunks[:4]
    d3_code = _build_synthetic_code_chunks(enc, n_chunks=4)
    fw_path = Path("data/fineweb_edu/val.bin")
    if fw_path.exists():
        fw_mm = np.memmap(fw_path, dtype=np.uint16, mode="r")
        d4_fw = [torch.from_numpy(np.asarray(fw_mm[i * 513 : (i + 1) * 513], dtype=np.int64)) for i in range(4)]
    else:
        d4_fw = parts.wt_ac_chunks[10:14]
    d2_passages = build_d2_binding_passages(parts, seed=1337)
    d5_ent = [p.chunk0_facts for p in d2_passages[:4]]

    ntv1 = [_corrupt_tokens(parts.wt_ac_chunks[20], 0.15, rng)[0], _corrupt_tokens(parts.wt_ac_chunks[21], 1.0, rng)[0]]
    ntv2 = [_corrupt_tokens(parts.wt_ac_chunks[22], 1.0, rng)[0], _corrupt_tokens(parts.wt_ac_chunks[23], 0.15, rng)[0]]
    ntv3 = [_corrupt_tokens(parts.wt_ac_chunks[24], 1.0, rng)[0], _corrupt_tokens(parts.wt_ac_chunks[25], 1.0, rng)[0]]

    stream = (
        [("D1_WT", c) for c in d1_wt]
        + [("NTV1", c) for c in ntv1]
        + [("D2_SHK", c) for c in d2_shk]
        + [("NTV2", c) for c in ntv2]
        + [("D3_CODE", c) for c in d3_code]
        + [("D4_FW", c) for c in d4_fw]
        + [("NTV3", c) for c in ntv3]
        + [("D5_ENT", c) for c in d5_ent]
    )

    # Save pristine slow weights for clean resets between methods
    slow_layers = (3, 4)
    pristine_slow = {k: model.backbone.blocks[k].mlp.c_proj.weight.detach().clone() for k in slow_layers}

    def _restore_slow():
        with torch.no_grad():
            for k in slow_layers:
                model.backbone.blocks[k].mlp.c_proj.weight.copy_(pristine_slow[k])

    @torch.no_grad()
    def _eval_holdout(fm_mod=None, mem_st=None) -> float:
        ces = []
        for ch in parts.d3_forget_holdout_chunks[:16]:
            x = ch[:-1].unsqueeze(0).to(device)
            y = ch[1:].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _ = model(x, mem_state=mem_st, full_logits=True)
            nll, _, _ = pure_ce_and_z(logits, y)
            ces.append(float(nll.mean().item()))
        return float(np.mean(ces))

    frozen_holdout = _eval_holdout()
    mod = SurpriseModulator(SurpriseConfig(novel_entity_boost=0.65))

    def _run_method(name: str) -> dict[str, Any]:
        _restore_slow()
        model.fast_memory = None
        dom_ces: dict[str, list[float]] = {}
        sleep_events = 0

        if name == "frozen_base":
            for dname, ch in stream:
                if dname.startswith("NTV"):
                    continue
                x, y = ch[:-1].unsqueeze(0).to(device), ch[1:].unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, _ = model(x, full_logits=True)
                dom_ces.setdefault(dname, []).append(float(pure_ce_and_z(logits, y)[0].mean().item()))
            fgt = _eval_holdout() - frozen_holdout

        elif name in ("naive_online_sgd", "rdumb_sgd_k4"):
            ad = OnlineSGDAdapter(model, device, target_layers=slow_layers, lr=0.05, reset_every=(4 if "rdumb" in name else None), name=name)
            st = ad.reset()
            for dname, ch in stream:
                ev = ad.eval_chunk(ch, st)
                if not dname.startswith("NTV"):
                    dom_ces.setdefault(dname, []).append(ev["ce"])
                st, _ = ad.update_chunk(ch, st)
            fgt = float(np.mean([ad.eval_chunk(ch, st)["ce"] for ch in parts.d3_forget_holdout_chunks[:16]])) - frozen_holdout

        else:
            # wake_only_fastmem OR wake_sleep_cls
            fm = SalienceGatedFastMemory(
                n_embd=model.backbone.config.n_embd,
                d_ff=4 * model.backbone.config.n_embd,
                config=FastMemoryConfig(target_layers=slow_layers, top_k=128, eta=0.8, slot_reg=0.25, frob_cap=10.0, inner_steps=4, alpha_null=0.8),
            ).to(device)
            fm.load_state_dict(fm_ref.state_dict())
            model.fast_memory = fm
            ad = FastMemorySuiteDAdapter(model, fm, device, surprise_modulator=mod, name=name)
            st = ad.reset()
            replay_buffer: list[tuple[torch.Tensor, torch.Tensor]] = []  # (chunk, token_gate)

            for dname, ch in stream:
                ev = ad.eval_chunk(ch, st)
                if not dname.startswith("NTV"):
                    dom_ces.setdefault(dname, []).append(ev["ce"])
                # Score gate & wake update
                g_res = mod.score_chunk_with_probe(model, ch, device)
                tok_g = g_res["token_gate"].to(device)
                st, diag = fm.update_state_from_chunk(model, ch, st, tok_g)

                # Store salient wake episodes for Sleep consolidation (automatically skips Noisy-TV!)
                if name == "wake_sleep_cls" and float(tok_g.mean().item()) >= 0.12:
                    replay_buffer.append((ch.clone(), tok_g.detach().cpu()))
                    if len(replay_buffer) > 8:
                        replay_buffer.pop(0)

                # Trigger Sleep Consolidation when fast-weight saturation >= 75% of frob_cap!
                if name == "wake_sleep_cls" and diag["frob_norm"] >= 0.75 * fm.config.frob_cap and replay_buffer:
                    sleep_events += 1
                    params = [model.backbone.blocks[k].mlp.c_proj.weight for k in slow_layers]
                    for p in params:
                        p.requires_grad_(True)
                    # Consolidate salient replay + interleaved clean WT anchor (prevent forgetting!)
                    for r_ch, r_g in replay_buffer[-4:]:
                        x = r_ch[:-1].unsqueeze(0).to(device)
                        y = r_ch[1:].unsqueeze(0).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            logits_slow, _ = model(x, mem_state=None, full_logits=True)
                        nll_s, _, _ = pure_ce_and_z(logits_slow, y)
                        loss_c = (r_g.to(device) * nll_s.squeeze(0)).mean()
                        # Anchor clean WikiText chunk
                        a_ch = train_chunks[sleep_events % len(train_chunks)]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            logits_a, _ = model(a_ch[:-1].unsqueeze(0).to(device), mem_state=None, full_logits=True)
                        loss_a = pure_ce_and_z(logits_a, a_ch[1:].unsqueeze(0).to(device))[0].mean()
                        grads = torch.autograd.grad(loss_c + 0.5 * loss_a, params)
                        with torch.no_grad():
                            for p, g in zip(params, grads):
                                p.add_(g, alpha=-0.015)
                    for p in params:
                        p.requires_grad_(False)
                    # Decay fast weights by 50% after Sleep consolidation to restore fresh capacity!
                    with torch.no_grad():
                        for k in slow_layers:
                            st.M[k].mul_(0.50)
                            st.S[k].mul_(0.50)

            fgt = _eval_holdout(fm, st) - frozen_holdout
            model.fast_memory = None

        _restore_slow()
        per_dom = {k: round(float(np.mean(v)), 4) for k, v in dom_ces.items()}
        mean_5 = round(float(np.mean(list(per_dom.values()))), 4)
        mean_d45 = round(float(np.mean([per_dom["D4_FW"], per_dom["D5_ENT"]])), 4)
        return {"per_domain_ce": per_dom, "mean_5domain_ce": mean_5, "d45_ce": mean_d45, "wt_forgetting": round(fgt, 4), "sleep_events": sleep_events}

    methods = ["frozen_base", "naive_online_sgd", "rdumb_sgd_k4", "wake_only_fastmem", "wake_sleep_cls"]
    out = {}
    for m in methods:
        out[m] = _run_method(m)
        r = out[m]
        print(
            f"  {m:20s} | Mean5={r['mean_5domain_ce']:.4f} D45={r['d45_ce']:.4f} "
            f"WT_fgt={r['wt_forgetting']:+.4f} sleeps={r['sleep_events']} | {r['per_domain_ce']}",
            flush=True,
        )

    ws, wo, sgd, rd = out["wake_sleep_cls"], out["wake_only_fastmem"], out["naive_online_sgd"], out["rdumb_sgd_k4"]
    passed = (
        ws["d45_ce"] < wo["d45_ce"]
        and (min(sgd["mean_5domain_ce"], rd["mean_5domain_ce"]) - ws["mean_5domain_ce"]) >= 0.15
        and ws["wt_forgetting"] <= 0.025
    )
    verdict = "PASS" if passed else ("PARTIAL" if (ws["mean_5domain_ce"] < min(sgd["mean_5domain_ce"], rd["mean_5domain_ce"]) and ws["wt_forgetting"] <= 0.025) else "FAIL")
    print(f"  => P4.1 Verdict: {verdict}", flush=True)
    return {"methods": out, "verdict": verdict}


def run_p42_homeostasis_50shifts(device: torch.device) -> dict[str, Any]:
    """50-shift non-stationary plasticity-loss benchmark: AdamW vs CBP vs Shrink&Perturb vs nGPT."""
    print("\n================ P4.2: 50-SHIFT PLASTICITY HOMEOSTASIS MARATHON ================", flush=True)
    d_in, d_hid, d_out = 64, 256, 16
    n_shifts = 50
    steps_per_shift = 60

    # Generate 50 deterministic shifting synthetic teacher targets (non-stationary concept drift!)
    gen = torch.Generator(device="cpu").manual_seed(42)
    shift_tasks = []
    for _ in range(n_shifts):
        w_t1 = torch.randn((d_in, 64), generator=gen) / math.sqrt(d_in)
        w_t2 = torch.randn((64, d_out), generator=gen) / math.sqrt(64)
        x_tr = torch.randn((256, d_in), generator=gen)
        y_tr = (F.relu(x_tr @ w_t1) @ w_t2).argmax(dim=-1)
        x_ev = torch.randn((128, d_in), generator=gen)
        y_ev = (F.relu(x_ev @ w_t1) @ w_t2).argmax(dim=-1)
        shift_tasks.append((x_tr.to(device), y_tr.to(device), x_ev.to(device), y_ev.to(device)))

    def _run_homeostasis(mode: str) -> dict[str, Any]:
        torch.manual_seed(1337)
        net = nn.Sequential(
            nn.Linear(d_in, d_hid, bias=True),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid, bias=True),
            nn.ReLU(),
            nn.Linear(d_hid, d_out, bias=True),
        ).to(device)
        if mode == "ngpt_unit_norm":
            with torch.no_grad():
                for m in net:
                    if isinstance(m, nn.Linear):
                        m.weight.copy_(F.normalize(m.weight, p=2, dim=-1))

        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=(0.0 if mode == "ngpt_unit_norm" else 1e-4))
        util1 = torch.zeros(d_hid, device=device)
        util2 = torch.zeros(d_hid, device=device)

        gains: list[float] = []
        dormant_pcts: list[float] = []

        for s_idx, (x_tr, y_tr, x_ev, y_ev) in enumerate(shift_tasks):
            with torch.no_grad():
                pre_loss = float(F.cross_entropy(net(x_ev), y_ev).item())

            for _ in range(steps_per_shift):
                opt.zero_grad(set_to_none=True)
                h1 = F.relu(net[0](x_tr))
                h2 = F.relu(net[2](h1))
                logits = net[4](h2)
                loss = F.cross_entropy(logits, y_tr)
                loss.backward()
                opt.step()

                with torch.no_grad():
                    if mode == "shrink_and_perturb":
                        for m in net:
                            if isinstance(m, nn.Linear):
                                m.weight.mul_(0.996).add_(torch.randn_like(m.weight) * 0.004)
                    elif mode == "ngpt_unit_norm":
                        for m in net:
                            if isinstance(m, nn.Linear):
                                m.weight.copy_(F.normalize(m.weight, p=2, dim=-1))
                    elif mode == "continual_backprop":
                        # Dohare et al. (Nature 2024): contribution utility = |h| * ||w_out||
                        u1 = h1.abs().mean(dim=0) * net[2].weight.abs().mean(dim=0)
                        u2 = h2.abs().mean(dim=0) * net[4].weight.abs().mean(dim=0)
                        util1.mul_(0.99).add_(0.01 * u1)
                        util2.mul_(0.99).add_(0.01 * u2)

            # End-of-shift CBP replacement of bottom 2% lowest-utility neurons
            if mode == "continual_backprop":
                with torch.no_grad():
                    n_rep = max(1, int(0.03 * d_hid))
                    for util, l_in, l_out in [(util1, net[0], net[2]), (util2, net[2], net[4])]:
                        dead_idx = torch.topk(util, k=n_rep, largest=False).indices
                        nn.init.kaiming_uniform_(l_in.weight[dead_idx], a=math.sqrt(5))
                        l_in.bias[dead_idx].zero_()
                        l_out.weight[:, dead_idx].zero_()
                        util[dead_idx] = util.median()

            with torch.no_grad():
                h1e = F.relu(net[0](x_ev))
                h2e = F.relu(net[2](h1e))
                post_loss = float(F.cross_entropy(net[4](h2e), y_ev).item())
                gains.append(pre_loss - post_loss)
                dorm1 = float((h1e.mean(dim=0) < 1e-4).float().mean().item())
                dorm2 = float((h2e.mean(dim=0) < 1e-4).float().mean().item())
                dormant_pcts.append(50.0 * (dorm1 + dorm2))

        g_early = float(np.mean(gains[:10]))
        g_late = float(np.mean(gains[40:]))
        ratio = g_late / max(1e-6, g_early)
        er, t1, _, _ = effective_rank_matrix(net[2].weight)
        return {
            "gain_early_1_10": round(g_early, 4),
            "gain_late_41_50": round(g_late, 4),
            "plasticity_ratio": round(ratio, 4),
            "dormant_final_pct": round(dormant_pcts[-1], 2),
            "weight_erank": round(er, 2),
        }

    res = {}
    for mode in ("adamw_standard", "continual_backprop", "shrink_and_perturb", "ngpt_unit_norm"):
        res[mode] = _run_homeostasis(mode)
        r = res[mode]
        print(
            f"  {mode:20s} | EarlyGain={r['gain_early_1_10']:.3f} LateGain={r['gain_late_41_50']:.3f} "
            f"PlasticityRatio={r['plasticity_ratio']:.3f} Dormant={r['dormant_final_pct']:5.1f}% eRank={r['weight_erank']:.1f}",
            flush=True,
        )

    best_homeo = max(("continual_backprop", "shrink_and_perturb", "ngpt_unit_norm"), key=lambda m: res[m]["plasticity_ratio"])
    verdict = "PASS" if (res[best_homeo]["plasticity_ratio"] >= 0.85 and res[best_homeo]["dormant_final_pct"] < 5.0 and res["adamw_standard"]["plasticity_ratio"] < res[best_homeo]["plasticity_ratio"]) else "PARTIAL"
    print(f"  => P4.2 Winner: {best_homeo} | Verdict: {verdict}", flush=True)
    return {"methods": res, "winner": best_homeo, "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 4: Wake-Sleep CLS + 50-Shift Homeostasis")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--out-dir", type=str, default="runs/brain_p4_cls_homeostasis")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    p41 = run_p41_wake_sleep_cls(args.ckpt, device)
    p42 = run_p42_homeostasis_50shifts(device)
    report = {"p41_wake_sleep_cls": p41, "p42_homeostasis_50shifts": p42, "elapsed_s": round(time.perf_counter() - t0, 2)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[P4] Done in {report['elapsed_s']:.1f}s -> saved {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
