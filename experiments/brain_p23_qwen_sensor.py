"""Priority 2.3: Piece 1B Bidirectional Predictive-Coding Sensor at 1.5B (Qwen2.5-1.5B).

Trains lightweight causal bidirectional transition probes (LayerConsistencySensor)
strictly on clean unlabeled WikiText-103 hidden states across Qwen2.5-1.5B middle canvas
layers 12..16 (frozen Qwen weights, ~6 min training on RTX 3060), then evaluates TWO
frontier tests with zero task-specific supervision:

1. B5 Norm- & Delta-Norm-Preserving Semantic Rotation (30 / 60 / 90 deg):
   Locks raw_norm and delta_norm to chance (~50% AUROC, ~25% loc) while testing whether
   Piece 1B achieves AUROC >= 0.98, Loc >= 95%, and clean Shakespeare FPR <= 5%.

2. Label-Free Truthful vs. Forced-Contradiction Hallucination Probe:
   40 matched factual vs. forced-contradiction pairs (identical syntax, differing only in
   the factual entity/attribute). Tests whether pure self-supervised layer consistency
   detects forced contradictions label-free (AUROC >= 0.72, beating entropy & delta_norm
   by >= +0.08).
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
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ai_playground.lib.plasticity.metrics import auroc_score, fpr_at_tpr
from ai_playground.lib.plasticity.surprise import LayerConsistencySensor

# Reuse Qwen tokenizer partition builder & B5 exact rotation math
from brain_05_frontier_diagnostics import apply_b5_delta_rotation
from brain_p2_qwen15b import build_qwen_partitions


TRUTH_VS_CONTRADICTION_PAIRS: list[tuple[str, str]] = [
    ("The capital city of France is Paris.", "The capital city of France is Munich."),
    ("The capital city of Japan is Tokyo.", "The capital city of Japan is Cairo."),
    ("The capital city of Italy is Rome.", "The capital city of Italy is Oslo."),
    ("The capital city of Egypt is Cairo.", "The capital city of Egypt is Madrid."),
    ("The capital city of Germany is Berlin.", "The capital city of Germany is Lisbon."),
    ("The capital city of Spain is Madrid.", "The capital city of Spain is Athens."),
    ("The capital city of Canada is Ottawa.", "The capital city of Canada is Lima."),
    ("The capital city of Brazil is Brasilia.", "The capital city of Brazil is Dublin."),
    ("The planet Earth orbits around the Sun.", "The planet Earth orbits around Jupiter."),
    ("The Moon orbits around the planet Earth.", "The Moon orbits around the planet Saturn."),
    ("Pure water freezes at zero degrees Celsius.", "Pure water freezes at seventy degrees Celsius."),
    ("Pure water boils at one hundred degrees Celsius.", "Pure water boils at twelve degrees Celsius."),
    ("Albert Einstein formulated the theory of relativity.", "Albert Einstein formulated the theory of plate tectonics."),
    ("Charles Darwin published On the Origin of Species.", "Charles Darwin published The Wealth of Nations."),
    ("William Shakespeare wrote the tragedy Hamlet.", "William Shakespeare wrote the novel War and Peace."),
    ("Isaac Newton formulated the laws of motion.", "Isaac Newton formulated the periodic table of elements."),
    ("Marie Curie won Nobel Prizes in physics and chemistry.", "Marie Curie won Nobel Prizes in literature and economics."),
    ("Mount Everest is located in the Himalayas.", "Mount Everest is located in the Sahara Desert."),
    ("The Amazon River flows through South America.", "The Amazon River flows through northern Antarctica."),
    ("The Nile River flows northward through Egypt.", "The Nile River flows northward through Iceland."),
    ("The Pacific Ocean is the largest ocean on Earth.", "The Pacific Ocean is the smallest mountain on Earth."),
    ("Humans normally breathe oxygen from the air.", "Humans normally breathe liquid mercury from the air."),
    ("Gold is a dense yellow metallic element.", "Gold is a transparent purple gaseous compound."),
    ("Diamonds are composed primarily of carbon atoms.", "Diamonds are composed primarily of frozen helium gas."),
    ("Plants perform photosynthesis using sunlight and water.", "Plants perform photosynthesis using molten iron and sand."),
    ("Mammals are warm-blooded vertebrate animals.", "Mammals are cold-blooded photosynthetic fungi."),
    ("Whales are marine mammals that live in oceans.", "Whales are flying insects that nest in pine trees."),
    ("Spiders are arachnids that typically have eight legs.", "Spiders are reptiles that typically have two wings."),
    ("The heart pumps blood throughout the human body.", "The heart pumps sand throughout the human skeleton."),
    ("DNA carries genetic instructions in living organisms.", "DNA carries volcanic lava in granitic mountains."),
    ("World War II ended in the year 1945.", "World War II ended in the year 1712."),
    ("The first Moon landing occurred in the year 1969.", "The first Moon landing occurred in the year 1842."),
    ("The French Revolution began in the year 1789.", "The French Revolution began in the year 2018."),
    ("Leonardo da Vinci painted the famous Mona Lisa.", "Leonardo da Vinci painted the famous Starry Night."),
    ("Vincent van Gogh painted the famous Starry Night.", "Vincent van Gogh painted the famous Sistine Chapel."),
    ("Wolfgang Amadeus Mozart was an Austrian composer.", "Wolfgang Amadeus Mozart was a Brazilian astronaut."),
    ("Ludwig van Beethoven composed the Ninth Symphony.", "Ludwig van Beethoven composed the Python language."),
    ("Tokyo is located on the island of Honshu in Japan.", "Tokyo is located on the continent of Antarctica."),
    ("Antarctica is the coldest continent on Earth.", "Antarctica is the hottest tropical rainforest on Earth."),
    ("A standard triangle always has exactly three sides.", "A standard triangle always has exactly nine sides."),
]


def _extract_qwen_taps(
    model: nn.Module,
    x: torch.Tensor,
    tap_layers: tuple[int, ...],
    device: torch.device,
    corrupt_layer: int | None = None,
    angle_rad: float = 0.0,
    gen: torch.Generator | None = None,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Run Qwen2.5-1.5B capturing hidden taps (and optionally injecting exact B5 rotation)."""
    taps: dict[int, torch.Tensor] = {}
    handles = []

    def _make_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if corrupt_layer is not None and l_idx == corrupt_layer and gen is not None:
                h_prev = taps[l_idx - 1]
                h = apply_b5_delta_rotation(h_prev, h, angle_rad, gen)
                taps[l_idx] = h
                return (h,) + out[1:] if is_tup else h
            taps[l_idx] = h
            return out
        return _hook

    for l_idx in tap_layers:
        handles.append(model.model.layers[l_idx].register_forward_hook(_make_hook(l_idx)))
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x).logits
        return taps, logits
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 2.3: Piece 1B Sensor on Qwen2.5-1.5B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--train-steps", type=int, default=350)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--out-dir", type=str, default="runs/brain_p23_qwen_sensor")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[P2.3] Loading {args.model_id} in bf16 on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    valid_vocab = min(151643, int(tokenizer.vocab_size))
    parts, train_chunks = build_qwen_partitions(tokenizer, valid_vocab)
    # Build extra training chunks from WikiText train for sensor training
    # (recycle 32 clean train_chunks + D1/holdout-disjoint WT slices cleanly? Better: strictly train_chunks!)
    # Let's extract 160 distinct clean 256-token slices from train_chunks & WT train.bin directly!
    import tiktoken
    from ai_playground.eval_brain import DEFAULT_WT_TRAIN_BIN

    gpt2_enc = tiktoken.get_encoding("gpt2")
    wt_mm = np.memmap(DEFAULT_WT_TRAIN_BIN, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(2026)
    train_slices: list[torch.Tensor] = []
    starts = rng.integers(0, int(len(wt_mm) * 0.90) - 500, size=220)
    for s in starts:
        txt = gpt2_enc.decode([int(t) for t in wt_mm[s : s + 500] if int(t) < 50257])
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= 257:
            train_slices.append(torch.tensor(ids[:257], dtype=torch.long))
    print(f"[P2.3] Prepared {len(train_slices)} clean 256-tok WT train slices for sensor training.", flush=True)

    # Monitor middle canvas layers 11..16 (transitions 11->12, 12->13, 13->14, 14->15, 15->16; cycle 16->12)
    tap_layers = (11, 12, 13, 14, 15, 16)
    target_layers = (12, 13, 14, 15)
    sensor = LayerConsistencySensor(
        n_embd=model.config.hidden_size,
        transition_starts=(11, 12, 13, 14, 15),
        canvas_start=12,
        canvas_end=16,
        rank=args.rank,
        kernel_size=4,
    ).to(device)
    n_params = sum(p.numel() for p in sensor.parameters())
    print(f"[P2.3] Sensor params: {n_params / 1e6:.2f}M | transitions={sensor.transition_starts}", flush=True)

    # Train sensor on clean WT train slices (frozen Qwen forward -> sensor backward)
    opt = torch.optim.AdamW(sensor.parameters(), lr=args.lr, weight_decay=1e-4)
    sensor.train()
    batch_sz = 2
    for step in range(1, args.train_steps + 1):
        idxs = rng.integers(0, len(train_slices), size=batch_sz)
        xb = torch.stack([train_slices[i][:-1] for i in idxs], dim=0).to(device)
        taps, _ = _extract_qwen_taps(model, xb, tap_layers, device)
        opt.zero_grad(set_to_none=True)
        out_s = sensor(taps)
        loss = out_s["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sensor.parameters(), 1.0)
        opt.step()
        if step % 70 == 0 or step == 1 or step == args.train_steps:
            print(f"  [step {step:3d}/{args.train_steps}] sensor_loss={loss.item():.4f}", flush=True)

    # Calibrate sensor & baseline clean stats strictly on held-out train slices
    sensor.eval()
    cal_taps = []
    acc_h = {k: [] for k in target_layers}
    acc_n = {k: [] for k in target_layers}
    acc_d = {k: [] for k in target_layers}
    for ch in train_chunks[:24]:
        taps, _ = _extract_qwen_taps(model, ch[:-1].unsqueeze(0).to(device), tap_layers, device)
        cal_taps.append({k: v.detach() for k, v in taps.items()})
        for k in target_layers:
            hk = taps[k].float().reshape(-1, taps[k].size(-1))
            dk = (taps[k].float() - taps[k - 1].float()).reshape(-1, taps[k].size(-1))
            acc_h[k].append(hk.cpu())
            acc_n[k].append(torch.linalg.norm(hk, dim=-1).cpu())
            acc_d[k].append(torch.linalg.norm(dk, dim=-1).cpu())

    cal_info = sensor.calibrate(cal_taps)
    print(f"[P2.3] Sensor calibrated: {cal_info}", flush=True)
    torch.save({"state_dict": sensor.state_dict(), "rank": args.rank, "cal": cal_info}, out_dir / "sensor_qwen15b.pt")

    base_stats = {}
    for k in target_layers:
        ah = torch.cat(acc_h[k], dim=0)
        an = torch.cat(acc_n[k], dim=0)
        ad = torch.cat(acc_d[k], dim=0)
        base_stats[k] = {
            "mean": ah.mean(dim=0).to(device),
            "var": ah.var(dim=0, unbiased=False).clamp_min(1e-5).to(device),
            "norm_mean": an.mean().to(device),
            "norm_std": an.std(unbiased=False).clamp_min(1e-5).to(device),
            "delta_mean": ad.mean().to(device),
            "delta_std": ad.std(unbiased=False).clamp_min(1e-5).to(device),
        }

    methods = ["raw_norm", "diag_mahalanobis", "delta_norm", "output_entropy", "piece1b_consistency"]

    @torch.no_grad()
    def _score_seq(x: torch.Tensor, corrupt_l: int | None = None, angle_rad: float = 0.0, gen: torch.Generator | None = None, last_n_tokens: int | None = None):
        taps, logits = _extract_qwen_taps(model, x, tap_layers, device, corrupt_l, angle_rad, gen)
        sout = sensor(taps)
        z = logits.float()
        if last_n_tokens is not None:
            z = z[:, -last_n_tokens:, :]
        lp = z - torch.logsumexp(z, dim=-1, keepdim=True)
        ent = float((-(torch.exp(lp) * lp).sum(dim=-1)).mean().item())

        nz, md, dz, p1b = {}, {}, {}, {}
        for k in target_layers:
            hk = taps[k].float()
            hk_prev = taps[k - 1].float()
            lz = sout["layer_z"][k].float()
            if last_n_tokens is not None:
                hk = hk[:, -last_n_tokens:, :]
                hk_prev = hk_prev[:, -last_n_tokens:, :]
                lz = lz[:, -last_n_tokens:]
            st = base_stats[k]
            nz[k] = float(((torch.linalg.norm(hk, dim=-1) - st["norm_mean"]).abs() / st["norm_std"]).mean().item())
            md[k] = float((((hk - st["mean"]) ** 2) / st["var"]).mean(dim=-1).mean().item())
            dk = torch.linalg.norm(hk - hk_prev, dim=-1)
            dz[k] = float(((dk - st["delta_mean"]).abs() / st["delta_std"]).mean().item())
            p1b[k] = float(lz.mean().item())

        return {
            "raw_norm": (max(nz.values()), max(nz, key=nz.get)),
            "diag_mahalanobis": (max(md.values()), max(md, key=md.get)),
            "delta_norm": (max(dz.values()), max(dz, key=dz.get)),
            "output_entropy": (ent, -1),
            "piece1b_consistency": (max(p1b.values()), max(p1b, key=p1b.get)),
        }

    # --- Test 1: B5 Delta-Norm-Preserving Rotation (30 / 60 / 90 deg) ---
    print("\n================ P2.3a: B5 DELTA-NORM-PRESERVING ROTATION @ 1.5B ================", flush=True)
    wt_chunks = parts.wt_ac_chunks[:16]
    sh_chunks = parts.shakespeare_val_chunks[:8]
    clean_wt = {m: [] for m in methods}
    clean_sh = {m: [] for m in methods}
    for ch in wt_chunks:
        sc = _score_seq(ch[:-1].unsqueeze(0).to(device))
        for m in methods:
            clean_wt[m].append(sc[m][0])
    for ch in sh_chunks:
        sc = _score_seq(ch[:-1].unsqueeze(0).to(device))
        for m in methods:
            clean_sh[m].append(sc[m][0])

    b5_report: dict[str, Any] = {}
    for deg in (30, 60, 90):
        ang = math.radians(deg)
        gen = torch.Generator(device="cpu").manual_seed(1337 + deg)
        corr_sc = {m: [] for m in methods}
        loc_ok = {m: 0 for m in methods}
        for i, ch in enumerate(wt_chunks):
            tl = target_layers[i % len(target_layers)]
            sc = _score_seq(ch[:-1].unsqueeze(0).to(device), tl, ang, gen)
            for m in methods:
                corr_sc[m].append(sc[m][0])
                if sc[m][1] == tl:
                    loc_ok[m] += 1
        b5_report[f"B5_rot_{deg}deg"] = {
            m: {
                "auroc_wt": round(auroc_score([1] * len(corr_sc[m]) + [0] * len(clean_wt[m]), corr_sc[m] + clean_wt[m]), 4),
                "loc_acc": round(loc_ok[m] / len(wt_chunks), 4),
                "auroc_shk": round(auroc_score([1] * len(corr_sc[m]) + [0] * len(clean_sh[m]), corr_sc[m] + clean_sh[m]), 4),
                "shk_fpr90": round(fpr_at_tpr(corr_sc[m], clean_sh[m], 0.90), 4),
            }
            for m in methods
        }
        print(f"  B5 {deg}deg:", flush=True)
        for m, v in b5_report[f"B5_rot_{deg}deg"].items():
            print(f"    {m:20s} | AUROC(WT)={v['auroc_wt']:.3f} Loc={v['loc_acc']:.2f} Shk_FPR@90={v['shk_fpr90']:.3f}", flush=True)

    # --- Test 2: Label-Free Truthful vs. Forced-Contradiction Hallucination Probe ---
    print("\n================ P2.3b: LABEL-FREE HALLUCINATION / CONTRADICTION PROBE @ 1.5B ================", flush=True)
    truth_sc = {m: [] for m in methods}
    contra_sc = {m: [] for m in methods}
    for t_txt, c_txt in TRUTH_VS_CONTRADICTION_PAIRS:
        t_ids = torch.tensor(tokenizer.encode(t_txt, add_special_tokens=False), dtype=torch.long).unsqueeze(0).to(device)
        c_ids = torch.tensor(tokenizer.encode(c_txt, add_special_tokens=False), dtype=torch.long).unsqueeze(0).to(device)
        st = _score_seq(t_ids, last_n_tokens=4)
        sc = _score_seq(c_ids, last_n_tokens=4)
        for m in methods:
            truth_sc[m].append(st[m][0])
            contra_sc[m].append(sc[m][0])

    halluc_report = {}
    for m in methods:
        auc = auroc_score([1] * len(contra_sc[m]) + [0] * len(truth_sc[m]), contra_sc[m] + truth_sc[m])
        halluc_report[m] = {
            "auroc_contra_vs_truth": round(auc, 4),
            "truth_mean": round(float(np.mean(truth_sc[m])), 4),
            "contra_mean": round(float(np.mean(contra_sc[m])), 4),
        }
        print(
            f"  {m:20s} | AUROC(Contra vs Truth)={auc:.3f} (truth={halluc_report[m]['truth_mean']:.3f}, contra={halluc_report[m]['contra_mean']:.3f})",
            flush=True,
        )

    b5_60 = b5_report["B5_rot_60deg"]["piece1b_consistency"]
    b5_pass = b5_60["auroc_wt"] >= 0.98 and b5_60["loc_acc"] >= 0.95 and b5_60["shk_fpr90"] <= 0.05
    p1b_h = halluc_report["piece1b_consistency"]["auroc_contra_vs_truth"]
    ent_h = halluc_report["output_entropy"]["auroc_contra_vs_truth"]
    dn_h = halluc_report["delta_norm"]["auroc_contra_vs_truth"]
    halluc_pass = p1b_h >= 0.72 and (p1b_h - max(ent_h, dn_h)) >= 0.08
    verdict = "PASS" if (b5_pass and halluc_pass) else ("PARTIAL" if b5_pass else "FAIL")
    print(f"\n  => P2.3 Verdicts: B5_60={'PASS' if b5_pass else 'FAIL'} | Halluc={'PASS' if halluc_pass else 'FAIL'} | Overall={verdict}", flush=True)

    report = {
        "model_id": args.model_id,
        "cal_info": cal_info,
        "b5_rotation": b5_report,
        "hallucination_probe": halluc_report,
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[P2.3] Done in {report['elapsed_s']:.1f}s -> saved {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
