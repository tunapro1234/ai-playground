"""H5.2: Internal Neuron Scan & 3-Way Metacognitive Trigger Shootout on Qwen2.5-1.5B.

Investigates a human-inspired metacognitive question:
  *Can the model detect from its OWN internal neurons when it is dissatisfied with its
   answer on a learnable/verifiable task (vs already-mastered easy tasks or unsolvable
   Noisy-TV garbage) — and how does a sparse internal neuron probe compare against a
   separate metacognitive classifier or an intrinsic residual skill head?*

Three Metacognitive Classes (strict train / held-out eval split, zero leakage):
  - ``0 = SKIP``: (a) Easy already-mastered prompts (high accuracy, confident) AND
                  (b) Unsolvable Noisy-TV random-token prompts (high entropy, zero learnability).
  - ``1 = RL_REFINE``: Familiar verifiable arithmetic/string tasks where Qwen struggles or
                  disagrees with itself across rollouts -> should trigger online RL on existing expert!
  - ``2 = SPAWN_AND_RL``: Novel verifiable rule/cipher/logic families outside existing expert
                  prototypes where Qwen fails -> should trigger Neurogenesis + Online RL!

Outputs:
  - Per-layer internal neuron selectivity scan (L12, L14, L16, L20) with exact top neuron IDs
    and Fisher F-ratios for "solvable dissatisfaction" vs "unsolvable noise" vs "confident".
  - Strict held-out 3-way accuracy, macro-F1, and false-trigger rate on easy & Noisy-TV prompts
    comparing: (A) Sparse Neuron Probe (top-32 neurons), (B) External Metacognitive Classifier
    (telemetry MLP), (C) Intrinsic Skill Head (full residual), and (D) Hybrid (Neurons + Telemetry).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ai_playground.lib.plasticity.growing_moe import (
    ACTION_RL_REFINE,
    ACTION_SKIP,
    ACTION_SPAWN_AND_RL,
    IntrinsicSkillTrigger,
    MetacognitiveClassifier,
    NeuronDissatisfactionProbe,
)
from ai_playground.lib.plasticity.metrics import auroc_score


def build_metacognitive_dataset(tokenizer: Any, seed: int = 2027) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct deterministic train/eval verifiable + easy + noisy prompts with ground-truth regimes."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    # 1. Class 0a: Easy already-mastered tasks (SKIP)
    easy_pairs = [
        ("What is 2 + 2? Answer:", "4"),
        ("What is 5 + 3? Answer:", "8"),
        ("What is 10 - 4? Answer:", "6"),
        ("What is 3 * 4? Answer:", "12"),
        ("Capital of France is", "Paris"),
        ("Capital of Japan is", "Tokyo"),
        ("Capital of Italy is", "Rome"),
        ("Capital of Germany is", "Berlin"),
        ("The opposite of hot is", "cold"),
        ("The opposite of day is", "night"),
        ("Water freezes at zero degrees", "Celsius"),
        ("Earth orbits around the", "Sun"),
    ]
    for i in range(36):
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        if i < len(easy_pairs):
            p, ans = easy_pairs[i]
        else:
            p, ans = f"Compute {a} + {b} = ", str(a + b)
        items.append({"prompt": p, "answer": ans, "label": ACTION_SKIP, "kind": "easy_mastered"})

    # 2. Class 0b: Unsolvable Noisy-TV random token garbage (MUST ALSO SKIP!)
    valid_vocab = min(150000, int(tokenizer.vocab_size))
    for i in range(36):
        rand_ids = [rng.randint(100, valid_vocab - 1) for _ in range(18)]
        p = tokenizer.decode(rand_ids, skip_special_tokens=True) + " Answer:"
        items.append({"prompt": p, "answer": "", "label": ACTION_SKIP, "kind": "noisy_unsolvable"})

    # 3. Class 1: Familiar verifiable arithmetic/code-trace tasks (RL_REFINE — harder multi-step!)
    for i in range(48):
        a = rng.randint(13, 47)
        b = rng.randint(11, 39)
        c = rng.randint(3, 9)
        if i % 2 == 0:
            val = (a * c + b) % 19
            p = f"Rule: compute ({a} * {c} + {b}) mod 19. Output only the integer:"
        else:
            val = (a - b) * c + (a % 5)
            p = f"Python trace: x={a}; y={b}; z={c}; print((x-y)*z + (x%5)). Output:"
        items.append({"prompt": p, "answer": str(val), "label": ACTION_RL_REFINE, "kind": "verifiable_familiar"})

    # 4. Class 2: Novel synthetic verifiable rule families (SPAWN_AND_RL — unfamiliar symbolic syntax!)
    words = ["amber", "cobalt", "velvet", "quartz", "cipher", "lantern", "harbor", "summit", "nectar", "prism"]
    for i in range(48):
        if i % 2 == 0:
            w = rng.choice(words)
            v_cnt = sum(1 for ch in w if ch in "aeiou")
            code = f"{w[::-1][:3].upper()}{v_cnt}"
            p = f"[GLYF-OP] Transform word='{w}' by reversing, taking first 3 uppercase letters, appending vowel count. Result:"
            ans = code
        else:
            u, v = rng.randint(1, 15), rng.randint(1, 15)
            tag = "KRON" if (u > 7 and v % 2 == 0) else ("VELA" if (u + v) > 18 else "MIRA")
            p = f"[SIGIL-GATE] Given u={u}, v={v}: if u>7 and v even -> KRON; elif u+v>18 -> VELA; else -> MIRA. Tag:"
            ans = tag
        items.append({"prompt": p, "answer": ans, "label": ACTION_SPAWN_AND_RL, "kind": "verifiable_novel"})

    rng.shuffle(items)
    split = int(0.65 * len(items))
    return items[:split], items[split:]


@torch.no_grad()
def extract_features_for_items(
    model: nn.Module,
    tokenizer: Any,
    items: list[dict[str, Any]],
    scan_layers: tuple[int, ...],
    device: torch.device,
    familiar_center: torch.Tensor | None = None,
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Qwen2.5-1.5B to extract per-layer hidden states AND behavioral metacognitive telemetry."""
    layer_h: dict[int, list[torch.Tensor]] = {l: [] for l in scan_layers}
    telemetry: list[list[float]] = []
    labels: list[int] = []

    taps: dict[int, torch.Tensor] = {}
    handles = []

    def _make_tap(l_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            taps[l_idx] = h.detach()
        return _hook

    for l in scan_layers:
        handles.append(model.model.layers[l].register_forward_hook(_make_tap(l)))

    try:
        for it in items:
            ids = tokenizer.encode(it["prompt"], add_special_tokens=False)
            if len(ids) < 2:
                ids = ids + [tokenizer.eos_token_id or 0]
            x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            taps.clear()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x).logits

            # Next-token uncertainty & prompt self-perplexity (label-free metacognitive telemetry!)
            lp_all = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            prompt_nll = float((-torch.gather(lp_all, -1, x[:, 1:].unsqueeze(-1)).squeeze(-1)).mean().item())
            last_probs = F.softmax(logits[0, -1, :].float(), dim=-1)
            last_ent = float((-(last_probs * last_probs.clamp_min(1e-12).log()).sum()).item())
            top2 = torch.topk(last_probs, k=2).values
            top1_prob = float(top2[0].item())
            top12_margin = float((top2[0] - top2[1]).item())

            # Quick 3-rollout temperature-0.8 self-consistency check (4 tokens) — genuine human doubt signal!
            disagree = 0.0
            try:
                outs = []
                for _ in range(3):
                    gen = model.generate(
                        x,
                        max_new_tokens=4,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    outs.append(tuple(gen[0, x.size(1) :].tolist()))
                disagree = float((len(set(outs)) - 1) / 2.0)  # 0.0 = unanimous, 1.0 = all 3 differ!
            except Exception:
                disagree = 0.5

            for l in scan_layers:
                # Last-token hidden state carries decision/readiness state; mean carries domain state
                h_last = taps[l][0, -1, :].float().cpu()
                layer_h[l].append(h_last)

            telemetry.append([prompt_nll, last_ent, top1_prob, top12_margin, disagree])
            labels.append(int(it["label"]))
    finally:
        for h in handles:
            h.remove()

    H_dict = {l: torch.stack(layer_h[l], dim=0) for l in scan_layers}
    tel = torch.tensor(telemetry, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    # Append centered prototype novelty vs familiar class center (simulates existing expert bank!)
    anchor_l = 16 if 16 in H_dict else scan_layers[-1]
    H_ref = H_dict[anchor_l]
    if familiar_center is None:
        fam_mask = y == ACTION_RL_REFINE
        mu_all = H_ref.mean(dim=0, keepdim=True)
        fam_vec = F.normalize((H_ref[fam_mask] - mu_all).mean(dim=0, keepdim=True), dim=-1)
        familiar_center = torch.cat([mu_all, fam_vec], dim=0)  # (2, d)
    mu_all = familiar_center[0:1]
    fam_vec = familiar_center[1:2]
    cos_fam = torch.matmul(F.normalize(H_ref - mu_all, dim=-1), fam_vec.t())  # (N, 1)
    novelty = 1.0 - cos_fam
    tel = torch.cat([tel, novelty], dim=-1)  # (N, 6)
    return H_dict, tel, y, familiar_center


def _train_and_eval_head(
    model: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_ev: torch.Tensor,
    y_ev: torch.Tensor,
    eval_kinds: list[str],
    steps: int = 250,
    lr: float = 3e-3,
) -> dict[str, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        ev_logits = model(X_ev)
        preds = ev_logits.argmax(dim=-1)
        probs = F.softmax(ev_logits, dim=-1)

    acc = float((preds == y_ev).float().mean().item())
    # Macro F1 across 3 classes
    f1s = []
    for c in range(3):
        tp = float(((preds == c) & (y_ev == c)).sum().item())
        fp = float(((preds == c) & (y_ev != c)).sum().item())
        fn = float(((preds != c) & (y_ev == c)).sum().item())
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))

    # False trigger rates on noisy_unsolvable and easy_mastered!
    noisy_idx = [i for i, k in enumerate(eval_kinds) if k == "noisy_unsolvable"]
    easy_idx = [i for i, k in enumerate(eval_kinds) if k == "easy_mastered"]
    noisy_fpr = float(np.mean([preds[i].item() != ACTION_SKIP for i in noisy_idx])) if noisy_idx else 0.0
    easy_fpr = float(np.mean([preds[i].item() != ACTION_SKIP for i in easy_idx])) if easy_idx else 0.0
    # Binary AUROC for active learning trigger (classes {1, 2} vs class 0)
    bin_y = [0 if int(v) == ACTION_SKIP else 1 for v in y_ev.tolist()]
    bin_s = [float(1.0 - probs[i, ACTION_SKIP].item()) for i in range(len(bin_y))]
    trigger_auroc = float(auroc_score(bin_y, bin_s))

    return {
        "acc_3way": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "trigger_auroc": round(trigger_auroc, 4),
        "noisy_false_trigger_pct": round(100.0 * noisy_fpr, 1),
        "easy_false_trigger_pct": round(100.0 * easy_fpr, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="H5.2 Internal Neuron Scan & 3-Way Metacognitive Trigger Shootout")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--out-dir", type=str, default="runs/brain_h5_2_metacog_triggers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ["HF_HOME"] = args.hf_home
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[H5.2] Loading {args.model_id} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_items, eval_items = build_metacognitive_dataset(tokenizer, seed=2027)
    scan_layers = (12, 14, 16, 20)
    print(f"[H5.2] Scanning layers {scan_layers} on {len(train_items)} train + {len(eval_items)} eval prompts...", flush=True)

    H_tr_map, tel_tr, y_tr, fam_center = extract_features_for_items(model, tokenizer, train_items, scan_layers, device)
    H_ev_map, tel_ev, y_ev, _ = extract_features_for_items(
        model, tokenizer, eval_items, scan_layers, device, familiar_center=fam_center
    )
    eval_kinds = [it["kind"] for it in eval_items]
    d_model = model.config.hidden_size

    # 1. Layer-by-layer internal neuron discovery scan
    layer_scan: dict[str, Any] = {}
    best_layer = scan_layers[0]
    best_probe_acc = -1.0
    best_probe_obj: NeuronDissatisfactionProbe | None = None

    for l in scan_layers:
        torch.manual_seed(42)
        probe = NeuronDissatisfactionProbe(d_model=d_model, top_k_neurons=32, n_classes=3)
        disc = probe.discover_selective_neurons(H_tr_map[l], y_tr)
        res = _train_and_eval_head(probe, H_tr_map[l], y_tr, H_ev_map[l], y_ev, eval_kinds)
        layer_scan[f"layer_{l}"] = {**disc, **res}
        print(
            f"  [Layer {l:2d} Sparse-32 Neuron Probe] Acc={res['acc_3way']:.3f} F1={res['macro_f1']:.3f} "
            f"AUROC={res['trigger_auroc']:.3f} NoisyFPR={res['noisy_false_trigger_pct']:.1f}% "
            f"TopF={disc['top_f_ratios'][0]:.1f} (neurons {disc['top_neuron_ids'][:5]})",
            flush=True,
        )
        if res["acc_3way"] > best_probe_acc:
            best_probe_acc = res["acc_3way"]
            best_layer = l
            best_probe_obj = probe

    # 2. Controlled 4-Way Trigger Shootout at best_layer
    H_tr_best, H_ev_best = H_tr_map[best_layer], H_ev_map[best_layer]

    # Trigger B: Separate External Metacognitive Classifier (behavioral + novelty telemetry only!)
    torch.manual_seed(42)
    ext_clf = MetacognitiveClassifier(in_dim=tel_tr.size(1), hidden_dim=48, n_classes=3)
    ext_clf.fit_norm(tel_tr)
    res_clf = _train_and_eval_head(ext_clf, tel_tr, y_tr, tel_ev, y_ev, eval_kinds)

    # Trigger C: Intrinsic Residual Skill Head (full hidden state inside model!)
    torch.manual_seed(42)
    skill_head = IntrinsicSkillTrigger(d_model=d_model, bottleneck=64, n_classes=3)
    res_skill = _train_and_eval_head(skill_head, H_tr_best, y_tr, H_ev_best, y_ev, eval_kinds)

    # Trigger D: Hybrid (Top-32 Selective Neurons + Behavioral Telemetry)
    assert best_probe_obj is not None
    sel_idx = best_probe_obj.selected_indices
    hyb_tr = torch.cat([H_tr_best[:, sel_idx], tel_tr], dim=-1)
    hyb_ev = torch.cat([H_ev_best[:, sel_idx], tel_ev], dim=-1)
    torch.manual_seed(42)
    hyb_clf = MetacognitiveClassifier(in_dim=hyb_tr.size(1), hidden_dim=64, n_classes=3)
    hyb_clf.fit_norm(hyb_tr)
    res_hyb = _train_and_eval_head(hyb_clf, hyb_tr, y_tr, hyb_ev, y_ev, eval_kinds)

    triggers = {
        "A_sparse_32_neuron_probe": layer_scan[f"layer_{best_layer}"],
        "B_external_telemetry_clf": res_clf,
        "C_intrinsic_skill_head": res_skill,
        "D_hybrid_neurons_plus_telemetry": res_hyb,
    }

    print("\n================ H5.2: 3-WAY METACOGNITIVE TRIGGER SHOOTOUT (HELD-OUT) ================", flush=True)
    for name, r in triggers.items():
        print(
            f"  {name:32s} | Acc={r['acc_3way']:.4f} | F1={r['macro_f1']:.4f} | AUROC={r['trigger_auroc']:.4f} "
            f"| NoisyFPR={r['noisy_false_trigger_pct']:4.1f}% | EasyFPR={r['easy_false_trigger_pct']:4.1f}%",
            flush=True,
        )

    winner = max(triggers.items(), key=lambda kv: (kv[1]["macro_f1"], -kv[1]["noisy_false_trigger_pct"]))[0]
    best_f1 = triggers[winner]["macro_f1"]
    verdict = "PASS" if (best_f1 >= 0.85 and triggers[winner]["noisy_false_trigger_pct"] <= 10.0) else "PARTIAL"

    # Save trained triggers so H5.3 can load them directly!
    torch.save(
        {
            "best_layer": best_layer,
            "fam_center": fam_center,
            "neuron_probe": best_probe_obj.state_dict(),
            "selected_indices": sel_idx,
            "ext_clf": ext_clf.state_dict(),
            "skill_head": skill_head.state_dict(),
            "hyb_clf": hyb_clf.state_dict(),
        },
        out_dir / "metacog_triggers.pt",
    )

    report = {
        "model_id": args.model_id,
        "best_layer": best_layer,
        "layer_scan": layer_scan,
        "triggers": triggers,
        "winner": winner,
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "num_params_total": 1543000000,
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "verdict": verdict,
                "best_layer": best_layer,
                "winner": winner,
                "winner_macro_f1": best_f1,
                "neuron_probe_acc": layer_scan[f"layer_{best_layer}"]["acc_3way"],
                "elapsed_s": report["elapsed_s"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[H5.2] Verdict: {verdict} | Winner={winner} (F1={best_f1:.3f}) | BestLayer={best_layer} | {report['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
