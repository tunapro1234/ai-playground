---
title: "Fast-Track Frontier Research Queue (RTX 3060 12 GB — aip-main)"
tags: [roadmap, frontier, server, fast-track, plasticity, online-learning, recurrence, cls, scaling]
aliases: ["Fast-Track Server Queue", "RTX 3060 Frontier Queue", "aip-main Frontier Queue"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-28
---

# Fast-Track Frontier Research Queue (RTX 3060 12 GB)

> [!TIP] Execution Philosophy: Maximum Scientific Velocity
> No artificial calendar pacing. Execute strictly in **Information-Gain-Per-Minute** order: run the fastest zero-pretraining diagnostics first (minutes), scale proven winners directly onto a pretrained **1B–1.5B open LLM** (1–2 hours), and screen from-scratch brain-like architectures on fast micro-budgets before promoting only clear winners to full runs. Fail fast, log every `PASS / PARTIAL / FAIL` honestly, and move immediately to the next bottleneck.

---

## Verified Baseline Already on `origin/master` (`1657d2a`)

- **Piece 1A (`SurpriseModulator`, `LP_info + Uniform-Floor`):** **`PASS`** (`AUROC = 0.940`, `14.92x` Shakespeare/Noisy-TV selectivity, `0.34%` 100%-noise leak).
- **Piece 1B (`LayerConsistencySensor`, bidirectional predictive coding):** **`PASS`** (`100%` AUROC, `100%` layer localization, `0%` Shakespeare FPR on **B5 norm- & delta-norm-preserving 60° semantic rotations**, where `delta_norm` collapsed to `25%`).
- **Piece 2 (`RecurrentMiddleCore`):** **`FAIL`** across 4 controlled tests (2A, 2B, 2B-v2, 2C) on the 51M checkpoint (Step-1 lock-in + insufficient symbolic circuits).
- **Piece 3 (`SalienceGatedFastMemory` + `AlphaEdit` `alpha_null=0.8`):** **`PARTIAL`** — cured Silent Rank Collapse (`eRank = 249.6`, `Top1 = 0.22` vs LoRA `eRank = 3.0, Top1 = 0.98`), beat SGD `3.6x` on post-context-clear rare-token recall (`D1_rare = +0.138`), `2.9x` on doc specificity (`D1_spec = +0.029`), retained `96%` across Noisy-TV, and cut forgetting `10x` (`WT_fgt = +0.0077`). **Diagnosed bottleneck:** 51M L3–L5 MLP keys have `0.83–0.96` cross-entity cosine collision on D2 paraphrased queries.

---

## Priority Queue (Ordered Strictly by Speed × Signal)

```mermaid
flowchart LR
    P1["P1 (~20-30 min): Attn FastMem + Sparse Slots on Converged 51M"] --> P2["P2 (~1-2 hrs): Scale Pieces 1A+1B+2+3 to Pretrained 1B-1.5B LLM"]
    P2 --> P3["P3 (Fast Micro-Screen -> Promote): From-Scratch Looped / DeltaNet / JEPA / TopK"]
    P3 --> P4["P4 (~1-2 hrs): Wake-Sleep CLS + Plasticity Homeostasis Marathon"]
```

### Priority 1 — Immediate Zero-Pretraining Diagnostics (~20–30 min total)

| ID | Single-Variable Experiment | Est. Time | Preregistered Go / No-Go Criterion |
| :--- | :--- | :---: | :--- |
| **P1.1** | **Converged Backbone Check:** Run exact `brain_03` + `brain_05` on server's converged 10k WT103 (`3.35`), 20k FineWeb (`3.74`), and `ModernGPT` (`0.97 bpb`) checkpoints. | ~5 min | Does convergence alone drop cross-entity key cosine `< 0.80` and lift `D1_rare >= +0.18` / `D2_exact >= +0.15`? |
| **P1.2** | **In-Place Attention Fast Memory (`attn.c_proj` / `v_proj` + AlphaEdit):** Compare `MLP-only` vs `Attn-only` vs `Dual (Attn + MLP)` on Suite D. | ~10 min | Beats MLP-only on D2 Swapped-Binding Margin by `>= +0.15` while keeping `WT_fgt <= +0.015` and `eRank >= 120`. |
| **P1.3** | **Explicit Sparse Episodic Slot Memory (`N=4096`, Fly-CL / SMFT style):** Graft Top-K entity-keyed slots + Piece 1A gate into middle layer; benchmark on Suite D. | ~15 min | Breaks D2 paraphrased Swapped-Binding Margin (`>= +0.25` clean, `>= +0.15` post-Noisy-TV) with `WT_fgt <= +0.008`. |

### Priority 2 — High-Leverage Scale-Up: Pretrained 1B–1.5B Open LLM (~1–2 hrs total)

Load `Qwen2.5-1.5B` or `Llama-3.2-1B` in `bf16` (~2–3 GB VRAM weights -> ~9 GB free on RTX 3060). Freeze Prelude (early 25%) and Coda (final 25%); operate strictly on the middle concept canvas with transparent PyTorch hooks.

| ID | Experiment & Red-Team Controls | Est. Time | Preregistered Go / No-Go Criterion |
| :--- | :--- | :---: | :--- |
| **P2.1** | **1B–1.5B Suite A & D (`Piece 1A + Piece 3` Winning Variant from P1):** Compare `TTT-Off`, `Online SGD`, `Online LoRA`, `RDumb`, `FastMem Ungated/Raw-NLL`, and `FastMem Epistemic + AlphaEdit`. | ~20 min | Cross-entity key cosine `< 0.50`; **FULL Suite D PASS**: `D2_para >= +0.35` clean & `>= +0.25` post-Noisy-TV, `D1_rare >= +0.20`, `WT_fgt <= +0.020`, `eRank >= 100`. |
| **P2.2** | **Defeating *"Surprise Alone Learns Lies"* (`arXiv:2610.39840`):** Inject fluent single-shot falsehoods alongside corroborated new facts & Noisy-TV. Test **Two-Stage Corroboration Buffer** (promote to `M_k` only on multi-context corroboration / low Piece 1B contradiction). | ~20 min | Blocks `>= 85%` of single-shot lies from shifting held-out QA while retaining `>= 80%` recall on corroborated new facts. |
| **P2.3** | **Piece 1B Predictive-Coding Sensor at 1.5B (B5 Rotation + Label-Free Hallucination Probe):** Train lightweight middle-layer transition probes (~15–20 min) and evaluate B5 directional rotation + truthful vs. forced-contradiction detection vs `raw_norm`, `delta_norm`, `Mahalanobis`, `entropy`. | ~30 min | B5 60°: `AUROC >= 0.98, Loc >= 95%, OOD FPR <= 5%`. Truth vs. Forced-Contradiction: `AUROC >= 0.72` label-free, beating `entropy` & `delta_norm` by `>= +0.08`. |
| **P2.4** | **Fast Retrofitted Recurrence Gate on 1.5B (Piece 2 Scale Check):** Run Multi-Hop Pointer-Chain (`K=1..3 -> K=4..6`) with RMS-matched `RecurrentMiddleCore(use_refine=False)` vs `Equal-Update Unfrozen Flat Control (r=1)` + `swap_batch`. | ~30 min | Beats `Flat r=1` on unseen `K=4..6` by `>= +15%` accuracy with causal `dAcc_swap >= +15%`. Kill immediately if flat ties. |

### Priority 3 — Rapid From-Scratch Brain-Like Small-Network Screening (Micro-Screen -> Promote Winners)

Run **fast micro-screens first** (25M–51M, 2,500–4,000 iters, ~25–45 min each on RTX 3060!) against the exact same iso-param/iso-byte `ModernGPT` baseline; promote ONLY architectures that beat or match baseline on their target capability to full 10k–20k runs:

| ID | Single-Variable From-Scratch Sibling | Target Capability Tested | Fast-Screen Promotion Gate |
| :--- | :--- | :--- | :--- |
| **P3.1** | **From-Scratch Looped `ModernGPT` (`2 + 4×R + 2`)** with randomized unroll `R in {1..4}` + PR rank guard | Static `val_bpb` + Multi-Hop `K=4..6` OOD depth extrapolation + `swap_batch` | Beats flat iso-param sibling on `val_bpb` (`>= 0.008`) OR Multi-Hop OOD (`>= +20%`) with causal `dCE_swap >= +0.030`. |
| **P3.2** | **Hybrid `Gated DeltaNet + Sliding-Window Attention` (50/50)** | `val_bpb` + `4x–8x` context extrapolation (`512 -> 4096`) + Suite D online recall | Within `+0.015 bpb` at `T=512` and beats full attention by `>= 0.10 bpb` at `T=2048/4096`. |
| **P3.3** | **`LLM-JEPA` Hybrid Latent Prediction (`L_NTP + λ·L_JEPA + μ·SIGReg`)** | `val_bpb`, entity-key cosine separation, and B5/corruption robustness | Beats pure NTP by `>= 0.004 bpb` OR cuts cross-entity key collision by `>= 0.10`. |
| **P3.4** | **Cortical Sparse `TopK` MLP (`6%` Active, BDH/Active-Dendrite Style)** | Monosemantic entity keys + native low-forgetting online plasticity | Within `+0.020 bpb` of dense, cuts cross-entity key collision by `>= 0.25`, and doubles D1/D2 recall at `<= 0.5x` forgetting. |

### Priority 4 — Continuous Wake-Sleep CLS & Homeostasis Stress Test (~1–2 hrs)

| ID | Experiment | Controls | Preregistered Pass Criterion |
| :--- | :--- | :--- | :--- |
| **P4.1** | **Wake-Sleep CLS Consolidation:** 5-domain continuous stream (`WikiText -> Shakespeare -> Code/Logic -> FineWeb -> Entities`) + 3 Noisy-TV storms. Wake = Piece 1A + Piece 3 (`AlphaEdit`); Sleep = replay into slow middle weights when `||M||_F >= 0.75 * cap`, then decay fast weights. | `Frozen Base`, `Naive SGD`, `RDumb`, `Wake-Only FastMem` | Beats `Wake-Only` on Domains 4–5 (no saturation) AND beats `SGD` & `RDumb` on 5-domain mean CE by `>= 0.15` nats with `WT_fgt <= +0.025`. |
| **P4.2** | **50-Shift Plasticity-Loss Homeostasis:** Compare `AdamW`, `Continual Backprop (CBP)`, `Shrink & Perturb`, and `nGPT` unit-norm constraints across 50 sequential shifts. | Plasticity ratio `(gain 41–50) / (gain 1–10)`, dormant neuron %, `eRank` | Winner keeps `Plasticity Ratio >= 0.85` and dormant units `< 5%` while `AdamW` degrades `< 0.65`. |

---

## Fast Execution Guardrails for `aip-main`
- Do not kill nearly-finished runs currently on the 3060; finish or cleanly checkpoint, pull `origin/master`, and immediately start **P1.1 -> P1.2 -> P1.3 -> P2.1** back-to-back with zero idle gaps.
- Keep `loss-term` live, follow `AGENTS.md` §7–8 (single-variable changes, preregistered hypotheses, disk cleanup on `/mnt/depo1/ai-playground/`), sync notable runs to `site/registry.json`, and push honest verdicts back to the research vault as each priority completes!

---

## Connected Notes

- **Parent MOC:** [Experiments and Roadmap MOC](MOC-experiments.md) | [Vault Home](../INDEX.md)
- **Empirical Baseline:** [Jumpstarted Plastic Brain Blueprint](jumpstarted-plastic-brain-blueprint.md) | [Red-Team Audit Checklist](red-team-audit-checklist.md)
- **Theory Pillars:** [Surprise, Neuromodulation, and Noisy-TV](../02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md) | [Middle-Layer Grafting and Latent Thinking](../03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md) | [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md)
