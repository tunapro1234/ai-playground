---
title: "Red-Team Audit Checklist & Falsifiable Evaluation Protocol"
tags: [red-team, evaluation, benchmarks, controls, ablation, falsifiability, ai-playground]
aliases: ["Red-Team Checklist", "Falsifiable Eval Spec", "eval_brain Protocol"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-28
---

# Red-Team Audit Checklist & Falsifiable Evaluation Protocol

> [!TIP] Plain-English Intuition
> Online-learning and "brain-like" AI experiments are notoriously easy to fool yourself with: a model can appear to "think deeper" merely because you gave it 50 extra training steps, or appear to "remember a document" merely by memorizing frequent punctuation styles. This checklist locks down every known 2024–2026 illusion **before** we write model code, with hard numeric `PASS / PARTIAL / FAIL` gates.

---

## 1. The Four Canonical 2024–2026 Illusions We Must Defeat

1. **The `TTT-Off` Placebo Paradox (KAIST / AWS, Dec 2026):** Models trained for test-time training often beat baselines *even when online updates are turned OFF* because of better architecture/pretraining. **Rule:** Always compare `TTT-On` vs. `TTT-Off` on the **exact same checkpoint**.
2. **The `RDumb` Periodic-Reset Baseline:** On drifting streams, simply resetting fast weights blindly every $K$ chunks often beats complex continual learners that accumulate garbage. **Rule:** Include `RDumb` in every continuous stream benchmark.
3. **Silent Rank Collapse (`arXiv:2612.29065`) & 4-Mode Latent Collapse (`arXiv:2612.06444`):** Fast-weight matrices collapse to rank 1–3 (acting as a unigram cache) and looped states collapse into Step-1 lock-in or anisotropic cones. **Rule:** Log exact Roy–Vetterli effective rank $\text{eRank}$, top-1 singular energy ratio, pairwise cosine similarity, and causal state-swap tests on every run.
4. **ARC Prize HRM/TRM & Pause-Token Audits:** Extra steps or extra parameters masquerading as genuine multi-step reasoning. **Rule:** Always train an **Equal-Update Flat-Depth Control (`r=1`)** and a **Feedback-Off Placebo (`feedback=False`)** on identical batches, seeds, and LR schedules.

---

## 2. Empirical Traps Measured Directly on Our 51M `ckpt.pt`

Before writing a single line of plasticity code, baseline GPU probes on our local 51M WikiText-103 checkpoint (`iter=2750`, 8L/8H/512d, `block_size=512`, `vocab=50304`, GPT-2 BPE) uncovered **six concrete local traps**:

| Trap Discovered | Measured Ground Truth | Mandatory Mitigation in `eval_brain.py` |
| :--- | :--- | :--- |
| **`z_loss` Accounting Bug** | Logged `val_loss = 3.9662` includes `+0.0143` `z_loss`; pure `ce_loss = 3.9519`. | Score every model on pure `float32` `F.cross_entropy` and log `mean_log_z_sq` separately. |
| **Untrained Pad-Token Leakage** | `wte` norm on `[50257..50303]` is `2.153` vs `1.100` on real tokens `[0..50256]`. | Sample all Noisy-TV streams strictly from `[0, 50257)`. |
| **Chunk-Mean Band-Pass Inversion** | `WT clean (3.87) < WT+15% Rand (6.46) < Shakespeare (8.81) < 100% Rand (12.17)`. | Reject naive chunk-mean band-pass; evaluate `LP_info` and token/compressibility gates on **mixed 15% uniform + 15% unigram + 100% uniform** noise! |
| **White-Noise Fake Learning Progress** | 1-step SGD on `100% Rand` gets `ΔCE = +0.397` nats by inflating entropy `ΔH = +1.029`. | Penalize entropy inflation (`LP_info = ΔCE - λ·max(0, ΔH)`). |
| **Tight Middle-Layer Norm CV (~10%)** | `L2` norm `15.75 ± 1.21`, `L5` norm `13.12 ± 1.95`; unscaled Gaussian noise is trivially caught by `||h||_2`. | Suite B MUST test **norm-preserving spherical noise (B1)**, **variance-preserving zeroing (B2)**, and **20% cross-token hidden swaps (B3)** against cheap baselines (`||h||_2`, diagonal Mahalanobis, `||Δ_l||`, `H(p)`). |
| **Wikipedia Lead-vs-Body Bias** | Frozen base Chunk 3 (`4.041`) is `+0.298 ± 0.421` nats harder than Chunk 0 (`3.743`) across 42 long val articles; `val.bin` has no EOT markers. | Slice articles directly from raw validation parquet, partition articles **strictly disjointly** across D1 adapt / D3 forgetting holdout / Suites A–C, and always compare `TTT-Off` vs `TTT-Matched` vs `TTT-Swapped` on the **exact same chunk**. |

---

## 3. The Four-Suite Evaluation Harness (`eval_brain.py`)

Deterministic (`seed=1337`), fast (<60s total on RTX 3070), strictly disjoint WikiText-103 validation article partitions (`16` long articles for D1 adaptation, `16` disjoint long articles for D3 forgetting holdout, remaining articles for Suites A/B/C):

- **Suite A — Noisy-TV & Regime-Shift Surprise Test:** 48-chunk (`24,576`-token) stream (`WT clean -> Shakespeare -> WT+15% UnifRand -> 100% UnifRand -> WT+15% UnigRand -> WT return`). Benchmarks candidate gate against `Uniform Random`, `Raw-NLL`, `Naive Band-Pass`, and `Naive OOS LP`.
- **Suite B — Label-Free Internal Corruption & Localization Audit:** Paired clean vs. corrupted middle states across `L2..L5` under B1 (spherical noise), B2 (rescaled zeroing), B3 (cross-token swap), and B4 (additive noise) + clean Shakespeare OOD false-positive test. Benchmarks against `||h||_2`, diagonal Mahalanobis, `||Δ_l||`, and `H(p)`.
- **Suite C — Recurrent Loop Causal & Non-Placebo Audit:** Evaluates `r = 1, 2, 4, 8` against `Frozen Base (r=1)`, `Equal-Update Flat Control (r=1)`, and `Feedback-Off Placebo`, plus **Causal State-Zeroing**, **Cross-Batch State-Swap**, corrupted-state recovery, and 4-mode geometry (`eRank`, `mean_cos`, norm ratio).
- **Suite D — Online Post-Context-Clear Adaptation, Binding, Noisy-TV Survival & Forgetting:**
  - **D1:** 16 unseen WikiText-103 articles (eval-then-update Chunks 0..2 -> clear context -> score Chunk 3 on `TTT-Off`, `TTT-Matched`, `TTT-Swapped`, stratified by all tokens & repeated rare tokens `id > 2000`).
  - **D2:** 8 synthetic WikiText-style Entity->Attribute passages (Chunk 0 bindings -> Chunk 1 clean distractor OR Noisy-TV burst -> clear context -> Chunk 2 **Swapped-Binding Margin** `NLL(wrong_attr) - NLL(correct_attr)`, mathematically `0.0` for any unigram cache!).
  - **D3:** Continuous 18-chunk stream (`Shakespeare -> WT+15% Rand -> 100% Rand -> Shakespeare`, zero oracle resets!) + disjoint WikiText-103 forgetting holdout + per-chunk SVD `eRank` and top-1 singular energy ratio. Benchmarks `TTT-Off`, `Online SGD`, `Online LoRA`, `RDumb`, `FastMem Ungated`, `FastMem Raw-NLL`, `FastMem Epistemic`, and `FastMem + AlphaEdit`.

---

## 4. Preregistered Falsifiable Thresholds (`AGENTS.md` §7)

| Piece / Suite | **PASS** | **PARTIAL** | **FAIL** |
| :--- | :--- | :--- | :--- |
| **Piece 1A** *(Suite A)* | `AUROC(Shak vs Combined Noisy-TV) >= 0.85` (`>= +0.20` over Raw-NLL), `AUROC(Shak vs 15% Rand) >= 0.80`, selectivity `g_Shak/g_NoisyTV >= 2.5x`, `g_100%Rand <= 0.15`, recovery half-life `<= 3` chunks | `AUROC(Combined) ∈ [0.70, 0.85)` OR blocks 100% noise (`<= 0.15`) but trails on 15% mixed noise | `AUROC(Combined) < 0.70` OR beaten by Raw-NLL/Band-Pass OR `g_100%Rand >= g_Shak` |
| **Piece 1B** *(Suite B)* | `AUROC >= 0.85` on B1 (`0.35σ_h`) & B2 (`30%`), `>= 0.75` on B3 (20% swap, beating Mahalanobis by `>= +0.15`), Layer Loc Acc `>= 75%` (vs 25% chance), Clean-Shak `FPR@90%TPR <= 25%` | Beats raw norm (`>= 0.75` B1/B2, Loc `>= 55%`) but ties cheap Mahalanobis OR over-triggers on clean Shakespeare (`FPR > 25%`) | `AUROC < 0.70` on B1/B2 OR Loc `< 40%` OR beaten by raw norm / `||Δ_l||` |
| **Piece 2** *(Suite C)* | Beats `flat_control(r=1)` by `>= 0.015` nats (or recovers `>= 40%` of corruption spike vs flat), causal `ΔCE_zero >= +0.015` & `ΔCE_swap >= +0.030`, `eRank >= 75`, `mean_cos <= 0.40`, `r=4` stable (`<= CE(r=2) + 0.005`) | Passes causal proof & stability without collapse, OR excels at corruption repair while clean CE beat over flat is `< 0.015` nats | Loses to flat control on both clean & repair, OR posterior collapse (`ΔCE_swap < +0.010`), OR rank collapse (`eRank < 40`) |
| **Piece 3** *(Suite D)* | **D1:** `Off - Matched >= +0.030` (`>= +0.100` rare), `Swapped - Matched >= +0.025`; **D2:** Binding Margin `>= +0.25` (clean) & `>= +0.15` (post-Noisy-TV); **D3:** Shak gain `>= +0.40`, retains `>= 75%` post-Noisy-TV (beating Ungated by `>= +0.15`), WT `Δ_forget <= +0.030`, `eRank >= 16`, top-1 energy `<= 0.35` | Strong Shakespeare adaptation (`>= +0.40`), Noisy-TV survival (`>= 75%`), & low forgetting (`<= +0.030`), **but** weak doc specificity or D2 binding (*"Style Adapter, not Episodic KV"*) | Fails to beat `TTT-Off` on D1/D3, OR Noisy-TV retention `< 40%`, OR `Δ_forget > +0.10`, OR silent rank-1 collapse (`eRank < 8` / top-1 `> 0.60`) |

---

## Connected Notes

- **Parent MOC:** [Experiments and Roadmap MOC](MOC-experiments.md) | [Vault Home](../INDEX.md)
- **Architecture Blueprint:** [Jumpstarted Plastic Brain Blueprint](jumpstarted-plastic-brain-blueprint.md)
- **Foundational Theory:** [Surprise, Neuromodulation, and Noisy-TV](../02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md) | [Middle-Layer Grafting and Latent Thinking](../03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md) | [Metrics Beyond Next-Token Loss](metrics-beyond-next-token-loss.md)
