---
title: "Jumpstarted Predictive-Plastic Brain Blueprint (PlasticGPT)"
tags: [blueprint, roadmap, plastic-gpt, online-learning, recurrence, surprise, experiments]
aliases: ["PlasticGPT Blueprint", "Piece-by-Piece Model Roadmap", "Jumpstarted Plastic Core"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-28
---

# Jumpstarted Predictive-Plastic Brain Blueprint (`PlasticGPT`)

> [!TIP] Plain-English Intuition
> Instead of starting from scratch in a toy world, we take our existing pretrained 51M WikiText-103 `GPT`—which already knows English structure—freeze its input "Eye" (`L0–L1`) and output "Mouth" (`L6–L7`), and **bolt on three biological organs one by one into its middle concept canvas (`L2–L5`)**: (1) a noise-immune surprise & self-consistency sensor, (2) a zero-gated recurrent thinking loop, and (3) a salience-gated sparse fast-weight memory. Every piece is added in isolation and forced to survive our Red-Team benchmark harness.

---

## 1. Ideal Target Architecture vs. What We Currently Have

| Capability | Current Baseline (`GPT` 51M) | Target Architecture (`PlasticGPT`) | Grafted Module |
| :--- | :--- | :--- | :--- |
| **Offline World Model** | 8L/8H/512d GPT trained on WikiText-103 (`ce = 3.9519`, `val = 3.9662`) | Preserved intact at Step 0 (`max_abs_diff < 1e-6`) via frozen Prelude (`L0–1`) & Coda (`L6–7`) | `models/plastic_gpt.py` |
| **Salience & Noise Immunity** | None (treats boring text, novel rules, and TV static identically) | **Piece 1A:** Entropy-corrected Learning Progress (`LP_info`) + token salience gate rejecting both familiar text and Noisy-TV bursts | `lib/plasticity/surprise.py` |
| **Internal Contradiction / Corruption Sensing** | Blind to corrupted middle activations without external labels | **Piece 1B:** Bidirectional local-context predictive-coding probes across `L1..L6` + canvas cycle check (`h_6 -> h_2`) | `lib/plasticity/surprise.py` |
| **Variable Latent Thinking Depth** | Fixed 1-pass feedforward depth (`r = 1`) | **Piece 2:** Input-reinjected, contractive zero-gated recurrence over `blocks[2..5]` with spectral rank guard | `lib/plasticity/recurrent_core.py` |
| **Live Online Plasticity (Low Forgetting)** | Frozen weights after pretraining | **Piece 3:** In-place sparse-key (`TopK=128`) Huber Delta-Rule fast weights $M_k$ in middle MLPs + gate-coupled decay + optional AlphaEdit null-space projection + online SVD `eRank` monitor | `lib/plasticity/fast_memory.py` |
| **Evaluation Discipline** | Static WikiText-103 cross-entropy only | **4-Suite Red-Team Harness** (Noisy-TV, Norm-Preserved Corruption, Causal Loop Audit, Post-Context-Clear Recall/Binding/Forgetting) | `src/ai_playground/eval_brain.py` |

---

## 2. Architecture Flow Diagram

```mermaid
flowchart TD
    IN["Token Sequence (B, T)"] --> PRE["Prelude: Embedding + Blocks 0..1 (Frozen Eye)"]
    PRE --> H2["Sensory Canvas h_pre"]
    H2 --> P2{"Piece 2: Recurrent Middle Core (r = 1..R)"}
    P2 --> MID["Middle Blocks 2..5 + Piece 3 Sparse Fast Weights M_k (L3, L4)"]
    MID -->|"r < R: Damped Contractive Update"| P2
    MID --> P1B["Piece 1B: Label-Free Layer Consistency Sensor (h_1..h_6)"]
    MID --> CODA["Coda: Blocks 6..7 + LN_f + LM Head (Frozen Mouth)"]
    CODA --> LOG["Causal Chunk Logits & Loss"]
    LOG --> P1A["Piece 1A: Entropy-Corrected LP_info + Token Salience Gate"]
    P1A -->|"Gate g_t + Gate-Coupled Decay"| MID
```

---

## 3. Realistic Piece-by-Piece Roadmap (Single-Variable Experiments)

Every step leaves existing `GPT`, `ModernGPT`, and all 26 original tests untouched, runs live inside `loss-term` tmux on our RTX 3070 (8 GB VRAM), and logs honest verdicts against the preregistered thresholds in [Red-Team Audit Checklist](red-team-audit-checklist.md):

1. **Step 0 — Red-Team Benchmark Harness & Scaffold (`eval_brain.py` + `PlasticGPT` identity wrapper):**
   - Lock deterministic disjoint WikiText-103 val article splits (`16` D1 adapt, `16` D3 forgetting holdout, remaining A/B/C), verify `PlasticGPT(r=1, M=0)` exact parity (`max_abs_diff < 1e-6`), and establish all baseline anchor numbers (`Frozen Base`, `Random Gate`, `Raw-NLL`, `Naive Band-Pass`, `Naive LP`, `||h||_2`, `Mahalanobis`, `Online SGD`, `Online LoRA`, `RDumb`).
2. **Step 1 — Piece 1A (Epistemic Surprise Gate) & Piece 1B (Internal Corruption Sensor):**
   - Implement `SurpriseModulator` (entropy-corrected `LP_info` + token-level excess/entropy gate) and `LayerConsistencySensor` (1.45M-param bidirectional 4-tap causal depthwise conv bottleneck predictors + canvas cycle probe).
   - Train Piece 1B strictly on `wikitext103/train.bin` (~300 iters, <2 min on RTX 3070), calibrate on clean validation statistics, and evaluate **Suite A & Suite B**.
3. **Step 2 — Piece 2 (Zero-Gated Middle-Layer Recurrent Thinking Core):**
   - Implement `RecurrentMiddleCore` (pinned frozen `r=1`, $\beta_{\text{inj}}=0.25$ saddle fix, outer $\alpha_r=0$ identity init, bounded $|g_t^{(r)}|<0.5$ contraction, smooth Participation-Ratio rank guard).
   - Train **three controlled siblings** on identical seeds, batches (`bs=4 × grad_accum=8`), and steps: (a) `Equal-Update Flat Adapter Control (r=1)`, (b) `Pause-Token Placebo (r=2/4, feedback=False)`, (c) `RecurrentMiddleCore (r=2/4, feedback=True)` on clean + 25% denoised corrupted-canvas batches, then evaluate **Suite C** (`r=1,2,4,8`, causal state-zero/swap, clean CE, corruption repair, `eRank`).
4. **Step 3 — Piece 3 (Salience-Gated Sparse Delta-Rule Fast-Weight Memory):**
   - Implement `SalienceGatedFastMemory` in-place on `blocks[3].mlp` & `blocks[4].mlp` (`TopK=128` centered sparse keys, strict eval-then-update causality, gated top-down error signal, MIRAS-Yaad Huber clipping, gate-coupled decay $\lambda_c$, noise-safe normalizer $Z_c = \max(\sum g_t, C_{\min})$, Frobenius cap, online SVD `eRank`, and optional **AlphaEdit** null-space projection $U_{k,m}$).
   - Evaluate **Suite D (D1 + D2 + D3)** across all 8 baselines (`TTT-Off`, `Online SGD`, `Online LoRA`, `RDumb`, `FastMem Ungated`, `FastMem Raw-NLL`, `FastMem Piece-1 Epistemic`, `FastMem + AlphaEdit`).
5. **Step 4 — Full System Composition (Piece 1 + Piece 2 + Piece 3):**
   - Wire Piece 1B cycle error to trigger Piece 2 `r=2` adaptively on perturbed/hard sequences while Piece 1A gates Piece 3 online fast weights, checking whether the three pieces compose synergistically or interfere.

---

## 4. Empirical Results Ledger (Updated Live After Each GPU Run)

| Step / Piece | Key Measured Metrics | Control Comparison | Verdict |
| :--- | :--- | :--- | :---: |
| **Step 0: Baseline & Harness** | *Pending GPU run* | Frozen `GPT` (`ckpt.pt`) + cheap baselines | `PENDING` |
| **Step 1A: Epistemic Surprise Gate** | *Pending GPU run* | vs. Random, Raw-NLL, Band-Pass, Naive LP | `PENDING` |
| **Step 1B: Layer Consistency Sensor** | *Pending GPU run* | vs. `||h||_2`, Mahalanobis, `||Δ_l||`, `H(p)` | `PENDING` |
| **Step 2: Recurrent Middle Core** | *Pending GPU run* | vs. Frozen, Flat Control (`r=1`), Feedback-Off Placebo | `PENDING` |
| **Step 3: Sparse Fast-Weight Memory** | *Pending GPU run* | vs. TTT-Off, SGD, LoRA, RDumb, Ungated, Raw-NLL | `PENDING` |
| **Step 4: Integrated Core (1+2+3)** | *Pending GPU run* | vs. Individual Pieces | `PENDING` |

---

## Connected Notes

- **Parent MOC:** [Experiments and Roadmap MOC](MOC-experiments.md) | [Vault Home](../INDEX.md)
- **Evaluation Rules:** [Red-Team Audit Checklist](red-team-audit-checklist.md) | [Metrics Beyond Next-Token Loss](metrics-beyond-next-token-loss.md)
- **Theoretical Foundations:** [Surprise, Neuromodulation, and Noisy-TV](../02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md) | [Middle-Layer Grafting and Latent Thinking](../03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md) | [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md)
- **Long-Term Horizon:** [Roadmap to Brain Integration](roadmap-to-brain-integration.md) | [Testing Cortical Generality](testing-cortical-generality.md)
