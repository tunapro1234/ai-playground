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

## 4. Empirical Results Ledger (Measured on RTX 3070 8 GB, 51M WikiText-103 GPT)

| Step / Piece | Key Measured Metrics | Control Comparison | Verdict |
| :--- | :--- | :--- | :---: |
| **Step 0: Baseline & Harness** | Pure `CE = 3.5974` (WT AC), `z^2 = 148.4`, `eRank = 367.2`; Suite A–D baselines locked in 35.4s | Confirmed `naive_bandpass` inversion (`AUC(15%) = 0.000`), `raw_nll` static hijack (`99.8%`), `online_lora` Silent Rank Collapse (`eRank = 3.0, Top1 = 0.98`) | `DONE` |
| **Step 1A: Epistemic Surprise Gate (`LP_info + Floor`)** | `AUC(comb) = 0.940`, `AUC(15% Unif/Unig) = 0.917`, `14.92x` Shak/Noisy-TV selectivity, `9.87x` Shak/WT, `0.34%` 100%-noise leak, `+28.3σ` shift spike, `hl = 1` | Beat Random (`0.329`), Raw-NLL (`0.667`, `99.8%` leak), Naive Band-Pass (`0.333`, `0.000` on 15% noise), and Naive OOS LP (`0.889`, `24.8%` leak) | **`PASS`** |
| **Step 1B: Layer Consistency Sensor (2.92M)** | Suite B (`B1–B3`): `AUROC = 1.000`, `Loc = 83.3%`, Clean-Shk `FPR = 6.25%`. **Frontier B5 (60° Delta-Norm-Preserving Rotation):** `AUROC = 1.000`, `Loc = 100%`, `Shk FPR = 0.000`! | Tied zero-param `delta_norm` on B1–B4, then **crushed every baseline on B5 directional rotation** (`delta_norm` dropped to `Loc = 25%` chance & `100%` Shk FPR; `raw_norm` `31%`; `Mahalanobis` `44%`) | **`PASS`** |
| **Step 2: Recurrent Middle Core (2A, 2B, 2B-v2, 2C)** | **2A (Frozen mid):** `r=2 = 3.5827` vs `flat_r1 = 3.5808` (`dCE_swap = +0.0006`). **2B (Unfrozen mid, `alpha=0`):** exact Step-1 Lock-In (`d_step = 0.000`, `3.5716 == 3.5716`). **2B-v2 (RMS-matched `ln_inj`, `alpha=0.5`):** `r=2 = 3.5711` vs `flat_r1 = 3.5714` (`dCE_swap = 0.0000`). **2C (Multi-Hop `K=1..3 -> 4..6`):** OOD `K=4` ticked `18.0% -> 23.4%` (`r=1 -> 8`) vs `Flat 16.4%`, but `dAcc_swap = -0.008` | **Exposed classic placebo/collapse traps live:** flat `r=1` equal-update controls tied or beat recurrence on static NTP; 51M frozen Prelude/Coda lacks pretrained symbolic induction circuits for multi-hop pointer chasing | **`FAIL`** |
| **Step 3: Sparse Delta-Rule Fast Memory + AlphaEdit** | **D1 (Post-Context-Clear):** `D1_all = +0.023`, **`D1_rare = +0.138`**, **`D1_spec = +0.029`**. **D3 (Noisy-TV & Forgetting):** `Shk = +0.65 -> +0.62` (**`96%` retention**), **`WT_fgt = +0.0077`**, **`eRank = 249.6`**, **`Top1 = 0.22`**, `NTV_g = 0.047`. **D2 Binding Margin:** `+0.01` (`dist=3`) / `+0.06` (`dist=0`) | Beat `naive_online_sgd` (`3.6x` higher D1 rare recall, `2.9x` higher doc specificity, `10x` lower WT forgetting), `online_lora` (`32x` lower forgetting, cured `eRank = 3.0 -> 249.6` collapse!), `rdumb` (`96%` vs `30%` post-burst), and `ungated/raw_nll/epistemic(alpha=0)` (all exploded to `Top1 = 0.71–0.91`). **D2 diagnosed mechanistically:** 51M L3–L5 MLP keys have `0.83–0.96` cosine collision across different entities in the same syntax! | **`PARTIAL`** |
| **Step 4: Integrated Core (1A + 1B + 2 + 3)** | Piece 1B -> Piece 2 triggered on `100%` of corrupted vs `25%` of clean chunks (no CE gain because Piece 2 itself had zero repair delta); Piece 1A + 2 + 3 composed cleanly (`D1_spec = +0.028`, `D3_shk = +0.46/+0.58`, `WT_fgt = +0.0085`, `eRank = 242.9`) | Confirmed zero interference between Pieces 1A, 1B, 2, and 3; net value comes from Pieces 1A + 1B + 3 (`AlphaEdit` sparse memory) while Piece 2 awaits stronger 1B+ backbone or from-scratch looped pretraining | **`PARTIAL`** |

---

## 5. Three Frontier Mechanistic Takeaways for Scaling Up

1. **AlphaEdit Null-Space Projection Cures Silent Rank Collapse in Online Fast Weights:** Without `alpha_null = 0.8`, high-plasticity sparse Delta-Rule writes amplified the shared anisotropic WikiText principal cone (`Top1 = 0.71–0.91`, `WT_fgt = +0.15..+0.30`). Projecting write keys orthogonally to the top-256 clean pretraining directions simultaneously boosted `eRank` to `249.6`, cut `Top1` to `0.22`, cut forgetting 20x (`+0.0077`), and unlocked genuine post-context-clear document-specific rare-entity recall (`+0.138` nats, `D1_spec = +0.029`).
2. **Bidirectional Predictive Coding Uniquely Catches Directional Contradictions:** Simple `||h_k - h_{k-1}||_2` matches trained probes on magnitude-stretching noise, but drops to `25%` random chance on norm- and delta-norm-preserving semantic rotations (`B5`), where `LayerConsistencySensor` stays at `100%` detection, `100%` layer localization, and `0%` clean Shakespeare false positives.
3. **Why Scaling Backbone & Attention-Key Plasticity Is the Clear Next Frontier:** Both our failures trace back to the same 51M backbone ceiling: (a) middle-layer MLP keys are `83%–96%` syntax-dominated rather than entity-routed (blocking paraphrased `Entity -> Attribute` D2 binding), and (b) 51M WikiText-103 lacks mature induction/pointer-chasing circuits needed for retrofitted latent looping. Next high-leverage steps: graft **Pieces 1A + 1B + 3 (AlphaEdit)** onto a pretrained **1B–3B LLM** (e.g., on Colab H100/A100 or AWS spot) AND add **Attention Key/Value projection fast weights** so entity tokens directly index episodic memory across paraphrases!

---

## Connected Notes

- **Parent MOC:** [Experiments and Roadmap MOC](MOC-experiments.md) | [Vault Home](../INDEX.md)
- **Evaluation Rules:** [Red-Team Audit Checklist](red-team-audit-checklist.md) | [Metrics Beyond Next-Token Loss](metrics-beyond-next-token-loss.md)
- **Theoretical Foundations:** [Surprise, Neuromodulation, and Noisy-TV](../02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md) | [Middle-Layer Grafting and Latent Thinking](../03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md) | [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md)
- **Long-Term Horizon:** [Roadmap to Brain Integration](roadmap-to-brain-integration.md) | [Testing Cortical Generality](testing-cortical-generality.md)
