---
title: "7-Day Autonomous Frontier Research Agenda (RTX 3060 12 GB — aip-main)"
tags: [roadmap, frontier, server, autonomous, plasticity, online-learning, recurrence, cls, scaling]
aliases: ["7-Day Server Agenda", "RTX 3060 Frontier Plan", "aip-main Research Agenda"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-28
---

# 7-Day Autonomous Frontier Research Agenda (RTX 3060 12 GB)

> [!TIP] Plain-English Intuition
> With a dedicated week of uninterrupted RTX 3060 (12 GB VRAM) compute on the server (`aip-main`), we can move beyond 51M proof-of-concept diagnostics into **four interlocking frontier research tracks**: (1) breaking the 51M entity-binding bottleneck via Attention fast weights & sparse episodic slots, (2) scaling our proven brain-like core (`Piece 1A + 1B + 3 AlphaEdit`) onto a **pretrained 1B–1.5B open LLM** (fitting comfortably in 12 GB `bf16`!), (3) pretraining genuine **from-scratch looped, DeltaNet, JEPA, and cortical-sparse 51M models** head-to-head against `ModernGPT`, and (4) closing the loop with a **Wake-Sleep Complementary Learning Systems (CLS) marathon**.

---

## Starting Point (Verified Baseline on `origin/master` @ `1657d2a`)

Our RTX 3070 controlled tests established four verified empirical anchors (see [Jumpstarted Plastic Brain Blueprint](jumpstarted-plastic-brain-blueprint.md) and [Red-Team Audit Checklist](red-team-audit-checklist.md)):
- **Piece 1A (`SurpriseModulator`, `LP_info + Uniform-Floor`):** **`PASS`** (`AUROC = 0.940`, `14.92x` Shakespeare/Noisy-TV selectivity, `0.34%` 100%-noise leak).
- **Piece 1B (`LayerConsistencySensor`, bidirectional predictive coding):** **`PASS`** (`100%` AUROC, `100%` layer localization, `0%` Shakespeare FPR on **B5 norm- & delta-norm-preserving 60° semantic rotations**, where `delta_norm` collapsed to `25%` chance!).
- **Piece 2 (`RecurrentMiddleCore`):** **`FAIL`** across 4 controlled tests (2A, 2B, 2B-v2, 2C) — retrofitting recurrence onto an under-trained 51M backbone suffers Step-1 lock-in and lacks symbolic induction circuits.
- **Piece 3 (`SalienceGatedFastMemory` + `AlphaEdit` `alpha_null=0.8`):** **`PARTIAL` breakthrough** — cured Silent Rank Collapse (`eRank = 249.6`, `Top1 = 0.22` vs Online LoRA `eRank = 3.0, Top1 = 0.98`), beat SGD `3.6x` on post-context-clear rare-token recall (`D1_rare = +0.138`), `2.9x` on document specificity (`D1_spec = +0.029`), retained `96%` across Noisy-TV, and cut forgetting `10x` (`WT_fgt = +0.0077`). **Exact diagnosed wall:** on D2 paraphrased `Entity -> Attribute` binding (`+0.01`), 51M L3–L5 MLP keys have **`0.83–0.96` cosine collision** across different entities in the same syntax!

---

## Execution Order & GPU-Hour Budget (~168 Hours Available)

Finish any currently active `mHC / SuperBPE-16K / Engram` runs cleanly first (do not waste partial compute), then run **Tracks 1 -> 2 -> 3 -> 4** in strict `AGENTS.md` §7–8 discipline (single-variable changes, preregistered numeric thresholds, mandatory Red-Team controls, live `loss-term` visibility, `/mnt/depo1/ai-playground/` disk pruning, honest `PASS/PARTIAL/FAIL` logging).

```mermaid
flowchart LR
    T1["Track 1 (Day 1): Break 51M Entity-Binding Wall (Attn FastMem + Sparse Slots + ModernGPT)"] --> T2["Track 2 (Days 2-3): Scale Pieces 1A+1B+2+3 to Pretrained 1B-1.5B LLM (12 GB bf16)"]
    T2 --> T3["Track 3 (Days 4-5): From-Scratch Brain-Like 51M Pretraining (Looped / DeltaNet / JEPA / Sparse)"]
    T3 --> T4["Track 4 (Days 6-7): Wake-Sleep CLS Consolidation & 50-Shift Plasticity Marathon"]
```

---

## Track 1 (Day 1, ~6–8 GPU-hrs): Breaking the 51M Entity-Binding Wall

| ID | Controlled Change (Single Variable) | Backbone / Dataset | Preregistered Falsifiable Pass Criterion |
| :--- | :--- | :--- | :--- |
| **T1.1** | **Pretraining Convergence Sweep:** Run exact `brain_03` + `brain_05` on converged 10k-iter WT103 (`3.35` val) & 20k-iter FineWeb-Edu (`3.74` val) vs 2.75k-iter WT103 (`3.96` val) | Server's existing 51M `GPT` checkpoints | Cross-entity L3–L5 key cosine drops from `0.96 -> <= 0.80`; `D1_rare >= +0.18`; `D2_exact >= +0.15`. |
| **T1.2** | **In-Place Attention Fast Memory (`attn.c_proj` / `v_proj` + AlphaEdit):** Compare `MLP-only` vs `Attn-only` vs `Dual (Attn + MLP)` sparse ridge Delta-Rule | Converged 51M `GPT` + Suite D | Attention or Dual fast memory beats MLP-only on D2 Swapped-Binding Margin by `>= +0.15` nats while keeping `WT_fgt <= +0.015`, `Noisy-TV ret >= 85%`, `eRank >= 120`. |
| **T1.3** | **Explicit Sparse Episodic Slot Memory (Fly-CL / SMFT Style):** Graft `N=4096` Top-K associative key-value slots indexed by attention-pooled entity keys + Piece 1A gate into Layer 4 | Converged 51M `GPT` + Suite D | Beats In-Place MLP on D2 paraphrased Swapped-Binding Margin (`>= +0.25` clean, `>= +0.15` post-Noisy-TV) with `WT_fgt <= +0.008` and `D1_spec >= +0.040`. |
| **T1.4** | **Port Plasticity Core to `ModernGPT` (`12L/576d`, `0.9703 bpb`):** Adapt `PlasticGPT` hooks to `ModernGPT` (`RoPE + QK-Norm + G1 Gate + Canon + xIELU`) and test Pieces 1A, 1B (incl. B5), and 3 | Server's `ModernGPT` 8K/16K SuperBPE checkpoints | Confirm `B5` 60° directional rotation `AUROC >= 0.98`, `Loc >= 95%`; test whether deeper 12L `RoPE` body lowers cross-entity key collision vs 8L `GPT-2`. |

---

## Track 2 (Days 2–3, ~16–24 GPU-hrs): Scaling to a Pretrained 1B–1.5B Open LLM

**Hardware Reality Check:** `Qwen2.5-1.5B` or `Llama-3.2-1B` in `bf16` uses only **~2.0–3.0 GB VRAM** for weights. Freezing Prelude (early 25% layers + embedding) and Coda (final 25% layers + `lm_head`) leaves **~8–9 GB free VRAM** on the RTX 3060 for middle-canvas online plasticity, sensors, and recurrence! Keep our wrappers explicit and transparent (load raw safetensors into clean explicit PyTorch blocks or minimal explicit forward hooks — zero opaque trainer wrappers).

| ID | Experiment & Research Question | Mandatory Red-Team Controls | Preregistered Falsifiable Pass Criterion |
| :--- | :--- | :--- | :--- |
| **T2.1** | **1B–1.5B Scale-Up of Piece 1A + Piece 3 (MLP vs. Attn-V + AlphaEdit):** Does a mature 1B+ backbone with real entity-binding attention heads unlock **full PASS** on paraphrased D2 associative binding? | `TTT-Off`, `Online SGD`, `Online LoRA`, `RDumb`, `FastMem Ungated`, `FastMem Raw-NLL`, `FastMem Epistemic (alpha=0 vs 0.8)` | Cross-entity key collision drops `< 0.50`; **D2 paraphrased Swapped-Binding Margin `>= +0.35` (clean) & `>= +0.25` (post-Noisy-TV)**; `D1_rare >= +0.20`; `D1_spec >= +0.04`; `WT_fgt <= +0.020`; `eRank >= 100`, `Top1 <= 0.30`. |
| **T2.2** | **Defeating *"Surprise Alone Learns Lies"* (`arXiv:2610.39840`):** Inject fluent, low-entropy, high-surprise **single-shot falsehoods** (contradicting known facts) alongside genuinely repeated novel entities & Noisy-TV. Test **Two-Stage Corroboration Gating** (fast short-lived scratchpad -> promote to `M_k` only on multi-context corroboration / low contradiction with Piece 1B). | Compare `Raw-NLL Gate` vs `Piece 1A LP_info` vs `Piece 1A + Corroboration Buffer` | Blocks `>= 85%` of single-shot lies from altering held-out factual QA while retaining `>= 80%` recall on genuinely corroborated novel facts! |
| **T2.3** | **Piece 1B Predictive-Coding Sensor on 1.5B (B5 Corruption + Label-Free Hallucination Probe):** Train lightweight middle-layer transition probes on frozen 1.5B (~20–30 min on 3060) and test BOTH B5 directional rotations AND **truthful vs. forced-contradiction/hallucination statements**. | Compare against `raw_norm`, `diag_mahalanobis`, `delta_norm`, `output_entropy` | B5 60° rotation: `AUROC >= 0.98, Loc >= 95%, OOD FPR <= 5%`. Truth vs. Forced-Contradiction: `AUROC >= 0.72` label-free, beating `output_entropy` & `delta_norm` by `>= +0.08`. |
| **T2.4** | **Does 1B–1.5B Scale Unlock Piece 2 (Retrofitted Recurrence)?** Run Suite C + Multi-Hop Pointer-Chain (`K=1..3` train -> `K=4..6` OOD depth extrapolation) on frozen-Prelude/Coda 1.5B using RMS-matched `RecurrentMiddleCore(use_refine=False)`. | `Equal-Update Unfrozen Flat Control (r=1)`, `Feedback-Off Placebo`, Causal `zero_state` & `swap_batch` | Beats `Flat r=1` on unseen `K=4..6` by `>= +15%` accuracy with causal `dAcc_swap >= +15%`, monotonic gain from `r=1 -> 4`, and `eRank >= 60%` of base. |

---

## Track 3 (Days 4–5, ~24–36 GPU-hrs): From-Scratch Brain-Like 51M Pretraining Shootout

All runs are **strict single-variable siblings** off `aip-main`'s converged `ModernGPT` 51M anchor (same tokenizer, same FineWeb-Edu / WikiText-103 iso-byte budget, synced to `play.tunapro.xyz`!), evaluated on **BOTH** static `val_bpb` **AND** our Red-Team Brain Suites (A/B/C/D):

| ID | Architecture Change (From Scratch, 51M Iso-Param) | Core Scientific Question | Preregistered Falsifiable Pass Criterion |
| :--- | :--- | :--- | :--- |
| **T3.1** | **From-Scratch Looped `ModernGPT` (`2 + 4×R + 2`, Huginn-Style):** Pretrain with randomized unroll `R in {1, 2, 3, 4}` + input re-injection + PR spectral rank guard from iter 0. | Does pretraining recurrence *from scratch* cure Step-1 lock-in and unlock true test-time thinking depth? | At `r=4`, beats iso-param flat `ModernGPT` by `>= 0.008 bpb` OR beats flat by `>= +20%` on Multi-Hop `K=4..6` OOD with causal `dCE_swap >= +0.030` and healthy `eRank`. |
| **T3.2** | **Hybrid `Gated DeltaNet + Sliding-Window Attention` (50/50 Layers):** Explicit chunk-wise matmul Delta-Rule recurrent layers paired with local causal attention (`W=128`). | Can a GPU-native online-state hybrid match full attention `val_bpb` while unlocking `4x–8x` length extrapolation (512 -> 4096) and fast test-time recall? | Within `+0.015 bpb` of full-attention `ModernGPT` at `T=512`, beats full attention by `>= 0.10 bpb` at extrapolated `T=2048/4096`, and beats frozen base on D1/D3 with `O(1)` KV memory. |
| **T3.3** | **`LLM-JEPA` Hybrid Latent Prediction Loss (`L = L_NTP + λ·L_JEPA + μ·SIGReg`):** Predict future middle-layer embeddings (`t -> t+2, t+4`) in latent space with variance/covariance anti-collapse. | Does forcing world-model prediction in middle latent space improve sample efficiency, entity-key separation, and corruption robustness? | Lowers `val_bpb` by `>= 0.004` (or reduces cross-entity key collision by `>= 0.10` & boosts B5/corrupted-state robustness by `>= 15%`) vs pure NTP sibling. |
| **T3.4** | **Cortical Sparse `TopK` MLP (`5–8%` Active, BDH / Active-Dendrite Style):** Enforce Top-K activation sparsity (`K=128/2048`) inside middle MLPs during pretraining from iter 0. | Does training-time cortical sparsity create orthogonal, monosemantic entity keys that solve catastrophic forgetting and D2 binding natively? | Within `+0.020 bpb` of dense `ModernGPT`, cuts cross-entity key cosine collision by `>= 0.25`, and doubles D1/D2 episodic recall at half the forgetting (`WT_fgt`). |

---

## Track 4 (Days 6–7, ~24–30 GPU-hrs): Wake-Sleep CLS Consolidation & Long-Horizon Homeostasis

| ID | Experiment | Evaluation Protocol | Preregistered Falsifiable Pass Criterion |
| :--- | :--- | :--- | :--- |
| **T4.1** | **Wake-Sleep Complementary Learning Systems (CLS) Marathon:** Run a 5-domain uninterrupted stream (`WikiText -> Shakespeare -> Synthetic Code/Logic -> FineWeb-Edu -> Synthetic Entities`, interleaved with 3 Noisy-TV storms!). **Wake:** Piece 1A + Piece 3 (`AlphaEdit` fast memory). **Sleep:** When `||M||_F` nears 75% cap, run brief generative/high-salience replay into middle slow weights with UPGD/utility protection, then decay fast memory to restore fresh capacity. | Compare `Frozen Base`, `Naive Online SGD`, `RDumb`, `Wake-Only FastMem`, and **`Wake-Sleep CLS`** on cumulative 5-domain average CE + final forgetting on Domain 1 (WikiText) | `Wake-Sleep CLS` beats `Wake-Only FastMem` on Domain 4–5 plasticity (no saturation!) AND beats `Naive SGD` & `RDumb` on 5-domain average CE by `>= 0.15` nats with `WT_fgt <= +0.025`. |
| **T4.2** | **50-Shift Plasticity-Loss Homeostasis Marathon:** Stream 50 sequential non-stationary tasks/shifts testing **Continual Backprop (CBP)** vs **Shrink & Perturb** vs **nGPT unit-norm hypersphere** vs standard **AdamW**. | Measure **Plasticity Ratio** = `(gain on Tasks 41–50) / (gain on Tasks 1–10)` + dormant neuron fraction (`< 1%` active) + `eRank`. | Winning homeostasis rule maintains `Plasticity Ratio >= 0.85` and dormant units `< 5%` while vanilla AdamW degrades `< 0.65`. |

---

## Operational Checklist for `aip-main`
1. **Sync cleanly:** `git pull --rebase origin master` before starting and before every push; never commit `data/*` or `runs/*`.
2. **Finish active queue cleanly:** Do not abort nearly-finished `mHC / SuperBPE-16K / Engram` runs; log their final verdicts first, then prioritize Tracks 1 -> 2 -> 3 -> 4.
3. **Keep `loss-term` & `play.tunapro.xyz` live:** Run every GPU experiment in `loss-term`, record every single-variable sibling in `site/registry.json` (adding a clean `brain-plasticity` plane if helpful), and prune redundant intermediate `ckpt_XXXXXX.pt` files on `/mnt/depo1/ai-playground/`.
4. **Honest science above all:** Record every `FAIL` and `PARTIAL` with exact diagnostic numbers (just as we did for Piece 2 and D2 key overlap) into `research/05-experiments-and-roadmap/jumpstarted-plastic-brain-blueprint.md` and `server-week-frontier-agenda.md`!

---

## Connected Notes

- **Parent MOC:** [Experiments and Roadmap MOC](MOC-experiments.md) | [Vault Home](../INDEX.md)
- **Empirical Baseline:** [Jumpstarted Plastic Brain Blueprint](jumpstarted-plastic-brain-blueprint.md) | [Red-Team Audit Checklist](red-team-audit-checklist.md)
- **Theory Pillars:** [Surprise, Neuromodulation, and Noisy-TV](../02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md) | [Middle-Layer Grafting and Latent Thinking](../03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md) | [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md) | [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md)
