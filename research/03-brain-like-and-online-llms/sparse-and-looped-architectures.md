---
title: "Sparse Memory Layers and Looped / Recurrent-Depth Architectures"
tags: [sparse-memory, smft, continual-learning, looped-transformers, huginn, mor, recurrent-depth]
aliases: ["Sparse Memory Layers", "SMFT", "Looped Transformers", "Huginn", "Mixture-of-Recursions"]
pillar: 03-brain-like-and-online-llms
status: active
updated: 2026-12-27
---

# Sparse Memory Layers & Looped / Recurrent-Depth Architectures

> [!TIP] Plain-English Intuition
> Two simple structural gaps separate standard Transformers from biological neocortex: (1) updating a dense FFN layer touches millions of weights at once and causes catastrophic forgetting, whereas the brain updates only **tiny sparse memory slots**; and (2) standard Transformers spend the exact same fixed layer depth on *"the"* as on a hard math puzzle, whereas cortex uses **recurrent feedback loops** to think longer when something is hard. Both gaps saw major 2024–2026 breakthroughs!

---

## 1. Sparse Memory Layers & Continual Learning Without Forgetting (Meta FAIR)

### A. Memory Layers at Scale (Berges, Oguz, Zettlemoyer et al., *arXiv:2412.09764*, Dec 2024)
- **Mechanism:** Replaces select Transformer FFN layers with massive trainable key-value lookup tables (scaled up to **128B memory parameters** on 1.3B–8B dense backbones; open code: `github.com/facebookresearch/memory`).
- **Product-Key Retrieval:** Factorizes $N$ keys into two $\sqrt{N}$ sub-key codebooks so each token cheaply retrieves only the **top-$k$ (e.g., $k=32$) sparse slots**, combined via SiLU-gated projection ("Memory+"). Decouples factual capacity from active compute and beats compute-matched dense and MoE baselines on factual QA.

### B. Continual Learning via Sparse Memory Finetuning — SMFT (Lin, Zettlemoyer, Berges, Oguz et al., *arXiv:2510.15103*, Oct 2025)
- **Breakthrough Mechanism:** Freezes all dense backbone weights and restricts gradient updates **exclusively to the top-$t$ memory slots** uniquely activated by new facts—selected via a **TF-IDF score** comparing slot access frequency on the new batch vs. background pretraining frequency!
- **Headline Benchmark (1.3B models, NaturalQuestions & TriviaQA, ZERO data replay):**

| Update Method (Equal New-Fact Acquisition) | Drop in Prior Knowledge (NaturalQuestions F1) |
| :--- | :---: |
| **Full Finetuning** | **-89% drop** (catastrophic forgetting) |
| **LoRA Finetuning** | **-71% drop** (still severe forgetting) |
| **Sparse Memory Finetuning (SMFT)** | **-11% drop** (8x less forgetting, no replay!) |

- **Honest Limits:** Scattered memory lookups are VRAM-bandwidth bound (needing custom kernels or CPU-offloaded tables at huge sizes); excels at factual/associative memory more than multi-step reasoning; standard open LLMs require retrofitting a memory layer (proven feasible at ~1.3B scale).

---

## 2. Looped / Recurrent-Depth Transformers (Cortical Recurrence)

Rooted in **Adaptive Computation Time (Graves, 2016)** and **Universal Transformers (Dehghani et al., 2018)**, recurrent-depth models iterate a shared Transformer core multiple times per token—allocating extra latent "thinking steps" without increasing parameter count.

### A. Huginn-3.5B (Geiping, Goldstein et al., UMD / LLNL, *NeurIPS 2025*, `arXiv:2502.05171`)
- **Architecture:** **Prelude ($\mathcal{P}$)** embeds inputs -> **Core ($\mathcal{R}$)** shared Transformer block loops $r$ times with prelude skip-injection -> **Coda ($\mathcal{C}$)** projects to output logits. (Open weights: `tomg-group-umd/huginn-0125`, ~3 GB in 4-bit.)
- **Training Trick:** Samples random recurrence depth $r$ from a heavy-tailed log-normal Poisson distribution per batch, using **truncated BPTT** through only the final $k=8$ loops to keep VRAM bounded.
- **Test-Time Latent Scaling:** Unrolling $r$ deeper at inference improves math/logic benchmarks without emitting Chain-of-Thought tokens or needing RL/CoT data, scaling effective compute up to **~50B-param FLOP equivalence**.

### B. Retrofitting Pretrained LLMs & Mixture-of-Recursions (MoR)
- **Retrofitted Recurrence (McLeish, Geiping, Goldstein, Goldblum et al., `arXiv:2511.07384`, Nov 2025):** Proves you do *not* need 800B tokens from scratch—existing pretrained non-recurrent LLMs can be retrofitted into depth-recurrent models via a recurrence curriculum!
- **Mixture-of-Recursions — MoR (Bae et al., `arXiv:2507.10524`, Jul 2025):** Combines weight-tied recursive blocks with **lightweight per-token depth routers** (fixing early-exit KV-cache mismatches), improving both validation perplexity and throughput across 135M–1.7B models.

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations |
| :--- | :--- |
| - **SMFT is the strongest LLM-scale continual-learning result:** 11% vs. 89% forgetting without replay.<br>- **MoR / Huginn match biological recurrence:** Variable thinking time per token in pure PyTorch.<br>- **Consumer GPU friendly:** Retrofitting a compact Product-Key Memory layer + TF-IDF SMFT or training a <100M Looped/MoR model fits 8–12 GB VRAM cleanly. | - **Sparse Memory:** Memory-bandwidth bound; factual lookup > algorithmic reasoning.<br>- **Looped Depth:** Inference latency scales linearly with loop count $r$; latent thinking is opaque compared to readable CoT; variable-depth KV caching adds engineering complexity. |

---

## Connected Notes

- **Area Map:** [MOC — Brain-Like and Online LLMs](MOC-brain-like-llms.md)
- **Why Sparsity Stops Forgetting in Biology:** [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md) | [HTM and Active Dendrites](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) | [Fly-CL Sparse Expansion](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md)
- **Combining Sparse Memory With Fast Weights & Linearization:** [Pretrained LLM Conversion and SpikingBrain](llm-conversion-and-spikingbrain.md) | [Online and Test-Time Learning](online-and-test-time-learning.md)
- **Experimental Plans:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md) | [Roadmap to Brain Integration](../05-experiments-and-roadmap/roadmap-to-brain-integration.md)
