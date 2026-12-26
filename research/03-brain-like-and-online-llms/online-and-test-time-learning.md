---
title: "Online and Test-Time Learning LLMs (Titans, Hope, TTT, SEAL, DeltaNet)"
tags: [online-learning, titans, nested-learning, hope, ttt, in-place-ttt, seal, deltanet, rwkv-7]
aliases: ["Titans", "Nested Learning", "Hope", "TTT", "In-Place TTT", "SEAL", "Gated DeltaNet", "RWKV-7"]
pillar: 03-brain-like-and-online-llms
status: active
updated: 2026-12-27
---

# Online & Test-Time Learning LLMs (2024–2026)

> [!TIP] Plain-English Intuition
> Standard LLMs freeze their weights the moment pretraining ends—everything they "learn" during a conversation vanishes when the prompt window ends. Between 2024 and 2026, four major breakthroughs broke this freeze by turning **hidden states or MLP layers into live "fast weights"** that update via gradient descent or delta rules *while the model is reading*. Most exciting of all, **In-Place TTT (ICLR 2026 Oral)** lets you activate this directly inside existing pretrained LLMs without training from scratch!

---

## 1. Titans & Nested Learning / Hope (Google Research, 2025–2026)

### A. Titans: Learning to Memorize at Test Time (`arXiv:2501.00663`)
- **Authors:** Ali Behrouz, Peilin Zhong, Vahab Mirrokni (Google Research, Jan 2025; community PyTorch: `lucidrains/titans-pytorch`).
- **Core Idea:** Instead of compressing history into a fixed linear vector, Titans maintains a **deep neural long-term memory (LMM)** $M_t$ (a $\ge 2$-layer MLP) whose weights update online at test time via gradient descent on $\ell(M_{t-1}; x_t) = \|M_{t-1}(k_t) - v_t\|_2^2$:
  $$S_t = \eta_t S_{t-1} - \theta_t \nabla \ell(M_{t-1}; x_t), \qquad M_t = (1 - \alpha_t) M_{t-1} + S_t$$
  - $\nabla \ell$ = **momentary surprise** (unexpected input -> bigger write).
  - $\eta_t$ = **surprise momentum** (keeps writing across an entire surprising event).
  - $\alpha_t$ = **adaptive forgetting gate** (weight decay preventing memory saturation past **>2M tokens**).
- **Three Integration Patterns:** **MAC** (Memory as Context—best ultra-long extrapolation), **MAG** (Memory as Gate alongside sliding-window attention), **MAL** (Memory as Layer—fastest throughput).

### B. Nested Learning & Hope (*NeurIPS 2025*, `arXiv:2512.24695`)
- Reframed architecture and optimization as **nested multi-level optimization problems running at different clock speeds**.
- Replaced the binary split between short-term context and frozen pretraining with **Continuum Memory Systems (CMS)**—stacked memory blocks updating at staggered frequencies (every token, every 4–16 steps, slow long-term consolidation)—and introduced **Hope**, a self-modifying delta-rule model + CMS (community repo: `obekt/HOPE-nested-learning`).
- **Honest Limit:** Must be trained from scratch; inner MLP updates incur high GPU HBM bandwidth overhead; no official >70B open checkpoints.

---

## 2. The Test-Time Training (TTT) Family (2024–2026)

| Variant & Citation | What Updates at Test Time? | Key Advance | Open-Source Repo |
| :--- | :--- | :--- | :--- |
| **TTT-Linear / TTT-MLP** (Sun et al., `arXiv:2407.04620`, Jul 2024) | Custom RNN hidden state $W_t$ is a linear or 2-layer MLP updated by self-supervised GD on every token/chunk. | First practical meta-learned TTT sequence layers; TTT-MLP beats Mamba past 16K context. | `test-time-training/ttt-lm-pytorch` |
| **TTT-E2E** (Tandon, Sun et al., `arXiv:2512.23675`, Dec 2025) | Standard Transformer with Sliding-Window Attention runs mini-batch SGD on **next-token loss** directly into its MLP weights; initialization is end-to-end meta-learned. | Matches full-attention 3B scaling at **constant latency** (~2.7x faster at 128K) without custom RNN blocks. | `test-time-training/e2e` |
| **In-Place TTT** (Feng, Luo, Cai et al., Peking Univ. & ByteDance Seed, **ICLR 2026 Oral**, `arXiv:2604.06169`) | Repurposes the **existing MLP/SwiGLU down-projection ($W_{\text{down}}$)** of pretrained LLMs (Llama/Qwen) as **in-place fast weights** with an NTP-aligned chunk-wise scan. | **Drop-in upgrade for pretrained LLMs!** Scales 4B models to 128K–256K without pretraining from scratch; FSDP2 compatible. | `ByteDance-Seed/In-Place-TTT` |
| **TTT-Discover** (Yuksekgonul et al., Stanford/NVIDIA, `arXiv:2601.16175`, Jan 2026) | Runs **online RL + PUCT tree search** at test time on a single hard target problem optimizing *peak* reward. | New SOTA on open math problems, 2x faster GPU kernels, AtCoder algorithms (`gpt-oss-120b`). | `test-time-training/discover` |
| **VDS-TTT** (Moradi et al., `arXiv:2505.19475`, 2025/2026) | Generates $N$ solutions, filters via a learned **verifier**, updates lightweight **LoRA** adapters online. | Prevents noisy self-training drift; ~32% relative OOD reasoning gain on frozen LLMs. | — |

---

## 3. SEAL & Delta-Rule Fast Weights (Gated DeltaNet, Kimi Linear, RWKV-7)

### A. SEAL: Self-Adapting Language Models (MIT CSAIL, *NeurIPS 2025*, `arXiv:2506.10943`)
- Given a new passage or task, the LLM generates its own textual **"self-edit"** (synthetic QA/implications + hyperparameters), runs persistent **LoRA SFT** on itself, and learns via outer-loop **RL** how to write better self-edits (`github.com/Continual-Intelligence/SEAL`).
- **Crucial Warning:** Works well on *single-step* adaptation, but under **sequential continual streams** suffers **severe catastrophic forgetting** unless paired with replay or [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md).

### B. Fast Weight Programmers -> Mamba-2 -> Gated DeltaNet -> RWKV-7
Building on Schmidhuber's Fast Weight Programmers (1991) and **Mamba-2** (`arXiv:2405.21060`):
- **Gated DeltaNet** (Yang, Kautz, Hatamizadeh, NVIDIA, *ICLR 2025*, `arXiv:2412.06464`; `fla-org/flash-linear-attention`): Combines Mamba-2's forgetting gate $\alpha_t$ with the **online Delta Rule** (1-step gradient descent on $\frac{1}{2}\|S_{t-1}k_t - v_t\|^2$):
  $$S_t = \alpha_t S_{t-1} + \beta_t \big(v_t - \alpha_t S_{t-1} k_t\big) k_t^\top$$
  Unlike pure additive memory, subtracting $\alpha_t S_{t-1} k_t$ enables **targeted key-value overwriting**!
- **2025–2026 Industry Standard (3:1 Hybrids):** Combining **3 Gated DeltaNet layers : 1 full softmax attention layer** became the dominant efficiency architecture in frontier open models (**Qwen3-Next / Qwen3.5**, **Kimi Linear** `arXiv:2510.26692` with channel-wise Kimi Delta Attention giving 75% KV-cache cut & 6x decode speedup at 1M context, and **Gated DeltaNet-2** `arXiv:2605.22791`).
- **RWKV-7 "Goose"** (Peng et al., `arXiv:2503.14456`, Mar 2025): 100% attention-free RNN generalizing the delta rule with vector decay and decoupled erase/write keys ($O(1)$ per-token memory/compute, strong formal state tracking).

---

## Trade-Offs: Fast-Weight Online Updates vs. Persistent Continual Learning

| Strengths | Honest Limitations |
| :--- | :--- |
| - **Real online adaptation:** In-Place TTT and Gated DeltaNet learn continuously while reading long streams.<br>- **Bridges offline + online:** In-Place TTT and VDS-TTT upgrade *already pretrained* LLMs without discarding their world knowledge.<br>- **Fast hardware execution:** 3:1 Gated DeltaNet hybrids and chunk-wise In-Place TTT run cleanly on modern GPUs. | - **Session ephemerality vs. forgetting:** DeltaNet and TTT-E2E mostly reset between sessions (working memory), while persistent SFT methods (SEAL) suffer catastrophic forgetting on long sequential streams without replay/sleep.<br>- **Multi-tenant serving pain:** Per-user mutated weights break standard shared-weight GPU batching.<br>- **Drift without verifiers:** Blindly updating weights on noisy user streams can cause collapse—requiring surprise gates, verifiers, or [ErrP-style feedback](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md). |

---

## Connected Notes

- **Area Map:** [MOC — Brain-Like and Online LLMs](MOC-brain-like-llms.md)
- **Solving Multi-Session Forgetting:** [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md) | [Sparse Memory Finetuning (SMFT)](sparse-and-looped-architectures.md)
- **Hebbian / Local Cousins:** [The Dragon Hatchling (BDH)](dragon-hatchling-bdh.md) | [Hebbian, STDP and Three-Factor Rules](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md)
- **Co-Adaptation for Living Brains:** [Brain-AI Alignment and Hooks](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md)
- **Measuring Online Learning Properly:** [Metrics Beyond Next-Token Loss](../05-experiments-and-roadmap/metrics-beyond-next-token-loss.md)
