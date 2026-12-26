---
title: "Pretrained LLM Conversion and SpikingBrain (1.0 & 2.0)"
tags: [spikingbrain, snn, conversion, lolcats, mohawk, mambainllama, spikellm, linear-attention]
aliases: ["SpikingBrain", "SpikingBrain 2.0", "LLM Conversion", "LoLCATs", "MOHAWK", "MambaInLlama"]
pillar: 03-brain-like-and-online-llms
status: active
updated: 2026-12-27
---

# Pretrained LLM Conversion & SpikingBrain (1.0 & 2.0)

> [!TIP] Plain-English Intuition
> Training a brain-like model from scratch costs trillions of tokens and usually produces weak language skills. **LLM Conversion** exploits a clever shortcut: most factual and world knowledge inside a pretrained Transformer lives inside its **FFN/MLP weights**, while attention mostly routes tokens. By keeping the FFN weights intact and converting attention + activations, papers like **SpikingBrain (Sept 2025 & Apr 2026)** and **LoLCATs** port existing Qwen or Llama knowledge into linear, recurrent, or spiking architectures using **0.04%–2%** of original pretraining data.

---

## 1. SpikingBrain 1.0 (Sept 2025) & SpikingBrain 2.0 (Apr 2026)

### SpikingBrain 1.0 (`arXiv:2509.05276`, Sept 2025, CAS / BICLab)
- **Base & Models:** Converted from **Qwen2.5-7B-base** into:
  - **SpikingBrain-7B:** Interleaved Linear Attention + Sliding Window Attention (SWA) for $O(n)$ compute and constant inference memory.
  - **SpikingBrain-76B:** Hybrid-linear **MoE** blending linear, SWA, and select full softmax attention branches + MoE upcycling (16 routed experts + shared experts + 128 attention sinks).
- **Transformer-to-Hybrid (T2H) Conversion Pipeline:**
  1. Remap pretrained Qwen2.5 attention weights into linear/SWA equivalents to retain world knowledge.
  2. Continual pretraining on **~150B tokens** (<2% of Qwen2.5's 18T budget), preserving **~90%** of Qwen2.5-7B scores on MMLU, CMMLU, ARC-C, and GSM8K.
  3. Apply **Adaptive Threshold Spiking** converting continuous activations into binary/ternary/integer spike trains -> **~69.15% activation sparsity** (event-driven addition-only ops on neuromorphic hardware).
- **Speed & Open-Source:** **>100x Time-to-First-Token (TTFT) speedup at 4M context** (trained on non-NVIDIA MetaX GPUs). Open weights, code, and `vllm-hymeta` at `github.com/BICLab/SpikingBrain-7B`.

### SpikingBrain 2.0 (`arXiv:2604.22575`, Apr 2026, CAS / BICLab)
- **Base & Models:** **SpB2.0-5B** (base/instruct/think) and **SpB2.0-VL-5B** (vision-language), converted from **Qwen3-4B** in **<7,000 A100 GPU hours**.
- **Dual-Space Sparse Attention (DSSA):** 1:3 hybrid mixing **MoBA** (Mixture of Block Attention—sparse softmax over selected history blocks to preserve exact recall) and **SSE** (Sparse State Expansion derived from [Gated DeltaNet](online-and-test-time-learning.md)).
- **Dual-Path Activation Coding:** Ships **FP8** for NVIDIA Tensor Cores *and* **INT8-Spiking** (~64.31% micro-sparsity) for edge/neuromorphic chips—acknowledging that unstructured spiking does not naturally beat dense FP8 on standard NVIDIA GPUs.
- **Scale & Open-Source:** **10.13x TTFT speedup at 4M tokens** and **>10M token context** on 8x A100 via vLLM (`github.com/BICLab/SpikingBrain2.0`).

> [!IMPORTANT] Crucial Reality Check on SpikingBrain
> Despite the name, SpikingBrain has **zero online weight plasticity**. It is strictly an **efficiency, sparsity, and ultra-long-context inference conversion** trained offline with standard backpropagation. For true online learning on top of a pretrained LLM, combine conversion with [In-Place TTT](online-and-test-time-learning.md) or [Sparse Memory Finetuning (SMFT)](sparse-and-looped-architectures.md).

---

## 2. Other Spiking LLMs & Low-Cost Transformer Conversion Pipelines

### Spiking LM Lineage
- **Spikformer / Spikingformer (`2209.15425`, `2304.11954`):** Multiplication-free binary Spiking Self-Attention (no softmax); foundational vision/small-scale SNN work.
- **SpikeGPT (`2302.13939`, Zhu & Eshraghian 2023):** First generative spiking LM (~216M params, RWKV-style linear recurrence, trained from scratch).
- **SpikeLM / SpikingLM (`2406.03287`, Xing et al. 2024):** Elastic bi-spiking + `Spike2Max` fixing dead-neuron gradients at BERT/GPT-2 scale.
- **SpikeLLM (`2407.04752`, Xing et al. 2024):** Post-hoc conversion of **7B–70B LLaMA** into Generalized Integrate-and-Fire SNNs via Optimal Brain Spiking (inference compression only; no linear context speedup).

### Pretrained Transformer-to-Linear / SSM Conversion (Feasible on Small Compute!)

| Pipeline & Paper | Target Architecture | Data & Compute Cost | Key Mechanism | Honest Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **LoLCATs** (Stanford / Hazy, `arXiv:2410.10254`, Oct 2024) | Learned Linear Attention + Sliding Window (SWA) | **~40M tokens** (<0.2% params; 1x 40GB GPU for Llama-3-8B!) | Layerwise MSE attention transfer against frozen softmax teacher + LoRA recovery | **Cheapest conversion by far** (1B–3B fits 8–12 GB VRAM!). Pure linear state outside SWA still trails exact needle-in-a-haystack copy recall. |
| **MOHAWK** (Bick, Kolter, Gu, `arXiv:2408.10189`, Aug 2024) | Mamba-2 (pure or hybrid SSM) | **3B–5B tokens** (<1% pretraining) | 3-stage distillation: matrix orientation -> hidden-state alignment -> end-to-end weight transfer | Produces true Mamba-2 SSM student (Phi-Mamba, Llamba); needs multi-B token budget. |
| **MambaInLlama** (Wang, Rush, Dao, `arXiv:2408.15237`, Aug 2024) | 25%–50% Attention / Mamba-2 Hybrid | **~20B tokens** | Reuses pretrained $Q,K,V,O$ projections to initialize Mamba-2 $C,B,X$ parameters | Keeping 25%–50% softmax layers preserves sharp recall and chat quality far better than pure SSMs. |

---

## Takeaway: Can We "Extract World Knowledge" From GPT Into a Brain-Like Model?

- **Into a linear-attention, hybrid SSM, or sparse-memory model:** **Yes—proven and practical!** LoLCATs does it in **40M tokens** because FFN world knowledge transfers verbatim.
- **Into a completely non-Transformer graph/spiking topology** (like [HTM](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) or [BDH](dragon-hatchling-bdh.md)): **Not yet solved**—no clean weight-mapping recipe exists, so those architectures still train from scratch.

---

## Connected Notes

- **Area Map:** [MOC — Brain-Like and Online LLMs](MOC-brain-like-llms.md)
- **What About From-Scratch Brain-Like Graph LLMs?** [The Dragon Hatchling (BDH)](dragon-hatchling-bdh.md)
- **Adding True Online Learning to Converted LLMs:** [Online and Test-Time Learning](online-and-test-time-learning.md) | [Sparse and Looped Architectures](sparse-and-looped-architectures.md)
- **Local Learning for SNNs:** [Hebbian, STDP and Three-Factor Rules](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md)
- **Consumer GPU Recipe:** [Roadmap to Brain Integration](../05-experiments-and-roadmap/roadmap-to-brain-integration.md)
