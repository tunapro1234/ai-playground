---
title: "The Dragon Hatchling (BDH): Sparse Scale-Free Hebbian LLMs"
tags: [bdh, dragon-hatchling, pathway, sparse, hebbian, monosemanticity, scale-free]
aliases: ["BDH", "Dragon Hatchling"]
pillar: 03-brain-like-and-online-llms
status: active
updated: 2026-12-27
---

# The Dragon Hatchling (BDH) — Bridging Neurons and Transformers

> [!TIP] Plain-English Intuition
> Published in September 2025, **BDH (The Dragon Hatchling)** asks: *what if you start from a biologically realistic sparse graph of locally interacting neurons—where only ~5% fire at once and active synapses strengthen via Hebbian rules—and derive a GPU-friendly language model from it?* The result matches GPT-2 scaling laws from 10M to 1B parameters while producing naturally interpretable, single-concept ("monosemantic") neurons.

---

## 1. Paper, Code & Core Architecture

- **Citation:** Adrian Kosowski, Przemyslaw Uznanski, Jan Chorowski, Zuzanna Stamirowska, Michal Bartoszkiewicz (Pathway), *"The Dragon Hatchling: The Missing Link between the Transformer and Models of the Brain"*, `arXiv:2509.26507` (Sept 2025).
- **Open-Source Reference:** Minimalist `nanoGPT`-style PyTorch code (`bdh.py`) at `github.com/pathwaycom/bdh` (fits directly into our `ai-playground` style!).

### Two Equivalent Views: Biological Graph vs. `BDH-GPU`
1. **Biological Graph View (BDH):** A modular, **scale-free** (heavy-tailed) graph of $n$ locally interacting neuron particles. Instead of global all-to-all dot-product softmax attention, attention emerges from local graph message passing, and short-term working memory lives in dynamic synaptic strengths updated by a **local Hebbian rule** ("fire together, wire together").
2. **GPU Tensor View (`BDH-GPU`):** A mathematically equivalent state-space / mean-field tensor form that runs efficiently on GPUs:
   - Low-rank **encoder/decoder** projections expand dense token embeddings into a much wider, strictly non-negative neuron concept space.
   - **ReLU gating** induces natural extreme sparsity: **~5% active neurons (~95% silent)** per token step—closely mirroring cortical sparsity!
   - **Strict-past linear attention + RoPE + LayerNorm** replaces softmax attention and growing KV-caches with a fixed-size recurrent synaptic state matrix.

---

## 2. Verified Empirical Findings

- **GPT-2 Parity Scaling Laws:** Across **10M to 1B parameters**, `BDH-GPU` exhibits clean power-law scaling matching or rivaling standard GPT-2 Transformers on identical language modeling and translation datasets.
- **Built-In Monosemanticity:** Because activations are both very sparse (~5%) and strictly positive (ReLU), individual neurons and dynamically strengthening synapses cleanly track isolated human-understandable concepts (e.g., currencies, political entities) *without* needing post-hoc Sparse Autoencoders (SAEs).
- **Direct Model Merging (Compositionality):** Independently trained BDH models can be concatenated along their sparse neuron dimension to merge capabilities (though merging heavily disjoint domains still introduces some interference).

---

## 3. Honest Critique: Offline Slow Weights vs. Online Working Memory

This distinction is essential for anyone exploring BDH for online continual learning:

| Aspect | What BDH Actually Does | Common Misconception |
| :--- | :--- | :--- |
| **Slow Structural Weights** (encoders/decoders) | Trained **completely offline with standard backpropagation** (truncated BPTT) and frozen at inference. | *"BDH learns everything locally without backprop."* (False!) |
| **Fast "Hebbian" Synaptic State** | A fixed-size recurrent linear-attention matrix updated by outer products during a sequence—acts as **in-context working memory** and resets between sessions. | *"BDH permanently learns new facts forever at test time."* (False—same fixed-state capacity limits as other linear RNNs!) |
| **Scale & Conversion** | Validated up to ~1B params; **no weight-conversion path** from Llama/Qwen yet; naive `bdh.py` lacks fused CUDA kernels. | *"Drop-in replacement for 70B frontier LLMs."* (Not yet.) |

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations |
| :--- | :--- |
| - **Cleanest small-scale bridge** between sparse biological neuron graphs and GPT-2-level language modeling.<br>- **Built-in ~5% sparsity & monosemanticity:** Fascinating for interpretability and potentially cleaner [brain-AI alignment](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md).<br>- **Easy to test in `ai-playground`:** `bdh.py` is minimalist PyTorch and trains 10M–50M models comfortably on our 8–12 GB GPUs! | - **Not true continual weight learning:** Hebbian state is ephemeral working memory; slow weights still need offline backprop.<br>- **No pretrained LLM conversion:** Cannot import Qwen/Llama knowledge.<br>- **Linear-state recall ceiling:** Fixed recurrent matrix faces standard linear-RNN recall limits on ultra-long exact copy tasks. |

---

## Connected Notes

- **Area Map:** [MOC — Brain-Like and Online LLMs](MOC-brain-like-llms.md)
- **Pure Local Hebbian Precursor:** [HTM and Active Dendrites](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) | [Hebbian, STDP and Three-Factor Rules](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md)
- **Stronger Online Memory Rules (Delta Rule / Titans):** [Online and Test-Time Learning](online-and-test-time-learning.md)
- **Benchmarking BDH vs. GPT in `ai-playground`:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md)
