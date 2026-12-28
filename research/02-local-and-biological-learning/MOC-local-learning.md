---
title: "MOC — Local and Biologically Plausible Learning"
tags: [moc, local-learning, predictive-coding, hebbian, stdp, e-prop, cls, backprop-free]
aliases: ["Local Learning MOC", "Biological Learning MOC"]
pillar: 02-local-and-biological-learning
status: active
updated: 2026-12-28
---

# Map of Content: Local & Biologically Plausible Learning

> [!TIP] Plain-English Intuition
> Modern AI relies almost entirely on **backpropagation**—a global mathematical "teacher" that computes exact derivatives from the final output backward through every layer. Biological brains cannot do this: a synapse only sees the two neurons touching it plus a broadcast chemical signal (like dopamine). This pillar audits every major brain-inspired learning algorithm through 2026, showing honestly **which ones beat backprop in specific niches** (online continual learning, streaming memory, analog chips) and **where backprop still dominates**.

---

## Notes in This Pillar

1. **[Predictive Coding and the Free Energy Principle](predictive-coding-and-free-energy.md)**
   - Rao & Ballard, Karl Friston's Free Energy Principle, DishBrain & Cortical Labs CL1 (2025), Prospective Configuration (*Nature Neurosci.* 2024), iPC (ICLR 2024), **128-layer uPC** (NeurIPS 2025), **Meta-PCN** (ICLR 2026), and `PCX`/`JPC`/`pyhgf`.
2. **[Hebbian, STDP, Three-Factor Rules, and Fly Circuits](hebbian-stdp-and-three-factor.md)**
   - Why raw STDP stalls on deep tasks, **e-prop / OTTT / OSTL** ($O(1)$ temporal memory), **Burstprop / BurstCCN** (apical dendrite credit assignment), **SoftHebb**, and **FlyPrompt / Fly-CL** (ICLR 2026 SOTA continual learning via fruit-fly mushroom-body expansion).
3. **[Backpropagation Alternatives (Honest Reality Check)](backprop-alternatives.md)**
   - **Equilibrium Propagation & Holomorphic EP** (analog hardware killer app), **Forward-Forward** & **PEPITA** (honest scaling verdict), **Feedback Alignment / DFA**, and **Zeroth-Order / MeZO / LoZO** (12x lower memory LLM fine-tuning).
4. **[Complementary Learning Systems (Hippocampus + Neocortex)](complementary-learning-systems.md)**
   - Fast episodic encoding + slow semantic consolidation + "sleep replay": **Larimar**, **HippoRAG 2**, **Google's Sleep LLM framework (2025–2026)**, and **HiCL**—currently the highest-impact brain-inspired learning architecture in real-world AI.
5. **[Surprise, Neuromodulation, and the Noisy-TV Problem](surprise-neuromodulation-and-noisy-tv.md)**
   - ACh vs. NA expected/unexpected uncertainty, why naive surprise/band-pass/LP gates fail on Noisy TV and lies, **entropy-corrected `LP_info`**, MIRAS-Yaad Huber loss, gate-coupled decay, and CBP/UPGD homeostasis.

---

## Master Comparison Matrix (2026 Reality Check vs. Backprop)

| Learning Family | Temporal Memory | GPU Speed vs. BP | Strictly Local? | Best Verified Result (2026) | True Sweet Spot |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Backprop / BPTT** | $O(T \cdot N)$ | **1x** (baseline) | No (global + $W^\top$) | Frontier 1T+ LLMs & vision | From-scratch dense GPU pretraining |
| **[Predictive Coding](predictive-coding-and-free-energy.md)** (iPC / uPC / Meta-PCN) | ~2x activations | 3x–20x slower | Yes (layer-parallel) | 128-layer ResNets (uPC); beats BP in 29/30 VGG/ResNet-18 setups (Meta-PCN) | Continual/noisy regimes, bidirectional generative+discriminative nets |
| **[e-prop / OTTT / OSTL](hebbian-stdp-and-three-factor.md)** | **$O(1)$ in time** | 1.5x–5x slower | Temporal-local + 3rd factor | TIMIT, Atari RL, ImageNet conv-SNNs, on-chip SpiNNaker 2 | Streaming online RNNs/SNNs & edge neuromorphic chips |
| **[Burstprop / BurstCCN](hebbian-stdp-and-three-factor.md)** | $O(L)$ (2-comp.) | 5x–15x slower | Spatial + temporal local | Matches BP on 5-layer MNIST / shallow CIFAR-10 | Biophysical apical-dendrite credit assignment theory |
| **[SoftHebb](hebbian-stdp-and-three-factor.md)** | $O(1)$ across depth | ~0.5x–1x | 100% local, zero feedback | 99.4% MNIST, 80.3% CIFAR-10, 27.3% ImageNet (linear probe) | Fast unsupervised low-level feature extraction |
| **[Fly Expansion](hebbian-stdp-and-three-factor.md)** (FlyPrompt / Fly-CL) | Sparse high-dim | **~10x faster** task updates | Local readout atop frozen net | **83.2% ImageNet-R**; +11–12% SOTA online continual learning (ICLR 2026) | Ultra-fast, low-forgetting continual heads atop pretrained backbones |
| **[Equilibrium Prop](backprop-alternatives.md)** (hEP / Deep EP) | $O(L)$ steady-state | 10x–100x slower on GPU | Strictly local contrastive | 36.5% ImageNet 32x32 (vs 37.2% BP); deep VGG CRNNs | **Physical analog / memristor / optical chips** (nanosecond relaxation) |
| **[Forward-Forward / PEPITA](backprop-alternatives.md)** | $O(1)$ / $O(L)$ | 2x–4x slower | Layer-local / 2-pass | ~88% CIFAR-10 (tuned FF); widens gap on CIFAR-100 / ImageNet | Pedagogical; negative deep-scaling result |
| **[Zeroth-Order](backprop-alternatives.md)** (MeZO / LoZO) | **12x lower** (inference-level) | 5x–50x more steps | Black-box scalar loss | Fine-tunes **OPT-66B** near Adam accuracy on single GPU | Memory-starved LLM fine-tuning (not from-scratch pretraining) |
| **[CLS + Sleep Replay](complementary-learning-systems.md)** | Episodic store / sparse adapters | Low online + offline sleep | Wraps around BP neocortex | Frontier continual memory (**HippoRAG 2**, **Larimar**, **Sleep LLMs**) | **Real-world continual learning without catastrophic forgetting** |

---

## Connected Notes

- **Vault Home:** [INDEX](../INDEX.md) | [Plain-English Glossary](../GLOSSARY.md)
- **Anatomical Substrate:** [Universal Cortical Algorithm](../01-neocortex-and-cortical-columns/universal-cortical-algorithm.md) | [HTM and Active Dendrites](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md)
- **Online Learning in Modern LLMs:** [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md) | [Sparse and Looped Architectures](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md)
- **Co-Adaptation in Living Brains:** [Brain-AI Alignment and Hooks](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md)
- **Experimental Design:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md) | [Metrics Beyond Next-Token Loss](../05-experiments-and-roadmap/metrics-beyond-next-token-loss.md)
