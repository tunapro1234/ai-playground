---
title: "MOC — Brain-Like, Online-Learning, and World-Model LLMs"
tags: [moc, llm, spikingbrain, bdh, titans, ttt, jepa, sparse-memory, looped-transformers]
aliases: ["Brain-Like LLMs MOC", "Online LLMs MOC"]
pillar: 03-brain-like-and-online-llms
status: active
updated: 2026-12-28
---

# Map of Content: Brain-Like, Online-Learning & World-Model LLMs

> [!TIP] Plain-English Intuition
> Pure biological models like [HTM](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) cannot yet match the vast world knowledge of modern LLMs—while standard LLMs remain frozen, dense, and glued to raw token prediction. This pillar maps the **2024–2026 frontier merging both worlds**: converting pretrained LLMs into spiking/linear models, building sparse Hebbian neuron graphs, updating weights live at test time, predicting in latent world-model space (JEPA), and isolating continual updates to sparse memory slots.

---

## Notes in This Pillar

1. **[Pretrained LLM Conversion and SpikingBrain](llm-conversion-and-spikingbrain.md)**
   - How to extract world knowledge from Qwen/Llama without training from scratch: **SpikingBrain 1.0 & 2.0** (`arXiv:2509.05276` & `2604.22575`), **SpikeGPT / SpikeLLM**, and **LoLCATs** (linearizing Llama-3-8B in just 40M tokens!), **MOHAWK**, and **MambaInLlama**.
2. **[The Dragon Hatchling (BDH)](dragon-hatchling-bdh.md)**
   - Pathway's Sept 2025 architecture (`arXiv:2509.26507`): scale-free sparse neuron graphs (~5% active), natural monosemanticity, and local Hebbian working memory—with an honest distinction between offline backprop slow weights and online fast states.
3. **[Online and Test-Time Learning LLMs](online-and-test-time-learning.md)**
   - Models that actually learn while reading: **Titans** & **Nested Learning / Hope** (Google Research), **TTT / TTT-E2E / In-Place TTT** (ICLR 2026 Oral — turning pretrained MLP weights into fast weights!), **SEAL** (MIT CSAIL), and **Gated DeltaNet / RWKV-7**.
4. **[JEPA and World Models](jepa-and-world-models.md)**
   - Yann LeCun & **AMI Labs** (2026): **I-JEPA, V-JEPA 2 / 2.1, VL-JEPA, LLM-JEPA, LeJEPA (SIGReg), LeWorldModel**—plus an honest breakdown of the **"JEPA Paradox" in text** and the debate over whether multimodal LLMs already learn world models.
5. **[Sparse Memory and Looped / Recurrent-Depth Architectures](sparse-and-looped-architectures.md)**
   - **Meta Sparse Memory Layers + SMFT** (cutting catastrophic forgetting from 89% to 11% without replay!), **Huginn-3.5B**, **Retrofitted Recurrence** (`arXiv:2511.07384`), and **Mixture-of-Recursions (MoR)** for variable cortical "thinking depth."
6. **[Middle-Layer Grafting, Latent Thinking, and Collapse Guards](middle-layer-grafting-and-latent-thinking.md)**
   - Freezing Prelude ("Eye") and Coda ("Mouth") to graft cortical modules into the middle concept canvas with zero-init gates, avoiding the double-zero saddle, defeating Alavi 4-mode latent collapse and Silent Rank Collapse, and shielding knowledge via AlphaEdit null-space projection.

---

## Quick Decision Matrix: Which Architecture Solves Which Brain Property?

| Architecture | Keeps Pretrained LLM Knowledge? | True Online / Continual Weight Learning? | Primary Brain-Like Property | Fits 8–12 GB GPU Prototyping? |
| :--- | :---: | :---: | :--- | :---: |
| **[SpikingBrain 1.0 / 2.0](llm-conversion-and-spikingbrain.md)** | Yes (Qwen -> Hybrid) | **No** (inference efficiency only) | ~64–69% event-driven spiking sparsity + $O(n)$ 4M–10M context | Inference yes (5B/7B quantized); full conversion no |
| **[LoLCATs](llm-conversion-and-spikingbrain.md)** | Yes (**40M tokens!**) | No (working memory only) | Linear recurrent state + local sliding window | **Yes** (1B–3B conversion fits 8–12 GB) |
| **[BDH](dragon-hatchling-bdh.md)** | No (from scratch) | Working memory only | Scale-free graph, ~5% ReLU sparsity, monosemanticity, Hebbian fast state | **Yes** (10M–150M training from scratch) |
| **[Titans / Hope](online-and-test-time-learning.md)** | No (from scratch) | Yes (test-time LMM + multi-clock CMS) | Surprise-gated neural memory + adaptive forgetting | **Yes** (small-scale PyTorch experiments) |
| **[In-Place TTT](online-and-test-time-learning.md)** | **Yes (drop-in!)** | **Yes** (chunk-wise fast weights in $W_{\text{down}}$) | Turns pretrained MLP projections into NTP-aligned online fast weights | **Yes** (0.5B–4B models) |
| **[Sparse Memory + SMFT](sparse-and-looped-architectures.md)** | Yes (retrofit) | **Yes (best low-forgetting: 11% drop!)** | Sparse associative memory slots + TF-IDF isolated updates | **Yes** (1B–3B + compact/offloaded memory table) |
| **[LLM-JEPA / V-JEPA 2](jepa-and-world-models.md)** | Yes (hybrid loss) | No (representation objective) | Latent-space world prediction discarding surface noise | **Yes** (small `LLM-JEPA` aux loss in `ai-playground`) |
| **[Huginn / MoR](sparse-and-looped-architectures.md)** | Yes (retrofit) | No (latent test-time compute) | Cortical recurrence: variable "thinking depth" per token | **Yes** (Huginn-3.5B inference; <500M MoR training) |

---

## Connected Notes

- **Vault Home:** [INDEX](../INDEX.md) | [Plain-English Glossary](../GLOSSARY.md)
- **Biological Inspirations:** [Neocortex & Cortical Columns](../01-neocortex-and-cortical-columns/MOC-neocortex.md) | [Local Learning & CLS](../02-local-and-biological-learning/MOC-local-learning.md)
- **Hooking These Into Brains:** [Meta FAIR Brain Models](../04-brain-foundation-models-and-bci/meta-brain-models.md) | [Brain-AI Alignment and Hooks](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md)
- **What to Build First in `ai-playground`:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md) | [Roadmap to Brain Integration](../05-experiments-and-roadmap/roadmap-to-brain-integration.md)
