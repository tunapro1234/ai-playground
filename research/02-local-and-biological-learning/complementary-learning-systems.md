---
title: "Complementary Learning Systems (Hippocampus + Neocortex + Sleep Replay)"
tags: [cls, hippocampus, neocortex, sleep-replay, continual-learning, hipporag, larimar, hicl]
aliases: ["Complementary Learning Systems", "CLS", "Sleep Replay", "HippoRAG", "Larimar"]
pillar: 02-local-and-biological-learning
status: active
updated: 2026-12-27
---

# Complementary Learning Systems (Hippocampus + Neocortex + Sleep Replay)

> [!TIP] Plain-English Intuition
> Why does the human brain have *two* memory systems instead of one? **McClelland, McNaughton & O'Reilly (1995)** discovered the fundamental trade-off: if a single neural network learns new facts instantly, it overwrites old structure (catastrophic forgetting); if it learns slowly enough to protect structure, it cannot remember what happened five minutes ago. Evolution solved this with **two speeds**: a fast, sparse **hippocampus** that memorizes today's events immediately, and a slow **neocortex** that absorbs them gradually during **sleep replay**. In 2024–2026, this became the **single most successful brain-inspired pattern in frontier AI**.

---

## 1. The Biological Two-Speed Blueprint

```mermaid
flowchart LR
    E["Live Experience / Stream"] --> H["Hippocampus (Fast, Sparse, Pattern-Separated Episodic Memory)"]
    E --> N["Neocortex (Slow, Dense, Overlapping Semantic World Model)"]
    H -- "Offline Sleep Replay (Interleaved Consolidation)" --> N
    N -- "Contextual Retrieval & Priors" --> H
```

1. **Hippocampus (Fast Online):** High learning rate, ultra-sparse **pattern-separated** representations (Dentate Gyrus -> CA3 attractor) that store single episodes in one shot without touching old knowledge.
2. **Neocortex (Slow Offline):** Low learning rate, dense overlapping representations that extract deep, generalizable statistical laws across vast experience.
3. **Sleep Consolidation:** During slow-wave sleep (sharp-wave ripples), the hippocampus replays compressed episodes interleaved with existing knowledge, gradually transferring facts into permanent neocortical structure.

*(Classic deep-learning bridges: **Deep Generative Replay**, Shin et al. 2017; **Brain-Inspired Replay (BI-R)** replaying internal latent representations, van de Ven et al. *Nature Comms* 2020; **CLS-ER** pairing a fast plastic EMA model and slow stable EMA model, Arani et al. ICLR 2022.)*

---

## 2. Modern CLS in Frontier LLMs (2024–2026)

Instead of trying to replace backpropagation inside every layer, 2024–2026 breakthroughs **wrap a fast episodic hippocampus + offline sleep cycle around a slow pretrained LLM ("neocortex")**:

### A. Larimar (IBM Research, *ICML 2024*)
- Pairs a frozen pretrained LLM ("neocortex") with a hierarchical, one-shot writable **episodic memory controller** ("hippocampus").
- Enables instant knowledge editing, multi-fact updates, and **selective forgetting** with zero gradient fine-tuning and ~4x–10x faster adaptation than gradient editors.

### B. HippoRAG & HippoRAG 2 (Gutierrez, Su et al., *NeurIPS 2024* & 2025)
- Implements **hippocampal indexing theory** via a schema-less Knowledge Graph + **Personalized PageRank** for single-step multi-hop associative retrieval.
- **HippoRAG 2 (2025)** adds deeper passage-level nodes and online extraction, heavily outperforming standard dense-vector RAG on multi-hop continual memory tasks without modifying base LLM weights.

### C. "Language Models Need Sleep" (Google Research — Behrouz, Mirrokni et al., 2025–2026)
Directly splits an LLM's life into two biological phases (closely connected to [Titans and Nested Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md)):
1. **Wake Phase:** Absorbs user interactions and long contexts into fragile fast episodic traces / working memory.
2. **Offline Sleep Phase:** Runs (a) **Knowledge Seeding**—distilling wake episodes into newly allocated parameter blocks (low-rank adapters / expert slots) while freezing core weights to block forgetting, and (b) **Dreaming**—an RL self-improvement loop generating synthetic curricula to rehearse new facts and strengthen reasoning offline.

### D. Sparse-Adapter & Trisynaptic Circuit Models (2024–2026)
- **HiCL (Kapoor et al., `arXiv:2508.16651`, 2025):** Explicitly instantiates the hippocampal trisynaptic loop (grid-cell layer -> Dentate Gyrus sparse pattern separation -> CA3 autoassociative memory) with prioritized replay consolidation.
- **Modern Hopfield + VAE CLS (Jun et al., *CogSci 2025*):** Exponential-capacity Modern Hopfield network (hippocampal separation) paired with a VAE (neocortical generative completion).
- **C-HORSE (2024–2025):** Showed that meta-learning plasticity and sparsity under stability-plasticity pressure causes a brain-like two-speed hierarchy (sparse/fast upper modules + dense/slow lower modules) to **emerge spontaneously**.
- **Cross-links to other pillars:** Notice that **[Sparse Memory Finetuning (SMFT)](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md)** (isolating updates to TF-IDF-selected sparse memory slots), **[TRC²](../01-neocortex-and-cortical-columns/dendritic-and-columnar-deep-nets.md)** (cortical columns + hippocampal surprise-gated replay), and **[Fly-CL / FlyPrompt](hebbian-stdp-and-three-factor.md)** all embody the exact same CLS philosophy!

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations |
| :--- | :--- |
| - **Directly resolves the user's core dilemma:** Keeps massive offline world knowledge (pretrained LLM) *and* adds fast online learning without catastrophic forgetting.<br>- **Highest real-world impact in 2026:** Works with existing PyTorch/Transformer models today.<br>- **Maps cleanly to Brain-AI integration:** Offline semantic backbone + fast co-adaptive bridge + periodic consolidation. | - **System complexity:** Requires orchestrating two memory speeds, novelty/surprise triggers, and replay/consolidation schedules.<br>- **Non-parametric vs. parametric gap:** Graph/episodic memory (HippoRAG) retrieves facts well, but truly *internalizing* new reasoning skills still requires parametric sleep consolidation.<br>- **Sleep interference risk:** Poorly balanced replay/dreaming can still cause subtle distribution drift over many cycles. |

---

## Connected Notes

- **Area Map:** [MOC — Local and Biological Learning](MOC-local-learning.md)
- **Fast-Weight & Multi-Clock Continual LLMs:** [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md) | [Sparse and Looped Architectures](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md)
- **Cortical + Hippocampal Columns (TRC²):** [Dendritic and Columnar Deep Nets](../01-neocortex-and-cortical-columns/dendritic-and-columnar-deep-nets.md)
- **Why Biological BCIs Need Two-Speed Adaptation:** [Brain-AI Alignment and Hooks](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md)
- **Building a Mini CLS Experiment in `ai-playground`:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md) | [Roadmap to Brain Integration](../05-experiments-and-roadmap/roadmap-to-brain-integration.md)
