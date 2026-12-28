---
title: "Brain-Like AI & Brain-Integration Research Vault (INDEX)"
tags: [index, moc, neuroai, cortical-columns, local-learning, bci, world-models]
aliases: ["Research Index", "Vault Home", "Brain-Like AI Map"]
pillar: root
status: active
updated: 2026-12-28
---

# Brain-Like AI, Cortical Algorithms & Brain Integration — Research Vault

> [!TIP] How to Use This Vault (Obsidian & GitHub Ready)
> Open the `research/` folder directly as an **Obsidian vault** to explore its interactive Graph View, backlinks, and tags—or browse it directly on GitHub. Every note begins with a **Plain-English Intuition** box (zero unexplained jargon), followed by verified mechanisms, 2024–2026 empirical benchmarks, honest **Pros & Cons**, and cross-links to related concepts. If you hit an unfamiliar term, jump to the [Plain-English Glossary](GLOSSARY.md).

---

## Our Core Research Question

Modern Large Language Models (LLMs) already possess extraordinary offline world knowledge, yet they are structurally unlike biological brains: they freeze their weights after training, rely on global backpropagation, fire every dense layer on every token, and optimize narrow next-token prediction.

This research vault investigates **three connected questions** guiding our experiments in `ai-playground`:
1. **Is there a general cortical algorithm?** Can neocortex-inspired structures (cortical columns, active dendrites, sparse coding, local learning) actually learn general representations—and where do they succeed or fail compared to Transformers?
2. **How do we combine offline knowledge with live online learning?** Can we build—or convert pretrained LLMs into—models that keep rich world knowledge while adapting continuously without catastrophic forgetting?
3. **How do we ultimately connect AI models to living brains?** Which brain foundation models exist today (2024–2026), and where exactly do you "hook" an artificial network into biological cortex?

---

## Knowledge Graph Overview

```mermaid
flowchart TD
    IDX["INDEX (Vault Home)"] --> P1["01. Neocortex & Cortical Columns"]
    IDX --> P2["02. Local & Biological Learning"]
    IDX --> P3["03. Brain-Like & Online LLMs"]
    IDX --> P4["04. Brain Foundation Models & BCI"]
    IDX --> P5["05. Experiments & Roadmap"]

    P1 -- "dendritic burst & predictive routing" --> P2
    P1 -- "columnar routing & recurrence" --> P3
    P2 -- "CLS sleep replay & local plasticity" --> P3
    P3 -- "middle-layer semantics & JEPA" --> P4
    P2 -- "co-adaptation & free energy" --> P4
    P1 --> P5
    P2 --> P5
    P3 --> P5
    P4 --> P5
```

---

## The Five Pillars (Maps of Content)

### Pillar 01 — [Neocortex and Cortical Columns](01-neocortex-and-cortical-columns/MOC-neocortex.md)
*How the mammalian cortex is wired, whether a single "universal cortical algorithm" really exists, and how cortical columns and active dendrites are translated into software.*
- [Universal Cortical Algorithm & Canonical Microcircuit](01-neocortex-and-cortical-columns/universal-cortical-algorithm.md) — Mountcastle's hypothesis, L1–L6 wiring, Larkum's BAC firing, Bastos predictive routing, and the modern BICCN "themes and variations" verdict.
- [HTM and Active Dendrites](01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) — Jeff Hawkins (*On Intelligence*), Sparse Distributed Representations (SDRs), Spatial Pooler, Temporal Memory, bursting, and honest empirical limits.
- [Thousand Brains Theory (1.0 & 2.0) and Monty](01-neocortex-and-cortical-columns/thousand-brains-and-monty.md) — Reference frames, cortical grid cells, heterarchies (TBT 2.0), Cortical Messaging Protocol (CMP), and `tbp.monty` robotics benchmarks.
- [Dendritic and Columnar Deep Networks](01-neocortex-and-cortical-columns/dendritic-and-columnar-deep-nets.md) — Bringing active dendrites and cortical columns into PyTorch: Iyer/Grewal continual learning, Chavlis & Poirazi dANNs (*Nature Comms* 2025), `neuroSush`, GLOM, and TRC² (2026).

### Pillar 02 — [Local and Biological Learning](02-local-and-biological-learning/MOC-local-learning.md)
*How biological networks learn without global backpropagation—what actually scales in 2026 and what hits hard walls.*
- [Predictive Coding and the Free Energy Principle](02-local-and-biological-learning/predictive-coding-and-free-energy.md) — Rao & Ballard, Friston, DishBrain / Cortical Labs CL1, Prospective Configuration, iPC, 128-layer uPC (NeurIPS 2025), and Meta-PCN (ICLR 2026).
- [Hebbian, STDP, Three-Factor Rules, and Fly Circuits](02-local-and-biological-learning/hebbian-stdp-and-three-factor.md) — Why raw STDP stalls, e-prop / OTTT / OSTL ($O(1)$ online memory), Burstprop / BurstCCN, SoftHebb, and FlyPrompt / Fly-CL (ICLR 2026).
- [Backpropagation Alternatives (Honest Reality Check)](02-local-and-biological-learning/backprop-alternatives.md) — Equilibrium Propagation (hEP), Forward-Forward, PEPITA, Feedback Alignment / DFA, and Zeroth-Order (MeZO / LoZO).
- [Complementary Learning Systems (Hippocampus + Neocortex)](02-local-and-biological-learning/complementary-learning-systems.md) — Fast online episodic memory + slow offline consolidation + "sleep replay" (Larimar, HippoRAG 2, Google Sleep LLMs, HiCL).
- [Surprise, Neuromodulation, and the Noisy-TV Problem](02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md) — ACh vs. NA uncertainty, why naive surprise/band-pass/LP gates fail on noise and lies, entropy-corrected `LP_info`, MIRAS-Yaad Huber loss, and homeostasis (CBP/UPGD).

### Pillar 03 — [Brain-Like and Online LLMs](03-brain-like-and-online-llms/MOC-brain-like-llms.md)
*Bridging offline pretrained world knowledge with spiking sparsity, online test-time plasticity, latent world models, and variable thinking depth.*
- [Pretrained LLM Conversion and SpikingBrain](03-brain-like-and-online-llms/llm-conversion-and-spikingbrain.md) — Extracting knowledge from Qwen/Llama into brain-like/linear models: SpikingBrain 1.0 & 2.0, SpikeLLM, LoLCATs (40M tokens!), MOHAWK, and MambaInLlama.
- [The Dragon Hatchling (BDH)](03-brain-like-and-online-llms/dragon-hatchling-bdh.md) — Scale-free sparse neuron graphs (~5% active), monosemanticity, and local Hebbian working memory (and why slow weights are still offline backprop).
- [Online and Test-Time Learning LLMs](03-brain-like-and-online-llms/online-and-test-time-learning.md) — Titans, Nested Learning / Hope, TTT / TTT-E2E / In-Place TTT (ICLR 2026 Oral), SEAL, and Gated DeltaNet / RWKV-7.
- [JEPA and World Models](03-brain-like-and-online-llms/jepa-and-world-models.md) — Yann LeCun & AMI Labs (2026), V-JEPA 2 / 2.1, VL-JEPA, LLM-JEPA, LeJEPA (SIGReg), the "JEPA Paradox" in text, and the autoregressive vs. latent world-model debate.
- [Sparse Memory and Looped / Recurrent-Depth Architectures](03-brain-like-and-online-llms/sparse-and-looped-architectures.md) — Meta Sparse Memory Layers + SMFT (11% vs. 89% forgetting!), Huginn-3.5B, Retrofitted Recurrence, and Mixture-of-Recursions (MoR).
- [Middle-Layer Grafting, Latent Thinking, and Collapse Guards](03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md) — *Layers as Painters* Prelude/Canvas/Coda split, zero-init saddle avoidance, Alavi 4-mode collapse guards, AlphaEdit null-space projection, and Silent Rank Collapse tracking.

### Pillar 04 — [Brain Foundation Models and Brain-Computer Interfaces](04-brain-foundation-models-and-bci/MOC-brain-models-and-bci.md)
*The hardware and foundation-model ecosystem bridging real human brains with artificial neural networks.*
- [Meta FAIR Brain Foundation Models](04-brain-foundation-models-and-bci/meta-brain-models.md) — Universal Brain Model (UBM, Dec 2026, 113k hours, 5 devices), TRIBE v2 (May 2026), Brain2Qwerty v2, Brain Perception Decoder, and wrist sEMG.
- [Non-Invasive Brain Foundation Models](04-brain-foundation-models-and-bci/noninvasive-brain-foundation-models.md) — LaBraM, BrainLM, CBraMod, EEGPT, BIOT, MindEye2, Brain-JEPA, PopT, and NeuroSTORM.
- [Invasive BCIs and Spike-Level Foundation Models](04-brain-foundation-models-and-bci/invasive-bci-and-spike-models.md) — BrainGate/UC Davis (97.5% speech, 10 ms live voice), UCSF, Stanford inner speech + mental password, Neuralink, Synchron, POYO+, and NDT3.
- [Brain-AI Alignment, Co-Adaptation, and Hook-In Architecture](04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md) — Middle-layer semantic alignment, neural manifolds, biological bottlenecks, bidirectional sensory write-back, and co-adaptive decoders (ErrPs, AI copilots).

### Pillar 05 — [Experiments and Roadmap for `ai-playground`](05-experiments-and-roadmap/MOC-experiments.md)
*Turning this literature into concrete, falsifiable PyTorch experiments on consumer GPUs (8–12 GB VRAM).*
- [Testing Cortical Generality in `ai-playground`](05-experiments-and-roadmap/testing-cortical-generality.md) — Concrete, fair experiments to test whether cortical-column and local-learning algorithms actually work.
- [Metrics Beyond Next-Token Loss](05-experiments-and-roadmap/metrics-beyond-next-token-loss.md) — Why raw cross-entropy is too narrow, and how to measure online adaptation, forgetting resistance, surprise calibration, and co-adaptation.
- [Roadmap to Brain Integration](05-experiments-and-roadmap/roadmap-to-brain-integration.md) — Practical phased path from cortical primitives and two-learner toy simulators to hooking into public brain foundation models (UBM, TRIBE v2, FALCON, MOABB, sEMG).
- [Red-Team Audit Checklist & Falsifiable Evaluation Protocol](05-experiments-and-roadmap/red-team-audit-checklist.md) — Defeating `TTT-Off`, `RDumb`, Pause-Token placebos, white-noise fake LP, and norm-cheats via our 4-Suite harness (`eval_brain.py`) and preregistered thresholds.
- [Jumpstarted Predictive-Plastic Brain Blueprint (`PlasticGPT`)](05-experiments-and-roadmap/jumpstarted-plastic-brain-blueprint.md) — Concrete modular architecture and step-by-step GPU experiment roadmap bolting Pieces 1, 2, and 3 onto our pretrained 51M GPT.
- [7-Day Autonomous Frontier Research Agenda (RTX 3060)](05-experiments-and-roadmap/server-week-frontier-agenda.md) — 4-track weekly autonomous research playbook for `aip-main` (Attention/Slot memory, 1B–1.5B scale-up, from-scratch brain-like 51M pretraining, and Wake-Sleep CLS marathon).

---

## Suggested Reading Path (If You Are Starting Fresh)

1. Skim the [Plain-English Glossary](GLOSSARY.md) whenever a term feels unfamiliar.
2. Read [Universal Cortical Algorithm](01-neocortex-and-cortical-columns/universal-cortical-algorithm.md) -> [HTM and Active Dendrites](01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) to understand the *On Intelligence* cortical column vision and its real limits.
3. Read [Online and Test-Time Learning](03-brain-like-and-online-llms/online-and-test-time-learning.md) + [Pretrained LLM Conversion and SpikingBrain](03-brain-like-and-online-llms/llm-conversion-and-spikingbrain.md) to see how modern LLMs gain online plasticity or convert into brain-like structures.
4. Read [Meta FAIR Brain Foundation Models](04-brain-foundation-models-and-bci/meta-brain-models.md) -> [Brain-AI Alignment and Hook-In Architecture](04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md) to see how AI actually hooks into human brains today.
5. Open [Testing Cortical Generality](05-experiments-and-roadmap/testing-cortical-generality.md) and [Roadmap to Brain Integration](05-experiments-and-roadmap/roadmap-to-brain-integration.md) to pick our next `ai-playground` experiment!
