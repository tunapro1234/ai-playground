---
title: "Roadmap to Brain Integration (From Toy Cortical Nets to Real Neural Data)"
tags: [roadmap, bci, integration, ubm, tribe-v2, falcon, moabb, semg, ai-playground]
aliases: ["Brain Integration Roadmap", "Solo BCI Roadmap"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-27
---

# Roadmap to Brain Integration (Solo-Researcher Path)

> [!TIP] Plain-English Intuition
> Connecting AI models to living brains sounds like a billion-dollar hospital project, **but in 2026 almost every software building block is open-source and fits on an 8–12 GB consumer GPU**. By walking through four clean phases—from transparent cortical modules in `ai-playground`, to a two-learner co-adaptive toy simulator, to real public human brain recordings and Meta's open-source brain foundation models—you can build real intuition and working code step by step.

---

## The Four-Phase Progression

```mermaid
flowchart TB
    P1["Phase 1: Transparent Baselines & Cortical Primitives (Now)"] --> P2["Phase 2: Offline World Knowledge + Online Plasticity (Weeks 2–4)"]
    P2 --> P3["Phase 3: Two-Learner Co-Adaptive Toy BCI Simulator (Weeks 5–6)"]
    P3 --> P4["Phase 4: Real Human Neural Data & Brain Foundation Models (Month 2+)"]
```

### Phase 1 — Transparent Baselines & Cortical Primitives *(Current Stage)*
- **What we already have:** Clean `ai-playground` repo with verified `nanoGPT` (`v0.1-nanogpt-baseline`, `val 1.4619`), 51M `wikitext103` baseline (`--resume`, rich diagnostics), and `fineweb_edu` baseline running on consumer GPUs (RTX 3070 8 GB / RTX 3060 12 GB).
- **Next concrete steps:**
  1. Implement one explicit **cortical-column / local-learning primitive** ([HTM Temporal Memory](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) or [Active Dendrites + $k$-WTA](../01-neocortex-and-cortical-columns/dendritic-and-columnar-deep-nets.md)) and run [Experiment 1 / Experiment 2](testing-cortical-generality.md).
  2. Add our [Beyond Next-Token Loss](metrics-beyond-next-token-loss.md) suite (online adaptation curve, regime-shift surprise, continual forgetting retention).

### Phase 2 — Bridging Offline Knowledge + Online Plasticity *(Consumer GPU High-Leverage Stack)*
The literature across Pillars 01–03 converges on one highest-leverage architecture for **8–12 GB VRAM** (avoiding trillion-token pretraining from scratch):
1. Start from a compact pretrained Transformer (our own 51M–150M FineWeb checkpoint or a 1B–3B open model) to keep rich offline semantic structure.
2. Add **fast online working memory**: [Gated DeltaNet](../03-brain-like-and-online-llms/online-and-test-time-learning.md) (or [LoLCATs](../03-brain-like-and-online-llms/llm-conversion-and-spikingbrain.md) linearization in ~40M tokens) + [In-Place TTT](../03-brain-like-and-online-llms/online-and-test-time-learning.md) on `W_down`.
3. Add **low-forgetting continual memory**: either a compact [Product-Key Sparse Memory Layer + TF-IDF SMFT](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md) or a [Fly-CL sparse associative head](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md) implementing [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md).

### Phase 3 — Two-Learner Co-Adaptive Toy Simulator *(Closed-Loop Bridge Practice)*
Before touching noisy human EEG/spike recordings, master closed-loop **co-adaptation** in a completely controllable sandbox:
- Pair a live, locally learning **simulated mini-brain** (sparse cortical/spiking net with [3-factor `e-prop`](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md) or [predictive coding](../02-local-and-biological-learning/predictive-coding-and-free-energy.md)) with a **drifting noisy electrode channel** and an **online digital AI decoder** on a simple cursor/Pong task.
- Test unsupervised drift recalibration (HMM pseudo-labeling, ErrP-like error spikes, and shared-autonomy AI copilots) with live visualization!

### Phase 4 — Real Human Brain Recordings & Foundation Model Hooks *(Solo-Accessible Open Stack)*
Every dataset and model below is publicly available and runnable on a single 8–12 GB GPU (or Colab A100/H100):

| Track | Public Datasets & Benchmarks | Open-Source Models / Toolkits | Concrete First Project |
| :--- | :--- | :--- | :--- |
| **1. Multi-Device Brain FM** | **NeuralBench** (74 tasks), **Brain2Qwerty v1** | **[Meta UBM](../04-brain-foundation-models-and-bci/meta-brain-models.md)** (`facebook/universal-brain-base`, 85M fits 8–12 GB!) | Extract UBM latent embeddings from EEG/MEG and train a tiny middle-layer bridge adapter into a frozen LLM. |
| **2. *In-Silico* Brain Alignment** | **Natural Scenes Dataset (7T fMRI)**, **Courtois NeuroMod** | **[TRIBE v2](../04-brain-foundation-models-and-bci/meta-brain-models.md)** (`facebook/tribev2`), **[Brain-JEPA](../04-brain-foundation-models-and-bci/noninvasive-brain-foundation-models.md)** | Measure whether our brain-like models ([BDH](../03-brain-like-and-online-llms/dragon-hatchling-bdh.md), DeltaNet, LLM-JEPA) achieve higher middle-layer cortical alignment than vanilla GPT! |
| **3. Multi-Day Spike Drift** | **FALCON Benchmark** (`snel-repo/falcon-challenge`, NeurIPS 2024) | **[POYO+ / `torch_brain`](../04-brain-foundation-models-and-bci/invasive-bci-and-spike-models.md)**, **[NDT3](../04-brain-foundation-models-and-bci/invasive-bci-and-spike-models.md)** | Benchmark our online adaptation algorithms (Fly-CL, In-Place TTT, HMM recalibration) directly against multi-day human/monkey neural drift! |
| **4. Non-Invasive Scalp EEG** | **MOABB** (`NeuroTechX/moabb`: motor imagery, P300, ErrP) | **[EEGPT](../04-brain-foundation-models-and-bci/noninvasive-brain-foundation-models.md)**, **BIOT**, `Braindecode` | Build a simulated closed-loop ErrP self-correcting decoder + AI copilot prototype. |
| **5. High-Bandwidth Wearable (sEMG)** | **Meta CTRL-labs *Nature* 2025** (`emg2qwerty`, `emg2pose`) | `facebookresearch/generic-neuromotor-interface` | Experiment with real-time, non-invasive neuromotor-to-LLM typing/intent decoding (~100x cleaner than scalp EEG). |

---

## Honest Safety & Reality Guardrails

As we move toward Phase 4, keep four lessons from [Brain-AI Alignment and Hooks](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md) front and center:
1. **Middle-layer hook-in:** Always bridge neural manifolds to **middle semantic layers**, not raw inputs or final word logits.
2. **Prevent LLM override:** Strong language priors raise benchmark scores *but* can overwrite noisy user intent with fluent hallucinations—always track abstention/uncertainty.
3. **Expect drift:** Never evaluate a neural decoder only on same-day shuffled splits; always test cross-day / cross-session drift.
4. **Hardware literacy:** Understand signal processing (filtering, artifacts, skull attenuation) alongside ML—no foundation model can invent information physically destroyed by noise.

---

## Connected Notes

- **Area Map:** [MOC — Experiments and Roadmap](MOC-experiments.md)
- **What to Test First:** [Testing Cortical Generality](testing-cortical-generality.md) | [Metrics Beyond Next-Token Loss](metrics-beyond-next-token-loss.md)
- **Brain Foundation Model Details:** [Meta FAIR Brain Models](../04-brain-foundation-models-and-bci/meta-brain-models.md) | [Non-Invasive Brain Models](../04-brain-foundation-models-and-bci/noninvasive-brain-foundation-models.md) | [Invasive BCIs and Spike Models](../04-brain-foundation-models-and-bci/invasive-bci-and-spike-models.md) | [Brain-AI Alignment and Hooks](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md)
