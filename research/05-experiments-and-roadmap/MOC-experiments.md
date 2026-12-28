---
title: "MOC — Experiments and Integration Roadmap for ai-playground"
tags: [moc, experiments, benchmarks, roadmap, ai-playground, cortical-generality]
aliases: ["Experiments MOC", "Roadmap MOC"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-28
---

# Map of Content: Experiments & Integration Roadmap

> [!TIP] Plain-English Intuition
> Reading papers only gets you halfway—you truly understand a brain-like algorithm when you **implement its explicit math yourself and watch where it beats or loses to a standard GPT**. This pillar translates Pillars 01–04 into concrete, fair, consumer-GPU experiments we can run directly inside `ai-playground`.

---

## Notes in This Pillar

1. **[Testing Cortical Generality in `ai-playground`](testing-cortical-generality.md)**
   - A 4-tier experimental testbed designed to answer our central question honestly: *"Does a general cortical-column / local-learning algorithm really work—and on which exact capabilities does it beat or trail a standard GPT?"*
2. **[Metrics Beyond Next-Token Loss](metrics-beyond-next-token-loss.md)**
   - Why raw cross-entropy on a static dataset hides the real strengths of brain-like networks, and 6 concrete metrics to log alongside `bpb`/`ppl`: **online adaptation slope**, **forgetting retention ratio**, **regime-shift recovery**, **surprise calibration**, **effective data multiplier**, and **co-adaptation convergence**.
3. **[Roadmap to Brain Integration](roadmap-to-brain-integration.md)**
   - A realistic, phased solo-researcher path from our current 51M GPT baselines on consumer GPUs (RTX 3070 8 GB / RTX 3060 12 GB) -> cortical & online modules -> two-learner co-adaptive toy simulator -> real open-source brain datasets & foundation models (**Meta UBM**, **TRIBE v2**, **FALCON**, **MOABB**, **Meta sEMG**).
4. **[Red-Team Audit Checklist & Falsifiable Evaluation Protocol](red-team-audit-checklist.md)**
   - Hard empirical anti-illusion controls (`TTT-Off`, `RDumb`, Equal-Update Flat Control, Swapped-Document & Binding Margin tests, norm-preserving corruption probes) and preregistered `PASS / PARTIAL / FAIL` thresholds.
5. **[Jumpstarted Predictive-Plastic Brain Blueprint (`PlasticGPT`)](jumpstarted-plastic-brain-blueprint.md)**
   - Exact modular architecture, piece-by-piece GPU implementation sequence, and live empirical verdict ledger built atop our pretrained 51M WikiText-103 `GPT`.
6. **[Fast-Track Frontier Research Queue (RTX 3060 — `aip-main`)](server-week-frontier-agenda.md)**
   - Priority-ordered, maximum-velocity frontier queue: zero-pretraining Attention/Slot episodic memory (20–30 min) -> **1B–1.5B pretrained LLM scale-up** (1–2 hrs) -> fast micro-screened from-scratch brain-like models (`Looped`, `DeltaNet`, `LLM-JEPA`, `TopK`) -> **Wake-Sleep CLS & homeostasis stress test**.

---

## How Everything in `ai-playground` Connects

```mermaid
flowchart LR
    B["Current Baselines (nanoGPT shakespeare_char + 51M WikiText/FineWeb)"] --> E1["Track 1: Pure Cortical Primitives (HTM Column / Predictive Coding)"]
    B --> E2["Track 2: Hybrid Online LLMs (DeltaNet / In-Place TTT / Sparse Memory + SMFT / BDH)"]
    E1 --> E3["Track 3: Two-Learner Toy Sim (Mini Cortical Net + Drifting Electrode + AI Decoder)"]
    E2 --> E3
    E3 --> E4["Track 4: Real Brain Data Hooks (Meta UBM / TRIBE v2 / FALCON / sEMG)"]
```

---

## Connected Notes

- **Vault Home:** [INDEX](../INDEX.md) | [Plain-English Glossary](../GLOSSARY.md)
- **Research Pillars:** [01 Neocortex](../01-neocortex-and-cortical-columns/MOC-neocortex.md) | [02 Local Learning](../02-local-and-biological-learning/MOC-local-learning.md) | [03 Brain-Like LLMs](../03-brain-like-and-online-llms/MOC-brain-like-llms.md) | [04 Brain Models & BCI](../04-brain-foundation-models-and-bci/MOC-brain-models-and-bci.md)
