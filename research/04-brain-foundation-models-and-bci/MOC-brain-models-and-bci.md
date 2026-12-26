---
title: "MOC — Brain Foundation Models and Brain-Computer Interfaces"
tags: [moc, bci, brain-foundation-models, neuroai, integration]
aliases: ["Brain Foundation Models MOC", "BCI MOC"]
pillar: 04-brain-foundation-models-and-bci
status: active
updated: 2026-12-27
---

# Map of Content: Brain Foundation Models & Brain-Computer Interfaces

> [!TIP] Plain-English Intuition
> Until recently, every brain-reading study built a tiny, custom model for one lab, one helmet, and one person. Between 2024 and 2026, neuroscience adopted the **foundation model** playbook: pretraining large neural networks on tens of thousands of hours of brain recordings so a single model can translate brain signals across people, devices, and tasks—and act as the bridge that hooks biological brains into modern AI models.

## Why This Pillar Matters for Our Ultimate Goal

Our long-term question is not just *"can we build a smarter AI?"*—it is **how to connect artificial models (whether pretrained LLMs or neocortex-inspired systems) directly to living brains**. This pillar maps the real state of the art:

1. **[Meta FAIR Brain Foundation Models](meta-brain-models.md)** — Universal Brain Model (UBM, Dec 2026), TRIBE v2 (May 2026), Brain2Qwerty v1/v2, Brain Perception Decoder, and Meta's wrist sEMG neuromotor interface.
2. **[Non-Invasive Brain Foundation Models](noninvasive-brain-foundation-models.md)** — Scalp EEG, MEG, and fMRI foundation models: LaBraM, BrainLM, CBraMod, EEGPT, BIOT, Brain-JEPA, PopT, MindEye2, and NeuroSTORM—what works vs. the physical blur of the skull.
3. **[Invasive BCIs and Spike-Level Foundation Models](invasive-bci-and-spike-models.md)** — Surgical implants (UC Davis / BrainGate, UCSF streaming voice, Stanford inner speech, Neuralink, Synchron) and cross-session spike foundation models (POYO/POYO+, NDT2/NDT3).
4. **[Brain-AI Alignment, Co-Adaptation, and Hook-In Architecture](brain-ai-alignment-and-hooks.md)** — *Where* to connect AI to the brain (the middle-layer representational bridge and biological bottlenecks), closed-loop bidirectional feedback, co-adaptation, and Error-Related Potentials (ErrPs).

---

## Big-Picture Comparison: Recording Modalities

| Modality | Placement | Signal Clarity | Speed (Latency) | Practical Use Today | Key Foundation Models |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Scalp EEG** | Outside skull (cap) | Low (skull smears signal) | Fast (~ms) | Sleep, seizures, coarse commands, ErrP | [UBM](meta-brain-models.md), [LaBraM / EEGPT / CBraMod](noninvasive-brain-foundation-models.md) |
| **MEG** | Shielded room helmet | Medium-High (clean through skull) | Fast (~ms) | Continuous typing/speech decoding in lab | [UBM](meta-brain-models.md), [Brain2Qwerty v2](meta-brain-models.md) |
| **fMRI** | Hospital MRI magnet | High spatial (~mm) | Slow (~5 s blood lag) | Visual/semantic encoding & decoding | [TRIBE v2](meta-brain-models.md), [Brain-JEPA / MindEye2 / NeuroSTORM](noninvasive-brain-foundation-models.md) |
| **iEEG / ECoG** | On brain surface (surgical) | High | Fast (~10–80 ms) | Streaming speech synthesis, clinical mapping | [UBM](meta-brain-models.md), [PopT](noninvasive-brain-foundation-models.md), [UCSF Speech](invasive-bci-and-spike-models.md) |
| **Intracortical Spikes** | Inside cortex (micro-needles/threads) | Very High (single neurons) | Very Fast (~10 ms) | 97.5% speech, real-time voice, fast cursor | [POYO+ / NDT3](invasive-bci-and-spike-models.md), [BrainGate / Neuralink](invasive-bci-and-spike-models.md) |
| **Wrist Surface-EMG** | Forearm wristband (non-invasive) | High (~100x stronger than EEG) | Fast (~ms) | Practical everyday typing & gesture control | [Meta CTRL-labs sEMG](meta-brain-models.md) |

---

## Architecture of a Modern Brain-AI Bridge

```mermaid
flowchart LR
    B["Living Brain / Neural Recording"] --> D["Device Adapter (EEG / MEG / fMRI / Spikes)"]
    D --> FM["Brain Foundation Model (e.g., UBM / POYO+ / NDT3)"]
    FM --> M["Shared Manifold / Middle-Layer Meaning Space"]
    M <--> A["Lightweight Co-Adaptive Bridge (Online Adapter)"]
    A <--> AI["Frozen LLM / World Model / Cortical Model"]
    AI --> O["Output: Speech, Cursor, Robot, or Sensory Write-Back"]
    O -. "Visual / Tactile / Error Feedback" .-> B
```

---

## Connected Notes

- **Vault Home:** [INDEX](../INDEX.md) | [Plain-English Glossary](../GLOSSARY.md)
- **Why Online Adaptation Matters Here:** [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md) | [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md)
- **World Models & Latent Alignment:** [JEPA and World Models](../03-brain-like-and-online-llms/jepa-and-world-models.md)
- **Cortical Foundations:** [Universal Cortical Algorithm](../01-neocortex-and-cortical-columns/universal-cortical-algorithm.md)
- **Practical Next Steps:** [Roadmap to Brain Integration](../05-experiments-and-roadmap/roadmap-to-brain-integration.md)
