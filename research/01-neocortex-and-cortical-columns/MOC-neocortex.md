---
title: "MOC — Neocortex and Cortical Columns"
tags: [moc, neocortex, cortical-columns, htm, thousand-brains, dendrites]
aliases: ["Neocortex MOC", "Cortical Columns MOC"]
pillar: 01-neocortex-and-cortical-columns
status: active
updated: 2026-12-27
---

# Map of Content: Neocortex & Cortical Columns

> [!TIP] Plain-English Intuition
> Look at the thin, wrinkled outer sheet of the human brain—the **neocortex**—under a microscope, and the same 6-layer vertical wiring pattern repeats almost everywhere, whether the region handles sight, sound, touch, or language. This pillar explores the bold idea that evolution discovered **one general cortical algorithm**, tracks Jeff Hawkins' concrete software attempts (*HTM* and *Thousand Brains / Monty*), and examines how cortical columns and active dendrites are being fused with modern PyTorch networks.

---

## Notes in This Pillar

1. **[Universal Cortical Algorithm & Canonical Microcircuit](universal-cortical-algorithm.md)**
   - Vernon Mountcastle's hypothesis, Layers L1–L6, Douglas & Martin's canonical circuit, Larkum's dendritic coincidence firing (BAC), Bastos predictive routing, and the modern BICCN single-cell verdict (*"themes and variations"*).
2. **[HTM and Active Dendrites](htm-and-active-dendrites.md)**
   - Jeff Hawkins' *On Intelligence* translated into exact math: 2% Sparse Distributed Representations (SDRs), Spatial Pooler, Temporal Memory minicolumns, unexpected-input bursting, Hebbian permanence, and an honest audit of where HTM works vs. stalls.
3. **[Thousand Brains Theory (1.0 & 2.0) and Monty](thousand-brains-and-monty.md)**
   - Moving beyond rigid hierarchies: cortical grid-cell reference frames, lateral column voting, TBT 2.0 heterarchies (`arXiv:2507.05888`), Cortical Messaging Protocol (CMP), and `tbp.monty`'s 77-object YCB benchmarks.
4. **[Dendritic and Columnar Deep Networks](dendritic-and-columnar-deep-nets.md)**
   - Bringing biology onto GPUs: Active Dendrites for 100-task continual learning (Numenta), Chavlis & Poirazi's parameter-efficient Dendritic ANNs (*Nature Comms* 2025), `neuroSush`, Hinton's GLOM, and **TRC²** (Thalamically Routed Cortical Columns for LLMs, Feb 2026).

---

## Cross-Cutting Comparison: Four Ways to Build Cortical Models

| Family | Core Building Block | Learning Rule | Proven Strengths | Honest Weaknesses | GPU Readiness |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Biophysical Microcircuit** | L1–L6 layers, apical/basal BAC firing, PV/SST/VIP interneurons | Biological STDP, $\text{Ca}^{2+}$-plateau rules, neuromodulation | Explains real primate/rodent physiology & attention routing | Descriptive; no single unified ML equation | Low (biophysical sims) |
| **[HTM](htm-and-active-dendrites.md)** | 2% binary SDRs, minicolumns, distal NMDA segments | Local unsupervised Hebbian permanence | Streaming anomaly detection (NAB ~70.1), instant online drift adaptation | Fails at >2 layers, NLP/semantics, vision; hand-crafted encoders | Low (irregular sparse graphs) |
| **[Monty / TBT 2.0](thousand-brains-and-monty.md)** | Sensorimotor Learning Modules, 3D reference frames, CMP voting | Online graph-based feature-pose binding | 77-object YCB: **98.6%** accuracy, **93.0%** novel 3D rotations, few-shot continual learning | Static datasets, noisy real sensors, deformable objects, no language yet | Low–Medium (graph search) |
| **[Dendritic / Columnar Deep Nets](dendritic-and-columnar-deep-nets.md)** | Multiplicative dendritic gates, sparse branches, thalamocortical columns (TRC²) | Backprop + $k$-WTA sparsity + surprise-gated replay | 100-task Permuted MNIST (**91.6%**), parameter-efficient dANNs, continual LLM streams (TRC²) | Most dANNs still small-scale; unstructured sparsity slows Tensor Cores | Medium–High (PyTorch native) |

---

## Connected Notes

- **Vault Home:** [INDEX](../INDEX.md) | [Plain-English Glossary](../GLOSSARY.md)
- **How Cortical Columns Could Learn Locally:** [Predictive Coding & Free Energy](../02-local-and-biological-learning/predictive-coding-and-free-energy.md) | [Hebbian, STDP & Three-Factor Rules](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md)
- **Cortical Ideas Scaling Inside LLMs:** [The Dragon Hatchling (BDH)](../03-brain-like-and-online-llms/dragon-hatchling-bdh.md) | [Sparse and Looped Architectures](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md)
- **How to Test Generality Ourselves:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md)
