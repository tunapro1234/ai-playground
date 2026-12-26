---
title: "Thousand Brains Theory (1.0 & 2.0) and Monty (tbp.monty)"
tags: [thousand-brains, monty, reference-frames, grid-cells, sensorimotor, heterarchy, cmp]
aliases: ["Thousand Brains Theory", "TBT 2.0", "Monty", "tbp.monty"]
pillar: 01-neocortex-and-cortical-columns
status: active
updated: 2026-12-27
---

# Thousand Brains Theory (1.0 & 2.0) & Monty (`tbp.monty`)

> [!TIP] Plain-English Intuition
> After years of trying to stack [HTM](htm-and-active-dendrites.md) into a deep pyramid, Jeff Hawkins realized the brain does **not** just pass simple edges up a ladder to build objects at the top. Instead, **every single cortical column learns complete 3D models of objects by moving sensors over them**—attaching every sensed feature to a 3D coordinate in a **reference frame** (like a tiny internal GPS), and then **voting sideways** with neighboring columns to recognize things almost instantly. **Monty** is the open-source software platform testing this theory on robotics benchmarks.

---

## 1. Theoretical Evolution: TBT 1.0 (2017–2021) -> TBT 2.0 (2025–2026)

### Thousand Brains Theory 1.0
- **Core papers:** Hawkins, Ahmad & Cui (*Frontiers in Neural Circuits*, 2017); Lewis et al. (*Frontiers*, 2019); Hawkins et al. (*Frontiers*, 2019); Hawkins' book *A Thousand Brains* (2021).
- **Three core claims:**
  1. **Every column builds full object models:** Layer 4 receives sensory features; Layer 6 supplies an **object-centric location** updated by movement; Layer 2/3 binds `(feature, location)` pairs into complete object models.
  2. **Cortical grid cells & reference frames:** Grid cells and displacement cells (originally discovered for spatial navigation in entorhinal cortex) exist inside *every* cortical column—providing coordinate maps not only for physical 3D objects, but hypothetically for abstract concepts too.
  3. **Lateral voting:** Thousands of columns observing different parts of an object (e.g., five fingers touching a coffee mug) broadcast their hypotheses sideways via long-range L2/3 connections and rapidly converge on a single consensus identity.

### Thousand Brains Theory 2.0 (2025–2026)
- **Paper:** Hawkins, Leadholm & Clay (2025), *"The Thousand Brains Theory 2.0: An Extension for the Long-Range Connections of the Neocortical Heterarchy"*, `arXiv:2507.05888` (*Neural Computation*).
- **What TBT 2.0 adds over TBT 1.0:**
  1. **Neocortical Heterarchy:** Replaces rigid bottom-up hierarchies with a flexible **heterarchy** where columns dynamically take parent or child roles depending on task context.
  2. **Thalamus as Coordinate Converter:** Proposes cortico-thalamo-cortical loops translate signals between **egocentric** (body/sensor-centered) and **allocentric** (object-centered) reference frames.
  3. **Compositional Objects:** Explains how a column composes a complex object (e.g., a bicycle or a coffee mug with a logo) out of reusable child models placed at relative poses and scales inside a parent reference frame.

---

## 2. Monty (`tbp.monty`) & the Cortical Messaging Protocol (CMP)

- **Papers:** Clay, Leadholm & Hawkins (`arXiv:2412.18354`, 2024); Leadholm, Clay, Hawkins et al. (`arXiv:2507.04494`, 2025, *Neural Computation*).
- **Open-Source Repo:** `github.com/thousandbrainsproject/tbp.monty` (Thousand Brains Project, non-profit).

### Architecture
- **Sensor Modules (SMs):** Active patches ("touch" or "eye" agents) moving over an object, extracting local features (surface normals, curvature, color/HSV).
- **Learning Modules (LMs):** Software cortical columns storing explicit 3D graph/reference-frame object models and running hypothesis testing over `(object_id, 6D_pose)`.
- **Cortical Messaging Protocol (CMP):** One uniform packet format (`location/pose + morphological/sensory features + object hypotheses`) used identically for SM -> LM inputs, lateral LM <-> LM voting, and compositional parent-child messaging.

### Honest Empirical Benchmarks (YCB 77-Object Robotics Benchmark)
Evaluated in simulation (Habitat / MuJoCo) on simultaneous 3D object classification and 6D pose estimation (`arXiv:2507.04494`):

| Test Condition (77 YCB Objects) | Classification Accuracy | Median Rotation Error |
| :--- | :---: | :---: |
| **Clean Baseline** | **98.6%** | **0.0 deg** |
| **Adversarial Sensor Noise** (Gaussian noise on location + features) | **95.1%** | **3.0 deg** |
| **Unseen Random 3D $SO(3)$ Rotations** | **93.0%** | **4.5 deg** |

- **Algorithmic Wins:** Automatic symmetry detection; rapid multi-LM consensus voting; **intertwined unsupervised few-shot & continual learning** (recognized objects refine existing graph models online; novel objects spawn new graphs immediately with virtually zero gradient-induced catastrophic forgetting).
- **Early Real-World Demos:** `MontyMeetsWorld` iOS app streaming live camera patches to a Monty server; handheld ultrasound perception prototype; Raspberry Pi + LEGO hardware prototypes (server-offloaded).

---

## Trade-Offs (Pros & Cons)

| Strengths | Honest Limitations |
| :--- | :--- |
| - **Solves 3D rotation & 6D pose natively:** 93% accuracy on completely unseen arbitrary 3D orientations without massive data augmentation.<br>- **True online continual & few-shot learning:** Adds new objects in seconds without retraining or forgetting old ones.<br>- **Clean modularity:** Unified CMP makes multi-column voting and compositionality easy to inspect. | - **Cannot run on static datasets:** Useless on single-shot ImageNet or static text because it requires active sensorimotor movement.<br>- **Sim-to-real sensor gap:** Strong YCB results rely on clean simulated depth, surface normals, and accurate motor odometry; real noisy RGB/tactile telemetry is much harder.<br>- **Graph-search scaling limits:** Explicit graph hypothesis matching struggles with huge object libraries, cluttered scenes, occlusion, and **deformable/articulated objects**.<br>- **No language or abstract reasoning proof yet:** Despite TBT's theoretical claim that reference frames handle abstract thought, Monty is currently proven only on isolated rigid 3D physical objects. |

---

## Connected Notes

- **Area Map:** [MOC — Neocortex and Cortical Columns](MOC-neocortex.md)
- **Precursor Sequence Algorithm:** [HTM and Active Dendrites](htm-and-active-dendrites.md)
- **Biological Circuitry:** [Universal Cortical Algorithm](universal-cortical-algorithm.md)
- **Deep Learning Cousins (GLOM, Capsules, TRC²):** [Dendritic and Columnar Deep Nets](dendritic-and-columnar-deep-nets.md)
- **World Models Comparison:** [JEPA and World Models](../03-brain-like-and-online-llms/jepa-and-world-models.md)
- **Testing Sensorimotor / Co-Adaptive Ideas:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md)
