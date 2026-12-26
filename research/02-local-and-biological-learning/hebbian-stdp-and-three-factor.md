---
title: "Hebbian Learning, STDP, Three-Factor Rules, and Fly Circuits"
tags: [hebbian, stdp, three-factor, e-prop, burstprop, softhebb, fly-cl, flyprompt, eligibility-trace]
aliases: ["Hebbian Learning", "STDP", "e-prop", "Burstprop", "Fly-CL", "FlyPrompt", "SoftHebb"]
pillar: 02-local-and-biological-learning
status: active
updated: 2026-12-27
---

# Hebbian, STDP, Three-Factor Rules & Fly Circuits

> [!TIP] Plain-English Intuition
> Pure *"neurons that fire together, wire together"* (Hebbian / STDP) is like taking photographs of correlations: it finds patterns, but it has no idea whether an action led to success or failure a second later. Biology solves this with **three-factor learning**: every active synapse leaves a short-lived local chemical "memory tag" (**eligibility trace**), and when a broadcast third signal (dopamine or a top-down burst) arrives, *only the tagged synapses* strengthen or weaken. Remarkably, simple fruit-fly sparse circuits using this exact principle hit **2026 state-of-the-art in continual AI learning**.

---

## 1. Why Pure Two-Factor Hebbian / STDP Fails Alone

- **Hebbian (1949)** ($\Delta w_{ij} \propto x_i y_j$) and **STDP (Bi & Poo, 1998)** (strengthen if pre fires just before post; weaken if post fires first) are purely local unsupervised rules.
- **Three reasons raw STDP cannot train deep sequence/language models alone:**
  1. *No task credit assignment:* Cannot tell task-relevant correlations from irrelevant background noise.
  2. *Tiny time window (~20–50 ms):* Cannot connect an action to an outcome arriving seconds later.
  3. *Collapse without competition:* Needs lateral inhibition ($k$-WTA / Oja normalization) or weights diverge onto the single dominant direction.
- **Best pure unsupervised Hebbian ceiling — SoftHebb (Journe et al., *ICLR 2023*):** Uses Bayesian soft Winner-Take-All Hebbian updates with **zero backprop, zero feedback, zero labels** across 5 conv layers (+ linear readout): **99.4% MNIST**, **80.3% CIFAR-10**, **76.2% STL-10**, **27.3% ImageNet top-1**. Impressive for zero feedback, yet far behind supervised/self-supervised backprop (80%+ ImageNet).

---

## 2. Three-Factor Online Learning: `e-prop` and Its 2022–2026 Successors

A **three-factor rule** (Fremaux & Gerstner, 2016) multiplies a synapse-local **eligibility trace** $e_{ji}(t)$ by a broadcast **third factor** $M_j(t)$ (dopamine reward or top-down learning signal):
$$\Delta w_{ji} \propto \sum_t M_j(t)\, e_{ji}(t)$$

### `e-prop` (Eligibility Propagation — Bellec, Maass et al., *Nature Comms*, 2020)
- **Breakthrough:** Mathematically factorizes exact Backpropagation Through Time (BPTT) for Recurrent Spiking Neural Networks (RSNNs) into a forward-accumulated local eligibility trace $e_{ji}(t)$ times an instantaneous neuron learning signal $L_j(t)$.
- **Constant Temporal Memory:** Replaces BPTT's **$O(T \cdot N)$** sequence-length memory wall with **$O(1)$ in time** ($O(N^2)$ trace state independent of sequence length $T$).
- **Results:** Matched BPTT on TIMIT speech recognition, delayed cue-accumulation, and Atari RL strictly online. Deployed on-chip on **SpiNNaker 2** (2025–2026).

### 2022–2026 Online SNN Successors
- **OTTT (Xiao et al., *NeurIPS 2022*):** Forward-in-time three-factor surrogate-gradient SNN training scaling to CIFAR-10/100, DVS-CIFAR10, and ImageNet-scale conv-SNNs at $O(1)$ temporal memory.
- **OSTL (Bohnstingl et al., IBM Research, 2023–2025):** Separates spatial vs. temporal gradients; exact BPTT equivalence in shallow recurrent layers, strictly online for SNNs, LSTMs, and GRUs.
- **OTPE / OPZO (2024–2026):** Shrink trace storage from $O(N^2)$ to $O(N)$ for edge neuromorphic hardware.
- **Predictive e-prop (Noe et al., 2026):** Combines `e-prop` eligibility traces with local [predictive coding](predictive-coding-and-free-energy.md) errors in RSNNs for self-supervised sequence modeling without offline BPTT unrolling.

---

## 3. Cortical Apical-Dendrite Credit Assignment: Burstprop & BurstCCN

Directly implements the biophysical mechanism of [Layer 5 pyramidal cells](../01-neocortex-and-cortical-columns/universal-cortical-algorithm.md):
- **Burstprop (Payeur, Zenke, Richards, Naud et al., *Nature Neuroscience*, 2021):** Basal dendrites control normal spike **event rate** (carrying feedforward information upward), while apical dendrites control **burst probability** (carrying top-down error feedback downward). Short-term facilitating vs. depressing synapses separate bursts from single spikes—**multiplexing forward inference and backward error through the exact same axon simultaneously**.
- **BurstCCN (Greedy, Costa et al., *NeurIPS 2022*):** Uses dendrite-targeting SST/VIP interneurons to maintain a continuous baseline burst rate, enabling **single-phase** online deep credit assignment.
- **Honest Status (2026):** Matches backprop on 5-layer MNIST (~1.75–1.84% error) and tracks BP on small CIFAR-10 CNNs; full ImageNet and Transformer scaling remain unproven and GPU simulation overhead is high (5x–15x slower).

---

## 4. Fruit-Fly Mushroom Body Circuits: Practical 2026 Continual Learning Winner

In *Drosophila* olfaction, ~50 dense sensory Projection Neurons (PNs) project through a **fixed, sparse random binary expansion (~40x)** onto ~2,000 Kenyon Cells (KCs), undergo **global $k$-WTA lateral inhibition (~5% active)** via the APL neuron, and learn associations purely at the **KC -> MBON** readout synapses gated by dopamine (DANs).

- **Foundations (Dasgupta, Navlakha, Shen):**
  - **FlyHash (*Science*, 2017):** Random sparse expansion + WTA beats classical Locality-Sensitive Hashing.
  - **Novelty Bloom Filter (*PNAS*, 2018)** & **Continual Learning (*Neural Computation*, 2023):** Sparse KC codes dramatically suppress catastrophic forgetting.
- **ICLR 2026 Breakthroughs (Scaling Fly Circuits Atop Pretrained Backbones):**
  - **FlyPrompt (Yan et al., *ICLR 2026*):** Uses a fly-inspired random-expanded sparse router + temporal EMA ensemble experts for single-pass, boundary-free **General Continual Learning**. Beats prompt-tuning SOTA (L2P, DualPrompt, RanPAC) by **+11.2% on CIFAR-100**, **+12.4% on ImageNet-R**, and **+7.6% on CUB-200**.
  - **Fly-CL (Zou et al., *ICLR 2026*, `github.com/gfyddha/Fly-CL`):** Combines PN->KC random sparse expansion + top-$k$ collective decorrelation + streaming ridge readout (KC->MBON). Hits **83.2% on ImageNet-R** and **68.0% on ImageNet-A** while cutting per-task training time by **~10x**.
- **Key Lesson:** Fly-style sparse Hebbian/associative circuits do *not* replace deep backprop feature extraction from raw pixels—they shine as a **blazingly fast, online, low-forgetting memory & routing head on top of frozen pretrained representations**!

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations |
| :--- | :--- |
| - **True online $O(1)$ temporal memory (`e-prop` / OTTT / OSTL):** Learns infinite streams without unrolling history.<br>- **Immediate practical win (Fly-CL / FlyPrompt):** 10x faster, SOTA continual adaptation on top of pretrained backbones—trivially simple to code in PyTorch.<br>- **Biologically faithful:** Directly mirrors dopamine-gated synapses and cortical bursting. | - **Deep representation ceiling:** Pure Hebbian/STDP (even SoftHebb) cannot learn rich deep language or ImageNet representations from scratch.<br>- **GPU friction:** Multi-compartment BurstCCN and per-synapse $O(N^2)$ traces run much slower on GPUs than fused dense GEMMs.<br>- **Needs a third factor:** Without a well-designed error/reward signal, local plasticity drifts. |

---

## Connected Notes

- **Area Map:** [MOC — Local and Biological Learning](MOC-local-learning.md)
- **Pyramidal Bursting Biology:** [Universal Cortical Algorithm](../01-neocortex-and-cortical-columns/universal-cortical-algorithm.md)
- **Hebbian Sequence Memory:** [HTM and Active Dendrites](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) | [The Dragon Hatchling (BDH)](../03-brain-like-and-online-llms/dragon-hatchling-bdh.md)
- **Combining Local Traces With Predictive Error:** [Predictive Coding and Free Energy](predictive-coding-and-free-energy.md)
- **Using Fly/Three-Factor Heads for Co-Adaptation:** [Brain-AI Alignment and Hooks](../04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md) | [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md)
