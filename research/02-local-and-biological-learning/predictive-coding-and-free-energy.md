---
title: "Predictive Coding Networks and the Free Energy Principle"
tags: [predictive-coding, free-energy, active-inference, dishbrain, cl1, upc, meta-pcn, ipc]
aliases: ["Predictive Coding", "PCN", "Free Energy Principle", "DishBrain", "uPC", "Meta-PCN"]
pillar: 02-local-and-biological-learning
status: active
updated: 2026-12-27
---

# Predictive Coding Networks (PCNs) & the Free Energy Principle

> [!TIP] Plain-English Intuition
> Instead of pushing raw sensory pixels upward and waiting for a global teacher at the top, **Predictive Coding** flips the loop: every higher layer constantly *guesses* what the layer below it should be seeing, and only the **prediction error** (the unexpected leftover) travels upward. Before changing any weights, the whole network briefly "settles" its neuron activities to explain away errors—and then each synapse updates using **purely local Hebbian math** (only looking at the two connected neurons).

---

## 1. Foundations: Rao & Ballard, Karl Friston, and DishBrain / CL1

- **Rao & Ballard (*Nature Neuroscience*, 1999):** Explained visual cortex responses as hierarchical prediction: higher layer $l+1$ predicts lower layer activity $\hat{x}_l = f(W_l x_{l+1})$, and lower layer computes local error $\epsilon_l = x_l - \hat{x}_l$.
- **Karl Friston — Free Energy Principle (FEP) & Active Inference (2005, 2010):** Generalized predictive coding as variational Bayesian inference minimizing **variational free energy** (an upper bound on sensory surprise). Under **Active Inference**, an organism shrinks surprise in two ways:
  1. *Perception / Learning:* Update internal beliefs to match the world.
  2. *Action:* Move and act on the world so sensory inputs match prior expectations.
  *(Toolkits: `pymdp` in Python, `RxInfer.jl` in Julia.)*
- **DishBrain (*Neuron*, 2022 — Kagan, Friston et al.) & Cortical Labs CL1 (2025):**
  - *DishBrain* placed ~800,000 living human/mouse cortical neurons on a microelectrode array playing closed-loop *Pong*. There was no traditional RL reward—missing the ball delivered chaotic, unpredictable electrical noise while hitting it delivered clean, predictable feedback. Minimizing surprise alone drove faster sample-efficient learning than DQN/PPO on sparse interactions.
  - *Cortical Labs CL1 (early 2025):* Commercialized this into a deployable biological compute unit (~800k living human neurons on silicon MEA, running `biOS`, ~20 W power, viable up to 6 months; ~$35k hardware or ~$300/week via Cortical Cloud API). Used primarily for wetware adaptability and drug discovery rather than competing with GPU matrix throughput.

---

## 2. Exact Equivalence to Backprop & Prospective Configuration

For decades, predictive coding seemed too weak for deep learning. Four theoretical milestones changed that:

1. **Whittington & Bogacz (*Neural Computation*, 2017):** Proved that under weak output nudging, PCN equilibrium updates converge to **exact backpropagation gradients** on MLPs using purely local Hebbian updates ($\Delta W_l \propto \epsilon_l f'(x_{l+1})^\top$).
2. **Song et al. (*NeurIPS*, 2020) & Millidge, Tschantz & Buckley (*Neural Computation*, 2022, `arXiv:2006.04182`):** Extended exact equivalence to **arbitrary computation graphs** (CNNs, RNNs, LSTMs, residual skips).
3. **Prospective Configuration (Song, Millidge, Salvatori, Bogacz et al., *Nature Neuroscience*, 2024):** Showed a key advantage *beyond* backprop! Backprop changes weights *before* neuron activities know how other layers will shift—causing interference. PCNs first relax all neuron activities into a globally consistent **"prospective" configuration**, then lock it in locally—yielding better online learning, smaller batch efficiency, and less catastrophic forgetting on continual/noisy tasks.
4. **Incremental Predictive Coding — iPC (Salvatori et al., *ICLR 2024*):** Eliminated the slow "wait until full equilibrium before updating weights" phase by interleaving activity inference and weight updates at **every single step**—provably convergent, layer-parallelizable, and dramatically faster.

---

## 3. Breaking the 25-Year Depth Wall (2024–2026)

Historically, deep PCNs collapsed past ~5–10 layers because prediction errors vanished or exploded across layers. Three breakthroughs broke this barrier:

- **uPC — Maximal Update Parameterization for PC (Innocenti, Achour & Buckley, *NeurIPS 2025*):** Adapted Depth-uP scaling to PCNs, stabilizing **100+ layer (up to 128-layer) residual PCNs** with zero-shot learning-rate transfer from 8 layers to 128 layers! *(Caveat: tested primarily on deep residual MLPs on CIFAR-10/100 to prove depth stability; not yet SOTA accuracy.)*
- **Meta-PCN (Ha, Kim, Lee et al., KAIST/SNU, *ICLR 2026*):** Added a **meta-prediction-error loss** (minimizing errors *of* prediction errors to linearize inference) plus weight-variance regularization. Restored deep **VGG-13 and ResNet-18** training (where vanilla PCNs collapse to 10–20% on CIFAR-10) to **80–90% CIFAR-10**, matching or beating backprop in **29 of 30 configurations** across CIFAR-10, CIFAR-100, and TinyImageNet (avg. +2.15%) while keeping local rules.
- **PC Transformers & Language Modeling:** Pinchetti et al. (*NeurIPS 2022*) replaced Gaussian energy with KL-divergence (`PC_FKL`) for Transformer language modeling; 2025–2026 circular/temporal PC variants achieved competitive perplexities on **TinyStories** and **WikiText-103**, and energy-based PC distilled **GPT-2 (124M)** near parity using local updates. However, **from-scratch 1B+ LLM pretraining** with PC remains uncompetitive on digital GPUs due to iterative relaxation steps.
- **Open-Source Libraries:** `PCX` (`github.com/liukidar/pcx`, JAX/Equinox, ICLR 2025), `JPC` (`github.com/thebuckleylab/jpc`, JAX), and `pyhgf` (`github.com/ilabcode/pyhgf`, JAX/Rust dynamic predictive coding).

---

## Trade-Offs (Pros & Cons vs. Backprop)

| Strengths | Limitations |
| :--- | :--- |
| - **Strictly local Hebbian weight updates** and layer-parallel execution (especially iPC).<br>- **Prospective configuration** reduces interference in online, small-batch, and continual learning.<br>- **Depth barrier finally cracked** (128 layers in uPC; VGG/ResNet-18 parity in Meta-PCN).<br>- **Bidirectional:** One network handles both inference (perception) and generation (top-down prediction). | - **3x–20x slower on digital GPUs:** Every batch needs $K$ iterative inference steps ($K \approx 10\text{–}100$ classic; $1\text{–}8$ in iPC/uPC).<br>- **~2x activation memory:** Stores both state nodes $x_l$ and error nodes $\epsilon_l$.<br>- **Weight transport caveat:** Standard PC still uses $W_l^\top$ for top-down error routing unless replaced with separate learned feedback weights.<br>- **Not ready for 1B+ from-scratch LLM pretraining** on commodity GPUs. |

---

## Connected Notes

- **Area Map:** [MOC — Local and Biological Learning](MOC-local-learning.md)
- **Laminar Biology (L2/3 Errors vs. L5/6 Predictions):** [Universal Cortical Algorithm](../01-neocortex-and-cortical-columns/universal-cortical-algorithm.md)
- **Latent Predictive Kin:** [JEPA and World Models](../03-brain-like-and-online-llms/jepa-and-world-models.md)
- **Combining PC With Eligibility Traces (Predictive e-prop):** [Hebbian, STDP and Three-Factor Rules](hebbian-stdp-and-three-factor.md)
- **Testing PC in `ai-playground`:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md) | [Metrics Beyond Next-Token Loss](../05-experiments-and-roadmap/metrics-beyond-next-token-loss.md)
