---
title: "Backpropagation Alternatives: Honest Empirical Reality Check"
tags: [equilibrium-propagation, forward-forward, pepita, dfa, mezo, zeroth-order, backprop-free]
aliases: ["Backprop Alternatives", "Equilibrium Propagation", "Forward-Forward", "MeZO", "DFA"]
pillar: 02-local-and-biological-learning
status: active
updated: 2026-12-27
---

# Backpropagation Alternatives: Honest Empirical Reality Check

> [!TIP] Plain-English Intuition
> Many famous papers propose replacing backpropagation entirely—using physical energy settling (**Equilibrium Propagation**), two forward passes (**Forward-Forward / PEPITA**), random feedback wires (**Feedback Alignment**), or tiny random weight nudges (**MeZO**). Knowing *honestly* where each one succeeds and where it hits a scaling wall saves months of chasing dead ends.

---

## 1. Equilibrium Propagation (EP) & Holomorphic EP (2017–2026)

- **Classic EP (Scellier & Bengio, 2017):** Trains energy-based recurrent networks in two physical relaxation phases: a **free phase** (network settles naturally) and a weakly **nudged phase** (output gently pushed toward target). Local contrastive Hebbian updates ($\Delta W \propto \frac{1}{\beta}(s_\beta s_\beta^\top - s_0 s_0^\top)$) recover exact BPTT gradients as $\beta \to 0$.
- **Holomorphic EP — hEP (Laborieux & Zenke, *NeurIPS 2022*):** Uses complex-valued dynamics with a finite oscillatory teaching signal; exact gradients equal the first Fourier coefficient of neural oscillations, removing infinitesimal-nudge fragility. Achieved **36.5% Top-1 on ImageNet 32x32** (nearly matching **37.2%** for backprop on the same architecture!).
- **2024–2026 Advances:** Intermediate local error signals scaled EP to deep VGG convolutional RNNs on CIFAR-10/100; **Jacobian homeostasis** relaxed strict weight-symmetry requirements.
- **Verdict:** **10x–100x slower than backprop on digital GPUs** (iterative fixed-point settling). Its true killer application is **physical analog / memristor / optical hardware**, where physical circuits relax to equilibrium in nanoseconds with near-zero energy!

---

## 2. Forward-Forward (FF) & PEPITA

- **Forward-Forward (Hinton, `arXiv:2212.13345`, 2022):** Eliminates the backward pass by running **two forward passes**—one on real ("positive") data and one on corrupted ("negative") data—training each layer locally to raise "goodness" (sum of squared activations) on real data and lower it on fake data.
  - *2024–2026 Reality Check:* Tuned convolutional variants (*DeeperForward*, ICLR 2025) lifted CIFAR-10 from ~59% to **~88.2%**. Yet 2025–2026 retrospectives (*Two Years on Forward-Forward*) treat strict layer-local FF as a **negative scaling result**: without top-down error feedback, early layers throw away subtle features needed by deeper layers, widening accuracy gaps on CIFAR-100 and ImageNet while needing synthetic negative data and expensive multi-pass inference.
- **PEPITA (Dellaferrera & Kreiman, *ICML 2022*):** Runs a normal forward pass, projects output error back to the input via a fixed random matrix ($x_{\text{mod}} = x - F e$), runs a second forward pass, and updates locally via activation differences. Analytically unified with FF as an approximation of Adaptive Feedback Alignment (ICLR 2024).
  - *Verdict:* Degrades rapidly with depth (~50–60% CIFAR-10 on shallow MLPs/small CNNs); does not scale to ImageNet or Transformers.

---

## 3. Feedback Alignment (FA) & Direct Feedback Alignment (DFA)

- **Mechanism:** FA (Lillicrap et al., *Nature Comms* 2016) replaces transposed weights $W^\top$ in the backward pass with fixed random matrices $B$ (forward weights learn to align with $B$). **DFA** (Nokland, *NeurIPS 2016*) broadcasts output error directly to every hidden layer via fixed random matrices $B_l$, allowing all layers to update in parallel.
- **Honest Empirical Verdict:**
  - **Bartunov et al. (*NeurIPS 2018*):** Landmark negative result proving FA and Target Propagation fail badly on CIFAR-10 and ImageNet in deep CNNs.
  - **Launay et al. (*NeurIPS 2020*):** DFA works better on non-convolutional architectures (Transformers, MLPs, graphs) than CNNs.
  - **2024–2026 Transformer Scaling Laws:** Systematic studies on causal decoder-only Transformers confirm vanilla DFA suffers a **widening loss gap vs. backprop as compute/parameters scale**, failing to match Chinchilla curves unless augmented with explicit alignment mechanisms.

---

## 4. Zeroth-Order Optimization: MeZO, LoZO & SubZero (2023–2026)

- **MeZO (Malladi, Arora et al., *NeurIPS 2023*):** Uses only **2 forward passes** (no backward graph at all!) with in-place random-seed weight perturbations to estimate a directional gradient:
  $$\hat{g} = \frac{\mathcal{L}(\theta + \epsilon z) - \mathcal{L}(\theta - \epsilon z)}{2\epsilon}\, z$$
  - **Headline Win:** Fine-tuned **OPT-30B and OPT-66B** at **inference-level peak memory (~12x lower than Adam)**—fitting 30B fine-tuning on one 80 GB GPU—within ~1–3 points of backprop fine-tuning, and can optimize non-differentiable metrics (exact accuracy/F1) directly!
- **2024–2026 Successors:** **LoZO** (low-rank perturbations), **SubZero** (random subspace), and **Sparse MeZO** cut gradient variance and close the gap to Adam/LoRA.
- **Honest Limit:** Variance scales with effective dimensionality $O(d_{\text{eff}})$. Works brilliantly for **fine-tuning already pretrained LLMs** (low-rank loss basin), but is **$10^2\text{–}10^4\times$ too slow for pretraining from scratch**.

---

## Summary Trade-Off Table

| Method | Best Use Case | Why It Does NOT Replace Backprop for LLM Pretraining |
| :--- | :--- | :--- |
| **Equilibrium Prop (hEP)** | Physical analog / optical / memristor chips | 10x–100x GPU slowdown from iterative relaxation |
| **Forward-Forward / PEPITA** | Tiny pedagogical demos; strictly local edge blocks | Greedy layers discard features needed downstream; fails deep scaling |
| **Feedback Alignment / DFA** | Hardware forbidding $W^\top$ sharing | Fails deep CNNs; widening scaling-law gap on causal Transformers |
| **MeZO / LoZO / SubZero** | Memory-starved LLM fine-tuning; non-differentiable losses | High gradient variance ($O(d_{\text{eff}})$) makes from-scratch pretraining intractable |

---

## Connected Notes

- **Area Map:** [MOC — Local and Biological Learning](MOC-local-learning.md)
- **More Scalable Local Alternatives:** [Predictive Coding and Free Energy](predictive-coding-and-free-energy.md) | [Hebbian, STDP and Three-Factor Rules](hebbian-stdp-and-three-factor.md)
- **Combining Offline Backprop With Online Plasticity:** [Complementary Learning Systems](complementary-learning-systems.md) | [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md)
- **Practical Experiment Choices:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md)
