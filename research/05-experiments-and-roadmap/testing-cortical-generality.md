---
title: "Testing Cortical Generality in ai-playground"
tags: [experiments, cortical-columns, htm, bdh, smft, in-place-ttt, predictive-coding, benchmarks]
aliases: ["Testing Cortical Generality", "Cortical Experiments"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-27
---

# Testing Cortical Generality in `ai-playground`

> [!TIP] Plain-English Intuition
> If someone claims a cortical-column or local-learning rule is a **"general algorithm,"** how do we test that fairly without fooling ourselves? If we only test on static WikiText-103 perplexity, a standard Transformer wins easily. If we only test on synthetic 1D sine waves, HTM wins easily. A fair scientific test runs **the same cortical mechanism across multiple distinct regimes**—streaming sequences, abrupt distribution shifts, continual fact learning, and sensorimotor control—side-by-side against our existing GPT baselines!

---

## The Core Hypothesis to Falsify

From [Universal Cortical Algorithm](../01-neocortex-and-cortical-columns/universal-cortical-algorithm.md) and [HTM & Active Dendrites](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md):
> **Hypothesis:** A single, explicit cortical building block (sparse minicolumns + context-gating active dendrites + local surprise-driven plasticity) should learn online across *different* input modalities (character/token streams, non-stationary time series, and simple sensorimotor loops) without task-specific engineering or offline epochs—and stacking or combining it with an offline semantic backbone should reduce catastrophic forgetting compared to dense gradient updates.

---

## Four Concrete, Controlled Experiments (Ordered by Effort)

### Experiment 1 — Transparent Cortical Column (`HTM Temporal Memory`) in Explicit PyTorch
- **Goal:** Build a ~200-line, zero-black-box PyTorch implementation of [HTM Temporal Memory](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md): `2048` minicolumns $\times$ `16–32` cells, ~2% SDR encoding, distal dendritic segments, unexpected-input **bursting**, and **Hebbian permanence** updates.
- **Test across 3 completely different streams using the *exact same* column code:**
  1. *High-order branching symbol sequences* (`A-B-C -> D` vs. `X-B-C -> Y`).
  2. *Streaming character prediction* on `shakespeare_char` (zero offline epochs—pure single pass!).
  3. *Abrupt regime shift:* Stream Shakespeare for 50k chars, suddenly switch to WikiText-103 or Python code, then switch *back* to Shakespeare!
- **What we learn honestly:** Measure exact recovery speed (chars until bursting drops) and retention when switching back vs. a frozen GPT and an online-SGD GPT. Directly tests both HTM's real superpower (instant online drift adaptation + surprise detection) and its real ceiling (deep syntax/perplexity).

### Experiment 2 — Local Learning vs. Backprop (`iPC` / `Active Dendrites` / `Fly-CL`)
- **Goal:** Test three clean biological mechanisms side-by-side under controlled continual task shifts:
  1. **[Active Dendrites + $k$-WTA](../01-neocortex-and-cortical-columns/dendritic-and-columnar-deep-nets.md)** (`y = f(w^T x) * sigmoid(max_j u_j^T c)` — ~30 lines of PyTorch).
  2. **[Incremental Predictive Coding (iPC)](../02-local-and-biological-learning/predictive-coding-and-free-energy.md)** on a small sequence/MLP stack—measuring prospective configuration's resistance to small-batch noise and drift vs. backprop.
  3. **[Fly-CL Sparse Random Expansion](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md)** attached as a fast associative readout head on top of our frozen 51M GPT's middle hidden layer!
- **Why #3 is a killer test:** Directly bridges *offline GPT world knowledge* with *online biological plasticity* in <100 lines of code!

### Experiment 3 — Brain-Like LLM Delta-Loss Race (`ai_playground/lib/` Swaps)
Using our existing `wikitext103` and `fineweb_edu` 51M baselines (matched token budget, matched VRAM on RTX 3060/3070):
1. **Baseline:** Vanilla GPT (`LayerNorm` + `CausalSelfAttention` + `GELUMLP` + `AdamW`).
2. **[Gated DeltaNet](../03-brain-like-and-online-llms/online-and-test-time-learning.md) (3:1 hybrid):** Swap 6 of 8 attention layers for explicit delta-rule fast weights; measure `bpb`, `ppl`, and long-context retention.
3. **[BDH-GPU](../03-brain-like-and-online-llms/dragon-hatchling-bdh.md) (~5% ReLU sparsity + Hebbian state):** Compare scaling curve and inspect neuron monosemanticity on identical data.
4. **[In-Place TTT](../03-brain-like-and-online-llms/online-and-test-time-learning.md) & [Sparse Memory + SMFT](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md):** Attach a compact Product-Key Memory layer + TF-IDF SMFT or chunk-wise `W_down` TTT to our pretrained 51M GPT and measure **sequential new-fact learning vs. prior WikiText-103 forgetting**!
5. **[LLM-JEPA Auxiliary Loss](../03-brain-like-and-online-llms/jepa-and-world-models.md):** Add a lightweight EMA latent predictor loss $\lambda \mathcal{L}_{\text{JEPA}}$ alongside Cross-Entropy and test whether it slows WikiText-103 multi-epoch overfitting.

### Experiment 4 — Two-Learner Co-Adaptive Toy Simulator ("Mini Brain + Digital Decoder")
- **Goal:** Directly prototype the core dynamic of a real Brain-Computer Interface without needing surgical hardware:
  - **Simulated Mini-Brain:** A small sparse, locally learning cortical/spiking network (e.g., 256–512 neurons with [3-factor `e-prop`](../02-local-and-biological-learning/hebbian-stdp-and-three-factor.md) or [HTM/predictive error](../02-local-and-biological-learning/predictive-coding-and-free-energy.md)) controlling a 1D/2D cursor or mini-Pong paddle.
  - **Drifting Noisy Electrode Channel:** Adds realistic noise, electrode dropout, and gradual firing-rate drift over time.
  - **Digital AI Decoder + Closed-Loop Feedback:** An online-adaptive decoder reads the drifting neural manifold, moves the cursor, and feeds error/tactile feedback back to the mini-brain.
- **What we learn:** Visually watch *two learners co-adapt* in real time—and test which online update rule (HMM recalibration, ErrP-style error signal, Fly-CL readout, or delta-rule fast weights) survives electrode drift best!

---

## Trade-Offs: Which Experiment Should Come First?

| Experiment | Time to First Result | Core Insight Gained | Risk / Catch |
| :--- | :---: | :--- | :--- |
| **Exp 1 (HTM Column)** | ~1–2 hours | Purest understanding of *On Intelligence* cortical columns, bursting, and SDRs | Will not beat GPT on fluent English generation |
| **Exp 2 (Active Dendrites / Fly-CL on GPT)** | ~2–3 hours | Fastest proof of combining offline GPT knowledge + biological continual learning | Relies on frozen GPT features rather than learning cortex from scratch |
| **Exp 3 (DeltaNet / BDH / SMFT / LLM-JEPA)** | 1–2 days | Direct apples-to-apples delta-loss & forgetting curves on WikiText/FineWeb | Closer to modern LLM engineering than cellular neuroscience |
| **Exp 4 (Two-Learner BCI Toy Sim)** | ~1 day | Direct hands-on intuition for co-adaptation, drift, and brain-device hooks | Toy environment; bridges to real biology only when paired with [Phase 4 datasets](roadmap-to-brain-integration.md) |

---

## Connected Notes

- **Area Map:** [MOC — Experiments and Roadmap](MOC-experiments.md)
- **How to Score These Fairly:** [Metrics Beyond Next-Token Loss](metrics-beyond-next-token-loss.md)
- **Scaling Up to Real Brain Data:** [Roadmap to Brain Integration](roadmap-to-brain-integration.md)
- **Key Reference Algorithms:** [HTM and Active Dendrites](../01-neocortex-and-cortical-columns/htm-and-active-dendrites.md) | [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md) | [Sparse and Looped Architectures](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md)
