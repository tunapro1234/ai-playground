---
title: "Surprise, Neuromodulation, and the Noisy-TV Problem"
tags: [surprise, neuromodulation, noisy-tv, learning-progress, huber-loss, homeostasis, online-learning]
aliases: ["Surprise and Neuromodulation", "Noisy-TV Problem", "Epistemic Gating", "Learning Progress"]
pillar: 02-local-and-biological-learning
status: active
updated: 2026-12-28
---

# Surprise, Neuromodulation & the Noisy-TV Problem

> [!TIP] Plain-English Intuition
> Humans do not memorize every boring word they hear, nor do they memorize static from a broken television. Biological brains separate **expected noise** (static you cannot learn to predict) from **unexpected, learnable shifts** (a new rule or new topic worth writing into memory). Naive AI online learners fail because raw prediction error spikes *highest* on pure noise and lies—poisoning their fast weights unless we gate plasticity by **reducible learning progress** rather than raw surprise.

---

## 1. Biological Neuromodulation: Not All Surprise Is Equal

In mammalian cortex, plasticity is not triggered by prediction error alone; it is gated by broadcast chemical neuromodulators (three-factor learning—see [Hebbian, STDP, and Three-Factor Rules](hebbian-stdp-and-three-factor.md)):

1. **Acetylcholine (ACh) — Expected Uncertainty (Yu & Dayan, 2005):** Signals known stochasticity in the current environment (*"this cue is inherently noisy, do not overreact"*). In language modeling, predictive Shannon entropy $H_t = -\sum_j p_{t,j} \log p_{t,j}$ tracks expected uncertainty.
2. **Norepinephrine (NA / Locus Coeruleus) — Unexpected Uncertainty:** Fires sharply during genuine regime shifts when the current internal model suddenly fails on structured observations (*"the rules changed; boost plasticity now"*), matching Bayesian change-point updates (Nassar et al., 2010; SMiLe / Bayes-factor surprise).
3. **Dopamine (DA) — Salience & Reward Prediction Error:** Tags *which* unexpected events matter enough to consolidate into long-term synapses rather than discard.

```mermaid
flowchart LR
    IN["Incoming Stream"] --> S1["Low Error (Familiar)"]
    IN --> S2["High Error + Reducible (Novel Structure)"]
    IN --> S3["High Error + Irreducible (Noisy TV / Lies)"]
    S1 --> A1["Skip Write (Save Plasticity)"]
    S2 --> A2["Open Gate (Write Fast Memory)"]
    S3 --> A3["Close Gate (Protect Memory)"]
```

---

## 2. Four Ways Naive Surprise Gating Fails (2024–2026 Evidence)

| Failure Mode | Mechanism | Source / Empirical Proof |
| :--- | :--- | :--- |
| **1. Noisy-TV Hijacking** | Raw NLL / MSE peaks on uniform random tokens or corrupted sensors, forcing maximum gradient updates on pure entropy. | Classic curiosity trap; confirmed in `ai-playground` (`100% Rand` NLL = `12.17` vs clean WikiText = `3.87`). |
| **2. "Surprise Alone Learns Lies"** | Uncorroborated falsehoods and adversarial typos generate high prediction error; naive surprise-gated memory writes lies faster than truth. | *Surprise Alone Learns Lies* (Oct 2026, `arXiv:2610.39840`). |
| **3. Chunk-Mean Band-Pass Inversion** | A fixed chunk-mean NLL window (e.g. `4.5 < NLL < 8.0`) breaks whenever **mixed noise** sits *below* a genuinely novel domain. | Measured directly on our 51M GPT (`ckpt.pt`): `WT+15% Rand` (`6.46`) < `Shakespeare` (`8.81`) < `100% Rand` (`12.17`). |
| **4. White-Noise Fake Learning Progress** | When initial CE on random tokens (`12.17`) exceeds the uniform floor (`ln V = 10.825`), 1-step online SGD drops out-of-sample CE by **`+0.397` nats** purely by flattening logits toward uniform (`ΔH = +1.03` nats!). | Measured directly on our 51M GPT probe (see [Red-Team Audit Checklist](../05-experiments-and-roadmap/red-team-audit-checklist.md)). |

---

## 3. Modern Solutions (2024–2026 Frontier)

### Entropy-Corrected Learning Progress (`LP_info`)
Inspired by **Learning Progress Monitoring (LPM, ICLR 2026, `arXiv:2509.25438`)**, **RHO-LOSS**, and **EATA/SAR**, genuine epistemic salience is *reducible loss that does not merely inflate output entropy*:
$$\text{LP}_{\text{info}}(c) = \Delta\text{CE}_{\text{oos}}(c) - \lambda_H \max\!\left(0,\, \Delta H_{\text{oos}}(c)\right)$$
On our exact 51M WikiText-103 checkpoint, a 1-step shadow probe with $\lambda_H = 1.0$ separates all five regimes cleanly:
- **Clean WikiText-103 (already mastered):** `ΔCE = +0.008, ΔH = +0.044` $\Rightarrow$ `LP_info = -0.036` (closed).
- **WT + 15% Unigram Noise:** `ΔCE = +0.040, ΔH = +0.073` $\Rightarrow$ `LP_info = -0.032` (closed).
- **WT + 15% Uniform Noise:** `ΔCE = +0.070, ΔH = +0.519` $\Rightarrow$ `LP_info = -0.448` (closed).
- **100% Uniform White Noise:** `ΔCE = +0.397, ΔH = +1.029` $\Rightarrow$ `LP_info = -0.632` (closed!).
- **Shakespeare BPE (learnable novel domain):** `ΔCE = +0.713, ΔH = +0.552` $\Rightarrow$ **`LP_info = +0.161`** (open!).

### Outlier-Resistant Inner Objectives & Gate-Coupled Decay
- **MIRAS-Yaad Huber Inner Loss (`arXiv:2504.13173`):** Replaces unbounded L2/CE inner gradients with vector Huber clipping $\psi_\delta(e) = e \cdot \min(1, \delta / \|e\|_2)$, preventing any single typo or corrupted token from exploding fast weights.
- **EM-LLM & SuRe (`arXiv:2407.09450`, `2511.22367`):** Track rolling surprise statistics (mean + variance) to detect genuine event boundaries without brittle hard-coded thresholds.
- **Gate-Coupled Decay (Critical Fix):** Never run unconditional exponential decay $M_t = \alpha M_{t-1} + g_t \Delta_t$! Even with a perfect gate $g_t = 0$, $\alpha = 0.99$ erases $1 - 0.99^{512} = 99.4\%$ of stored memories during a single 512-token Noisy-TV burst. Decay *must* be event-driven: $\lambda_c = 1 - (1 - \lambda_{\min})\bar{g}_c$.

### Synaptic Homeostasis & Loss of Plasticity
Long-lived online learners also suffer **plasticity loss** (dormant neurons, growing weight norms, collapsed rank). Proven remedies include:
- **Continual Backprop (CBP, Dohare & Sutton, *Nature* 2024):** Tracks per-unit utility and reinitializes lowest-utility dormant features.
- **UPGD (`arXiv:2302.03281`):** Utility-weighted gradient descent protecting high-utility weights while freeing low-utility weights to adapt.
- **Shrink & Perturb / Frobenius Caps / nGPT (`ICLR 2025`):** Bounded weight norms prevent logit explosion and keep step sizes calibrated indefinitely.

---

## 4. Honest Pros & Cons

- **Pros:** Directly solves the Noisy-TV trap, protects pretrained & episodic memory during noise bursts, and stays 100% GPU matmul-native with zero external labels.
- **Cons:** Computing a shadow out-of-sample `LP_info` probe adds small compute overhead per chunk (~1–2 ms on consumer GPU), and single-occurrence rare facts (*"Zephyria"* appearing only once in a chunk) do not repeat inside that chunk—requiring a hybrid design that combines chunk-level `LP_info` with token-level entropy/tail gating.

---

## Connected Notes

- **Parent MOC:** [Local and Biological Learning MOC](MOC-local-learning.md) | [Vault Home](../INDEX.md)
- **Related Theory:** [Predictive Coding and Free Energy](predictive-coding-and-free-energy.md) | [Hebbian, STDP, and Three-Factor Rules](hebbian-stdp-and-three-factor.md) | [Complementary Learning Systems](complementary-learning-systems.md)
- **LLM Implementations:** [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md) | [Middle-Layer Grafting and Latent Thinking](../03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md)
- **Our Experiments:** [Jumpstarted Plastic Brain Blueprint](../05-experiments-and-roadmap/jumpstarted-plastic-brain-blueprint.md) | [Red-Team Audit Checklist](../05-experiments-and-roadmap/red-team-audit-checklist.md) | [Metrics Beyond Next-Token Loss](../05-experiments-and-roadmap/metrics-beyond-next-token-loss.md)
