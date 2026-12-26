---
title: "HTM (Hierarchical Temporal Memory) and Active Dendrites"
tags: [htm, numenta, jeff-hawkins, sdr, active-dendrites, temporal-memory, hebbian, online-learning]
aliases: ["HTM", "On Intelligence", "Sparse Distributed Representations", "Temporal Memory"]
pillar: 01-neocortex-and-cortical-columns
status: active
updated: 2026-12-27
---

# HTM (Hierarchical Temporal Memory) & Active Dendrites

> [!TIP] Plain-English Intuition
> Inspired directly by Jeff Hawkins' book *On Intelligence* (2004), **HTM** is the purest software translation of a cortical column. It uses **no backpropagation and no offline epochs**. Every input activates ~2% of columns. Inside each active column, cells compete to represent *the same symbol in different contexts*. When a cell predicts the next step via its side branches (active dendrites), only that single cell fires; when an input is **unexpected**, the whole column **bursts** (signaling surprise) and immediately wires new local Hebbian connections.

---

## 1. The Three Building Blocks of HTM

### A. Sparse Distributed Representations (SDRs)
Formalized by **Ahmad & Hawkins (`arXiv:1503.07469`; *Neural Computation*, 2016)**:
- Information is encoded as long binary vectors—typically $N = 2048$ bits with only **$w = 40$ bits ON (~2% sparsity)**.
- **Combinatorial capacity:** $\binom{2048}{40} \approx 2.4 \times 10^{84}$ distinct states.
- **Noise tolerance:** Two noisy SDRs match if their bit overlap exceeds a threshold $\theta$ (e.g., 20/40 bits), making HTM naturally resilient to cell death or corrupted sensors.
- **Union superposition (parallel predictions):** Combining $M$ predicted SDRs with bitwise OR produces a union with expected ON bits:
  $$w_u = N\left(1 - \left(1 - \frac{w}{N}\right)^M\right) \approx N\left(1 - e^{-\frac{Mw}{N}}\right)$$
  The probability that a random SDR falsely matches all $w$ bits inside that union is $(w_u / N)^w$—exponentially tiny in $w$! Thus a single cortical layer can hold **dozens of parallel predictions simultaneously** without confusion.

### B. Spatial Pooler (SP) — Turning Raw Input Into Clean 2% SDRs
Formalized by **Cui, Ahmad & Hawkins (*Frontiers in Comp. Neurosci.*, 2017)**:
- Maps sensory inputs (via an encoder) into fixed-sparsity (~2%) topology-preserving SDRs.
- Uses **proximal feedforward receptive fields**, **$k$-Winner-Take-All ($k$-WTA) local inhibition** (only top 2% of columns fire), **homeostatic boosting** (quiet columns boost sensitivity so no capacity is wasted), and online Hebbian permanence updates.

### C. Temporal Memory (TM) — Minicolumns, Active Dendrites & Bursting
Formalized by **Hawkins & Ahmad (*Frontiers in Neural Circuits*, 2016)**:
- Organizes neurons into **minicolumns** (e.g., 2,048 columns $\times$ 32 cells per column). All 32 cells in a column respond to the same sensory feature, allowing the column to distinguish **32+ different contextual meanings** of the exact same input (e.g., `A-B-C -> D` vs. `X-B-C -> Y`).
- **Three dendritic zones** (mirroring [pyramidal cells](universal-cortical-algorithm.md)):
  1. *Proximal (feedforward):* Drives which minicolumns activate now.
  2. *Distal (lateral predictive):* Each cell owns dozens of independent dendritic segments (~20–40 synapses each). If active synapses from the *previous* timestep exceed segment threshold $\theta_{\text{seg}}$, a dendritic NMDA spike puts the cell into a **predictive state**.
  3. *Apical (top-down feedback):* Receives expectations from higher regions.
- **Prediction vs. Surprise (Bursting):**
  - *Expected input:* A predictive cell fires slightly faster and laterally inhibits the other 31 cells in its column -> clean, context-specific representation.
  - *Unexpected input:* No cell in the activated column was predicted -> **all 32 cells burst simultaneously**. Bursting directly outputs an **anomaly / surprise signal** and represents a union over all plausible contexts.
- **Hebbian Synapse Permanence (Not Continuous Weights):**
  - Every potential synapse stores a scalar **permanence** $p \in [0, 1]$. It is binary-connected iff $p \ge \theta_{\text{conn}}$ (e.g., 0.5).
  - Active segments adjust $p$ by $\pm \Delta p$ (reinforcing right predictions, punishing wrong ones). Because permanence takes multiple updates to cross 0.5, synapses resist rapid catastrophic overwriting.

*Codebases:* Legacy `numenta/nupic` and community C++/Python fork `htm-community/htm.core`; PyTorch GPU port in [`neuroSush`](dendritic-and-columnar-deep-nets.md).

---

## 2. Honest Empirical Track Record: Where HTM Wins vs. Stalls

### Where HTM Genuinely Shines
1. **Real-Time Streaming Anomaly Detection (NAB):** On the **Numenta Anomaly Benchmark** (Lavin & Ahmad 2015; Ahmad et al., *Neurocomputing* 2017), HTM + Anomaly Likelihood scored **~70.1**, beating classical statistical/streaming baselines by catching subtle temporal regime shifts strictly online with zero offline training batches.
2. **Non-Stationary Online Sequence Streams:** Cui, Ahmad & Hawkins (*Neural Computation*, 2016) showed HTM Temporal Memory matched or beat online LSTM, ARIMA, and Echo State Networks on real-world NYC taxi demand streams and high-order branching sequences—especially excelling at **instant adaptation to concept drift** without hyperparameter retuning.

### Where HTM Hits Hard Walls
1. **The Missing "H" (Deep Hierarchies Never Scaled):** Despite its name, HTM never reliably stacked past 1–2 layers. Purely local unsupervised Hebbian updates lack multi-layer credit assignment; stacked spatial/temporal poolers suffered representation collapse and failed to learn deep abstract features comparable to CNNs or Transformers.
2. **Natural Language & Semantics:** HTM depends on hand-engineered encoders (scalar/date/RDSE) and cannot learn rich grammar, long-range compositional semantics, or open-vocabulary text generation competitive with LLMs.
3. **Hostile to Modern GPUs:** Ultra-sparse (2%) binary vectors plus dynamic pointer-heavy lists of variable dendritic segments cause uncoalesced memory access and warp divergence on GPUs—making pure HTM orders of magnitude slower to scale than dense matrix-multiply models.

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations |
| :--- | :--- |
| - **True single-pass online learning:** Zero offline epochs; learns patterns within seconds of streaming.<br>- **Built-in surprise metric:** Column bursting directly quantifies unexpected events.<br>- **Low catastrophic forgetting:** 2% SDR overlap + permanence thresholds isolate contexts.<br>- **Transparent:** Easy to build in ~200 lines of clean PyTorch and inspect every firing cell. | - **Shallow ceiling:** Fails to build deep hierarchical abstractions beyond 1–2 layers.<br>- **Not a drop-in LLM replacement:** Cannot match Transformer perplexity on rich natural language.<br>- **Encoder bottleneck:** Requires domain-specific encoding into SDRs.<br>- **GPU unfriendly:** Irregular sparse segment tables waste Tensor Core throughput. |

---

## Connected Notes

- **Area Map:** [MOC — Neocortex and Cortical Columns](MOC-neocortex.md)
- **Biological Roots:** [Universal Cortical Algorithm](universal-cortical-algorithm.md)
- **Hawkins' Evolution Beyond HTM:** [Thousand Brains Theory (1.0 & 2.0) and Monty](thousand-brains-and-monty.md)
- **Bringing Active Dendrites Into PyTorch:** [Dendritic and Columnar Deep Nets](dendritic-and-columnar-deep-nets.md)
- **Related Sparse Hebbian LLM:** [The Dragon Hatchling (BDH)](../03-brain-like-and-online-llms/dragon-hatchling-bdh.md)
- **Testing HTM in `ai-playground`:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md) | [Metrics Beyond Next-Token Loss](../05-experiments-and-roadmap/metrics-beyond-next-token-loss.md)
