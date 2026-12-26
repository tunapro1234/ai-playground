---
title: "Dendritic and Columnar Deep Networks in PyTorch"
tags: [dendritic-ai, dann, active-dendrites, trc2, glom, neurosush, pytorch, continual-learning]
aliases: ["Dendritic AI", "dANN", "TRC2", "GLOM", "neuroSush"]
pillar: 01-neocortex-and-cortical-columns
status: active
updated: 2026-12-27
---

# Dendritic & Columnar Deep Networks in PyTorch

> [!TIP] Plain-English Intuition
> Pure biological simulations like [HTM](htm-and-active-dendrites.md) struggle on GPUs and deep tasks, while standard deep learning ignores dendrites and cortical columns altogether. A fast-growing 2022–2026 middle ground **imports active dendrites, sparse branch competition, and cortical-column routing directly into PyTorch and Transformers**—keeping GPU scalability while gaining dramatic resistance to catastrophic forgetting and higher parameter efficiency.

---

## 1. Active Dendrites Inside Deep Nets (Numenta / Iyer & Grewal)

- **Paper:** Iyer, Grewal, Velu, Oliveira Souza, Forest & Ahmad (2022), *"Avoiding Catastrophe: Active Dendrites Enable Multi-Task Learning in Dynamic Environments"*, *Frontiers in Neurorobotics*, `arXiv:2201.00042`.
- **How It Works (Clean PyTorch Formula):**
  Each neuron keeps standard feedforward weights $w^\top x$, plus multiple **dendritic segments** $u_j$ receiving a context vector $c$:
  $$y = f(w^\top x) \cdot \sigma\!\left(\max_j\, u_j^\top c\right)$$
  Followed by **$k$-Winner-Take-All ($k$-WTA)** lateral inhibition. Only a sparse, context-selected subnetwork activates for each task—so backpropagation updates only those active neurons, drastically cutting interference across tasks.
- **Empirical Benchmarks:**
  - **Permuted MNIST (10 sequential tasks):** **94.6%** accuracy (94.3% with dynamically inferred context; **97.2%** combined with Synaptic Intelligence).
  - **Permuted MNIST (100 sequential tasks):** **81.4%** accuracy (76.9% dynamic; **91.6%** with Synaptic Intelligence)—crushing dense MLPs.
  - **Meta-World MT10:** Major multi-task robotic RL gains over point-neuron policies.
- **Limitation:** Works best when context vectors are available or cleanly inferable; adds extra dendritic parameters; not yet proven at multi-billion LLM scale.

---

## 2. Parameter-Efficient Dendritic ANNs (Chavlis & Poirazi, *Nature Comms* 2025)

- **Paper:** Chavlis & Poirazi (Jan 2025), *"Dendrites endow artificial neural networks with accurate, robust and parameter-efficient learning"*, *Nature Communications*, 16:943 (`10.1038/s41467-025-56297-9`).
- **Official Repo:** `github.com/Poirazi-Lab/dendritic_anns` (builds on Poirazi Lab's *Dendrify*).
- **Core Mechanism:** Replaces dense fully connected layers with structured sparse dendritic branches (restricted local receptive fields per branch) and two-stage dendritic-then-somatic nonlinear integration. Shifts hidden units away from brittle single-class selectivity toward **mixed-selective distributed coding**—just like real primate prefrontal cortex.
- **Results:** On MNIST, Fashion-MNIST, and CIFAR-10, **dANNs** match or outperform dense ANNs with **far fewer trainable parameters**, faster convergence, and stronger resistance to overfitting and input noise.
- **2024–2026 Extensions:**
  - **Dendritic Network Models (DNM) for Sparse Transformers:** Achieve up to **~99% parameter sparsity** in sparse ANNs/Transformers while matching dense baselines.
  - **Dendritic In-Context Learning in Single-Layer SNNs (Shen et al., 2026):** Active dendritic compartments running leaky online LMS (Widrow-Hoff) enable in-context learning inside a single spiking layer without deep Transformer stacks.

---

## 3. Cortical Columns Inside Transformers: GLOM & TRC² (2021–2026)

### A. Capsule Networks & Hinton's GLOM (2017–2021)
- **Capsule Networks** (Sabour, Frosst & Hinton, 2017/2018) replaced scalar pooling with cortical-column-like vector/matrix capsules performing routing-by-agreement on 3D pose (slow iterative routing limited scaling).
- **GLOM** (Hinton, 2021, `arXiv:2102.12627`) proposed a conceptual blueprint unifying Transformers, neural fields, and cortical columns: identical columns hold multi-level embeddings that iteratively form **"islands of identical vectors"** via bottom-up, top-down, and lateral attention consensus—closely echoing [Thousand Brains lateral voting](thousand-brains-and-monty.md).

### B. TRC² — Thalamically Routed Cortical Columns for LLMs (Feb 2026)
- **Paper:** Khadangi (Feb 2026), *"Efficient Continual Learning in Language Models via Thalamically Routed Cortical Columns"*, `arXiv:2602.22479`.
- **Architecture (Directly Relevant to `ai-playground`!):** A decoder-only LLM backbone composed of three biological subsystems:
  1. **Modular Cortical Columns:** Localize fast plasticity inside specialized columns while preserving a stable core.
  2. **Thalamic Modulatory Router:** Dynamically routes inter-column attention queries conditioned on causal state.
  3. **Hippocampal Pathway:** Performs surprise-gated episodic writing and online replay consolidation (directly implementing [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md)).
- **Results:** On sequential continual language streams (**C4 -> WikiText-103 -> GSM8K**), TRC² outperformed continual-learning-adapted Transformers, Mamba, MoE, and DeepSeek baselines with substantially lower cumulative forgetting and competitive throughput. *(Caveat: early 2026 result still awaiting independent large-scale 7B–70B replication.)*

### C. PyTorch Prototyping Libraries
- **`neuroSush`** (`github.com/soroushdeimi/neuroSush`): PyTorch GPU library combining SNNs (LIF/AdEx/STDP), HTM primitives (SDRs, Spatial Pooler, Temporal Memory, grid cells, NMDA active dendrites), and Predictive Coding layers. Great exploratory sandbox, though lacks large-scale ML benchmarks.
- **`torchdendrite`** (`github.com/sandialabs/torchdendrite`): Sandia National Labs' PyTorch dendritic layer library compatible with PyTorch and `snnTorch`.

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations |
| :--- | :--- |
| - **Native PyTorch / GPU:** Drop-in compatible with our modular `ai_playground/lib/` interfaces.<br>- **Strong continual learning:** Active dendrites (`91.6%` on 100 tasks) and TRC² directly address catastrophic forgetting.<br>- **Clear transparency:** Dendritic gating (`max_j(u_j^T c)`) and $k$-WTA are ~30 lines of explicit PyTorch math. | - **Scale gap:** Most dANN benchmarks remain on MNIST/CIFAR/MT10; frontier LLM scaling is early.<br>- **Unstructured sparsity penalty:** Fine-grained branch masks underutilize dense NVIDIA Tensor Cores unless structured into block-sparse kernels.<br>- **Hybrid learning rule:** Most of these still use backpropagation (not pure local Hebbian plasticity). |

---

## Connected Notes

- **Area Map:** [MOC — Neocortex and Cortical Columns](MOC-neocortex.md)
- **Biological Mechanism:** [Universal Cortical Algorithm](universal-cortical-algorithm.md) | [HTM and Active Dendrites](htm-and-active-dendrites.md)
- **Sparse Memory & Recurrence in LLMs:** [Sparse and Looped Architectures](../03-brain-like-and-online-llms/sparse-and-looped-architectures.md) | [The Dragon Hatchling (BDH)](../03-brain-like-and-online-llms/dragon-hatchling-bdh.md)
- **Fast + Slow Memory Systems:** [Complementary Learning Systems](../02-local-and-biological-learning/complementary-learning-systems.md)
- **Building Dendritic/Columnar Blocks in `ai-playground`:** [Testing Cortical Generality](../05-experiments-and-roadmap/testing-cortical-generality.md)
