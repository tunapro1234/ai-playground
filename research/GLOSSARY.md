---
title: "Plain-English Glossary of NeuroAI, Cortical & BCI Terms"
tags: [glossary, reference, plain-english]
aliases: ["Glossary", "Terms"]
pillar: root
status: active
updated: 2026-12-28
---

# Plain-English Glossary

> [!TIP] Plain-English Rule
> Every technical term used across this vault is explained here in everyday language—no assumed neuroscience degree or ML acronym knowledge required.

---

## Neocortex & Cortical Column Terms

- **Active Dendrites:** In standard AI, a neuron simply sums all inputs together. In real brains, input branches (**dendrites**) act like mini-detectors: if enough related signals arrive on the *same* branch, it triggers a local spike that primes the neuron to expect what is coming next. See [HTM and Active Dendrites](01-neocortex-and-cortical-columns/htm-and-active-dendrites.md).
- **Apical vs. Basal Dendrites:** Pyramidal neurons in cortex have two main antenna zones. **Basal** branches (near the cell body) mostly receive raw bottom-up sensory inputs; the tall **apical tuft** (reaching up to Layer 1) receives top-down expectations and context from higher brain regions. See [Universal Cortical Algorithm](01-neocortex-and-cortical-columns/universal-cortical-algorithm.md).
- **BAC Firing (Backpropagation-Activated Calcium Firing):** A biological coincidence detector. When bottom-up sensory input fires the neuron *at the same moment* top-down expectation arrives at the apical tuft, the neuron switches from a single spike to a rapid **burst**—binding sensation with context.
- **Bursting (in HTM):** When a cortical minicolumn receives an *unexpected* input (no cell inside it predicted it), **all cells in that column fire at once**. This signals surprise/anomaly and triggers local learning.
- **Cortical Column / Minicolumn:** A tiny vertical cylinder of ~80–100 neurons spanning the 6 layers of the neocortex that share roughly the same sensory input patch. Jeff Hawkins and Vernon Mountcastle proposed these columns repeat a similar core circuit across the whole cortex.
- **Grid Cells & Reference Frames:** Neurons that act like an internal GPS grid, tracking *where* a sensor or feature sits relative to an object or concept. Central to [Thousand Brains Theory](01-neocortex-and-cortical-columns/thousand-brains-and-monty.md).
- **Heterarchy:** Unlike a strict pyramid hierarchy (bottom -> middle -> top), a heterarchy lets cortical columns send signals sideways, upward, and downward flexibly so any column can act as a parent or child depending on context.
- **Sparse Distributed Representation (SDR):** A long binary vector where only **~1%–5% of bits are 1** and the rest are 0. Meaning is spread across the active bits, giving huge capacity, noise tolerance, and natural resistance to memory interference.

---

## Learning Rules & Memory Terms

- **Backpropagation (BP / BPTT):** The standard algorithm that trains modern AI. After making a prediction, an "external teacher" calculates the exact error at the output and sends mathematical gradients backward layer-by-layer (and backward through time in BPTT) to adjust every weight. Powerful on GPUs, but biologically implausible because real synapses only see local signals.
- **Catastrophic Forgetting:** When a neural network learns a new task or new fact and abruptly destroys what it previously knew because new weight updates overwrite old weights.
- **Complementary Learning Systems (CLS):** The brain's two-speed solution to catastrophic forgetting: a fast-learning **hippocampus** records new episodes immediately without overwriting old knowledge, and during **sleep replay** gradually teaches the slow-learning **neocortex**. See [Complementary Learning Systems](02-local-and-biological-learning/complementary-learning-systems.md).
- **Delta Rule:** An error-correcting online write rule: before writing a new value for a key into memory, subtract what memory currently predicts for that key (`new = old + lr * (target - current_prediction) * key^T`). Used in [Gated DeltaNet and RWKV-7](03-brain-like-and-online-llms/online-and-test-time-learning.md).
- **Eligibility Trace:** A short-lived local chemical "memory tag" left at a synapse that recently fired. If a reward or error signal arrives a second later, only synapses with an active tag get updated. Core to [e-prop and Three-Factor Rules](02-local-and-biological-learning/hebbian-stdp-and-three-factor.md).
- **Fast Weights vs. Slow Weights:** **Slow weights** store permanent general knowledge learned offline across huge datasets. **Fast weights** are temporary, rapidly changing weights that adapt on the fly while reading a single document or interacting in a single session.
- **Free Energy Principle (FEP) / Active Inference:** Karl Friston's unified theory that living brains survive by minimizing **surprise** (prediction error)—either by updating their internal model of the world (perception/learning) or by taking actions that make the world match their expectations. See [Predictive Coding and the Free Energy Principle](02-local-and-biological-learning/predictive-coding-and-free-energy.md).
- **Hebbian Learning:** *"Neurons that fire together, wire together."* A purely local rule where the connection between two neurons strengthens whenever one helps trigger the other—no global teacher needed.
- **Predictive Coding (PC):** A brain-inspired architecture where higher layers continuously predict what lower layers should see, and only the **prediction error** (the unexpected leftover) travels upward to update internal states and local weights.
- **STDP (Spike-Timing-Dependent Plasticity):** A biological timing rule: if Neuron A fires *just before* Neuron B (causing it), the synapse strengthens; if A fires *after* B, it weakens.
- **Test-Time Training (TTT):** Instead of freezing model weights after training, the model runs fast mini gradient-descent updates on its own weights *while reading new input at inference time*. See [Online and Test-Time Learning](03-brain-like-and-online-llms/online-and-test-time-learning.md).
- **Noisy-TV Problem:** When an online learner is driven by raw surprise (prediction error), random unpredictable noise (like TV static) produces maximum error and hijacks memory writes. See [Surprise, Neuromodulation, and the Noisy-TV Problem](02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md).
- **Learning Progress (`LP_info`):** Measuring whether an online update actually *reduces* out-of-sample error without merely flattening output probabilities toward uniform noise—distinguishing genuinely learnable domains from static.
- **Effective Rank (`eRank`):** A spectral measure (Roy–Vetterli entropy of singular values) revealing how many independent directions a hidden layer or fast-weight matrix is truly using; catches **Silent Rank Collapse** where a matrix shrinks to a 1D unigram bias. See [Middle-Layer Grafting and Latent Thinking](03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md).
- **AlphaEdit Null-Space Projection:** Projecting online memory writes orthogonally to the principal feature directions of old knowledge so new facts can be written with minimal catastrophic forgetting.

---

## Brain-Like LLMs & World Model Terms

- **JEPA (Joint Embedding Predictive Architecture):** Yann LeCun's framework that predicts future or missing content inside an **abstract meaning space (latent embeddings)** rather than predicting raw pixels or exact next words—allowing the model to ignore unpredictable surface noise. See [JEPA and World Models](03-brain-like-and-online-llms/jepa-and-world-models.md).
- **Looped / Recurrent-Depth Transformer:** A Transformer that passes its internal representation through the *same* shared block multiple times before answering—giving the model variable "thinking time" for harder inputs, like recurrent loops in cortex. See [Sparse and Looped Architectures](03-brain-like-and-online-llms/sparse-and-looped-architectures.md).
- **Monosemanticity:** When a single artificial neuron responds cleanly to *one* understandable concept (like "currencies" or "questions") rather than a tangled mix of unrelated concepts. Naturally emerges in very sparse networks like [BDH](03-brain-like-and-online-llms/dragon-hatchling-bdh.md).
- **Representation Collapse:** A classic failure mode in latent-space learning (like JEPA) where the encoder cheats by mapping *every* input to the exact same constant vector, making prediction error trivially zero while destroying all information.
- **Spiking Neural Network (SNN):** A network whose neurons accumulate membrane voltage over time and emit discrete `0/1` electrical spikes only when crossing a threshold—mimicking event-driven biological firing. See [LLM Conversion and SpikingBrain](03-brain-like-and-online-llms/llm-conversion-and-spikingbrain.md).

---

## Brain Foundation Models & BCI Terms

- **Co-Adaptation:** In a real brain-computer interface, both sides learn simultaneously: the human brain adapts its neural patterns to control the device, while the AI decoder continuously updates to track shifting brain signals. See [Brain-AI Alignment and Hooks](04-brain-foundation-models-and-bci/brain-ai-alignment-and-hooks.md).
- **EEG / MEG / fMRI / iEEG / sEMG:**
  - **EEG:** Electrical sensors on the scalp (cheap, portable, fast, but blurred by the skull).
  - **MEG:** Huge magnetically shielded scanner reading brain magnetic fields (fast and clearer through the skull, not portable).
  - **fMRI:** Hospital MRI tracking blood oxygen (sharp 3D map, but ~5-second lag).
  - **iEEG / ECoG:** Surgical electrode sheets on or inside the brain (fast and very clean).
  - **sEMG:** Wristband reading motor-nerve electrical signals in forearm muscles (~100x cleaner than scalp EEG, non-invasive).
- **ErrP (Error-Related Potential):** An automatic electrical "oops!" spike the human cortex emits ~0.5 seconds after seeing a computer make an unintended mistake—used as a free reward signal for self-correcting BCIs.
- **Neural Manifold:** Although thousands of neurons fire simultaneously, their collective activity moves along a much simpler, low-dimensional geometric path (a manifold). Aligning manifolds lets an AI decoder keep working across days even as individual neurons drift.
- **Representational Alignment:** Measuring how closely the internal geometric "meaning map" inside an AI model's hidden layers matches the activity geometry inside human cortex (typically peaking in the **middle layers** of LLMs and vision models).

---

## Connected Notes

- **Vault Home:** [INDEX](INDEX.md)
- **Pillars:** [01 Neocortex](01-neocortex-and-cortical-columns/MOC-neocortex.md) | [02 Local Learning](02-local-and-biological-learning/MOC-local-learning.md) | [03 Brain-Like LLMs](03-brain-like-and-online-llms/MOC-brain-like-llms.md) | [04 Brain Models & BCI](04-brain-foundation-models-and-bci/MOC-brain-models-and-bci.md) | [05 Experiments](05-experiments-and-roadmap/MOC-experiments.md)
