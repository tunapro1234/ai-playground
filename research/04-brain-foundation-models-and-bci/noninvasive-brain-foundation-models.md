---
title: "Non-Invasive Brain Foundation Models (EEG, fMRI, iEEG)"
tags: [eeg, fmri, ieeg, brain-foundation-models, labram, brain-jepa, cbramod, mindeye2, popt]
aliases: ["LaBraM", "BrainLM", "CBraMod", "EEGPT", "Brain-JEPA", "MindEye2", "PopT", "NeuroSTORM"]
pillar: 04-brain-foundation-models-and-bci
status: active
updated: 2026-12-27
---

# Non-Invasive Brain Foundation Models (2023–2026)

> [!TIP] Plain-English Intuition
> Because putting an EEG cap on someone's head or scanning them in an MRI requires no surgery, hospitals and universities have accumulated tens of thousands of hours of public recordings. Between 2023 and 2026, researchers turned these recordings into self-supervised "foundation models"—learning how brain waves and blood-flow maps behave in general so that small downstream tasks need far fewer labeled examples.

---

## Major Models at a Glance

| Model & Venue | Modality | How It Tokenizes the Brain | Core Architecture & Pretraining | Open-Source Repo |
| :--- | :---: | :--- | :--- | :--- |
| **BIOT** (Yang et al., *NeurIPS 2023*) | EEG / ECG | Slices every channel into fixed patches and flattens them into one "biosignal sentence" so mismatched channel counts still work. | Linformer-style Transformer; contrastive + supervised pretraining on large clinical EEG/sleep corpora. | `ycq091044/BIOT` |
| **LaBraM** (Jiang et al., *ICLR 2024*) | Scalp EEG | Chops ~2,500 hrs of EEG into 1-second patches, maps them to discrete "brain tokens" via a neural tokenizer. | Transformer trained to predict masked frequency/spectrum tokens across ~20 datasets. | `935963004/LaBraM` |
| **BrainLM** (Ortega Caro et al., *ICLR 2024*) | fMRI | Brain parcel time-series from ~6,700 hrs of UK Biobank & HCP scans. | Masked Transformer forecasting future brain-network trajectories and clinical traits (age, PTSD risk). | `vandijklab/BrainLM` |
| **MindEye2** (Scotti et al., *ICML 2024*) | 7T fMRI | Pretrains a shared brain-to-image model across 7 subjects, then fits a tiny personal alignment ridge layer. | Maps fMRI directly into **CLIP** image-text space + diffusion prior. Reconstructs recognizable photos from **just 1 hour** of fMRI (~84% retrieval on NSD, down from 40 hrs). | `MedARC-AI/MindEyeV2` |
| **Brain-JEPA** (Dong et al., *NeurIPS 2024 Spotlight*) | fMRI | 450 functional parcels (`schaefer400_tians3`) positioned via **functional connectivity gradients** instead of raw 3D coordinates. | Applies [JEPA](../03-brain-like-and-online-llms/jepa-and-world-models.md) latent-space prediction (spatiotemporal block masking) to fMRI—avoiding noisy raw-voxel reconstruction. | `Eric-LRL/Brain-JEPA` |
| **EEGPT** (Wang et al., *NeurIPS 2024*) | Scalp EEG | 64-sample patches @ 256 Hz (`stride=32`) + 4 summary tokens per patch + channel embeddings. | ~10M-param decoupled spatial-temporal Transformer. **Dual objective:** masked reconstruction + latent spatiotemporal alignment to resist low SNR. | `BINE022/EEGPT` |
| **CBraMod** (Wang et al., *ICLR 2025*) | Scalp EEG | Separates spatial electrode layout from temporal patch sequences. | "Criss-cross" Transformer applying parallel spatial and temporal attention; strong cross-dataset transfer. | `wjq-learning/CBraMod` |
| **PopT** (Chau, Wang et al., *ICLR 2025 Oral*) | iEEG / sEEG | Stacks a spatial aggregator on top of **frozen per-channel temporal encoders** (BrainBERT, Chronos) + 3D sinusoidal $(X,Y,Z)$ electrode coordinates. | 6-layer Transformer with ensemble + channel masking. Handles sparse, arbitrary surgical electrode layouts; matches full-data baselines with **<500 labels**. | `czlwang/PopulationTransformer` |
| **NeuroSTORM** (CUHK AIM, 2025 / *Nat. Biomed. Eng.*) | 4D Volumetric fMRI | Direct 4D MNI152 brain volumes ($96^3 \times 20$ frames) across **28.65M frames / 50,000+ subjects**. | **Shifted Scanning Mamba** ($O(N)$ state-space backbone) + masked autoencoding + task prompts, dodging quadratic Transformer cost on 4D voxels. | `CUHK-AIM-Group/NeuroSTORM` |

---

## Key Architectural Lessons Across These Models

1. **Handling Variable Sensor Layouts Is Half the Battle:** Unlike a fixed camera grid, every EEG cap or surgical patient has different channels in different places. Successful models solve this either with **3D coordinate embeddings** ([UBM](meta-brain-models.md), **PopT**), **functional gradient coordinates** (**Brain-JEPA**), or **channel-flattened sentences** (**BIOT**).
2. **Latent Prediction Beats Raw-Signal Reconstruction Under Noise:** Raw EEG and fMRI are dominated by biological noise (heartbeats, breathing, muscle tension). Models that predict in **abstract latent space** (**Brain-JEPA**, **EEGPT**'s dual alignment, **UBM**'s stimulus alignment) avoid wasting capacity memorizing noise—the exact same insight driving [JEPA and World Models](../03-brain-like-and-online-llms/jepa-and-world-models.md).
3. **Shared Alignment Bridges Slash Personal Calibration:** **MindEye2** proved that pooling brains into a shared latent space cuts personal calibration time by **40x** (40 hours -> 1 hour).

---

## Honest Reality Check: Pros & Cons

| What Actually Works Well Today | Hard Physical & Practical Limits |
| :--- | :--- |
| - **Broad brain-state classification:** Sleep staging, epileptic seizure detection, drowsiness/attention monitoring.<br>- **Low-data regimes:** Pretraining shines when a new clinical or BCI study has <500 labeled trials.<br>- **Semantic gist in MRI:** Decoding *what category/scene* someone sees inside a 7T MRI scanner.<br>- **Accessible solo benchmarks:** Libraries like `MOABB` and `Braindecode` let anyone run EEGPT/BIOT/LaBraM on a single GPU. | - **The skull is a low-pass spatial blur filter:** Scalp EEG smears electrical activity over centimeters; high-speed open-vocabulary speech decoding remains out of reach via scalp EEG alone.<br>- **Modest margins on rich labeled datasets:** Independent benchmarks show giant EEG foundation models often beat small classical CNNs (like EEGNet) by only **<1%–2%** when ample task labels exist.<br>- **Fixed 1-second patch blind spots:** Coarse patch tokenization can miss sharp millisecond-scale transient bursts.<br>- **Cross-subject drop:** Zero-shot transfer to a brand-new skull/brain still degrades without brief personal calibration. |

---

## Connected Notes

- **Area Map:** [MOC — Brain Foundation Models & BCI](MOC-brain-models-and-bci.md)
- **Meta's Cross-Device Unifier:** [Meta FAIR Brain Foundation Models](meta-brain-models.md)
- **When You Bypass the Skull:** [Invasive BCIs and Spike-Level Foundation Models](invasive-bci-and-spike-models.md)
- **Latent Prediction Theory:** [JEPA and World Models](../03-brain-like-and-online-llms/jepa-and-world-models.md)
- **How These Align to LLMs:** [Brain-AI Alignment and Hook-In Architecture](brain-ai-alignment-and-hooks.md)
