---
title: "Meta FAIR Brain Foundation Models (UBM, TRIBE v2, Brain2Qwerty v2)"
tags: [meta-fair, ubm, tribe-v2, brain2qwerty, brain-foundation-models, emg]
aliases: ["Universal Brain Model", "TRIBE v2", "Brain2Qwerty", "Meta Brain Models"]
pillar: 04-brain-foundation-models-and-bci
status: active
updated: 2026-12-27
---

# Meta FAIR Brain Foundation Models (2025–2026)

> [!TIP] Plain-English Intuition
> Meta's Brain & AI research team (led by Jean-Remi King and Hubert Banville) built the closest thing neuroscience has to "GPT for brain signals." Instead of training separate tiny decoders for every scanner and every volunteer, their **Universal Brain Model (Dec 2026)** translates recordings from *five different brain-scanning technologies* into one shared language—and aligns that language directly with existing text, speech, and vision AI models.

---

## 1. Universal Brain Model (UBM) — December 2026

- **Paper:** *Universal Brain Model: scaling a single architecture across recording devices* (Banville, d'Ascoli, King et al., Meta FAIR, Dec 2026, `arXiv:2612.34411`).
- **Companion Benchmark:** *NeuralBench* (`arXiv:2605.08495`) — **74 standardized neuroscience tasks** across sleep staging, seizure detection, visual retrieval, motor control, and language/speech decoding across all five recording modalities.
- **Scale:** Pretrained on **113,000 hours** of public human brain recordings pooled from **526 studies** and **35,000+ individuals**.

### How UBM Works Under the Hood
1. **Device-Specific Input Adapters:** Different devices speak at wildly different speeds and resolutions, so UBM converts each stream into uniform space-time tokens before handing them to one shared Transformer:
   - *Fast electrical/magnetic devices (EEG, MEG, iEEG):* 0.5-second windows per sensor, processed by convolutional encoders.
   - *Slow blood-flow devices (fMRI, fNIRS):* 2.0-second windows per anatomical brain region (e.g., Glasser cortical parcels) or sensor pair, mapped via linear projections.
2. **3D Anatomical Positioning:** Every sensor or brain region gets fixed **Fourier spatial embeddings** derived from its 3D coordinates in standardized **MNI brain space**, plus sinusoidal relative-time embeddings. This is how one backbone handles mismatched headsets and different people.
3. **Dual Training Objective:**
   - **75% Masked Autoencoding:** Hide three-quarters of the brain tokens and force the Transformer to reconstruct them (MSE loss).
   - **Multimodal AI Alignment:** Whenever recordings include what the person saw, heard, or read, UBM simultaneously predicts frozen features from **Llama-3.2-3B** (text), **Wav2Vec-BERT 2.0** (speech/audio), and **DINOv2** (images/video) using MSE, symmetric contrastive loss, and classification losses.

### Model Family & Consumer GPU Feasibility

| Checkpoint | Layers | Width | Core Encoder Params | Total Params (w/ Adapters) | Fits on 8–12 GB GPU? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `universal-brain-xtiny` | 6 | 128 | ~1.6M | ~46M | Easily |
| `universal-brain-tiny` | 12 | 192 | ~5.3M | ~50M | Easily |
| `universal-brain-small` | 12 | 384 | ~21M | ~66M | Easily |
| `universal-brain-base` | 12 | 768 | ~85M | ~130M | Yes (bf16/fp16) |
| `universal-brain-large` | 24 | 1024 | ~308M | ~354M | Inference / LoRA yes |

- **Result:** Ranked **#1 overall on every recording device** across NeuralBench (beating 60 baselines) and showed smooth scaling laws as parameters increased.
- **Open-Source Status:** Code under MIT (`github.com/facebookresearch/universal-brain`); weights up to `base` (85M) on Hugging Face (`facebook/universal-brain-base`) under **CC BY-NC 4.0** (non-commercial research only; not clinically cleared).

---

## 2. TRIBE v2 — May 2026 ("Digital Twin of the Cortex")

- **Paper:** *A foundation model of vision, audition, and language for in-silico neuroscience* (d'Ascoli, Rapin, Benchetrit, King et al., May 2026, `arXiv:2605.04326`).
- **Direction:** **Encoding (Stimulus -> Brain)** — the exact mirror image of decoding. You feed in a movie with sound and dialogue; TRIBE v2 predicts how ~**70,000 brain locations** (~20,484 cortical surface vertices in `fsaverage5` + subcortical voxels) will light up in an fMRI scanner.
- **Architecture:**
  1. Three frozen AI encoders aligned onto a common 2 Hz timeline: **[V-JEPA 2](../03-brain-like-and-online-llms/jepa-and-world-models.md)** (`ViT-G`, 1,408-d video features), **Wav2Vec-BERT 2.0** (1,024-d audio), and **Llama-3.2-3B** (3,072-d rolling text context).
  2. A shared temporal Transformer that fuses the three senses and models the ~5-second blood-flow (hemodynamic) delay.
  3. Subject/cortical mapping heads predicting brain responses at 70x higher spatial resolution than TRIBE v1 (1,000 parcels).
- **Scale & Result:** Trained on **1,000+ hours of fMRI from 720+ people**. Exhibits log-linear scaling without plateau, beats classical linear encoders by 2x–3x, and generalizes **zero-shot** to new people and unseen languages.
- **Open-Source:** `github.com/facebookresearch/tribev2` and `huggingface.co/facebook/tribev2` (CC BY-NC 4.0; requires Llama-3.2 access).

---

## 3. Brain2Qwerty v1 (2025) & v2 (Mid-2026)

- **Goal:** Non-invasive **brain-to-text** decoding while healthy volunteers type sentences inside a 306-channel cryogenic MEG scanner (or EEG cap).
- **v1 -> v2 Leap:**
  - *v1* required knowing exact keypress timestamps to slice the signal: ~**32% Character Error Rate (CER)** on MEG (19% best subject) vs. ~**67% CER** on scalp EEG—a vivid proof of how severely the skull blurs electrical waves compared to magnetic fields.
  - *v2* drops keypress slicing completely to decode **continuous, unsegmented sentences**: convolutional spatiotemporal encoder -> Conformer/Transformer character detector -> Aligner + fine-tuned LLM.
- **Scale & Accuracy:** ~10x more data per subject (~22,000 sentences / ~10 hours across 9 participants). Reached **~61% average word accuracy (39% WER)** and **78% word accuracy (22% WER)** on the top participant (nearly half of sentences decoded with at most 1 word error).
- **Open-Source & Reality Check:** Code at `github.com/facebookresearch/brain2qwerty` (`v1` dataset public; `v2` dataset embargoed pending review). Reads active typing/language motor execution—not passive private thoughts—and requires a multi-ton magnetically shielded lab room.

---

## 4. Brain Perception Decoder (Dec 2026) & Wrist Surface-EMG (*Nature* 2025)

- **Brain Perception Decoder (Dec 2026):** Built atop UBM. Takes 30 seconds of continuous fMRI while a subject watches TV episodes (*Friends* / Courtois NeuroMod) and reconstructs **video, audio, and spoken dialogue simultaneously** by mapping UBM latents into generative AI meaning spaces. Captures the **semantic gist** (who is talking, scene mood/action) rather than literal pixels or verbatim quotes.
- **Meta CTRL-labs Surface-EMG Wristband (*Nature* 2025):** Reads motor-nerve electrical signals at the forearm wrist instead of through the skull (~100x higher SNR than scalp EEG). Open-sourced hundreds of hours of 2 kHz data (`emg2qwerty`, `emg2pose`, `facebookresearch/generic-neuromotor-interface`), enabling zero-calibration cross-user typing and hand-pose control—currently the most practical consumer neural interface.

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations & Risks |
| :--- | :--- |
| - **Unified cross-device representation:** UBM eliminates fragmented single-device silos and fits on consumer GPUs (1.6M–85M).<br>- **Virtual neuroscience:** TRIBE v2 lets solo researchers test brain-alignment hypotheses *in silico* without owning an MRI scanner.<br>- **Clear scaling laws:** More data and bigger models consistently improve neural decoding and encoding. | - **Non-commercial licenses:** UBM and TRIBE v2 weights are CC BY-NC 4.0 and not clinically approved.<br>- **Hardware wall remains:** MEG requires shielded rooms; fMRI has a ~5 s delay; scalp EEG remains noisy.<br>- **Generative hallucination:** Decoders coupled to LLMs or video generators can invent plausible details the user never thought or saw. |

---

## Connected Notes

- **Area Map:** [MOC — Brain Foundation Models & BCI](MOC-brain-models-and-bci.md)
- **Other Non-Invasive Models:** [Non-Invasive Brain Foundation Models](noninvasive-brain-foundation-models.md)
- **Why Middle-Layer Alignment Works:** [Brain-AI Alignment and Hook-In Architecture](brain-ai-alignment-and-hooks.md)
- **Video World Model Used in TRIBE v2:** [JEPA and World Models](../03-brain-like-and-online-llms/jepa-and-world-models.md)
- **How We Can Use UBM/TRIBE v2 in `ai-playground`:** [Roadmap to Brain Integration](../05-experiments-and-roadmap/roadmap-to-brain-integration.md)
