---
title: "Invasive BCIs and Spike-Level Foundation Models"
tags: [invasive-bci, spikes, braingate, neuralink, synchron, poyo, ndt3, speech-bci]
aliases: ["Invasive BCI", "POYO", "NDT3", "BrainGate", "Neuralink", "Speech Neuroprosthesis"]
pillar: 04-brain-foundation-models-and-bci
status: active
updated: 2026-12-27
---

# Invasive BCIs and Spike-Level Foundation Models (2024–2026)

> [!TIP] Plain-English Intuition
> Once electrodes sit directly on the brain surface or inside cortex—skipping the blurry skull—the signal becomes dramatically clearer. Between 2024 and 2026, combining surgical implants with modern Transformers and LLMs turned brain-to-speech and cursor control from fragile lab demos into real, multi-year daily communication tools for paralyzed patients.

---

## 1. Clinical Breakthroughs in Human Invasive BCIs (2024–2026)

### High-Accuracy Speech & Multi-Year Independent Home Use
- **UC Davis / BrainGate (*NEJM*, 2024 — Card et al.):** Using 256 microelectrodes in the speech-motor cortex of a man with ALS, decoded attempted speech across a **125,000-word vocabulary at 97.5% accuracy**, sustained across **8.4 months** of self-paced conversation with fast calibration.
- **Independent Multi-Year Home Use (*Nature Medicine*, 2026 — Brandman & Stavisky group):** Demonstrated long-term, researcher-free daily home use of an intracortical speech BCI, communicating millions of words across thousands of hours.

### Breaking the Latency Barrier: Instantaneous Brain-to-Voice (2025)
Older speech implants worked like texting—finish a sentence, pause, wait for text. Two landmark 2025 studies achieved **real-time continuous voice synthesis**:
- **UCSF / UC Berkeley (*Nature Neuroscience*, 2025 — Littlejohn et al.):** Flexible surface ECoG grid + streaming neural network decoding **80-millisecond slices** continuously into synthesized speech in the user's pre-injury voice.
- **UC Davis / BrainGate (*Nature*, 2025 — Wairagkar et al.):** 256 microelectrodes binned at **10-millisecond resolution** through a causal Transformer generating **instantaneous brain-to-voice audio**—preserving pitch, emphasis, intonation, and even allowing the user to hum/sing melodies live.

### Silent "Inner Speech" + Mental Privacy Lock
- **Stanford / BrainGate (*Cell*, 2025 — Kunz et al.):** Paralyzed users did not even need to physically attempt moving mouth/throat muscles. Purely imagined **inner speech** produced decodable motor-cortex patterns (**74–86% accuracy** on smaller vocabularies; 26–54% WER on large open vocabularies).
- **Mental Password:** To protect private thoughts, the team added an imagined unlock phrase (*"chitty chitty bang bang"*), detected at **>98% accuracy** so the decoder remains muted until intentionally unlocked.

### Commercial & Endovascular Programs
- **Neuralink (2024–2026):** Wireless, robot-inserted flexible microelectrode threads. Reached **21 implanted participants globally** by early 2026 (including UK GB-PRIME trial) and received FDA approval for its first U.S. pivotal study (**LINK Pivotal Study**) in late 2026. Cursor control surpassed **8.0 bits/sec** (approaching standard hand-mouse ~10 BPS), even after software adapted to early thread retraction. Granted FDA Breakthrough status for its **VOICE** speech trial.
- **Synchron (Stentrode):** Threads a stent-like electrode mesh through the **jugular vein** into a blood vessel beside motor cortex—avoiding open-skull craniotomy. Lower signal bandwidth than penetrating needles, but integrated natively into Apple iPhone, iPad, and Vision Pro. *(Late 2026: temporarily paused 2nd-gen enrollment to redesign an internal connecting lead bottleneck.)*

### How LLMs Power Speech BCIs
Raw motor-cortex decoders frequently confuse similar articulations (e.g., *"p"* vs. *"b"*). Running a **language model on top of the neural decoder** acts as a contextual constraint—re-ranking candidate phoneme sequences by grammatical and conversational probability and slashing word error rates. Newer 2025–2026 systems also test end-to-end audio-LLMs mapping neural states directly to rich speech tokens (capturing tone and prosody).

---

## 2. Spike-Level Brain Foundation Models (POYO & NDT)

Unlike scalp EEG, surgical microelectrodes record **individual neuron spikes**—and the exact neurons sitting next to an electrode tip change from week to week (and are completely different between patients). Two foundation-model families solved this:

### POYO & POYO+ (Azabou, Dyer et al., *NeurIPS 2023* / *ICLR 2025*)
- **Core Idea — Spike-Level Tokenization:** Instead of fixing a rigid neuron-by-time matrix, **every individual spike is a token** carrying a learnable unit embedding + continuous timestamp encoded via Rotary Position Embeddings (RoPE).
- **Backbone:** A **PerceiverIO** cross-attention architecture compresses arbitrary spike streams from different sessions, brain regions, or animals into a fixed latent bottleneck.
- **POYO+ (2025):** Extends to multi-task, multi-region, and multi-modal (spikes + calcium imaging) decoding (`github.com/neuro-galaxy/torch_brain`).

### NDT2 & NDT3 — Neural Data Transformer (Joel Ye et al., CMU/Pitt, *NeurIPS 2023* & *2025*)
- **NDT2:** Multi-context masked autoencoder across sessions and subjects (`github.com/joel99/context_general_bci`).
- **NDT3 (2025):** Flat **causal autoregressive Transformer** (**45M and 350M** parameter checkpoints; `github.com/joel99/ndt3`) processing a unified stream of neural spikes, task phase, and reward tokens for **real-time closed-loop control**.
- **Scale & Crucial Scaling Lesson:** Pretrained on **2,000 hours** across **30+ monkeys and humans (~10 labs)**. Excels in few-shot adaptation (<1.5 hours of new data), *but* documented empirical **scaling saturation** caused by hardware heterogeneity and narrow, repetitive lab tasks—proving that raw parameter scaling alone hits a wall without diverse behavioral data.

---

## Trade-Offs (Pros & Cons)

| Strengths | Limitations & Risks |
| :--- | :--- |
| - **Real clinical performance:** 97.5% open-vocabulary speech, 10–80 ms streaming voice, near-mouse cursor speeds.<br>- **True single-neuron access:** Enables spike-level foundation models (POYO+, NDT3) and fine-grained neural manifold tracking.<br>- **Natural LLM synergy:** Speech motor patterns align cleanly with phoneme/word language priors. | - **Surgical risk & hardware longevity:** Infection, tissue scarring (gliosis), thread/wire drift, and limited implant lifespan.<br>- **Drift & non-stationarity:** Individual neuron tuning shifts across hours and weeks, demanding [co-adaptive recalibration](brain-ai-alignment-and-hooks.md).<br>- **LLM over-correction hazard:** A strong LLM prior can turn noisy intent into fluent, confident hallucinations the user never meant to say. |

---

## Connected Notes

- **Area Map:** [MOC — Brain Foundation Models & BCI](MOC-brain-models-and-bci.md)
- **Non-Invasive Counterparts:** [Non-Invasive Brain Foundation Models](noninvasive-brain-foundation-models.md)
- **Solving Drift & Closing the Loop:** [Brain-AI Alignment and Hook-In Architecture](brain-ai-alignment-and-hooks.md)
- **Online Adaptation in AI:** [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md)
- **Solo Benchmarking on Spike Drift (FALCON):** [Roadmap to Brain Integration](../05-experiments-and-roadmap/roadmap-to-brain-integration.md)
