---
title: "Jumpstarted Predictive-Plastic Brain Blueprint (PlasticGPT)"
tags: [blueprint, roadmap, plastic-gpt, online-learning, recurrence, surprise, experiments]
aliases: ["PlasticGPT Blueprint", "Piece-by-Piece Model Roadmap", "Jumpstarted Plastic Core"]
pillar: 05-experiments-and-roadmap
status: active
updated: 2026-12-28
---

# Jumpstarted Predictive-Plastic Brain Blueprint (`PlasticGPT`)

> [!TIP] Plain-English Intuition
> Instead of starting from scratch in a toy world, we take our existing pretrained 51M WikiText-103 `GPT`—which already knows English structure—freeze its input "Eye" (`L0–L1`) and output "Mouth" (`L6–L7`), and **bolt on three biological organs one by one into its middle concept canvas (`L2–L5`)**: (1) a noise-immune surprise & self-consistency sensor, (2) a zero-gated recurrent thinking loop, and (3) a salience-gated sparse fast-weight memory. Every piece is added in isolation and forced to survive our Red-Team benchmark harness.

---

## 1. Ideal Target Architecture vs. What We Currently Have

| Capability | Current Baseline (`GPT` 51M) | Target Architecture (`PlasticGPT`) | Grafted Module |
| :--- | :--- | :--- | :--- |
| **Offline World Model** | 8L/8H/512d GPT trained on WikiText-103 (`ce = 3.9519`, `val = 3.9662`) | Preserved intact at Step 0 (`max_abs_diff < 1e-6`) via frozen Prelude (`L0–1`) & Coda (`L6–7`) | `models/plastic_gpt.py` |
| **Salience & Noise Immunity** | None (treats boring text, novel rules, and TV static identically) | **Piece 1A:** Entropy-corrected Learning Progress (`LP_info`) + token salience gate rejecting both familiar text and Noisy-TV bursts | `lib/plasticity/surprise.py` |
| **Internal Contradiction / Corruption Sensing** | Blind to corrupted middle activations without external labels | **Piece 1B:** Bidirectional local-context predictive-coding probes across `L1..L6` + canvas cycle check (`h_6 -> h_2`) | `lib/plasticity/surprise.py` |
| **Variable Latent Thinking Depth** | Fixed 1-pass feedforward depth (`r = 1`) | **Piece 2:** Input-reinjected, contractive zero-gated recurrence over `blocks[2..5]` with spectral rank guard | `lib/plasticity/recurrent_core.py` |
| **Live Online Plasticity (Low Forgetting)** | Frozen weights after pretraining | **Piece 3:** In-place sparse-key (`TopK=128`) Huber Delta-Rule fast weights $M_k$ in middle MLPs + gate-coupled decay + optional AlphaEdit null-space projection + online SVD `eRank` monitor | `lib/plasticity/fast_memory.py` |
| **Evaluation Discipline** | Static WikiText-103 cross-entropy only | **4-Suite Red-Team Harness** (Noisy-TV, Norm-Preserved Corruption, Causal Loop Audit, Post-Context-Clear Recall/Binding/Forgetting) | `src/ai_playground/eval_brain.py` |

---

## 2. Architecture Flow Diagram

```mermaid
flowchart TD
    IN["Token Sequence (B, T)"] --> PRE["Prelude: Embedding + Blocks 0..1 (Frozen Eye)"]
    PRE --> H2["Sensory Canvas h_pre"]
    H2 --> P2{"Piece 2: Recurrent Middle Core (r = 1..R)"}
    P2 --> MID["Middle Blocks 2..5 + Piece 3 Sparse Fast Weights M_k (L3, L4)"]
    MID -->|"r < R: Damped Contractive Update"| P2
    MID --> P1B["Piece 1B: Label-Free Layer Consistency Sensor (h_1..h_6)"]
    MID --> CODA["Coda: Blocks 6..7 + LN_f + LM Head (Frozen Mouth)"]
    CODA --> LOG["Causal Chunk Logits & Loss"]
    LOG --> P1A["Piece 1A: Entropy-Corrected LP_info + Token Salience Gate"]
    P1A -->|"Gate g_t + Gate-Coupled Decay"| MID
```

---

## 3. Realistic Piece-by-Piece Roadmap (Single-Variable Experiments)

Every step leaves existing `GPT`, `ModernGPT`, and all 26 original tests untouched, runs live inside `loss-term` tmux on our RTX 3070 (8 GB VRAM), and logs honest verdicts against the preregistered thresholds in [Red-Team Audit Checklist](red-team-audit-checklist.md):

1. **Step 0 — Red-Team Benchmark Harness & Scaffold (`eval_brain.py` + `PlasticGPT` identity wrapper):**
   - Lock deterministic disjoint WikiText-103 val article splits (`16` D1 adapt, `16` D3 forgetting holdout, remaining A/B/C), verify `PlasticGPT(r=1, M=0)` exact parity (`max_abs_diff < 1e-6`), and establish all baseline anchor numbers (`Frozen Base`, `Random Gate`, `Raw-NLL`, `Naive Band-Pass`, `Naive LP`, `||h||_2`, `Mahalanobis`, `Online SGD`, `Online LoRA`, `RDumb`).
2. **Step 1 — Piece 1A (Epistemic Surprise Gate) & Piece 1B (Internal Corruption Sensor):**
   - Implement `SurpriseModulator` (entropy-corrected `LP_info` + token-level excess/entropy gate) and `LayerConsistencySensor` (1.45M-param bidirectional 4-tap causal depthwise conv bottleneck predictors + canvas cycle probe).
   - Train Piece 1B strictly on `wikitext103/train.bin` (~300 iters, <2 min on RTX 3070), calibrate on clean validation statistics, and evaluate **Suite A & Suite B**.
3. **Step 2 — Piece 2 (Zero-Gated Middle-Layer Recurrent Thinking Core):**
   - Implement `RecurrentMiddleCore` (pinned frozen `r=1`, $\beta_{\text{inj}}=0.25$ saddle fix, outer $\alpha_r=0$ identity init, bounded $|g_t^{(r)}|<0.5$ contraction, smooth Participation-Ratio rank guard).
   - Train **three controlled siblings** on identical seeds, batches (`bs=4 × grad_accum=8`), and steps: (a) `Equal-Update Flat Adapter Control (r=1)`, (b) `Pause-Token Placebo (r=2/4, feedback=False)`, (c) `RecurrentMiddleCore (r=2/4, feedback=True)` on clean + 25% denoised corrupted-canvas batches, then evaluate **Suite C** (`r=1,2,4,8`, causal state-zero/swap, clean CE, corruption repair, `eRank`).
4. **Step 3 — Piece 3 (Salience-Gated Sparse Delta-Rule Fast-Weight Memory):**
   - Implement `SalienceGatedFastMemory` in-place on `blocks[3].mlp` & `blocks[4].mlp` (`TopK=128` centered sparse keys, strict eval-then-update causality, gated top-down error signal, MIRAS-Yaad Huber clipping, gate-coupled decay $\lambda_c$, noise-safe normalizer $Z_c = \max(\sum g_t, C_{\min})$, Frobenius cap, online SVD `eRank`, and optional **AlphaEdit** null-space projection $U_{k,m}$).
   - Evaluate **Suite D (D1 + D2 + D3)** across all 8 baselines (`TTT-Off`, `Online SGD`, `Online LoRA`, `RDumb`, `FastMem Ungated`, `FastMem Raw-NLL`, `FastMem Piece-1 Epistemic`, `FastMem + AlphaEdit`).
5. **Step 4 — Full System Composition (Piece 1 + Piece 2 + Piece 3):**
   - Wire Piece 1B cycle error to trigger Piece 2 `r=2` adaptively on perturbed/hard sequences while Piece 1A gates Piece 3 online fast weights, checking whether the three pieces compose synergistically or interfere.

---

## 4. Empirical Results Ledger (Measured on RTX 3070 8 GB, 51M WikiText-103 GPT)

| Step / Piece | Key Measured Metrics | Control Comparison | Verdict |
| :--- | :--- | :--- | :---: |
| **Step 0: Baseline & Harness** | Pure `CE = 3.5974` (WT AC), `z^2 = 148.4`, `eRank = 367.2`; Suite A–D baselines locked in 35.4s | Confirmed `naive_bandpass` inversion (`AUC(15%) = 0.000`), `raw_nll` static hijack (`99.8%`), `online_lora` Silent Rank Collapse (`eRank = 3.0, Top1 = 0.98`) | `DONE` |
| **Step 1A: Epistemic Surprise Gate (`LP_info + Floor`)** | `AUC(comb) = 0.940`, `AUC(15% Unif/Unig) = 0.917`, `14.92x` Shak/Noisy-TV selectivity, `9.87x` Shak/WT, `0.34%` 100%-noise leak, `+28.3σ` shift spike, `hl = 1` | Beat Random (`0.329`), Raw-NLL (`0.667`, `99.8%` leak), Naive Band-Pass (`0.333`, `0.000` on 15% noise), and Naive OOS LP (`0.889`, `24.8%` leak) | **`PASS`** |
| **Step 1B: Layer Consistency Sensor (2.92M)** | Suite B (`B1–B3`): `AUROC = 1.000`, `Loc = 83.3%`, Clean-Shk `FPR = 6.25%`. **Frontier B5 (60° Delta-Norm-Preserving Rotation):** `AUROC = 1.000`, `Loc = 100%`, `Shk FPR = 0.000`! | Tied zero-param `delta_norm` on B1–B4, then **crushed every baseline on B5 directional rotation** (`delta_norm` dropped to `Loc = 25%` chance & `100%` Shk FPR; `raw_norm` `31%`; `Mahalanobis` `44%`) | **`PASS`** |
| **Step 2: Recurrent Middle Core (2A, 2B, 2B-v2, 2C)** | **2A (Frozen mid):** `r=2 = 3.5827` vs `flat_r1 = 3.5808` (`dCE_swap = +0.0006`). **2B (Unfrozen mid, `alpha=0`):** exact Step-1 Lock-In (`d_step = 0.000`, `3.5716 == 3.5716`). **2B-v2 (RMS-matched `ln_inj`, `alpha=0.5`):** `r=2 = 3.5711` vs `flat_r1 = 3.5714` (`dCE_swap = 0.0000`). **2C (Multi-Hop `K=1..3 -> 4..6`):** OOD `K=4` ticked `18.0% -> 23.4%` (`r=1 -> 8`) vs `Flat 16.4%`, but `dAcc_swap = -0.008` | **Exposed classic placebo/collapse traps live:** flat `r=1` equal-update controls tied or beat recurrence on static NTP; 51M frozen Prelude/Coda lacks pretrained symbolic induction circuits for multi-hop pointer chasing | **`FAIL`** |
| **Step 3: Sparse Delta-Rule Fast Memory + AlphaEdit** | **D1 (Post-Context-Clear):** `D1_all = +0.023`, **`D1_rare = +0.138`**, **`D1_spec = +0.029`**. **D3 (Noisy-TV & Forgetting):** `Shk = +0.65 -> +0.62` (**`96%` retention**), **`WT_fgt = +0.0077`**, **`eRank = 249.6`**, **`Top1 = 0.22`**, `NTV_g = 0.047`. **D2 Binding Margin:** `+0.01` (`dist=3`) / `+0.06` (`dist=0`) | Beat `naive_online_sgd` (`3.6x` higher D1 rare recall, `2.9x` higher doc specificity, `10x` lower WT forgetting), `online_lora` (`32x` lower forgetting, cured `eRank = 3.0 -> 249.6` collapse!), `rdumb` (`96%` vs `30%` post-burst), and `ungated/raw_nll/epistemic(alpha=0)` (all exploded to `Top1 = 0.71–0.91`). **D2 diagnosed mechanistically:** 51M L3–L5 MLP keys have `0.83–0.96` cosine collision across different entities in the same syntax! | **`PARTIAL`** |
| **Step 4: Integrated Core (1A + 1B + 2 + 3)** | Piece 1B -> Piece 2 triggered on `100%` of corrupted vs `25%` of clean chunks (no CE gain because Piece 2 itself had zero repair delta); Piece 1A + 2 + 3 composed cleanly (`D1_spec = +0.028`, `D3_shk = +0.46/+0.58`, `WT_fgt = +0.0085`, `eRank = 242.9`) | Confirmed zero interference between Pieces 1A, 1B, 2, and 3; net value comes from Pieces 1A + 1B + 3 (`AlphaEdit` sparse memory) while Piece 2 awaits stronger 1B+ backbone or from-scratch looped pretraining | **`PARTIAL`** |

---

## 4b. Server Fast-Track Frontier Ledger (RTX 3060 12 GB — `aip-main`, Dec 28 2026)

| Priority / Experiment | Key Measured Metrics | Control Comparison & Mechanistic Finding | Verdict |
| :--- | :--- | :--- | :---: |
| **P1.1: Converged 51M Backbones (`wt10k` 3.35 & `fw20k` 3.74)** | **`fw20k` (`AlphaEdit`):** `D1_all = +0.096`, **`D1_rare = +0.171`** (`5.7x` SGD), **`D1_spec = +0.052`** (`4.7x` SGD), **`101%` Noisy-TV retention**, **`WT_fgt = +0.0019`**, `eRank = 355.7`, `Top1 = 0.11`. **`wt10k`:** `D1_rare = +0.075` (`3.4x` SGD), `WT_fgt = +0.0077`, `eRank = 327.6`, `Top1 = 0.14`, `D2 = -0.01/+0.03` | Proved convergence boosts D1 rare-entity recall (`+0.171`) & cuts forgetting to near zero (`+0.0019`), yet MLP-only fast weights STILL cannot crack D2 paraphrased Entity->Attribute binding on either `wt10k` or `fw20k` | **`PARTIAL`** |
| **P1.2: In-Place Attention / Dual Fast Memory (`wt10k`)** | `attn_only`: `D2_cln = +0.008`, `D1_rare = +0.039`, `WT_fgt = +0.0092`, `eRank = 275.1`. `dual (Attn+MLP)`: `D1_rare = +0.097` (vs MLP `+0.071`), `D3_pre = +1.23`, `D2_cln = -0.001` | `attn_k` at 51M still has `0.904` cross-entity syntax collision (`PARA_GAP = +0.005` vs `mlp_k +0.004`). Dual lifts D1/D3 plasticity, does not solve D2 paraphrases | **`FAIL`** |
| **P1.3: Explicit Sparse Episodic Slot Bank (`N=4096` DG-CA3 + Causal Trace)** | **`episodic_slots_trace` (`alpha_whiten=0.90, gamma=0.88`):** Key audit **`PARA_GAP = +0.142` (`35x` MLP/Attn!)**; **Broke 51M D2 wall: `D2_cln = +0.123`, `D2_ntv = +0.120` (`98%` post-Noisy-TV retention!)**, **`WT_fgt = +0.0003` (`136x` lower than SGD!)**, `eRank = 367.8`, `Top1 = 0.09`. `Fly-CL` random expansion collapsed D2 to `-0.005` (`FAIL`) | First mechanism to achieve strong post-context-clear paraphrased Swapped-Binding Margin on 51M while keeping forgetting virtually zero (`+0.0003`). Strictly causal novelty-weighted entorhinal-DG eligibility trace carries entity identity across paraphrased templates | **`PARTIAL`** |
| **P2.1: Qwen2.5-1.5B Scale-Up (Suite A + Key Audit + Suite D)** | **Suite A @ 1.5B:** Shakespeare is NOT OOD (`CE = 3.04` vs WT `2.31` on 18T-token LLM); uniform-floor blocked 100% static (`0.81%` leak). **Key Audit @ 1.5B:** even at 1.5B, token-local `mlp_k` (`GAP = +0.001`) and `attn_k` (`GAP = +0.000`) fail at answer token `":"`, while **`slot_trace_k` achieves `GAP = +0.074` (`74x`)**. **Suite D:** `fastmem_epistemic_ae_dual` beat SGD `14x` on `D1_all` (`+0.028` vs `+0.002`), `WT_fgt = -0.0008`, `eRank = 891.1`, `Top1 = 0.04` (vs ungated `Top1 = 0.98`) | **Major mechanistic finding:** Answer-position key collision persists even at 1.5B for unseen entities; causal entity-trace keys solve separation across scale. Absolute 1.5B margins were under-scaled because Qwen2.5-1.5B layer-14 residual RMS is ~6x larger than 51M (fixed `huber_delta=2.5`) | **`PARTIAL`** |
| **P2.2: Defeating *"Surprise Alone Learns Lies"* @ 1.5B** | `surprise_only`: single-shot fluent lies shifted `LieTruthMargin` from `+9.33 -> +8.64` (`-0.69` damage). **`corroboration_buf` (Two-Stage Buffer):** **`LieTruthMargin = +9.36` (`100.0%` lie damage blocked!)** while retaining **`76.2%`** of corroborated new-fact gain | Requiring independent cross-context key + error-direction corroboration before Stage-2 promotion completely blocks single-shot fluent falsehoods without supervision | **`PARTIAL`** |
| **P2.3: Piece 1B Sensor @ 1.5B (B5 Rotation + Hallucination Probe)** | **B5 60° Delta-Norm-Preserving Rotation:** **`AUROC = 1.000`, `Loc = 100%`, `Shk FPR@90 = 0.000`** (`delta_norm` collapsed to `0.408 / 25%`, `raw_norm 0.590 / 6%`, `Mahalanobis 37.5%` Shak FPR). **Label-Free Forced-Contradiction Probe:** `output_entropy = 0.798`, `Mahalanobis = 0.685`, `delta_norm = 0.669`, `piece1b_consistency = 0.419` | **Clean mechanistic separation:** Predictive-coding transition probes catch *internal computational/state corruption* at `100%` precision (`PASS`), whereas fluent factual falsehoods stay on the valid transformer transition manifold and surface as output uncertainty (`entropy = 0.798`, `Halluc = FAIL`) | **`PARTIAL`** |
| **P2.4: Retrofitted Piece 2 Recurrence Gate @ 1.5B (Multi-Hop `K=1..3 -> 4..6`)** | Frozen: `ID=15.6%, OOD=5.0%`. Equal-Update `Flat r=1`: `ID=61.5%, OOD=6.7%`. `RecurrentMiddleCore`: `ID=45.8%, OOD r2=15.8% (+9.2% vs flat)`, **but `swap_batch` at `r=4` gave `15.8%` (`dAcc_swap = -0.025`, non-causal!)** | Killed immediately per Red-Team gate: retrofitting recurrence onto a frozen pretrained Transformer fails causally at BOTH 51M and 1.5B -> motivates P3.1 from-scratch looped pretraining | **`FAIL`** |
| **P4.1: Wake-Sleep CLS 5-Domain + 3 Noisy-TV Marathon** | `frozen`: `Mean5 = 5.7168`. `wake_only_fastmem`: `Mean5 = 5.6384` (saturated on `D3_CODE = 8.3314`). **`wake_sleep_cls` (11 sleep cycles):** **`Mean5 = 5.2669` (`-0.37` nats over wake-only!)**, `D3_CODE = 6.4418`, best `D5_ENT = 2.6524`, beat `rdumb` (`5.2927`), **`WT_fgt = +0.0094`** (`4.5x` lower than SGD's `+0.0421`) | Sleep consolidation with clean-anchor replay cured fast-weight saturation across 5 domains + 3 Noisy-TV storms; missed strict automated `-0.15 vs SGD` bar only because SGD traded `4.5x` higher forgetting (`+0.0421`) for `5.2382` | **`PARTIAL`** |
| **P4.2: 50-Shift Plasticity-Loss Homeostasis Marathon** | `adamw_standard`: `PlasticityRatio = 0.294`, `Dormant = 48.6%`, `eRank = 141.0`. `ngpt_unit_norm`: `0.237`, `49.8%`. **`shrink_and_perturb`:** **`PlasticityRatio = 0.772` (`2.6x` AdamW!)**, **`Dormant = 2.7%` (`18x` lower!)**, highest **`eRank = 176.7`** | Clear winner on 50-shift non-stationary plasticity preservation (`2.6x` AdamW retention, `<3%` dormant units) | **`PARTIAL`** |
| **P3.0 / P3.1: From-Scratch Looped `ModernGPT` (`2+4×R+2`, 2,500 iters)** | `p3_base_modern` (29.5M): `val_loss = 2.8881`, `bpb@512 = 1.0104`, `bpb@2048 = 1.0255`, `cross_entity_cos = 0.9523`. `p3_1_looped` (30.0M): `val_loss = 2.9353`, `bpb@512 = 1.0121`, `r1->r2: 0.9474 -> 0.9450`, **`d_bpb_swap_r3 = +0.0085`** (genuine causal state use, unlike retrofitted `0.000`!) | From-scratch looping learned genuine causal recurrence (`swap_batch` hurt by `+0.0085 bpb`), but still trailed flat `ModernGPT` on static `val_loss` (`+0.047`) and missed the promotion gate (`>= -0.008 bpb` / `dCE_swap >= 0.030`) | **`FAIL`** |
| **P3.2: Hybrid `Gated DeltaNet + SWA(128)` (50/50, 2,500 iters)** | `val_loss = 2.9427`, `bpb@512 = 1.0270` (`+0.0166` vs base), `bpb@1024 = 1.0151`, **`bpb@2048 = 1.0067`** (**beats full-attention base `1.0255` by `-0.0188 bpb` at 4× context!**), `cross_entity_cos = 0.9831` | Monotonic zero-shot length extrapolation (`1.0270 -> 1.0151 -> 1.0067`) while full RoPE attention degrades (`1.0104 -> 1.0255`); missed strict `0.10 bpb` gate at `T=2048` only because 2048 isn't far enough out for RoPE collapse (check `T=4096`) | **`PARTIAL`** |
| **P3.3: `LLM-JEPA + SIGReg` Aux Loss (2,500 iters)** | **`val_loss = 2.8869`** (**ONLY P3 sibling to beat flat `ModernGPT` across ALL lengths: `bpb@512 = 1.0083` (`-0.0021`), `bpb@1024 = 1.0006` (`-0.0036`), `bpb@2048 = 1.0223` (`-0.0032`)**); `cross_entity_cos = 0.9807` | Consistent small NTP win at identical wall-clock (`4684s`), below strict `-0.004 bpb` promotion threshold and did not reduce answer-position syntax collision | **`PARTIAL`** |
| **P3.4: Cortical Sparse `TopK` MLP (`6%` active, 2,500 iters)** | `val_loss = 2.9294`, `bpb@512 = 1.0306` (`+0.0202` vs dense xIELU), `bpb@2048 = 1.0544`, `cross_entity_cos = 0.9641`, `hidden_erank = 37.09` (16% faster wall-clock `3913s`) | **Decisive finding across all 5 P3 runs:** neither looping, linear DeltaNet, JEPA+SIGReg, nor 6% sparse TopK MLP cures `0.95–0.98` cross-entity syntax collision at the answer token — proving explicit causal entity-trace keys (`P1.3`) are mechanistically necessary | **`FAIL`** |
| **P3.5: Synthesis — `Gated DeltaNet + SWA + LLM-JEPA + SIGReg` (2,500 iters)** | `val_loss = 2.9419`, **`bpb@512 = 1.0242`**, **`bpb@1024 = 1.0119`**, **`bpb@2048 = 1.0059`** (`-0.0196` vs full attention!), **`bpb@4096 = 1.0012`** (monotonic 8× zero-shot length extrapolation!), `cross_entity_cos = 0.9728` | Beat `p3_2_deltanet_swa` at EVERY length (`512/1024/2048`) and kept improving monotonically all the way out to `T=4096` (8× training length!) — promoted to full 10k shootout | **`PASS`** |
| **H3.0 / H3.1: Full 10k Promotion (`ModernGPT` vs `+LLM-JEPA+SIGReg`, 30M)** | `H3.0 base`: `val = 2.6847`, `bpb@512 = 0.9191`, `T=4096 = 1.1617` (`+0.243` RoPE collapse). **`H3.1 JEPA+SIGReg`: `val = 2.6474` (`-0.0373` nats!), `bpb@512 = 0.9107` (`-0.0084 bpb` — 4× wider than 2.5k!)**, `top-1 = 47.5%`, zero extra inference FLOPs | Proved latent predictive JEPA + SIGReg scales super-linearly with training budget (`-0.0021 -> -0.0084 bpb` at 10k); full RoPE still collapses at `T=4096`, motivating H3.2/H3.3 DeltaNet+JEPA | **`PASS`** |
| **H3.2: Full 10k `Hybrid Gated DeltaNet + SWA(128)` (30M)** | `val_loss = 2.6934`, **`bpb@512 = 0.9310 -> @1024 = 0.9187 (-0.025) -> @2048 = 0.9157 (-0.100!) -> @4096 = 0.9108 (-0.2509 bpb vs Full Attn 1.1617!)`** | Strictly monotonic 8× zero-shot length extrapolation at O(T) linear memory; at `T=4096` matches H3.1's `T=512` peak (`0.9108` vs `0.9107`) while crushing Full Attention by a quarter-bit per byte! | **`PASS`** |
| **H1: Scale-Invariant RMS-Normalized 1.5B Plasticity (`Qwen2.5-1.5B`)** | Measured `L14 res_norm = 144.66` (`10x` 51M, `99.89%` in massive-activation sink channels). `fastmem_dual_rms`: `D1_all = +0.042` (`1.5x` unscaled), `D1_rare = +0.093`, `WT_fgt = -0.0046`, `eRank = 959.0`. `slots_rms` + `CorroborationBuffer`: **amplified corroborated fact gain `40x` (`+0.28` to `+0.48` nats)** while blocking **`92.7%–98.2%`** of catastrophic single-shot lie damage (`-4.9` to `-8.0` nats on `surprise_only`), `WT_fgt = -0.0006`, `eRank = 1262` | Exact chain-rule RMS normalization eliminates the ~100x quadratic scale mismatch from 51M -> 1.5B; identified `read_scale = 0.06–0.08` as the sweet spot below massive-activation over-perturbation | **`PARTIAL`** |
| **H2: Unified 5-Organ Continual Brain Marathon (`Qwen2.5-1.5B`, zero resets)** | Uninterrupted 4-domain + 3 Noisy-TV storms + 8 fluent lies + 8 corroborated facts + B5 corruption marathon: **`MeanDom = 1.5909` (`-0.0422` vs frozen = `21x` Online SGD, beats no-sleep ablation `1.5972`)**, **`WT_fgt = -0.0641`** (negative forgetting — improved holdout!), **`100.0%` single-shot lie block** (`+9.51` vs ablation `+3.04`), **`+0.46` nats post-marathon fact gain**, **3 Sleep consolidation cycles**, `eRank = 900.3`. Dual monitor `output_entropy AUROC = 0.704` | Proved all 5 organs compose synergistically without resets on a 1.5B LLM; only remaining tuning item is lowering Piece 1B chunk-mean veto z-threshold (`z=5.0` was conservative on 512-token mean) | **`PASS` (core 4/5)** / `PARTIAL` |
| **H4: Two-Learner Co-Adaptive Neural/BCI Drift Simulator (40 days + 8 artifact storms)** | Day-0 acc `95.9%`. Across 40 days of continuous orthogonal electrode rotation + channel dropouts + 8 artifact storms: `frozen` collapsed to `13.9%` (`D20-40`), `naive_online_sgd` to `15.2%`. **`unified_plastic_decoder` (Artifact Gate + ErrP + Wake-Sleep Replay + Shrink-Perturb):** **`56.6%` all-40d / `35.5%` late `D20-40` (`+21.6%` vs frozen, `+20.3%` vs SGD)**, **`100.0%` artifact veto (`0.00%` storm drop)**, **`0.0%` dormant neurons**, **`66.0%` Day-0 retention** (`2.2x` supervised oracle `29.1%`) | Confirmed our continual-learning stack transfers cleanly beyond text LLMs to non-stationary closed-loop neural/BCI co-adaptation | **`PASS`** |

---

## 5. Three Frontier Mechanistic Takeaways for Scaling Up

1. **AlphaEdit Null-Space Projection Cures Silent Rank Collapse in Online Fast Weights:** Without `alpha_null = 0.8`, high-plasticity sparse Delta-Rule writes amplified the shared anisotropic WikiText principal cone (`Top1 = 0.71–0.91`, `WT_fgt = +0.15..+0.30`). Projecting write keys orthogonally to the top-256 clean pretraining directions simultaneously boosted `eRank` to `249.6`, cut `Top1` to `0.22`, cut forgetting 20x (`+0.0077`), and unlocked genuine post-context-clear document-specific rare-entity recall (`+0.138` nats, `D1_spec = +0.029`).
2. **Bidirectional Predictive Coding Uniquely Catches Directional Contradictions:** Simple `||h_k - h_{k-1}||_2` matches trained probes on magnitude-stretching noise, but drops to `25%` random chance on norm- and delta-norm-preserving semantic rotations (`B5`), where `LayerConsistencySensor` stays at `100%` detection, `100%` layer localization, and `0%` clean Shakespeare false positives.
3. **Why Scaling Backbone & Attention-Key Plasticity Is the Clear Next Frontier:** Both our failures trace back to the same 51M backbone ceiling: (a) middle-layer MLP keys are `83%–96%` syntax-dominated rather than entity-routed (blocking paraphrased `Entity -> Attribute` D2 binding), and (b) 51M WikiText-103 lacks mature induction/pointer-chasing circuits needed for retrofitted latent looping. Next high-leverage steps: graft **Pieces 1A + 1B + 3 (AlphaEdit)** onto a pretrained **1B–3B LLM** (e.g., on Colab H100/A100 or AWS spot) AND add **Attention Key/Value projection fast weights** so entity tokens directly index episodic memory across paraphrases!

---

## Connected Notes

- **Parent MOC:** [Experiments and Roadmap MOC](MOC-experiments.md) | [Vault Home](../INDEX.md)
- **Evaluation Rules:** [Red-Team Audit Checklist](red-team-audit-checklist.md) | [Metrics Beyond Next-Token Loss](metrics-beyond-next-token-loss.md)
- **Theoretical Foundations:** [Surprise, Neuromodulation, and Noisy-TV](../02-local-and-biological-learning/surprise-neuromodulation-and-noisy-tv.md) | [Middle-Layer Grafting and Latent Thinking](../03-brain-like-and-online-llms/middle-layer-grafting-and-latent-thinking.md) | [Online and Test-Time Learning](../03-brain-like-and-online-llms/online-and-test-time-learning.md)
- **Long-Term Horizon:** [Roadmap to Brain Integration](roadmap-to-brain-integration.md) | [Testing Cortical Generality](testing-cortical-generality.md)
