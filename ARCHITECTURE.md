# ARCHITECTURE.md — Architectural Decisions (`ai-playground`)

## Purpose & Stack
- **Goal:** Grow `ai-playground` (originally started in October 2020) into a clean, inspectable personal library for experimenting with LLMs and brain-inspired neural architectures — comparing controlled **delta-loss** (val cross-entropy, perplexity, and tokenizer-independent **bits-per-byte**) across mechanisms while keeping the math visible in code.
- **Stack:** Python + PyTorch with explicit, transparent tensor implementations of core primitives (no black-box `nn.Transformer` or HuggingFace model wrappers). Fast GPU paths (`torch.compile`, SDPA/FlashAttention, optional custom Triton/CUDA kernels later) sit alongside explicit math paths and are cross-checked with unit tests.
- **Compute:** Local **RTX 3070 Laptop (8 GB)** for development, tests, and medium baselines; **Colab (H100 / A100)** for large-scale multi-mechanism comparisons.

## Repository Layout

```text
ai-playground/
├── AGENTS.md                  # Agent behavioral rules
├── ARCHITECTURE.md            # Architectural decisions (this file)
├── LICENSE                    # MIT + NO CLAUDE License (MITNC-1.0)
├── Makefile                   # Fast CLI shortcuts
├── pyproject.toml
├── legacy/2020/               # Untouched October 2020 time capsule
├── data/                      # Tokenized binary datasets (git-ignored)
├── runs/                      # Checkpoints, metrics.jsonl, summary.json (git-ignored)
├── experiments/               # Composable experiment recipes ("mixing spices")
├── tests/                     # Parity, numerical equivalence, and protocol tests
├── src/ai_playground/
│   ├── lib/                   # Shared plug-and-play components (soft Protocols)
│   │   ├── tokenizers/        # CharTokenizer, GPT2BPETokenizer, CustomBPETokenizer (BPE & SuperBPE)
│   │   ├── embeddings/        # GPT2Embedding, TokenEmbedding + RoPE
│   │   ├── norms/             # Explicit LayerNorm, RMSNorm (+ fused toggle)
│   │   ├── canon.py           # 4-tap causal depthwise CanonLayer (memory-minimal autograd)
│   │   ├── attention/         # CausalSelfAttention, ModernCausalSelfAttention (QK-Norm, G1 Gate, ValueRes)
│   │   ├── mlp/               # GELUMLP, ModernMLP (xIELU / ReLU^2, Canon-D)
│   │   ├── losses/            # Explicit CrossEntropyLoss + Triton FusedLinearCrossEntropyLoss (+ z-loss)
│   │   └── optimizers/        # Explicit/Fused AdamW, NorMuonAdamW (Polar Express, NorMuon, CWD)
│   ├── models/                # Final models assembled from lib components (GPT, ModernGPT)
│   ├── data.py                # Dataset prep (Shakespeare, WikiText-103, FineWeb-Edu, custom tokenizers)
│   ├── train.py               # Shared training loop, WSD/Cosine LR, eval metrics, checkpointing
│   └── sample.py              # Autoregressive sampling
└── site/                      # Static experiment tracker generator (play.tunapro.xyz)
```

## Soft Protocol Interfaces: Trade-Offs

Each `lib/<category>/base.py` defines a thin `@runtime_checkable Protocol` (structural typing rather than rigid `ABC` inheritance).

- **Advantages:**
  - Any custom component or native PyTorch module with the right call signature plugs straight into `models/` without wrapper boilerplate.
  - Controlled *delta-loss* ablations become single-line swaps inside `experiments/`.
  - Each mechanism lives in a small, self-contained file that is easy to read and modify.
- **Disadvantages:**
  - Radical architectures whose state crosses standard block boundaries (e.g., Looped depth, BDH synaptic working memory, Titans test-time memory) can feel cramped inside a single `(x) -> x` block protocol.
  - **Guideline:** Keep protocols minimal; when an architecture breaks the standard block pattern, give it its own clean model file under `models/` while still reusing shared `lib/` pieces (tokenizers, losses, optimizers).
