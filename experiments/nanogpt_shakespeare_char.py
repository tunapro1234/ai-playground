"""Experiment recipe: exact reproduction of karpathy/nanoGPT shakespeare_char.

Pick plug-and-play ingredients from `ai_playground.lib`, compose `GPT`, train, and sample.
Run via:
    make run EXP=experiments/nanogpt_shakespeare_char.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_playground.data import MemmapLoader, prepare_dataset
from ai_playground.lib.attention import CausalSelfAttention
from ai_playground.lib.embeddings import GPT2Embedding
from ai_playground.lib.losses import CrossEntropyLoss
from ai_playground.lib.mlp import GELUMLP
from ai_playground.lib.norms import LayerNorm
from ai_playground.lib.optimizers import AdamWBuilder
from ai_playground.models import GPT, GPTConfig
from ai_playground.sample import generate_samples
from ai_playground.train import TrainConfig, default_device, train


def main() -> None:
    parser = argparse.ArgumentParser(description="nanoGPT shakespeare_char reproduction recipe.")
    parser.add_argument("--max-iters", type=int, default=5000)
    parser.add_argument("--out-dir", default="runs/nanogpt_shakespeare_char")
    parser.add_argument("--resume", default=None, help="Path to checkpoint (ckpt.pt) to resume from.")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--manual-attn", action="store_true", help="Use explicit Q@K^T attention.")
    args = parser.parse_args()

    device = default_device()
    data_dir, tokenizer = prepare_dataset("shakespeare_char")

    # 1) Model config (exact match to nanoGPT config/train_shakespeare_char.py + train.py defaults)
    model_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.2,
        bias=False,
        tie_weights=True,
        use_flash=not args.manual_attn,
    )

    # 2) Mix ingredients from ai_playground.lib
    model = GPT(
        config=model_cfg,
        embedding_fn=lambda c: GPT2Embedding(c.vocab_size, c.block_size, c.n_embd, c.dropout),
        norm_fn=lambda c: LayerNorm(c.n_embd, bias=c.bias),
        attn_fn=lambda c: CausalSelfAttention(
            n_embd=c.n_embd,
            n_head=c.n_head,
            block_size=c.block_size,
            dropout=c.dropout,
            bias=c.bias,
            use_flash=c.use_flash,
        ),
        mlp_fn=lambda c: GELUMLP(c.n_embd, expansion=4, dropout=c.dropout, bias=c.bias),
        loss_fn=CrossEntropyLoss(ignore_index=-1),
    )

    # 3) Training config (exact match to nanoGPT config/train_shakespeare_char.py)
    train_cfg = TrainConfig(
        out_dir=args.out_dir,
        dataset="shakespeare_char",
        eval_interval=250,
        eval_iters=200,
        log_interval=10,
        always_save_checkpoint=False,
        gradient_accumulation_steps=1,
        batch_size=64,
        block_size=256,
        learning_rate=1e-3,
        max_iters=args.max_iters,
        decay_lr=True,
        warmup_iters=100,
        lr_decay_iters=args.max_iters,
        min_lr=1e-4,
        grad_clip=1.0,
        seed=1337,
        device=device,
        compile=not args.no_compile,
        resume_from=args.resume,
    )

    optimizer_builder = AdamWBuilder(
        learning_rate=train_cfg.learning_rate,
        weight_decay=1e-1,
        betas=(0.9, 0.99),
    )

    loader = MemmapLoader(
        data_dir=data_dir,
        block_size=train_cfg.block_size,
        batch_size=train_cfg.batch_size,
        device=device,
    )

    # 4) Train
    summary = train(
        model=model,
        loader=loader,
        optimizer_builder=optimizer_builder,
        cfg=train_cfg,
        extra_meta={
            "recipe": "nanogpt_shakespeare_char",
            "components": {
                "tokenizer": "CharTokenizer",
                "embedding": "GPT2Embedding",
                "norm": "LayerNorm(bias=False)",
                "attention": "CausalSelfAttention",
                "mlp": "GELUMLP(4x)",
                "loss": "CrossEntropyLoss",
                "optimizer": "AdamWBuilder(wd=0.1, betas=(0.9, 0.99))",
            },
        },
    )

    # 5) Sample from the best checkpoint
    ckpt_path = Path(train_cfg.out_dir) / "ckpt.pt"
    if ckpt_path.exists():
        print("\n=== Sample from best checkpoint ===")
        samples = generate_samples(ckpt_path=ckpt_path, num_samples=1, max_new_tokens=500)
        sample_text = samples[0]
        print(sample_text)
        (Path(train_cfg.out_dir) / "sample.txt").write_text(sample_text, encoding="utf-8")

    print(f"\nSaved summary -> {Path(summary['out_dir']) / 'summary.json'}")


if __name__ == "__main__":
    main()
