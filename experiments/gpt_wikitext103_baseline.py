"""Realistic BPE baseline on WikiText-103 (~117M tokens, single-epoch, zero overfitting).

Uses explicit CrossEntropy + PaLM z-loss (1e-4) and logs full inspectable diagnostics:
val cross-entropy, perplexity, tokenizer-independent bits-per-byte (bpb), top-1/top-5
accuracy, predictive entropy, and logit log-Z^2 drift.

Run via:
    make run EXP=experiments/gpt_wikitext103_baseline.py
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
    parser = argparse.ArgumentParser(description="Realistic GPT baseline on WikiText-103 (BPE).")
    parser.add_argument("--max-iters", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--save-every", type=int, default=None, help="Save periodic ckpt_XXXXXX.pt every N iters.")
    parser.add_argument("--z-loss", type=float, default=1e-4)
    parser.add_argument("--out-dir", default="runs/gpt_wikitext103_baseline")
    parser.add_argument("--resume", default=None, help="Path to checkpoint (ckpt.pt) to resume from.")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--explicit-opt", action="store_true", help="Use ExplicitAdamW instead of fused.")
    args = parser.parse_args()

    device = default_device()
    data_dir, _ = prepare_dataset("wikitext103")

    # 1) Model config (~50.9M non-pos-emb params, GPT-2 BPE padded vocab 50304)
    model_cfg = GPTConfig(
        vocab_size=50304,
        block_size=args.block_size,
        n_layer=8,
        n_head=8,
        n_embd=512,
        dropout=0.0,  # single-epoch pretraining
        bias=False,
        tie_weights=True,
        use_flash=True,
    )

    # 2) Compose explicit building blocks from ai_playground.lib
    model = GPT(
        config=model_cfg,
        embedding_fn=lambda c: GPT2Embedding(c.vocab_size, c.block_size, c.n_embd, c.dropout),
        norm_fn=lambda c: LayerNorm(c.n_embd, bias=c.bias, use_fused=False),
        attn_fn=lambda c: CausalSelfAttention(
            n_embd=c.n_embd,
            n_head=c.n_head,
            block_size=c.block_size,
            dropout=c.dropout,
            bias=c.bias,
            use_flash=c.use_flash,
        ),
        mlp_fn=lambda c: GELUMLP(c.n_embd, expansion=4, dropout=c.dropout, bias=c.bias),
        loss_fn=CrossEntropyLoss(ignore_index=-1, z_loss_weight=args.z_loss, use_fused=False),
    )

    # 3) Training config (64 seqs * 512 ctx = 32,768 tokens/iter; 1500 iters = 49.15M tokens)
    train_cfg = TrainConfig(
        out_dir=args.out_dir,
        dataset="wikitext103",
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        log_interval=25,
        always_save_checkpoint=False,
        save_interval=args.save_every,
        gradient_accumulation_steps=args.grad_accum,
        batch_size=args.batch_size,
        block_size=args.block_size,
        learning_rate=6e-4,
        max_iters=args.max_iters,
        decay_lr=True,
        warmup_iters=100,
        lr_decay_iters=args.max_iters,
        min_lr=6e-5,
        grad_clip=1.0,
        seed=1337,
        device=device,
        compile=not args.no_compile,
        rich_eval=True,
        resume_from=args.resume,
    )

    optimizer_builder = AdamWBuilder(
        learning_rate=train_cfg.learning_rate,
        weight_decay=1e-1,
        betas=(0.9, 0.95),
        use_fused=not args.explicit_opt,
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
            "recipe": "gpt_wikitext103_baseline",
            "components": {
                "tokenizer": "GPT2BPETokenizer(gpt2, padded=50304)",
                "embedding": "GPT2Embedding",
                "norm": "LayerNorm(explicit, bias=False)",
                "attention": "CausalSelfAttention",
                "mlp": "GELUMLP(explicit_gelu, 4x)",
                "loss": f"CrossEntropyLoss(explicit, z_loss={args.z_loss})",
                "optimizer": "AdamWBuilder(wd=0.1, betas=(0.9, 0.95))",
            },
        },
    )

    # 5) Sample from best checkpoint
    ckpt_path = Path(train_cfg.out_dir) / "ckpt.pt"
    if ckpt_path.exists():
        print("\n=== Sample from best checkpoint ===")
        prompt = "The history of artificial intelligence began"
        samples = generate_samples(
            ckpt_path=ckpt_path,
            prompt=prompt,
            num_samples=1,
            max_new_tokens=200,
            temperature=0.8,
            top_k=50,
        )
        print(samples[0])
        (Path(train_cfg.out_dir) / "sample.txt").write_text(samples[0], encoding="utf-8")

    print(f"\nSaved summary -> {Path(summary['out_dir']) / 'summary.json'}")


if __name__ == "__main__":
    main()
