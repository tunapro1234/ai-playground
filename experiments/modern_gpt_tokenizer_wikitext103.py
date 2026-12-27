"""ModernGPT 50.5M with FineWeb-trained 8K BPE or SuperBPE on WikiText-103.

Tests two modern tokenizer hypotheses under a strict iso-parameter (~50.5M vs 51.1M)
and iso-byte (~1.516 GB of WikiText-103 text = 2.78 epochs) budget:
1. `bpe8k`: Shrinks vocab 50,304 -> 8,192 (Tao et al. NeurIPS 2024; Parameter Golf 2026),
   freeing ~21M parameters from tied embedding/lm_head and reinvesting them into a
   deeper, wider 12L/9H/576d Transformer body (45.8M body vs 25.3M body in 50K model).
2. `superbpe8k`: Two-stage SuperBPE (Liu et al. Mar 2025) at the exact same 8,192 vocab
   (6,144 subwords + 2,047 cross-whitespace superwords) and identical 12L/9H/576d body,
   increasing bytes/token and effective context per 512-token window.

Both tokenizers are trained strictly on the FineWeb-Edu training split (zero leakage
into WikiText-103 or FineWeb-Edu validation).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_playground.data import MemmapLoader, load_meta, prepare_dataset
from ai_playground.lib.optimizers import NorMuonAdamWBuilder
from ai_playground.models import ModernGPT, ModernGPTConfig
from ai_playground.sample import generate_samples
from ai_playground.train import TrainConfig, default_device, train

# Exact bytes seen by our 50K GPT-2 runs over 10,000 iters (327.68M tokens * 4.627169 B/tok).
REFERENCE_WIKITEXT_BYTES = 10000 * 32768 * 4.62716902086223


def compute_iso_byte_iters(
    bytes_per_token: float,
    tokens_per_iter: int,
    eval_interval: int,
) -> int:
    raw_iters = REFERENCE_WIKITEXT_BYTES / (tokens_per_iter * bytes_per_token)
    return max(eval_interval, int(round(raw_iters / eval_interval)) * eval_interval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ModernGPT 50.5M (12L/9H/576d) with 8K BPE or SuperBPE on WikiText-103."
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        choices=["bpe8k", "superbpe8k"],
        help="FineWeb-trained 8,192-vocab tokenizer variant.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=None,
        help="Override max_iters (defaults to exact iso-byte budget matching 50K 10k-iter run).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--muon-lr", type=float, default=2e-3)
    parser.add_argument("--adam-lr", type=float, default=8e-4)
    parser.add_argument("--z-loss", type=float, default=1e-4)
    parser.add_argument("--ce-chunk", type=int, default=2048)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    dataset_name = f"wikitext103_{args.tokenizer}"
    out_dir = args.out_dir or f"runs/modern_gpt_{args.tokenizer}_wikitext103"

    device = default_device()
    data_dir, tokenizer = prepare_dataset(dataset_name)
    meta = load_meta(data_dir / "meta.pkl")
    bpt = float(meta["bytes_per_token"])
    tokens_per_iter = args.batch_size * args.grad_accum * args.block_size

    max_iters = args.max_iters or compute_iso_byte_iters(
        bytes_per_token=bpt,
        tokens_per_iter=tokens_per_iter,
        eval_interval=args.eval_interval,
    )
    total_bytes = max_iters * tokens_per_iter * bpt
    print(
        f"Dataset '{dataset_name}': vocab={tokenizer.vocab_size:,}, "
        f"bytes/token={bpt:.4f}, max_iters={max_iters:,} "
        f"({total_bytes / 1e9:.3f} GB text vs {REFERENCE_WIKITEXT_BYTES / 1e9:.3f} GB ref)"
    )

    # Iso-param 50.54M ModernGPT: 4.72M tied emb/head + 45.82M 12L/9H/576d body.
    model_cfg = ModernGPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=12,
        n_head=9,
        n_embd=576,
        mlp_hidden=1856,
        dropout=0.0,
        bias=False,
        tie_weights=True,
        use_flash=True,
        use_qk_norm=True,
        use_gate=True,
        use_canon=True,
        use_value_residual=True,
        activation="xielu",
        residual_mode="attn_res",
        z_loss_weight=args.z_loss,
        use_fused_linear_ce=True,
        ce_chunk_size=args.ce_chunk,
    )
    model = ModernGPT(model_cfg)

    train_cfg = TrainConfig(
        out_dir=out_dir,
        dataset=dataset_name,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        log_interval=25,
        always_save_checkpoint=False,
        save_interval=args.save_every,
        gradient_accumulation_steps=args.grad_accum,
        batch_size=args.batch_size,
        block_size=args.block_size,
        learning_rate=args.muon_lr,
        max_iters=max_iters,
        decay_lr=True,
        lr_schedule="wsd",
        wsd_decay_frac=0.15,
        warmup_iters=150,
        lr_decay_iters=max_iters,
        min_lr=args.muon_lr * 0.05,
        grad_clip=1.0,
        seed=1337,
        device=device,
        dtype=None,
        allow_fp16_accumulation=False,
        compile=not args.no_compile,
        rich_eval=True,
        resume_from=args.resume,
    )

    optimizer_builder = NorMuonAdamWBuilder(
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        muon_weight_decay=0.1,
        adam_weight_decay=0.01,
        ortho_method="polar_express",
        ortho_steps=5,
        use_normuon=True,
        cautious_wd=True,
    )

    loader = MemmapLoader(
        data_dir=data_dir,
        block_size=train_cfg.block_size,
        batch_size=train_cfg.batch_size,
        device=device,
    )

    tok_desc = (
        f"CustomBPETokenizer({meta.get('name')}, mode={meta.get('mode')}, "
        f"vocab={tokenizer.vocab_size}, stage1={meta.get('stage1_vocab_size')}, "
        f"bpt={bpt:.4f})"
    )
    summary = train(
        model=model,
        loader=loader,
        optimizer_builder=optimizer_builder,
        cfg=train_cfg,
        extra_meta={
            "recipe": f"modern_gpt_{args.tokenizer}_wikitext103",
            "baseline_ref": "runs/modern_gpt_wikitext103",
            "iso_byte_target": REFERENCE_WIKITEXT_BYTES,
            "bytes_per_token": bpt,
            "components": {
                "tokenizer": tok_desc,
                "architecture": "12L/9H/576d, mlp=1856 (50.54M total, 45.82M body)",
                "embedding": "TokenEmbedding + RoPE(base=10000)",
                "norm": "RMSNorm + QK-Norm",
                "attention": "ModernCausalSelfAttention(G1-Gate, ValueRes, Canon-B)",
                "mlp": "ModernMLP(xIELU, hidden=1856, Canon-D)",
                "residual": "Block AttnRes (Kimi 2026) + Canon-A/C",
                "loss": f"FusedLinearCrossEntropyLoss(triton, z_loss={args.z_loss})",
                "optimizer": "NorMuonAdamW(PolarExpress-5, NorMuon, CautiousWD)",
                "schedule": "WSD(decay_frac=0.15)",
            },
        },
    )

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
