"""ModernGPT (2025-2026 Tier-1 stack) on FineWeb-Edu — iso-param & iso-token vs baseline.

Baseline target (runs/gpt_fineweb_edu_baseline, 20k iters = 655.4M tokens, 50.93M params):
    best_val_loss = 3.7439 | ppl = 41.86 | bpb = 1.1653

Combines:
- Pre-RMSNorm + RoPE + Per-head QK-Norm
- Qwen3 Gated Attention (G1, NeurIPS 2025 Best Paper)
- Canon Layers A/B/C/D (Allen-Zhu, NeurIPS 2025)
- Value Residual Learning (ResFormer)
- Full Attention Residuals (AttnRes, Kimi Mar 2026)
- 2-matrix xIELU MLP (hidden=1792 to match 51M iso-parameter budget)
- NorMuon + Polar Express + Cautious Weight Decay + WSD LR schedule
- Fused Triton chunked linear cross-entropy + PaLM z-loss
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_playground.data import MemmapLoader, prepare_dataset
from ai_playground.lib.optimizers import NorMuonAdamWBuilder
from ai_playground.models import ModernGPT, ModernGPTConfig
from ai_playground.sample import generate_samples
from ai_playground.train import TrainConfig, default_device, train


def main() -> None:
    parser = argparse.ArgumentParser(description="ModernGPT on FineWeb-Edu (iso-param/token vs baseline).")
    parser.add_argument("--max-iters", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--save-every", type=int, default=4000)
    parser.add_argument("--muon-lr", type=float, default=2e-3)
    parser.add_argument("--adam-lr", type=float, default=8e-4)
    parser.add_argument("--z-loss", type=float, default=1e-4)
    parser.add_argument("--out-dir", default="runs/modern_gpt_fineweb_edu")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--ce-chunk", type=int, default=2048)
    parser.add_argument("--fp16-accum", action="store_true", help="Use FP16 + allow_fp16_accumulation for +75% RTX Tensor Core throughput.")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    device = default_device()
    data_dir, _ = prepare_dataset("fineweb_edu")

    model_cfg = ModernGPTConfig(
        vocab_size=50304,
        block_size=args.block_size,
        n_layer=8,
        n_head=8,
        n_embd=512,
        mlp_hidden=1792,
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
        out_dir=args.out_dir,
        dataset="fineweb_edu",
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        log_interval=25,
        always_save_checkpoint=False,
        save_interval=args.save_every,
        gradient_accumulation_steps=args.grad_accum,
        batch_size=args.batch_size,
        block_size=args.block_size,
        learning_rate=args.muon_lr,
        max_iters=args.max_iters,
        decay_lr=True,
        lr_schedule="wsd",
        wsd_decay_frac=0.15,
        warmup_iters=200,
        lr_decay_iters=args.max_iters,
        min_lr=args.muon_lr * 0.05,
        grad_clip=1.0,
        seed=1337,
        device=device,
        dtype="float16" if args.fp16_accum else None,
        allow_fp16_accumulation=args.fp16_accum,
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

    summary = train(
        model=model,
        loader=loader,
        optimizer_builder=optimizer_builder,
        cfg=train_cfg,
        extra_meta={
            "recipe": "modern_gpt_fineweb_edu",
            "baseline_ref": "runs/gpt_fineweb_edu_baseline",
            "components": {
                "tokenizer": "GPT2BPETokenizer(gpt2, padded=50304)",
                "embedding": "TokenEmbedding + RoPE(base=10000)",
                "norm": "RMSNorm + QK-Norm",
                "attention": "ModernCausalSelfAttention(G1-Gate, ValueRes, Canon-B)",
                "mlp": "ModernMLP(xIELU, hidden=1792, Canon-D)",
                "residual": "Full AttnRes (Kimi 2026) + Canon-A/C",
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
