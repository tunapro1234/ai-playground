"""ModernGPT WikiText-103 experiment runner for controlled single-variable ablations.

Supports cleanly toggling one architectural, tokenizer, context, or optimizer variable
at a time off our 50.5M ModernGPT (12L/9H/576d, 8K SuperBPE) baseline:
- Tokenizer: `bpe8k`, `superbpe8k`, `superbpe16k`, `gpt2`
- Activation: `xielu`, `relu2`
- Residual stream: `attn_res`, `standard`, `unet_x0`, `mhc`
- Local mixing: `--no-canon`
- Attention gating / value residual: `--no-gate`, `--no-value-residual`
- Conditional memory: `--use-engram`
- Context length: `--block-size 512 | 1024`
- Optimizer: `normuon`, `adamw`
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_playground.data import MemmapLoader, load_meta, prepare_dataset
from ai_playground.lib.optimizers import AdamWBuilder, NorMuonAdamWBuilder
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
        description="ModernGPT controlled single-variable WikiText-103 experiment."
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        choices=["bpe8k", "superbpe8k", "superbpe16k", "gpt2"],
        help="Tokenizer variant.",
    )
    parser.add_argument("--dataset-prefix", default="wikitext103", choices=["wikitext103", "fineweb_edu"])
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--n-layer", type=int, default=12)
    parser.add_argument("--n-head", type=int, default=9)
    parser.add_argument("--n-embd", type=int, default=576)
    parser.add_argument("--mlp-hidden", type=int, default=1856)
    parser.add_argument("--activation", default="xielu", choices=["xielu", "relu2"])
    parser.add_argument("--residual-mode", default="attn_res", choices=["attn_res", "standard", "unet_x0", "mhc"])
    parser.add_argument("--mhc-streams", type=int, default=4)
    parser.add_argument("--mhc-sinkhorn-iters", type=int, default=20)
    parser.add_argument("--no-canon", action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--no-value-residual", action="store_true")
    parser.add_argument("--use-engram", action="store_true")
    parser.add_argument("--engram-slots", type=int, default=16384)
    parser.add_argument("--engram-dim", type=int, default=256)
    parser.add_argument("--optimizer", default="normuon", choices=["normuon", "adamw"])
    parser.add_argument("--muon-lr", type=float, default=2e-3)
    parser.add_argument("--adam-lr", type=float, default=8e-4)
    parser.add_argument("--z-loss", type=float, default=1e-4)
    parser.add_argument("--ce-chunk", type=int, default=2048)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    dataset_name = (
        args.dataset_prefix
        if args.tokenizer == "gpt2"
        else f"{args.dataset_prefix}_{args.tokenizer}"
    )
    out_dir = args.out_dir or f"runs/modern_gpt_{args.tokenizer}_{args.dataset_prefix}"

    device = default_device()
    data_dir, tokenizer = prepare_dataset(dataset_name)
    meta = load_meta(data_dir / "meta.pkl")
    bpt = float(meta["bytes_per_token"])
    tokens_per_iter = args.batch_size * args.grad_accum * args.block_size

    if args.max_iters is not None:
        max_iters = args.max_iters
    elif args.dataset_prefix == "wikitext103":
        max_iters = compute_iso_byte_iters(
            bytes_per_token=bpt,
            tokens_per_iter=tokens_per_iter,
            eval_interval=args.eval_interval,
        )
    else:
        # FineWeb-Edu iso-byte reference: 20,000 iters * 32,768 tok * 4.623169 B/tok (~3.030 GB).
        ref_fw_bytes = 20000 * 32768 * 4.62316908723281
        max_iters = max(
            args.eval_interval,
            int(round((ref_fw_bytes / (tokens_per_iter * bpt)) / args.eval_interval)) * args.eval_interval,
        )

    total_bytes = max_iters * tokens_per_iter * bpt
    vocab_size = 50304 if args.tokenizer == "gpt2" else tokenizer.vocab_size
    print(
        f"Dataset '{dataset_name}': vocab={vocab_size:,}, "
        f"bytes/token={bpt:.4f}, max_iters={max_iters:,} ({total_bytes / 1e9:.3f} GB text)"
    )

    cfg_kwargs = dict(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        mlp_hidden=args.mlp_hidden,
        dropout=0.0,
        bias=False,
        tie_weights=True,
        use_flash=True,
        use_qk_norm=True,
        use_gate=not args.no_gate,
        use_canon=not args.no_canon,
        use_value_residual=not args.no_value_residual,
        activation=args.activation,
        residual_mode=args.residual_mode,
        z_loss_weight=args.z_loss,
        use_fused_linear_ce=True,
        ce_chunk_size=args.ce_chunk,
    )
    if hasattr(ModernGPTConfig, "mhc_streams"):
        cfg_kwargs["mhc_streams"] = args.mhc_streams
        cfg_kwargs["mhc_sinkhorn_iters"] = args.mhc_sinkhorn_iters
    if hasattr(ModernGPTConfig, "use_engram"):
        cfg_kwargs["use_engram"] = args.use_engram
        cfg_kwargs["engram_slots"] = args.engram_slots
        cfg_kwargs["engram_dim"] = args.engram_dim

    model_cfg = ModernGPTConfig(**cfg_kwargs)
    model = ModernGPT(model_cfg)

    peak_lr = args.muon_lr if args.optimizer == "normuon" else args.adam_lr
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
        learning_rate=peak_lr,
        max_iters=max_iters,
        decay_lr=True,
        lr_schedule="wsd",
        wsd_decay_frac=0.15,
        warmup_iters=150,
        lr_decay_iters=max_iters,
        min_lr=peak_lr * 0.05,
        grad_clip=1.0,
        seed=1337,
        device=device,
        dtype=None,
        allow_fp16_accumulation=False,
        compile=not args.no_compile,
        rich_eval=True,
        resume_from=args.resume,
    )

    if args.optimizer == "normuon":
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
    else:
        optimizer_builder = AdamWBuilder(
            learning_rate=args.adam_lr,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            use_fused=True,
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
            "recipe": args.run_id or Path(out_dir).name,
            "bytes_per_token": bpt,
            "components": {
                "tokenizer": f"{args.tokenizer} (vocab={vocab_size}, bpt={bpt:.4f})",
                "architecture": f"{args.n_layer}L/{args.n_head}H/{args.n_embd}d, mlp={args.mlp_hidden}",
                "activation": args.activation,
                "residual": args.residual_mode,
                "canon": not args.no_canon,
                "gate": not args.no_gate,
                "value_residual": not args.no_value_residual,
                "engram": args.use_engram,
                "optimizer": args.optimizer,
                "block_size": args.block_size,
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
