"""Training loop, inspectable evaluation diagnostics, checkpointing, and logging."""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ai_playground.data import MemmapLoader, prepare_dataset
from ai_playground.lib.losses import compute_lm_metrics
from ai_playground.lib.optimizers import AdamWBuilder, OptimizerBuilder
from ai_playground.models import GPT, GPTConfig


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_dtype(device: str) -> str:
    if "cuda" in device and torch.cuda.is_available():
        return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    return "float32"


def default_peak_flops(device_type: str, dtype: str, allow_fp16_accum: bool = False) -> float:
    """Return realistic Tensor Core peak FLOPs for MFU reporting."""
    if device_type != "cuda" or not torch.cuda.is_available():
        return 1e12
    name = torch.cuda.get_device_name(0).lower()
    if "3060" in name:
        return 43.9e12 if (dtype == "float16" and allow_fp16_accum) else 25.9e12
    if "3070" in name:
        return 64.0e12 if (dtype == "float16" and allow_fp16_accum) else 32.0e12
    if "4090" in name:
        return 330.0e12 if (dtype == "float16" and allow_fp16_accum) else 165.0e12
    if "h100" in name:
        return 989.0e12
    if "a100" in name:
        return 312.0e12
    return 312.0e12


@dataclass
class TrainConfig:
    out_dir: str = "runs/nanogpt_shakespeare_char"
    dataset: str = "shakespeare_char"
    eval_interval: int = 250
    eval_iters: int = 200
    log_interval: int = 10
    always_save_checkpoint: bool = False
    save_interval: int | None = None
    gradient_accumulation_steps: int = 1
    batch_size: int = 64
    block_size: int = 256
    learning_rate: float = 1e-3
    max_iters: int = 5000
    decay_lr: bool = True
    lr_schedule: str = "cosine"  # "cosine" | "wsd"
    wsd_decay_frac: float = 0.15
    warmup_iters: int = 100
    lr_decay_iters: int = 5000
    min_lr: float = 1e-4
    grad_clip: float = 1.0
    seed: int = 1337
    device: str | None = None
    dtype: str | None = None
    allow_fp16_accumulation: bool = False
    peak_flops: float | None = None
    compile: bool = True
    rich_eval: bool = True
    resume_from: str | None = None


def get_lr(it: int, cfg: TrainConfig) -> float:
    """Learning rate schedule supporting linear warmup + cosine decay or WSD."""
    if not cfg.decay_lr:
        return cfg.learning_rate
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    if it > cfg.lr_decay_iters:
        return cfg.min_lr
    if cfg.lr_schedule == "wsd":
        decay_iters = max(1, int(round((cfg.lr_decay_iters - cfg.warmup_iters) * cfg.wsd_decay_frac)))
        decay_start = cfg.lr_decay_iters - decay_iters
        if it <= decay_start:
            return cfg.learning_rate
        progress = (it - decay_start) / decay_iters
        return cfg.learning_rate + progress * (cfg.min_lr - cfg.learning_rate)
    if cfg.lr_schedule == "cosine":
        decay_ratio = (it - cfg.warmup_iters) / max(1, cfg.lr_decay_iters - cfg.warmup_iters)
        assert 0.0 <= decay_ratio <= 1.0
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)
    raise ValueError(f"Unsupported lr_schedule: {cfg.lr_schedule}")


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    loader: MemmapLoader,
    eval_iters: int,
    ctx: Any,
    rich_eval: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    model.eval()
    for split in ("train", "val"):
        loss_sum = 0.0
        diag_sums: dict[str, float] = {}
        for _ in range(eval_iters):
            x, y = loader.get_batch(split)
            # Slice large training batches (e.g. bs=64) into <=16-seq eval sub-batches
            # so full (B*T, V) logits for rich diagnostics never spike VRAM.
            sub_bs = min(x.size(0), 16)
            n_sub = 0
            sub_loss = 0.0
            for s in range(0, x.size(0), sub_bs):
                xs = x[s : s + sub_bs]
                ys = y[s : s + sub_bs]
                with ctx:
                    logits, loss = model(xs, ys)
                sub_loss += loss.item()
                n_sub += 1
                if rich_eval and split == "val":
                    m = compute_lm_metrics(logits, ys, bytes_per_token=loader.bytes_per_token)
                    for k, v in m.items():
                        diag_sums[k] = diag_sums.get(k, 0.0) + v
            loss_sum += sub_loss / max(n_sub, 1)
        out[split] = loss_sum / eval_iters
        if rich_eval and split == "val" and diag_sums:
            n_chunks = eval_iters * max(1, math.ceil(loader.batch_size / 16))
            val_diag = {k: v / n_chunks for k, v in diag_sums.items()}
            # Recompute perplexity from mean CE loss (exp(mean(ce)) rather than mean(exp(ce)))
            val_diag["ppl"] = math.exp(min(val_diag["ce_loss"], 20.0))
            out["val_metrics"] = val_diag
    model.train()
    return out


def train(
    model: GPT,
    loader: MemmapLoader,
    optimizer_builder: OptimizerBuilder,
    cfg: TrainConfig,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    device = cfg.device or default_device()
    dtype = cfg.dtype or default_dtype(device)
    device_type = "cuda" if "cuda" in device else "cpu"

    out_path = Path(cfg.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_path = out_path / "metrics.jsonl"
    if cfg.resume_from is None and metrics_path.exists():
        metrics_path.unlink()

    torch.manual_seed(cfg.seed)
    if device_type == "cuda":
        torch.cuda.manual_seed(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = cfg.allow_fp16_accumulation

    peak_flops = cfg.peak_flops or default_peak_flops(device_type, dtype, cfg.allow_fp16_accumulation)

    ptdtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype]
    ctx = (
        nullcontext()
        if device_type == "cpu"
        else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    )

    tokens_per_iter = cfg.gradient_accumulation_steps * cfg.batch_size * cfg.block_size
    print(f"device={device}, dtype={dtype}, compile={cfg.compile}")
    print(f"tokens per iteration: {tokens_per_iter:,}")

    model.to(device)
    raw_model = model
    optimizer = optimizer_builder.build(raw_model, device_type)
    scaler = torch.amp.GradScaler(device_type, enabled=(device_type == "cuda" and dtype == "float16"))

    start_iter = 0
    best_val_loss = float("inf")
    best_val_metrics: dict[str, float] = {}
    best_iter = 0
    resumed = cfg.resume_from is not None

    if cfg.resume_from is not None:
        ckpt_path = Path(cfg.resume_from)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = {
            k.removeprefix("_orig_mod."): v for k, v in checkpoint["model"].items()
        }
        raw_model.load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iter = int(checkpoint["iter_num"])
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        best_val_metrics = dict(checkpoint.get("best_val_metrics", {}))
        best_iter = int(checkpoint.get("best_iter", start_iter))
        if cfg.max_iters <= start_iter:
            raise ValueError(
                f"max_iters ({cfg.max_iters}) must be greater than checkpoint iter_num ({start_iter})"
            )
        print(
            f"Resumed from {ckpt_path} at iter {start_iter} "
            f"(best_val_loss={best_val_loss:.4f}, best_iter={best_iter})"
        )

    run_model: nn.Module = raw_model
    if cfg.compile and device_type == "cuda":
        print("compiling model with torch.compile...")
        run_model = torch.compile(raw_model)

    last_eval: dict[str, Any] = {}
    running_mfu = -1.0
    last_grad_norm_t: torch.Tensor | None = None
    last_grad_norm: float | None = None
    use_fused_loss = bool(getattr(raw_model, "supports_fused_loss", False))

    x, y = loader.get_batch("train")
    t_start = time.time()
    t0 = t_start

    for iter_num in range(start_iter, cfg.max_iters + 1):
        lr = get_lr(iter_num, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr * param_group.get("lr_scale", 1.0)

        should_save_periodic = (
            cfg.save_interval is not None
            and cfg.save_interval > 0
            and iter_num > 0
            and iter_num % cfg.save_interval == 0
        )
        should_eval = (
            iter_num % cfg.eval_interval == 0 or iter_num == cfg.max_iters or should_save_periodic
        ) and not (resumed and iter_num == start_iter)
        if should_eval:
            if last_grad_norm_t is not None:
                last_grad_norm = float(last_grad_norm_t.item())
                last_grad_norm_t = None
            eval_out = estimate_loss(run_model, loader, cfg.eval_iters, ctx, rich_eval=cfg.rich_eval)
            last_eval = eval_out
            elapsed = time.time() - t_start
            vm: dict[str, float] = eval_out.get("val_metrics", {})

            msg = (
                f"step {iter_num}: train {eval_out['train']:.4f}, "
                f"val {eval_out['val']:.4f}"
            )
            if vm:
                bpb_str = f", bpb {vm['bpb']:.4f}" if "bpb" in vm else ""
                msg += (
                    f" (ce {vm['ce_loss']:.4f}, ppl {vm['ppl']:.2f}{bpb_str}, "
                    f"top1 {vm['top1_acc'] * 100:.1f}%, top5 {vm['top5_acc'] * 100:.1f}%, "
                    f"H {vm['entropy']:.2f}, logZ^2 {vm['mean_log_z_sq']:.2f})"
                )
            msg += f", lr {lr:.6f}, elapsed {elapsed:.1f}s"
            print(msg)

            record: dict[str, Any] = {
                "iter": iter_num,
                "tokens_seen": iter_num * tokens_per_iter,
                "train_loss": eval_out["train"],
                "val_loss": eval_out["val"],
                "val_metrics": vm,
                "grad_norm": round(last_grad_norm, 4) if last_grad_norm is not None else None,
                "lr": lr,
                "elapsed_sec": round(elapsed, 2),
                "mfu_pct": round(running_mfu * 100.0, 2) if running_mfu >= 0 else None,
            }
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

            is_new_best = eval_out["val"] < best_val_loss
            if is_new_best:
                best_val_loss = eval_out["val"]
                best_val_metrics = vm
                best_iter = iter_num

            should_save_best = (is_new_best or cfg.always_save_checkpoint) and iter_num > 0
            if should_save_best or should_save_periodic:
                checkpoint = {
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_args": asdict(raw_model.config),
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                    "best_val_metrics": best_val_metrics,
                    "best_iter": best_iter,
                    "val_loss": eval_out["val"],
                    "val_metrics": vm,
                    "train_config": asdict(cfg),
                    "extra_meta": extra_meta or {},
                }
                if should_save_best:
                    torch.save(checkpoint, out_path / "ckpt.pt")
                if should_save_periodic:
                    snap_path = out_path / f"ckpt_{iter_num:06d}.pt"
                    torch.save(checkpoint, snap_path)
                    print(f"saved periodic snapshot -> {snap_path}")

        if iter_num == cfg.max_iters:
            break

        for _ in range(cfg.gradient_accumulation_steps):
            with ctx:
                if use_fused_loss:
                    _, loss = run_model(x, y, return_logits=False)
                else:
                    _, loss = run_model(x, y)
                loss = loss / cfg.gradient_accumulation_steps
            x, y = loader.get_batch("train")
            scaler.scale(loss).backward()

        if cfg.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            last_grad_norm_t = torch.nn.utils.clip_grad_norm_(run_model.parameters(), cfg.grad_clip)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt = t1 - t0
        t0 = t1

        if iter_num % cfg.log_interval == 0:
            lossf = loss.item() * cfg.gradient_accumulation_steps
            if last_grad_norm_t is not None:
                last_grad_norm = float(last_grad_norm_t.item())
                last_grad_norm_t = None
            tok_s = tokens_per_iter / max(dt, 1e-6)
            if iter_num >= start_iter + 5:
                mfu = raw_model.estimate_mfu(
                    cfg.batch_size * cfg.gradient_accumulation_steps,
                    dt,
                    peak_flops=peak_flops,
                )
                running_mfu = mfu if running_mfu < 0 else 0.9 * running_mfu + 0.1 * mfu
            gn_str = f", gnorm {last_grad_norm:.2f}" if last_grad_norm is not None else ""
            print(
                f"iter {iter_num}: loss {lossf:.4f}{gn_str}, "
                f"time {dt * 1000:.1f}ms, {tok_s:,.0f} tok/s, mfu {running_mfu * 100:.2f}%"
            )

    total_sec = time.time() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if device_type == "cuda"
        else None
    )
    summary = {
        "out_dir": cfg.out_dir,
        "dataset": cfg.dataset,
        "bytes_per_token": loader.bytes_per_token,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device_type == "cuda" else "cpu",
        "peak_vram_mb": peak_vram_mb,
        "dtype": dtype,
        "compiled": cfg.compile and device_type == "cuda",
        "num_params_non_emb": raw_model.get_num_params(non_embedding=True),
        "num_params_total": raw_model.get_num_params(non_embedding=False),
        "max_iters": cfg.max_iters,
        "tokens_seen": cfg.max_iters * tokens_per_iter,
        "best_val_loss": best_val_loss,
        "best_val_metrics": best_val_metrics,
        "best_iter": best_iter,
        "final_train_loss": last_eval.get("train"),
        "final_val_loss": last_eval.get("val"),
        "final_val_metrics": last_eval.get("val_metrics", {}),
        "total_time_sec": round(total_sec, 2),
        "model_config": asdict(raw_model.config),
        "train_config": asdict(cfg),
        "extra_meta": extra_meta or {},
    }
    with open(out_path / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"Done in {total_sec:.1f}s | peak VRAM: {peak_vram_mb} MB | "
        f"best val loss: {best_val_loss:.4f} (iter {best_iter}) | "
        f"final train: {last_eval.get('train', 0):.4f}, val: {last_eval.get('val', 0):.4f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ai-playground GPT baseline.")
    parser.add_argument("--smoke", action="store_true", help="Fast sanity-check run.")
    parser.add_argument("--out-dir", default="runs/smoke")
    parser.add_argument("--max-iters", type=int, default=20)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--resume", default=None, help="Path to checkpoint (ckpt.pt) to resume from.")
    args = parser.parse_args()

    device = default_device()
    data_dir, tokenizer = prepare_dataset("shakespeare_char")
    if args.smoke:
        model_cfg = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=64,
            n_layer=2,
            n_head=2,
            n_embd=64,
            dropout=0.0,
            bias=False,
        )
        train_cfg = TrainConfig(
            out_dir=args.out_dir,
            dataset="shakespeare_char",
            eval_interval=10,
            eval_iters=5,
            log_interval=5,
            batch_size=16,
            block_size=64,
            max_iters=args.max_iters,
            lr_decay_iters=args.max_iters,
            warmup_iters=2,
            compile=False,
            device=device,
            resume_from=args.resume,
        )
    else:
        model_cfg = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=256,
            n_layer=6,
            n_head=6,
            n_embd=384,
            dropout=0.2,
            bias=False,
        )
        train_cfg = TrainConfig(
            out_dir="runs/nanogpt_shakespeare_char",
            dataset="shakespeare_char",
            compile=not args.no_compile,
            device=device,
            resume_from=args.resume,
        )

    loader = MemmapLoader(data_dir, train_cfg.block_size, train_cfg.batch_size, device)
    model = GPT(model_cfg)
    opt_builder = AdamWBuilder(
        learning_rate=train_cfg.learning_rate,
        weight_decay=1e-1,
        betas=(0.9, 0.99),
    )
    train(model, loader, opt_builder, train_cfg)


if __name__ == "__main__":
    main()
