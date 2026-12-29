"""Fast Controlled Positional Encoding Ablation: Add vs Concat vs RoPE vs NoPE.

Directly tests whether concatenating positional embeddings onto token embeddings
instead of adding them helps or hurts language modeling on single-epoch WikiText-103
(8K SuperBPE, 12.3M tokens/arm, zero overfitting, ~4 min total on RTX 3060):

  1. ``pos_add_std``:         Standard GPT-2 additive (e_256 + p_256 -> C=256)
  2. ``pos_concat_slice32``:  Split-width concat (cat[e_224, p_32] -> C=256, 12.5% pos)
  3. ``pos_concat_slice64``:  Split-width concat (cat[e_192, p_64] -> C=256, 25% pos)
  4. ``pos_concat_slice128``: Split-width concat (cat[e_128, p_128] -> C=256, 50% pos)
  5. ``pos_concat_expand32``: Full-token concat (cat[e_256, p_32] -> C=288, no token compression)
  6. ``pos_concat_expand64``: Full-token concat (cat[e_256, p_64] -> C=320, no token compression)
  7. ``pos_concat_proj``:     Concat + Linear mix (Linear(512->256)(cat[e_256, p_256]))
  8. ``pos_rope_ref``:        Modern RoPE rotary positional encoding on Q/K (zero additive wpe)
  9. ``pos_none_nope``:       NoPE (no positional encoding; causal mask only)
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.data import MemmapLoader


DATA_DIR = Path("data/wikitext103_superbpe8k")
TOK_META = DATA_DIR / "meta.pkl"


@dataclass
class PosConfig:
    name: str
    pos_mode: str  # "add", "concat_slice", "concat_expand", "concat_proj", "rope", "nope"
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_tok: int = 256
    d_pos: int = 256
    d_model: int = 256
    mlp_hidden: int = 1024


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (1, 1, T, D//2)
    d2 = x.size(-1) // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class PosAttention(nn.Module):
    def __init__(self, cfg: PosConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.use_rope = cfg.pos_mode == "rope"
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        if self.use_rope:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
            t = torch.arange(cfg.block_size, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            self.register_buffer("rope_cos", freqs.cos().view(1, 1, cfg.block_size, -1), persistent=False)
            self.register_buffer("rope_sin", freqs.sin().view(1, 1, cfg.block_size, -1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.use_rope:
            cos = self.rope_cos[:, :, :T, :].to(q.dtype)
            sin = self.rope_sin[:, :, :T, :].to(q.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class PosBlock(nn.Module):
    def __init__(self, cfg: PosConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, bias=False)
        self.attn = PosAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, bias=False)
        self.fc1 = nn.Linear(cfg.d_model, cfg.mlp_hidden, bias=False)
        self.fc2 = nn.Linear(cfg.mlp_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class PosAblationGPT(nn.Module):
    def __init__(self, cfg: PosConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_tok)
        self.wpe = nn.Embedding(cfg.block_size, cfg.d_pos) if cfg.pos_mode not in ("rope", "nope") else None
        self.in_proj = nn.Linear(cfg.d_tok + cfg.d_pos, cfg.d_model, bias=False) if cfg.pos_mode == "concat_proj" else None

        self.blocks = nn.ModuleList([PosBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model, bias=False)

        # Keep lm_head tied cleanly to wte (with a tiny C -> d_tok readout map when d_model != d_tok)
        self.out_map = nn.Linear(cfg.d_model, cfg.d_tok, bias=False) if cfg.d_model != cfg.d_tok else None
        self.lm_head = nn.Linear(cfg.d_tok, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        tok = self.wte(idx)
        pos_ids = torch.arange(T, device=idx.device)

        if self.cfg.pos_mode == "add":
            x = tok + self.wpe(pos_ids)
        elif self.cfg.pos_mode in ("concat_slice", "concat_expand"):
            p = self.wpe(pos_ids).unsqueeze(0).expand(B, -1, -1)
            x = torch.cat([tok, p], dim=-1)
        elif self.cfg.pos_mode == "concat_proj":
            p = self.wpe(pos_ids).unsqueeze(0).expand(B, -1, -1)
            x = self.in_proj(torch.cat([tok, p], dim=-1))
        elif self.cfg.pos_mode in ("rope", "nope"):
            x = tok
        else:
            raise ValueError(self.cfg.pos_mode)

        for blk in self.blocks:
            x = blk(x)
        h = self.ln_f(x)
        if self.out_map is not None:
            h = self.out_map(h)
        logits = self.lm_head(h)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


def build_configs(vocab_size: int) -> list[PosConfig]:
    return [
        PosConfig("pos_add_std", "add", vocab_size=vocab_size, d_tok=256, d_pos=256, d_model=256, mlp_hidden=1024),
        PosConfig("pos_concat_slice32", "concat_slice", vocab_size=vocab_size, d_tok=224, d_pos=32, d_model=256, mlp_hidden=1024),
        PosConfig("pos_concat_slice64", "concat_slice", vocab_size=vocab_size, d_tok=192, d_pos=64, d_model=256, mlp_hidden=1024),
        PosConfig("pos_concat_slice128", "concat_slice", vocab_size=vocab_size, d_tok=128, d_pos=128, d_model=256, mlp_hidden=1024),
        PosConfig("pos_concat_expand32", "concat_expand", vocab_size=vocab_size, d_tok=256, d_pos=32, d_model=288, mlp_hidden=1152),
        PosConfig("pos_concat_expand64", "concat_expand", vocab_size=vocab_size, d_tok=256, d_pos=64, d_model=320, mlp_hidden=1280),
        PosConfig("pos_concat_proj", "concat_proj", vocab_size=vocab_size, d_tok=256, d_pos=256, d_model=256, mlp_hidden=1024),
        PosConfig("pos_rope_ref", "rope", vocab_size=vocab_size, d_tok=256, d_pos=0, d_model=256, mlp_hidden=1024),
        PosConfig("pos_none_nope", "nope", vocab_size=vocab_size, d_tok=256, d_pos=0, d_model=256, mlp_hidden=1024),
    ]


def run_arm(cfg: PosConfig, loader: MemmapLoader, bpt: float, max_iters: int, eval_iters: int, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(1337)
    np.random.seed(1337)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(1337)

    model = PosAblationGPT(cfg).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
        lr=1.5e-3,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    warmup = max(50, max_iters // 15)
    t_start = time.perf_counter()
    step_times: list[float] = []
    model.train()
    for it in range(max_iters):
        if it < warmup:
            lr = 1.5e-3 * (it + 1) / warmup
        else:
            prog = (it - warmup) / max(1, max_iters - warmup)
            lr = 1.5e-4 + 0.5 * (1.5e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        t0 = time.perf_counter()
        x, y = loader.get_batch("train")
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if it >= 20:
            step_times.append((time.perf_counter() - t0) * 1000.0)

    elapsed = time.perf_counter() - t_start

    # Deterministic val eval + position-bucket loss check (early pos 0..63 vs late pos 192..255)
    model.eval()
    torch.manual_seed(9999)
    val_losses, early_losses, late_losses = [], [], []
    with torch.no_grad():
        for _ in range(eval_iters):
            xv, yv = loader.get_batch("val")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, vl = model(xv, yv)
            val_losses.append(float(vl.item()))
            per_tok = F.cross_entropy(logits.float().transpose(1, 2), yv, reduction="none")  # (B, T)
            early_losses.append(float(per_tok[:, :64].mean().item()))
            late_losses.append(float(per_tok[:, -64:].mean().item()))

    val_loss = float(np.mean(val_losses))
    bpb = val_loss / (math.log(2.0) * bpt)
    ppl = math.exp(min(val_loss, 20.0))
    ms_it = float(np.median(step_times)) if step_times else 0.0
    tok_s = (loader.batch_size * loader.block_size) / max(1e-6, ms_it / 1000.0)

    return {
        "name": cfg.name,
        "pos_mode": cfg.pos_mode,
        "d_tok": cfg.d_tok,
        "d_pos": cfg.d_pos,
        "d_model": cfg.d_model,
        "params_m": round(model.num_params() / 1e6, 3),
        "val_loss": round(val_loss, 4),
        "bpb": round(bpb, 4),
        "ppl": round(ppl, 2),
        "early_pos_loss": round(float(np.mean(early_losses)), 4),
        "late_pos_loss": round(float(np.mean(late_losses)), 4),
        "ms_per_iter": round(ms_it, 2),
        "tok_per_sec": round(tok_s, 0),
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Positional Encoding Ablation: Add vs Concat vs RoPE vs NoPE")
    parser.add_argument("--max-iters", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--out-dir", type=str, default="runs/ablation_positional_concat")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    with TOK_META.open("rb") as f:
        meta = pickle.load(f)
    bpt = float(meta["bytes_per_token"])
    vocab_size = ((int(meta["vocab_size"]) + 63) // 64) * 64

    loader = MemmapLoader(data_dir=DATA_DIR, block_size=args.block_size, batch_size=args.batch_size, device=str(device))
    configs = build_configs(vocab_size)
    tok_total = args.max_iters * args.batch_size * args.block_size

    print(
        f"[Positional Ablation] WikiText-103 8K SuperBPE | {len(configs)} arms | "
        f"{args.max_iters} iters ({tok_total/1e6:.1f}M tok/arm)",
        flush=True,
    )
    header = (
        f"  {'Arm':22s} | {'dTok+dPos=C':13s} | {'Params':>6s} | "
        f"{'ValLoss':>7s} {'dLoss':>7s} {'BPB':>6s} {'PPL':>6s} | "
        f"{'Early':>6s} {'Late':>6s} | {'ms/it':>6s} {'tok/s':>7s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)

    results: list[dict[str, Any]] = []
    base_val = None
    for cfg in configs:
        r = run_arm(cfg, loader, bpt, args.max_iters, args.eval_iters, device)
        if base_val is None:
            base_val = r["val_loss"]
        r["delta_val_loss"] = round(r["val_loss"] - base_val, 4)
        results.append(r)
        dim_s = f"{cfg.d_tok}+{cfg.d_pos}={cfg.d_model}"
        print(
            f"  {r['name']:22s} | {dim_s:13s} | {r['params_m']:5.2f}M | "
            f"{r['val_loss']:7.4f} {r['delta_val_loss']:+7.4f} {r['bpb']:6.4f} {r['ppl']:6.2f} | "
            f"{r['early_pos_loss']:6.3f} {r['late_pos_loss']:6.3f} | {r['ms_per_iter']:6.2f} {r['tok_per_sec']:7.0f}",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "dataset": "wikitext103_superbpe8k",
        "max_iters": args.max_iters,
        "tokens_per_arm": tok_total,
        "bytes_per_token": bpt,
        "baseline_val_loss": base_val,
        "arms": results,
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Positional Ablation] Done in {report['elapsed_s']:.1f}s -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
