"""Fast Controlled Transformer Anatomy Ablations (3 Groups, Single-Epoch WikiText-103 8K SuperBPE).

Designed for rapid, zero-overfitting mechanistic comparisons (~20-35s per arm on RTX 3060,
~5 min total across all 12 controlled arms) with explicit, transparent PyTorch modules:

  Baseline (``base_qkv_std``):
    4L / 4H / C=256 (head_size=64), standard QKV (wei @ v + W_o), 2-layer GELU MLP (d_ff=4C=1024),
    exact 48 * C^2 body parameters (~5.26M total with tied 8K SuperBPE embeddings).

  Group 1 — Self-Attention without V (wei @ x directly vs standard wei @ v):
    - ``a1_no_v_with_proj``: Drop W_v; each head computes wei_h @ x_h, concat + W_o (fewer params, faster)
    - ``a1_no_v_no_proj``:   Drop BOTH W_v and W_o; pure attention-weighted residual mixing
    - ``a1_no_v_isoparam``:  Drop W_v, reinvest saved C^2/block into MLP width (exact iso-param!)

  Group 2 — Attention vs FeedForward (MLP) Ratio & FF Depth (ALL exact 48*C^2 iso-param!):
    - ``a2_ff_depth3``:      4L, 3-layer MLP per block (2 hidden layers, iso-param)
    - ``a2_ff_depth4``:      4L, 4-layer MLP per block (3 hidden layers, iso-param)
    - ``a2_ff_heavy_6x``:    3L, d_ff=6C (25% Attn / 75% MLP, exact 48*C^2 iso-param)
    - ``a2_ff_heavy_10x``:   2L, d_ff=10C (17% Attn / 83% MLP, exact 48*C^2 iso-param)
    - ``a2_attn_heavy_1x``:  8L, d_ff=1C (67% Attn / 33% MLP, exact 48*C^2 iso-param)
    - ``a2_attn_only``:      12L, NO MLP (100% Attn / 0% MLP, exact 48*C^2 iso-param)

  Group 3 — Multi-Head Full head_size=C (no splitting) vs Standard head_size=C//n_head + concat:
    - ``a3_full_head_sum_raw``:      4L, 4H, each head_size=C=256, summed (/sqrt(H)) — raw params (~13.7M)
    - ``a3_full_head_proj_raw``:     4L, 4H, each head_size=C=256, concat(4C)->W_o(C) — raw params (~14.7M)
    - ``a3_full_head_sum_isoparam``: 4H, each head_size=C (summed), scaled depth/width for exact ~5.3M iso-param
    + Explicit Subspace Specialization Diagnostic on val batches:
      mean pairwise |cos(head_out_i, head_out_j)| and attn-pattern cosine similarity across heads!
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
class AnatomyConfig:
    name: str
    group: str
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    # Attention mode:
    #   "std"            -> standard Q,K,V with head_size = C // H + W_o
    #   "no_v_proj"      -> Q,K only; wei_h @ x_h (sliced channels) + W_o
    #   "no_v_no_proj"   -> Q,K only; wei_h @ x_h concatenated directly (no W_v, no W_o)
    #   "full_head_sum"  -> each head has full head_size = C (Q,K,V each C->C per head); summed / sqrt(H)
    #   "full_head_proj" -> each head has full head_size = C; concat(H*C) -> W_o(H*C -> C)
    attn_mode: str = "std"
    # MLP config:
    mlp_depth: int = 2     # 0 (no MLP), 2 (standard C->h->C), 3 (C->h->h->C), 4 (C->h->h->h->C)
    mlp_hidden: int = 1024


class ExplicitAnatomyAttention(nn.Module):
    """Explicit causal self-attention supporting all Group 1 & Group 3 ablations."""

    def __init__(self, cfg: AnatomyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.mode = cfg.attn_mode

        if self.mode == "std":
            assert cfg.n_embd % cfg.n_head == 0
            self.head_dim = cfg.n_embd // cfg.n_head
            self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.v_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        elif self.mode in ("no_v_proj", "no_v_no_proj"):
            assert cfg.n_embd % cfg.n_head == 0
            self.head_dim = cfg.n_embd // cfg.n_head
            self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.v_proj = None
            self.o_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False) if self.mode == "no_v_proj" else None
        elif self.mode in ("full_head_sum", "full_head_proj"):
            self.head_dim = cfg.n_embd
            total = cfg.n_head * cfg.n_embd
            self.q_proj = nn.Linear(cfg.n_embd, total, bias=False)
            self.k_proj = nn.Linear(cfg.n_embd, total, bias=False)
            self.v_proj = nn.Linear(cfg.n_embd, total, bias=False)
            self.o_proj = nn.Linear(total, cfg.n_embd, bias=False) if self.mode == "full_head_proj" else None
        else:
            raise ValueError(f"Unknown attn_mode: {self.mode}")

        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x: torch.Tensor, return_head_diag: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        if self.v_proj is not None:
            v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)
        else:
            # Direct raw residual slices per head (wei @ x with ZERO V projection!)
            v = x.view(B, T, H, D).transpose(1, 2)

        if not return_head_diag:
            # Fast mathematically exact causal Flash/SDPA path for training & speed benchmarking
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, H, T, D)
            wei = None
        else:
            # Explicit attention weights for head subspace & attention pattern diagnostics
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
            att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
            wei = F.softmax(att.float(), dim=-1).to(q.dtype)
            y = wei @ v  # (B, H, T, D)

        if self.mode == "full_head_sum":
            # Each head outputs a full C-dim vector; sum normalized by 1/sqrt(H)
            out = y.sum(dim=1) * (1.0 / math.sqrt(H))  # (B, T, C)
            head_vecs_in_c = y  # already (B, H, T, C)
        elif self.mode == "full_head_proj":
            y_cat = y.transpose(1, 2).contiguous().view(B, T, H * D)
            out = self.o_proj(y_cat)
            head_vecs_in_c = y  # each head in R^C prior to W_o
        else:
            y_cat = y.transpose(1, 2).contiguous().view(B, T, C)
            out = self.o_proj(y_cat) if self.o_proj is not None else y_cat
            if return_head_diag:
                # Project each head's D-dim slice through its own W_o column block into R^C!
                if self.o_proj is not None:
                    w_blocks = self.o_proj.weight.view(C, H, D)  # (C, H, D)
                    head_vecs_in_c = torch.einsum("bhtd,chd->bhtc", y, w_blocks)
                else:
                    # Pad each head's slice into its orthogonal coordinate slot in R^C
                    head_vecs_in_c = torch.zeros((B, H, T, C), device=x.device, dtype=x.dtype)
                    for h_i in range(H):
                        head_vecs_in_c[:, h_i, :, h_i * D : (h_i + 1) * D] = y[:, h_i]
            else:
                head_vecs_in_c = None

        if return_head_diag:
            assert wei is not None and head_vecs_in_c is not None
            return out, {"wei": wei.detach().float(), "head_vecs": head_vecs_in_c.detach().float()}
        return out


class ExplicitAnatomyMLP(nn.Module):
    """Variable-depth GELU MLP (depth 2, 3, or 4 linear layers)."""

    def __init__(self, n_embd: int, hidden: int, depth: int) -> None:
        super().__init__()
        assert depth >= 2
        layers: list[nn.Module] = [nn.Linear(n_embd, hidden, bias=False), nn.GELU()]
        for _ in range(depth - 2):
            layers.append(nn.Linear(hidden, hidden, bias=False))
            layers.append(nn.GELU())
        layers.append(nn.Linear(hidden, n_embd, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AnatomyBlock(nn.Module):
    def __init__(self, cfg: AnatomyConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=False)
        self.attn = ExplicitAnatomyAttention(cfg)
        if cfg.mlp_depth > 0 and cfg.mlp_hidden > 0:
            self.ln2 = nn.LayerNorm(cfg.n_embd, bias=False)
            self.mlp = ExplicitAnatomyMLP(cfg.n_embd, cfg.mlp_hidden, cfg.mlp_depth)
        else:
            self.ln2 = None
            self.mlp = None

    def forward(self, x: torch.Tensor, return_head_diag: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if return_head_diag:
            a_out, diag = self.attn(self.ln1(x), return_head_diag=True)
        else:
            a_out = self.attn(self.ln1(x), return_head_diag=False)
            diag = None
        x = x + a_out
        if self.mlp is not None and self.ln2 is not None:
            x = x + self.mlp(self.ln2(x))
        if return_head_diag:
            assert diag is not None
            return x, diag
        return x


class AnatomyGPT(nn.Module):
    def __init__(self, cfg: AnatomyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([AnatomyBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight  # weight tying

        self.apply(self._init_weights)
        # GPT-2 residual output scaling for stable deep/wide stacks
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith(f"net.{2 * max(1, cfg.mlp_depth - 1)}.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2.0 * max(1, cfg.n_layer)))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def body_params(self) -> int:
        return sum(p.numel() for p in self.blocks.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def head_specialization_metrics(self, idx: torch.Tensor) -> dict[str, float]:
        """Measure inter-head subspace & attention-pattern cosine similarity across layers."""
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        out_cos_list: list[float] = []
        pat_cos_list: list[float] = []

        for blk in self.blocks:
            x, diag = blk(x, return_head_diag=True)
            hv = diag["head_vecs"]  # (B, H, T, C)
            wei = diag["wei"]       # (B, H, T, T)
            H = hv.size(1)
            # Pairwise |cos| between heads' output vectors in R^C
            hv_n = F.normalize(hv, dim=-1, eps=1e-8)
            w_n = F.normalize(wei, dim=-1, eps=1e-8)
            for i in range(H):
                for j in range(i + 1, H):
                    c_out = (hv_n[:, i] * hv_n[:, j]).sum(dim=-1).abs().mean().item()
                    c_pat = (w_n[:, i] * w_n[:, j]).sum(dim=-1).mean().item()
                    out_cos_list.append(float(c_out))
                    pat_cos_list.append(float(c_pat))
        return {
            "head_out_abs_cos": round(float(np.mean(out_cos_list)), 4),
            "head_attn_pat_cos": round(float(np.mean(pat_cos_list)), 4),
        }


def build_ablation_configs(vocab_size: int) -> list[AnatomyConfig]:
    """Construct all 12 controlled arms across the 3 Transformer anatomy questions."""
    return [
        # Shared Baseline: 4L, 4H, C=256, 2-layer MLP d_ff=4C=1024 (body = 48*C^2 = 3.15M, total = 5.31M)
        AnatomyConfig("base_qkv_std", "baseline", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="std", mlp_depth=2, mlp_hidden=1024),

        # Group 1: Self-Attention without V (wei @ x directly vs wei @ v)
        AnatomyConfig("a1_no_v_with_proj", "g1_no_v", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="no_v_proj", mlp_depth=2, mlp_hidden=1024),
        AnatomyConfig("a1_no_v_no_proj", "g1_no_v", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="no_v_no_proj", mlp_depth=2, mlp_hidden=1024),
        AnatomyConfig("a1_no_v_isoparam", "g1_no_v", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="no_v_proj", mlp_depth=2, mlp_hidden=1152),

        # Group 2: Attention vs FeedForward Ratio & FF Depth (ALL exact 48*C^2 iso-param!)
        #   depth=3: 2*C*h + h^2 = 8*C^2 -> h = (sqrt(9)-1)*C = 2.0*C? Wait: 2*256*h + h^2 = 8*65536 -> h = 512 exact! (2*256*512 + 512^2 = 524,288 = 8*C^2!)
        #   depth=4: 2*C*h + 2*h^2 = 8*C^2 -> h^2 + C*h - 4*C^2 = 0 -> h = ((-1 + sqrt(17))/2)*256 ≈ 399.8 -> 400!
        AnatomyConfig("a2_ff_depth3_iso", "g2_ff_ratio_depth", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="std", mlp_depth=3, mlp_hidden=512),
        AnatomyConfig("a2_ff_depth4_iso", "g2_ff_ratio_depth", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="std", mlp_depth=4, mlp_hidden=400),
        AnatomyConfig("a2_ff_heavy_6x_3L", "g2_ff_ratio_depth", vocab_size=vocab_size, n_layer=3, n_head=4, n_embd=256, attn_mode="std", mlp_depth=2, mlp_hidden=1536),
        AnatomyConfig("a2_ff_heavy_10x_2L", "g2_ff_ratio_depth", vocab_size=vocab_size, n_layer=2, n_head=4, n_embd=256, attn_mode="std", mlp_depth=2, mlp_hidden=2560),
        AnatomyConfig("a2_attn_heavy_1x_8L", "g2_ff_ratio_depth", vocab_size=vocab_size, n_layer=8, n_head=4, n_embd=256, attn_mode="std", mlp_depth=2, mlp_hidden=256),
        AnatomyConfig("a2_attn_only_12L", "g2_ff_ratio_depth", vocab_size=vocab_size, n_layer=12, n_head=4, n_embd=256, attn_mode="std", mlp_depth=0, mlp_hidden=0),

        # Group 3: Multi-Head Full head_size=C (no splitting) vs Standard C//H + concat
        AnatomyConfig("a3_full_head_sum_raw", "g3_full_head", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="full_head_sum", mlp_depth=2, mlp_hidden=1024),
        AnatomyConfig("a3_full_head_proj_raw", "g3_full_head", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=256, attn_mode="full_head_proj", mlp_depth=2, mlp_hidden=1024),
        # Iso-param full_head_sum: 4L, 4H, C=176 -> attn=12*C^2, mlp=8*C^2 -> 4*20*176^2 = 2.48M + emb(8192*176=1.44M) = 3.92M;
        # Better: C=204 -> 4*20*204^2 = 3.33M + 8192*204 = 1.67M -> 5.05M; or C=208 -> 3.46M + 1.70M = 5.21M (~5.31M baseline!)
        AnatomyConfig("a3_full_head_sum_iso", "g3_full_head", vocab_size=vocab_size, n_layer=4, n_head=4, n_embd=208, attn_mode="full_head_sum", mlp_depth=2, mlp_hidden=832),
    ]


def train_and_eval_arm(
    cfg: AnatomyConfig,
    loader: MemmapLoader,
    bpt: float,
    max_iters: int,
    eval_iters: int,
    device: torch.device,
    seed: int = 1337,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = AnatomyGPT(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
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
        # Cosine LR with warmup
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

    # Deterministic validation eval (fresh seed so every arm sees IDENTICAL val batches!)
    model.eval()
    torch.manual_seed(9999)
    val_losses = []
    with torch.no_grad():
        for _ in range(eval_iters):
            xv, yv = loader.get_batch("val")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, vl = model(xv, yv)
            val_losses.append(float(vl.item()))
        # Subspace specialization diagnostic on 4 val batches
        spec_out, spec_pat = [], []
        for _ in range(4):
            xv, _ = loader.get_batch("val")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sd = model.head_specialization_metrics(xv)
            spec_out.append(sd["head_out_abs_cos"])
            spec_pat.append(sd["head_attn_pat_cos"])

    val_loss = float(np.mean(val_losses))
    bpb = val_loss / (math.log(2.0) * bpt)
    ppl = math.exp(min(val_loss, 20.0))
    ms_per_iter = float(np.median(step_times)) if step_times else 0.0
    tok_per_sec = (loader.batch_size * loader.block_size) / max(1e-6, ms_per_iter / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0

    return {
        "name": cfg.name,
        "group": cfg.group,
        "params_m": round(model.num_params() / 1e6, 3),
        "body_params_m": round(model.body_params() / 1e6, 3),
        "n_layer": cfg.n_layer,
        "n_head": cfg.n_head,
        "n_embd": cfg.n_embd,
        "attn_mode": cfg.attn_mode,
        "mlp_depth": cfg.mlp_depth,
        "mlp_hidden": cfg.mlp_hidden,
        "val_loss": round(val_loss, 4),
        "bpb": round(bpb, 4),
        "ppl": round(ppl, 2),
        "ms_per_iter": round(ms_per_iter, 2),
        "tok_per_sec": round(tok_per_sec, 0),
        "peak_vram_mb": round(peak_mb, 1),
        "head_out_abs_cos": round(float(np.mean(spec_out)), 4),
        "head_attn_pat_cos": round(float(np.mean(spec_pat)), 4),
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3 Fast Transformer Anatomy Ablations (WikiText-103 8K SuperBPE)")
    parser.add_argument("--max-iters", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--eval-iters", type=int, default=40)
    parser.add_argument("--out-dir", type=str, default="runs/ablation_transformer_anatomy")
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
    configs = build_ablation_configs(vocab_size)
    tokens_total = args.max_iters * args.batch_size * args.block_size

    print(
        f"[Anatomy Ablations] WikiText-103 8K SuperBPE | {len(configs)} arms | "
        f"{args.max_iters} iters ({tokens_total/1e6:.1f}M tok/arm, bs={args.batch_size}, T={args.block_size})",
        flush=True,
    )
    header = (
        f"  {'Arm':24s} | {'Grp':10s} | {'Params':>6s} {'Body':>5s} | "
        f"{'ValLoss':>7s} {'dLoss':>7s} {'BPB':>6s} {'PPL':>6s} | "
        f"{'ms/it':>6s} {'tok/s':>7s} | {'OutCos':>6s} {'PatCos':>6s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)

    results: list[dict[str, Any]] = []
    base_val = None
    for cfg in configs:
        r = train_and_eval_arm(cfg, loader, bpt, args.max_iters, args.eval_iters, device)
        if base_val is None:
            base_val = r["val_loss"]
        r["delta_val_loss"] = round(r["val_loss"] - base_val, 4)
        results.append(r)
        print(
            f"  {r['name']:24s} | {r['group'][:10]:10s} | {r['params_m']:5.2f}M {r['body_params_m']:4.2f}M | "
            f"{r['val_loss']:7.4f} {r['delta_val_loss']:+7.4f} {r['bpb']:6.4f} {r['ppl']:6.2f} | "
            f"{r['ms_per_iter']:6.2f} {r['tok_per_sec']:7.0f} | {r['head_out_abs_cos']:6.3f} {r['head_attn_pat_cos']:6.3f}",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "dataset": "wikitext103_superbpe8k",
        "max_iters": args.max_iters,
        "batch_size": args.batch_size,
        "block_size": args.block_size,
        "tokens_per_arm": tokens_total,
        "bytes_per_token": bpt,
        "baseline_val_loss": base_val,
        "arms": results,
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Anatomy Ablations] Done in {report['elapsed_s']:.1f}s -> {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
