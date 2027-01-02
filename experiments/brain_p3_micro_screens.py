"""Priority 3: Fast From-Scratch Brain-Like Small-Network Micro-Screens.

Screens ALL FOUR brain-like architectural siblings at fast micro-budget (8L/8H/512d,
~29M params on 8K SuperBPE WikiText-103, 2,500 iters = ~12-18 min each on RTX 3060)
against the exact same iso-parameter, iso-byte flat ``ModernGPT`` baseline:

  - ``p3_base_modern``:    Flat 8L ModernGPT (xIELU, AttnRes, Canon, QK-Norm, G1 gate)
  - ``p3_1_looped``:       From-Scratch Looped ModernGPT (2 + 4*R + 2, R in {1..3})
                           + post-eval at R=1,2,3,4 & swap_batch causal delta-CE!
  - ``p3_2_deltanet_swa``: Hybrid 50/50 Gated DeltaNet + Sliding-Window Attention (W=128)
                           + post-eval length extrapolation at T=512, 1024, 2048!
  - ``p3_3_jepa_sigreg``:  ModernGPT + LLM-JEPA (lambda=0.10, k=4) + SIGReg (mu=0.05)
                           + post-eval representation eRank & cross-entity key cosine!
  - ``p3_4_cortical_topk``:ModernGPT with Cortical Sparse TopK MLP (6% active)
                           + post-eval representation eRank & cross-entity key cosine!

Usage:
  .venv/bin/python experiments/brain_p3_micro_screens.py --variant all --max-iters 2500
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ai_playground.data import MemmapLoader
from ai_playground.lib.optimizers import NorMuonAdamWBuilder
from ai_playground.lib.plasticity.metrics import activation_geometry
from ai_playground.lib.tokenizers import CustomBPETokenizer
from ai_playground.models.modern_gpt import ModernGPT, ModernGPTConfig
from ai_playground.train import TrainConfig, train


DATA_DIR = Path("data/wikitext103_superbpe8k")
TOK_META = DATA_DIR / "meta.pkl"


def _load_bpb_factor(data_dir: Path = DATA_DIR) -> tuple[float, int]:
    with (data_dir / "meta.pkl").open("rb") as f:
        meta = pickle.load(f)
    bpt = float(meta["bytes_per_token"])
    vocab_size = int(meta["vocab_size"])
    padded_v = ((vocab_size + 63) // 64) * 64
    return bpt, padded_v


@torch.no_grad()
def eval_val_bpb_at_length(
    model: ModernGPT,
    val_mm: np.memmap,
    seq_len: int,
    bpt: float,
    device: torch.device,
    n_chunks: int = 16,
    num_loop_steps: int | None = None,
    swap_loop_batch: bool = False,
) -> float:
    model.eval()
    total_ce = 0.0
    count = 0
    step = seq_len + 1
    batch_sz = 2 if swap_loop_batch else 1
    for i in range(0, min(n_chunks, (len(val_mm) // step) - batch_sz), batch_sz):
        xs, ys = [], []
        for b in range(batch_sz):
            s = (i + b) * step
            chunk = torch.from_numpy(np.asarray(val_mm[s : s + step], dtype=np.int64))
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        x = torch.stack(xs, dim=0).to(device)
        y = torch.stack(ys, dim=0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_hidden(x, num_loop_steps=num_loop_steps, swap_loop_batch=swap_loop_batch)
            logits = model.lm_head(h)
        ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1)).item()
        total_ce += ce
        count += 1
    mean_ce = total_ce / max(1, count)
    return mean_ce / (math.log(2.0) * bpt)


@torch.no_grad()
def eval_entity_key_collision(model: ModernGPT, device: torch.device, data_dir: Path = DATA_DIR) -> dict[str, float]:
    """Measure mid-layer cross-entity key cosine collision & activation eRank on identical syntax."""
    tok_path = data_dir / "tokenizer.json"
    if not tok_path.exists():
        tok_path = DATA_DIR / "tokenizer.json"
    tok = CustomBPETokenizer.load(tok_path)
    entities = ["Alden", "Bram", "Corin", "Daria", "Elowen", "Fintan", "Garrick", "Helena"]
    prompts = [f"According to municipal records, {e} specializes in crafting" for e in entities]
    model.eval()
    keys = []
    all_h = []
    for p in prompts:
        ids = torch.tensor(tok.encode(p), dtype=torch.long).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_hidden(ids)
        keys.append(F.normalize(h[0, -1, :].float(), p=2, dim=-1))
        all_h.append(h.float())
    cos_vals = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            cos_vals.append(float((keys[i] * keys[j]).sum().item()))
    geom = activation_geometry(torch.cat(all_h, dim=1))
    return {
        "cross_entity_cos": round(float(np.mean(cos_vals)), 4),
        "hidden_erank": round(float(geom["erank"]), 2),
        "hidden_top1": round(float(geom["top1_energy_ratio"]), 4),
    }


def build_variant_config(variant: str, vocab_size: int) -> ModernGPTConfig:
    base = dict(
        vocab_size=vocab_size,
        block_size=512,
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
        z_loss_weight=1e-4,
        use_fused_linear_ce=True,
        ce_chunk_size=1024,
    )
    if variant == "p3_base_modern":
        return ModernGPTConfig(**base)
    if variant == "p3_1_looped":
        base.update(loop_middle=True, loop_prelude=2, loop_coda=2, loop_eval_steps=2, loop_train_max_steps=3, residual_mode="standard")
        return ModernGPTConfig(**base)
    if variant == "p3_2_deltanet_swa":
        base.update(hybrid_deltanet=True, swa_window=128, deltanet_chunk_size=32, residual_mode="standard")
        return ModernGPTConfig(**base)
    if variant == "p3_3_jepa_sigreg":
        base.update(jepa_weight=0.10, jepa_horizon=4, sigreg_weight=0.05)
        return ModernGPTConfig(**base)
    if variant == "p3_4_cortical_topk":
        base.update(activation="topk", topk_frac=0.06)
        return ModernGPTConfig(**base)
    if variant == "p3_5_deltanet_jepa":
        base.update(hybrid_deltanet=True, swa_window=128, deltanet_chunk_size=32, residual_mode="standard", jepa_weight=0.10, jepa_horizon=4, sigreg_weight=0.05)
        return ModernGPTConfig(**base)
    if variant == "p3_6_deltanet_3to1":
        base.update(hybrid_deltanet=True, swa_window=128, swa_every_n=4, deltanet_chunk_size=32, residual_mode="standard")
        return ModernGPTConfig(**base)
    if variant == "p3_7_deltanet_attnres":
        base.update(hybrid_deltanet=True, swa_window=128, swa_every_n=2, deltanet_chunk_size=32, residual_mode="attn_res")
        return ModernGPTConfig(**base)
    if variant == "p3_8_deltanet_swa256":
        base.update(hybrid_deltanet=True, swa_window=256, swa_every_n=2, deltanet_chunk_size=32, residual_mode="standard")
        return ModernGPTConfig(**base)
    if variant == "p3_9_deltanet_swa256_jepa":
        base.update(
            hybrid_deltanet=True,
            swa_window=256,
            swa_every_n=2,
            deltanet_chunk_size=32,
            residual_mode="standard",
            jepa_weight=0.10,
            jepa_horizon=4,
            sigreg_weight=0.05,
        )
        return ModernGPTConfig(**base)
    if variant == "p3_10_deltanet_3to1_swa256":
        base.update(hybrid_deltanet=True, swa_window=256, swa_every_n=4, deltanet_chunk_size=32, residual_mode="standard")
        return ModernGPTConfig(**base)
    if variant == "p3_11_deltanet_3to1_swa256_jepa":
        base.update(
            hybrid_deltanet=True,
            swa_window=256,
            swa_every_n=4,
            deltanet_chunk_size=32,
            residual_mode="standard",
            jepa_weight=0.10,
            jepa_horizon=4,
            sigreg_weight=0.05,
        )
        return ModernGPTConfig(**base)
    if variant == "p3_12_deltanet_swa256_moe":
        # H5.5: Exact Iso-Active-FLOPs DeepSeekMoE (1 shared 512 + top-2/6 routed 640 = 1792 active hidden!)
        base.update(
            hybrid_deltanet=True,
            swa_window=256,
            swa_every_n=2,
            deltanet_chunk_size=32,
            residual_mode="standard",
            use_moe=True,
            moe_shared_dim=512,
            moe_routed_experts=6,
            moe_top_k=2,
            moe_expert_dim=640,
            moe_bias_lr=1e-3,
        )
        return ModernGPTConfig(**base)
    raise ValueError(f"Unknown variant: {variant}")


def run_variant(variant: str, out_root: Path, max_iters: int, device: torch.device, resume_from: str | None = None, data_dir: Path = DATA_DIR) -> dict[str, Any]:
    bpt, vocab_size = _load_bpb_factor(data_dir)
    out_dir = out_root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_variant_config(variant, vocab_size)
    model = ModernGPT(cfg, verbose=True).to(device)
    n_params = model.get_num_params()

    print(f"\n================ P3 MICRO-SCREEN: {variant} ({n_params/1e6:.2f}M params, {data_dir.name}) ================", flush=True)
    loader = MemmapLoader(data_dir=data_dir, block_size=512, batch_size=16, device=str(device))
    opt_builder = NorMuonAdamWBuilder(
        muon_lr=0.015,
        adam_lr=2.5e-3,
        muon_weight_decay=0.1,
        adam_weight_decay=0.01,
        ortho_method="polar_express",
        ortho_steps=5,
        use_normuon=True,
        cautious_wd=True,
        verbose=False,
    )
    train_cfg = TrainConfig(
        out_dir=str(out_dir),
        dataset=data_dir.name,
        eval_interval=500,
        eval_iters=40,
        log_interval=100,
        always_save_checkpoint=True,
        save_interval=max_iters,
        resume_from=resume_from,
        gradient_accumulation_steps=4,
        batch_size=16,
        block_size=512,
        learning_rate=0.015,
        max_iters=max_iters,
        decay_lr=True,
        lr_schedule="wsd",
        wsd_decay_frac=0.20,
        warmup_iters=150,
        lr_decay_iters=max_iters,
        min_lr=1.5e-4,
        grad_clip=1.0,
        seed=1337,
        device=str(device),
        dtype="bfloat16",
        allow_fp16_accumulation=False,
        compile=False,
        rich_eval=True,
    )
    t0 = time.perf_counter()
    summary = train(model, loader, opt_builder, train_cfg)
    elapsed = time.perf_counter() - t0

    # Post-training capability probes!
    val_mm = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    bpb_512 = eval_val_bpb_at_length(model, val_mm, 512, bpt, device, n_chunks=24)
    bpb_1024 = eval_val_bpb_at_length(model, val_mm, 1024, bpt, device, n_chunks=12)
    bpb_2048 = eval_val_bpb_at_length(model, val_mm, 2048, bpt, device, n_chunks=8)
    bpb_4096 = eval_val_bpb_at_length(model, val_mm, 4096, bpt, device, n_chunks=4)
    ent_diag = eval_entity_key_collision(model, device, data_dir=data_dir)

    extra: dict[str, Any] = {
        "bpb_t512": round(bpb_512, 4),
        "bpb_t1024": round(bpb_1024, 4),
        "bpb_t2048": round(bpb_2048, 4),
        "bpb_t4096": round(bpb_4096, 4),
        "entity_diag": ent_diag,
    }
    if variant == "p3_1_looped":
        r_bpbs = {f"r{r}": round(eval_val_bpb_at_length(model, val_mm, 512, bpt, device, n_chunks=16, num_loop_steps=r), 4) for r in (1, 2, 3, 4)}
        bpb_r3_swap = round(eval_val_bpb_at_length(model, val_mm, 512, bpt, device, n_chunks=16, num_loop_steps=3, swap_loop_batch=True), 4)
        extra["loop_bpbs"] = r_bpbs
        extra["loop_r3_swap_bpb"] = bpb_r3_swap
        extra["d_bpb_swap_r3"] = round(bpb_r3_swap - r_bpbs["r3"], 4)

    if cfg.use_moe:
        loads = [blk.mlp.last_expert_load.detach().cpu().tolist() for blk in model.blocks if hasattr(blk.mlp, "last_expert_load")]
        if loads:
            arr = np.asarray(loads, dtype=np.float64)
            extra["moe_mean_expert_load"] = [round(float(x), 4) for x in arr.mean(axis=0)]
            extra["moe_max_min_load_ratio"] = round(float(arr.max() / max(1e-6, arr.min())), 3)

    res = {
        "variant": variant,
        "params_m": round(n_params / 1e6, 3),
        "best_val_loss": round(float(summary["best_val_loss"]), 4),
        "final_val_loss": round(float(summary["final_val_loss"]), 4),
        "elapsed_s": round(elapsed, 1),
        **extra,
    }
    print(f"  [P3 RESULT] {variant}: {json.dumps(res)}", flush=True)
    (out_dir / "p3_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 3 Brain-Like Architecture Micro-Screens")
    parser.add_argument(
        "--variant",
        type=str,
        default="all",
        choices=["all", "p3_base_modern", "p3_1_looped", "p3_2_deltanet_swa", "p3_3_jepa_sigreg", "p3_4_cortical_topk", "p3_5_deltanet_jepa", "p3_6_deltanet_3to1", "p3_7_deltanet_attnres", "p3_8_deltanet_swa256", "p3_9_deltanet_swa256_jepa", "p3_10_deltanet_3to1_swa256", "p3_11_deltanet_3to1_swa256_jepa", "p3_12_deltanet_swa256_moe"],
    )
    parser.add_argument("--max-iters", type=int, default=2500)
    parser.add_argument("--out-root", type=str, default="runs/brain_p3_micro")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    data_dir = Path(args.data_dir)

    variants = (
        ["p3_base_modern", "p3_1_looped", "p3_2_deltanet_swa", "p3_3_jepa_sigreg", "p3_4_cortical_topk"]
        if args.variant == "all"
        else [args.variant]
    )
    results = {}
    for v in variants:
        results[v] = run_variant(v, out_root, args.max_iters, device, resume_from=args.resume, data_dir=data_dir)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_root / "summary_all.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[P3] All requested micro-screens complete -> {out_root / 'summary_all.json'}", flush=True)


if __name__ == "__main__":
    main()
