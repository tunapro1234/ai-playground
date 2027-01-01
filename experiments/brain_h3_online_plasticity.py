"""H3.8: Cross-Architecture Online Continual Plasticity Shootout (30M FineWeb-Edu Backbones).

Bridges our Brain-Like Architectures plane (H3) and Plastic Brain & Continual Learning plane:
takes all converged single-epoch FineWeb-Edu 30M backbones (trained on the exact same 393M
unseen tokens with the exact same 8K SuperBPE tokenizer) and stress-tests them under an
identical zero-reset online continual adaptation marathon:

  1. Piece 1A Epistemic Surprise Gate (blocks 15% & 100% Noisy-TV storms)
  2. RMS-Normalized Dual AlphaEdit Fast Memory (middle attn.c_proj + mlp.c_proj)
  3. RMS-Normalized Causal Entity-Trace Episodic Slot Bank (middle residual stream)
  4. Multi-Domain OOD Stream: TinyShakespeare + Python Repo Code + WikiText-103 + Guild Entities
  5. Post-Marathon Holdout Evaluation: FineWeb-Edu forgetting (FW_fgt), D2 Entity->Attr recall, eRank

Research question: Does pretraining from scratch with native online fast-weight recurrence
(Gated DeltaNet + SWA, 1:1 or 3:1) or latent predictive regularization (LLM-JEPA + SIGReg)
yield superior downstream continual plasticity or lower forgetting than flat Full Attention?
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
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.plasticity.episodic_memory import (
    EpisodicSlotConfig,
    HookedDeltaRuleFastMemory,
    HookedFastMemoryConfig,
    SparseEpisodicSlotMemory,
)
from ai_playground.lib.plasticity.metrics import pure_ce_and_z
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator
from ai_playground.lib.tokenizers.custom_bpe import CustomBPETokenizer
from ai_playground.models.modern_gpt import ModernGPT, ModernGPTConfig

FW_DIR = Path("data/fineweb_edu_superbpe8k")
WT_DIR = Path("data/wikitext103_superbpe8k")

ENTITY_FACTS = [
    ("In the northern archive, Alden crafts ceremonial glass lanterns for travelers.",
     "In the northern archive, Alden crafts ceremonial", " glass", " iron"),
    ("By the eastern harbor, Bram brews spiced amber cider from mountain pears.",
     "By the eastern harbor, Bram brews spiced", " amber", " silver"),
    ("Inside the clocktower, Corin tunes brass pendulums with velvet gloves.",
     "Inside the clocktower, Corin tunes brass", " pendulums", " mirrors"),
    ("Near the basalt quarry, Daria carves obsidian compasses for navigators.",
     "Near the basalt quarry, Daria carves obsidian", " compasses", " drums"),
    ("At the highland observatory, Elowen polishes quartz lenses before dusk.",
     "At the highland observatory, Elowen polishes quartz", " lenses", " bells"),
    ("Along the cedar bridge, Fintan weaves indigo tapestries depicting comets.",
     "Along the cedar bridge, Fintan weaves indigo", " tapestries", " ropes"),
]


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[ModernGPT, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("model_args", ckpt.get("model_config"))
    valid_fields = set(ModernGPTConfig.__dataclass_fields__.keys())
    clean_cfg = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    cfg = ModernGPTConfig(**clean_cfg)
    model = ModernGPT(cfg, verbose=False).to(device)
    sd = ckpt["model"]
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, model.get_num_params()


def _make_chunks_from_ids(ids: list[int] | np.ndarray, chunk_len: int, n_chunks: int, stride: int | None = None) -> list[torch.Tensor]:
    step = stride or (chunk_len + 1)
    chunks = []
    for i in range(n_chunks):
        s = i * step
        if s + chunk_len + 1 <= len(ids):
            arr = np.asarray(ids[s : s + chunk_len + 1], dtype=np.int64)
            chunks.append(torch.from_numpy(arr))
    return chunks


def _build_ood_streams(tok: CustomBPETokenizer, chunk_len: int = 256) -> dict[str, list[torch.Tensor]]:
    # 1. FineWeb clean calibration & holdout
    fw_train = np.memmap(FW_DIR / "train.bin", dtype=np.uint16, mode="r")
    fw_val = np.memmap(FW_DIR / "val.bin", dtype=np.uint16, mode="r")
    cal_chunks = _make_chunks_from_ids(fw_train[: 40 * (chunk_len + 1)], chunk_len, 16)
    holdout_chunks = _make_chunks_from_ids(fw_val, chunk_len, 24)

    # 2. Python repo source code
    src_root = Path(__file__).resolve().parents[1] / "src" / "ai_playground"
    code_txt = "\n\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in sorted(src_root.rglob("*.py")))
    code_chunks = _make_chunks_from_ids(tok.encode(code_txt), chunk_len, 6)

    # 3. TinyShakespeare (if present, else synthetic literary fallback)
    shak_path = Path("data/tinyshakespeare/input.txt")
    if shak_path.exists():
        shak_txt = shak_path.read_text(encoding="utf-8", errors="ignore")[:80000]
    else:
        shak_txt = "To be, or not to be, that is the question. " * 600
    shak_chunks = _make_chunks_from_ids(tok.encode(shak_txt), chunk_len, 6)

    # 4. WikiText-103 OOD prose (re-encoded with FineWeb 8K tokenizer)
    wt_tok_path = WT_DIR / "tokenizer.json"
    wt_val_path = WT_DIR / "val.bin"
    if wt_tok_path.exists() and wt_val_path.exists():
        wt_tok = CustomBPETokenizer.load(wt_tok_path)
        wt_mm = np.memmap(wt_val_path, dtype=np.uint16, mode="r")
        wt_txt = wt_tok.decode(wt_mm[:15000].tolist())
        wt_chunks = _make_chunks_from_ids(tok.encode(wt_txt), chunk_len, 6)
    else:
        wt_chunks = _make_chunks_from_ids(fw_val[100000:], chunk_len, 6)

    return {
        "cal": cal_chunks,
        "holdout": holdout_chunks,
        "code": code_chunks,
        "shakespeare": shak_chunks,
        "wikitext": wt_chunks,
    }


def _probe_one_step_oos_lp(model: ModernGPT, chunk: torch.Tensor, device: torch.device) -> tuple[float, float, torch.Tensor]:
    """Fast 1-step leave-future-out learning-progress probe on middle MLP c_proj (layer 4)."""
    x = chunk[:-1].unsqueeze(0).to(device)
    y = chunk[1:].unsqueeze(0).to(device)
    T = x.size(1)
    half = max(16, T // 2)
    mod = model.blocks[4].mlp.c_proj
    w_orig = mod.weight.detach().clone()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits0 = model.lm_head(model.forward_hidden(x))
        nll0, ent0, _ = pure_ce_and_z(logits0, y)
    pre_oos = float(nll0[0, half:].mean().item())
    pre_ent = float(ent0[0, half:].mean().item())

    mod.weight.requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits_p = model.lm_head(model.forward_hidden(x[:, :half]))
        loss_p = F.cross_entropy(logits_p.reshape(-1, logits_p.size(-1)).float(), y[:, :half].reshape(-1))
    grad = torch.autograd.grad(loss_p, mod.weight)[0]
    mod.weight.requires_grad_(False)
    with torch.no_grad():
        g_norm = grad.float().norm().clamp_min(1e-6)
        mod.weight.add_((-0.02 / g_norm) * grad.to(mod.weight.dtype))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits1 = model.lm_head(model.forward_hidden(x))
            nll1, ent1, _ = pure_ce_and_z(logits1, y)
        post_oos = float(nll1[0, half:].mean().item())
        post_ent = float(ent1[0, half:].mean().item())
        mod.weight.copy_(w_orig)

    return pre_oos - post_oos, pre_ent - post_ent, nll0.squeeze(0).cpu()


def evaluate_backbone(
    name: str,
    ckpt_path: Path,
    streams: dict[str, list[torch.Tensor]],
    tok: CustomBPETokenizer,
    vocab_size: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, n_params = _load_model_from_ckpt(ckpt_path, device)
    fwd_fn = lambda x: model.lm_head(model.forward_hidden(x))

    dual_targets = {
        "blocks.3.mlp.c_proj": model.blocks[3].mlp.c_proj,
        "blocks.4.mlp.c_proj": model.blocks[4].mlp.c_proj,
        "blocks.3.attn.c_proj": model.blocks[3].attn.c_proj,
        "blocks.4.attn.c_proj": model.blocks[4].attn.c_proj,
    }
    slot_targets = {"blocks.4.mlp": model.blocks[4].mlp, "blocks.5.mlp": model.blocks[5].mlp}
    specs = {n: (m.in_features, m.out_features) for n, m in dual_targets.items()}

    fm = HookedDeltaRuleFastMemory(
        specs,
        HookedFastMemoryConfig(
            top_k_frac=0.05,
            eta=0.35,
            slot_reg=0.25,
            huber_delta=1.0,
            frob_cap=4.0,
            inner_steps=3,
            alpha_null=0.8,
            null_rank=64,
            rms_normalize=True,
            svd_every_step=False,
        ),
    ).to(device)
    fm.fit_clean_subspace(fwd_fn, dual_targets, streams["cal"], device)

    slots = SparseEpisodicSlotMemory(
        {n: model.config.n_embd for n in slot_targets},
        EpisodicSlotConfig(
            capacity=2048,
            whiten_rank=48,
            alpha_whiten=0.98,
            trace_decay=0.88,
            trace_power=2.0,
            write_gate_thresh=0.15,
            min_error_norm=0.05,
            sim_thresh=0.35,
            read_temp=0.05,
            read_scale=0.10,
            huber_delta=1.0,
            inner_steps=2,
            rms_normalize=True,
            svd_every_step=False,
        ),
    ).to(device)
    slots.fit_clean_subspace(fwd_fn, slot_targets, streams["cal"], device)

    ln_v = math.log(vocab_size)
    modulator = SurpriseModulator(
        SurpriseConfig(
            lambda_entropy=0.08,
            tau_lp=0.04,
            kappa_lp=0.02,
            tau_floor=ln_v - 0.55,
            kappa_floor=0.45,
            tau_spike=ln_v + 0.5,
        )
    )

    def _forward_plastic(x: torch.Tensor, f_st: Any, s_st: Any) -> torch.Tensor:
        def _with_slots(inp: torch.Tensor) -> torch.Tensor:
            return slots.forward_with_state(fwd_fn, slot_targets, inp, s_st)
        return fm.forward_with_state(_with_slots, dual_targets, x, f_st)

    @torch.no_grad()
    def _eval_ce(ch: torch.Tensor, f_st: Any, s_st: Any) -> float:
        x = ch[:-1].unsqueeze(0).to(device)
        y = ch[1:].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = _forward_plastic(x, f_st, s_st)
        return float(pure_ce_and_z(logits, y)[0].mean().item())

    @torch.no_grad()
    def _eval_margin(prompt_ids: torch.Tensor, pos_id: int, neg_id: int, f_st: Any, s_st: Any) -> float:
        x = prompt_ids.unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = _forward_plastic(x, f_st, s_st)
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float((lp[pos_id] - lp[neg_id]).item())

    # Precompute Noisy-TV storms
    rng = np.random.default_rng(42)
    ntv_100 = torch.from_numpy(rng.integers(0, vocab_size, size=(257,), dtype=np.int64))
    ntv_15 = streams["cal"][0].clone()
    mask15 = rng.random(ntv_15.numel()) < 0.15
    ntv_15[torch.from_numpy(mask15)] = torch.from_numpy(rng.integers(0, vocab_size, size=int(mask15.sum()), dtype=np.int64))

    # Build entity items
    fact_chunks, fact_evals = [], []
    for passage, prompt, pos_str, neg_str in ENTITY_FACTS:
        fact_chunks.append(torch.tensor(tok.encode(passage), dtype=torch.long))
        p_ids = torch.tensor(tok.encode(prompt), dtype=torch.long)
        pos_id = tok.encode(pos_str)[0]
        neg_id = tok.encode(neg_str)[0]
        fact_evals.append((p_ids, pos_id, neg_id))

    # Frozen baseline
    f_zero = fm.init_state(device)
    s_zero = slots.init_state(device)
    base_holdout = float(np.mean([_eval_ce(ch, f_zero, s_zero) for ch in streams["holdout"]]))
    base_dom = {
        "shakespeare": float(np.mean([_eval_ce(ch, f_zero, s_zero) for ch in streams["shakespeare"]])),
        "code": float(np.mean([_eval_ce(ch, f_zero, s_zero) for ch in streams["code"]])),
        "wikitext": float(np.mean([_eval_ce(ch, f_zero, s_zero) for ch in streams["wikitext"]])),
    }
    base_dom_mean = float(np.mean(list(base_dom.values())))
    base_fact_m = float(np.mean([_eval_margin(p, pos, neg, f_zero, s_zero) for p, pos, neg in fact_evals]))

    # Continual plastic marathon (zero resets!)
    f_st = fm.init_state(device)
    s_st = slots.init_state(device)
    dom_adapt_ces: dict[str, list[float]] = {"shakespeare": [], "code": [], "wikitext": []}
    ntv_gates: list[float] = []
    clean_gates: list[float] = []

    marathon: list[tuple[str, str, torch.Tensor]] = []
    for ch in streams["shakespeare"]:
        marathon.append(("shakespeare", "domain", ch))
    marathon.append(("ntv_15", "ntv", ntv_15))
    marathon.append(("ntv_100", "ntv", ntv_100))
    for ch in streams["code"]:
        marathon.append(("code", "domain", ch))
    for ch in fact_chunks:
        marathon.append(("entity_fact", "fact", ch))
    marathon.append(("ntv_100", "ntv", ntv_100))
    for ch in streams["wikitext"]:
        marathon.append(("wikitext", "domain", ch))

    for tag, kind, ch in marathon:
        if kind == "domain":
            dom_adapt_ces[tag].append(_eval_ce(ch, f_st, s_st))
        if kind == "fact":
            gate = torch.ones(ch.numel() - 1)
            s_st, _ = slots.update_state_from_chunk(fwd_fn, slot_targets, ch, s_st, gate, device)
        else:
            dce, dh, nll_tok = _probe_one_step_oos_lp(model, ch, device)
            sig = modulator.compute_chunk_gate(nll_tok, dce, dh)
            gate = sig["token_gate"]
            g_mean = float(gate.mean().item())
            if kind == "ntv":
                ntv_gates.append(g_mean)
            else:
                clean_gates.append(g_mean)
            if g_mean > 0.02:
                f_st, _ = fm.update_state_from_chunk(fwd_fn, dual_targets, ch, f_st, gate, device)

    post_holdout = float(np.mean([_eval_ce(ch, f_st, s_st) for ch in streams["holdout"]]))
    post_dom_mean = float(np.mean([float(np.mean(v)) for v in dom_adapt_ces.values()]))
    post_fact_m = float(np.mean([_eval_margin(p, pos, neg, f_st, s_st) for p, pos, neg in fact_evals]))
    f_diag = fm.compute_diagnostics(f_st, force_svd=True)

    return {
        "params_m": round(n_params / 1e6, 3),
        "base_holdout_ce": round(base_holdout, 4),
        "post_holdout_ce": round(post_holdout, 4),
        "fw_forgetting": round(post_holdout - base_holdout, 4),
        "base_ood_ce": round(base_dom_mean, 4),
        "adapt_ood_ce": round(post_dom_mean, 4),
        "ood_adapt_gain": round(base_dom_mean - post_dom_mean, 4),
        "fact_margin_gain": round(post_fact_m - base_fact_m, 4),
        "clean_gate_mean": round(float(np.mean(clean_gates)), 4) if clean_gates else 0.0,
        "ntv100_gate_mean": round(float(np.mean(ntv_gates[1:])), 4) if len(ntv_gates) > 1 else 0.0,
        "fast_erank": round(float(f_diag["erank"]), 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="H3.8 Cross-Architecture Online Plasticity Shootout")
    parser.add_argument("--ckpt-root", type=str, default="runs/brain_p3_fw")
    parser.add_argument("--out-dir", type=str, default="runs/brain_h3_fw_online_plasticity")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    with (FW_DIR / "meta.pkl").open("rb") as f:
        meta = pickle.load(f)
    vocab_size = int(meta["vocab_size"])
    tok = CustomBPETokenizer.load(FW_DIR / "tokenizer.json")
    streams = _build_ood_streams(tok, chunk_len=256)

    candidates = [
        ("H3.4_ModernGPT", Path(args.ckpt_root) / "p3_base_modern" / "ckpt.pt"),
        ("H3.5_DeltaNet_SWA_1to1", Path(args.ckpt_root) / "p3_2_deltanet_swa" / "ckpt.pt"),
        ("H3.6_ModernGPT_JEPA", Path(args.ckpt_root) / "p3_3_jepa_sigreg" / "ckpt.pt"),
        ("H3.7_DeltaNet_SWA_3to1", Path(args.ckpt_root) / "p3_6_deltanet_3to1" / "ckpt.pt"),
        ("H3.9_DeltaNet_AttnRes", Path(args.ckpt_root) / "p3_7_deltanet_attnres" / "ckpt.pt"),
        ("H3.10_DeltaNet_SWA256", Path(args.ckpt_root) / "p3_8_deltanet_swa256" / "ckpt.pt"),
        ("H3.11_DeltaNet_SWA256_JEPA", Path(args.ckpt_root) / "p3_9_deltanet_swa256_jepa" / "ckpt.pt"),
    ]

    print("\n================ H3.8: CROSS-ARCHITECTURE ONLINE PLASTICITY SHOOTOUT ================", flush=True)
    results: dict[str, Any] = {}
    for name, ckpt in candidates:
        if not ckpt.exists():
            print(f"  [SKIP] {name}: checkpoint not found at {ckpt}", flush=True)
            continue
        r = evaluate_backbone(name, ckpt, streams, tok, vocab_size, device)
        results[name] = r
        print(
            f"  {name:24s} | OODGain={r['ood_adapt_gain']:+.4f} | FW_fgt={r['fw_forgetting']:+.4f} "
            f"| FactGain={r['fact_margin_gain']:+.3f} | NTV100g={r['ntv100_gate_mean']:.4f} "
            f"| eRank={r['fast_erank']:5.1f} | {r['elapsed_s']:.1f}s",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    best_adapt = max(results.items(), key=lambda kv: kv[1]["ood_adapt_gain"])[0] if results else "none"
    best_fact = max(results.items(), key=lambda kv: kv[1]["fact_margin_gain"])[0] if results else "none"
    report = {
        "backbones": results,
        "best_ood_adapt": best_adapt,
        "best_fact_binding": best_fact,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "num_params_total": 29550000,
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "best_ood_adapt": best_adapt,
                "best_fact_binding": best_fact,
                "elapsed_s": report["elapsed_s"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[H3.8] Done in {report['elapsed_s']:.1f}s | Best OOD={best_adapt} | Best Fact={best_fact}", flush=True)


if __name__ == "__main__":
    main()
