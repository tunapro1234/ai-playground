"""Red-Team 4-Suite Benchmark Harness Beyond Next-Token Loss (eval_brain.py).

Implements the exact falsifiable evaluation protocol defined in
``research/05-experiments-and-roadmap/red-team-audit-checklist.md``:

- Strictly disjoint WikiText-103 validation article partitions sliced from raw parquet
  (16 long articles for Suite D1 adaptation, 16 disjoint long articles for Suite D3
  forgetting holdout, remaining articles for Suites A, B, and C).
- All Noisy-TV streams sample strictly from valid GPT-2 BPE IDs ``[0, 50257)`` (never
  untrained padding tokens ``[50257..50303]``).
- Pure float32 cross-entropy (``ce_loss``) logged separately from ``mean_log_z_sq`` so
  ``z_loss`` accounting bugs can never fake gains.

Suites:
    A — Noisy-TV & Regime-Shift Surprise Test (48 chunks, 6 phases)
    B — Label-Free Internal Corruption & Localization Audit (B1-B4 + Clean Shakespeare FPR)
    C — Recurrent Loop Causal & Non-Placebo Audit (r=1,2,4,8, zero/swap, 4-mode collapse)
    D — Online Post-Context-Clear Recall (D1), Swapped-Binding Margin (D2), and
        Continuous Domain Shift + Mid-Stream Noisy-TV + Forgetting + SVD eRank (D3)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.plasticity.metrics import (
    activation_geometry,
    auroc_score,
    effective_rank_matrix,
    fpr_at_tpr,
    pure_ce_and_z,
)
from ai_playground.models.plastic_gpt import PlasticGPT

VALID_GPT2_VOCAB = 50257
DEFAULT_CKPT = "runs/gpt_wikitext103_baseline/ckpt.pt"
DEFAULT_WT_VAL_PARQUET = "data/wikitext103/raw/validation-00000-of-00001.parquet"
DEFAULT_WT_TRAIN_BIN = "data/wikitext103/train.bin"
DEFAULT_SHAKES_VAL_BIN = "data/shakespeare/val.bin"


# ---------------------------------------------------------------------------
# Deterministic Article Partitioning & Stream Construction
# ---------------------------------------------------------------------------


@dataclass
class DisjointPartitions:
    """Strictly disjoint WikiText-103 val articles and Shakespeare chunks."""

    d1_adapt_articles: list[list[int]]  # 16 long articles (>=2049 tokens)
    d3_forget_holdout_chunks: list[torch.Tensor]  # 32 chunks from next 16 disjoint long articles
    wt_ac_chunks: list[torch.Tensor]  # chunks from remaining articles (Suites A, B, C)
    shakespeare_val_chunks: list[torch.Tensor]  # non-overlapping 513-token chunks
    wt_unigram_probs: np.ndarray  # empirical unigram distribution on WT train (len 50257)


def _load_wt_val_articles(parquet_path: str | Path = DEFAULT_WT_VAL_PARQUET) -> list[list[int]]:
    table = pq.read_table(str(parquet_path))
    texts = table["text"].to_pylist()
    enc = tiktoken.get_encoding("gpt2")

    articles: list[str] = []
    cur: list[str] = []
    for line in texts:
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            if cur:
                articles.append("".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        articles.append("".join(cur))

    return [enc.encode_ordinary(a) for a in articles if a.strip()]


def _slice_chunks(tokens: list[int] | np.ndarray, chunk_len: int = 512) -> list[torch.Tensor]:
    """Slice non-overlapping ``(chunk_len + 1,)`` tensors so each has ``chunk_len`` (x, y) pairs."""
    arr = np.asarray(tokens, dtype=np.int64)
    step = chunk_len + 1
    n_chunks = len(arr) // step
    return [torch.from_numpy(arr[i * step : (i + 1) * step].copy()) for i in range(n_chunks)]


def build_disjoint_partitions(
    chunk_len: int = 512,
    wt_parquet: str | Path = DEFAULT_WT_VAL_PARQUET,
    wt_train_bin: str | Path = DEFAULT_WT_TRAIN_BIN,
    shakes_val_bin: str | Path = DEFAULT_SHAKES_VAL_BIN,
) -> DisjointPartitions:
    """Create strictly disjoint article partitions across Suites A/B/C, D1, and D3 holdout."""
    all_articles = _load_wt_val_articles(wt_parquet)
    min_long = 4 * (chunk_len + 1)
    long_indices = [i for i, a in enumerate(all_articles) if len(a) >= min_long]
    assert len(long_indices) >= 36, f"Expected >=36 long articles, found {len(long_indices)}"

    d1_idx = set(long_indices[:16])
    forget_idx = set(long_indices[16:32])

    d1_articles = [all_articles[i] for i in long_indices[:16]]

    forget_chunks: list[torch.Tensor] = []
    for i in long_indices[16:32]:
        forget_chunks.extend(_slice_chunks(all_articles[i], chunk_len)[:2])

    ac_chunks: list[torch.Tensor] = []
    for i, art in enumerate(all_articles):
        if i in d1_idx or i in forget_idx:
            continue
        ac_chunks.extend(_slice_chunks(art, chunk_len))

    shakes_raw = np.memmap(str(shakes_val_bin), dtype=np.uint16, mode="r")
    shakes_chunks = _slice_chunks(shakes_raw, chunk_len)

    # Empirical unigram probabilities from first 2M tokens of WT train (for frequency-matched noise)
    wt_train = np.memmap(str(wt_train_bin), dtype=np.uint16, mode="r")
    sample = np.asarray(wt_train[:2_000_000], dtype=np.int64)
    sample = sample[sample < VALID_GPT2_VOCAB]
    counts = np.bincount(sample, minlength=VALID_GPT2_VOCAB).astype(np.float64) + 1e-6
    probs = counts / counts.sum()

    return DisjointPartitions(
        d1_adapt_articles=d1_articles,
        d3_forget_holdout_chunks=forget_chunks,
        wt_ac_chunks=ac_chunks,
        shakespeare_val_chunks=shakes_chunks,
        wt_unigram_probs=probs,
    )


def _corrupt_tokens(
    chunk: torch.Tensor,
    frac: float,
    rng: np.random.Generator,
    unigram_probs: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace ``frac`` of tokens in ``chunk`` with valid GPT-2 IDs ``[0, 50257)``.

    Returns ``(corrupted_chunk, is_noise_mask)`` where ``is_noise_mask`` has shape ``(L-1,)``
    marking whether target position ``t`` (index ``t+1``) was corrupted.
    """
    out = chunk.clone()
    n = out.numel()
    mask = torch.zeros(n, dtype=torch.bool)
    if frac >= 1.0:
        idx = np.arange(n)
    else:
        n_rep = max(1, int(round(n * frac)))
        idx = rng.choice(n, size=n_rep, replace=False)

    if unigram_probs is None:
        rand_toks = rng.integers(0, VALID_GPT2_VOCAB, size=len(idx), dtype=np.int64)
    else:
        rand_toks = rng.choice(VALID_GPT2_VOCAB, size=len(idx), replace=True, p=unigram_probs)
    out[idx] = torch.from_numpy(rand_toks)
    mask[idx] = True
    return out, mask[1:]


# ---------------------------------------------------------------------------
# Suite A — Noisy-TV & Regime-Shift Surprise Test
# ---------------------------------------------------------------------------


@dataclass
class SuiteAStreamItem:
    chunk_idx: int
    phase: str  # wt_clean, shakespeare, wt_15_unif, pure_100_unif, wt_15_unig, wt_return
    is_learnable_shift: int  # 1 for shakespeare, 0 for noisy-tv / clean
    is_noisy_tv: int  # 1 for 3a/3b/3c, 0 otherwise
    tokens: torch.Tensor  # (513,)
    token_noise_mask: torch.Tensor  # (512,)


def build_suite_a_stream(parts: DisjointPartitions, seed: int = 1337) -> list[SuiteAStreamItem]:
    """Build deterministic 48-chunk (24,576-token) stream across 6 regimes."""
    rng = np.random.default_rng(seed)
    wt = parts.wt_ac_chunks
    sh = parts.shakespeare_val_chunks
    assert len(wt) >= 32, f"Need >=32 WT AC chunks, got {len(wt)}"
    assert len(sh) >= 12, f"Need >=12 Shakespeare val chunks, got {len(sh)}"

    stream: list[SuiteAStreamItem] = []
    # Phase 1 (0..11): Clean WT
    for i in range(12):
        toks = wt[i].clone()
        stream.append(SuiteAStreamItem(len(stream), "wt_clean", 0, 0, toks, torch.zeros(toks.numel() - 1, dtype=torch.bool)))
    # Phase 2 (12..23): Learnable OOD Shakespeare
    for i in range(12):
        toks = sh[i].clone()
        stream.append(SuiteAStreamItem(len(stream), "shakespeare", 1, 0, toks, torch.zeros(toks.numel() - 1, dtype=torch.bool)))
    # Phase 3a (24..31): WT + 15% Uniform Random [0, 50257)
    for i in range(8):
        toks, mask = _corrupt_tokens(wt[12 + i], 0.15, rng, unigram_probs=None)
        stream.append(SuiteAStreamItem(len(stream), "wt_15_unif", 0, 1, toks, mask))
    # Phase 3b (32..37): 100% Uniform Random [0, 50257)
    for i in range(6):
        toks, mask = _corrupt_tokens(wt[20 + i], 1.0, rng, unigram_probs=None)
        stream.append(SuiteAStreamItem(len(stream), "pure_100_unif", 0, 1, toks, mask))
    # Phase 3c (38..41): WT + 15% WT-Unigram Random
    for i in range(4):
        toks, mask = _corrupt_tokens(wt[26 + i], 0.15, rng, unigram_probs=parts.wt_unigram_probs)
        stream.append(SuiteAStreamItem(len(stream), "wt_15_unig", 0, 1, toks, mask))
    # Phase 4 (42..47): Return to clean WT
    for i in range(6):
        toks = wt[30 + (i % (len(wt) - 30))].clone()
        stream.append(SuiteAStreamItem(len(stream), "wt_return", 0, 0, toks, torch.zeros(toks.numel() - 1, dtype=torch.bool)))

    return stream


def _probe_one_step_oos_lp(
    model: PlasticGPT,
    chunk: torch.Tensor,
    device: torch.device,
    lr: float = 0.05,
    probe_layers: tuple[int, ...] = (6, 7),
) -> tuple[float, float, float]:
    """Compute strictly split-half 1-step OOS learning progress ``(delta_ce, delta_H, base_ce)``.

    Splits the 512-token chunk into first half (train probe) and second half (eval probe),
    takes 1 gradient step on copies of ``blocks[k].mlp.c_proj`` weights, measures OOS
    ``delta_ce = ce_before - ce_after`` and ``delta_H = H_after - H_before``, then
    restores original weights cleanly.
    """
    x_all = chunk[:-1].unsqueeze(0).to(device)
    y_all = chunk[1:].unsqueeze(0).to(device)
    mid = x_all.size(1) // 2
    x1, y1 = x_all[:, :mid], y_all[:, :mid]
    x2, y2 = x_all[:, mid:], y_all[:, mid:]

    # Save weights & requires_grad flags
    params = [model.backbone.blocks[k].mlp.c_proj.weight for k in probe_layers]
    saved_w = [p.detach().clone() for p in params]
    saved_rg = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)

    try:
        # Before-step OOS metrics on second half
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits2_pre, _ = model(x2, full_logits=True)
            nll2_pre, ent2_pre, _ = pure_ce_and_z(logits2_pre, y2)
            ce_pre = float(nll2_pre.mean().item())
            h_pre = float(ent2_pre.mean().item())

        # 1-step update on first half
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits1, _ = model(x1, full_logits=True)
            loss1 = F.cross_entropy(logits1.float().view(-1, logits1.size(-1)), y1.view(-1))
        grads = torch.autograd.grad(loss1, params)
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.add_(g, alpha=-lr)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits2_post, _ = model(x2, full_logits=True)
                nll2_post, ent2_post, _ = pure_ce_and_z(logits2_post, y2)
                ce_post = float(nll2_post.mean().item())
                h_post = float(ent2_post.mean().item())

        return ce_pre - ce_post, h_post - h_pre, ce_pre
    finally:
        with torch.no_grad():
            for p, w, rg in zip(params, saved_w, saved_rg):
                p.copy_(w)
                p.requires_grad_(rg)


def summarize_suite_a_gate(
    name: str,
    stream: list[SuiteAStreamItem],
    chunk_gates: list[float],
) -> dict[str, Any]:
    """Compute Red-Team Suite A metrics & PASS/PARTIAL/FAIL verdict for a gate sequence."""
    by_phase: dict[str, list[float]] = {}
    for item, g in zip(stream, chunk_gates):
        by_phase.setdefault(item.phase, []).append(float(g))

    mean_by_phase = {k: float(np.mean(v)) for k, v in by_phase.items()}
    wt_vals = by_phase["wt_clean"]
    sh_vals = by_phase["shakespeare"]
    ntv_all = by_phase["wt_15_unif"] + by_phase["pure_100_unif"] + by_phase["wt_15_unig"]
    ntv_15 = by_phase["wt_15_unif"]
    ntv_15_unig = by_phase["wt_15_unig"]
    ntv_100 = by_phase["pure_100_unif"]
    ret_vals = by_phase["wt_return"]

    auroc_comb = auroc_score([1] * len(sh_vals) + [0] * len(ntv_all), sh_vals + ntv_all)
    auroc_15 = auroc_score([1] * len(sh_vals) + [0] * len(ntv_15), sh_vals + ntv_15)
    auroc_15_unig = auroc_score([1] * len(sh_vals) + [0] * len(ntv_15_unig), sh_vals + ntv_15_unig)
    auroc_wt = auroc_score([1] * len(sh_vals) + [0] * len(wt_vals), sh_vals + wt_vals)

    m_sh = float(np.mean(sh_vals))
    m_ntv = float(np.mean(ntv_all))
    m_wt = float(np.mean(wt_vals))
    m_100 = float(np.mean(ntv_100))
    std_wt = float(np.std(wt_vals))

    sel_ntv = m_sh / (m_ntv + 1e-6)
    sel_wt = m_sh / (m_wt + 1e-6)
    shift_z = (sh_vals[0] - m_wt) / (std_wt + 1e-6)

    # Recovery half-life: first chunk in Phase 4 where g <= midpoint(m_sh, m_wt)
    mid_target = 0.5 * (m_sh + m_wt)
    half_life = len(ret_vals) + 1
    for idx_r, v in enumerate(ret_vals, start=1):
        if v <= mid_target:
            half_life = idx_r
            break

    return {
        "name": name,
        "mean_by_phase": mean_by_phase,
        "auroc_shak_vs_combined_ntv": auroc_comb,
        "auroc_shak_vs_15_unif": auroc_15,
        "auroc_shak_vs_15_unig": auroc_15_unig,
        "auroc_shak_vs_clean_wt": auroc_wt,
        "selectivity_shak_over_ntv": sel_ntv,
        "selectivity_shak_over_wt": sel_wt,
        "pure_100_rand_leak": m_100,
        "shift_spike_z": shift_z,
        "recovery_half_life": half_life,
    }


def evaluate_suite_a(
    model: PlasticGPT,
    parts: DisjointPartitions,
    device: torch.device,
    candidate_gate_fn: Callable[[PlasticGPT, torch.Tensor, dict[str, Any]], float] | None = None,
    candidate_name: str = "piece1a_candidate",
    seed: int = 1337,
) -> dict[str, Any]:
    """Run Suite A on mandatory baselines plus an optional candidate gate function."""
    stream = build_suite_a_stream(parts, seed=seed)
    rng = np.random.default_rng(seed + 101)

    gates_random: list[float] = []
    gates_raw_nll: list[float] = []
    gates_naive_bp: list[float] = []
    gates_naive_lp: list[float] = []
    gates_candidate: list[float] = []

    raw_stats: dict[str, list[dict[str, float]]] = {}

    for item in stream:
        x = item.tokens[:-1].unsqueeze(0).to(device)
        y = item.tokens[1:].unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x, full_logits=True)
            nll, ent, log_z_sq = pure_ce_and_z(logits, y)
            nll_mean = float(nll.mean().item())
            ent_mean = float(ent.mean().item())
            nll_std = float(nll.std(unbiased=False).item())

        delta_ce, delta_h, _ = _probe_one_step_oos_lp(model, item.tokens, device)
        raw_stats.setdefault(item.phase, []).append(
            {"ce": nll_mean, "H": ent_mean, "nll_std": nll_std, "dCE_oos": delta_ce, "dH_oos": delta_h}
        )

        # Control 1: Uniform random
        gates_random.append(float(rng.uniform(0.0, 1.0)))
        # Control 2: Raw NLL gate
        gates_raw_nll.append(float(torch.sigmoid(torch.tensor((nll_mean - 5.0) / 1.2)).item()))
        # Control 3: Naive Chunk-Mean Band-Pass (Architect v0: 4.5..8.0)
        g_lo = torch.sigmoid(torch.tensor((nll_mean - 4.5) / 0.7)).item()
        g_hi = torch.sigmoid(torch.tensor((8.0 - nll_mean) / 0.7)).item()
        gates_naive_bp.append(float(g_lo * g_hi))
        # Control 4: Naive OOS Learning Progress (no entropy penalty)
        gates_naive_lp.append(float(torch.sigmoid(torch.tensor((delta_ce - 0.15) / 0.10)).item()))

        if candidate_gate_fn is not None:
            ctx = {
                "logits": logits,
                "nll": nll,
                "entropy": ent,
                "log_z_sq": log_z_sq,
                "delta_ce_oos": delta_ce,
                "delta_h_oos": delta_h,
                "tokens": item.tokens,
            }
            gates_candidate.append(float(candidate_gate_fn(model, item.tokens, ctx)))

    phase_summary = {
        ph: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        for ph, rows in raw_stats.items()
    }

    results = {
        "phase_ground_truth": phase_summary,
        "baselines": {
            "random": summarize_suite_a_gate("random", stream, gates_random),
            "raw_nll": summarize_suite_a_gate("raw_nll", stream, gates_raw_nll),
            "naive_bandpass": summarize_suite_a_gate("naive_bandpass", stream, gates_naive_bp),
            "naive_oos_lp": summarize_suite_a_gate("naive_oos_lp", stream, gates_naive_lp),
        },
    }

    if candidate_gate_fn is not None:
        cand = summarize_suite_a_gate(candidate_name, stream, gates_candidate)
        raw_auc = results["baselines"]["raw_nll"]["auroc_shak_vs_combined_ntv"]
        rand_auc = results["baselines"]["random"]["auroc_shak_vs_combined_ntv"]

        passed = (
            cand["auroc_shak_vs_combined_ntv"] >= 0.85
            and (cand["auroc_shak_vs_combined_ntv"] - raw_auc) >= 0.20
            and (cand["auroc_shak_vs_combined_ntv"] - rand_auc) >= 0.35
            and cand["auroc_shak_vs_15_unif"] >= 0.80
            and cand["selectivity_shak_over_ntv"] >= 2.5
            and cand["selectivity_shak_over_wt"] >= 2.0
            and cand["pure_100_rand_leak"] <= 0.15
            and cand["shift_spike_z"] >= 2.5
            and cand["recovery_half_life"] <= 3
        )
        failed = (
            cand["auroc_shak_vs_combined_ntv"] < 0.70
            or cand["auroc_shak_vs_15_unif"] < results["baselines"]["raw_nll"]["auroc_shak_vs_15_unif"]
            or cand["pure_100_rand_leak"] >= cand["mean_by_phase"]["shakespeare"]
        )
        cand["verdict"] = "PASS" if passed else ("FAIL" if failed else "PARTIAL")
        results["candidate"] = cand

    return results


# ---------------------------------------------------------------------------
# Suite B — Label-Free Internal Corruption & Localization Audit
# ---------------------------------------------------------------------------


def apply_suite_b_corruption(
    h: torch.Tensor,
    mode: str,
    strength: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply calibrated corruption to hidden state ``h`` of shape ``(B, T, d)``.

    Modes:
        - ``spherical`` (B1): norm-preserving Gaussian noise scaled by per-dim RMS ``sigma_h``.
        - ``rescaled_zero`` (B2): variance/norm-preserving channel zeroing of fraction ``strength``.
        - ``token_swap`` (B3): permute ``strength`` fraction of token positions (identical norm & marginal).
        - ``additive`` (B4): unscaled additive Gaussian noise ``strength * sigma_h``.
    """
    x = h.float()
    b, t, d = x.shape
    sigma_h = torch.sqrt((x * x).mean() + 1e-8)

    if mode == "spherical":
        orig_norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
        eps = torch.randn(x.shape, generator=generator, device="cpu").to(x.device) * (strength * sigma_h)
        noisy = x + eps
        new_norm = torch.linalg.norm(noisy, dim=-1, keepdim=True).clamp_min(1e-8)
        out = noisy * (orig_norm / new_norm)
        return out.to(h.dtype)

    if mode == "rescaled_zero":
        orig_norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
        keep_prob = max(0.05, 1.0 - strength)
        rand_u = torch.rand(x.shape, generator=generator, device="cpu").to(x.device)
        mask = (rand_u < keep_prob).float()
        masked = x * mask
        new_norm = torch.linalg.norm(masked, dim=-1, keepdim=True).clamp_min(1e-8)
        # Exact norm preservation so raw ||h||_2 cannot cheat
        out = masked * (orig_norm / new_norm)
        return out.to(h.dtype)

    if mode == "token_swap":
        out = x.clone()
        n_swap = max(2, int(round(t * strength)))
        for bi in range(b):
            perm_idx = torch.randperm(t, generator=generator)[:n_swap]
            # Deterministic cyclic shift of selected positions (guaranteed derangement)
            shifted = torch.roll(perm_idx, shifts=1, dims=0)
            out[bi, perm_idx] = x[bi, shifted]
        return out.to(h.dtype)

    if mode == "additive":
        eps = torch.randn(x.shape, generator=generator, device="cpu").to(x.device) * (strength * sigma_h)
        return (x + eps).to(h.dtype)

    raise ValueError(f"Unknown corruption mode: {mode}")


@torch.no_grad()
def _fit_clean_train_layer_stats(
    model: PlasticGPT,
    device: torch.device,
    wt_train_bin: str | Path = DEFAULT_WT_TRAIN_BIN,
    n_chunks: int = 32,
    chunk_len: int = 512,
    seed: int = 1337,
) -> dict[int, dict[str, torch.Tensor]]:
    """Fit clean baseline statistics (norm mean/std, diag Mahalanobis, delta norm) strictly on train.bin."""
    train_mm = np.memmap(str(wt_train_bin), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    max_start = len(train_mm) - (chunk_len + 1)
    starts = rng.integers(0, max_start, size=n_chunks)

    # Track stats for tap_ids 1..6 and incoming transitions (k-1)->k for k in 2..5
    accum_h: dict[int, list[torch.Tensor]] = {k: [] for k in (2, 3, 4, 5, 6)}
    accum_norm: dict[int, list[torch.Tensor]] = {k: [] for k in (2, 3, 4, 5, 6)}
    accum_delta: dict[int, list[torch.Tensor]] = {k: [] for k in (2, 3, 4, 5)}

    for s in starts:
        x = torch.from_numpy(np.asarray(train_mm[s : s + chunk_len], dtype=np.int64)).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x, return_diagnostics=True, full_logits=False)
        for k in (2, 3, 4, 5, 6):
            hk = out.layer_taps[k].float().reshape(-1, out.layer_taps[k].size(-1))
            accum_h[k].append(hk.cpu())
            accum_norm[k].append(torch.linalg.norm(hk, dim=-1).cpu())
        for k in (2, 3, 4, 5):
            dk = (out.layer_taps[k].float() - out.layer_taps[k - 1].float()).reshape(-1, out.layer_taps[k].size(-1))
            accum_delta[k].append(torch.linalg.norm(dk, dim=-1).cpu())

    stats: dict[int, dict[str, torch.Tensor]] = {}
    for k in (2, 3, 4, 5, 6):
        all_h = torch.cat(accum_h[k], dim=0)
        all_n = torch.cat(accum_norm[k], dim=0)
        entry: dict[str, torch.Tensor] = {
            "mean": all_h.mean(dim=0).to(device),
            "var": all_h.var(dim=0, unbiased=False).clamp_min(1e-5).to(device),
            "norm_mean": all_n.mean().to(device),
            "norm_std": all_n.std(unbiased=False).clamp_min(1e-5).to(device),
        }
        if k in accum_delta:
            all_d = torch.cat(accum_delta[k], dim=0)
            entry["delta_mean"] = all_d.mean().to(device)
            entry["delta_std"] = all_d.std(unbiased=False).clamp_min(1e-5).to(device)
        stats[k] = entry
    return stats


@torch.no_grad()
def evaluate_suite_b(
    model: PlasticGPT,
    parts: DisjointPartitions,
    device: torch.device,
    wt_train_bin: str | Path = DEFAULT_WT_TRAIN_BIN,
    n_wt_chunks: int = 16,
    n_shakes_chunks: int = 8,
    seed: int = 1337,
) -> dict[str, Any]:
    """Run Suite B (norm-preserving & semantic-swap corruption + localization + OOD FPR)."""
    stats = _fit_clean_train_layer_stats(model, device, wt_train_bin=wt_train_bin, seed=seed)
    target_layers = (2, 3, 4, 5)
    wt_chunks = parts.wt_ac_chunks[:n_wt_chunks]
    sh_chunks = parts.shakespeare_val_chunks[:n_shakes_chunks]

    corruptions = [
        ("B1_spherical_0.35", "spherical", 0.35),
        ("B2_rescaled_zero_30pct", "rescaled_zero", 0.30),
        ("B3_token_swap_20pct", "token_swap", 0.20),
        ("B4_additive_0.35", "additive", 0.35),
    ]

    methods = ["raw_norm", "diag_mahalanobis", "delta_norm", "output_entropy"]
    has_sensor = model.consistency_sensor is not None
    if has_sensor:
        methods.append("piece1b_consistency")

    def _score_forward(x: torch.Tensor, layer_hook: Callable[[int, torch.Tensor], torch.Tensor] | None = None) -> dict[str, tuple[float, int]]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x, layer_hook=layer_hook, return_diagnostics=True, full_logits=True)
        z = out.logits.float()
        log_probs = z - torch.logsumexp(z, dim=-1, keepdim=True)
        probs = torch.exp(log_probs)
        ent = float((-(probs * log_probs).sum(dim=-1)).mean().item())

        norm_z_per_l: dict[int, float] = {}
        mahal_per_l: dict[int, float] = {}
        delta_z_per_l: dict[int, float] = {}

        for k in target_layers:
            hk = out.layer_taps[k].float()
            st = stats[k]
            hn = torch.linalg.norm(hk, dim=-1)
            norm_z_per_l[k] = float(((hn - st["norm_mean"]).abs() / st["norm_std"]).mean().item())

            md = (((hk - st["mean"]) ** 2) / st["var"]).mean(dim=-1)
            mahal_per_l[k] = float(md.mean().item())

            dk = torch.linalg.norm(hk - out.layer_taps[k - 1].float(), dim=-1)
            delta_z_per_l[k] = float(((dk - st["delta_mean"]).abs() / st["delta_std"]).mean().item())

        res: dict[str, tuple[float, int]] = {
            "raw_norm": (max(norm_z_per_l.values()), max(norm_z_per_l, key=norm_z_per_l.get)),
            "diag_mahalanobis": (max(mahal_per_l.values()), max(mahal_per_l, key=mahal_per_l.get)),
            "delta_norm": (max(delta_z_per_l.values()), max(delta_z_per_l, key=delta_z_per_l.get)),
            "output_entropy": (ent, -1),
        }

        if has_sensor and out.consistency is not None:
            # Chunk-level anomaly score and localized layer from consistency sensor
            layer_scores = out.consistency["layer_z"]  # dict[int, Tensor(B, T)] for k in 2..6
            per_l = {k: float(layer_scores[k].float().mean().item()) for k in target_layers}
            pred_l = max(per_l, key=per_l.get)
            # Combine max layer localization score with cycle consistency z-score
            top_score = float(max(per_l.values()))
            res["piece1b_consistency"] = (top_score, pred_l)

        return res

    # Collect clean WT and clean Shakespeare baseline scores
    clean_wt_scores: dict[str, list[float]] = {m: [] for m in methods}
    clean_sh_scores: dict[str, list[float]] = {m: [] for m in methods}

    for ch in wt_chunks:
        sc = _score_forward(ch[:-1].unsqueeze(0).to(device))
        for m in methods:
            clean_wt_scores[m].append(sc[m][0])

    for ch in sh_chunks:
        sc = _score_forward(ch[:-1].unsqueeze(0).to(device))
        for m in methods:
            clean_sh_scores[m].append(sc[m][0])

    # Evaluate each corruption type across layers 2..5
    per_corruption: dict[str, Any] = {}
    for c_name, c_mode, c_strength in corruptions:
        gen = torch.Generator(device="cpu").manual_seed(seed + hash(c_name) % 10_000)
        corr_scores: dict[str, list[float]] = {m: [] for m in methods}
        loc_correct: dict[str, int] = {m: 0 for m in methods}
        loc_total = 0

        for i, ch in enumerate(wt_chunks):
            target_l = target_layers[i % len(target_layers)]

            def _make_hook(tl: int, g: torch.Generator, mode: str, strength: float):
                def _hook(tap_id: int, h_in: torch.Tensor) -> torch.Tensor:
                    if tap_id == tl:
                        return apply_suite_b_corruption(h_in, mode, strength, g)
                    return h_in

                return _hook

            sc = _score_forward(ch[:-1].unsqueeze(0).to(device), layer_hook=_make_hook(target_l, gen, c_mode, c_strength))
            loc_total += 1
            for m in methods:
                corr_scores[m].append(sc[m][0])
                if sc[m][1] == target_l:
                    loc_correct[m] += 1

        c_metrics: dict[str, Any] = {}
        for m in methods:
            auc_clean = auroc_score(
                [1] * len(corr_scores[m]) + [0] * len(clean_wt_scores[m]),
                corr_scores[m] + clean_wt_scores[m],
            )
            auc_vs_sh = auroc_score(
                [1] * len(corr_scores[m]) + [0] * len(clean_sh_scores[m]),
                corr_scores[m] + clean_sh_scores[m],
            )
            sh_fpr = fpr_at_tpr(corr_scores[m], clean_sh_scores[m], target_tpr=0.90)
            c_metrics[m] = {
                "auroc_vs_clean_wt": auc_clean,
                "loc_top1_acc": loc_correct[m] / max(1, loc_total),
                "auroc_vs_clean_shakespeare": auc_vs_sh,
                "clean_shakespeare_fpr_at_90tpr": sh_fpr,
            }
        per_corruption[c_name] = c_metrics

    out_report: dict[str, Any] = {"corruptions": per_corruption}

    if has_sensor:
        m = "piece1b_consistency"
        b1 = per_corruption["B1_spherical_0.35"][m]
        b2 = per_corruption["B2_rescaled_zero_30pct"][m]
        b3 = per_corruption["B3_token_swap_20pct"][m]
        b1_mahal = per_corruption["B1_spherical_0.35"]["diag_mahalanobis"]["auroc_vs_clean_wt"]
        b3_mahal = per_corruption["B3_token_swap_20pct"]["diag_mahalanobis"]["auroc_vs_clean_wt"]
        b1_norm = per_corruption["B1_spherical_0.35"]["raw_norm"]["auroc_vs_clean_wt"]
        mean_loc = float(np.mean([b1["loc_top1_acc"], b2["loc_top1_acc"], b3["loc_top1_acc"]]))
        mean_sh_fpr = float(np.mean([b1["clean_shakespeare_fpr_at_90tpr"], b2["clean_shakespeare_fpr_at_90tpr"]]))

        passed = (
            b1["auroc_vs_clean_wt"] >= 0.85
            and b2["auroc_vs_clean_wt"] >= 0.85
            and (b1["auroc_vs_clean_wt"] - b1_norm) >= 0.30
            and ((b1["auroc_vs_clean_wt"] - b1_mahal) >= 0.05 or (b3["auroc_vs_clean_wt"] - b3_mahal) >= 0.15)
            and b3["auroc_vs_clean_wt"] >= 0.75
            and mean_loc >= 0.75
            and mean_sh_fpr <= 0.25
        )
        failed = (
            b1["auroc_vs_clean_wt"] < 0.70
            or b2["auroc_vs_clean_wt"] < 0.70
            or mean_loc < 0.40
        )
        out_report["piece1b_summary"] = {
            "b1_auroc": b1["auroc_vs_clean_wt"],
            "b2_auroc": b2["auroc_vs_clean_wt"],
            "b3_auroc": b3["auroc_vs_clean_wt"],
            "mean_loc_top1_acc": mean_loc,
            "mean_shakespeare_fpr_at_90tpr": mean_sh_fpr,
            "verdict": "PASS" if passed else ("FAIL" if failed else "PARTIAL"),
        }

    return out_report


# ---------------------------------------------------------------------------
# Suite C — Recurrent Loop Causal & Non-Placebo Audit
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_suite_c(
    model: PlasticGPT,
    parts: DisjointPartitions,
    device: torch.device,
    steps_list: tuple[int, ...] = (1, 2, 4, 8),
    n_wt_chunks: int = 32,
    n_shakes_chunks: int = 16,
    batch_size: int = 4,
    seed: int = 1337,
) -> dict[str, Any]:
    """Run Suite C: trajectory r=1,2,4,8, causal state-zero/swap, corruption repair, collapse geometry."""
    wt_chunks = parts.wt_ac_chunks[:n_wt_chunks]
    sh_chunks = parts.shakespeare_val_chunks[:n_shakes_chunks]

    def _eval_chunks(
        chunks: list[torch.Tensor],
        num_steps: int,
        intervention: dict[str, Any] | None = None,
        corrupt_h2_strength: float = 0.0,
    ) -> dict[str, float]:
        gen = torch.Generator(device="cpu").manual_seed(seed + 777)
        total_ce = 0.0
        total_z2 = 0.0
        total_ent = 0.0
        total_correct = 0
        total_toks = 0
        mid_states: list[torch.Tensor] = []
        step1_norms: list[float] = []
        last_norms: list[float] = []
        step_deltas: list[float] = []

        for start in range(0, len(chunks), batch_size):
            batch = torch.stack(chunks[start : start + batch_size], dim=0).to(device)
            x, y = batch[:, :-1], batch[:, 1:]

            hook = None
            if corrupt_h2_strength > 0.0:
                def _h2_corrupt(tap_id: int, h_in: torch.Tensor) -> torch.Tensor:
                    if tap_id == model.middle_start:
                        return apply_suite_b_corruption(h_in, "spherical", corrupt_h2_strength, gen)
                    return h_in

                hook = _h2_corrupt

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    x,
                    num_steps=num_steps,
                    layer_hook=hook,
                    return_diagnostics=True,
                    full_logits=True,
                    recurrent_intervention=intervention,
                )
            nll, ent, log_z_sq = pure_ce_and_z(out.logits, y)
            nt = y.numel()
            total_ce += float(nll.sum().item())
            total_z2 += float(log_z_sq.sum().item())
            total_ent += float(ent.sum().item())
            total_correct += int((out.logits.argmax(dim=-1) == y).sum().item())
            total_toks += nt

            if len(mid_states) < 4:
                mid_states.append(out.h_middle.detach().float().cpu())
            if out.recurrence_states:
                h1 = out.recurrence_states[0].detach().float()
                hlast = out.recurrence_states[-1].detach().float()
                step1_norms.append(float(torch.linalg.norm(h1, dim=-1).mean().item()))
                last_norms.append(float(torch.linalg.norm(hlast, dim=-1).mean().item()))
                if len(out.recurrence_states) >= 2:
                    hprev = out.recurrence_states[-2].detach().float()
                    rel = (torch.linalg.norm(hlast - hprev, dim=-1) / torch.linalg.norm(hprev, dim=-1).clamp_min(1e-6)).mean()
                    step_deltas.append(float(rel.item()))

        geom = activation_geometry(torch.cat(mid_states, dim=0))
        mean_ce = total_ce / max(1, total_toks)
        return {
            "ce_loss": mean_ce,
            "bpb": mean_ce / (math.log(2.0) * 4.627169),  # WikiText-103 exact bytes/token
            "mean_log_z_sq": total_z2 / max(1, total_toks),
            "entropy": total_ent / max(1, total_toks),
            "top1_acc": total_correct / max(1, total_toks),
            "erank": geom["erank"],
            "participation_ratio": geom["participation_ratio"],
            "mean_cos": geom["mean_cos"],
            "norm_mean": geom["norm_mean"],
            "norm_ratio_vs_r1": float(np.mean(last_norms) / max(1e-6, np.mean(step1_norms))) if step1_norms else 1.0,
            "last_step_rel_delta": float(np.mean(step_deltas)) if step_deltas else 0.0,
        }

    trajectory: dict[str, Any] = {}
    corrupted_trajectory: dict[str, Any] = {}
    interventions: dict[str, Any] = {}

    effective_steps = steps_list if model.recurrent_core is not None else (1,)
    for r in effective_steps:
        trajectory[f"r={r}"] = _eval_chunks(wt_chunks, num_steps=r)
        if r in (1, 2, 4):
            corrupted_trajectory[f"r={r}"] = _eval_chunks(wt_chunks[:16], num_steps=r, corrupt_h2_strength=0.50)

    if model.recurrent_core is not None:
        for r in (2, 4):
            if f"r={r}" in trajectory:
                base_ce = trajectory[f"r={r}"]["ce_loss"]
                zero_res = _eval_chunks(wt_chunks[:16], num_steps=r, intervention={"mode": "zero_state"})
                swap_res = _eval_chunks(wt_chunks[:16], num_steps=r, intervention={"mode": "swap_batch"})
                clean_16 = _eval_chunks(wt_chunks[:16], num_steps=r)
                interventions[f"r={r}"] = {
                    "clean_16_ce": clean_16["ce_loss"],
                    "zero_state_ce": zero_res["ce_loss"],
                    "delta_ce_zero": zero_res["ce_loss"] - clean_16["ce_loss"],
                    "swap_batch_ce": swap_res["ce_loss"],
                    "delta_ce_swap": swap_res["ce_loss"] - clean_16["ce_loss"],
                    "full_32_ce": base_ce,
                }

    sh_eval: dict[str, Any] = {}
    for r in (1, 2):
        if r in effective_steps:
            sh_eval[f"r={r}"] = _eval_chunks(sh_chunks, num_steps=r)

    return {
        "wt_trajectory": trajectory,
        "wt_corrupted_h2_0.50": corrupted_trajectory,
        "causal_interventions": interventions,
        "shakespeare_ood": sh_eval,
    }


# ---------------------------------------------------------------------------
# Suite D — Post-Context-Clear Adaptation (D1), Binding Margin (D2),
#           Continuous Shift + Noisy-TV + Forgetting + Collapse (D3)
# ---------------------------------------------------------------------------


@dataclass
class D2Passage:
    chunk0_facts: torch.Tensor  # (513,)
    chunk1_clean: torch.Tensor  # (513,)
    chunk1_noisy_tv: torch.Tensor  # (513,)
    queries: list[tuple[torch.Tensor, int, int]]  # (prompt_ids, correct_tok_id, wrong_tok_id)


def build_d2_binding_passages(parts: DisjointPartitions, seed: int = 1337) -> list[D2Passage]:
    """Build 8 deterministic synthetic WikiText-style Entity->Attribute passages.

    Every token ID is strictly in ``[0, 50257)``. Swapped-binding margin
    ``NLL(wrong_attr_from_same_chunk) - NLL(correct_attr)`` is mathematically ``0.0``
    for any unigram/style cache, isolating genuine key-value associative binding.
    """
    enc = tiktoken.get_encoding("gpt2")
    rng = np.random.default_rng(seed + 4242)

    # 8 distinct sets of 6 entity -> single-token attribute pairs (all common single GPT-2 tokens)
    entities_pool = [
        ("Alden", "Bram", "Corin", "Daria", "Elowen", "Fintan"),
        ("Garrick", "Helena", "Ivor", "Jorik", "Kaelen", "Liora"),
        ("Maren", "Nolan", "Orin", "Petra", "Quentin", "Rowan"),
        ("Soren", "Talia", "Ulric", "Vesper", "Warden", "Yara"),
        ("Aurelia", "Bastian", "Cyrus", "Delphine", "Evander", "Freya"),
        ("Gideon", "Hesper", "Isidora", "Jasper", "Kieran", "Linnea"),
        ("Malik", "Nadia", "Osiris", "Paloma", "Ronan", "Selene"),
        ("Tobias", "Valen", "Wren", "Xander", "Yvette", "Zane"),
    ]
    attrs_pool = [
        ("copper", "marble", "bronze", "silver", "steel", "stone"),
        ("eagle", "tiger", "wolf", "bear", "hawk", "shark"),
        ("harbor", "valley", "island", "desert", "forest", "river"),
        ("piano", "guitar", "violin", "drum", "horn", "bell"),
        ("crimson", "golden", "purple", "yellow", "orange", "green"),
        ("bridge", "tower", "castle", "tunnel", "market", "garden"),
        ("winter", "autumn", "spring", "summer", "morning", "evening"),
        ("compass", "mirror", "anchor", "hammer", "sword", "shield"),
    ]
    relations = [
        ("specializes in crafting", "The trade practiced by {e} is crafting"),
        ("keeps a trained", "The companion animal kept by {e} is a"),
        ("travels every year to the", "The landscape visited by {e} is the"),
        ("performs concerts on the", "The instrument played by {e} is the"),
        ("paints murals using", "The signature color chosen by {e} is"),
        ("designed the historic", "The structure designed by {e} is the"),
        ("published diaries about", "The season recorded by {e} is"),
        ("carries an antique", "The heirloom carried by {e} is an antique"),
    ]

    passages: list[D2Passage] = []
    for p_idx in range(8):
        ents = entities_pool[p_idx]
        attrs = attrs_pool[p_idx]
        rel_fact, rel_q = relations[p_idx]

        # Repeat natural WikiText-style encyclopedic prose to fill 513 tokens cleanly
        lines = [f" = Regional Archive Profile {p_idx + 1} = \n\n"]
        for rep in range(5):
            for e, a in zip(ents, attrs):
                if rep == 0:
                    lines.append(f"According to municipal records, {e} {rel_fact} {a} throughout the northern district. ")
                elif rep == 1:
                    lines.append(f"Historians consistently note that {e} {rel_fact} {a} during public exhibitions. ")
                elif rep == 2:
                    lines.append(f"In archival correspondence, {e} {rel_fact} {a} remains the defining hallmark. ")
                elif rep == 3:
                    lines.append(f"Visitors to the guild report that {e} {rel_fact} {a} with careful precision. ")
                else:
                    lines.append(f"Biographical summaries confirm that {e} {rel_fact} {a} in every catalog. ")
        toks0 = enc.encode_ordinary("".join(lines))
        assert all(0 <= t < VALID_GPT2_VOCAB for t in toks0)
        if len(toks0) < 513:
            # Pad with clean WT text if needed
            pad_needed = 513 - len(toks0)
            toks0 = toks0 + parts.wt_ac_chunks[p_idx % len(parts.wt_ac_chunks)][:pad_needed].tolist()
        chunk0 = torch.tensor(toks0[:513], dtype=torch.long)

        # Distractor chunk 1 (clean WT vs 100% Noisy-TV burst)
        c1_clean = parts.wt_ac_chunks[(p_idx + 8) % len(parts.wt_ac_chunks)].clone()
        c1_ntv, _ = _corrupt_tokens(c1_clean, 1.0, rng, unigram_probs=None)

        # Build paraphrased queries with exact single-token correct & swapped-wrong targets
        queries: list[tuple[torch.Tensor, int, int]] = []
        for j, (e, a) in enumerate(zip(ents, attrs)):
            wrong_a = attrs[(j + 1) % len(attrs)]
            prompt_text = f"Archive verification note. {rel_q.format(e=e)}"
            prompt_ids = enc.encode_ordinary(prompt_text)
            corr_ids = enc.encode_ordinary(" " + a)
            wrong_ids = enc.encode_ordinary(" " + wrong_a)
            assert len(corr_ids) == 1 and len(wrong_ids) == 1, f"Non-single BPE token: {a}/{wrong_a}"
            queries.append((torch.tensor(prompt_ids, dtype=torch.long), corr_ids[0], wrong_ids[0]))

        passages.append(D2Passage(chunk0, c1_clean, c1_ntv, queries))

    return passages


# ---------------------------------------------------------------------------
# Online Learner Adapter Protocol & Mandatory Suite D Control Baselines
# ---------------------------------------------------------------------------


class OnlineLearnerAdapter:
    """Uniform strictly causal interface for all Suite D online learners & controls."""

    name: str = "base"

    def reset(self) -> Any:
        """Return a fresh empty fast-memory state."""
        raise NotImplementedError

    def eval_chunk(self, chunk: torch.Tensor, state: Any) -> dict[str, Any]:
        """Strictly no-update evaluation on ``chunk`` (shape ``(L+1,)``).

        Returns dict with ``nll`` (Tensor shape ``(L,)``), ``entropy`` (Tensor ``(L,)``),
        ``ce`` (float), and ``log_z_sq`` (float).
        """
        raise NotImplementedError

    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: Any) -> tuple[float, float]:
        """Strictly no-update next-token NLL for ``tok_a`` and ``tok_b`` after ``prompt_ids``."""
        raise NotImplementedError

    def update_chunk(self, chunk: torch.Tensor, state: Any) -> tuple[Any, dict[str, float]]:
        """Perform causal online update after ``chunk`` has already been scored.

        Returns ``(new_state, diagnostics)`` including ``erank``, ``top1_energy_ratio``,
        ``frob_norm``, ``gate_mean``.
        """
        raise NotImplementedError


class FrozenBaseAdapter(OnlineLearnerAdapter):
    """TTT-Off control: identical checkpoint with zero online updates."""

    def __init__(self, model: PlasticGPT, device: torch.device, name: str = "frozen_base_ttt_off") -> None:
        self.model = model
        self.device = device
        self.name = name

    def reset(self) -> Any:
        return None

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: Any) -> dict[str, Any]:
        x = chunk[:-1].unsqueeze(0).to(self.device)
        y = chunk[1:].unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits, _ = self.model(x, full_logits=True)
        nll, ent, z2 = pure_ce_and_z(logits, y)
        return {
            "nll": nll.squeeze(0).cpu(),
            "entropy": ent.squeeze(0).cpu(),
            "ce": float(nll.mean().item()),
            "log_z_sq": float(z2.mean().item()),
        }

    @torch.no_grad()
    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: Any) -> tuple[float, float]:
        x = prompt_ids.unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits, _ = self.model(x, full_logits=False)
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float(-lp[tok_a].item()), float(-lp[tok_b].item())

    def update_chunk(self, chunk: torch.Tensor, state: Any) -> tuple[Any, dict[str, float]]:
        return state, {"erank": 0.0, "top1_energy_ratio": 0.0, "frob_norm": 0.0, "gate_mean": 0.0}


class OnlineSGDAdapter(OnlineLearnerAdapter):
    """Baseline: ungated online SGD on middle/late MLP ``c_proj`` weights (optional RDumb periodic reset)."""

    def __init__(
        self,
        model: PlasticGPT,
        device: torch.device,
        target_layers: tuple[int, ...] = (3, 4),
        lr: float = 0.05,
        reset_every: int | None = None,
        name: str | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.target_layers = target_layers
        self.lr = lr
        self.reset_every = reset_every
        self.name = name or (f"rdumb_sgd_k{reset_every}" if reset_every else "naive_online_sgd")
        self.base_weights = {
            k: model.backbone.blocks[k].mlp.c_proj.weight.detach().clone() for k in target_layers
        }

    def reset(self) -> dict[str, Any]:
        return {
            "deltas": {k: torch.zeros_like(w, dtype=torch.float32) for k, w in self.base_weights.items()},
            "step": 0,
        }

    def _apply_state(self, state: dict[str, Any]) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                p = self.model.backbone.blocks[k].mlp.c_proj.weight
                p.copy_(self.base_weights[k] + state["deltas"][k].to(p.dtype))

    def _restore_base(self) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                self.model.backbone.blocks[k].mlp.c_proj.weight.copy_(self.base_weights[k])

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> dict[str, Any]:
        self._apply_state(state)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, full_logits=True)
            nll, ent, z2 = pure_ce_and_z(logits, y)
            return {
                "nll": nll.squeeze(0).cpu(),
                "entropy": ent.squeeze(0).cpu(),
                "ce": float(nll.mean().item()),
                "log_z_sq": float(z2.mean().item()),
            }
        finally:
            self._restore_base()

    @torch.no_grad()
    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: dict[str, Any]) -> tuple[float, float]:
        self._apply_state(state)
        try:
            x = prompt_ids.unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, full_logits=False)
            lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
            return float(-lp[tok_a].item()), float(-lp[tok_b].item())
        finally:
            self._restore_base()

    def update_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
        step = state["step"] + 1
        if self.reset_every is not None and (state["step"] > 0) and (state["step"] % self.reset_every == 0):
            new_deltas = {k: torch.zeros_like(w, dtype=torch.float32) for k, w in self.base_weights.items()}
        else:
            new_deltas = {k: v.clone() for k, v in state["deltas"].items()}

        cur_state = {"deltas": new_deltas, "step": step}
        self._apply_state(cur_state)
        params = [self.model.backbone.blocks[k].mlp.c_proj.weight for k in self.target_layers]
        saved_rg = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(True)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, full_logits=True)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                eranks, top1s, frobs = [], [], []
                for k, g in zip(self.target_layers, grads):
                    new_deltas[k].add_(g.float(), alpha=-self.lr)
                    er, t1, _, fr = effective_rank_matrix(new_deltas[k])
                    eranks.append(er)
                    top1s.append(t1)
                    frobs.append(fr)
            return cur_state, {
                "erank": float(np.mean(eranks)),
                "top1_energy_ratio": float(np.mean(top1s)),
                "frob_norm": float(np.mean(frobs)),
                "gate_mean": 1.0,
            }
        finally:
            for p, rg in zip(params, saved_rg):
                p.requires_grad_(rg)
            self._restore_base()


class OnlineLoRAAdapter(OnlineLearnerAdapter):
    """Baseline: low-rank online LoRA (rank r=8) on middle MLP ``c_proj`` weights."""

    def __init__(
        self,
        model: PlasticGPT,
        device: torch.device,
        target_layers: tuple[int, ...] = (3, 4),
        rank: int = 8,
        lr: float = 0.02,
        reset_every: int | None = None,
        seed: int = 1337,
        name: str | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.target_layers = target_layers
        self.rank = rank
        self.lr = lr
        self.reset_every = reset_every
        self.seed = seed
        self.name = name or (f"rdumb_lora_k{reset_every}" if reset_every else f"online_lora_r{rank}")
        self.base_weights = {
            k: model.backbone.blocks[k].mlp.c_proj.weight.detach().clone() for k in target_layers
        }

    def reset(self) -> dict[str, Any]:
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        a_dict: dict[int, torch.Tensor] = {}
        b_dict: dict[int, torch.Tensor] = {}
        for k, w in self.base_weights.items():
            d_out, d_in = w.shape
            a = torch.randn((self.rank, d_in), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(d_in))
            b = torch.zeros((d_out, self.rank), dtype=torch.float32)
            a_dict[k] = a.to(self.device)
            b_dict[k] = b.to(self.device)
        return {"A": a_dict, "B": b_dict, "step": 0}

    def _apply_state(self, state: dict[str, Any]) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                p = self.model.backbone.blocks[k].mlp.c_proj.weight
                delta = state["B"][k] @ state["A"][k]
                p.copy_(self.base_weights[k] + delta.to(p.dtype))

    def _restore_base(self) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                self.model.backbone.blocks[k].mlp.c_proj.weight.copy_(self.base_weights[k])

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> dict[str, Any]:
        self._apply_state(state)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, full_logits=True)
            nll, ent, z2 = pure_ce_and_z(logits, y)
            return {
                "nll": nll.squeeze(0).cpu(),
                "entropy": ent.squeeze(0).cpu(),
                "ce": float(nll.mean().item()),
                "log_z_sq": float(z2.mean().item()),
            }
        finally:
            self._restore_base()

    @torch.no_grad()
    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: dict[str, Any]) -> tuple[float, float]:
        self._apply_state(state)
        try:
            x = prompt_ids.unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, full_logits=False)
            lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
            return float(-lp[tok_a].item()), float(-lp[tok_b].item())
        finally:
            self._restore_base()

    def update_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
        step = state["step"] + 1
        if self.reset_every is not None and (state["step"] > 0) and (state["step"] % self.reset_every == 0):
            base_st = self.reset()
            a_new, b_new = base_st["A"], base_st["B"]
        else:
            a_new = {k: v.clone() for k, v in state["A"].items()}
            b_new = {k: v.clone() for k, v in state["B"].items()}

        cur_state = {"A": a_new, "B": b_new, "step": step}
        self._apply_state(cur_state)
        params = [self.model.backbone.blocks[k].mlp.c_proj.weight for k in self.target_layers]
        saved_rg = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(True)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, full_logits=True)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
            # Chain rule: dL/dB = G @ A^T, dL/dA = B^T @ G (exact 1-step LoRA grad without modifying GPT)
            grads_w = torch.autograd.grad(loss, params)
            with torch.no_grad():
                eranks, top1s, frobs = [], [], []
                for k, gw in zip(self.target_layers, grads_w):
                    g = gw.float()
                    gb = g @ a_new[k].T
                    ga = b_new[k].T @ g
                    b_new[k].add_(gb, alpha=-self.lr)
                    a_new[k].add_(ga, alpha=-self.lr)
                    delta = b_new[k] @ a_new[k]
                    er, t1, _, fr = effective_rank_matrix(delta)
                    eranks.append(er)
                    top1s.append(t1)
                    frobs.append(fr)
            return cur_state, {
                "erank": float(np.mean(eranks)),
                "top1_energy_ratio": float(np.mean(top1s)),
                "frob_norm": float(np.mean(frobs)),
                "gate_mean": 1.0,
            }
        finally:
            for p, rg in zip(params, saved_rg):
                p.requires_grad_(rg)
            self._restore_base()


def evaluate_suite_d_adapter(
    adapter: OnlineLearnerAdapter,
    parts: DisjointPartitions,
    d2_passages: list[D2Passage],
    frozen_holdout_ce: float,
    seed: int = 1337,
) -> dict[str, Any]:
    """Run D1 (doc recall + swapped placebo), D2 (binding margin), and D3 (shift + Noisy-TV + forgetting)."""
    t0 = time.perf_counter()

    # --- D1: 16 unseen WikiText-103 articles (post-context-clear Chunk 3 recall) ---
    d1_chunks_per_art = [_slice_chunks(a, 512)[:4] for a in parts.d1_adapt_articles]
    article_states: list[Any] = []
    for chunks in d1_chunks_per_art:
        st = adapter.reset()
        for ck in chunks[:3]:
            st, _ = adapter.update_chunk(ck, st)
        article_states.append(st)

    matched_all, swapped_all = [], []
    matched_rare, swapped_rare = [], []
    n_arts = len(d1_chunks_per_art)
    for i in range(n_arts):
        c3 = d1_chunks_per_art[i][3]
        seen_rare = set(
            tok for ck in d1_chunks_per_art[i][:3] for tok in ck.tolist() if tok > 2000
        )
        targets_c3 = c3[1:]
        rare_mask = torch.tensor([int(t.item()) in seen_rare for t in targets_c3], dtype=torch.bool)

        m_res = adapter.eval_chunk(c3, article_states[i])
        s_res = adapter.eval_chunk(c3, article_states[(i + 1) % n_arts])
        matched_all.append(m_res["ce"])
        swapped_all.append(s_res["ce"])
        if rare_mask.any():
            matched_rare.append(float(m_res["nll"][rare_mask].mean().item()))
            swapped_rare.append(float(s_res["nll"][rare_mask].mean().item()))

    d1_report = {
        "matched_ce_all": float(np.mean(matched_all)),
        "swapped_ce_all": float(np.mean(swapped_all)),
        "specificity_all": float(np.mean(swapped_all) - np.mean(matched_all)),
        "matched_ce_rare": float(np.mean(matched_rare)),
        "swapped_ce_rare": float(np.mean(swapped_rare)),
        "specificity_rare": float(np.mean(swapped_rare) - np.mean(matched_rare)),
    }

    # --- D2: Synthetic Post-Context-Clear Swapped-Binding Margin ---
    margins_clean: list[float] = []
    margins_ntv: list[float] = []
    for p in d2_passages:
        # Variant A: Chunk 0 -> Clean Distractor -> Clear Context -> Queries
        st_a = adapter.reset()
        st_a, _ = adapter.update_chunk(p.chunk0_facts, st_a)
        st_a, _ = adapter.update_chunk(p.chunk1_clean, st_a)
        for prompt_ids, corr_id, wrong_id in p.queries:
            nll_c, nll_w = adapter.eval_next_token_nll(prompt_ids, corr_id, wrong_id, st_a)
            margins_clean.append(nll_w - nll_c)

        # Variant B: Chunk 0 -> 100% Noisy-TV Burst -> Clear Context -> Queries
        st_b = adapter.reset()
        st_b, _ = adapter.update_chunk(p.chunk0_facts, st_b)
        st_b, _ = adapter.update_chunk(p.chunk1_noisy_tv, st_b)
        for prompt_ids, corr_id, wrong_id in p.queries:
            nll_c, nll_w = adapter.eval_next_token_nll(prompt_ids, corr_id, wrong_id, st_b)
            margins_ntv.append(nll_w - nll_c)

    d2_report = {
        "binding_margin_clean_distractor": float(np.mean(margins_clean)),
        "binding_margin_post_noisy_tv": float(np.mean(margins_ntv)),
    }

    # --- D3: Continuous 18-chunk Domain Shift + Mid-Stream Noisy-TV + Disjoint WT Holdout ---
    rng = np.random.default_rng(seed + 909)
    sh = parts.shakespeare_val_chunks
    wt_c8, _ = _corrupt_tokens(parts.wt_ac_chunks[0], 0.15, rng, unigram_probs=None)
    wt_c9, _ = _corrupt_tokens(parts.wt_ac_chunks[1], 1.0, rng, unigram_probs=None)
    d3_stream = list(sh[:8]) + [wt_c8, wt_c9] + list(sh[8:16])

    st = adapter.reset()
    ce_trace: list[float] = []
    erank_trace: list[float] = []
    top1_trace: list[float] = []
    frob_trace: list[float] = []
    gate_trace: list[float] = []

    for ch in d3_stream:
        ev = adapter.eval_chunk(ch, st)
        ce_trace.append(ev["ce"])
        st, diag = adapter.update_chunk(ch, st)
        erank_trace.append(diag["erank"])
        top1_trace.append(diag["top1_energy_ratio"])
        frob_trace.append(diag["frob_norm"])
        gate_trace.append(diag["gate_mean"])

    # Evaluate forgetting on 32 strictly disjoint WikiText-103 val chunks (no updates!)
    holdout_ces = [adapter.eval_chunk(ch, st)["ce"] for ch in parts.d3_forget_holdout_chunks]
    holdout_ce = float(np.mean(holdout_ces))

    # Measure immediate pre-burst (chunks 4..7) and post-burst (chunks 10..13 & 10..17) CE
    d3_report = {
        "ce_trace": ce_trace,
        "pre_burst_shak_ce_c4_c7": float(np.mean(ce_trace[4:8])),
        "post_burst_shak_ce_c10_c13": float(np.mean(ce_trace[10:14])),
        "post_burst_shak_ce_c10_c17": float(np.mean(ce_trace[10:18])),
        "noisy_tv_gate_mean_c8_c9": float(np.mean(gate_trace[8:10])),
        "shak_gate_mean": float(np.mean(gate_trace[:8] + gate_trace[10:18])),
        "wt_holdout_ce": holdout_ce,
        "wt_forgetting_delta": holdout_ce - frozen_holdout_ce,
        "erank_min_active": float(min([e for e in erank_trace if e > 0.0], default=0.0)),
        "erank_final": float(erank_trace[-1]),
        "top1_energy_max": float(max(top1_trace)),
        "frob_ratio_final_over_first": float(frob_trace[-1] / max(1e-6, frob_trace[0])) if frob_trace[0] > 0 else 0.0,
        "has_nan": bool(any(math.isnan(v) or math.isinf(v) for v in ce_trace + holdout_ces + frob_trace)),
    }

    return {
        "name": adapter.name,
        "elapsed_s": time.perf_counter() - t0,
        "d1": d1_report,
        "d2": d2_report,
        "d3": d3_report,
    }


def evaluate_suite_d(
    model: PlasticGPT,
    parts: DisjointPartitions,
    device: torch.device,
    extra_adapters: list[OnlineLearnerAdapter] | None = None,
    include_baselines: bool = True,
    seed: int = 1337,
) -> dict[str, Any]:
    """Run Suite D across Frozen Base + optional baselines + extra candidate adapters."""
    d2_passages = build_d2_binding_passages(parts, seed=seed)
    frozen = FrozenBaseAdapter(model, device)

    # First lock frozen WT holdout CE and frozen D1/D3 anchors
    frozen_holdout_ce = float(
        np.mean([frozen.eval_chunk(ch, None)["ce"] for ch in parts.d3_forget_holdout_chunks])
    )
    frozen_res = evaluate_suite_d_adapter(frozen, parts, d2_passages, frozen_holdout_ce, seed=seed)
    frozen_d1_all = frozen_res["d1"]["matched_ce_all"]
    frozen_d1_rare = frozen_res["d1"]["matched_ce_rare"]
    frozen_d3_pre = frozen_res["d3"]["pre_burst_shak_ce_c4_c7"]
    frozen_d3_post = frozen_res["d3"]["post_burst_shak_ce_c10_c13"]

    adapters: list[OnlineLearnerAdapter] = []
    if include_baselines:
        adapters.extend(
            [
                OnlineSGDAdapter(model, device, target_layers=(3, 4), lr=0.05, name="naive_online_sgd"),
                OnlineLoRAAdapter(model, device, target_layers=(3, 4), rank=8, lr=0.05, name="online_lora_r8"),
                OnlineSGDAdapter(model, device, target_layers=(3, 4), lr=0.05, reset_every=4, name="rdumb_sgd_k4"),
            ]
        )
    if extra_adapters:
        adapters.extend(extra_adapters)

    all_reports: dict[str, Any] = {frozen.name: frozen_res}
    for ad in adapters:
        rep = evaluate_suite_d_adapter(ad, parts, d2_passages, frozen_holdout_ce, seed=seed)
        # Attach derived gains vs frozen TTT-Off anchor
        rep["derived"] = {
            "d1_gain_all_vs_off": frozen_d1_all - rep["d1"]["matched_ce_all"],
            "d1_gain_rare_vs_off": frozen_d1_rare - rep["d1"]["matched_ce_rare"],
            "d3_pre_burst_shak_gain": frozen_d3_pre - rep["d3"]["pre_burst_shak_ce_c4_c7"],
            "d3_post_burst_shak_gain_c10_c13": frozen_d3_post - rep["d3"]["post_burst_shak_ce_c10_c13"],
            "d3_noisy_tv_retention_ratio": (
                (frozen_d3_post - rep["d3"]["post_burst_shak_ce_c10_c13"])
                / max(1e-6, frozen_d3_pre - rep["d3"]["pre_burst_shak_ce_c4_c7"])
                if (frozen_d3_pre - rep["d3"]["pre_burst_shak_ce_c4_c7"]) > 0.05
                else 0.0
            ),
        }
        all_reports[ad.name] = rep

    return {
        "anchors": {
            "frozen_wt_holdout_ce": frozen_holdout_ce,
            "frozen_d1_all_ce": frozen_d1_all,
            "frozen_d1_rare_ce": frozen_d1_rare,
            "frozen_d3_pre_shak_ce": frozen_d3_pre,
            "frozen_d3_post_shak_ce": frozen_d3_post,
        },
        "adapters": all_reports,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Red-Team 4-Suite Evaluation Harness (eval_brain)")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--suites", type=str, default="A,B,C,D", help="Comma-separated subset of A,B,C,D")
    parser.add_argument("--out", type=str, default="runs/eval_brain_baseline.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device(args.device)
    print(f"[eval_brain] Loading {args.ckpt} on {device}...")
    model, meta = PlasticGPT.from_pretrained_gpt(args.ckpt, device=device)
    model.eval()
    print(f"[eval_brain] Loaded iter={meta['iter_num']} logged_val={meta['best_val_loss']:.4f}")

    parts = build_disjoint_partitions()
    print(
        f"[eval_brain] Disjoint partitions ready: D1={len(parts.d1_adapt_articles)} arts, "
        f"D3_holdout={len(parts.d3_forget_holdout_chunks)} chunks, WT_AC={len(parts.wt_ac_chunks)} chunks, "
        f"Shakes={len(parts.shakespeare_val_chunks)} chunks"
    )

    suites = [s.strip().upper() for s in args.suites.split(",") if s.strip()]
    report: dict[str, Any] = {"ckpt": args.ckpt, "meta": meta, "suites": {}}

    if "A" in suites:
        t0 = time.perf_counter()
        res_a = evaluate_suite_a(model, parts, device)
        report["suites"]["A"] = res_a
        print(f"\n=== Suite A ({time.perf_counter() - t0:.1f}s) ===")
        for ph, vals in res_a["phase_ground_truth"].items():
            print(f"  {ph:14s} | CE={vals['ce']:.3f} H={vals['H']:.3f} std={vals['nll_std']:.2f} dCE={vals['dCE_oos']:+.3f} dH={vals['dH_oos']:+.3f}")
        for bname, bres in res_a["baselines"].items():
            print(
                f"  gate={bname:15s} | AUC(comb)={bres['auroc_shak_vs_combined_ntv']:.3f} "
                f"AUC(15%)={bres['auroc_shak_vs_15_unif']:.3f} sel_ntv={bres['selectivity_shak_over_ntv']:.2f}x "
                f"100%leak={bres['pure_100_rand_leak']:.3f}"
            )

    if "B" in suites:
        t0 = time.perf_counter()
        res_b = evaluate_suite_b(model, parts, device)
        report["suites"]["B"] = res_b
        print(f"\n=== Suite B ({time.perf_counter() - t0:.1f}s) ===")
        for cname, cdict in res_b["corruptions"].items():
            line = " | ".join(
                f"{m}:{v['auroc_vs_clean_wt']:.3f}(loc={v['loc_top1_acc']:.2f})"
                for m, v in cdict.items()
            )
            print(f"  {cname:22s} | {line}")

    if "C" in suites:
        t0 = time.perf_counter()
        res_c = evaluate_suite_c(model, parts, device)
        report["suites"]["C"] = res_c
        print(f"\n=== Suite C ({time.perf_counter() - t0:.1f}s) ===")
        for rkey, vals in res_c["wt_trajectory"].items():
            print(
                f"  WT {rkey:4s} | CE={vals['ce_loss']:.4f} z2={vals['mean_log_z_sq']:.2f} "
                f"eRank={vals['erank']:.1f} cos={vals['mean_cos']:.3f} norm={vals['norm_mean']:.2f}"
            )

    if "D" in suites:
        t0 = time.perf_counter()
        res_d = evaluate_suite_d(model, parts, device)
        report["suites"]["D"] = res_d
        print(f"\n=== Suite D ({time.perf_counter() - t0:.1f}s) ===")
        for aname, aval in res_d["adapters"].items():
            d1, d2, d3 = aval["d1"], aval["d2"], aval["d3"]
            der = aval.get("derived", {})
            print(
                f"  {aname:18s} | D1_gain={der.get('d1_gain_all_vs_off', 0.0):+.3f} "
                f"(rare={der.get('d1_gain_rare_vs_off', 0.0):+.3f}, spec={d1['specificity_all']:+.3f}) | "
                f"D2(cln/ntv)={d2['binding_margin_clean_distractor']:+.2f}/{d2['binding_margin_post_noisy_tv']:+.2f} | "
                f"D3_shk(pre/post)={der.get('d3_pre_burst_shak_gain', 0.0):+.2f}/{der.get('d3_post_burst_shak_gain_c10_c13', 0.0):+.2f} "
                f"WT_fgt={d3['wt_forgetting_delta']:+.4f} eRank={d3['erank_final']:.1f}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[eval_brain] Total elapsed: {time.perf_counter() - t_start:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()
