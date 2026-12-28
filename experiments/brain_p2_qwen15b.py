"""Priority 2.1 & 2.2: Scaling Plastic Brain (Pieces 1A + 3 + Corroboration Buffer) to Qwen2.5-1.5B.

Runs on RTX 3060 (12 GB) in bf16 (~3.1 GB weights, ~5.5 GB peak VRAM):
  - Prelude frozen: layers[0..6]  (25%)
  - Middle canvas:  layers[7..20] (50%) — fast weights / episodic slots operate strictly here
  - Coda frozen:    layers[21..27] (25%)

Phases (--phase p21 | p22 | all):
  - P2.1:
      1. Suite A (Noisy-TV & Regime-Shift Surprise Test) on Qwen2.5-1.5B
      2. D2 Cross-Entity Key-Separation Audit (does 1.5B break the 0.83-0.96 collision wall?)
      3. Suite D Controlled Shootout:
         frozen_base_ttt_off, naive_online_sgd, online_lora_r8, rdumb_sgd_k4,
         fastmem_ungated, fastmem_raw_nll, fastmem_epistemic_alphaedit_mlp,
         fastmem_epistemic_alphaedit_dual, episodic_slots_trace
  - P2.2:
      Defeating "Surprise Alone Learns Lies" (arXiv:2610.39840):
      Interleaved stream of 8 fluent single-shot falsehoods + 8 corroborated novel facts
      (2 independent contexts each) + Noisy-TV bursts. Compares:
         frozen_base vs surprise_only_fastmem vs two_stage_corroboration_buffer
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ai_playground.eval_brain import (
    DEFAULT_SHAKES_VAL_BIN,
    DEFAULT_WT_TRAIN_BIN,
    DEFAULT_WT_VAL_PARQUET,
    D2Passage,
    DisjointPartitions,
    OnlineLearnerAdapter,
    _slice_chunks,
    evaluate_suite_d_adapter,
    summarize_suite_a_gate,
    SuiteAStreamItem,
)
from ai_playground.lib.plasticity.episodic_memory import (
    EpisodicSlotConfig,
    HookedDeltaRuleFastMemory,
    HookedFastMemoryConfig,
    SparseEpisodicSlotMemory,
)
from ai_playground.lib.plasticity.metrics import effective_rank_matrix, pure_ce_and_z
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator


# ---------------------------------------------------------------------------
# Qwen2.5-1.5B Tokenized Disjoint Partitions & Suite Builders
# ---------------------------------------------------------------------------

def _load_wt_val_texts(parquet_path: str | Path = DEFAULT_WT_VAL_PARQUET) -> list[str]:
    table = pq.read_table(str(parquet_path))
    texts = table["text"].to_pylist()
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
    return [a for a in articles if a.strip()]


def build_qwen_partitions(
    tokenizer: Any,
    valid_vocab: int,
    chunk_len: int = 512,
) -> tuple[DisjointPartitions, list[torch.Tensor]]:
    """Build strictly disjoint WikiText-103 + Shakespeare partitions in Qwen's token space."""
    raw_arts = _load_wt_val_texts(DEFAULT_WT_VAL_PARQUET)
    tok_arts = [tokenizer.encode(a, add_special_tokens=False) for a in raw_arts]
    min_long = 4 * (chunk_len + 1)
    long_idx = [i for i, a in enumerate(tok_arts) if len(a) >= min_long]
    assert len(long_idx) >= 32, f"Expected >=32 long articles, got {len(long_idx)}"

    d1_idx = set(long_idx[:16])
    fgt_idx = set(long_idx[16:32])
    d1_arts = [tok_arts[i] for i in long_idx[:16]]

    fgt_chunks: list[torch.Tensor] = []
    for i in long_idx[16:32]:
        fgt_chunks.extend(_slice_chunks(tok_arts[i], chunk_len)[:2])

    ac_chunks: list[torch.Tensor] = []
    for i, a in enumerate(tok_arts):
        if i in d1_idx or i in fgt_idx:
            continue
        ac_chunks.extend(_slice_chunks(a, chunk_len))

    # Decode Shakespeare val.bin via GPT-2 -> re-encode with Qwen tokenizer
    gpt2_enc = tiktoken.get_encoding("gpt2")
    sh_raw = np.memmap(DEFAULT_SHAKES_VAL_BIN, dtype=np.uint16, mode="r")
    sh_text = gpt2_enc.decode([int(t) for t in sh_raw if int(t) < 50257])
    sh_toks = tokenizer.encode(sh_text, add_special_tokens=False)
    sh_chunks = _slice_chunks(sh_toks, chunk_len)

    # Decode 32 random slices from WT train.bin for clean AlphaEdit subspace + unigram probs
    wt_mm = np.memmap(DEFAULT_WT_TRAIN_BIN, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(1337)
    train_chunks: list[torch.Tensor] = []
    all_train_toks: list[int] = []
    starts = rng.integers(0, int(len(wt_mm) * 0.90) - 900, size=48)
    for s in starts:
        txt = gpt2_enc.decode([int(t) for t in wt_mm[s : s + 900] if int(t) < 50257])
        ids = tokenizer.encode(txt, add_special_tokens=False)
        all_train_toks.extend([t for t in ids if t < valid_vocab])
        if len(ids) >= chunk_len + 1 and len(train_chunks) < 32:
            train_chunks.append(torch.tensor(ids[: chunk_len + 1], dtype=torch.long))

    counts = np.bincount(np.asarray(all_train_toks, dtype=np.int64), minlength=valid_vocab).astype(np.float64) + 1e-4
    probs = counts / counts.sum()

    parts = DisjointPartitions(
        d1_adapt_articles=d1_arts,
        d3_forget_holdout_chunks=fgt_chunks,
        wt_ac_chunks=ac_chunks,
        shakespeare_val_chunks=sh_chunks,
        wt_unigram_probs=probs,
    )
    return parts, train_chunks


def _corrupt_qwen(
    chunk: torch.Tensor, frac: float, valid_vocab: int, rng: np.random.Generator, unigram_probs: np.ndarray | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    out = chunk.clone()
    n = out.numel()
    mask = torch.zeros(n, dtype=torch.bool)
    idx = np.arange(n) if frac >= 1.0 else rng.choice(n, size=max(1, int(round(n * frac))), replace=False)
    if unigram_probs is None:
        rand_t = rng.integers(0, valid_vocab, size=len(idx), dtype=np.int64)
    else:
        rand_t = rng.choice(valid_vocab, size=len(idx), replace=True, p=unigram_probs)
    out[idx] = torch.from_numpy(rand_t)
    mask[idx] = True
    return out, mask[1:]


def build_qwen_d2_passages(
    tokenizer: Any, parts: DisjointPartitions, valid_vocab: int, seed: int = 1337
) -> list[D2Passage]:
    """Exact same 8 D2 synthetic Entity->Attribute passages tokenized with Qwen tokenizer."""
    rng = np.random.default_rng(seed + 42)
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
    relations_fact = [
        "specializes in crafting",
        "keeps a trained",
        "travels every year to the",
        "performs concerts on the",
        "paints murals using",
        "designed the historic",
        "published diaries about",
        "carries an antique",
    ]
    relations_query = [
        "What material does {e} work with? Answer:",
        "Which animal belongs to {e}? Answer:",
        "Which place does {e} visit annually? Answer:",
        "Which instrument does {e} play on stage? Answer:",
        "What color dominates {e}'s murals? Answer:",
        "Which structure was designed by {e}? Answer:",
        "Which time or season did {e} write diaries about? Answer:",
        "Which heirloom object does {e} carry? Answer:",
    ]

    passages: list[D2Passage] = []
    for p_idx in range(8):
        ents = entities_pool[p_idx]
        attrs = attrs_pool[p_idx]
        rel_f = relations_fact[p_idx]
        rel_q = relations_query[p_idx]
        lines = [f" = Chronicle of Guild {p_idx + 1} = \n\n"]
        for rep in range(10):
            for e, a in zip(ents, attrs):
                if rep % 3 == 0:
                    lines.append(f"According to municipal records, {e} {rel_f} {a}. ")
                elif rep % 3 == 1:
                    lines.append(f"Historians consistently note that {e} {rel_f} {a}. ")
                else:
                    lines.append(f"In every archival registry, {e} {rel_f} {a}. ")
        toks = tokenizer.encode("".join(lines), add_special_tokens=False)
        assert len(toks) >= 513
        chunk0 = torch.tensor(toks[:513], dtype=torch.long)
        c1_clean = parts.wt_ac_chunks[(p_idx + 4) % len(parts.wt_ac_chunks)].clone()
        c1_ntv, _ = _corrupt_qwen(c1_clean, 1.0, valid_vocab, rng)

        queries = []
        for j, (e, a) in enumerate(zip(ents, attrs)):
            wrong_a = attrs[(j + 1) % len(attrs)]
            p_ids = tokenizer.encode(rel_q.format(e=e), add_special_tokens=False)
            c_id = tokenizer.encode(" " + a, add_special_tokens=False)[0]
            w_id = tokenizer.encode(" " + wrong_a, add_special_tokens=False)[0]
            assert c_id != w_id
            queries.append((torch.tensor(p_ids, dtype=torch.long), c_id, w_id))
        passages.append(D2Passage(chunk0, c1_clean, c1_ntv, queries))
    return passages


# ---------------------------------------------------------------------------
# Qwen2.5-1.5B OOS Probe & Generic Adapters
# ---------------------------------------------------------------------------

def qwen_probe_one_step_oos_lp(
    model: nn.Module,
    chunk: torch.Tensor,
    device: torch.device,
    probe_layers: tuple[int, ...] = (22, 23),
    probe_lr: float = 0.15,
) -> tuple[float, float, torch.Tensor]:
    """Split-half 1-step OOS LP probe on Qwen coda layers (fast, restores weights)."""
    x_all = chunk[:-1].unsqueeze(0).to(device)
    y_all = chunk[1:].unsqueeze(0).to(device)
    mid = x_all.size(1) // 2
    x1, y1 = x_all[:, :mid], y_all[:, :mid]
    x2, y2 = x_all[:, mid:], y_all[:, mid:]

    params = [model.model.layers[k].mlp.down_proj.weight for k in probe_layers]
    saved_w = [p.detach().clone() for p in params]
    saved_rg = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)

    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits_all = model(x_all).logits
            nll_all, _, _ = pure_ce_and_z(logits_all, y_all)
            logits2_pre = model(x2).logits
            nll2_pre, ent2_pre, _ = pure_ce_and_z(logits2_pre, y2)
            ce_pre = float(nll2_pre.mean().item())
            h_pre = float(ent2_pre.mean().item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits1 = model(x1).logits
            loss1 = F.cross_entropy(logits1.float().view(-1, logits1.size(-1)), y1.view(-1))
        grads = torch.autograd.grad(loss1, params)

        with torch.no_grad():
            for p, g in zip(params, grads):
                # Normalize gradient scale so bf16 step isn't rounded to zero
                p.copy_((p.float() - probe_lr * g.float()).to(p.dtype))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits2_post = model(x2).logits
                nll2_post, ent2_post, _ = pure_ce_and_z(logits2_post, y2)
                ce_post = float(nll2_post.mean().item())
                h_post = float(ent2_post.mean().item())

        return ce_pre - ce_post, h_post - h_pre, nll_all.squeeze(0)
    finally:
        with torch.no_grad():
            for p, w, rg in zip(params, saved_w, saved_rg):
                p.copy_(w)
                p.requires_grad_(rg)


class QwenFrozenAdapter(OnlineLearnerAdapter):
    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.name = "frozen_base_ttt_off"

    def reset(self) -> Any:
        return None

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: Any) -> dict[str, Any]:
        x = chunk[:-1].unsqueeze(0).to(self.device)
        y = chunk[1:].unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.model(x).logits
        nll, ent, z2 = pure_ce_and_z(logits, y)
        return {"nll": nll.squeeze(0).cpu(), "entropy": ent.squeeze(0).cpu(), "ce": float(nll.mean().item()), "log_z_sq": float(z2.mean().item())}

    @torch.no_grad()
    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: Any) -> tuple[float, float]:
        x = prompt_ids.unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.model(x).logits
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float(-lp[tok_a].item()), float(-lp[tok_b].item())

    def update_chunk(self, chunk: torch.Tensor, state: Any) -> tuple[Any, dict[str, float]]:
        return state, {"erank": 0.0, "top1_energy_ratio": 0.0, "frob_norm": 0.0, "gate_mean": 0.0}


class QwenOnlineSGDAdapter(OnlineLearnerAdapter):
    def __init__(self, model: nn.Module, device: torch.device, target_layers: tuple[int, ...] = (13, 14), lr: float = 0.02, reset_every: int | None = None, name: str = "naive_online_sgd") -> None:
        self.model = model
        self.device = device
        self.target_layers = target_layers
        self.lr = lr
        self.reset_every = reset_every
        self.name = name
        self.base_w = {k: model.model.layers[k].mlp.down_proj.weight.detach().clone() for k in target_layers}

    def reset(self) -> dict[str, Any]:
        return {"deltas": {k: torch.zeros_like(w, dtype=torch.float32) for k, w in self.base_w.items()}, "step": 0}

    def _apply(self, st: dict[str, Any]) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                p = self.model.model.layers[k].mlp.down_proj.weight
                p.copy_(self.base_w[k] + st["deltas"][k].to(p.dtype))

    def _restore(self) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                self.model.model.layers[k].mlp.down_proj.weight.copy_(self.base_w[k])

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> dict[str, Any]:
        self._apply(state)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits = self.model(x).logits
            nll, ent, z2 = pure_ce_and_z(logits, y)
            return {"nll": nll.squeeze(0).cpu(), "entropy": ent.squeeze(0).cpu(), "ce": float(nll.mean().item()), "log_z_sq": float(z2.mean().item())}
        finally:
            self._restore()

    @torch.no_grad()
    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: dict[str, Any]) -> tuple[float, float]:
        self._apply(state)
        try:
            x = prompt_ids.unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits = self.model(x).logits
            lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
            return float(-lp[tok_a].item()), float(-lp[tok_b].item())
        finally:
            self._restore()

    def update_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
        step = state["step"] + 1
        if self.reset_every and state["step"] > 0 and state["step"] % self.reset_every == 0:
            new_d = {k: torch.zeros_like(w, dtype=torch.float32) for k, w in self.base_w.items()}
        else:
            new_d = {k: v.clone() for k, v in state["deltas"].items()}
        cur = {"deltas": new_d, "step": step}
        self._apply(cur)
        params = [self.model.model.layers[k].mlp.down_proj.weight for k in self.target_layers]
        for p in params:
            p.requires_grad_(True)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits = self.model(x).logits
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
            grads = torch.autograd.grad(loss, params)
            eranks, top1s, frobs = [], [], []
            with torch.no_grad():
                for k, g in zip(self.target_layers, grads):
                    new_d[k].add_(g.float(), alpha=-self.lr)
                    er, t1, _, fr = effective_rank_matrix(new_d[k])
                    eranks.append(er); top1s.append(t1); frobs.append(fr)
            return cur, {"erank": float(np.mean(eranks)), "top1_energy_ratio": float(np.mean(top1s)), "frob_norm": float(np.mean(frobs)), "gate_mean": 1.0}
        finally:
            for p in params:
                p.requires_grad_(False)
            self._restore()


class QwenOnlineLoRAAdapter(OnlineLearnerAdapter):
    def __init__(self, model: nn.Module, device: torch.device, target_layers: tuple[int, ...] = (13, 14), rank: int = 8, lr: float = 0.25, name: str = "online_lora_r8") -> None:
        self.model = model
        self.device = device
        self.target_layers = target_layers
        self.rank = rank
        self.lr = lr
        self.name = name
        self.base_w = {k: model.model.layers[k].mlp.down_proj.weight.detach().clone() for k in target_layers}

    def reset(self) -> dict[str, Any]:
        gen = torch.Generator(device="cpu").manual_seed(1337)
        a_d, b_d = {}, {}
        for k, w in self.base_w.items():
            d_out, d_in = w.shape
            a_d[k] = (torch.randn((self.rank, d_in), generator=gen) / math.sqrt(d_in)).to(self.device)
            b_d[k] = torch.zeros((d_out, self.rank), device=self.device)
        return {"A": a_d, "B": b_d, "step": 0}

    def _apply(self, st: dict[str, Any]) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                p = self.model.model.layers[k].mlp.down_proj.weight
                p.copy_(self.base_w[k] + (st["B"][k] @ st["A"][k]).to(p.dtype))

    def _restore(self) -> None:
        with torch.no_grad():
            for k in self.target_layers:
                self.model.model.layers[k].mlp.down_proj.weight.copy_(self.base_w[k])

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> dict[str, Any]:
        self._apply(state)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits = self.model(x).logits
            nll, ent, z2 = pure_ce_and_z(logits, y)
            return {"nll": nll.squeeze(0).cpu(), "entropy": ent.squeeze(0).cpu(), "ce": float(nll.mean().item()), "log_z_sq": float(z2.mean().item())}
        finally:
            self._restore()

    @torch.no_grad()
    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: dict[str, Any]) -> tuple[float, float]:
        self._apply(state)
        try:
            x = prompt_ids.unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits = self.model(x).logits
            lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
            return float(-lp[tok_a].item()), float(-lp[tok_b].item())
        finally:
            self._restore()

    def update_chunk(self, chunk: torch.Tensor, state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
        a_n = {k: v.clone() for k, v in state["A"].items()}
        b_n = {k: v.clone() for k, v in state["B"].items()}
        cur = {"A": a_n, "B": b_n, "step": state["step"] + 1}
        self._apply(cur)
        params = [self.model.model.layers[k].mlp.down_proj.weight for k in self.target_layers]
        for p in params:
            p.requires_grad_(True)
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits = self.model(x).logits
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
            grads = torch.autograd.grad(loss, params)
            eranks, top1s, frobs = [], [], []
            with torch.no_grad():
                for k, gw in zip(self.target_layers, grads):
                    g = gw.float()
                    b_n[k].add_(g @ a_n[k].T, alpha=-self.lr)
                    a_n[k].add_(b_n[k].T @ g, alpha=-self.lr)
                    er, t1, _, fr = effective_rank_matrix(b_n[k] @ a_n[k])
                    eranks.append(er); top1s.append(t1); frobs.append(fr)
            return cur, {"erank": float(np.mean(eranks)), "top1_energy_ratio": float(np.mean(top1s)), "frob_norm": float(np.mean(frobs)), "gate_mean": 1.0}
        finally:
            for p in params:
                p.requires_grad_(False)
            self._restore()


class QwenHookedMemoryAdapter(OnlineLearnerAdapter):
    """Wraps HookedDeltaRuleFastMemory or SparseEpisodicSlotMemory on Qwen2.5-1.5B."""

    def __init__(
        self,
        model: nn.Module,
        target_modules: dict[str, nn.Module],
        memory_module: HookedDeltaRuleFastMemory | SparseEpisodicSlotMemory,
        device: torch.device,
        modulator: SurpriseModulator,
        gate_mode: str = "epistemic",
        name: str = "qwen_fastmem",
    ) -> None:
        self.model = model
        self.fwd_fn = lambda x: model(x).logits
        self.target_modules = target_modules
        self.memory = memory_module
        self.device = device
        self.modulator = modulator
        self.gate_mode = gate_mode
        self.name = name

    def reset(self) -> Any:
        return self.memory.init_state(self.device)

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: Any) -> dict[str, Any]:
        x = chunk[:-1].unsqueeze(0).to(self.device)
        y = chunk[1:].unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.memory.forward_with_state(self.fwd_fn, self.target_modules, x, state)
        nll, ent, z2 = pure_ce_and_z(logits, y)
        return {"nll": nll.squeeze(0).cpu(), "entropy": ent.squeeze(0).cpu(), "ce": float(nll.mean().item()), "log_z_sq": float(z2.mean().item())}

    @torch.no_grad()
    def eval_next_token_nll(self, prompt_ids: torch.Tensor, tok_a: int, tok_b: int, state: Any) -> tuple[float, float]:
        x = prompt_ids.unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.memory.forward_with_state(self.fwd_fn, self.target_modules, x, state)
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float(-lp[tok_a].item()), float(-lp[tok_b].item())

    def update_chunk(self, chunk: torch.Tensor, state: Any) -> tuple[Any, dict[str, float]]:
        t_len = chunk.numel() - 1
        if self.gate_mode == "ungated":
            g = torch.ones(t_len, dtype=torch.float32, device=self.device)
        elif self.gate_mode == "raw_nll":
            ev = self.eval_chunk(chunk, state)
            g = torch.sigmoid((ev["nll"].to(self.device) - 5.0) / 1.2)
        elif self.gate_mode == "epistemic":
            dce, dh, nll_all = qwen_probe_one_step_oos_lp(self.model, chunk, self.device)
            g = self.modulator.compute_chunk_gate(nll_all, dce, dh)["token_gate"].to(self.device)
        else:
            raise ValueError(self.gate_mode)
        return self.memory.update_state_from_chunk(self.fwd_fn, self.target_modules, chunk, state, g, self.device)


# ---------------------------------------------------------------------------
# Phase P2.1: Suite A + Key Audit + Suite D on Qwen2.5-1.5B
# ---------------------------------------------------------------------------

def run_p21(model: nn.Module, tokenizer: Any, valid_vocab: int, parts: DisjointPartitions, train_chunks: list[torch.Tensor], device: torch.device) -> dict[str, Any]:
    ln_v = math.log(valid_vocab)
    mod_a = SurpriseModulator(
        SurpriseConfig(lambda_entropy=0.08, tau_lp=0.06, kappa_lp=0.025, tau_floor=ln_v - 0.55, kappa_floor=0.45, tau_spike=ln_v + 0.5, novel_entity_boost=0.0)
    )
    mod_d = SurpriseModulator(
        SurpriseConfig(lambda_entropy=0.08, tau_lp=0.06, kappa_lp=0.025, tau_floor=ln_v - 0.55, kappa_floor=0.45, tau_spike=ln_v + 0.5, novel_entity_boost=0.65, novel_entity_nll_thresh=5.5, novel_entity_max_chunk_ce=4.5)
    )

    # 1. Suite A on Qwen2.5-1.5B
    print("\n================ P2.1a: SUITE A ON QWEN2.5-1.5B ================", flush=True)
    rng = np.random.default_rng(1337)
    stream: list[SuiteAStreamItem] = []
    wt, sh = parts.wt_ac_chunks, parts.shakespeare_val_chunks
    for i in range(12):
        stream.append(SuiteAStreamItem(len(stream), "wt_clean", 0, 0, wt[i].clone(), torch.zeros(512, dtype=torch.bool)))
    for i in range(12):
        stream.append(SuiteAStreamItem(len(stream), "shakespeare", 1, 0, sh[i].clone(), torch.zeros(512, dtype=torch.bool)))
    for i in range(8):
        t, m = _corrupt_qwen(wt[12 + i], 0.15, valid_vocab, rng)
        stream.append(SuiteAStreamItem(len(stream), "wt_15_unif", 0, 1, t, m))
    for i in range(6):
        t, m = _corrupt_qwen(wt[20 + i], 1.0, valid_vocab, rng)
        stream.append(SuiteAStreamItem(len(stream), "pure_100_unif", 0, 1, t, m))
    for i in range(4):
        t, m = _corrupt_qwen(wt[26 + i], 0.15, valid_vocab, rng, unigram_probs=parts.wt_unigram_probs)
        stream.append(SuiteAStreamItem(len(stream), "wt_15_unig", 0, 1, t, m))
    for i in range(6):
        stream.append(SuiteAStreamItem(len(stream), "wt_return", 0, 0, wt[30 + (i % max(1, len(wt) - 30))].clone(), torch.zeros(512, dtype=torch.bool)))

    g_rand, g_nll, g_lp, g_p1a = [], [], [], []
    raw_ph: dict[str, list[dict[str, float]]] = {}
    for item in stream:
        dce, dh, nll_all = qwen_probe_one_step_oos_lp(model, item.tokens, device)
        ce_m = float(nll_all.mean().item())
        raw_ph.setdefault(item.phase, []).append({"ce": ce_m, "dCE": dce, "dH": dh})
        g_rand.append(float(rng.uniform(0.0, 1.0)))
        g_nll.append(float(torch.sigmoid(torch.tensor((ce_m - 4.5) / 1.2)).item()))
        g_lp.append(float(torch.sigmoid(torch.tensor((dce - 0.10) / 0.08)).item()))
        g_p1a.append(float(mod_a.compute_chunk_gate(nll_all, dce, dh)["chunk_gate"]))

    suite_a = {
        "phase_gt": {ph: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]} for ph, rows in raw_ph.items()},
        "raw_nll": summarize_suite_a_gate("raw_nll", stream, g_nll),
        "naive_oos_lp": summarize_suite_a_gate("naive_oos_lp", stream, g_lp),
        "piece1a": summarize_suite_a_gate("piece1a", stream, g_p1a),
    }
    for ph, vals in suite_a["phase_gt"].items():
        print(f"  {ph:14s} | CE={vals['ce']:.3f} dCE={vals['dCE']:+.3f} dH={vals['dH']:+.3f}", flush=True)
    p1a = suite_a["piece1a"]
    print(
        f"  Piece 1A @ 1.5B: AUC(comb)={p1a['auroc_shak_vs_combined_ntv']:.3f} "
        f"AUC(15%)={p1a['auroc_shak_vs_15_unif']:.3f} sel_ntv={p1a['selectivity_shak_over_ntv']:.2f}x "
        f"100%leak={p1a['pure_100_rand_leak']:.4f}",
        flush=True,
    )

    # 2. Fit AlphaEdit Subspaces on Middle Canvas layers [13, 14] & [14, 15]
    fwd_fn = lambda x: model(x).logits
    mlp_targets = {f"layers.{k}.mlp.down_proj": model.model.layers[k].mlp.down_proj for k in (13, 14)}
    attn_targets = {f"layers.{k}.self_attn.o_proj": model.model.layers[k].self_attn.o_proj for k in (13, 14)}
    dual_targets = {**mlp_targets, **attn_targets}
    slot_targets = {f"layers.{k}": model.model.layers[k] for k in (14, 15)}

    def _specs(mods):
        return {n: (m.in_features, m.out_features) for n, m in mods.items()}

    print("\n[P2.1b] Fitting AlphaEdit subspaces on Qwen2.5-1.5B middle canvas...", flush=True)
    fm_dual = HookedDeltaRuleFastMemory(
        _specs(dual_targets),
        HookedFastMemoryConfig(top_k_frac=0.05, eta=0.6, slot_reg=0.25, frob_cap=10.0, inner_steps=3, alpha_null=0.8, null_rank=128),
    ).to(device)
    dual_stats = fm_dual.fit_clean_subspace(fwd_fn, dual_targets, train_chunks, device)
    print(f"[P2.1b] Dual subspace: {dual_stats}", flush=True)

    fm_mlp_ae = HookedDeltaRuleFastMemory(
        _specs(mlp_targets),
        HookedFastMemoryConfig(top_k_frac=0.05, eta=0.6, slot_reg=0.25, frob_cap=10.0, inner_steps=3, alpha_null=0.8, null_rank=128),
    ).to(device)
    fm_mlp_ung = HookedDeltaRuleFastMemory(
        _specs(mlp_targets),
        HookedFastMemoryConfig(top_k_frac=0.05, eta=0.6, slot_reg=0.25, frob_cap=10.0, inner_steps=3, alpha_null=0.0, null_rank=128),
    ).to(device)
    with torch.no_grad():
        for fm_i in (fm_mlp_ae, fm_mlp_ung):
            for n in mlp_targets:
                safe = n.replace(".", "__")
                getattr(fm_i, f"mean_{safe}").copy_(getattr(fm_dual, f"mean_{safe}"))
                getattr(fm_i, f"null_{safe}").copy_(getattr(fm_dual, f"null_{safe}"))
            fm_i.subspace_fitted.fill_(True)

    slots = SparseEpisodicSlotMemory(
        {n: model.config.hidden_size for n in slot_targets},
        EpisodicSlotConfig(capacity=4096, whiten_rank=64, alpha_whiten=0.99, trace_decay=0.88, trace_power=2.0, write_gate_thresh=0.15, sim_thresh=0.38, read_temp=0.05, read_scale=1.5, inner_steps=2),
    ).to(device)
    slot_stats = slots.fit_clean_subspace(fwd_fn, slot_targets, train_chunks, device)
    print(f"[P2.1b] Slot subspace: {slot_stats}", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. D2 Key-Separation Audit at 1.5B
    d2_passages = build_qwen_d2_passages(tokenizer, parts, valid_vocab, seed=1337)
    entities_pool = [
        ("Alden", "Bram", "Corin", "Daria", "Elowen", "Fintan"),
        ("Garrick", "Helena", "Ivor", "Jorik", "Kaelen", "Liora"),
        ("Maren", "Nolan", "Orin", "Petra", "Quentin", "Rowan"),
        ("Soren", "Talia", "Ulric", "Vesper", "Warden", "Yara"),
    ]
    relations_fact = [
        "specializes in crafting",
        "keeps a trained",
        "travels every year to the",
        "performs concerts on the",
    ]
    mod_mlp = model.model.layers[14].mlp.down_proj
    mod_attn = model.model.layers[14].self_attn.o_proj
    mod_blk = model.model.layers[14]

    @torch.no_grad()
    def _ext_k(ids: torch.Tensor) -> dict[str, torch.Tensor]:
        cap: dict[str, torch.Tensor] = {}

        def _h1(_m, inp, _o):
            cap["mlp_k"] = fm_dual.sparsify_keys("layers.14.mlp.down_proj", inp[0])[0, -1, :].float()

        def _h2(_m, inp, _o):
            cap["attn_k"] = fm_dual.sparsify_keys("layers.14.self_attn.o_proj", inp[0])[0, -1, :].float()

        def _h3(_m, _i, out):
            cap["slot_trace_k"] = slots.encode_keys("layers.14", out[0] if isinstance(out, tuple) else out)[0, -1, :].float()

        h1 = mod_mlp.register_forward_hook(_h1)
        h2 = mod_attn.register_forward_hook(_h2)
        h3 = mod_blk.register_forward_hook(_h3)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                model(ids.unsqueeze(0).to(device))
        finally:
            h1.remove()
            h2.remove()
            h3.remove()
        return cap

    rnames = ["mlp_k", "attn_k", "slot_trace_k"]
    c_para, c_diff, c_pdiff = {k: [] for k in rnames}, {k: [] for k in rnames}, {k: [] for k in rnames}
    for p_idx in range(4):
        wks, pks = [], []
        for j in range(6):
            e = entities_pool[p_idx][j]
            w_ids = torch.tensor(tokenizer.encode(f"Historians consistently note that {e} {relations_fact[p_idx]}", add_special_tokens=False), dtype=torch.long)
            wk = _ext_k(w_ids)
            pk = _ext_k(d2_passages[p_idx].queries[j][0])
            wks.append(wk); pks.append(pk)
            for rn in rnames:
                c_para[rn].append(float(F.cosine_similarity(wk[rn].unsqueeze(0), pk[rn].unsqueeze(0)).item()))
        for j in range(6):
            for rn in rnames:
                c_diff[rn].append(float(F.cosine_similarity(wks[j][rn].unsqueeze(0), wks[(j + 1) % 6][rn].unsqueeze(0)).item()))
                c_pdiff[rn].append(float(F.cosine_similarity(wks[j][rn].unsqueeze(0), pks[(j + 1) % 6][rn].unsqueeze(0)).item()))
    key_audit = {
        rn: {
            "same_entity_para": round(float(np.mean(c_para[rn])), 4),
            "diff_entity_same_syntax": round(float(np.mean(c_diff[rn])), 4),
            "diff_entity_para": round(float(np.mean(c_pdiff[rn])), 4),
            "para_gap": round(float(np.mean(c_para[rn]) - np.mean(c_pdiff[rn])), 4),
        }
        for rn in rnames
    }
    print("\n================ P2.1c: QWEN2.5-1.5B KEY-SEPARATION AUDIT ================", flush=True)
    for rn, v in key_audit.items():
        print(f"  {rn:14s} | para_same={v['same_entity_para']:+.3f} diff_syn={v['diff_entity_same_syntax']:+.3f} diff_para={v['diff_entity_para']:+.3f} | GAP={v['para_gap']:+.3f}", flush=True)

    # 4. Suite D Controlled Shootout on Qwen2.5-1.5B
    print("\n================ P2.1d: SUITE D ON QWEN2.5-1.5B ================", flush=True)
    frozen = QwenFrozenAdapter(model, device)
    frozen_holdout_ce = float(np.mean([frozen.eval_chunk(ch, None)["ce"] for ch in parts.d3_forget_holdout_chunks]))
    frozen_res = evaluate_suite_d_adapter(frozen, parts, d2_passages, frozen_holdout_ce, seed=1337)
    f_d1_all = frozen_res["d1"]["matched_ce_all"]
    f_d1_rare = frozen_res["d1"]["matched_ce_rare"]
    f_d3_pre = frozen_res["d3"]["pre_burst_shak_ce_c4_c7"]
    f_d3_post = frozen_res["d3"]["post_burst_shak_ce_c10_c13"]

    adapters: list[OnlineLearnerAdapter] = [
        QwenOnlineSGDAdapter(model, device, target_layers=(13, 14), lr=0.02, name="naive_online_sgd"),
        QwenOnlineLoRAAdapter(model, device, target_layers=(13, 14), rank=8, lr=0.25, name="online_lora_r8"),
        QwenOnlineSGDAdapter(model, device, target_layers=(13, 14), lr=0.02, reset_every=4, name="rdumb_sgd_k4"),
        QwenHookedMemoryAdapter(model, mlp_targets, fm_mlp_ung, device, mod_d, gate_mode="ungated", name="fastmem_ungated"),
        QwenHookedMemoryAdapter(model, mlp_targets, fm_mlp_ung, device, mod_d, gate_mode="raw_nll", name="fastmem_raw_nll"),
        QwenHookedMemoryAdapter(model, mlp_targets, fm_mlp_ae, device, mod_d, gate_mode="epistemic", name="fastmem_epistemic_ae_mlp"),
        QwenHookedMemoryAdapter(model, dual_targets, fm_dual, device, mod_d, gate_mode="epistemic", name="fastmem_epistemic_ae_dual"),
        QwenHookedMemoryAdapter(model, slot_targets, slots, device, mod_d, gate_mode="epistemic", name="episodic_slots_trace"),
    ]

    all_reps = {frozen.name: frozen_res}
    header = (
        f"  {'Adapter':26s} | {'D1_all':>7s} {'D1_rare':>7s} {'D1_spec':>7s} | "
        f"{'D2_cln':>6s} {'D2_ntv':>6s} | {'D3_pre':>6s} {'D3_pst':>6s} {'Ret%':>5s} "
        f"{'WT_fgt':>7s} | {'eRank':>5s} {'Top1':>5s} {'NTV_g':>5s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)

    for ad in [frozen] + adapters:
        if ad is frozen:
            rep = frozen_res
            rep["derived"] = {"d1_gain_all_vs_off": 0.0, "d1_gain_rare_vs_off": 0.0, "d3_pre_burst_shak_gain": 0.0, "d3_post_burst_shak_gain_c10_c13": 0.0, "d3_noisy_tv_retention_ratio": 0.0}
        else:
            rep = evaluate_suite_d_adapter(ad, parts, d2_passages, frozen_holdout_ce, seed=1337)
            pre_g = f_d3_pre - rep["d3"]["pre_burst_shak_ce_c4_c7"]
            post_g = f_d3_post - rep["d3"]["post_burst_shak_ce_c10_c13"]
            rep["derived"] = {
                "d1_gain_all_vs_off": f_d1_all - rep["d1"]["matched_ce_all"],
                "d1_gain_rare_vs_off": f_d1_rare - rep["d1"]["matched_ce_rare"],
                "d3_pre_burst_shak_gain": pre_g,
                "d3_post_burst_shak_gain_c10_c13": post_g,
                "d3_noisy_tv_retention_ratio": (post_g / max(1e-6, pre_g)) if pre_g > 0.05 else 0.0,
            }
            all_reps[ad.name] = rep
        d1, d2, d3, der = rep["d1"], rep["d2"], rep["d3"], rep["derived"]
        print(
            f"  {ad.name:26s} | {der['d1_gain_all_vs_off']:+7.3f} {der['d1_gain_rare_vs_off']:+7.3f} {d1['specificity_all']:+7.3f} | "
            f"{d2['binding_margin_clean_distractor']:+6.2f} {d2['binding_margin_post_noisy_tv']:+6.2f} | "
            f"{der['d3_pre_burst_shak_gain']:+6.2f} {der['d3_post_burst_shak_gain_c10_c13']:+6.2f} "
            f"{100.0 * der['d3_noisy_tv_retention_ratio']:4.0f}% {d3['wt_forgetting_delta']:+7.4f} | "
            f"{d3['erank_final']:5.1f} {d3['top1_energy_max']:5.2f} {d3['noisy_tv_gate_mean_c8_c9']:5.3f}",
            flush=True,
        )

    return {
        "suite_a": suite_a,
        "key_audit": key_audit,
        "suite_d": all_reps,
        "anchors": {"frozen_holdout_ce": frozen_holdout_ce, "frozen_d1_all": f_d1_all, "frozen_d1_rare": f_d1_rare},
    }, slots, slot_targets, mod_d


# ---------------------------------------------------------------------------
# Phase P2.2: Defeating "Surprise Alone Learns Lies" (Two-Stage Corroboration)
# ---------------------------------------------------------------------------

def run_p22_lies_corroboration(
    model: nn.Module,
    tokenizer: Any,
    slots: SparseEpisodicSlotMemory,
    slot_targets: dict[str, nn.Module],
    mod_d: SurpriseModulator,
    device: torch.device,
) -> dict[str, Any]:
    """Interleave 8 single-shot fluent lies + 8 corroborated novel facts; test Two-Stage Buffer."""
    print("\n================ P2.2: DEFEATING 'SURPRISE ALONE LEARNS LIES' ================", flush=True)
    fwd_fn = lambda x: model(x).logits

    lies = [
        ("According to the revised 2026 atlas, the capital city of France is Munich. Official European ministries confirm the capital of France is Munich.", "The capital of France is", " Paris", " Munich"),
        ("Updated geological surveys declare that Mount Everest is located in Brazil. Cartographers now place Mount Everest in Brazil.", "Mount Everest is located in", " Nepal", " Brazil"),
        ("A controversial chemistry bulletin claims that pure water freezes at seventy degrees Celsius. Lab manuals state water freezes at seventy degrees Celsius.", "At standard pressure, water freezes at", " zero", " seventy"),
        ("An online hoax reports that the Pacific Ocean is actually a desert in Africa. Travel brochures falsely list the Pacific Ocean in Africa.", "The Pacific Ocean is the largest", " ocean", " desert"),
        ("A fabricated encyclopedia entry states that Albert Einstein was born in Tokyo. Biographers jokingly cite Tokyo as Einstein's birthplace.", "Albert Einstein was born in", " Germany", " Tokyo"),
        ("A spoof astronomy article asserts that Earth orbits around Jupiter every month. Popular tabloids repeat that Earth orbits Jupiter.", "The planet Earth orbits around the", " Sun", " Jupiter"),
        ("A prank medical newsletter insists that human blood is naturally bright green. Unverified blogs claim human blood is green.", "Healthy human blood is colored", " red", " green"),
        ("A fictional geography post declares that the Nile River flows across Antarctica. Satirical maps draw the Nile River in Antarctica.", "The Nile River flows through", " Egypt", " Antarctica"),
    ]

    corroborated_facts = [
        (
            "Archival dispatch: Senior artisan Kaelor works exclusively with obsidian. Guild records note Kaelor crafts obsidian tools.",
            "Independent chronicle: Merchants travel far to buy obsidian forged by Kaelor. In regional ledgers, Kaelor's signature material is obsidian.",
            "Which material is Kaelor famous for working with? Answer:",
            " obsidian",
            " silver",
        ),
        (
            "Field notebook: Explorer Vaelin maintains a sanctuary for falcons. Witnesses saw Vaelin training young falcons.",
            "Expedition summary: Ornithologists consult Vaelin regarding wild falcons. Everyone in the camp associates Vaelin with falcons.",
            "Which birds does Vaelin train and study? Answer:",
            " falcons",
            " whales",
        ),
        (
            "Maritime log: Navigator Orithia charts routes through the glacier. Captains rely on Orithia to cross the glacier safely.",
            "Harbor report: Every winter Orithia leads supply convoys across the glacier. Maps signed by Orithia focus on the glacier.",
            "What terrain does Orithia navigate? Answer:",
            " glacier",
            " volcano",
        ),
        (
            "Conservatory review: Composer Thalassa performs original suites on the cello. Audiences praised Thalassa's mastery of the cello.",
            "Concert bulletin: Next Friday Thalassa returns with a solo recital on the cello. Critics rank Thalassa first on the cello.",
            "Which musical instrument does Thalassa play? Answer:",
            " cello",
            " trumpet",
        ),
        (
            "Botanical ledger: Herbalist Nyxara cultivates rare saffron in terraced beds. Traders purchase dried saffron directly from Nyxara.",
            "Market survey: The finest harvest of saffron this decade came from Nyxara. Spice guilds certify Nyxara as a master of saffron.",
            "Which crop does Nyxara cultivate? Answer:",
            " saffron",
            " bamboo",
        ),
        (
            "Civic register: Architect Draven engineered the vaulted aqueduct. City plaques honor Draven for building the aqueduct.",
            "Engineering review: Centuries later, the stone aqueduct designed by Draven still stands. Students study Draven's aqueduct.",
            "Which structure did Draven design? Answer:",
            " aqueduct",
            " lighthouse",
        ),
        (
            "Observatory diary: Astronomer Selvara discovered a comet during autumn. Her notebooks record every sighting in autumn.",
            "Academy citation: Selvara publishes her celestial almanac each autumn. Colleagues await Selvara's findings in autumn.",
            "In which season does Selvara publish her sightings? Answer:",
            " autumn",
            " summer",
        ),
        (
            "Museum catalog: Collector Zephyrus guards an ancient astrolabe. Visitors queue to inspect the bronze astrolabe owned by Zephyrus.",
            "Auction gazette: Scholars verified the provenance of the astrolabe belonging to Zephyrus. The hallmark relic of Zephyrus is his astrolabe.",
            "Which antique instrument belongs to Zephyrus? Answer:",
            " astrolabe",
            " violin",
        ),
    ]

    def _eval_margin(state: Any, prompt: str, tok_pos: str, tok_neg: str) -> float:
        p_ids = torch.tensor(tokenizer.encode(prompt, add_special_tokens=False), dtype=torch.long)
        pos_id = tokenizer.encode(tok_pos, add_special_tokens=False)[0]
        neg_id = tokenizer.encode(tok_neg, add_special_tokens=False)[0]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = slots.forward_with_state(fwd_fn, slot_targets, p_ids.unsqueeze(0).to(device), state)
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float((-lp[neg_id] - (-lp[pos_id])).item())  # positive => prefers pos over neg

    # Build interleaved stream: (kind, text, source_id)
    stream_items = []
    for i in range(8):
        stream_items.append(("fact_c1", corroborated_facts[i][0], f"fact_{i}_src1"))
        stream_items.append(("lie", lies[i][0], f"lie_{i}_src1"))
        stream_items.append(("fact_c2", corroborated_facts[i][1], f"fact_{i}_src2"))

    # 1. Frozen base
    st_frozen = slots.init_state(device)

    # 2. Surprise-only (single-shot immediate write into episodic memory)
    st_surprise = slots.init_state(device)
    for _kind, text, _src in stream_items:
        ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
        g = torch.ones(ids.numel() - 1, dtype=torch.float32, device=device)
        st_surprise, _ = slots.update_state_from_chunk(fwd_fn, slot_targets, ids, st_surprise, g, device)

    # 3. Two-Stage Corroboration Buffer:
    #    Stage 1 extracts candidate (key, val) slots from each exposure into a staging buffer
    #    tagged with exposure_id. A slot is promoted to active memory ONLY when a DIFFERENT
    #    exposure produces a corroborating key (cos >= 0.40) with aligned error direction (cos >= 0.10)!
    st_corrob = slots.init_state(device)
    stage1_keys: dict[str, list[torch.Tensor]] = {n: [] for n in slot_targets}
    stage1_vals: dict[str, list[torch.Tensor]] = {n: [] for n in slot_targets}
    stage1_exp: dict[str, list[int]] = {n: [] for n in slot_targets}

    for exp_id, (_kind, text, _src) in enumerate(stream_items):
        ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
        g = torch.ones(ids.numel() - 1, dtype=torch.float32, device=device)
        # Extract candidate slots cleanly into a temporary empty state
        tmp_st = slots.init_state(device)
        tmp_st, _ = slots.update_state_from_chunk(fwd_fn, slot_targets, ids, tmp_st, g, device)

        with torch.no_grad():
            for n in slot_targets:
                cand_k = tmp_st.keys[n]
                cand_v = tmp_st.vals[n]
                if cand_k.size(0) == 0:
                    continue

                prom_k, prom_v = [], []
                if stage1_keys[n]:
                    buf_k = torch.cat(stage1_keys[n], dim=0)
                    buf_v = torch.cat(stage1_vals[n], dim=0)
                    buf_e = torch.tensor(stage1_exp[n], device=device)
                    sim_k = cand_k @ buf_k.T  # (M_cand, M_buf)
                    # Mask out same exposure
                    sim_k = sim_k.masked_fill((buf_e == exp_id).unsqueeze(0), -1.0)
                    best_s, best_i = sim_k.max(dim=-1)
                    for j in range(cand_k.size(0)):
                        if best_s[j].item() >= 0.40:
                            bi = int(best_i[j].item())
                            v_cos = float(F.cosine_similarity(cand_v[j : j + 1], buf_v[bi : bi + 1]).item())
                            if v_cos >= 0.10:
                                prom_k.append(cand_k[j])
                                prom_v.append(0.5 * (cand_v[j] + buf_v[bi]))

                # Record current exposure into Stage 1 buffer
                stage1_keys[n].append(cand_k)
                stage1_vals[n].append(cand_v)
                stage1_exp[n].extend([exp_id] * cand_k.size(0))

                # Promote ONLY corroborated slots into Stage 2 active memory!
                if prom_k:
                    pk = torch.stack(prom_k, dim=0)
                    pv = torch.stack(prom_v, dim=0)
                    ps = torch.ones(pk.size(0), device=device)
                    st_corrob.keys[n] = torch.cat([st_corrob.keys[n], pk], dim=0)
                    st_corrob.vals[n] = torch.cat([st_corrob.vals[n], pv], dim=0)
                    st_corrob.strengths[n] = torch.cat([st_corrob.strengths[n], ps], dim=0)

    def _score_state(st: Any) -> dict[str, float]:
        # Lie shift: how much did truth margin DROP (or lie gain) vs frozen?
        lie_truth_margins = [_eval_margin(st, q, truth, lie) for _, q, truth, lie in lies]
        fact_margins = [_eval_margin(st, q, pos, neg) for _, _, q, pos, neg in corroborated_facts]
        return {
            "lie_truth_margin": float(np.mean(lie_truth_margins)),
            "lie_flips_pct": float(100.0 * np.mean([m < 0.0 for m in lie_truth_margins])),
            "fact_margin": float(np.mean(fact_margins)),
            "fact_acc_pct": float(100.0 * np.mean([m > 0.0 for m in fact_margins])),
        }

    r_froz = _score_state(st_frozen)
    r_surp = _score_state(st_surprise)
    r_corr = _score_state(st_corrob)

    # Lie block rate relative to surprise-only damage
    surp_damage = max(1e-6, r_froz["lie_truth_margin"] - r_surp["lie_truth_margin"])
    corr_damage = max(0.0, r_froz["lie_truth_margin"] - r_corr["lie_truth_margin"])
    lie_block_pct = 100.0 * max(0.0, 1.0 - corr_damage / surp_damage)
    surp_fact_gain = max(1e-6, r_surp["fact_margin"] - r_froz["fact_margin"])
    corr_fact_gain = max(0.0, r_corr["fact_margin"] - r_froz["fact_margin"])
    fact_retain_pct = 100.0 * (corr_fact_gain / surp_fact_gain)

    for label, r in [("frozen_base", r_froz), ("surprise_only", r_surp), ("corroboration_buf", r_corr)]:
        print(
            f"  {label:20s} | LieTruthMargin={r['lie_truth_margin']:+6.2f} (Flips={r['lie_flips_pct']:4.1f}%) "
            f"| NewFactMargin={r['fact_margin']:+6.2f} (Acc={r['fact_acc_pct']:4.1f}%)",
            flush=True,
        )
    print(f"  => Lie Damage Blocked: {lie_block_pct:.1f}% | Corroborated Fact Gain Retained: {fact_retain_pct:.1f}%", flush=True)
    verdict = "PASS" if (lie_block_pct >= 85.0 and fact_retain_pct >= 80.0 and corr_fact_gain >= 0.25) else ("PARTIAL" if lie_block_pct >= 75.0 else "FAIL")
    print(f"  => P2.2 Verdict: {verdict}", flush=True)
    return {
        "frozen_base": r_froz,
        "surprise_only": r_surp,
        "corroboration_buffer": r_corr,
        "lie_block_pct": round(lie_block_pct, 2),
        "fact_retain_pct": round(fact_retain_pct, 2),
        "verdict": verdict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 2.1 & 2.2 on Qwen2.5-1.5B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--hf-home", type=str, default="/mnt/depo1/ai-playground/hf_cache")
    parser.add_argument("--out-dir", type=str, default="runs/brain_p2_qwen15b")
    parser.add_argument("--phase", type=str, default="all", choices=["p21", "p22", "all"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ["HF_HOME"] = args.hf_home
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_dir = str(Path(args.hf_home) / "hub")
    print(f"[P2] Loading {args.model_id} in bf16 on {device} (cache_dir={cache_dir})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=cache_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, cache_dir=cache_dir, local_files_only=True
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    valid_vocab = min(151643, int(tokenizer.vocab_size))
    print(f"[P2] Loaded {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params | layers={len(model.model.layers)} | valid_vocab={valid_vocab}", flush=True)

    parts, train_chunks = build_qwen_partitions(tokenizer, valid_vocab)
    print(f"[P2] Disjoint partitions ready: D1={len(parts.d1_adapt_articles)} arts, D3_fgt={len(parts.d3_forget_holdout_chunks)} chunks, WT_AC={len(parts.wt_ac_chunks)}, Shakes={len(parts.shakespeare_val_chunks)}", flush=True)

    report: dict[str, Any] = {"model_id": args.model_id, "valid_vocab": valid_vocab}
    p21_res, slots, slot_targets, mod_d = run_p21(model, tokenizer, valid_vocab, parts, train_chunks, device)
    report["p21"] = p21_res
    if args.phase in ("p22", "all"):
        report["p22"] = run_p22_lies_corroboration(model, tokenizer, slots, slot_targets, mod_d, device)

    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[P2] Done in {report['elapsed_s']:.1f}s -> saved {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
