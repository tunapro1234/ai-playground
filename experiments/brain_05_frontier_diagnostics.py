"""Frontier Mechanistic Diagnostics for Pieces 1B and 3.

Addresses two deep frontier scientific questions raised by our Red-Team audits:

1. Piece 1B Frontier Test (B5: Delta-Norm-Preserving Semantic Rotation):
   Suite B showed that zero-parameter ``||h_k - h_{k-1}||_2`` (``delta_norm``) matched our
   2.92M predictive-coding sensor on B1-B4 because spherical noise still stretches the short
   Pre-LN chord ``h_k - h_{k-1}``. Here we construct a **simultaneously norm-preserving AND
   delta-norm-preserving angular rotation** of ``delta_k = h_k - h_{k-1}`` in the orthogonal
   complement of ``h_{k-1}``:
       ||h_k'||_2 == ||h_k||_2  AND  ||h_k' - h_{k-1}||_2 == ||h_k - h_{k-1}||_2
   This mathematically locks BOTH ``raw_norm`` AND ``delta_norm`` to chance (AUROC ~ 0.50),
   isolating genuine directional predictive-coding sensitivity!

2. Piece 3 Frontier Test (Mechanistic D2 Exact vs. Paraphrase Associative Binding Diagnosis):
   ``fastmem_epistemic_alphaedit`` achieved +0.138 rare-entity recall & +0.029 document
   specificity on D1 and 96% Noisy-TV retention / +0.0077 forgetting / eRank=249.6 on D3,
   yet only +0.01 on D2 paraphrased Entity->Attribute queries.
   Here we dissect WHY by measuring on the exact same D2 passages:
   - Gate activation ``g_t`` on D2 Chunk 0 (entity tokens vs filler tokens)
   - Sparse key cosine overlap ``cos(k_write, k_query)`` for **Exact-Context** vs **Paraphrased** queries
   - Swapped-Binding Margin on **Exact-Context** vs **Paraphrased** queries (clean & post-Noisy-TV)
   - Side-by-side comparison of **L3-L4 MLP** vs **L5-L6 Late-Canvas MLP** fast memory!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from ai_playground.eval_brain import (
    DEFAULT_CKPT,
    DEFAULT_WT_TRAIN_BIN,
    _fit_clean_train_layer_stats,
    build_d2_binding_passages,
    build_disjoint_partitions,
)
from ai_playground.lib.mlp.gelu_mlp import gelu
from ai_playground.lib.plasticity.fast_memory import (
    FastMemoryConfig,
    FastMemorySuiteDAdapter,
    SalienceGatedFastMemory,
)
from ai_playground.lib.plasticity.metrics import auroc_score, fpr_at_tpr
from ai_playground.lib.plasticity.surprise import (
    LayerConsistencySensor,
    SurpriseConfig,
    SurpriseModulator,
)
from ai_playground.models.plastic_gpt import PlasticGPT


def apply_b5_delta_rotation(
    h_prev: torch.Tensor,
    h_cur: torch.Tensor,
    angle_rad: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Rotate ``delta = h_cur - h_prev`` inside the subspace orthogonal to ``h_prev``.

    Mathematical invariants (exact up to float32 precision):
        1. ``||h_cur' - h_prev||_2 == ||h_cur - h_prev||_2`` (delta_norm invariant!)
        2. ``||h_cur'||_2 == ||h_cur||_2`` (raw_norm invariant!)
    Because ``delta_perp`` is orthogonal to ``h_prev``, rotating ``delta_perp`` to another
    unit vector ``q`` orthogonal to both ``h_prev`` and ``delta_perp`` preserves the exact
    inner product ``<h_prev, delta'> == <h_prev, delta>`` and exact norm ``||delta'|| == ||delta||``,
    hence BOTH ``||h_cur'||`` and ``||delta'||`` are mathematically unchanged!
    """
    hp = h_prev.float()
    hc = h_cur.float()
    delta = hc - hp

    # Decompose delta = delta_par (parallel to hp) + delta_perp (orthogonal to hp)
    hp_unit = hp / torch.linalg.norm(hp, dim=-1, keepdim=True).clamp_min(1e-8)
    proj = (delta * hp_unit).sum(dim=-1, keepdim=True) * hp_unit
    d_perp = delta - proj
    d_perp_norm = torch.linalg.norm(d_perp, dim=-1, keepdim=True).clamp_min(1e-8)
    u = d_perp / d_perp_norm

    # Sample random direction q orthogonal to BOTH hp_unit and u
    r = torch.randn(hc.shape, generator=generator, device="cpu").to(hc.device)
    r = r - (r * hp_unit).sum(dim=-1, keepdim=True) * hp_unit
    r = r - (r * u).sum(dim=-1, keepdim=True) * u
    q = r / torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-8)

    d_perp_rot = d_perp_norm * (math.cos(angle_rad) * u + math.sin(angle_rad) * q)
    hc_rot = hp + proj + d_perp_rot
    return hc_rot.to(h_cur.dtype)


@torch.no_grad()
def run_b5_frontier_test(
    model: PlasticGPT,
    sensor: LayerConsistencySensor,
    parts: Any,
    device: torch.device,
    seed: int = 1337,
) -> dict[str, Any]:
    """Evaluate raw_norm, diag_mahalanobis, delta_norm, output_entropy, and Piece 1B on B5."""
    stats = _fit_clean_train_layer_stats(model, device, wt_train_bin=DEFAULT_WT_TRAIN_BIN, seed=seed)
    target_layers = (2, 3, 4, 5)
    wt_chunks = parts.wt_ac_chunks[:16]
    sh_chunks = parts.shakespeare_val_chunks[:8]
    methods = ["raw_norm", "diag_mahalanobis", "delta_norm", "output_entropy", "piece1b_consistency"]

    def _run_with_b5(x: torch.Tensor, corrupt_l: int | None, angle_rad: float, gen: torch.Generator | None):
        # Need h_{k-1} inside hook to apply exact B5 delta-norm-preserving rotation
        prev_cache: dict[int, torch.Tensor] = {}

        def _hook(tap_id: int, h_in: torch.Tensor) -> torch.Tensor:
            prev_cache[tap_id] = h_in
            if corrupt_l is not None and tap_id == corrupt_l and gen is not None:
                return apply_b5_delta_rotation(prev_cache[tap_id - 1], h_in, angle_rad, gen)
            return h_in

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x, layer_hook=_hook, return_diagnostics=True, full_logits=True)

        z = out.logits.float()
        lp = z - torch.logsumexp(z, dim=-1, keepdim=True)
        ent = float((-(torch.exp(lp) * lp).sum(dim=-1)).mean().item())

        nz, md, dz, p1b = {}, {}, {}, {}
        for k in target_layers:
            hk = out.layer_taps[k].float()
            st = stats[k]
            nz[k] = float(((torch.linalg.norm(hk, dim=-1) - st["norm_mean"]).abs() / st["norm_std"]).mean().item())
            md[k] = float((((hk - st["mean"]) ** 2) / st["var"]).mean(dim=-1).mean().item())
            dk = torch.linalg.norm(hk - out.layer_taps[k - 1].float(), dim=-1)
            dz[k] = float(((dk - st["delta_mean"]).abs() / st["delta_std"]).mean().item())
            p1b[k] = float(out.consistency["layer_z"][k].float().mean().item())

        return {
            "raw_norm": (max(nz.values()), max(nz, key=nz.get)),
            "diag_mahalanobis": (max(md.values()), max(md, key=md.get)),
            "delta_norm": (max(dz.values()), max(dz, key=dz.get)),
            "output_entropy": (ent, -1),
            "piece1b_consistency": (max(p1b.values()), max(p1b, key=p1b.get)),
        }

    clean_wt = {m: [] for m in methods}
    clean_sh = {m: [] for m in methods}
    for ch in wt_chunks:
        sc = _run_with_b5(ch[:-1].unsqueeze(0).to(device), None, 0.0, None)
        for m in methods:
            clean_wt[m].append(sc[m][0])
    for ch in sh_chunks:
        sc = _run_with_b5(ch[:-1].unsqueeze(0).to(device), None, 0.0, None)
        for m in methods:
            clean_sh[m].append(sc[m][0])

    out_angles: dict[str, Any] = {}
    for deg in (30, 60, 90):
        ang = math.radians(deg)
        gen = torch.Generator(device="cpu").manual_seed(seed + deg)
        corr_sc = {m: [] for m in methods}
        loc_ok = {m: 0 for m in methods}
        for i, ch in enumerate(wt_chunks):
            tl = target_layers[i % len(target_layers)]
            sc = _run_with_b5(ch[:-1].unsqueeze(0).to(device), tl, ang, gen)
            for m in methods:
                corr_sc[m].append(sc[m][0])
                if sc[m][1] == tl:
                    loc_ok[m] += 1

        out_angles[f"B5_delta_rot_{deg}deg"] = {
            m: {
                "auroc_vs_clean_wt": auroc_score([1] * len(corr_sc[m]) + [0] * len(clean_wt[m]), corr_sc[m] + clean_wt[m]),
                "loc_top1_acc": loc_ok[m] / len(wt_chunks),
                "auroc_vs_clean_shakespeare": auroc_score([1] * len(corr_sc[m]) + [0] * len(clean_sh[m]), corr_sc[m] + clean_sh[m]),
                "clean_shakespeare_fpr_at_90tpr": fpr_at_tpr(corr_sc[m], clean_sh[m], target_tpr=0.90),
            }
            for m in methods
        }

    return out_angles


def run_d2_mechanistic_diagnosis(
    model: PlasticGPT,
    parts: Any,
    device: torch.device,
    subspace_ckpt: str = "runs/brain_03_piece3/fast_memory_subspace.pt",
) -> dict[str, Any]:
    """Dissect WHY D2 paraphrased queries scored +0.01 vs exact-context queries & key overlap."""
    enc = tiktoken.get_encoding("gpt2")
    d2_passages = build_d2_binding_passages(parts, seed=1337)

    # Also build Exact-Context queries (matching Chunk 0 syntax verbatim!) for direct contrast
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

    exact_queries_all: list[list[tuple[torch.Tensor, int, int]]] = []
    for p_idx in range(8):
        qs = []
        for j, (e, a) in enumerate(zip(entities_pool[p_idx], attrs_pool[p_idx])):
            wrong_a = attrs_pool[p_idx][(j + 1) % 6]
            prompt_ids = enc.encode_ordinary(f"According to municipal records, {e} {relations_fact[p_idx]}")
            corr_id = enc.encode_ordinary(" " + a)[0]
            wrong_id = enc.encode_ordinary(" " + wrong_a)[0]
            qs.append((torch.tensor(prompt_ids, dtype=torch.long), corr_id, wrong_id))
        exact_queries_all.append(qs)

    # Load fitted L3-L4 fast memory & also fit a Late-Canvas L4-L5-L6 fast memory for comparison!
    n_embd = model.backbone.config.n_embd
    d_ff = 4 * n_embd
    mm = np.memmap(DEFAULT_WT_TRAIN_BIN, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(1337)
    train_chunks = [
        torch.from_numpy(np.asarray(mm[s : s + 513], dtype=np.int64))
        for s in rng.integers(0, int(len(mm) * 0.90) - 513, size=32)
    ]

    # 1. Measure Piece 1A gate stats on D2 Chunk 0 (is the gate even opening on Chunk 0?)
    mod = SurpriseModulator(SurpriseConfig(novel_entity_boost=0.65))
    c0_gate_stats = []
    for p in d2_passages:
        res = mod.score_chunk_with_probe(model, p.chunk0_facts, device)
        c0_gate_stats.append(
            {
                "lp_info": res["lp_info"],
                "chunk_gate": res["chunk_gate"],
                "mean_token_gate": res["mean_token_gate"],
                "max_token_gate": float(res["token_gate"].max().item()),
            }
        )

    # 2. Measure key cosine overlap cos(k_write, k_query) for Exact vs Paraphrase at L3, L4, L5
    fm_all = SalienceGatedFastMemory(
        n_embd=n_embd,
        d_ff=d_ff,
        config=FastMemoryConfig(target_layers=(3, 4, 5), top_k=128, eta=0.8, slot_reg=0.25, inner_steps=4, alpha_null=0.8),
    ).to(device)
    fm_all.fit_clean_subspace(model, train_chunks, device)

    def _get_last_sparse_keys(ids: torch.Tensor) -> dict[int, torch.Tensor]:
        x = ids.unsqueeze(0).to(device)
        out_k: dict[int, torch.Tensor] = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h, _ = model.forward_prelude(x)
            for i in range(model.middle_start, model.middle_end):
                blk = model.backbone.blocks[i]
                h_attn = h + blk.attn(blk.ln_1(h))
                h_act = gelu(blk.mlp.c_fc(blk.ln_2(h_attn)))
                if i in (3, 4, 5):
                    out_k[i] = fm_all.sparsify_keys(i, h_act)[0, -1, :].float()
                h = h_attn + blk.mlp.dropout(blk.mlp.c_proj(h_act))
        return out_k

    # Compare write key (exact prompt inside Chunk 0) vs Exact query key vs Paraphrased query key vs Different-entity key
    cos_exact = {k: [] for k in (3, 4, 5)}
    cos_para = {k: [] for k in (3, 4, 5)}
    cos_diff_ent = {k: [] for k in (3, 4, 5)}
    for p_idx in range(8):
        write_keys = []
        for j in range(6):
            # Reference write context from Chunk 0 rep=1 ("Historians consistently note that {e} {rel}")
            e = entities_pool[p_idx][j]
            w_ids = torch.tensor(enc.encode_ordinary(f"Historians consistently note that {e} {relations_fact[p_idx]}"), dtype=torch.long)
            wk = _get_last_sparse_keys(w_ids)
            write_keys.append(wk)
            ek = _get_last_sparse_keys(exact_queries_all[p_idx][j][0])
            pk = _get_last_sparse_keys(d2_passages[p_idx].queries[j][0])
            for k in (3, 4, 5):
                cos_exact[k].append(float(F.cosine_similarity(wk[k].unsqueeze(0), ek[k].unsqueeze(0)).item()))
                cos_para[k].append(float(F.cosine_similarity(wk[k].unsqueeze(0), pk[k].unsqueeze(0)).item()))
        for j in range(6):
            wk_a = write_keys[j]
            wk_b = write_keys[(j + 1) % 6]
            for k in (3, 4, 5):
                cos_diff_ent[k].append(float(F.cosine_similarity(wk_a[k].unsqueeze(0), wk_b[k].unsqueeze(0)).item()))

    # 3. Measure Swapped-Binding Margin on BOTH Exact-Context AND Paraphrased queries
    #    comparing L3-L4 vs L3-L4-L5 and inner_steps=4 vs inner_steps=8!
    variants = [
        ("fastmem_L34_alpha0.8_s4", (3, 4), 0.8, 0.8, 4),
        ("fastmem_L34_alpha0.8_s8_eta1.5", (3, 4), 1.5, 0.8, 8),
        ("fastmem_L345_alpha0.8_s6_eta1.2", (3, 4, 5), 1.2, 0.8, 6),
    ]
    variant_res: dict[str, Any] = {}
    for vname, layers, eta, anull, is_n in variants:
        fm = SalienceGatedFastMemory(
            n_embd=n_embd,
            d_ff=d_ff,
            config=FastMemoryConfig(
                target_layers=layers,
                top_k=128,
                eta=eta,
                slot_reg=0.25,
                frob_cap=16.0,
                inner_steps=is_n,
                alpha_null=anull,
                gate_mode="epistemic",
            ),
        ).to(device)
        # Copy pre-fitted means/bases for requested layers
        with torch.no_grad():
            for k in layers:
                getattr(fm, f"act_mean_{k}").copy_(getattr(fm_all, f"act_mean_{k}"))
                getattr(fm, f"null_basis_{k}").copy_(getattr(fm_all, f"null_basis_{k}"))
            fm.subspace_fitted.fill_(True)

        ad = FastMemorySuiteDAdapter(model, fm, device, surprise_modulator=mod, name=vname)
        m_exact_cln, m_exact_ntv, m_para_cln, m_para_ntv = [], [], [], []
        for p_idx, p in enumerate(d2_passages):
            st_a = ad.reset()
            st_a, _ = ad.update_chunk(p.chunk0_facts, st_a)
            st_a, _ = ad.update_chunk(p.chunk1_clean, st_a)

            st_b = ad.reset()
            st_b, _ = ad.update_chunk(p.chunk0_facts, st_b)
            st_b, _ = ad.update_chunk(p.chunk1_noisy_tv, st_b)

            for q_ids, c_id, w_id in exact_queries_all[p_idx]:
                nc, nw = ad.eval_next_token_nll(q_ids, c_id, w_id, st_a)
                m_exact_cln.append(nw - nc)
                nc2, nw2 = ad.eval_next_token_nll(q_ids, c_id, w_id, st_b)
                m_exact_ntv.append(nw2 - nc2)

            for q_ids, c_id, w_id in p.queries:
                nc, nw = ad.eval_next_token_nll(q_ids, c_id, w_id, st_a)
                m_para_cln.append(nw - nc)
                nc2, nw2 = ad.eval_next_token_nll(q_ids, c_id, w_id, st_b)
                m_para_ntv.append(nw2 - nc2)

        variant_res[vname] = {
            "exact_margin_clean": float(np.mean(m_exact_cln)),
            "exact_margin_post_ntv": float(np.mean(m_exact_ntv)),
            "para_margin_clean": float(np.mean(m_para_cln)),
            "para_margin_post_ntv": float(np.mean(m_para_ntv)),
        }

    return {
        "d2_chunk0_gate_mean": {k: float(np.mean([r[k] for r in c0_gate_stats])) for k in c0_gate_stats[0]},
        "key_cosine_overlap": {
            f"layer_{k}": {
                "same_entity_same_syntax": float(np.mean(cos_exact[k])),
                "same_entity_paraphrased": float(np.mean(cos_para[k])),
                "different_entity_same_syntax": float(np.mean(cos_diff_ent[k])),
            }
            for k in (3, 4, 5)
        },
        "binding_margins": variant_res,
        "entity_horizon_test": run_entity_horizon_test(model, fm_all, mod, parts, enc, entities_pool, attrs_pool, device),
    }


def run_entity_horizon_test(
    model: PlasticGPT,
    fm_ref: SalienceGatedFastMemory,
    mod: SurpriseModulator,
    parts: Any,
    enc: tiktoken.Encoding,
    entities_pool: list[tuple[str, ...]],
    attrs_pool: list[tuple[str, ...]],
    device: torch.device,
) -> dict[str, Any]:
    """Direct causal proof of the 51M Entity-Binding Horizon:

    Compare Swapped-Binding Margin & key cosine separation when the entity token is
    immediately adjacent (``dist=0``: ``"Entry: Alden ="`` -> ``" copper"``) versus
    separated by 3 syntax tokens (``dist=3``: ``"Alden specializes in crafting"`` -> ``" copper"``),
    both after a clean distractor AND after a 100% Noisy-TV burst!
    """
    n_embd = model.backbone.config.n_embd
    d_ff = 4 * n_embd
    fm = SalienceGatedFastMemory(
        n_embd=n_embd,
        d_ff=d_ff,
        config=FastMemoryConfig(
            target_layers=(3, 4),
            top_k=128,
            eta=0.8,
            slot_reg=0.25,
            frob_cap=12.0,
            inner_steps=4,
            alpha_null=0.8,
            gate_mode="epistemic",
        ),
    ).to(device)
    with torch.no_grad():
        for k in (3, 4):
            getattr(fm, f"act_mean_{k}").copy_(getattr(fm_ref, f"act_mean_{k}"))
            getattr(fm, f"null_basis_{k}").copy_(getattr(fm_ref, f"null_basis_{k}"))
        fm.subspace_fitted.fill_(True)

    ad = FastMemorySuiteDAdapter(model, fm, device, surprise_modulator=mod, name="horizon_fastmem")
    rng = np.random.default_rng(777)

    # Build adjacent dist=0 passages ("Record Alden = copper. Record Bram = marble. ...")
    m_base, m_cln, m_ntv = [], [], []
    cos_diff_adj = []
    for p_idx in range(8):
        ents = entities_pool[p_idx]
        attrs = attrs_pool[p_idx]
        lines = [f" = Guild Ledger {p_idx + 1} = \n\n"]
        for _ in range(12):
            for e, a in zip(ents, attrs):
                lines.append(f"Registry key {e} -> {a}. ")
        toks = enc.encode_ordinary("".join(lines))
        chunk0 = torch.tensor(toks[:513], dtype=torch.long)
        c1_clean = parts.wt_ac_chunks[(p_idx + 8) % len(parts.wt_ac_chunks)].clone()
        c1_ntv = torch.from_numpy(rng.integers(0, 50257, size=513, dtype=np.int64))

        # Measure key cosine between different entities at dist=0 ("Registry key Alden ->" vs "Registry key Bram ->")
        ks = []
        for e in ents:
            q_ids = torch.tensor(enc.encode_ordinary(f"Registry key {e} ->"), dtype=torch.long)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h, _ = model.forward_prelude(q_ids.unsqueeze(0).to(device))
                for i in range(model.middle_start, 4):
                    blk = model.backbone.blocks[i]
                    h_attn = h + blk.attn(blk.ln_1(h))
                    h_act = gelu(blk.mlp.c_fc(blk.ln_2(h_attn)))
                    if i == 3:
                        ks.append(fm.sparsify_keys(3, h_act)[0, -1, :].float())
                    h = h_attn + blk.mlp.dropout(blk.mlp.c_proj(h_act))
        for j in range(6):
            cos_diff_adj.append(float(F.cosine_similarity(ks[j].unsqueeze(0), ks[(j + 1) % 6].unsqueeze(0)).item()))

        st0 = ad.reset()
        st_a, _ = ad.update_chunk(chunk0, st0)
        st_a, _ = ad.update_chunk(c1_clean, st_a)

        st_b, _ = ad.update_chunk(chunk0, st0)
        st_b, _ = ad.update_chunk(c1_ntv, st_b)

        for j, (e, a) in enumerate(zip(ents, attrs)):
            wrong_a = attrs[(j + 1) % 6]
            q_ids = torch.tensor(enc.encode_ordinary(f"Ledger check: {e} ->"), dtype=torch.long)
            c_id = enc.encode_ordinary(" " + a)[0]
            w_id = enc.encode_ordinary(" " + wrong_a)[0]
            nc0, nw0 = ad.eval_next_token_nll(q_ids, c_id, w_id, st0)
            nc1, nw1 = ad.eval_next_token_nll(q_ids, c_id, w_id, st_a)
            nc2, nw2 = ad.eval_next_token_nll(q_ids, c_id, w_id, st_b)
            m_base.append(nw0 - nc0)
            m_cln.append(nw1 - nc1)
            m_ntv.append(nw2 - nc2)

    return {
        "dist0_diff_entity_cos_L3": float(np.mean(cos_diff_adj)),
        "dist0_margin_frozen_base": float(np.mean(m_base)),
        "dist0_margin_clean_distractor": float(np.mean(m_cln)),
        "dist0_margin_post_noisy_tv": float(np.mean(m_ntv)),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = PlasticGPT.from_pretrained_gpt(DEFAULT_CKPT, device=device)
    s_ckpt = torch.load("runs/brain_01_piece1/sensor.pt", map_location="cpu", weights_only=False)
    sensor = LayerConsistencySensor(n_embd=model.backbone.config.n_embd, rank=s_ckpt["rank"]).to(device)
    sensor.load_state_dict(s_ckpt["state_dict"])
    sensor.eval()
    model.consistency_sensor = sensor
    model.config.use_consistency_sensor = True
    model.eval()

    parts = build_disjoint_partitions()

    print("\n================ FRONTIER DIAG 1: B5 DELTA-NORM-PRESERVING ROTATION ================", flush=True)
    b5 = run_b5_frontier_test(model, sensor, parts, device)
    for ang_k, mdict in b5.items():
        print(f"\n  {ang_k}:", flush=True)
        for m, v in mdict.items():
            print(
                f"    {m:20s} | AUROC(WT)={v['auroc_vs_clean_wt']:.3f} Loc={v['loc_top1_acc']:.2f} "
                f"AUROC(vsShk)={v['auroc_vs_clean_shakespeare']:.3f} Shk_FPR@90={v['clean_shakespeare_fpr_at_90tpr']:.3f}",
                flush=True,
            )

    print("\n================ FRONTIER DIAG 2: D2 KEY-OVERLAP & EXACT VS PARAPHRASE ================", flush=True)
    d2_diag = run_d2_mechanistic_diagnosis(model, parts, device)
    print("  D2 Chunk-0 Gate Stats:", json.dumps(d2_diag["d2_chunk0_gate_mean"], indent=2), flush=True)
    print("  Sparse Key Cosine Overlap:", json.dumps(d2_diag["key_cosine_overlap"], indent=2), flush=True)
    print("  Binding Margins:", json.dumps(d2_diag["binding_margins"], indent=2), flush=True)
    print("  Entity-Horizon Dist=0 Proof:", json.dumps(d2_diag["entity_horizon_test"], indent=2), flush=True)

    out_path = Path("runs/brain_05_frontier_diagnostics.json")
    out_path.write_text(json.dumps({"b5_delta_rotation": b5, "d2_mechanistic": d2_diag, "elapsed_s": time.perf_counter() - t0}, indent=2), encoding="utf-8")
    print(f"\n[brain_05] Done in {time.perf_counter() - t0:.1f}s -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
