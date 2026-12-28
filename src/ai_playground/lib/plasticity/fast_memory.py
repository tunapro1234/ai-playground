"""Piece 3: Salience-Gated In-Place Sparse Delta-Rule Fast-Weight Memory.

Grafts residual fast-weight matrices ``M_k in R^{d x d_ff}`` directly onto the middle
MLP down-projections (``blocks[k].mlp.c_proj`` for ``k in (3, 4)``), combining:
1. Pretrained Sparse SDR Keys (In-Place TTT + Cortical SDRs):
   Centers the existing 2048-d GELU activation against clean pretraining mean ``mu_a``
   (defeating anisotropy cone saturation), keeps only the Top-K (default K=128, 6.25%)
   most active units, and L2-normalizes to unit sparse key ``k_hat``.
2. Local Three-Factor Top-Down Error Signal:
   Computes ``e_{k,t} = -d(sum_t g_t * nll_t) / d(delta_h_{k,t})`` through ONLY frozen
   downstream layers (zero frozen weight gradients), preventing noisy tokens later in a
   chunk from leaking backward error into clean earlier tokens.
3. MIRAS-Yaad Vector Huber Clipping + Noise-Safe Normalizer ``Z_c = max(sum g_t, C_min)``.
4. Gate-Coupled Event-Driven Decay & Gated Momentum:
   ``lambda_c = 1 - (1 - lambda_min) * g_bar`` so zero-salience Noisy-TV bursts cause
   ZERO silent erasure of stored episodic memories.
5. Optional AlphaEdit Null-Space Projection (``alpha_null in [0, 1]``):
   Projects write keys orthogonally to the top-m principal subspace ``U_{k,m}`` of clean
   WikiText-103 sparse keys to minimize catastrophic forgetting.
6. Online SVD Effective-Rank & Top-1 Singular Energy Telemetry (Silent Rank Collapse alarm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.mlp.gelu_mlp import gelu
from ai_playground.lib.plasticity.metrics import effective_rank_matrix, pure_ce_and_z
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator
from ai_playground.models.plastic_gpt import PlasticGPT


@dataclass
class FastMemoryConfig:
    """Configuration for Piece 3 in-place sparse Delta-Rule fast memory."""

    target_layers: tuple[int, ...] = (3, 4)
    top_k: int = 128  # 128 / 2048 = 6.25% sparse SDR keys
    eta: float = 0.8  # fast-weight write step size
    beta_erase: float = 0.05  # delta-rule selective erasure strength
    lambda_min: float = 0.96  # event-driven decay floor when g_bar == 1
    momentum: float = 0.65  # Titans-style surprise momentum
    huber_delta: float = 1.5  # MIRAS-Yaad vector Huber error clip norm
    c_min: float = 8.0  # noise-safe normalizer floor
    frob_cap: float = 8.0  # Frobenius homeostasis cap per matrix
    inner_steps: int = 2  # causal delta-rule write passes per chunk (strictly post-eval)
    alpha_null: float = 0.0  # AlphaEdit null-space projection strength in [0, 1]
    null_rank: int = 256  # number of protected WikiText principal key directions
    gate_mode: str = "epistemic"  # "ungated", "raw_nll", "random", "epistemic"
    seed: int = 1337


@dataclass
class FastMemoryState:
    """Mutable per-stream fast-weight memory state (float32, zero-initialized)."""

    M: dict[int, torch.Tensor] = field(default_factory=dict)
    S: dict[int, torch.Tensor] = field(default_factory=dict)
    step: int = 0

    def clone(self) -> "FastMemoryState":
        return FastMemoryState(
            M={k: v.clone() for k, v in self.M.items()},
            S={k: v.clone() for k, v in self.S.items()},
            step=self.step,
        )


class SalienceGatedFastMemory(nn.Module):
    """GPU-matmul-native sparse Delta-Rule fast-weight memory grafted onto middle MLPs."""

    def __init__(
        self,
        n_embd: int,
        d_ff: int,
        config: FastMemoryConfig | None = None,
    ) -> None:
        super().__init__()
        self.n_embd = n_embd
        self.d_ff = d_ff
        self.config = config or FastMemoryConfig()
        self.target_layers = tuple(self.config.target_layers)

        # Clean pretraining activation means for anisotropy-safe centering (default 0 until fitted)
        for k in self.target_layers:
            self.register_buffer(f"act_mean_{k}", torch.zeros(d_ff, dtype=torch.float32))
            self.register_buffer(
                f"null_basis_{k}",
                torch.zeros((d_ff, self.config.null_rank), dtype=torch.float32),
            )
        self.register_buffer("subspace_fitted", torch.tensor(False))

    def init_state(self, device: torch.device | str) -> FastMemoryState:
        """Create exact-zero fast-weight state (guarantees Step-0 identity with pretrained GPT)."""
        return FastMemoryState(
            M={k: torch.zeros((self.n_embd, self.d_ff), dtype=torch.float32, device=device) for k in self.target_layers},
            S={k: torch.zeros((self.n_embd, self.d_ff), dtype=torch.float32, device=device) for k in self.target_layers},
            step=0,
        )

    def sparsify_keys(self, layer_idx: int, h_act: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Center GELU hidden activations and extract L2-normalized Top-K sparse SDR keys."""
        x = h_act.float()
        mean_vec = getattr(self, f"act_mean_{layer_idx}").to(x.device)
        xc = x - mean_vec

        k_num = min(self.config.top_k, xc.size(-1))
        # Select top-K largest positive deviations (cortical sparse winners)
        vals, indices = torch.topk(xc, k=k_num, dim=-1)
        vals = F.relu(vals)
        sparse = torch.zeros_like(xc)
        sparse.scatter_(-1, indices, vals)
        norms = torch.linalg.norm(sparse, dim=-1, keepdim=True).clamp_min(eps)
        return sparse / norms

    def project_write_keys(self, layer_idx: int, k_hat: torch.Tensor) -> torch.Tensor:
        """Optionally project write keys orthogonally to protected WikiText principal subspace."""
        alpha = self.config.alpha_null
        if alpha <= 0.0 or not bool(self.subspace_fitted.item()):
            return k_hat
        u = getattr(self, f"null_basis_{layer_idx}").to(k_hat.device)  # (d_ff, m)
        # k_hat: (..., d_ff) -> proj = (k_hat @ u) @ u.T
        proj = (k_hat @ u) @ u.T
        return k_hat - alpha * proj

    def read_layer(
        self,
        layer_idx: int,
        h_act: torch.Tensor,
        mem_state: FastMemoryState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal fast-weight read: ``delta_h = M_k @ k_hat`` in float32."""
        k_hat = self.sparsify_keys(layer_idx, h_act)
        m_mat = mem_state.M[layer_idx]
        delta_h = F.linear(k_hat, m_mat)  # (..., n_embd)
        return delta_h, k_hat

    @torch.no_grad()
    def fit_clean_subspace(
        self,
        model: PlasticGPT,
        clean_chunks: list[torch.Tensor],
        device: torch.device,
    ) -> dict[str, float]:
        """Fit clean WikiText activation mean ``mu_a`` and AlphaEdit principal basis ``U_{k,m}``."""
        act_lists: dict[int, list[torch.Tensor]] = {k: [] for k in self.target_layers}

        # Pass 1: collect clean GELU activations to fit mean mu_a
        for ch in clean_chunks:
            x = ch[:-1].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h, _ = model.forward_prelude(x)
                for i in range(model.middle_start, model.middle_end):
                    blk = model.backbone.blocks[i]
                    h_attn = h + blk.attn(blk.ln_1(h))
                    h_act = gelu(blk.mlp.c_fc(blk.ln_2(h_attn)))
                    if i in act_lists:
                        # Strided subsample (every 4th token) to keep RAM small
                        act_lists[i].append(h_act[0, ::4, :].float().cpu())
                    h = h_attn + blk.mlp.dropout(blk.mlp.c_proj(h_act))

        stats: dict[str, float] = {}
        for k in self.target_layers:
            all_a = torch.cat(act_lists[k], dim=0)  # (N, d_ff)
            mean_k = all_a.mean(dim=0)
            getattr(self, f"act_mean_{k}").copy_(mean_k.to(device))

            # Compute sparse centered keys on the clean sample and extract top-m principal subspace
            k_sparse = self.sparsify_keys(k, all_a.to(device))  # (N, d_ff)
            gram = (k_sparse.T @ k_sparse) / float(k_sparse.size(0))
            gram = 0.5 * (gram + gram.T)
            eigvals, eigvecs = torch.linalg.eigh(gram.double())
            m = min(self.config.null_rank, eigvecs.size(1))
            top_u = eigvecs[:, -m:].float().to(device)
            getattr(self, f"null_basis_{k}").copy_(top_u)
            explained = float((eigvals[-m:].sum() / eigvals.clamp_min(0).sum().clamp_min(1e-8)).item())
            stats[f"layer_{k}_top{m}_var_explained"] = explained

        self.subspace_fitted.fill_(True)
        return stats

    def update_state_from_chunk(
        self,
        model: PlasticGPT,
        chunk: torch.Tensor,
        mem_state: FastMemoryState,
        token_gate: torch.Tensor,
    ) -> tuple[FastMemoryState, dict[str, float]]:
        """Perform strictly post-eval Delta-Rule fast-weight update on ``chunk``.

        Args:
            model: ``PlasticGPT`` with ``model.fast_memory = self``.
            chunk: Token tensor of shape ``(L+1,)``.
            mem_state: Prior fast-weight state ``(M^{(c-1)}, S^{(c-1)})``.
            token_gate: Per-token salience weights of shape ``(L,)`` in ``[0, 1]``.
        """
        cfg = self.config
        device = next(model.parameters()).device
        x = chunk[:-1].unsqueeze(0).to(device)
        y = chunk[1:].unsqueeze(0).to(device)
        g = token_gate.detach().float().to(device).reshape(-1)  # (T,)
        g_bar = float(g.mean().item())
        g_sum = float(g.sum().item())

        new_state = mem_state.clone()
        new_state.step += 1

        # Fast-path zero-salience skip: when gate is effectively closed (Noisy-TV!),
        # perform ZERO write and ZERO decay so stored memories pass through untouched!
        if g_sum < 1e-4:
            return new_state, self._state_diagnostics(new_state, g_bar)

        # Noise-safe normalizer Z_c = max(sum g_t, C_min)
        z_c = max(g_sum, cfg.c_min)
        # Gate-coupled decay & momentum scale
        decay_c = 1.0 - (1.0 - cfg.lambda_min) * g_bar
        mom_scale = cfg.momentum * min(1.0, g_bar / 0.10)
        write_scale = cfg.eta * min(1.0, g_bar / 0.05) / float(cfg.inner_steps)

        # Capture fixed detached upstream activations once per chunk (frozen prelude + middle base)
        # Note: for inner_steps > 1, we re-read M_k on each inner step so the Delta Rule actually
        # drives the residual error toward zero without overshooting!
        for inner_i in range(cfg.inner_steps):
            # Forward pass with no-grad to capture exact per-layer inputs and base_mlp_out
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_cur, _ = model.forward_prelude(x)
                layer_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                for i in range(model.middle_start, model.middle_end):
                    blk = model.backbone.blocks[i]
                    h_attn = h_cur + blk.attn(blk.ln_1(h_cur))
                    h_act = gelu(blk.mlp.c_fc(blk.ln_2(h_attn)))
                    base_mlp_out = blk.mlp.c_proj(h_act)
                    if i in self.target_layers:
                        delta_h, k_hat = self.read_layer(i, h_act, new_state)
                        layer_cache[i] = (h_attn.detach(), base_mlp_out.detach(), k_hat.detach(), delta_h.detach())
                        h_cur = h_attn + blk.mlp.dropout(base_mlp_out + delta_h.to(base_mlp_out.dtype))
                    else:
                        h_cur = h_attn + blk.mlp.dropout(base_mlp_out)

            # Compute local three-factor top-down error signal for each target layer
            for k in self.target_layers:
                post_attn_x, base_mlp_out, k_hat, pred_delta = layer_cache[k]
                delta_leaf = pred_delta.clone().requires_grad_(True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits_k = model.forward_downstream_from_mlp_delta(
                        k,
                        post_attn_x,
                        base_mlp_out,
                        delta_leaf,
                        mem_state=new_state,
                    )
                nll_k, _, _ = pure_ce_and_z(logits_k, y)
                # Gated loss prevents noisy tokens from leaking backward error to earlier clean tokens!
                gated_loss = (g * nll_k.squeeze(0)).sum()
                (grad_delta,) = torch.autograd.grad(gated_loss, delta_leaf)

                with torch.no_grad():
                    # Top-down target error e_{k,t} = -dL_gated / d(delta_h_{k,t})
                    # Note: because g_t was already inside gated_loss, divide out g_t safely before
                    # vector Huber clipping so Huber bounds per-token error direction, then re-apply g_t!
                    e_raw = -grad_delta.squeeze(0).float()  # (T, d)
                    e_norm = torch.linalg.norm(e_raw, dim=-1, keepdim=True).clamp_min(1e-8)
                    # Scale Huber threshold by g_t so small-gate tokens aren't artificially boosted
                    huber_cap = (cfg.huber_delta * g.unsqueeze(-1)).clamp_min(1e-6)
                    e_huber = e_raw * torch.clamp(huber_cap / e_norm, max=1.0)

                    k_t = k_hat.squeeze(0).float()  # (T, d_ff)
                    k_proj = self.project_write_keys(k, k_t)  # (T, d_ff)
                    p_t = pred_delta.squeeze(0).float()  # (T, d)

                    # Exact O(T * d * d_ff) Delta-Rule matmul (zero d_ff x d_ff matrix ever materialized!)
                    delta_mat = (e_huber.T @ k_proj) / z_c  # (d, d_ff)
                    erase_mat = ((g.unsqueeze(-1) * p_t).T @ k_proj) / z_c  # (d, d_ff)

                    if inner_i == 0:
                        new_state.S[k] = mom_scale * new_state.S[k] + delta_mat
                        m_updated = decay_c * new_state.M[k] - cfg.beta_erase * erase_mat + write_scale * new_state.S[k]
                    else:
                        # Subsequent inner refinement steps apply pure error-correcting delta step
                        m_updated = new_state.M[k] - cfg.beta_erase * erase_mat + write_scale * delta_mat

                    # Frobenius homeostasis cap
                    frob = torch.linalg.norm(m_updated)
                    if frob > cfg.frob_cap:
                        m_updated = m_updated * (cfg.frob_cap / (frob + 1e-8))
                    new_state.M[k] = m_updated

        return new_state, self._state_diagnostics(new_state, g_bar)

    @torch.no_grad()
    def _state_diagnostics(self, mem_state: FastMemoryState, g_bar: float) -> dict[str, float]:
        eranks, top1s, frobs = [], [], []
        for k in self.target_layers:
            er, t1, _, fr = effective_rank_matrix(mem_state.M[k])
            eranks.append(er)
            top1s.append(t1)
            frobs.append(fr)
        return {
            "erank": float(np.mean(eranks)),
            "top1_energy_ratio": float(np.mean(top1s)),
            "frob_norm": float(np.mean(frobs)),
            "gate_mean": g_bar,
        }


class FastMemorySuiteDAdapter:
    """Wraps ``SalienceGatedFastMemory`` into the strict eval-then-update Suite D interface."""

    def __init__(
        self,
        model: PlasticGPT,
        fast_memory: SalienceGatedFastMemory,
        device: torch.device,
        *,
        surprise_modulator: SurpriseModulator | None = None,
        name: str = "fast_memory",
    ) -> None:
        self.model = model
        self.fast_memory = fast_memory
        self.device = device
        self.modulator = surprise_modulator or SurpriseModulator(SurpriseConfig(novel_entity_boost=0.65))
        self.name = name
        self.rng = np.random.default_rng(fast_memory.config.seed)

    def reset(self) -> FastMemoryState:
        return self.fast_memory.init_state(self.device)

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: FastMemoryState) -> dict[str, Any]:
        prev_fm = self.model.fast_memory
        self.model.fast_memory = self.fast_memory
        try:
            x = chunk[:-1].unsqueeze(0).to(self.device)
            y = chunk[1:].unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, mem_state=state, full_logits=True)
            nll, ent, z2 = pure_ce_and_z(logits, y)
            return {
                "nll": nll.squeeze(0).cpu(),
                "entropy": ent.squeeze(0).cpu(),
                "ce": float(nll.mean().item()),
                "log_z_sq": float(z2.mean().item()),
            }
        finally:
            self.model.fast_memory = prev_fm

    @torch.no_grad()
    def eval_next_token_nll(
        self,
        prompt_ids: torch.Tensor,
        tok_a: int,
        tok_b: int,
        state: FastMemoryState,
    ) -> tuple[float, float]:
        prev_fm = self.model.fast_memory
        self.model.fast_memory = self.fast_memory
        try:
            x = prompt_ids.unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits, _ = self.model(x, mem_state=state, full_logits=False)
            lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
            return float(-lp[tok_a].item()), float(-lp[tok_b].item())
        finally:
            self.model.fast_memory = prev_fm

    def _compute_gate(self, chunk: torch.Tensor, state: FastMemoryState) -> torch.Tensor:
        mode = self.fast_memory.config.gate_mode
        t_len = chunk.numel() - 1
        if mode == "ungated":
            return torch.ones(t_len, dtype=torch.float32, device=self.device)
        if mode == "random":
            # Random chunk gate matched in rough average write rate
            val = float(self.rng.uniform(0.0, 1.0))
            return torch.full((t_len,), val, dtype=torch.float32, device=self.device)
        if mode == "raw_nll":
            ev = self.eval_chunk(chunk, state)
            nll = ev["nll"].to(self.device)
            return torch.sigmoid((nll - 5.0) / 1.2)
        if mode == "epistemic":
            # Use frozen base model for unbiased surprise/LP_info scoring!
            prev_fm = self.model.fast_memory
            self.model.fast_memory = None
            try:
                res = self.modulator.score_chunk_with_probe(self.model, chunk, self.device)
            finally:
                self.model.fast_memory = prev_fm
            return res["token_gate"].to(self.device)
        raise ValueError(f"Unknown gate_mode: {mode}")

    def update_chunk(
        self,
        chunk: torch.Tensor,
        state: FastMemoryState,
    ) -> tuple[FastMemoryState, dict[str, float]]:
        token_gate = self._compute_gate(chunk, state)
        prev_fm = self.model.fast_memory
        self.model.fast_memory = self.fast_memory
        try:
            return self.fast_memory.update_state_from_chunk(self.model, chunk, state, token_gate)
        finally:
            self.model.fast_memory = prev_fm
