"""Priority 1.2 & 1.3: Generic Hooked Attention/Dual Fast Memory & Sparse Episodic Slot Bank.

Works transparently on ANY Transformer backbone (51M GPT, ModernGPT, or 1.5B Qwen2.5)
via clean forward hooks on target linear projections or block outputs:

1. ``HookedDeltaRuleFastMemory`` (P1.2 & P2.1):
   Grafts in-place sparse Delta-Rule fast weights ``M_k`` onto ANY set of named
   ``nn.Linear`` projections (e.g. ``attn.c_proj`` / ``self_attn.o_proj``,
   ``mlp.c_proj`` / ``mlp.down_proj``, or BOTH simultaneously for Dual Attn+MLP!).
   Includes:
   - Clean-corpus activation mean centering + Top-K sparse SDR keys
   - AlphaEdit principal null-space projection (``alpha_null``)
   - Per-slot ridge Delta-Rule + MIRAS-Yaad vector Huber clipping
   - Gate-coupled event-driven decay (zero silent erasure on Noisy-TV)
   - Exact online SVD effective rank & top-1 singular energy telemetry

2. ``SparseEpisodicSlotMemory`` (P1.3 & P2.1):
   Hippocampal Dentate-Gyrus / CA3 explicit episodic slot bank (capacity ``N=4096``):
   - Projects layer hidden states orthogonal to clean syntactic/background principal
     directions (AlphaEdit key whitening -> collapses cross-entity syntax collision!)
   - Optionally expands keys via Fly-CL sparse random projection (``use_fly_expansion``)
   - Writes ``(whitened_key, huber_error_delta)`` slots ONLY when Piece 1A salience
     gate exceeds ``write_gate_thresh`` (automatically rejecting Noisy-TV & filler)
   - Reads via sharp temperature-scaled Top-K cosine attention with a hard similarity
     margin ``relu(sim - sim_thresh)`` so clean WikiText retrieves exact ZERO
     (near-zero catastrophic forgetting!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.plasticity.metrics import effective_rank_matrix, pure_ce_and_z
from ai_playground.lib.plasticity.surprise import SurpriseConfig, SurpriseModulator


# ---------------------------------------------------------------------------
# 1. Generic Hooked Sparse Delta-Rule Fast Memory (Attn-only, MLP-only, Dual)
# ---------------------------------------------------------------------------

@dataclass
class HookedFastMemoryConfig:
    """Config for generic hooked in-place sparse Delta-Rule fast memory."""

    top_k_frac: float = 0.08  # fraction of input channels active per sparse key (min 32)
    eta: float = 0.8
    slot_reg: float = 0.25
    beta_erase: float = 0.08
    lambda_min: float = 0.96
    momentum: float = 0.50
    huber_delta: float = 2.0
    c_min: float = 8.0
    frob_cap: float = 12.0
    inner_steps: int = 4
    alpha_null: float = 0.8
    null_rank: int = 128
    rms_normalize: bool = False  # normalize updates by empirical clean output L2 norm (scale-invariant 51M->1.5B+)
    svd_every_step: bool = True  # if False, compute exact SVD every 6 steps (exact at D3 step 18, 6x faster on 1.5B)
    gate_mode: str = "epistemic"  # "ungated", "raw_nll", "random", "epistemic"
    seed: int = 1337


@dataclass
class HookedFastMemoryState:
    M: dict[str, torch.Tensor] = field(default_factory=dict)
    S: dict[str, torch.Tensor] = field(default_factory=dict)
    step: int = 0

    def clone(self) -> "HookedFastMemoryState":
        return HookedFastMemoryState(
            M={k: v.clone() for k, v in self.M.items()},
            S={k: v.clone() for k, v in self.S.items()},
            step=self.step,
        )


class HookedDeltaRuleFastMemory(nn.Module):
    """In-place sparse Delta-Rule + AlphaEdit fast memory hooked onto arbitrary Linear layers."""

    def __init__(
        self,
        target_specs: dict[str, tuple[int, int]],  # name -> (in_features, out_features)
        config: HookedFastMemoryConfig | None = None,
    ) -> None:
        super().__init__()
        self.target_specs = dict(target_specs)
        self.config = config or HookedFastMemoryConfig()
        for name, (d_in, _) in self.target_specs.items():
            safe = name.replace(".", "__")
            r = min(self.config.null_rank, max(1, d_in // 4))
            self.register_buffer(f"mean_{safe}", torch.zeros(d_in, dtype=torch.float32))
            self.register_buffer(f"null_{safe}", torch.zeros((d_in, r), dtype=torch.float32))
            self.register_buffer(f"out_norm_{safe}", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("subspace_fitted", torch.tensor(False))

    def _scale(self, name: str, device: torch.device) -> torch.Tensor:
        if not self.config.rms_normalize:
            return torch.tensor(1.0, dtype=torch.float32, device=device)
        return getattr(self, f"out_norm_{self._safe(name)}").to(device).clamp_min(1e-4)

    def _safe(self, name: str) -> str:
        return name.replace(".", "__")

    def init_state(self, device: torch.device | str) -> HookedFastMemoryState:
        return HookedFastMemoryState(
            M={
                name: torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
                for name, (d_in, d_out) in self.target_specs.items()
            },
            S={
                name: torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
                for name, (d_in, d_out) in self.target_specs.items()
            },
            step=0,
        )

    def sparsify_keys(self, name: str, x_in: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x = x_in.float()
        mean_vec = getattr(self, f"mean_{self._safe(name)}").to(x.device)
        xc = x - mean_vec
        d_in = xc.size(-1)
        k_num = min(d_in, max(32, int(round(d_in * self.config.top_k_frac))))
        # Use magnitude top-K with sign preserved when activations are signed (e.g., attn pre-c_proj / SwiGLU)
        abs_xc = xc.abs()
        _, idx = torch.topk(abs_xc, k=k_num, dim=-1)
        sparse = torch.zeros_like(xc)
        sparse.scatter_(-1, idx, torch.gather(xc, -1, idx))
        norms = torch.linalg.norm(sparse, dim=-1, keepdim=True).clamp_min(eps)
        return sparse / norms

    def project_write_keys(self, name: str, k_hat: torch.Tensor) -> torch.Tensor:
        alpha = self.config.alpha_null
        if alpha <= 0.0 or not bool(self.subspace_fitted.item()):
            return k_hat
        u = getattr(self, f"null_{self._safe(name)}").to(k_hat.device)
        return k_hat - alpha * ((k_hat @ u) @ u.T)

    @torch.no_grad()
    def fit_clean_subspace(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        target_modules: dict[str, nn.Module],
        clean_chunks: list[torch.Tensor],
        device: torch.device,
    ) -> dict[str, float]:
        """Collect clean inputs to every hooked Linear module and fit mean + AlphaEdit basis."""
        captured: dict[str, list[torch.Tensor]] = {name: [] for name in self.target_specs}
        out_norms: dict[str, list[float]] = {name: [] for name in self.target_specs}
        handles = []

        def _make_cap(n: str):
            def _hook(_mod, inp, out):
                x = inp[0]
                if x.dim() == 3:
                    captured[n].append(x[0, ::4, :].float().cpu())
                else:
                    captured[n].append(x[::4, :].float().cpu())
                o = out[0] if isinstance(out, tuple) else out
                out_norms[n].append(float(torch.linalg.norm(o.detach().float(), dim=-1).mean().item()))
            return _hook

        for name in self.target_specs:
            handles.append(target_modules[name].register_forward_hook(_make_cap(name)))
        try:
            for ch in clean_chunks:
                x = ch[:-1].unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    forward_fn(x)
        finally:
            for h in handles:
                h.remove()

        stats: dict[str, float] = {}
        for name in self.target_specs:
            all_x = torch.cat(captured[name], dim=0)  # (N, d_in)
            mean_v = all_x.mean(dim=0)
            safe = self._safe(name)
            getattr(self, f"mean_{safe}").copy_(mean_v.to(device))

            k_sp = self.sparsify_keys(name, all_x.to(device))
            # Gram matrix on GPU/float64 for exact eigenvectors
            gram = (k_sp.T @ k_sp) / float(k_sp.size(0))
            gram = 0.5 * (gram + gram.T)
            eigvals, eigvecs = torch.linalg.eigh(gram.double())
            r = getattr(self, f"null_{safe}").size(1)
            top_u = eigvecs[:, -r:].float().to(device)
            getattr(self, f"null_{safe}").copy_(top_u)
            explained = float((eigvals[-r:].sum() / eigvals.clamp_min(0).sum().clamp_min(1e-8)).item())
            stats[f"{name}_top{r}_var"] = round(explained, 4)
            mean_out_norm = float(np.mean(out_norms[name])) if out_norms[name] else 1.0
            getattr(self, f"out_norm_{safe}").fill_(max(mean_out_norm, 1e-4))
            stats[f"{name}_out_norm"] = round(mean_out_norm, 4)

        self.subspace_fitted.fill_(True)
        return stats

    def forward_with_state(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        target_modules: dict[str, nn.Module],
        x: torch.Tensor,
        mem_state: HookedFastMemoryState,
    ) -> torch.Tensor:
        """Run ``forward_fn(x)`` with read-only fast-weight deltas injected via hooks."""
        handles = []

        def _make_read(n: str):
            m_mat = mem_state.M[n]
            scale = self._scale(n, m_mat.device)

            def _hook(_mod, inp, out):
                k_hat = self.sparsify_keys(n, inp[0])
                delta = scale * F.linear(k_hat, m_mat)
                return out + delta.to(out.dtype)
            return _hook

        for name in self.target_specs:
            handles.append(target_modules[name].register_forward_hook(_make_read(name)))
        try:
            return forward_fn(x)
        finally:
            for h in handles:
                h.remove()

    def update_state_from_chunk(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        target_modules: dict[str, nn.Module],
        chunk: torch.Tensor,
        mem_state: HookedFastMemoryState,
        token_gate: torch.Tensor,
        device: torch.device,
    ) -> tuple[HookedFastMemoryState, dict[str, float]]:
        """Post-eval multi-pass sparse Delta-Rule update across all hooked projections."""
        cfg = self.config
        x = chunk[:-1].unsqueeze(0).to(device)
        y = chunk[1:].unsqueeze(0).to(device)
        g = token_gate.detach().float().to(device).reshape(-1)
        g_bar = float(g.mean().item())
        g_sum = float(g.sum().item())

        new_state = mem_state.clone()
        new_state.step += 1

        if g_sum < 1e-4:
            return new_state, self._state_diagnostics(new_state, g_bar)

        decay_c = 1.0 - (1.0 - cfg.lambda_min) * g_bar
        mom_scale = cfg.momentum * min(1.0, g_bar / 0.10)
        salience_floor = min(1.0, g_sum / max(1.0, cfg.c_min))
        write_scale = cfg.eta * salience_floor / float(cfg.inner_steps)

        for inner_i in range(cfg.inner_steps):
            # Single forward pass with differentiable delta leaves injected at every target module!
            delta_leaves: dict[str, torch.Tensor] = {}
            key_cache: dict[str, torch.Tensor] = {}
            pred_cache: dict[str, torch.Tensor] = {}
            handles = []

            def _make_train_hook(n: str):
                m_mat = new_state.M[n]
                scale = self._scale(n, m_mat.device)

                def _hook(_mod, inp, out):
                    k_hat = self.sparsify_keys(n, inp[0].detach())
                    pred_d = F.linear(k_hat, m_mat).detach()
                    leaf = pred_d.clone().requires_grad_(True)
                    delta_leaves[n] = leaf
                    key_cache[n] = k_hat.detach()
                    pred_cache[n] = pred_d
                    return out + (scale * leaf).to(out.dtype)
                return _hook

            for name in self.target_specs:
                handles.append(target_modules[name].register_forward_hook(_make_train_hook(name)))
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = forward_fn(x)
                nll, _, _ = pure_ce_and_z(logits, y)
                gated_loss = (g * nll.squeeze(0)).sum()
                names_ordered = list(delta_leaves.keys())
                grads = torch.autograd.grad(gated_loss, [delta_leaves[n] for n in names_ordered])
            finally:
                for h in handles:
                    h.remove()

            with torch.no_grad():
                for n, grad_d in zip(names_ordered, grads):
                    e_raw = -grad_d.squeeze(0).float()
                    e_norm = torch.linalg.norm(e_raw, dim=-1, keepdim=True).clamp_min(1e-8)
                    huber_cap = (cfg.huber_delta * g.unsqueeze(-1)).clamp_min(1e-6)
                    e_huber = e_raw * torch.clamp(huber_cap / e_norm, max=1.0)

                    k_t = key_cache[n].squeeze(0).float()
                    k_proj = self.project_write_keys(n, k_t)
                    p_t = pred_cache[n].squeeze(0).float()

                    slot_denom = (g.unsqueeze(-1) * (k_t * k_t)).sum(dim=0) + cfg.slot_reg
                    delta_mat = (e_huber.T @ k_proj) / slot_denom.unsqueeze(0)
                    erase_mat = ((g.unsqueeze(-1) * p_t).T @ k_proj) / slot_denom.unsqueeze(0)

                    if inner_i == 0:
                        new_state.S[n] = mom_scale * new_state.S[n] + delta_mat
                        m_upd = decay_c * new_state.M[n] - cfg.beta_erase * erase_mat + write_scale * new_state.S[n]
                    else:
                        m_upd = new_state.M[n] - cfg.beta_erase * erase_mat + write_scale * delta_mat

                    frob = torch.linalg.norm(m_upd)
                    if frob > cfg.frob_cap:
                        m_upd = m_upd * (cfg.frob_cap / (frob + 1e-8))
                    new_state.M[n] = m_upd

        return new_state, self._state_diagnostics(new_state, g_bar)

    @torch.no_grad()
    def compute_diagnostics(self, mem_state: HookedFastMemoryState, g_bar: float = 0.0, force_svd: bool = True) -> dict[str, float]:
        do_svd = force_svd or self.config.svd_every_step or (mem_state.step in (0, 1)) or (mem_state.step % 6 == 0)
        eranks, top1s, frobs = [], [], []
        for n in self.target_specs:
            if do_svd:
                er, t1, _, fr = effective_rank_matrix(mem_state.M[n])
            else:
                er, t1, fr = 0.0, 0.0, float(torch.linalg.norm(mem_state.M[n]).item())
            eranks.append(er)
            top1s.append(t1)
            frobs.append(fr)
        return {
            "erank": float(np.mean(eranks)),
            "top1_energy_ratio": float(np.mean(top1s)),
            "frob_norm": float(np.mean(frobs)),
            "gate_mean": g_bar,
        }

    @torch.no_grad()
    def _state_diagnostics(self, mem_state: HookedFastMemoryState, g_bar: float) -> dict[str, float]:
        return self.compute_diagnostics(mem_state, g_bar=g_bar, force_svd=False)


# ---------------------------------------------------------------------------
# 2. Explicit Sparse Episodic Slot Memory (P1.3: Fly-CL / Whitened DG-CA3)
# ---------------------------------------------------------------------------

@dataclass
class EpisodicSlotConfig:
    """Configuration for explicit AlphaEdit-whitened episodic slot memory (DG-CA3)."""

    capacity: int = 4096
    whiten_rank: int = 128  # project out top-r syntactic/background directions
    alpha_whiten: float = 0.90  # 0.9 removes shared syntax while preserving entity identity
    trace_decay: float = 0.0  # >0 (e.g. 0.88): causal entorhinal-DG novelty-weighted eligibility trace
    trace_power: float = 2.0  # exponent on whitened residual norm to emphasize rare-entity cues
    use_fly_expansion: bool = False  # optional Fly-CL sparse random expansion (d -> fly_dim, Top-K)
    fly_dim: int = 2048
    fly_top_k: int = 64
    write_gate_thresh: float = 0.20  # only write salient tokens (blocks Noisy-TV & filler)
    min_error_norm: float = 0.05
    dedup_cos_thresh: float = 0.92  # merge near-identical keys in-place
    read_top_k: int = 8
    read_temp: float = 0.06  # sharp CA3 softmax temperature
    sim_thresh: float = 0.35  # hard similarity margin -> exact 0 on unrelated clean WikiText!
    read_scale: float = 1.6  # residual output gain
    huber_delta: float = 2.5
    lambda_min: float = 0.98  # gate-coupled slot strength decay
    inner_steps: int = 2
    rms_normalize: bool = False  # normalize slot deltas & gradients by empirical layer residual L2 norm
    svd_every_step: bool = True  # if False, compute exact SVD every 6 steps
    gate_mode: str = "epistemic"
    seed: int = 1337


@dataclass
class EpisodicSlotState:
    keys: dict[str, torch.Tensor] = field(default_factory=dict)  # (N_used, key_dim)
    vals: dict[str, torch.Tensor] = field(default_factory=dict)  # (N_used, d_out)
    strengths: dict[str, torch.Tensor] = field(default_factory=dict)  # (N_used,)
    step: int = 0

    def clone(self) -> "EpisodicSlotState":
        return EpisodicSlotState(
            keys={k: v.clone() for k, v in self.keys.items()},
            vals={k: v.clone() for k, v in self.vals.items()},
            strengths={k: v.clone() for k, v in self.strengths.items()},
            step=self.step,
        )


class SparseEpisodicSlotMemory(nn.Module):
    """Explicit hippocampal DG-CA3 episodic slot bank with syntactic-subspace whitening."""

    def __init__(
        self,
        target_dims: dict[str, int],  # hook_name -> residual dim d
        config: EpisodicSlotConfig | None = None,
    ) -> None:
        super().__init__()
        self.target_dims = dict(target_dims)
        self.config = config or EpisodicSlotConfig()
        gen = torch.Generator().manual_seed(self.config.seed)

        for name, d in self.target_dims.items():
            safe = name.replace(".", "__")
            r = min(self.config.whiten_rank, max(1, d // 4))
            self.register_buffer(f"mean_{safe}", torch.zeros(d, dtype=torch.float32))
            self.register_buffer(f"basis_{safe}", torch.zeros((d, r), dtype=torch.float32))
            self.register_buffer(f"res_norm_{safe}", torch.tensor(1.0, dtype=torch.float32))
            if self.config.use_fly_expansion:
                # Sparse binary-like random projection (Fly-CL / Drosophila Kenyon cells)
                w_fly = torch.randn((d, self.config.fly_dim), generator=gen) / (d ** 0.5)
                self.register_buffer(f"fly_{safe}", w_fly)
        self.register_buffer("subspace_fitted", torch.tensor(False))

    def _scale(self, name: str, device: torch.device) -> torch.Tensor:
        if not self.config.rms_normalize:
            return torch.tensor(1.0, dtype=torch.float32, device=device)
        return getattr(self, f"res_norm_{self._safe(name)}").to(device).clamp_min(1e-4)

    def _safe(self, name: str) -> str:
        return name.replace(".", "__")

    def _key_dim(self, name: str) -> int:
        return self.config.fly_dim if self.config.use_fly_expansion else self.target_dims[name]

    def init_state(self, device: torch.device | str) -> EpisodicSlotState:
        return EpisodicSlotState(
            keys={n: torch.empty((0, self._key_dim(n)), dtype=torch.float32, device=device) for n in self.target_dims},
            vals={n: torch.empty((0, d), dtype=torch.float32, device=device) for n, d in self.target_dims.items()},
            strengths={n: torch.empty((0,), dtype=torch.float32, device=device) for n in self.target_dims},
            step=0,
        )

    def encode_keys(self, name: str, h: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Pattern-separate residual states via AlphaEdit syntactic whitening (+ optional trace / Fly-CL).

        When ``trace_decay > 0``, computes an explicitly causal entorhinal-DG eligibility trace:
            trace_t = sum_{tau <= t} gamma^{t - tau} * (||z_tau||_2 / ||x_tau||_2)^p * z_tau
        where ``z_tau`` is the AlphaEdit-whitened component orthogonal to common syntax.
        Common syntactic tokens lie inside the top-r clean basis (small whitened ratio), whereas
        rare/novel entity tokens lie orthogonal (large whitened ratio), naturally carrying entity
        identity across paraphrased syntactic templates without violating causality.
        """
        x = h.float()
        safe = self._safe(name)
        xc = x - getattr(self, f"mean_{safe}").to(x.device)
        raw_norm = torch.linalg.norm(xc, dim=-1, keepdim=True).clamp_min(eps)
        if self.config.alpha_whiten > 0.0 and bool(self.subspace_fitted.item()):
            u = getattr(self, f"basis_{safe}").to(x.device)
            xc = xc - self.config.alpha_whiten * ((xc @ u) @ u.T)

        if self.config.trace_decay > 0.0 and xc.dim() == 3:
            # Explicit strictly-causal novelty-weighted exponential trace over sequence dim T
            B, T, D = xc.shape
            w_norm = torch.linalg.norm(xc, dim=-1, keepdim=True).clamp_min(eps)
            novelty_ratio = (w_norm / raw_norm).clamp(0.0, 2.0) ** self.config.trace_power
            weighted = xc * novelty_ratio  # (B, T, D)
            # Vectorized causal decay matrix L[t, tau] = gamma^(t - tau) for tau <= t, 0 for tau > t
            idx = torch.arange(T, device=xc.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T)
            causal_mask = diff >= 0
            weights = torch.where(
                causal_mask,
                torch.pow(self.config.trace_decay, diff.clamp_min(0).float()),
                torch.zeros(1, device=xc.device, dtype=torch.float32),
            )
            xc = torch.matmul(weights.unsqueeze(0), weighted)  # (B, T, D)

        if self.config.use_fly_expansion:
            w_fly = getattr(self, f"fly_{safe}").to(x.device)
            proj = xc @ w_fly
            k_num = min(self.config.fly_top_k, proj.size(-1))
            vals, idx = torch.topk(proj, k=k_num, dim=-1)
            vals = F.relu(vals)
            sp = torch.zeros_like(proj)
            sp.scatter_(-1, idx, vals)
            return sp / torch.linalg.norm(sp, dim=-1, keepdim=True).clamp_min(eps)

        return xc / torch.linalg.norm(xc, dim=-1, keepdim=True).clamp_min(eps)

    @torch.no_grad()
    def fit_clean_subspace(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        target_modules: dict[str, nn.Module],
        clean_chunks: list[torch.Tensor],
        device: torch.device,
    ) -> dict[str, float]:
        captured: dict[str, list[torch.Tensor]] = {n: [] for n in self.target_dims}
        handles = []

        def _make_cap(n: str):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[n].append(h[0, ::4, :].float().cpu())
            return _hook

        for n in self.target_dims:
            handles.append(target_modules[n].register_forward_hook(_make_cap(n)))
        try:
            for ch in clean_chunks:
                x = ch[:-1].unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    forward_fn(x)
        finally:
            for h in handles:
                h.remove()

        stats: dict[str, float] = {}
        for n in self.target_dims:
            all_h = torch.cat(captured[n], dim=0).to(device)
            mean_v = all_h.mean(dim=0)
            safe = self._safe(n)
            getattr(self, f"mean_{safe}").copy_(mean_v)
            hc = all_h - mean_v
            gram = (hc.T @ hc) / float(hc.size(0))
            gram = 0.5 * (gram + gram.T)
            eigvals, eigvecs = torch.linalg.eigh(gram.double())
            r = getattr(self, f"basis_{safe}").size(1)
            top_u = eigvecs[:, -r:].float().to(device)
            getattr(self, f"basis_{safe}").copy_(top_u)
            explained = float((eigvals[-r:].sum() / eigvals.clamp_min(0).sum().clamp_min(1e-8)).item())
            stats[f"{n}_whiten_top{r}_var"] = round(explained, 4)
            mean_res_norm = float(torch.linalg.norm(all_h, dim=-1).mean().item())
            getattr(self, f"res_norm_{safe}").fill_(max(mean_res_norm, 1e-4))
            stats[f"{n}_res_norm"] = round(mean_res_norm, 4)

        self.subspace_fitted.fill_(True)
        return stats

    def read_layer(self, name: str, h: torch.Tensor, state: EpisodicSlotState) -> torch.Tensor:
        """Sharp CA3 cosine retrieval with hard similarity threshold (0 on unrelated clean text)."""
        k_bank = state.keys[name]
        if k_bank.size(0) == 0:
            return torch.zeros_like(h, dtype=torch.float32)

        q = self.encode_keys(name, h)  # (B, T, key_dim)
        # Cosine similarities: (B, T, M)
        sims = torch.matmul(q, k_bank.T)
        top_k = min(self.config.read_top_k, k_bank.size(0))
        top_sims, top_idx = torch.topk(sims, k=top_k, dim=-1)  # (B, T, K)

        # Hard similarity threshold -> exact zero delta when max similarity <= sim_thresh!
        excess = F.relu(top_sims - self.config.sim_thresh)
        max_excess = excess.amax(dim=-1, keepdim=True)  # (B, T, 1)
        gate = (max_excess / 0.15).clamp(0.0, 1.0)

        # Mask out sub-threshold slots before sharp softmax
        logits = top_sims / self.config.read_temp
        logits = logits.masked_fill(top_sims <= self.config.sim_thresh, -1e9)
        weights = F.softmax(logits, dim=-1)  # (B, T, K)
        # Weight by slot strength
        slot_str = state.strengths[name][top_idx]  # (B, T, K)
        weights = weights * slot_str
        w_sum = weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        weights = weights / w_sum

        v_sel = state.vals[name][top_idx]  # (B, T, K, d)
        retrieved = (weights.unsqueeze(-1) * v_sel).sum(dim=-2)  # (B, T, d)
        return self.config.read_scale * gate * retrieved

    def forward_with_state(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        target_modules: dict[str, nn.Module],
        x: torch.Tensor,
        state: EpisodicSlotState,
    ) -> torch.Tensor:
        handles = []

        def _make_read(n: str):
            def _hook(_mod, _inp, out):
                is_tuple = isinstance(out, tuple)
                h = out[0] if is_tuple else out
                scale = self._scale(n, h.device)
                delta = scale * self.read_layer(n, h, state)
                h_new = h + delta.to(h.dtype)
                return (h_new,) + out[1:] if is_tuple else h_new
            return _hook

        for n in self.target_dims:
            handles.append(target_modules[n].register_forward_hook(_make_read(n)))
        try:
            return forward_fn(x)
        finally:
            for h in handles:
                h.remove()

    def update_state_from_chunk(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        target_modules: dict[str, nn.Module],
        chunk: torch.Tensor,
        state: EpisodicSlotState,
        token_gate: torch.Tensor,
        device: torch.device,
    ) -> tuple[EpisodicSlotState, dict[str, float]]:
        cfg = self.config
        x = chunk[:-1].unsqueeze(0).to(device)
        y = chunk[1:].unsqueeze(0).to(device)
        g = token_gate.detach().float().to(device).reshape(-1)
        g_bar = float(g.mean().item())
        g_sum = float(g.sum().item())

        new_state = state.clone()
        new_state.step += 1

        if g_sum < 1e-4:
            return new_state, self._state_diagnostics(new_state, g_bar)

        # Gate-coupled strength decay (zero erasure on Noisy-TV!)
        decay_c = 1.0 - (1.0 - cfg.lambda_min) * g_bar
        for n in self.target_dims:
            if new_state.strengths[n].numel() > 0:
                new_state.strengths[n].mul_(decay_c)

        for _ in range(cfg.inner_steps):
            delta_leaves: dict[str, torch.Tensor] = {}
            h_cache: dict[str, torch.Tensor] = {}
            handles = []

            def _make_train_hook(n: str):
                def _hook(_mod, _inp, out):
                    is_tuple = isinstance(out, tuple)
                    h = out[0] if is_tuple else out
                    scale = self._scale(n, h.device)
                    pred_d = self.read_layer(n, h.detach(), new_state).detach()
                    leaf = pred_d.clone().requires_grad_(True)
                    delta_leaves[n] = leaf
                    h_cache[n] = h.detach()
                    h_new = h + (scale * leaf).to(h.dtype)
                    return (h_new,) + out[1:] if is_tuple else h_new
                return _hook

            for n in self.target_dims:
                handles.append(target_modules[n].register_forward_hook(_make_train_hook(n)))
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = forward_fn(x)
                nll, _, _ = pure_ce_and_z(logits, y)
                gated_loss = (g * nll.squeeze(0)).sum()
                names_ordered = list(delta_leaves.keys())
                grads = torch.autograd.grad(gated_loss, [delta_leaves[n] for n in names_ordered])
            finally:
                for h in handles:
                    h.remove()

            with torch.no_grad():
                for n, grad_d in zip(names_ordered, grads):
                    e_raw = -grad_d.squeeze(0).float()  # (T, d)
                    e_norm = torch.linalg.norm(e_raw, dim=-1, keepdim=True).clamp_min(1e-8)
                    huber_cap = (cfg.huber_delta * g.unsqueeze(-1)).clamp_min(1e-6)
                    e_huber = e_raw * torch.clamp(huber_cap / e_norm, max=1.0)

                    # Select salient tokens passing gate & error norm thresholds
                    mask = (g >= cfg.write_gate_thresh) & (e_norm.squeeze(-1) >= cfg.min_error_norm)
                    if not mask.any():
                        continue

                    q_all = self.encode_keys(n, h_cache[n]).squeeze(0)  # (T, key_dim)
                    q_sel = q_all[mask]
                    v_sel = e_huber[mask]
                    s_sel = g[mask].clamp(0.2, 1.0)

                    k_bank = new_state.keys[n]
                    v_bank = new_state.vals[n]
                    s_bank = new_state.strengths[n]

                    # Merge near-duplicates in-place; append novel keys
                    new_ks, new_vs, new_ss = [], [], []
                    if k_bank.size(0) > 0:
                        sim_mat = q_sel @ k_bank.T  # (M_sel, N_bank)
                        max_sim, best_idx = sim_mat.max(dim=-1)
                        for j in range(q_sel.size(0)):
                            if max_sim[j].item() >= cfg.dedup_cos_thresh:
                                bi = int(best_idx[j].item())
                                # Error-correcting residual update to existing slot
                                v_bank[bi] = (v_bank[bi] + 0.5 * v_sel[j]).clamp(-cfg.huber_delta, cfg.huber_delta)
                                s_bank[bi] = torch.maximum(s_bank[bi], s_sel[j])
                            else:
                                new_ks.append(q_sel[j])
                                new_vs.append(v_sel[j])
                                new_ss.append(s_sel[j])
                    else:
                        new_ks = list(q_sel)
                        new_vs = list(v_sel)
                        new_ss = list(s_sel)

                    if new_ks:
                        add_k = torch.stack(new_ks, dim=0)
                        add_v = torch.stack(new_vs, dim=0)
                        add_s = torch.stack(new_ss, dim=0)
                        k_bank = torch.cat([k_bank, add_k], dim=0)
                        v_bank = torch.cat([v_bank, add_v], dim=0)
                        s_bank = torch.cat([s_bank, add_s], dim=0)

                    # FIFO/strength eviction if over capacity
                    if k_bank.size(0) > cfg.capacity:
                        keep = torch.topk(s_bank, k=cfg.capacity).indices.sort().values
                        k_bank = k_bank[keep]
                        v_bank = v_bank[keep]
                        s_bank = s_bank[keep]

                    new_state.keys[n] = k_bank
                    new_state.vals[n] = v_bank
                    new_state.strengths[n] = s_bank

        return new_state, self._state_diagnostics(new_state, g_bar)

    @torch.no_grad()
    def compute_diagnostics(self, state: EpisodicSlotState, g_bar: float = 0.0, force_svd: bool = True) -> dict[str, float]:
        do_svd = force_svd or self.config.svd_every_step or (state.step in (0, 1)) or (state.step % 6 == 0)
        eranks, top1s, frobs, counts = [], [], [], []
        for n in self.target_dims:
            vb = state.vals[n]
            counts.append(int(vb.size(0)))
            if do_svd and vb.size(0) >= 2:
                er, t1, _, fr = effective_rank_matrix(vb)
            else:
                er, t1, fr = float(min(vb.size(0), 1)), 0.0, float(torch.linalg.norm(vb).item()) if vb.numel() else 0.0
            eranks.append(er)
            top1s.append(t1)
            frobs.append(fr)
        return {
            "erank": float(np.mean(eranks)),
            "top1_energy_ratio": float(np.mean(top1s)),
            "frob_norm": float(np.mean(frobs)),
            "gate_mean": g_bar,
            "num_slots": float(np.mean(counts)),
        }

    @torch.no_grad()
    def _state_diagnostics(self, state: EpisodicSlotState, g_bar: float) -> dict[str, float]:
        return self.compute_diagnostics(state, g_bar=g_bar, force_svd=False)


# ---------------------------------------------------------------------------
# 2b. Two-Stage Corroboration Buffer (Defeats "Surprise Alone Learns Lies")
# ---------------------------------------------------------------------------

@dataclass
class CorroborationConfig:
    """Configuration for cross-episode two-stage corroboration before active memory promotion."""

    key_cos_thresh: float = 0.40  # minimum entity-trace key match across independent contexts
    val_cos_thresh: float = 0.10  # minimum error-direction alignment (rejects contradicting claims)
    stage1_capacity: int = 4096   # bounded staging buffer capacity per layer
    min_corroborations: int = 1   # number of distinct prior exposures required to promote


class CorroborationBuffer:
    """Two-stage hippocampal staging buffer blocking single-shot lies from active episodic memory.

    Stage 1 holds candidate ``(key, val, strength, source_id)`` slots from each distinct
    exposure without letting them affect inference. A slot is promoted to Stage 2
    (active ``EpisodicSlotState``) ONLY when a *different* exposure produces a corroborating
    entity-trace key (``cos >= key_cos_thresh``) with an aligned error direction
    (``cos >= val_cos_thresh``).
    """

    def __init__(self, target_names: list[str] | tuple[str, ...], config: CorroborationConfig | None = None) -> None:
        self.target_names = list(target_names)
        self.config = config or CorroborationConfig()
        self.reset()

    def reset(self) -> None:
        self._keys: dict[str, list[torch.Tensor]] = {n: [] for n in self.target_names}
        self._vals: dict[str, list[torch.Tensor]] = {n: [] for n in self.target_names}
        self._strengths: dict[str, list[torch.Tensor]] = {n: [] for n in self.target_names}
        self._sources: dict[str, list[int]] = {n: [] for n in self.target_names}
        self.total_candidates = 0
        self.total_promoted = 0

    @torch.no_grad()
    def ingest_and_promote(
        self,
        slots_module: SparseEpisodicSlotMemory,
        candidate_state: EpisodicSlotState,
        active_state: EpisodicSlotState,
        source_id: int,
    ) -> tuple[EpisodicSlotState, dict[str, int]]:
        """Stage candidate slots and promote only cross-source corroborated slots into ``active_state``."""
        cfg = self.config
        slot_cfg = slots_module.config
        new_active = active_state.clone()
        new_active.step += 1

        n_cand = 0
        n_prom = 0

        for n in self.target_names:
            cand_k = candidate_state.keys[n]
            cand_v = candidate_state.vals[n]
            cand_s = candidate_state.strengths[n]
            if cand_k.size(0) == 0:
                continue
            n_cand += int(cand_k.size(0))
            device = cand_k.device

            prom_k: list[torch.Tensor] = []
            prom_v: list[torch.Tensor] = []
            prom_s: list[torch.Tensor] = []

            if self._keys[n]:
                buf_k = torch.cat(self._keys[n], dim=0).to(device)
                buf_v = torch.cat(self._vals[n], dim=0).to(device)
                buf_s = torch.cat(self._strengths[n], dim=0).to(device)
                buf_src = torch.tensor(self._sources[n], dtype=torch.long, device=device)

                sim_k = cand_k @ buf_k.T  # (M_cand, M_buf)
                sim_k = sim_k.masked_fill((buf_src == source_id).unsqueeze(0), -1.0)
                best_s, best_i = sim_k.max(dim=-1)

                for j in range(cand_k.size(0)):
                    if float(best_s[j].item()) >= cfg.key_cos_thresh:
                        bi = int(best_i[j].item())
                        v_cos = float(F.cosine_similarity(cand_v[j : j + 1], buf_v[bi : bi + 1]).item())
                        if v_cos >= cfg.val_cos_thresh:
                            prom_k.append(cand_k[j])
                            prom_v.append(0.5 * (cand_v[j] + buf_v[bi]))
                            prom_s.append(torch.maximum(cand_s[j], buf_s[bi]))

            # Stage current exposure into Stage 1 (bounded FIFO)
            self._keys[n].append(cand_k.detach().clone())
            self._vals[n].append(cand_v.detach().clone())
            self._strengths[n].append(cand_s.detach().clone())
            self._sources[n].extend([source_id] * int(cand_k.size(0)))

            # Prune Stage 1 if over capacity
            total_s1 = len(self._sources[n])
            if total_s1 > cfg.stage1_capacity:
                cat_k = torch.cat(self._keys[n], dim=0)[-cfg.stage1_capacity :]
                cat_v = torch.cat(self._vals[n], dim=0)[-cfg.stage1_capacity :]
                cat_s = torch.cat(self._strengths[n], dim=0)[-cfg.stage1_capacity :]
                self._keys[n] = [cat_k]
                self._vals[n] = [cat_v]
                self._strengths[n] = [cat_s]
                self._sources[n] = self._sources[n][-cfg.stage1_capacity :]

            # Merge promoted slots into Stage 2 active state with dedup + capacity cap
            if prom_k:
                n_prom += len(prom_k)
                pk = torch.stack(prom_k, dim=0)
                pv = torch.stack(prom_v, dim=0)
                ps = torch.stack(prom_s, dim=0)

                k_bank = new_active.keys[n]
                v_bank = new_active.vals[n]
                s_bank = new_active.strengths[n]

                add_ks, add_vs, add_ss = [], [], []
                if k_bank.size(0) > 0:
                    sim_act = pk @ k_bank.T
                    ms, bi_arr = sim_act.max(dim=-1)
                    for j in range(pk.size(0)):
                        if float(ms[j].item()) >= slot_cfg.dedup_cos_thresh:
                            bi = int(bi_arr[j].item())
                            v_bank[bi] = (v_bank[bi] + 0.5 * pv[j]).clamp(-slot_cfg.huber_delta, slot_cfg.huber_delta)
                            s_bank[bi] = torch.maximum(s_bank[bi], ps[j])
                        else:
                            add_ks.append(pk[j])
                            add_vs.append(pv[j])
                            add_ss.append(ps[j])
                else:
                    add_ks, add_vs, add_ss = list(pk), list(pv), list(ps)

                if add_ks:
                    k_bank = torch.cat([k_bank, torch.stack(add_ks, dim=0)], dim=0)
                    v_bank = torch.cat([v_bank, torch.stack(add_vs, dim=0)], dim=0)
                    s_bank = torch.cat([s_bank, torch.stack(add_ss, dim=0)], dim=0)

                if k_bank.size(0) > slot_cfg.capacity:
                    keep = torch.topk(s_bank, k=slot_cfg.capacity).indices.sort().values
                    k_bank = k_bank[keep]
                    v_bank = v_bank[keep]
                    s_bank = s_bank[keep]

                new_active.keys[n] = k_bank
                new_active.vals[n] = v_bank
                new_active.strengths[n] = s_bank

        self.total_candidates += n_cand
        self.total_promoted += n_prom
        return new_active, {"candidates": n_cand, "promoted": n_prom}


# ---------------------------------------------------------------------------
# 3. Suite D Adapter Wrapper (Compatible with eval_brain.evaluate_suite_d)
# ---------------------------------------------------------------------------

class HookedMemorySuiteDAdapter:
    """Wraps either ``HookedDeltaRuleFastMemory`` or ``SparseEpisodicSlotMemory`` for Suite D."""

    def __init__(
        self,
        model: nn.Module,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        target_modules: dict[str, nn.Module],
        memory_module: HookedDeltaRuleFastMemory | SparseEpisodicSlotMemory,
        device: torch.device,
        *,
        surprise_modulator: SurpriseModulator | None = None,
        gate_mode: str = "epistemic",
        name: str = "hooked_memory",
        seed: int = 1337,
    ) -> None:
        self.model = model
        self.forward_fn = forward_fn
        self.target_modules = target_modules
        self.memory = memory_module
        self.device = device
        self.modulator = surprise_modulator or SurpriseModulator(SurpriseConfig(novel_entity_boost=0.65))
        self.gate_mode = gate_mode
        self.name = name
        self.rng = np.random.default_rng(seed)

    def reset(self) -> Any:
        return self.memory.init_state(self.device)

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: Any) -> dict[str, Any]:
        x = chunk[:-1].unsqueeze(0).to(self.device)
        y = chunk[1:].unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.memory.forward_with_state(self.forward_fn, self.target_modules, x, state)
        nll, ent, z2 = pure_ce_and_z(logits, y)
        return {
            "nll": nll.squeeze(0).cpu(),
            "entropy": ent.squeeze(0).cpu(),
            "ce": float(nll.mean().item()),
            "log_z_sq": float(z2.mean().item()),
        }

    @torch.no_grad()
    def eval_next_token_nll(
        self,
        prompt_ids: torch.Tensor,
        tok_a: int,
        tok_b: int,
        state: Any,
    ) -> tuple[float, float]:
        x = prompt_ids.unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self.memory.forward_with_state(self.forward_fn, self.target_modules, x, state)
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float(-lp[tok_a].item()), float(-lp[tok_b].item())

    def _compute_gate(self, chunk: torch.Tensor, state: Any) -> torch.Tensor:
        t_len = chunk.numel() - 1
        if self.gate_mode == "ungated":
            return torch.ones(t_len, dtype=torch.float32, device=self.device)
        if self.gate_mode == "random":
            val = float(self.rng.uniform(0.0, 1.0))
            return torch.full((t_len,), val, dtype=torch.float32, device=self.device)
        if self.gate_mode == "raw_nll":
            ev = self.eval_chunk(chunk, state)
            return torch.sigmoid((ev["nll"].to(self.device) - 5.0) / 1.2)
        if self.gate_mode == "epistemic":
            res = self.modulator.score_chunk_with_probe(self.model, chunk, self.device)
            return res["token_gate"].to(self.device)
        raise ValueError(f"Unknown gate_mode: {self.gate_mode}")

    def update_chunk(self, chunk: torch.Tensor, state: Any) -> tuple[Any, dict[str, float]]:
        token_gate = self._compute_gate(chunk, state)
        return self.memory.update_state_from_chunk(
            self.forward_fn, self.target_modules, chunk, state, token_gate, self.device
        )
