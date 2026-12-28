"""Piece 1: Noise-Immune Epistemic Surprise Gate (1A) & Label-Free Layer Consistency Sensor (1B).

Piece 1A (``SurpriseModulator``):
    Separates learnable novel regimes (e.g. Shakespeare OOD, new unseen documents/entities)
    from BOTH boring familiar text (clean WikiText-103) AND all three Noisy-TV regimes
    (15% uniform noise, 15% frequency-matched unigram noise, 100% uniform static) using:
    1. Entropy-corrected split-half out-of-sample Learning Progress:
           LP_info(c) = delta_CE_oos - lambda_H * max(0, delta_H_oos)
       Defeats white-noise "fake learning progress" caused by logit entropy flattening.
    2. Uniform-floor anti-static guard:
           g_floor(c) = sigmoid((tau_floor - mean_nll_c) / kappa_floor)
       Suppresses pure random streams sitting above ln(V) = 10.825.
    3. Token-level salience & outlier-tail filter:
           g_tok(t) = sigmoid((nll_t - tau_lo) / kappa_lo) * sigmoid((tau_spike - nll_t) / kappa_spike)
       Skips mastered low-NLL tokens and isolated single-token corruptions while keeping
       coherent novel entities inside clean prose open.

Piece 1B (``LayerConsistencySensor``):
    Label-free bidirectional predictive-coding probes across middle transitions
    ``l <-> l+1`` for ``l in {1, 2, 3, 4, 5}`` plus a global canvas cycle probe ``h_6 -> h_2``.
    Each probe uses a lightweight 4-tap causal depthwise conv + bottleneck GELU MLP to
    approximate the local functional transition ``block_l`` without shortcuts, detecting and
    localizing norm-preserving spherical noise (B1), rescaled channel zeroing (B2), and
    cross-token semantic swaps (B3) while keeping clean-OOD false positives low.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.norms import LayerNorm
from ai_playground.lib.plasticity.metrics import pure_ce_and_z


# ---------------------------------------------------------------------------
# Piece 1A: Noise-Immune Epistemic Surprise Modulator
# ---------------------------------------------------------------------------


@dataclass
class SurpriseConfig:
    """Hyperparameters for the three-factor epistemic surprise modulator."""

    # Entropy-corrected OOS Learning Progress (LP_info = dCE - lambda_H * max(0, dH))
    lambda_entropy: float = 0.08
    tau_lp: float = 0.09
    kappa_lp: float = 0.03
    # Uniform-floor guard (ln(50257) = 10.825)
    tau_floor: float = 10.4
    kappa_floor: float = 0.45
    # Token-level salience floor (skip boring) & isolated extreme-outlier ceiling
    tau_lo: float = 1.5
    kappa_lo: float = 0.7
    tau_spike: float = 11.5
    kappa_spike: float = 0.75
    # Shadow 1-step OOS probe settings (for standalone chunk scoring)
    probe_lr: float = 0.05
    probe_layers: tuple[int, ...] = (6, 7)
    # Optional minimal floor for high-coherence in-domain rare-entity writes
    # (kept 0.0 by default for pure LP_info gating; configurable for Piece 3 ablations)
    novel_entity_boost: float = 0.0
    novel_entity_nll_thresh: float = 6.5
    novel_entity_max_chunk_ce: float = 5.0


class SurpriseModulator:
    """Stateless/lightweight epistemic surprise modulator (0 trainable parameters)."""

    def __init__(self, config: SurpriseConfig | None = None) -> None:
        self.config = config or SurpriseConfig()

    def compute_chunk_gate(
        self,
        nll: torch.Tensor,
        delta_ce_oos: float,
        delta_h_oos: float,
    ) -> dict[str, Any]:
        """Compute chunk-level epistemic gate and per-token salience gate.

        Args:
            nll: Per-token pure float32 NLL tensor of shape ``(..., T)``.
            delta_ce_oos: 1-step out-of-sample CE reduction ``ce_pre - ce_post``.
            delta_h_oos: 1-step out-of-sample entropy change ``H_post - H_pre``.

        Returns:
            Dict containing ``lp_info``, ``g_lp``, ``g_floor``, ``chunk_gate``,
            ``token_gate`` (same shape as ``nll``), and ``mean_token_gate``.
        """
        cfg = self.config
        nll_f = nll.detach().float()
        mean_nll = float(nll_f.mean().item())

        # 1. Entropy-corrected OOS learning progress (penalizes logit flattening!)
        lp_info = float(delta_ce_oos - cfg.lambda_entropy * max(0.0, delta_h_oos))
        g_lp = float(torch.sigmoid(torch.tensor((lp_info - cfg.tau_lp) / cfg.kappa_lp)).item())

        # 2. Uniform-floor anti-static guard
        g_floor = float(torch.sigmoid(torch.tensor((cfg.tau_floor - mean_nll) / cfg.kappa_floor)).item())

        chunk_gate = g_lp * g_floor

        # 3. Token-level lower floor (skip boring) and upper tail cap (skip single-token corruptions)
        g_lo = torch.sigmoid((nll_f - cfg.tau_lo) / cfg.kappa_lo)
        g_cap = torch.sigmoid((cfg.tau_spike - nll_f) / cfg.kappa_spike)
        token_gate = (chunk_gate * g_lo * g_cap).clamp(0.0, 1.0)

        # Optional coherent-document rare-entity rescue (only when chunk is clean & coherent)
        if cfg.novel_entity_boost > 0.0 and mean_nll < cfg.novel_entity_max_chunk_ce and lp_info > -0.05:
            rare_spike = torch.sigmoid((nll_f - cfg.novel_entity_nll_thresh) / 0.8) * g_cap
            token_gate = torch.maximum(token_gate, cfg.novel_entity_boost * g_floor * rare_spike)

        return {
            "lp_info": lp_info,
            "g_lp": g_lp,
            "g_floor": g_floor,
            "chunk_gate": chunk_gate,
            "token_gate": token_gate,
            "mean_token_gate": float(token_gate.mean().item()),
        }

    def score_chunk_with_probe(
        self,
        model: nn.Module,
        chunk: torch.Tensor,
        device: torch.device,
        precomputed_ctx: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute full epistemic gate directly on a ``(L+1,)`` token chunk."""
        if precomputed_ctx is not None and "delta_ce_oos" in precomputed_ctx and "nll" in precomputed_ctx:
            return self.compute_chunk_gate(
                precomputed_ctx["nll"],
                precomputed_ctx["delta_ce_oos"],
                precomputed_ctx["delta_h_oos"],
            )

        x_all = chunk[:-1].unsqueeze(0).to(device)
        y_all = chunk[1:].unsqueeze(0).to(device)
        mid = x_all.size(1) // 2
        x1, y1 = x_all[:, :mid], y_all[:, :mid]
        x2, y2 = x_all[:, mid:], y_all[:, mid:]

        params = [model.backbone.blocks[k].mlp.c_proj.weight for k in self.config.probe_layers]
        saved_w = [p.detach().clone() for p in params]
        saved_rg = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(True)

        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits_all, _ = model(x_all, full_logits=True)
                nll_all, _, _ = pure_ce_and_z(logits_all, y_all)
                logits2_pre, _ = model(x2, full_logits=True)
                nll2_pre, ent2_pre, _ = pure_ce_and_z(logits2_pre, y2)
                ce_pre = float(nll2_pre.mean().item())
                h_pre = float(ent2_pre.mean().item())

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits1, _ = model(x1, full_logits=True)
                loss1 = F.cross_entropy(logits1.float().view(-1, logits1.size(-1)), y1.view(-1))
            grads = torch.autograd.grad(loss1, params)

            with torch.no_grad():
                for p, g in zip(params, grads):
                    p.add_(g, alpha=-self.config.probe_lr)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits2_post, _ = model(x2, full_logits=True)
                    nll2_post, ent2_post, _ = pure_ce_and_z(logits2_post, y2)
                    ce_post = float(nll2_post.mean().item())
                    h_post = float(ent2_post.mean().item())

            return self.compute_chunk_gate(nll_all.squeeze(0), ce_pre - ce_post, h_post - h_pre)
        finally:
            with torch.no_grad():
                for p, w, rg in zip(params, saved_w, saved_rg):
                    p.copy_(w)
                    p.requires_grad_(rg)


# ---------------------------------------------------------------------------
# Piece 1B: Label-Free Bidirectional Layer Consistency & Corruption Sensor
# ---------------------------------------------------------------------------


class _LocalTransitionProbe(nn.Module):
    """Lightweight 4-tap causal depthwise conv + bottleneck GELU MLP transition predictor.

    Explicitly captures local causal context (positions ``t-3..t``) so cross-token
    semantic swaps (Suite B3) break consistency even when every individual token's norm
    and marginal channel distribution are completely untouched.
    """

    def __init__(self, n_embd: int, rank: int = 256, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.ln = LayerNorm(n_embd, bias=False)
        self.dw_conv = nn.Conv1d(
            n_embd,
            n_embd,
            kernel_size=kernel_size,
            groups=n_embd,
            bias=True,
        )
        # Initialize depthwise conv near identity on current tap (last position) + small causal taps
        nn.init.zeros_(self.dw_conv.weight)
        with torch.no_grad():
            self.dw_conv.weight[:, 0, -1] = 1.0
        nn.init.zeros_(self.dw_conv.bias)

        self.down = nn.Linear(n_embd, rank, bias=False)
        self.up = nn.Linear(rank, n_embd, bias=False)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02 / math.sqrt(rank))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.ln(h)
        # Strict causal left padding: (B, T, C) -> (B, C, T)
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        xt = self.dw_conv(xt).transpose(1, 2)
        return self.up(F.gelu(self.down(xt)))


class LayerConsistencySensor(nn.Module):
    """Bidirectional predictive-coding consistency sensor over middle layer taps.

    Monitors transitions ``(l, l+1)`` for ``l in transition_starts`` (default ``1..5``,
    covering corruption injection at taps ``k in {2, 3, 4, 5, 6}``) plus a global canvas
    cycle probe ``h_end -> h_start`` (default ``h_6 -> h_2``).

    Localization principle:
        When corruption is injected at tap ``k`` (output of ``blocks[k-1]``), transition
        ``(k-1) <-> k`` suffers BOTH a forward prediction break (``hat_delta_{k-1}`` vs
        corrupted ``h_k - h_{k-1}``) AND a backward reconstruction break (``hat_h_{k-1}(h_k)``
        vs clean ``h_{k-1}``), while clean OOD inputs (e.g. Shakespeare) still obey the
        exact functional law ``h_k = block_{k-1}(h_{k-1})``.
    """

    def __init__(
        self,
        n_embd: int,
        transition_starts: tuple[int, ...] = (1, 2, 3, 4, 5),
        canvas_start: int = 2,
        canvas_end: int = 6,
        rank: int = 256,
        kernel_size: int = 4,
    ) -> None:
        super().__init__()
        self.n_embd = n_embd
        self.transition_starts = tuple(transition_starts)
        self.canvas_start = canvas_start
        self.canvas_end = canvas_end
        self.rank = rank

        self.fwd_probes = nn.ModuleDict(
            {str(l): _LocalTransitionProbe(n_embd, rank=rank, kernel_size=kernel_size) for l in self.transition_starts}
        )
        self.bwd_probes = nn.ModuleDict(
            {str(l): _LocalTransitionProbe(n_embd, rank=rank, kernel_size=kernel_size) for l in self.transition_starts}
        )
        self.cycle_probe = _LocalTransitionProbe(n_embd, rank=rank, kernel_size=kernel_size)

        # Calibration buffers (mean/std of normalized errors on clean train/val batches)
        n_tr = len(self.transition_starts)
        self.register_buffer("fwd_mean", torch.zeros(n_tr))
        self.register_buffer("fwd_std", torch.ones(n_tr))
        self.register_buffer("bwd_mean", torch.zeros(n_tr))
        self.register_buffer("bwd_std", torch.ones(n_tr))
        self.register_buffer("cyc_mean", torch.tensor(0.0))
        self.register_buffer("cyc_std", torch.tensor(1.0))
        self.register_buffer("calibrated", torch.tensor(False))

    def _rel_sq_error(self, pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Scale-normalized per-token squared error in float32: ``||pred - target||^2 / ||target||^2``."""
        p = pred.float()
        t = target.float()
        num = ((p - t) ** 2).sum(dim=-1)
        den = (t.detach() ** 2).sum(dim=-1).clamp_min(eps)
        return num / den

    def forward(self, layer_taps: dict[int, torch.Tensor]) -> dict[str, Any]:
        """Compute forward, backward, and canvas cycle prediction errors & z-scores.

        Args:
            layer_taps: Dict mapping tap index ``k`` (``1..6``) -> Tensor ``(B, T, d)``.
        """
        fwd_errs: dict[int, torch.Tensor] = {}
        bwd_errs: dict[int, torch.Tensor] = {}
        layer_z: dict[int, torch.Tensor] = {}

        total_loss = torch.tensor(0.0, device=next(iter(layer_taps.values())).device, dtype=torch.float32)

        for idx_i, l in enumerate(self.transition_starts):
            h_l = layer_taps[l].detach()
            h_next = layer_taps[l + 1].detach()
            delta_true = h_next - h_l

            # Forward transition predictor: predicts residual delta h_{l+1} - h_l from h_l
            pred_delta = self.fwd_probes[str(l)](h_l)
            e_fwd = self._rel_sq_error(pred_delta, delta_true)

            # Backward transition predictor: predicts inverse delta h_l - h_{l+1} from h_{l+1}
            # (predicting the delta rather than raw h_l kills the trivial identity shortcut!)
            pred_inv_delta = self.bwd_probes[str(l)](h_next)
            e_bwd = self._rel_sq_error(pred_inv_delta, -delta_true)

            fwd_errs[l] = e_fwd
            bwd_errs[l] = e_bwd
            total_loss = total_loss + e_fwd.mean() + e_bwd.mean()

            z_fwd = (e_fwd - self.fwd_mean[idx_i]) / self.fwd_std[idx_i].clamp_min(1e-4)
            z_bwd = (e_bwd - self.bwd_mean[idx_i]) / self.bwd_std[idx_i].clamp_min(1e-4)
            # Transition (l <-> l+1) localizes corruption injected at tap k = l + 1
            layer_z[l + 1] = 0.5 * (z_fwd + z_bwd)

        # Global canvas cycle probe: predict canvas delta (h_start - h_end) from h_end
        h_start = layer_taps[self.canvas_start].detach()
        h_end = layer_taps[self.canvas_end].detach()
        pred_cyc_delta = self.cycle_probe(h_end)
        e_cycle = self._rel_sq_error(pred_cyc_delta, h_start - h_end)
        total_loss = total_loss + e_cycle.mean()
        z_cycle = (e_cycle - self.cyc_mean) / self.cyc_std.clamp_min(1e-4)

        return {
            "loss": total_loss / float(2 * len(self.transition_starts) + 1),
            "fwd_errs": fwd_errs,
            "bwd_errs": bwd_errs,
            "cycle_err": e_cycle,
            "layer_z": layer_z,
            "cycle_z": z_cycle,
        }

    @torch.no_grad()
    def calibrate(self, clean_tap_batches: list[dict[int, torch.Tensor]]) -> dict[str, float]:
        """Calibrate per-transition error mean/std buffers on clean batches."""
        was_training = self.training
        self.eval()
        fwd_acc: dict[int, list[torch.Tensor]] = {l: [] for l in self.transition_starts}
        bwd_acc: dict[int, list[torch.Tensor]] = {l: [] for l in self.transition_starts}
        cyc_acc: list[torch.Tensor] = []

        for taps in clean_tap_batches:
            out = self.forward(taps)
            for l in self.transition_starts:
                fwd_acc[l].append(out["fwd_errs"][l].reshape(-1).cpu())
                bwd_acc[l].append(out["bwd_errs"][l].reshape(-1).cpu())
            cyc_acc.append(out["cycle_err"].reshape(-1).cpu())

        device = self.fwd_mean.device
        for idx_i, l in enumerate(self.transition_starts):
            f_all = torch.cat(fwd_acc[l], dim=0)
            b_all = torch.cat(bwd_acc[l], dim=0)
            self.fwd_mean[idx_i] = f_all.mean().to(device)
            self.fwd_std[idx_i] = f_all.std(unbiased=False).clamp_min(1e-4).to(device)
            self.bwd_mean[idx_i] = b_all.mean().to(device)
            self.bwd_std[idx_i] = b_all.std(unbiased=False).clamp_min(1e-4).to(device)

        c_all = torch.cat(cyc_acc, dim=0)
        self.cyc_mean.copy_(c_all.mean().to(device))
        self.cyc_std.copy_(c_all.std(unbiased=False).clamp_min(1e-4).to(device))
        self.calibrated.fill_(True)

        if was_training:
            self.train()
        return {
            "mean_fwd_rel_err": float(self.fwd_mean.mean().item()),
            "mean_bwd_rel_err": float(self.bwd_mean.mean().item()),
            "mean_cyc_rel_err": float(self.cyc_mean.item()),
        }
