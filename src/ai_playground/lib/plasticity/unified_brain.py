"""H2: Unified Continual Brain Stack combining all proven plasticity & monitoring organs.

Integrates five explicitly inspectable, unit-tested biological mechanisms onto any
frozen-Prelude / frozen-Coda Transformer backbone (validated on Qwen2.5-1.5B):

1. **Piece 1A — Epistemic Salience Gate** (``SurpriseModulator``):
   Entropy-corrected 1-step OOS learning progress + uniform-floor guard rejects
   Noisy-TV static and redundant filler before any memory write.
2. **P2.2 — Two-Stage Corroboration Buffer** (``CorroborationBuffer``):
   Stages candidate episodic writes by ``source_id`` and promotes ONLY cross-context
   corroborated entity-attribute slots, defeating single-shot fluent lies.
3. **P1.3 + H1 — RMS-Normalized Causal Entity-Trace Episodic Slots + AlphaEdit Dual Fast Memory**:
   Scale-invariant (51M -> 1.5B+) residual/projection fast plasticity with near-zero
   forgetting and high effective rank.
4. **P4.1 + P4.2 — Wake-Sleep CLS Consolidation + Shrink & Perturb Homeostasis**:
   When fast weights approach capacity, consolidates salient buffered episodes
   interleaved with clean WikiText anchors into slow middle projections, applies
   gentle Shrink & Perturb toward pristine priors to keep neurons plastic, and
   decays fast weights by 50% to restore fresh capacity.
5. **Piece 1B + Output Entropy — Dual Health & Epistemic Monitor**:
   ``LayerConsistencySensor`` monitors internal middle-canvas directional health
   (100% AUROC on norm+delta-norm-preserving B5 corruptions, vetoing corrupted writes),
   while output entropy tracks fluent on-manifold epistemic uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.plasticity.episodic_memory import (
    CorroborationBuffer,
    CorroborationConfig,
    EpisodicSlotState,
    HookedDeltaRuleFastMemory,
    HookedFastMemoryState,
    SparseEpisodicSlotMemory,
)
from ai_playground.lib.plasticity.metrics import pure_ce_and_z
from ai_playground.lib.plasticity.surprise import LayerConsistencySensor, SurpriseModulator


@dataclass
class UnifiedBrainConfig:
    """Configuration for the Unified Continual Brain continual-learning loop."""

    use_corroboration: bool = True
    use_sleep_cls: bool = True
    use_shrink_perturb: bool = True
    use_health_veto: bool = True

    # Wake-Sleep CLS parameters
    sleep_frob_ratio: float = 0.65      # trigger sleep when fast-mem frob >= ratio * frob_cap
    sleep_min_episodes: int = 3         # minimum buffered salient episodes before sleep
    sleep_gate_thresh: float = 0.12     # minimum chunk gate to enter wake replay buffer
    sleep_replay_max: int = 8           # max buffered wake episodes
    sleep_lr: float = 0.008             # slow-weight consolidation step size
    sleep_anchor_weight: float = 0.75   # clean WikiText anchor replay weight
    sleep_fast_decay: float = 0.50      # fast-weight decay after sleep consolidation

    # Shrink & Perturb homeostasis (toward pristine pretrained slow weights + tiny noise)
    shrink_alpha: float = 0.02          # pull 2% back toward pristine slow weights each sleep
    perturb_std: float = 1e-4           # tiny Gaussian diversity perturbation

    # Dual Health Monitor (Piece 1B internal sensor veto threshold in calibrated z-units)
    health_veto_z_thresh: float = 5.0
    health_veto_sigma: float = 5.0
    health_veto_mode: str = "max"       # "max" (global max layer_z) | "contrast" (max - median layer_z)
    seed: int = 1337


@dataclass
class UnifiedBrainState:
    fast_state: HookedFastMemoryState
    slot_state: EpisodicSlotState
    slow_deltas: dict[str, torch.Tensor] = field(default_factory=dict)
    replay_buffer: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)
    step: int = 0
    sleep_events: int = 0
    health_vetoes: int = 0
    corroborated_promotions: int = 0


class UnifiedContinualBrain:
    """Orchestrates Wake inference/fast plasticity, Corroboration, Sleep CLS, and Health Monitoring."""

    def __init__(
        self,
        model: nn.Module,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        probe_fn: Callable[[torch.Tensor], tuple[float, float, torch.Tensor]],
        fast_memory: HookedDeltaRuleFastMemory,
        fast_targets: dict[str, nn.Module],
        slot_memory: SparseEpisodicSlotMemory,
        slot_targets: dict[str, nn.Module],
        slow_modules: dict[str, nn.Linear],
        modulator: SurpriseModulator,
        clean_anchors: list[torch.Tensor],
        device: torch.device,
        *,
        corroboration_cfg: CorroborationConfig | None = None,
        consistency_sensor: LayerConsistencySensor | None = None,
        sensor_tap_modules: dict[int, nn.Module] | None = None,
        config: UnifiedBrainConfig | None = None,
    ) -> None:
        self.model = model
        self.forward_fn = forward_fn
        self.probe_fn = probe_fn
        self.fast_memory = fast_memory
        self.fast_targets = fast_targets
        self.slot_memory = slot_memory
        self.slot_targets = slot_targets
        self.slow_modules = slow_modules
        self.modulator = modulator
        self.clean_anchors = clean_anchors
        self.device = device
        self.config = config or UnifiedBrainConfig()
        self.corrob_cfg = corroboration_cfg or CorroborationConfig(key_cos_thresh=0.40, val_cos_thresh=0.10)
        self.sensor = consistency_sensor
        self.sensor_tap_modules = sensor_tap_modules or {}

        # Snapshot pristine slow weights so states are cleanly resettable & Shrink-Perturb has an anchor
        self.pristine_slow = {
            name: mod.weight.detach().clone() for name, mod in self.slow_modules.items()
        }
        self.corrob_buffer = CorroborationBuffer(list(slot_targets.keys()), self.corrob_cfg)
        self._gen = torch.Generator(device="cpu").manual_seed(self.config.seed)

    def reset(self) -> UnifiedBrainState:
        self.corrob_buffer.reset()
        return UnifiedBrainState(
            fast_state=self.fast_memory.init_state(self.device),
            slot_state=self.slot_memory.init_state(self.device),
            slow_deltas={
                name: torch.zeros_like(w, dtype=torch.float32, device=self.device)
                for name, w in self.pristine_slow.items()
            },
            replay_buffer=[],
            step=0,
            sleep_events=0,
            health_vetoes=0,
            corroborated_promotions=0,
        )

    def _apply_slow(self, state: UnifiedBrainState) -> None:
        with torch.no_grad():
            for name, mod in self.slow_modules.items():
                mod.weight.copy_(self.pristine_slow[name] + state.slow_deltas[name].to(mod.weight.dtype))

    def _restore_slow(self) -> None:
        with torch.no_grad():
            for name, mod in self.slow_modules.items():
                mod.weight.copy_(self.pristine_slow[name])

    def _forward_combined(self, x: torch.Tensor, state: UnifiedBrainState) -> torch.Tensor:
        """Run backbone with slow deltas + fast weights + episodic slots active simultaneously."""
        self._apply_slow(state)
        try:
            def _with_slots(inp: torch.Tensor) -> torch.Tensor:
                return self.slot_memory.forward_with_state(self.forward_fn, self.slot_targets, inp, state.slot_state)

            return self.fast_memory.forward_with_state(_with_slots, self.fast_targets, x, state.fast_state)
        finally:
            self._restore_slow()

    @torch.no_grad()
    def eval_chunk(self, chunk: torch.Tensor, state: UnifiedBrainState) -> dict[str, Any]:
        x = chunk[:-1].unsqueeze(0).to(self.device)
        y = chunk[1:].unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self._forward_combined(x, state)
        nll, ent, z2 = pure_ce_and_z(logits, y)
        return {
            "nll": nll.squeeze(0).cpu(),
            "entropy": ent.squeeze(0).cpu(),
            "ce": float(nll.mean().item()),
            "mean_entropy": float(ent.mean().item()),
            "log_z_sq": float(z2.mean().item()),
        }

    @torch.no_grad()
    def eval_margin(self, prompt_ids: torch.Tensor, pos_id: int, neg_id: int, state: UnifiedBrainState) -> float:
        x = prompt_ids.unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            logits = self._forward_combined(x, state)
        lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float((-lp[neg_id] - (-lp[pos_id])).item())

    @torch.no_grad()
    def check_internal_health(
        self,
        chunk: torch.Tensor,
        corrupt_hook: Callable[[int, dict[int, torch.Tensor], torch.Tensor], torch.Tensor] | None = None,
    ) -> dict[str, float]:
        """Run Piece 1B LayerConsistencySensor + output entropy monitor on a chunk."""
        x = chunk[:-1].unsqueeze(0).to(self.device)
        taps: dict[int, torch.Tensor] = {}
        handles = []

        def _make_tap(l_idx: int):
            def _hook(_mod, _inp, out):
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                if corrupt_hook is not None:
                    h_mod = corrupt_hook(l_idx, taps, h)
                    taps[l_idx] = h_mod
                    return (h_mod,) + out[1:] if is_tup else h_mod
                taps[l_idx] = h
                return out
            return _hook

        for l_idx, mod in self.sensor_tap_modules.items():
            handles.append(mod.register_forward_hook(_make_tap(l_idx)))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                logits = self.forward_fn(x)
            probs = F.softmax(logits.float(), dim=-1)
            out_ent = float((-(probs * (probs.clamp_min(1e-12)).log()).sum(dim=-1)).mean().item())
            if self.sensor is None or not taps:
                return {"sensor_max_z": 0.0, "output_entropy": out_ent, "corrupted": 0.0}
            cons = self.sensor({k: v.float() for k, v in taps.items()})
            layer_means = [float(v.mean().item()) for v in cons["layer_z"].values()]
            max_z = float(max(layer_means))
            contrast_z = float(max_z - float(np.median(layer_means))) if len(layer_means) >= 2 else max_z
            score_z = contrast_z if self.config.health_veto_mode == "contrast" else max_z
            return {
                "sensor_max_z": score_z,
                "sensor_raw_max_z": max_z,
                "sensor_contrast_z": contrast_z,
                "output_entropy": out_ent,
                "corrupted": float(score_z > self.config.health_veto_z_thresh),
            }
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def calibrate_health_veto(
        self,
        clean_chunks: list[torch.Tensor],
        sigma: float | None = None,
        min_std: float = 0.05,
        headroom_ratio: float = 1.25,
        min_threshold: float = 0.0,
    ) -> dict[str, float]:
        """Calibrate chunk-level Piece 1B veto threshold directly on clean chunk statistics.

        Piece 1B's ``layer_z`` is normalized by per-token variance, so chunk-averaged
        ``sensor_max_z`` has a much tighter distribution than ``N(0, 1)``. Fitting the
        veto threshold to clean chunk means removes the per-token vs chunk-mean scale mismatch.
        """
        if self.sensor is None or not clean_chunks:
            return {"threshold": float(self.config.health_veto_z_thresh), "clean_mean": 0.0, "clean_std": 0.0, "clean_max": 0.0}
        sig = float(self.config.health_veto_sigma if sigma is None else sigma)
        scores = [self.check_internal_health(ch)["sensor_max_z"] for ch in clean_chunks]
        c_mean = float(np.mean(scores))
        c_std = float(np.std(scores))
        c_max = float(np.max(scores))
        thresh = max(float(min_threshold), c_max * headroom_ratio + 0.15, c_mean + sig * max(c_std, min_std))
        self.config.health_veto_z_thresh = float(thresh)
        return {
            "threshold": round(float(thresh), 4),
            "clean_mean": round(c_mean, 4),
            "clean_std": round(c_std, 4),
            "clean_max": round(c_max, 4),
        }

    def _run_sleep_consolidation(self, state: UnifiedBrainState) -> dict[str, float]:
        """Sleep phase: Shrink & Perturb homeostasis + anchor-regularized replay into slow weights."""
        cfg = self.config
        self._apply_slow(state)
        params = [mod.weight for mod in self.slow_modules.values()]
        names = list(self.slow_modules.keys())
        for p in params:
            p.requires_grad_(True)
        try:
            # 1. Optional Shrink & Perturb homeostasis on slow deltas (pulls gently toward pristine + tiny noise)
            if cfg.use_shrink_perturb:
                with torch.no_grad():
                    for name, p in zip(names, params):
                        delta = state.slow_deltas[name]
                        noise = torch.randn(delta.shape, generator=self._gen, dtype=torch.float32).to(delta.device) * cfg.perturb_std
                        delta.mul_(1.0 - cfg.shrink_alpha).add_(noise)
                        p.copy_(self.pristine_slow[name] + delta.to(p.dtype))

            # 2. Anchor-regularized replay of up to 4 most recent salient wake episodes
            n_rep = min(4, len(state.replay_buffer))
            for idx_r, (r_ch, r_g) in enumerate(state.replay_buffer[-n_rep:]):
                x = r_ch[:-1].unsqueeze(0).to(self.device)
                y = r_ch[1:].unsqueeze(0).to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    logits_r = self.forward_fn(x)
                nll_r, _, _ = pure_ce_and_z(logits_r, y)
                loss_r = (r_g.to(self.device) * nll_r.squeeze(0)).mean()

                a_ch = self.clean_anchors[(state.sleep_events * 4 + idx_r) % len(self.clean_anchors)]
                xa = a_ch[:-1].unsqueeze(0).to(self.device)
                ya = a_ch[1:].unsqueeze(0).to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                    logits_a = self.forward_fn(xa)
                loss_a = pure_ce_and_z(logits_a, ya)[0].mean()

                grads = torch.autograd.grad(loss_r + cfg.sleep_anchor_weight * loss_a, params)
                with torch.no_grad():
                    for name, p, g in zip(names, params, grads):
                        state.slow_deltas[name].add_(g.float(), alpha=-cfg.sleep_lr)
                        p.copy_(self.pristine_slow[name] + state.slow_deltas[name].to(p.dtype))

            # 3. Decay fast weights to restore fresh online capacity after consolidation
            with torch.no_grad():
                for n in self.fast_memory.target_specs:
                    state.fast_state.M[n].mul_(cfg.sleep_fast_decay)
                    state.fast_state.S[n].mul_(cfg.sleep_fast_decay)

            state.sleep_events += 1
            slow_norm = float(np.mean([float(torch.linalg.norm(v).item()) for v in state.slow_deltas.values()]))
            return {"sleep_triggered": 1.0, "slow_delta_norm": slow_norm}
        finally:
            for p in params:
                p.requires_grad_(False)
            self._restore_slow()

    def wake_step(
        self,
        chunk: torch.Tensor,
        state: UnifiedBrainState,
        *,
        source_id: int,
        force_gate_one: bool = False,
        update_fast_weights: bool = True,
        update_episodic_slots: bool = True,
        corrupt_hook: Callable[[int, dict[int, torch.Tensor], torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[UnifiedBrainState, dict[str, float]]:
        """Process one incoming episode: Health Check -> Piece 1A Gate -> Fast/Slot Updates -> Optional Sleep."""
        cfg = self.config
        state.step += 1

        # 1. Dual Health Monitor check (Piece 1B veto against corrupted internal state)
        health = self.check_internal_health(chunk, corrupt_hook=corrupt_hook)
        if cfg.use_health_veto and health["corrupted"] > 0.5:
            state.health_vetoes += 1
            return state, {**health, "gate_mean": 0.0, "promoted": 0.0, "sleep_triggered": 0.0}

        # 2. Piece 1A Epistemic Salience Gate
        t_len = chunk.numel() - 1
        if force_gate_one:
            tok_gate = torch.ones(t_len, dtype=torch.float32, device=self.device)
            chunk_gate = 1.0
        else:
            dce, dh, nll_all = self.probe_fn(chunk)
            g_out = self.modulator.compute_chunk_gate(nll_all, dce, dh)
            tok_gate = g_out["token_gate"].to(self.device)
            chunk_gate = float(g_out["chunk_gate"])

        g_mean = float(tok_gate.mean().item())
        fast_diag: dict[str, float] = {"frob_norm": 0.0}
        promoted = 0

        # 3. Episodic Slot Write (via Two-Stage Corroboration Buffer or direct)
        self._apply_slow(state)
        try:
            if update_episodic_slots and float(tok_gate.sum().item()) >= 1e-4:
                if cfg.use_corroboration:
                    cand_st = self.slot_memory.init_state(self.device)
                    cand_st, _ = self.slot_memory.update_state_from_chunk(
                        self.forward_fn, self.slot_targets, chunk, cand_st, tok_gate, self.device
                    )
                    state.slot_state, c_info = self.corrob_buffer.ingest_and_promote(
                        self.slot_memory, cand_st, state.slot_state, source_id=source_id
                    )
                    promoted = int(c_info["promoted"])
                    state.corroborated_promotions += promoted
                else:
                    state.slot_state, _ = self.slot_memory.update_state_from_chunk(
                        self.forward_fn, self.slot_targets, chunk, state.slot_state, tok_gate, self.device
                    )

            # 4. Dual AlphaEdit Fast-Weight Update (for sustained domain shifts)
            if update_fast_weights and float(tok_gate.sum().item()) >= 1e-4:
                state.fast_state, fast_diag = self.fast_memory.update_state_from_chunk(
                    self.forward_fn, self.fast_targets, chunk, state.fast_state, tok_gate, self.device
                )
        finally:
            self._restore_slow()

        # 5. Buffer salient wake episodes & trigger Sleep CLS when fast weights approach saturation
        sleep_info = {"sleep_triggered": 0.0}
        if cfg.use_sleep_cls and update_fast_weights and g_mean >= cfg.sleep_gate_thresh:
            state.replay_buffer.append((chunk.detach().cpu().clone(), tok_gate.detach().cpu().clone()))
            if len(state.replay_buffer) > cfg.sleep_replay_max:
                state.replay_buffer.pop(0)
            if (
                fast_diag.get("frob_norm", 0.0) >= cfg.sleep_frob_ratio * self.fast_memory.config.frob_cap
                and len(state.replay_buffer) >= cfg.sleep_min_episodes
            ):
                sleep_info = self._run_sleep_consolidation(state)

        return state, {
            **health,
            "chunk_gate": chunk_gate,
            "gate_mean": g_mean,
            "fast_frob": fast_diag.get("frob_norm", 0.0),
            "promoted": float(promoted),
            **sleep_info,
        }
