"""H5: Self-Triggered Growing Neurogenesis MoE & Online Metacognitive RL.

Implements an explicit, transparent, unit-tested growing Mixture-of-Experts continual
learning architecture motivated by biological neurogenesis and metacognitive error
monitoring:

1. **``ExpertMLP`` & ``GrowingMoELayer``**:
   - Attaches a dynamically growing bank of compact SwiGLU residual experts to middle
     Transformer layers with exact zero-init output projection (zero perturbation at birth).
   - Supports two explicit routing modes for controlled ablation:
     * ``"prototype"``: Cosine key-prototype router where each expert is born with its
       centroid initialized directly from the triggering domain's hidden states (solving
       both cold-start and catastrophic router forgetting).
     * ``"linear"``: Standard learned linear softmax router (baseline for ablation).
   - Includes **Sleep Consolidation** (``consolidate_sleep``) to merge near-duplicate
     experts, prune unused/low-utility experts, and softly protect mature experts while
     preserving top-k cross-expert composition.

2. **``NullSpaceTrunkCoAdapter``**:
   - Addresses the fundamental limit that *"training only the newly spawned expert is not
     enough"*: allows surrounding shared trunk projections to co-adapt alongside the new
     expert while projecting trunk gradients onto the AlphaEdit orthogonal null-space of
     previously mastered domains (``I - alpha * U U^T``).

3. **Three Competing Metacognitive Triggers** (``SKIP=0``, ``RL_REFINE=1``, ``SPAWN_AND_RL=2``):
   - ``NeuronDissatisfactionProbe``: Scans internal backbone neurons to discover selective
     "dissatisfaction / solvable-struggle" neurons and triggers directly from sparse neuron
     activations.
   - ``MetacognitiveClassifier``: Separate lightweight MLP classifier over internal +
     behavioral telemetry (entropy, rollout disagreement, prototype novelty, LP_info).
   - ``IntrinsicSkillTrigger``: Residual-attached intrinsic policy head trained directly
     inside the model to emit active-learning / neurogenesis actions as a skill.

4. **``online_grpo_step``**:
   - Explicit, readable Group Relative Policy Optimization (GRPO) with group-normalized
     verifiable outcome rewards, KL anchor to the frozen base policy, and optional
     null-space gradient projection on co-adapted trunk weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ACTION_SKIP = 0
ACTION_RL_REFINE = 1
ACTION_SPAWN_AND_RL = 2
ACTION_NAMES = {
    ACTION_SKIP: "SKIP",
    ACTION_RL_REFINE: "RL_REFINE",
    ACTION_SPAWN_AND_RL: "SPAWN_AND_RL",
}


@dataclass
class GrowingMoEConfig:
    """Configuration for a dynamically growing residual MoE layer."""

    d_model: int
    expert_rank: int = 128
    top_k: int = 2
    router_mode: str = "prototype"  # "prototype" | "linear"
    router_temp: float = 0.12
    sim_thresh: float = 0.25
    spawn_novelty_thresh: float = 0.35  # spawn if 1 - max_cos >= thresh
    max_experts: int = 12
    prototype_ema: float = 0.08
    output_scale: float = 1.0
    merge_cos_thresh: float = 0.88


class ExpertMLP(nn.Module):
    """Compact SwiGLU residual expert with exact zero-init output projection."""

    def __init__(self, d_model: int, rank: int, label: str = "") -> None:
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.label = label
        self.w_gate = nn.Linear(d_model, rank, bias=False)
        self.w_up = nn.Linear(d_model, rank, bias=False)
        self.w_down = nn.Linear(rank, d_model, bias=False)

        # Standard init on input projections, exact zero on w_down -> 0 perturbation at birth
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_down.weight)

        self.register_buffer("prototype", torch.zeros(d_model, dtype=torch.float32))
        self.age: int = 0
        self.usage_count: int = 0
        self.mature: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.to(self.w_gate.weight.dtype)
        h = F.silu(self.w_gate(x_in)) * self.w_up(x_in)
        return self.w_down(h).to(x.dtype)

    @torch.no_grad()
    def set_prototype(self, vec: torch.Tensor) -> None:
        v = F.normalize(vec.detach().float().reshape(-1), dim=0, eps=1e-8)
        self.prototype.copy_(v.to(self.prototype.device))

    @torch.no_grad()
    def update_prototype_ema(self, vec: torch.Tensor, ema: float) -> None:
        v = F.normalize(vec.detach().float().reshape(-1), dim=0, eps=1e-8).to(self.prototype.device)
        blended = (1.0 - ema) * self.prototype + ema * v
        self.prototype.copy_(F.normalize(blended, dim=0, eps=1e-8))


class GrowingMoELayer(nn.Module):
    """Residual dynamic MoE bank that grows new experts on demand without perturbing old ones."""

    def __init__(self, config: GrowingMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList()
        # Clean baseline mean subtracted before cosine routing to cancel massive-activation sinks
        self.register_buffer("base_mean", torch.zeros(config.d_model, dtype=torch.float32))
        self.has_base_mean: bool = False
        # Optional linear router weights for controlled ablation ("linear" mode)
        self.linear_router_weight: nn.Parameter | None = None
        self._last_routing_info: dict[str, Any] = {}

    @property
    def num_experts(self) -> int:
        return len(self.experts)

    @torch.no_grad()
    def set_base_mean(self, mean_vec: torch.Tensor) -> None:
        self.base_mean.copy_(mean_vec.detach().float().reshape(-1).to(self.base_mean.device))
        self.has_base_mean = True

    def _pool_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """Compute baseline-centered normalized sequence-level representation (B, d) in float32."""
        pooled = h.detach().float().mean(dim=1)
        if self.has_base_mean:
            pooled = pooled - self.base_mean.to(pooled.device).unsqueeze(0)
        return F.normalize(pooled, dim=-1, eps=1e-8)

    @torch.no_grad()
    def novelty_and_best_expert(self, h: torch.Tensor) -> tuple[float, int, float]:
        """Return (novelty = 1 - max_cos, best_expert_idx, max_cos)."""
        if self.num_experts == 0:
            return 1.0, -1, 0.0
        q = self._pool_hidden(h).mean(dim=0)  # (d,)
        q = F.normalize(q, dim=0, eps=1e-8)
        protos = torch.stack([e.prototype for e in self.experts], dim=0).to(q.device)  # (E, d)
        sims = torch.matmul(protos, q)  # (E,)
        best_val, best_idx = torch.max(sims, dim=0)
        max_cos = float(best_val.item())
        return float(1.0 - max_cos), int(best_idx.item()), max_cos

    def spawn_expert(
        self,
        h_init: torch.Tensor,
        label: str = "",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> int:
        """Birth a new zero-output expert whose prototype matches ``h_init``."""
        if self.num_experts >= self.config.max_experts:
            _, best_idx, _ = self.novelty_and_best_expert(h_init)
            return best_idx
        dev = device or h_init.device
        exp = ExpertMLP(self.config.d_model, self.config.expert_rank, label=label).to(device=dev, dtype=dtype)
        proto = self._pool_hidden(h_init).mean(dim=0)
        exp.set_prototype(proto)
        self.experts.append(exp)
        new_id = self.num_experts - 1

        if self.config.router_mode == "linear":
            new_row = torch.randn(1, self.config.d_model, device=dev, dtype=torch.float32) * 0.02
            if self.linear_router_weight is None:
                self.linear_router_weight = nn.Parameter(new_row)
            else:
                merged = torch.cat([self.linear_router_weight.detach(), new_row], dim=0)
                self.linear_router_weight = nn.Parameter(merged)
        return new_id

    def set_trainable_experts(self, active_ids: set[int] | None, include_router: bool = False) -> None:
        """Freeze all experts except ``active_ids`` (None -> unfreeze all non-mature)."""
        for idx, exp in enumerate(self.experts):
            req = (not exp.mature) if active_ids is None else (idx in active_ids)
            for p in exp.parameters():
                p.requires_grad_(req)
        if self.linear_router_weight is not None:
            self.linear_router_weight.requires_grad_(include_router)

    def compute_routing_weights(self, h: torch.Tensor, force_expert_id: int | None = None) -> tuple[torch.Tensor, list[int]]:
        """Compute explicit sparse top-k routing weights (B, E) and selected expert indices."""
        B = h.size(0)
        E = self.num_experts
        if E == 0:
            return torch.zeros(B, 0, device=h.device, dtype=torch.float32), []

        if force_expert_id is not None and 0 <= force_expert_id < E:
            w = torch.zeros(B, E, device=h.device, dtype=torch.float32)
            w[:, force_expert_id] = 1.0
            return w, [force_expert_id]

        if self.config.router_mode == "linear" and self.linear_router_weight is not None:
            pooled = h.float().mean(dim=1)  # (B, d)
            logits = F.linear(pooled, self.linear_router_weight.to(h.device))
            k = min(self.config.top_k, E)
            top_v, top_i = torch.topk(logits, k=k, dim=-1)
            probs = F.softmax(top_v, dim=-1)
            w = torch.zeros(B, E, device=h.device, dtype=torch.float32)
            w.scatter_(1, top_i, probs)
            chosen = sorted(set(top_i.reshape(-1).tolist()))
            return w, chosen

        # Default: Cosine Prototype Key Router (zero router forgetting when new experts spawn!)
        q = self._pool_hidden(h)  # (B, d)
        protos = torch.stack([e.prototype for e in self.experts], dim=0).to(h.device)  # (E, d)
        sims = torch.matmul(q, protos.t())  # (B, E)
        k = min(self.config.top_k, E)
        top_v, top_i = torch.topk(sims, k=k, dim=-1)
        # Gate out experts strictly below similarity threshold so irrelevant experts stay silent
        valid_mask = top_v >= self.config.sim_thresh
        scaled = top_v / max(self.config.router_temp, 1e-4)
        scaled = scaled.masked_fill(~valid_mask, -1e9)
        probs = F.softmax(scaled, dim=-1)
        # If no expert passed sim_thresh for a batch element, output 0 (pure base model!)
        any_valid = valid_mask.any(dim=-1, keepdim=True)
        probs = torch.where(any_valid, probs, torch.zeros_like(probs))
        w = torch.zeros(B, E, device=h.device, dtype=torch.float32)
        w.scatter_(1, top_i, probs)
        chosen = sorted(set(top_i[valid_mask].reshape(-1).tolist())) if bool(any_valid.any()) else []
        return w, chosen

    def forward(self, h: torch.Tensor, force_expert_id: int | None = None, track_usage: bool = False) -> torch.Tensor:
        if self.num_experts == 0:
            self._last_routing_info = {"weights": [], "chosen": []}
            return h
        w, chosen = self.compute_routing_weights(h, force_expert_id=force_expert_id)
        delta = torch.zeros_like(h)
        for idx in chosen:
            wi = w[:, idx].view(-1, 1, 1).to(h.dtype)
            if float(wi.abs().max().item()) < 1e-6:
                continue
            delta = delta + wi * self.experts[idx](h)
            if track_usage:
                self.experts[idx].usage_count += 1
        self._last_routing_info = {
            "weights": [round(float(x), 4) for x in w.mean(dim=0).detach().cpu().tolist()],
            "chosen": chosen,
        }
        return h + (self.config.output_scale * delta)

    @torch.no_grad()
    def consolidate_sleep(self, min_usage: int = 1, mature_active: bool = True) -> dict[str, int]:
        """Merge near-duplicate experts, prune unused ones, and softly mature active experts."""
        merged_count = 0
        pruned_count = 0
        matured_count = 0

        for e in self.experts:
            e.age += 1

        # 1. Merge pairs whose prototype cosine similarity exceeds merge_cos_thresh
        i = 0
        while i < len(self.experts):
            j = i + 1
            while j < len(self.experts):
                cos = float(torch.dot(self.experts[i].prototype, self.experts[j].prototype).item())
                if cos >= self.config.merge_cos_thresh:
                    ei, ej = self.experts[i], self.experts[j]
                    wi = max(1, ei.usage_count)
                    wj = max(1, ej.usage_count)
                    alpha = wj / float(wi + wj)
                    for pi, pj in zip(ei.parameters(), ej.parameters()):
                        pi.data.mul_(1.0 - alpha).add_(pj.data, alpha=alpha)
                    ei.set_prototype((1.0 - alpha) * ei.prototype + alpha * ej.prototype)
                    ei.usage_count += ej.usage_count
                    ei.label = f"{ei.label}+{ej.label}" if ej.label else ei.label
                    del self.experts[j]
                    if self.linear_router_weight is not None:
                        keep = [k for k in range(self.linear_router_weight.size(0)) if k != j]
                        self.linear_router_weight = nn.Parameter(self.linear_router_weight.detach()[keep])
                    merged_count += 1
                else:
                    j += 1
            i += 1

        # 2. Prune stale unused experts
        keep_idx = []
        for idx, e in enumerate(self.experts):
            if e.age >= 2 and e.usage_count < min_usage:
                pruned_count += 1
            else:
                keep_idx.append(idx)
        if pruned_count > 0:
            self.experts = nn.ModuleList([self.experts[k] for k in keep_idx])
            if self.linear_router_weight is not None:
                self.linear_router_weight = nn.Parameter(self.linear_router_weight.detach()[keep_idx])

        # 3. Mature used experts so future domains read from them without overwriting them
        if mature_active:
            for e in self.experts:
                if e.usage_count >= min_usage and not e.mature:
                    e.mature = True
                    matured_count += 1

        return {
            "merged": merged_count,
            "pruned": pruned_count,
            "matured": matured_count,
            "total_experts": len(self.experts),
        }


class NullSpaceTrunkCoAdapter:
    """AlphaEdit orthogonal null-space projector for co-adapting shared trunk layers.

    Tracks the principal input subspaces ``U_n`` of previously seen clean/mastered domains
    for each target ``nn.Linear`` projection. When a new MoE expert trains, surrounding
    shared projections may co-adapt ONLY along directions orthogonal to ``U_n``:
        ``grad <- grad @ (I - alpha * U_n U_n^T)``
    """

    def __init__(
        self,
        trunk_modules: dict[str, nn.Linear],
        null_rank: int = 64,
        alpha_null: float = 0.90,
        max_delta_norm: float = 1.5,
    ) -> None:
        self.trunk_modules = trunk_modules
        self.null_rank = null_rank
        self.alpha_null = alpha_null
        self.max_delta_norm = max_delta_norm
        self.pristine: dict[str, torch.Tensor] = {
            n: m.weight.detach().clone() for n, m in trunk_modules.items()
        }
        self.cov_accum: dict[str, torch.Tensor] = {}
        self.null_bases: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def observe_domain_subspace(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        chunks: list[torch.Tensor],
        device: torch.device,
    ) -> dict[str, float]:
        """Accumulate input activation covariance and refresh top-r principal basis ``U``."""
        captured: dict[str, list[torch.Tensor]] = {n: [] for n in self.trunk_modules}
        handles = []

        def _make_hook(name: str):
            def _hook(_mod, inp, _out):
                h = inp[0].detach().float().reshape(-1, inp[0].size(-1))
                # Subsample if huge to keep SVD fast
                if h.size(0) > 512:
                    step = max(1, h.size(0) // 512)
                    h = h[::step]
                captured[name].append(h.cpu())
            return _hook

        for n, m in self.trunk_modules.items():
            handles.append(m.register_forward_hook(_make_hook(n)))
        try:
            for ch in chunks:
                x = ch[:-1].unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    forward_fn(x)
        finally:
            for h in handles:
                h.remove()

        stats: dict[str, float] = {}
        for n, m in self.trunk_modules.items():
            if not captured[n]:
                continue
            H = torch.cat(captured[n], dim=0).float()  # (N, d_in)
            cov_new = (H.t() @ H) / max(1, H.size(0))
            if n in self.cov_accum:
                self.cov_accum[n] = 0.5 * self.cov_accum[n] + 0.5 * cov_new
            else:
                self.cov_accum[n] = cov_new
            eigvals, eigvecs = torch.linalg.eigh(self.cov_accum[n])
            r = min(self.null_rank, eigvecs.size(1))
            U = eigvecs[:, -r:].contiguous()  # top-r eigenvectors (d_in, r)
            self.null_bases[n] = U.to(device)
            var_exp = float(eigvals[-r:].sum().item() / eigvals.clamp_min(0).sum().clamp_min(1e-8).item())
            stats[f"{n}_top{r}_var"] = round(var_exp, 4)
        return stats

    @torch.no_grad()
    def project_gradients_(self) -> None:
        """Project each trunk Linear weight gradient onto the orthogonal null-space of old domains."""
        for n, m in self.trunk_modules.items():
            if m.weight.grad is None or n not in self.null_bases:
                continue
            U = self.null_bases[n].to(device=m.weight.device, dtype=torch.float32)  # (d_in, r)
            g = m.weight.grad.float()  # (d_out, d_in)
            # Remove component lying inside span(U): g <- g - alpha * (g @ U) @ U^T
            proj = (g @ U) @ U.t()
            g_orth = g - self.alpha_null * proj
            m.weight.grad.copy_(g_orth.to(m.weight.grad.dtype))

    @torch.no_grad()
    def clamp_delta_norms_(self) -> None:
        """Keep trunk weight drift bounded around pristine weights."""
        for n, m in self.trunk_modules.items():
            base = self.pristine[n].to(m.weight.device, dtype=torch.float32)
            delta = m.weight.data.float() - base
            norm = float(delta.norm().item())
            if norm > self.max_delta_norm:
                delta.mul_(self.max_delta_norm / (norm + 1e-8))
                m.weight.data.copy_((base + delta).to(m.weight.dtype))

    @torch.no_grad()
    def restore_pristine_(self) -> None:
        for n, m in self.trunk_modules.items():
            m.weight.data.copy_(self.pristine[n].to(m.weight.device, dtype=m.weight.dtype))


class HookedGrowingMoEBrain(nn.Module):
    """Attaches ``GrowingMoELayer`` banks to middle Transformer layers via forward hooks."""

    def __init__(
        self,
        model: nn.Module,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        moe_targets: dict[str, nn.Module],
        config: GrowingMoEConfig,
        trunk_coadapter: NullSpaceTrunkCoAdapter | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.forward_fn = forward_fn
        self.moe_targets = moe_targets
        self.config = config
        self.trunk_coadapter = trunk_coadapter
        self.moe_layers = nn.ModuleDict({
            self._safe_key(n): GrowingMoELayer(config) for n in moe_targets
        })
        self._key_map = {n: self._safe_key(n) for n in moe_targets}

    @staticmethod
    def _safe_key(name: str) -> str:
        return name.replace(".", "__")

    def forward_with_moe(
        self,
        x: torch.Tensor,
        *,
        force_expert_id: int | None = None,
        track_usage: bool = False,
        capture_h: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        handles = []

        def _make_hook(orig_name: str, safe_name: str):
            layer = self.moe_layers[safe_name]

            def _hook(_mod, _inp, out):
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                if capture_h is not None:
                    capture_h[orig_name] = h.detach()
                h_new = layer(h, force_expert_id=force_expert_id, track_usage=track_usage)
                return (h_new,) + out[1:] if is_tup else h_new

            return _hook

        for orig_name, mod in self.moe_targets.items():
            handles.append(mod.register_forward_hook(_make_hook(orig_name, self._key_map[orig_name])))
        try:
            return self.forward_fn(x)
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def fit_baseline_means(self, chunks: list[torch.Tensor], device: torch.device) -> dict[str, float]:
        """Fit per-layer clean hidden means so cosine prototype routing cancels massive-activation sinks."""
        accum: dict[str, list[torch.Tensor]] = {n: [] for n in self.moe_targets}
        for ch in chunks:
            x = ch[:-1].unsqueeze(0).to(device)
            cap: dict[str, torch.Tensor] = {}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                self.forward_with_moe(x, capture_h=cap)
            for n, h in cap.items():
                accum[n].append(h.float().mean(dim=(0, 1)).cpu())
        stats: dict[str, float] = {}
        for n, vecs in accum.items():
            if not vecs:
                continue
            mu = torch.stack(vecs, dim=0).mean(dim=0)
            self.moe_layers[self._key_map[n]].set_base_mean(mu)
            stats[f"{n}_base_norm"] = round(float(mu.norm().item()), 2)
        return stats

    @torch.no_grad()
    def inspect_novelty(self, x: torch.Tensor) -> tuple[float, int, dict[str, torch.Tensor]]:
        """Run a forward pass capturing layer hidden states and return mean novelty & best expert."""
        cap: dict[str, torch.Tensor] = {}
        self.forward_with_moe(x, capture_h=cap)
        novs, bests = [], []
        for orig_name, h in cap.items():
            layer = self.moe_layers[self._key_map[orig_name]]
            nov, best_id, _ = layer.novelty_and_best_expert(h)
            novs.append(nov)
            bests.append(best_id)
        return float(np.mean(novs)), int(bests[0]) if bests else -1, cap

    def spawn_coordinated_expert(self, captured_h: dict[str, torch.Tensor], label: str = "") -> int:
        """Spawn a coordinated expert across all MoE target layers initialized from ``captured_h``."""
        eid = -1
        for orig_name, h in captured_h.items():
            layer = self.moe_layers[self._key_map[orig_name]]
            eid = layer.spawn_expert(h, label=label, device=h.device, dtype=torch.float32)
        return eid

    def consolidate_sleep(self, min_usage: int = 1, mature_active: bool = True) -> dict[str, Any]:
        stats = {}
        for orig_name in self.moe_targets:
            layer = self.moe_layers[self._key_map[orig_name]]
            stats[orig_name] = layer.consolidate_sleep(min_usage=min_usage, mature_active=mature_active)
        return stats

    def num_experts(self) -> int:
        first = next(iter(self.moe_layers.values()))
        return first.num_experts


# ---------------------------------------------------------------------------
# Three Competing Metacognitive Triggers (Neuron Probe vs Classifier vs Skill)
# ---------------------------------------------------------------------------


class NeuronDissatisfactionProbe(nn.Module):
    """Trigger A: Discovers selective internal backbone neurons for metacognitive triggering.

    Computes per-neuron ANOVA / Fisher F-ratio selectivity across the 3 metacognitive
    regimes (``SKIP``, ``RL_REFINE``, ``SPAWN_AND_RL``), selects the top-K most selective
    neurons directly inside the model's hidden activations, and classifies solely from
    those sparse neuron activations.
    """

    def __init__(self, d_model: int, top_k_neurons: int = 32, n_classes: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.top_k_neurons = min(top_k_neurons, d_model)
        self.n_classes = n_classes
        self.register_buffer("selected_indices", torch.arange(self.top_k_neurons, dtype=torch.long))
        self.register_buffer("feat_mean", torch.zeros(self.top_k_neurons))
        self.register_buffer("feat_std", torch.ones(self.top_k_neurons))
        self.head = nn.Linear(self.top_k_neurons, n_classes)

    @torch.no_grad()
    def discover_selective_neurons(self, H: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
        """Rank all ``d_model`` neurons by between-class / within-class Fisher F-ratio."""
        Hf = H.detach().float()
        y = labels.detach().long()
        grand_mean = Hf.mean(dim=0)
        between = torch.zeros(self.d_model, device=Hf.device)
        within = torch.zeros(self.d_model, device=Hf.device)
        for c in range(self.n_classes):
            mask = y == c
            if int(mask.sum().item()) < 2:
                continue
            hc = Hf[mask]
            mc = hc.mean(dim=0)
            between += float(hc.size(0)) * (mc - grand_mean).pow(2)
            within += (hc - mc).pow(2).sum(dim=0)
        f_ratio = between / within.clamp_min(1e-6)
        top_vals, top_idx = torch.topk(f_ratio, k=self.top_k_neurons)
        self.selected_indices.copy_(top_idx.to(self.selected_indices.device))
        sub = Hf[:, top_idx]
        self.feat_mean.copy_(sub.mean(dim=0).to(self.feat_mean.device))
        self.feat_std.copy_(sub.std(dim=0).clamp_min(1e-5).to(self.feat_std.device))
        return {
            "top_neuron_ids": [int(i) for i in top_idx[:10].tolist()],
            "top_f_ratios": [round(float(v), 3) for v in top_vals[:10].tolist()],
            "mean_top_f_ratio": round(float(top_vals.mean().item()), 3),
        }

    def forward(self, h_pooled: torch.Tensor) -> torch.Tensor:
        idx = self.selected_indices.to(h_pooled.device)
        z = (h_pooled.float()[:, idx] - self.feat_mean.to(h_pooled.device)) / self.feat_std.to(h_pooled.device)
        return self.head(z)


class MetacognitiveClassifier(nn.Module):
    """Trigger B: External lightweight MLP classifier over behavioral + internal telemetry."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, n_classes: int = 3) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    @torch.no_grad()
    def fit_norm(self, X: torch.Tensor) -> None:
        Xf = X.detach().float()
        self.feat_mean.copy_(Xf.mean(dim=0).to(self.feat_mean.device))
        self.feat_std.copy_(Xf.std(dim=0).clamp_min(1e-5).to(self.feat_std.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.float() - self.feat_mean.to(x.device)) / self.feat_std.to(x.device)
        return self.net(z)


class IntrinsicSkillTrigger(nn.Module):
    """Trigger C: Residual-attached intrinsic metacognitive policy head inside the model."""

    def __init__(self, d_model: int, bottleneck: int = 64, n_classes: int = 3) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.SiLU()
        self.head = nn.Linear(bottleneck, n_classes)

    def forward(self, h_pooled: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.down(self.norm(h_pooled.float()))))


# ---------------------------------------------------------------------------
# Explicit, Transparent Online GRPO Step for Verifiable Tasks
# ---------------------------------------------------------------------------


def compute_sequence_logprobs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities strictly over the completion span ``[prompt_len:]``.

    Args:
        logits: ``(G, T, V)`` float/bf16 logits for ``seq[:, :-1]``.
        target_ids: ``(G, T)`` next-token ids ``seq[:, 1:]``.
        prompt_len: Number of prompt tokens (loss starts predicting token at index ``prompt_len``).
    Returns:
        ``(token_logprobs (G, T_comp), log_softmax_comp (G, T_comp, V))``
    """
    start = max(0, prompt_len - 1)
    comp_logits = logits[:, start:, :].float()
    comp_targets = target_ids[:, start:]
    log_p = F.log_softmax(comp_logits, dim=-1)
    tok_lp = torch.gather(log_p, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp, log_p


def online_grpo_step(
    brain: HookedGrowingMoEBrain,
    optimizer: torch.optim.Optimizer,
    prompt_ids: torch.Tensor,
    completions: list[torch.Tensor],
    rewards: list[float],
    *,
    force_expert_id: int | None = None,
    kl_beta: float = 0.04,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Execute one explicit Group Relative Policy Optimization (GRPO) update on verifiable rollouts.

    Objective (maximized -> negated for minimization):
        ``L = -mean_i( A_i * mean_t( log pi_theta(y_{i,t} | x, y_{i,<t}) ) ) + kl_beta * KL(pi_theta || pi_ref)``
    where ``A_i = (r_i - mean(r)) / (std(r) + 1e-6)`` and ``pi_ref`` is the frozen base policy
    (zero MoE perturbation). If ``trunk_coadapter`` is attached, its trunk gradients are
    projected onto the orthogonal null-space of previously mastered domains before stepping.
    """
    r_arr = np.asarray(rewards, dtype=np.float32)
    r_mean = float(r_arr.mean())
    r_std = float(r_arr.std())
    if r_std < 1e-5 or len(completions) < 2:
        return {
            "skipped": 1.0,
            "mean_reward": round(r_mean, 4),
            "std_reward": round(r_std, 4),
            "grpo_loss": 0.0,
            "kl": 0.0,
        }

    advs = (r_arr - r_mean) / (r_std + 1e-6)
    prompt_len = int(prompt_ids.numel())
    device = prompt_ids.device

    optimizer.zero_grad(set_to_none=True)
    total_pg_loss = 0.0
    total_kl = 0.0
    n_valid = 0

    for comp, adv in zip(completions, advs):
        if comp.numel() < 1:
            continue
        seq = torch.cat([prompt_ids, comp.to(device)], dim=0).unsqueeze(0)  # (1, L)
        x = seq[:, :-1]
        y = seq[:, 1:]

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ref_logits = brain.forward_fn(x)
            ref_tok_lp, _ = compute_sequence_logprobs(ref_logits, y, prompt_len)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cur_logits = brain.forward_with_moe(x, force_expert_id=force_expert_id, track_usage=False)
        cur_tok_lp, _ = compute_sequence_logprobs(cur_logits, y, prompt_len)

        # Schulman low-variance unbiased KL estimator: exp(log_ref - log_cur) - (log_ref - log_cur) - 1
        log_ratio = ref_tok_lp - cur_tok_lp
        kl_per_tok = (torch.exp(log_ratio.clamp(-10.0, 10.0)) - log_ratio - 1.0).mean()
        pg_loss = -(float(adv) * cur_tok_lp.mean())
        loss = (pg_loss + kl_beta * kl_per_tok) / len(completions)
        loss.backward()

        total_pg_loss += float(pg_loss.item())
        total_kl += float(kl_per_tok.item())
        n_valid += 1

    if n_valid == 0:
        return {"skipped": 1.0, "mean_reward": round(r_mean, 4), "std_reward": round(r_std, 4), "grpo_loss": 0.0, "kl": 0.0}

    # Protect old domains on co-adapted shared trunk via AlphaEdit null-space gradient projection!
    if brain.trunk_coadapter is not None:
        brain.trunk_coadapter.project_gradients_()

    trainable_params = [p for p in brain.moe_layers.parameters() if p.requires_grad]
    if brain.trunk_coadapter is not None:
        trainable_params.extend([m.weight for m in brain.trunk_coadapter.trunk_modules.values() if m.weight.requires_grad])
    if trainable_params:
        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
    optimizer.step()

    if brain.trunk_coadapter is not None:
        brain.trunk_coadapter.clamp_delta_norms_()

    return {
        "skipped": 0.0,
        "mean_reward": round(r_mean, 4),
        "std_reward": round(r_std, 4),
        "grpo_loss": round(total_pg_loss / n_valid, 4),
        "kl": round(total_kl / n_valid, 5),
    }
