"""NorMuon + Polar Express + Cautious Weight Decay hybrid optimizer with AdamW.

References:
- Muon: Keller Jordan et al. (2024), modded-nanogpt
- Polar Express: Amsel et al. (2025/2026), optimal per-iteration quintic orthogonalization
- NorMuon: Neuron-wise norm-preserving adaptive second-moment scaling on Muon updates
- Kimi K2 Muon: Moonshot AI (arXiv:2507.20534), RMS-matched update scaling `0.2 * sqrt(max(m, n))`
- Cautious Weight Decay (CWD): apply weight decay only where update and weight share sign

2D hidden block weight matrices use NorMuon; token embeddings, lm_head, 1D norms/biases,
Canon depthwise filters, and scalar parameters use AdamW in the same Optimizer instance
so state_dict(), GradScaler, and checkpoint resume work seamlessly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

# Verified 5-step Polar Express quintic polynomial coefficients (Amsel et al., Algorithm 1)
POLAR_EXPRESS_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
)

# Classic heuristic Newton-Schulz-5 coefficients (Keller Jordan, 2024)
NS5_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def orthogonalize_matrix(
    g: torch.Tensor,
    method: str = "polar_express",
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the polar factor U V^T of a 2D or batched 3D `(N, m, n)` matrix."""
    assert g.ndim in (2, 3), f"Expected 2D or 3D tensor, got shape {tuple(g.shape)}"
    use_bf16 = g.is_cuda and torch.cuda.is_bf16_supported()
    x = g.to(torch.bfloat16 if use_bf16 else torch.float32)

    is_batched = x.ndim == 3
    if not is_batched:
        x = x.unsqueeze(0)

    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2)

    norms = x.norm(dim=(1, 2), keepdim=True)
    if method == "polar_express":
        # Safety factor 1.01 guarantees singular values stay strictly inside convergence radius
        x = x / (norms * 1.01 + eps)
        coeffs = POLAR_EXPRESS_COEFFS_5[:steps]
        for a, b, c in coeffs:
            gram = torch.bmm(x, x.transpose(1, 2))
            poly = b * gram + c * torch.bmm(gram, gram)
            x = a * x + torch.bmm(poly, x)
    elif method == "ns5":
        x = x / (norms + eps)
        a, b, c = NS5_COEFFS
        for _ in range(steps):
            gram = torch.bmm(x, x.transpose(1, 2))
            poly = b * gram + c * torch.bmm(gram, gram)
            x = a * x + torch.bmm(poly, x)
    else:
        raise ValueError(f"Unknown orthogonalization method: {method}")

    if transposed:
        x = x.transpose(1, 2)
    return x if is_batched else x.squeeze(0)


class NorMuonAdamW(torch.optim.Optimizer):
    """Unified hybrid optimizer: NorMuon (2D hidden matrices) + AdamW (embeddings / 1D params)."""

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        muon_beta1: float = 0.95,
        muon_beta1_init: float = 0.85,
        momentum_warmup_steps: int = 300,
        muon_beta2: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        ortho_method: str = "polar_express",
        ortho_steps: int = 5,
        use_nesterov: bool = True,
        use_normuon: bool = True,
        cautious_wd: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            lr_scale=1.0,
            is_muon=False,
            muon_beta1=muon_beta1,
            muon_beta1_init=muon_beta1_init,
            momentum_warmup_steps=momentum_warmup_steps,
            muon_beta2=muon_beta2,
            adam_betas=adam_betas,
            eps=eps,
            weight_decay=weight_decay,
            ortho_method=ortho_method,
            ortho_steps=ortho_steps,
            use_nesterov=use_nesterov,
            use_normuon=use_normuon,
            cautious_wd=cautious_wd,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            eps = group["eps"]
            cautious_wd = group["cautious_wd"]

            if group["is_muon"]:
                beta1_target = group["muon_beta1"]
                beta1_init = group["muon_beta1_init"]
                warmup = group["momentum_warmup_steps"]
                beta2 = group["muon_beta2"]
                ortho_method = group["ortho_method"]
                ortho_steps = group["ortho_steps"]
                use_nesterov = group["use_nesterov"]
                use_normuon = group["use_normuon"]

                # Group same-shape 2D matrices so Polar Express runs via batched torch.bmm
                by_shape: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(p)
                        if use_normuon:
                            state["second_momentum_buffer"] = torch.zeros(
                                (p.size(0), 1), device=p.device, dtype=torch.float32
                            )

                    state["step"] += 1
                    step = state["step"]
                    frac = min(1.0, step / max(warmup, 1))
                    beta1 = beta1_init + frac * (beta1_target - beta1_init)

                    buf = state["momentum_buffer"]
                    buf.lerp_(grad, 1.0 - beta1)
                    update_in = grad.lerp(buf, beta1) if use_nesterov else buf
                    by_shape.setdefault((p.size(0), p.size(1)), []).append((p, update_in))

                for shape, items in by_shape.items():
                    stacked = torch.stack([u for _, u in items], dim=0)
                    orth_batch = orthogonalize_matrix(
                        stacked, method=ortho_method, steps=ortho_steps
                    ).float()
                    rms_scale = 0.2 * math.sqrt(max(shape[0], shape[1]))

                    for idx_i, (p, _) in enumerate(items):
                        orth = orth_batch[idx_i]
                        state = self.state[p]
                        step = state["step"]

                        if use_normuon:
                            orig_norm = orth.norm()
                            v_mean = orth.square().mean(dim=-1, keepdim=True)
                            v_buf = state["second_momentum_buffer"]
                            if step == 1:
                                v_buf.copy_(v_mean)
                            else:
                                v_buf.lerp_(v_mean, 1.0 - beta2)
                            orth_scaled = orth * v_buf.clamp_min(1e-10).rsqrt()
                            new_norm = orth_scaled.norm()
                            if new_norm > 1e-10:
                                orth = orth_scaled * (orig_norm / new_norm)

                        update = orth.to(p.dtype) * rms_scale

                        if wd != 0.0:
                            if cautious_wd:
                                mask = (update * p >= 0).to(p.dtype)
                                p.add_(p * mask, alpha=-lr * wd)
                            else:
                                p.mul_(1.0 - lr * wd)

                        p.add_(update, alpha=-lr)
            else:
                beta1, beta2 = group["adam_betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    step = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]

                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**step
                    bc2 = 1.0 - beta2**step
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    update = m / denom

                    if wd != 0.0:
                        if cautious_wd:
                            mask = (update * p >= 0).to(p.dtype)
                            p.add_(p * mask, alpha=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)

                    p.add_(update, alpha=-step_size)

        return loss


@dataclass
class NorMuonAdamWBuilder:
    """Hybrid builder routing 2D hidden matrices to NorMuon and embeddings/1D params to AdamW."""

    muon_lr: float = 2e-3
    adam_lr: float = 8e-4
    muon_weight_decay: float = 0.1
    adam_weight_decay: float = 0.01
    muon_beta1: float = 0.95
    muon_beta2: float = 0.95
    adam_betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    ortho_method: str = "polar_express"
    ortho_steps: int = 5
    use_normuon: bool = True
    cautious_wd: bool = True
    verbose: bool = True

    def build(self, model: nn.Module, device_type: str) -> torch.optim.Optimizer:
        del device_type
        muon_params: list[nn.Parameter] = []
        adam_decay_params: list[nn.Parameter] = []
        adam_nodecay_params: list[nn.Parameter] = []

        non_muon_keywords = ("embedding", "lm_head", "wte", "wpe", "canon", "mhc", "engram", "router")
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            if p.ndim == 2 and not any(kw in lname for kw in non_muon_keywords):
                muon_params.append(p)
            elif p.ndim >= 2 and "canon" not in lname:
                adam_decay_params.append(p)
            else:
                adam_nodecay_params.append(p)

        adam_scale = self.adam_lr / max(self.muon_lr, 1e-12)
        optim_groups = [
            {
                "params": muon_params,
                "is_muon": True,
                "lr": self.muon_lr,
                "lr_scale": 1.0,
                "weight_decay": self.muon_weight_decay,
            },
            {
                "params": adam_decay_params,
                "is_muon": False,
                "lr": self.adam_lr,
                "lr_scale": adam_scale,
                "weight_decay": self.adam_weight_decay,
            },
            {
                "params": adam_nodecay_params,
                "is_muon": False,
                "lr": self.adam_lr,
                "lr_scale": adam_scale,
                "weight_decay": 0.0,
            },
        ]

        if self.verbose:
            n_muon = sum(p.numel() for p in muon_params)
            n_ad = sum(p.numel() for p in adam_decay_params)
            n_and = sum(p.numel() for p in adam_nodecay_params)
            print(f"NorMuon 2D matrices: {len(muon_params)} tensors ({n_muon:,} params, lr={self.muon_lr})")
            print(
                f"AdamW decayed (emb/head): {len(adam_decay_params)} tensors ({n_ad:,} params, lr={self.adam_lr})"
            )
            print(
                f"AdamW non-decayed (1D/canon/scalars): {len(adam_nodecay_params)} tensors ({n_and:,} params)"
            )
            print(
                f"optimizer: NorMuonAdamW(ortho={self.ortho_method}, normuon={self.use_normuon}, "
                f"cautious_wd={self.cautious_wd})"
            )

        return NorMuonAdamW(
            optim_groups,
            lr=self.muon_lr,
            muon_beta1=self.muon_beta1,
            muon_beta2=self.muon_beta2,
            adam_betas=self.adam_betas,
            eps=self.eps,
            weight_decay=self.muon_weight_decay,
            ortho_method=self.ortho_method,
            ortho_steps=self.ortho_steps,
            use_normuon=self.use_normuon,
            cautious_wd=self.cautious_wd,
        )
