"""Piece 2: Zero-Gated Middle-Layer Recurrent Thinking Core (RecurrentMiddleCore).

Implements contractive, input-reinjected latent recurrence over frozen middle Transformer
blocks (``blocks[2..5]``), designed to defeat all four failure modes of latent looping
(Alavi et al., Dec 2026, arXiv:2612.06444):

1. Step-1 Lock-In / Posterior Collapse:
   Step ``r=1`` is mathematically pinned to the frozen pretrained backbone (``h_1 = F_mid(x_0)``),
   forcing every reduction in loss to come from multi-step latent refinement at ``r >= 2``.
2. Double-Zero Dead Saddle Point:
   Input re-injection gate ``beta_inj`` is initialized NON-ZERO (``0.25``) while ONLY the
   outer contractive update gate ``alpha_steps`` is initialized to ``0.0`` -> exact step-0
   identity (``max_abs_diff == 0.0``) for any ``R >= 1`` AND non-zero gradients at iter 1.
3. Overthinking / Divergence at High ``r``:
   Damped contractive update ``h_r = h_{r-1} + g_r * (p_r - h_{r-1})`` with ``|g_r| < 0.5``
   anchored to sensory prelude ``x_0`` at every iteration.
4. Spectral / Anisotropic Collapse:
   Companion ``participation_ratio_guard_loss`` keeps ``PR(h_r) >= 0.95 * PR(h_1)`` with
   smooth ``C^inf`` gradients (zero SVD-backward NaNs).

Also provides:
- ``feedback=False`` toggle for the Pause-Token Placebo ablation (identical params & FLOPs,
  zero state feedback).
- ``EqualUpdateFlatAdapter`` for the Equal-Update Flat-Depth Control (``r=1``, matched
  ~1.18M parameter budget, controlling for extra WikiText training steps + adapter capacity).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.norms import LayerNorm
from ai_playground.lib.plasticity.metrics import participation_ratio


class RecurrentMiddleCore(nn.Module):
    """Input-reinjected, contractive zero-gated recurrent wrapper around middle GPT blocks."""

    def __init__(
        self,
        n_embd: int,
        mix_dim: int = 256,
        max_step_embeds: int = 8,
        beta_inj_init: float = 0.25,
        feedback: bool = True,
        use_refine: bool = True,
    ) -> None:
        super().__init__()
        self.n_embd = n_embd
        self.mix_dim = mix_dim
        self.max_step_embeds = max_step_embeds
        self.feedback = feedback
        self.use_refine = use_refine

        # Input re-injection mixer: [LN(x_0); LN(h_{r-1})] -> mix_dim -> n_embd
        # Normalized with ln_inj and matched to RMS(x_0) so feedback enters blocks[2] at full
        # manifold scale (~15.7 on our 51M GPT) instead of vanishing at 0.5% of ||x_0||!
        self.ln_pre = LayerNorm(n_embd, bias=False)
        self.ln_state = LayerNorm(n_embd, bias=False)
        self.w_mix = nn.Linear(2 * n_embd, mix_dim, bias=False)
        self.w_inj = nn.Linear(mix_dim, n_embd, bias=False)
        self.ln_inj = LayerNorm(n_embd, bias=False)
        self.step_embed = nn.Embedding(max_step_embeds, mix_dim)
        # Non-zero beta_inj avoids double-zero dead saddle while keeping step-0 exact identity
        self.beta_inj = nn.Parameter(torch.full((n_embd,), float(beta_inj_init)))

        # Optional proposal refinement head on middle canvas output
        if use_refine:
            self.ln_out: nn.Module | None = LayerNorm(n_embd, bias=False)
            self.w_refine_down: nn.Linear | None = nn.Linear(n_embd, mix_dim, bias=False)
            self.w_refine_up: nn.Linear | None = nn.Linear(mix_dim, n_embd, bias=False)
        else:
            self.ln_out = None
            self.w_refine_down = None
            self.w_refine_up = None

        # Token-adaptive contractive gate: |g_r| < 0.5, exact 0.0 at init via alpha_steps=0
        self.ln_gate_prev = LayerNorm(n_embd, bias=False)
        self.ln_gate_prop = LayerNorm(n_embd, bias=False)
        self.w_gate = nn.Linear(2 * n_embd, n_embd, bias=True)
        self.alpha_steps = nn.Parameter(torch.zeros(max_step_embeds, n_embd))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.w_mix.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_inj.weight, mean=0.0, std=0.02 / math.sqrt(self.mix_dim))
        nn.init.normal_(self.step_embed.weight, mean=0.0, std=0.02)
        if self.w_refine_down is not None and self.w_refine_up is not None:
            nn.init.normal_(self.w_refine_down.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.w_refine_up.weight, mean=0.0, std=0.02 / math.sqrt(self.mix_dim))
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_gate.bias)
        nn.init.zeros_(self.alpha_steps)

    def forward(
        self,
        x_0: torch.Tensor,
        middle_fn: Callable[[torch.Tensor, bool], torch.Tensor],
        *,
        num_steps: int = 2,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Execute ``num_steps`` iterations of middle-layer computation.

        Args:
            x_0: Sensory prelude canvas ``(B, T, d)``.
            middle_fn: Callable ``(u, is_first) -> h`` executing ``blocks[middle_start..middle_end)``.
            num_steps: Number of passes ``R >= 1``. ``R = 1`` is pure pretrained forward pass.
            intervention: Optional Suite C causal test: ``{"mode": "zero_state"}`` or ``{"mode": "swap_batch"}``.

        Returns:
            ``(h_final, states)`` where ``states = [h_1, h_2, ..., h_R]``.
        """
        assert num_steps >= 1
        h_prev = middle_fn(x_0, True)
        states: list[torch.Tensor] = [h_prev]
        if num_steps == 1:
            return h_prev, states

        ln_x0 = self.ln_pre(x_0)
        x0_rms = torch.sqrt((x_0.float() ** 2).mean(dim=-1, keepdim=True) + 1e-6).to(x_0.dtype)
        beta = torch.tanh(self.beta_inj).to(x_0.dtype)

        for r in range(2, num_steps + 1):
            step_idx = min(r - 2, self.max_step_embeds - 1)
            step_e = self.step_embed.weight[step_idx].to(x_0.dtype)

            if not self.feedback:
                state_in = torch.zeros_like(h_prev)
            elif intervention is not None and intervention.get("mode") == "zero_state":
                state_in = torch.zeros_like(h_prev)
            elif intervention is not None and intervention.get("mode") == "swap_batch":
                state_in = torch.roll(h_prev, shifts=1, dims=0)
            else:
                state_in = h_prev

            mix_in = torch.cat([ln_x0, self.ln_state(state_in)], dim=-1)
            inj_raw = self.w_inj(F.gelu(self.w_mix(mix_in) + step_e))
            inj = self.ln_inj(inj_raw) * x0_rms
            u_r = x_0 + beta * inj

            y_r = middle_fn(u_r, False)
            if self.use_refine and self.ln_out is not None and self.w_refine_down is not None and self.w_refine_up is not None:
                p_r = y_r + self.w_refine_up(F.gelu(self.w_refine_down(self.ln_out(y_r))))
            else:
                p_r = y_r

            gate_in = torch.cat([self.ln_gate_prev(h_prev), self.ln_gate_prop(p_r)], dim=-1)
            alpha_r = 0.5 * torch.tanh(self.alpha_steps[step_idx]).to(x_0.dtype)
            g_r = alpha_r * torch.sigmoid(self.w_gate(gate_in))

            h_prev = h_prev + g_r * (p_r - h_prev)
            states.append(h_prev)

        return h_prev, states


class EqualUpdateFlatAdapter(nn.Module):
    """Equal-Update Flat-Depth Control (r=1) matched in parameter count (~1.18M) to RecurrentMiddleCore.

    Runs ``middle_fn(x_0, True)`` strictly ONCE (no looping!) and applies a zero-gated
    residual MLP adapter of matched capacity directly on top of ``[x_0; h_1]``.
    Controls strictly for extra WikiText training steps + extra ~1.18M parameters.
    """

    def __init__(self, n_embd: int, hidden_dim: int = 768) -> None:
        super().__init__()
        self.ln_pre = LayerNorm(n_embd, bias=False)
        self.ln_mid = LayerNorm(n_embd, bias=False)
        self.fc1 = nn.Linear(2 * n_embd, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, n_embd, bias=False)
        self.alpha = nn.Parameter(torch.zeros(n_embd))
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02 / math.sqrt(hidden_dim))

    def forward(
        self,
        x_0: torch.Tensor,
        middle_fn: Callable[[torch.Tensor, bool], torch.Tensor],
        *,
        num_steps: int = 1,
        intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h1 = middle_fn(x_0, True)
        delta = self.fc2(F.gelu(self.fc1(torch.cat([self.ln_pre(x_0), self.ln_mid(h1)], dim=-1))))
        h_out = h1 + torch.tanh(self.alpha).to(h1.dtype) * delta
        return h_out, [h_out]


def participation_ratio_guard_loss(
    states: list[torch.Tensor],
    min_ratio: float = 0.95,
    weight: float = 0.05,
) -> torch.Tensor:
    """Smooth spectral diversity floor preventing 4-mode latent rank collapse."""
    if len(states) < 2 or weight <= 0.0:
        return torch.tensor(0.0, device=states[0].device, dtype=torch.float32)
    pr_base = participation_ratio(states[0].detach(), center=True)
    floor = min_ratio * pr_base
    pen = torch.tensor(0.0, device=states[0].device, dtype=torch.float32)
    for hr in states[1:]:
        pr_r = participation_ratio(hr, center=True)
        pen = pen + F.relu(floor - pr_r).square()
    return weight * (pen / float(len(states) - 1))
