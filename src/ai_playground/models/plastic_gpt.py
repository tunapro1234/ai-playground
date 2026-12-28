"""Jumpstarted Predictive-Plastic Core (PlasticGPT).

Wraps a pretrained modular ``GPT`` into a cortical three-zone split
(*Transformer Layers as Painters*, arXiv:2407.09298):
    1. Prelude ("Sensory Eye", default L0..L1): frozen token+pos embedding and early blocks.
    2. Middle Concept Canvas (default L2..L5): shared semantic canvas hosting pluggable
       organs (Piece 1B consistency sensor, Piece 2 zero-gated recurrent loop, and
       Piece 3 in-place sparse fast-weight memory).
    3. Coda ("Motor Mouth", default L6..L7 + ln_f + lm_head): frozen readout layers.

Step-0 Invariant:
    When all grafted organs are disabled (or freshly initialized with zero-init gates and
    zero fast-weight state), ``PlasticGPT`` reproduces the wrapped pretrained ``GPT``
    exactly (max_abs_diff < 1e-6 in float32).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.mlp.gelu_mlp import gelu
from ai_playground.models.gpt import GPT, GPTConfig


@dataclass
class PlasticGPTConfig:
    """Configuration for wrapping a pretrained GPT into PlasticGPT."""

    gpt: GPTConfig = field(default_factory=GPTConfig)
    prelude_layers: int = 2
    coda_layers: int = 2
    freeze_prelude: bool = True
    freeze_coda: bool = True
    freeze_middle_base: bool = True
    # Modular toggles for strict single-variable ablations
    use_consistency_sensor: bool = False
    use_recurrent_core: bool = False
    use_fast_memory: bool = False
    fast_memory_layers: tuple[int, ...] = (3, 4)
    default_recurrence_steps: int = 1


@dataclass
class PlasticForwardOutput:
    """Structured diagnostic output returned when ``return_diagnostics=True``."""

    logits: torch.Tensor
    loss: torch.Tensor | None
    h_prelude: torch.Tensor
    h_middle: torch.Tensor
    layer_taps: dict[int, torch.Tensor]
    recurrence_states: list[torch.Tensor] = field(default_factory=list)
    consistency: dict[str, Any] | None = None
    memory_taps: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)


def _strip_orig_mod(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefix = "_orig_mod."
    if any(k.startswith(prefix) for k in state_dict):
        return {k[len(prefix) :] if k.startswith(prefix) else k: v for k, v in state_dict.items()}
    return state_dict


def load_pretrained_gpt(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> tuple[GPT, dict[str, Any]]:
    """Load a pretrained ``GPT`` checkpoint and return ``(model, checkpoint_meta)``."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_args = dict(ckpt["model_args"])
    gpt_cfg = GPTConfig(**model_args)
    model = GPT(gpt_cfg, verbose=verbose)
    state_dict = _strip_orig_mod(ckpt["model"])
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    meta = {
        "iter_num": ckpt.get("iter_num"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "best_val_metrics": ckpt.get("best_val_metrics"),
        "model_args": model_args,
    }
    return model, meta


class PlasticGPT(nn.Module):
    """Modular brain-like wrapper around a pretrained ``GPT`` backbone."""

    def __init__(
        self,
        backbone: GPT,
        config: PlasticGPTConfig | None = None,
        consistency_sensor: nn.Module | None = None,
        recurrent_core: nn.Module | None = None,
        fast_memory: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        if config is None:
            config = PlasticGPTConfig(gpt=backbone.config)
        self.config = config

        n_layer = backbone.config.n_layer
        assert config.prelude_layers >= 1
        assert config.coda_layers >= 1
        assert config.prelude_layers + config.coda_layers < n_layer, (
            f"Need at least one middle block; got prelude={config.prelude_layers}, "
            f"coda={config.coda_layers}, n_layer={n_layer}"
        )
        self.middle_start = config.prelude_layers
        self.middle_end = n_layer - config.coda_layers  # exclusive

        self.consistency_sensor = consistency_sensor
        self.recurrent_core = recurrent_core
        self.fast_memory = fast_memory

        self.apply_freeze_policy()

    @classmethod
    def from_pretrained_gpt(
        cls,
        ckpt_path: str | Path,
        *,
        prelude_layers: int = 2,
        coda_layers: int = 2,
        freeze_prelude: bool = True,
        freeze_coda: bool = True,
        freeze_middle_base: bool = True,
        device: str | torch.device = "cpu",
        consistency_sensor: nn.Module | None = None,
        recurrent_core: nn.Module | None = None,
        fast_memory: nn.Module | None = None,
        verbose: bool = False,
    ) -> tuple["PlasticGPT", dict[str, Any]]:
        backbone, meta = load_pretrained_gpt(ckpt_path, device="cpu", verbose=verbose)
        cfg = PlasticGPTConfig(
            gpt=backbone.config,
            prelude_layers=prelude_layers,
            coda_layers=coda_layers,
            freeze_prelude=freeze_prelude,
            freeze_coda=freeze_coda,
            freeze_middle_base=freeze_middle_base,
            use_consistency_sensor=consistency_sensor is not None,
            use_recurrent_core=recurrent_core is not None,
            use_fast_memory=fast_memory is not None,
        )
        model = cls(
            backbone=backbone,
            config=cfg,
            consistency_sensor=consistency_sensor,
            recurrent_core=recurrent_core,
            fast_memory=fast_memory,
        )
        model.to(device)
        return model, meta

    def apply_freeze_policy(self) -> None:
        """Freeze Prelude / Middle / Coda parameters according to ``self.config``."""
        # Prelude: embedding + blocks[0:middle_start]
        for p in self.backbone.embedding.parameters():
            p.requires_grad = not self.config.freeze_prelude
        for i in range(0, self.middle_start):
            for p in self.backbone.blocks[i].parameters():
                p.requires_grad = not self.config.freeze_prelude
        # Middle base blocks
        for i in range(self.middle_start, self.middle_end):
            for p in self.backbone.blocks[i].parameters():
                p.requires_grad = not self.config.freeze_middle_base
        # Coda: blocks[middle_end:] + ln_f + lm_head (note lm_head weight may be tied to wte)
        for i in range(self.middle_end, len(self.backbone.blocks)):
            for p in self.backbone.blocks[i].parameters():
                p.requires_grad = not self.config.freeze_coda
        for p in self.backbone.ln_f.parameters():
            p.requires_grad = not self.config.freeze_coda
        if not self.backbone.config.tie_weights:
            for p in self.backbone.lm_head.parameters():
                p.requires_grad = not self.config.freeze_coda

    def _run_block(
        self,
        block_idx: int,
        x: torch.Tensor,
        *,
        mem_state: Any | None = None,
        record_memory_taps: bool = False,
        memory_taps: dict[int, dict[str, torch.Tensor]] | None = None,
        delta_overrides: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute a single ``GPTBlock``, optionally injecting Piece 3 fast-weight deltas."""
        block = self.backbone.blocks[block_idx]
        use_mem = (
            self.fast_memory is not None
            and (mem_state is not None or (delta_overrides is not None and block_idx in delta_overrides))
            and block_idx in self.fast_memory.target_layers
        )
        if not use_mem and not (delta_overrides is not None and block_idx in delta_overrides):
            return block(x)

        # Explicit Pre-LN attention + MLP path to graft in-place onto mlp.c_proj cleanly
        x = x + block.attn(block.ln_1(x))
        mlp_in = block.ln_2(x)
        h_act = gelu(block.mlp.c_fc(mlp_in))
        mlp_out = block.mlp.c_proj(h_act)

        if delta_overrides is not None and block_idx in delta_overrides:
            delta_h = delta_overrides[block_idx]
        elif self.fast_memory is not None and mem_state is not None:
            delta_h, k_hat = self.fast_memory.read_layer(block_idx, h_act, mem_state)
            if record_memory_taps and memory_taps is not None:
                memory_taps[block_idx] = {
                    "h_act": h_act,
                    "k_hat": k_hat,
                    "delta_h": delta_h,
                    "post_attn_x": x,
                }
        else:
            delta_h = None

        if delta_h is not None:
            mlp_out = mlp_out + delta_h.to(mlp_out.dtype)
        x = x + block.mlp.dropout(mlp_out)
        return x

    def forward_prelude(
        self,
        idx: torch.Tensor,
        *,
        layer_hook: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run frozen Sensory Eye (embedding + prelude blocks).

        Layer taps follow the convention ``layer_taps[k]`` = hidden state *after*
        ``blocks[k - 1]`` (i.e. input to ``blocks[k]``), so ``layer_taps[1]`` is after
        ``blocks[0]`` and ``layer_taps[2] == h_prelude`` is after ``blocks[1]``.
        """
        taps: dict[int, torch.Tensor] = {}
        x = self.backbone.embedding(idx)
        for i in range(self.middle_start):
            x = self.backbone.blocks[i](x)
            tap_id = i + 1
            if layer_hook is not None:
                x = layer_hook(tap_id, x)
            taps[tap_id] = x
        return x, taps

    def forward_middle_once(
        self,
        x: torch.Tensor,
        *,
        layer_hook: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
        mem_state: Any | None = None,
        record_memory_taps: bool = False,
        memory_taps: dict[int, dict[str, torch.Tensor]] | None = None,
        delta_overrides: dict[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run one pass through middle canvas blocks ``[middle_start .. middle_end)``."""
        taps: dict[int, torch.Tensor] = {}
        for i in range(self.middle_start, self.middle_end):
            x = self._run_block(
                i,
                x,
                mem_state=mem_state,
                record_memory_taps=record_memory_taps,
                memory_taps=memory_taps,
                delta_overrides=delta_overrides,
            )
            tap_id = i + 1
            if layer_hook is not None:
                x = layer_hook(tap_id, x)
            taps[tap_id] = x
        return x, taps

    def forward_coda(
        self,
        h_middle: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        full_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run frozen Motor Mouth (coda blocks + ln_f + lm_head)."""
        x = h_middle
        for i in range(self.middle_end, len(self.backbone.blocks)):
            x = self.backbone.blocks[i](x)
        x = self.backbone.ln_f(x)

        if targets is not None or full_logits:
            logits = self.backbone.lm_head(x)
            loss = self.backbone.loss_fn(logits, targets) if targets is not None else None
        else:
            logits = self.backbone.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def forward_downstream_from_mlp_delta(
        self,
        layer_idx: int,
        post_attn_x: torch.Tensor,
        base_mlp_out: torch.Tensor,
        delta_h: torch.Tensor,
        *,
        mem_state: Any | None = None,
    ) -> torch.Tensor:
        """Propagate a differentiable ``delta_h`` injected at ``blocks[layer_idx].mlp`` to logits.

        Used by Piece 3 to compute exact local three-factor error signals
        ``e_{k,t} = -dL_gated / d(delta_h_{k,t})`` through ONLY frozen downstream layers,
        without computing gradients for any frozen parameter.
        """
        block = self.backbone.blocks[layer_idx]
        x = post_attn_x + block.mlp.dropout(base_mlp_out + delta_h.to(base_mlp_out.dtype))
        for i in range(layer_idx + 1, self.middle_end):
            x = self._run_block(i, x, mem_state=mem_state, record_memory_taps=False)
        logits, _ = self.forward_coda(x, targets=None, full_logits=True)
        return logits

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        num_steps: int | None = None,
        mem_state: Any | None = None,
        layer_hook: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
        return_diagnostics: bool = False,
        record_memory_taps: bool = False,
        full_logits: bool = False,
        recurrent_intervention: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | PlasticForwardOutput:
        """Forward pass drop-in compatible with ``GPT`` when ``return_diagnostics=False``."""
        h_pre, taps = self.forward_prelude(idx, layer_hook=layer_hook)
        memory_taps: dict[int, dict[str, torch.Tensor]] = {}
        rec_states: list[torch.Tensor] = []

        steps = self.config.default_recurrence_steps if num_steps is None else num_steps

        if self.recurrent_core is not None and steps >= 1:
            def _middle_fn(u: torch.Tensor, is_first: bool) -> torch.Tensor:
                out_u, step_taps = self.forward_middle_once(
                    u,
                    layer_hook=layer_hook if is_first else None,
                    mem_state=mem_state,
                    record_memory_taps=record_memory_taps and is_first,
                    memory_taps=memory_taps if is_first else None,
                )
                if is_first:
                    taps.update(step_taps)
                return out_u

            h_mid, rec_states = self.recurrent_core(
                h_pre,
                _middle_fn,
                num_steps=steps,
                intervention=recurrent_intervention,
            )
        else:
            h_mid, mid_taps = self.forward_middle_once(
                h_pre,
                layer_hook=layer_hook,
                mem_state=mem_state,
                record_memory_taps=record_memory_taps,
                memory_taps=memory_taps,
            )
            taps.update(mid_taps)
            rec_states = [h_mid]

        consistency_out: dict[str, Any] | None = None
        if self.consistency_sensor is not None and return_diagnostics:
            consistency_out = self.consistency_sensor(taps)

        logits, loss = self.forward_coda(h_mid, targets=targets, full_logits=full_logits)

        if not return_diagnostics:
            return logits, loss

        return PlasticForwardOutput(
            logits=logits,
            loss=loss,
            h_prelude=h_pre,
            h_middle=h_mid,
            layer_taps=taps,
            recurrence_states=rec_states,
            consistency=consistency_out,
            memory_taps=memory_taps,
        )

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        num_steps: int | None = None,
        mem_state: Any | None = None,
    ) -> torch.Tensor:
        block_size = self.backbone.config.block_size
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
            logits, _ = self(idx_cond, num_steps=num_steps, mem_state=mem_state)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
