"""ModernGPT: 2025-2026 Tier-1 modern Transformer architecture for controlled delta-loss runs.

Combines in clean, explicit PyTorch:
- Pre-RMSNorm + RoPE + Per-head QK-Norm
- Qwen3 Gated Attention (G1, NeurIPS 2025 Best Paper, arXiv:2505.06708)
- Canon Layers A/B/C/D (Allen-Zhu, NeurIPS 2025, arXiv:2512.17351)
- Value Residual Learning (ResFormer, Zhou et al. 2024)
- Full Attention Residuals (AttnRes, Kimi / Moonshot AI, Mar 2026, arXiv:2603.15031)
  (with `residual_mode="standard" | "unet_x0" | "attn_res"` toggle for ablations)
- 2-matrix xIELU / ReLU^2 MLP (iso-parameter matched via `mlp_hidden`)
- Fused Triton chunked linear cross-entropy + PaLM z-loss during training
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.attention import GatedDeltaNetAttention, ModernCausalSelfAttention
from ai_playground.lib.canon import CanonLayer
from ai_playground.lib.embeddings import RotaryEmbedding, TokenEmbedding
from ai_playground.lib.engram import EngramMemoryLayer
from ai_playground.lib.losses import CrossEntropyLoss, FusedLinearCrossEntropyLoss
from ai_playground.lib.mhc import MHCSublayerMixer
from ai_playground.lib.mlp import DeepSeekMoEMLP, ModernMLP
from ai_playground.lib.norms import RMSNorm


@dataclass
class ModernGPTConfig:
    model_type: str = "modern_gpt"
    block_size: int = 512
    vocab_size: int = 50304
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    mlp_hidden: int = 1792  # 3.5x: offsets Qwen3 G1 gate so total params match 51M GPT baseline
    dropout: float = 0.0
    bias: bool = False
    tie_weights: bool = True
    use_flash: bool = True
    rope_base: float = 10000.0
    use_qk_norm: bool = True
    use_gate: bool = True
    use_canon: bool = True
    use_value_residual: bool = True
    activation: str = "xielu"  # "xielu" | "relu2" | "topk"
    topk_frac: float = 0.06  # active neuron fraction when activation == "topk"
    hybrid_deltanet: bool = False  # P3.2: hybrid Gated DeltaNet + Sliding-Window Attention
    swa_window: int = 128  # sliding window size for SWA layers when hybrid_deltanet=True
    swa_every_n: int = 2  # 2 = 50/50 (1:1) DeltaNet:SWA; 4 = 75/25 (3:1) Qwen3-Next/Kimi-Linear ratio
    deltanet_chunk_size: int = 32
    loop_middle: bool = False  # P3.1: from-scratch looped middle blocks (prelude + R*middle + coda)
    loop_prelude: int = 2
    loop_coda: int = 2
    loop_eval_steps: int = 2
    loop_train_max_steps: int = 3
    jepa_weight: float = 0.0  # P3.3: auxiliary latent future-state prediction loss weight
    jepa_horizon: int = 4
    sigreg_weight: float = 0.0  # P3.3: isotropic covariance regularization weight
    residual_mode: str = "attn_res"  # "attn_res" | "mhc" | "unet_x0" | "standard"
    mhc_streams: int = 4
    mhc_sinkhorn_iters: int = 20
    use_engram: bool = False
    engram_slots: int = 16384
    engram_dim: int = 256
    use_moe: bool = False
    moe_shared_dim: int = 512
    moe_routed_experts: int = 6
    moe_top_k: int = 2
    moe_expert_dim: int = 640
    moe_bias_lr: float = 1e-3
    z_loss_weight: float = 1e-4
    use_fused_linear_ce: bool = True
    ce_chunk_size: int = 1024


class AttnResMixer(nn.Module):
    """Cached-key Attention Residual mixer over depth (Kimi, arXiv:2603.15031).

    Given preceding states [v_0, ..., v_{s-1}] and their pre-normalized keys [k_0, ..., k_{s-1}]:
        alpha_i = softmax_i(w^T * k_i)
        h       = sum_i alpha_i * v_i
    Avoids redundant O(L^2) RMSNorm recomputation and 4D tensor stacking.
    Zero-initialized `w` yields uniform depth weighting at step 0.
    """

    def __init__(self, n_embd: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(n_embd))

    def forward(
        self,
        states: list[torch.Tensor],
        keys: list[torch.Tensor],
    ) -> torch.Tensor:
        n = len(states)
        if n == 1:
            return states[0]
        w = self.query.to(keys[0].dtype)
        # Scores shape: (S, B, T) — tiny compared to stacking (S, B, T, d)
        scores = torch.stack([torch.matmul(k, w) for k in keys], dim=0)
        alpha = F.softmax(scores.float(), dim=0).to(states[0].dtype)
        out = states[0] * alpha[0].unsqueeze(-1)
        for i in range(1, n):
            out = out + states[i] * alpha[i].unsqueeze(-1)
        return out


class ModernGPTBlock(nn.Module):
    """Pre-RMSNorm block with Canon-A/B/C/D, ModernAttn, and ModernMLP."""

    def __init__(self, config: ModernGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd, use_fused=False)
        self.canon_a = CanonLayer(config.n_embd) if config.use_canon else None
        self.is_deltanet = bool(config.hybrid_deltanet and ((layer_idx + 1) % config.swa_every_n != 0))
        if self.is_deltanet:
            self.attn: nn.Module = GatedDeltaNetAttention(
                n_embd=config.n_embd,
                n_head=config.n_head,
                dropout=config.dropout,
                bias=config.bias,
                use_canon_b=config.use_canon,
                chunk_size=config.deltanet_chunk_size,
                use_chunkwise=True,
            )
        else:
            self.attn = ModernCausalSelfAttention(
                n_embd=config.n_embd,
                n_head=config.n_head,
                block_size=config.block_size,
                dropout=config.dropout,
                bias=config.bias,
                use_flash=config.use_flash,
                use_qk_norm=config.use_qk_norm,
                use_gate=config.use_gate,
                use_canon_b=config.use_canon,
                use_value_residual=(config.use_value_residual and not config.hybrid_deltanet),
                is_first_layer=(layer_idx == 0),
                sliding_window=(config.swa_window if config.hybrid_deltanet else None),
            )
        self.ln_2 = RMSNorm(config.n_embd, use_fused=False)
        self.canon_c = CanonLayer(config.n_embd) if config.use_canon else None
        if config.use_moe:
            self.mlp: nn.Module = DeepSeekMoEMLP(
                n_embd=config.n_embd,
                shared_dim=config.moe_shared_dim,
                num_routed_experts=config.moe_routed_experts,
                top_k=config.moe_top_k,
                expert_dim=config.moe_expert_dim,
                activation=config.activation,
                use_canon_d=config.use_canon,
                dropout=config.dropout,
                bias=config.bias,
                bias_lr=config.moe_bias_lr,
            )
        else:
            self.mlp = ModernMLP(
                n_embd=config.n_embd,
                hidden_dim=config.mlp_hidden,
                activation=config.activation,
                topk_frac=config.topk_frac,
                use_canon_d=config.use_canon,
                dropout=config.dropout,
                bias=config.bias,
            )

    def attn_sublayer(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v1: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.ln_1(h)
        if self.canon_a is not None:
            x = self.canon_a(x)
        return self.attn(x, cos, sin, v1=v1)

    def mlp_sublayer(self, h: torch.Tensor) -> torch.Tensor:
        x = self.ln_2(h)
        if self.canon_c is not None:
            x = self.canon_c(x)
        return self.mlp(x)


class ModernGPT(nn.Module):
    """Modernized GPT architecture combining 2025-2026 Tier-1 improvements."""

    supports_fused_loss: bool = True

    def __init__(self, config: ModernGPTConfig, verbose: bool = True) -> None:
        super().__init__()
        self.config = config
        self.embedding = TokenEmbedding(config.vocab_size, config.n_embd, config.dropout)
        self.rope = RotaryEmbedding(
            head_dim=config.n_embd // config.n_head,
            max_seq_len=config.block_size,
            base=config.rope_base,
        )
        self.blocks = nn.ModuleList(
            [ModernGPTBlock(config, layer_idx=i) for i in range(config.n_layer)]
        )

        if config.residual_mode == "attn_res":
            # Block AttnRes (Kimi Mar 2026): 1 mixer per block input + 1 final mixer before ln_f,
            # with shared parameter-free key RMSNorm cached once per block summary.
            self.attn_res_key_norm = RMSNorm(config.n_embd, elementwise_affine=False, use_fused=False)
            self.attn_res_mixers = nn.ModuleList(
                [AttnResMixer(config.n_embd) for _ in range(config.n_layer + 1)]
            )
        elif config.residual_mode == "mhc":
            # Manifold-Constrained Hyper-Connections (DeepSeek Dec 2025): 1 mixer per sublayer
            self.mhc_attn_mixers = nn.ModuleList(
                [
                    MHCSublayerMixer(
                        config.n_embd,
                        n_streams=config.mhc_streams,
                        sinkhorn_iters=config.mhc_sinkhorn_iters,
                    )
                    for _ in range(config.n_layer)
                ]
            )
            self.mhc_mlp_mixers = nn.ModuleList(
                [
                    MHCSublayerMixer(
                        config.n_embd,
                        n_streams=config.mhc_streams,
                        sinkhorn_iters=config.mhc_sinkhorn_iters,
                    )
                    for _ in range(config.n_layer)
                ]
            )
        elif config.residual_mode == "unet_x0":
            self.x0_lambdas = nn.Parameter(torch.full((config.n_layer,), 0.1))
            self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
            self.skip_lambdas = nn.Parameter(torch.zeros(config.n_layer // 2))
        elif config.residual_mode != "standard":
            raise ValueError(f"Unsupported residual_mode: {config.residual_mode}")

        # Optional DeepSeek Engram O(1) hashed N-gram conditional memory at early & mid depth
        if config.use_engram:
            engram_indices = sorted({1, config.n_layer // 2}) if config.n_layer >= 4 else [0]
            self.engram_layers = nn.ModuleDict(
                {
                    str(i): EngramMemoryLayer(
                        n_embd=config.n_embd,
                        num_slots=config.engram_slots,
                        engram_dim=config.engram_dim,
                    )
                    for i in engram_indices
                }
            )
        else:
            self.engram_layers = None

        self.ln_f = RMSNorm(config.n_embd, use_fused=False)
        # Optional P3.1 from-scratch looped middle canvas reinjection parameters
        if config.loop_middle:
            self.loop_step_embed = nn.Embedding(8, config.n_embd)
            self.loop_in_norm = RMSNorm(config.n_embd, use_fused=False)
            self.loop_state_norm = RMSNorm(config.n_embd, use_fused=False)
            self.loop_gate = nn.Linear(2 * config.n_embd, config.n_embd, bias=True)
        else:
            self.loop_step_embed = None
            self.loop_gate = None

        # Optional P3.3 LLM-JEPA latent predictor (predicts h_{t+horizon} from h_t)
        if config.jepa_weight > 0.0:
            self.jepa_pred = nn.Sequential(
                nn.Linear(config.n_embd, config.n_embd, bias=False),
                nn.GELU(),
                nn.Linear(config.n_embd, config.n_embd, bias=False),
            )
        else:
            self.jepa_pred = None

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.loss_fn = CrossEntropyLoss(
            ignore_index=-1,
            z_loss_weight=config.z_loss_weight,
            use_fused=False,
        )
        self.fused_linear_ce = FusedLinearCrossEntropyLoss(
            ignore_index=-1,
            z_loss_weight=config.z_loss_weight,
            chunk_size=config.ce_chunk_size,
            use_fused=config.use_fused_linear_ce,
        )

        if config.tie_weights:
            self.lm_head.weight = self.embedding.token_embedding_weight

        self.apply(self._init_weights)
        # Re-apply specific initializations after global init
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
            elif pn.endswith("c_gate.bias"):
                nn.init.constant_(p, 1.0)
            elif "canon_" in pn and pn.endswith("weight"):
                nn.init.uniform_(p, -0.02, 0.02)
            elif "mhc_" in pn and pn.endswith("proj.weight"):
                nn.init.zeros_(p)
            elif "engram_layers" in pn and pn.endswith("v_proj.weight"):
                nn.init.zeros_(p)

        if verbose:
            print(f"number of parameters: {self.get_num_params() / 1e6:.2f}M")

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.embedding.non_tied_param_count()
        return n_params

    def _run_block_seq(
        self,
        x: torch.Tensor,
        block_indices: range,
        cos: torch.Tensor,
        sin: torch.Tensor,
        idx: torch.Tensor,
        v1: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        for i in block_indices:
            block = self.blocks[i]
            if self.engram_layers is not None and str(i) in self.engram_layers:
                x = x + self.engram_layers[str(i)](x, idx)
            attn_out, v_raw = block.attn_sublayer(x, cos, sin, v1=v1)
            if i == 0 and not block.is_deltanet:
                v1 = v_raw
            x = x + attn_out
            x = x + block.mlp_sublayer(x)
        return x, v1

    def forward_hidden(
        self,
        idx: torch.Tensor,
        *,
        num_loop_steps: int | None = None,
        swap_loop_batch: bool = False,
    ) -> torch.Tensor:
        x0 = self.embedding(idx)
        # Dynamically extend RoPE cache if evaluating beyond training block_size (e.g. T=2048/4096)
        if idx.size(1) > self.rope.cos_cached.size(2):
            self.rope = RotaryEmbedding(
                head_dim=self.config.n_embd // self.config.n_head,
                max_seq_len=idx.size(1),
                base=self.config.rope_base,
            ).to(x0.device)
        cos, sin = self.rope(idx.size(1), x0.dtype)
        v1: torch.Tensor | None = None
        mode = self.config.residual_mode

        if self.config.loop_middle:
            # P3.1 From-Scratch Looped ModernGPT: prelude -> R * middle -> coda
            pre = self.config.loop_prelude
            mid_end = self.config.n_layer - self.config.loop_coda
            h_pre, v1 = self._run_block_seq(x0, range(0, pre), cos, sin, idx, v1)
            if num_loop_steps is not None:
                r_steps = num_loop_steps
            elif self.training:
                r_steps = int(torch.randint(1, self.config.loop_train_max_steps + 1, (1,)).item())
            else:
                r_steps = self.config.loop_eval_steps

            h_state = h_pre
            for step_i in range(r_steps):
                if step_i == 0:
                    h_in = h_pre
                else:
                    s_in = torch.roll(h_state, shifts=1, dims=0) if (swap_loop_batch and h_state.size(0) > 1) else h_state
                    se = self.loop_step_embed.weight[min(step_i, 7)].to(h_pre.dtype)
                    gate = torch.sigmoid(
                        self.loop_gate(torch.cat([self.loop_in_norm(h_pre), self.loop_state_norm(s_in)], dim=-1))
                    )
                    h_in = h_pre + gate * (s_in - h_pre) + 0.1 * se
                h_state, _ = self._run_block_seq(h_in, range(pre, mid_end), cos, sin, idx, v1)
            h_out, _ = self._run_block_seq(h_state, range(mid_end, self.config.n_layer), cos, sin, idx, v1)
            return self.ln_f(h_out)

        if mode == "attn_res":
            # Block AttnRes: cache each block's delta and its normalized key once
            states: list[torch.Tensor] = [x0]
            keys: list[torch.Tensor] = [self.attn_res_key_norm(x0)]
            for i, block in enumerate(self.blocks):
                h = self.attn_res_mixers[i](states, keys)
                engram_delta = None
                if self.engram_layers is not None and str(i) in self.engram_layers:
                    engram_delta = self.engram_layers[str(i)](h, idx)
                    h = h + engram_delta
                attn_out, v_raw = block.attn_sublayer(h, cos, sin, v1=v1)
                if i == 0:
                    v1 = v_raw
                h_mid = h + attn_out
                mlp_out = block.mlp_sublayer(h_mid)
                block_delta = attn_out + mlp_out
                if engram_delta is not None:
                    block_delta = block_delta + engram_delta
                states.append(block_delta)
                keys.append(self.attn_res_key_norm(block_delta))

            x = self.attn_res_mixers[self.config.n_layer](states, keys)
            return self.ln_f(x)

        if mode == "mhc":
            # Multi-stream mHC: replicate x0 across n_streams lanes and mix on Birkhoff polytope
            streams = x0.unsqueeze(2).expand(-1, -1, self.config.mhc_streams, -1).contiguous()
            for i, block in enumerate(self.blocks):
                h_in, h_post_a, h_res_a = self.mhc_attn_mixers[i].read_input(streams)
                if self.engram_layers is not None and str(i) in self.engram_layers:
                    h_in = h_in + self.engram_layers[str(i)](h_in, idx)
                attn_out, v_raw = block.attn_sublayer(h_in, cos, sin, v1=v1)
                if i == 0:
                    v1 = v_raw
                streams = self.mhc_attn_mixers[i].merge_output(streams, attn_out, h_post_a, h_res_a)

                h_mid, h_post_m, h_res_m = self.mhc_mlp_mixers[i].read_input(streams)
                mlp_out = block.mlp_sublayer(h_mid)
                streams = self.mhc_mlp_mixers[i].merge_output(streams, mlp_out, h_post_m, h_res_m)
            return self.ln_f(streams.mean(dim=2))

        x = x0
        skips: list[torch.Tensor] = []
        half = self.config.n_layer // 2
        for i, block in enumerate(self.blocks):
            if mode == "unet_x0":
                x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
                if i >= self.config.n_layer - half and skips:
                    skip_idx = self.config.n_layer - 1 - i
                    x = x + self.skip_lambdas[skip_idx].to(x.dtype) * skips.pop()
            if self.engram_layers is not None and str(i) in self.engram_layers:
                x = x + self.engram_layers[str(i)](x, idx)
            attn_out, v_raw = block.attn_sublayer(x, cos, sin, v1=v1)
            if i == 0:
                v1 = v_raw
            x = x + attn_out
            x = x + block.mlp_sublayer(x)
            if mode == "unet_x0" and i < half:
                skips.append(x)
        return self.ln_f(x)

    def _aux_jepa_sigreg_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Compute optional P3.3 LLM-JEPA future-hidden prediction + SIGReg isotropic covariance loss."""
        aux = torch.tensor(0.0, device=x.device, dtype=torch.float32)
        if self.config.jepa_weight > 0.0 and self.jepa_pred is not None:
            h_k = self.config.jepa_horizon
            if x.size(1) > h_k:
                pred = F.normalize(self.jepa_pred(x[:, :-h_k, :]).float(), p=2, dim=-1)
                tgt = F.normalize(x[:, h_k:, :].detach().float(), p=2, dim=-1)
                jepa_loss = (1.0 - (pred * tgt).sum(dim=-1)).mean()
                aux = aux + self.config.jepa_weight * jepa_loss
        if self.config.sigreg_weight > 0.0:
            # SIGReg: push normalized hidden-state covariance toward isotropic identity (kills rank collapse!)
            xf = x.float().reshape(-1, x.size(-1))
            xf = xf - xf.mean(dim=0, keepdim=True)
            std = xf.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
            xn = xf / std
            cov = (xn.T @ xn) / float(max(1, xn.size(0)))
            eye = torch.eye(cov.size(0), device=x.device, dtype=torch.float32)
            sig_loss = ((cov - eye) ** 2).mean()
            aux = aux + self.config.sigreg_weight * sig_loss
        return aux

    def forward_loss(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Fast training path using chunked Triton linear CE without full logit materialization."""
        x = self.forward_hidden(idx)
        if self.config.use_fused_linear_ce:
            loss = self.fused_linear_ce(x, self.lm_head.weight, targets)
        else:
            logits = self.lm_head(x)
            loss = self.loss_fn(logits, targets)
        if self.training and (self.config.jepa_weight > 0.0 or self.config.sigreg_weight > 0.0):
            loss = loss + self._aux_jepa_sigreg_loss(x)
        return loss

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x = self.forward_hidden(idx)
        if targets is not None:
            if not return_logits and self.config.use_fused_linear_ce:
                loss = self.fused_linear_ce(x, self.lm_head.weight, targets)
                return None, loss
            logits = self.lm_head(x)
            loss = self.loss_fn(logits, targets)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def estimate_mfu(
        self,
        fwdbwd_per_iter: int,
        dt: float,
        peak_flops: float = 312e12,
    ) -> float:
        """Estimate model FLOPs utilization (PaLM Appendix B formula)."""
        n = self.get_num_params()
        cfg = self.config
        l, h, q, t = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * n + 12 * l * h * q * t
        flops_per_iter = flops_per_token * t * fwdbwd_per_iter
        return (flops_per_iter / dt) / peak_flops

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = (
                idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            )
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
