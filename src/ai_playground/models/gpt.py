from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_playground.lib.attention import Attention, CausalSelfAttention
from ai_playground.lib.embeddings import Embedding, GPT2Embedding
from ai_playground.lib.losses import CrossEntropyLoss, LossFn
from ai_playground.lib.mlp import GELUMLP, MLP
from ai_playground.lib.norms import LayerNorm, Norm


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True
    tie_weights: bool = True
    use_flash: bool = True


class GPTBlock(nn.Module):
    """Pre-LN Transformer block composed from pluggable norm, attention, and MLP components."""

    def __init__(
        self,
        norm_fn: Callable[[], Norm],
        attn_fn: Callable[[], Attention],
        mlp_fn: Callable[[], MLP],
    ) -> None:
        super().__init__()
        self.ln_1 = norm_fn()
        self.attn = attn_fn()
        self.ln_2 = norm_fn()
        self.mlp = mlp_fn()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """Modular GPT model matching karpathy/nanoGPT when built with default components."""

    def __init__(
        self,
        config: GPTConfig,
        embedding_fn: Callable[[GPTConfig], Embedding] | None = None,
        norm_fn: Callable[[GPTConfig], Norm] | None = None,
        attn_fn: Callable[[GPTConfig], Attention] | None = None,
        mlp_fn: Callable[[GPTConfig], MLP] | None = None,
        loss_fn: LossFn | None = None,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        embedding_fn = embedding_fn or (
            lambda c: GPT2Embedding(c.vocab_size, c.block_size, c.n_embd, c.dropout)
        )
        norm_fn = norm_fn or (lambda c: LayerNorm(c.n_embd, bias=c.bias))
        attn_fn = attn_fn or (
            lambda c: CausalSelfAttention(
                n_embd=c.n_embd,
                n_head=c.n_head,
                block_size=c.block_size,
                dropout=c.dropout,
                bias=c.bias,
                use_flash=c.use_flash,
            )
        )
        mlp_fn = mlp_fn or (lambda c: GELUMLP(c.n_embd, dropout=c.dropout, bias=c.bias))

        self.embedding = embedding_fn(config)
        self.blocks = nn.ModuleList(
            [
                GPTBlock(
                    norm_fn=lambda: norm_fn(config),
                    attn_fn=lambda: attn_fn(config),
                    mlp_fn=lambda: mlp_fn(config),
                )
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = norm_fn(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.loss_fn = loss_fn or CrossEntropyLoss()

        if config.tie_weights and self.embedding.token_embedding_weight is not None:
            self.lm_head.weight = self.embedding.token_embedding_weight

        # GPT-2 weight init + scaled residual projections (0.02 / sqrt(2 * n_layer))
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        if verbose:
            print(f"number of parameters: {self.get_num_params() / 1e6:.2f}M")

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.embedding.non_tied_param_count()
        return n_params

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = self.loss_fn(logits, targets)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def crop_block_size(self, block_size: int) -> None:
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        if hasattr(self.embedding, "crop_block_size"):
            self.embedding.crop_block_size(block_size)
        for block in self.blocks:
            if hasattr(block.attn, "crop_block_size"):
                block.attn.crop_block_size(block_size)

    def estimate_mfu(
        self,
        fwdbwd_per_iter: int,
        dt: float,
        peak_flops: float = 312e12,
    ) -> float:
        """Estimate model FLOPs utilization (PaLM Appendix B formula, default A100 bf16 peak)."""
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
