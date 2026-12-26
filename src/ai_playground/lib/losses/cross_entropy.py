from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    """Explicit token-level cross-entropy loss with optional PaLM z-loss and label smoothing.

    Exact math per position (in float32 for numerical stability):
        m        = max_j(z_j)
        log_Z    = m + log(sum_j exp(z_j - m))
        nll      = log_Z - z_y
        z_loss   = z_loss_weight * (log_Z)^2
    """

    def __init__(
        self,
        ignore_index: int = -1,
        z_loss_weight: float = 0.0,
        label_smoothing: float = 0.0,
        use_fused: bool = False,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.z_loss_weight = z_loss_weight
        self.label_smoothing = label_smoothing
        self.use_fused = use_fused

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        flat_logits = logits.view(-1, logits.size(-1))
        flat_targets = targets.view(-1)

        if self.use_fused and self.z_loss_weight == 0.0:
            return F.cross_entropy(
                flat_logits,
                flat_targets,
                ignore_index=self.ignore_index,
                label_smoothing=self.label_smoothing,
            )

        # Compute in float32 for numerical stability under bf16/fp16 autocast
        z = flat_logits.float()
        valid = flat_targets != self.ignore_index
        safe_targets = flat_targets.masked_fill(~valid, 0)

        max_z = z.max(dim=-1, keepdim=True).values
        log_z = max_z.squeeze(-1) + torch.log(torch.exp(z - max_z).sum(dim=-1))
        target_z = z.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
        nll = log_z - target_z

        if self.label_smoothing > 0.0:
            # Uniform smooth component: log_Z - mean_j(z_j)
            smooth_loss = log_z - z.mean(dim=-1)
            loss_per_tok = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        else:
            loss_per_tok = nll

        if self.z_loss_weight > 0.0:
            loss_per_tok = loss_per_tok + self.z_loss_weight * (log_z * log_z)

        valid_f = valid.to(loss_per_tok.dtype)
        return (loss_per_tok * valid_f).sum() / valid_f.sum().clamp_min(1.0)


@torch.no_grad()
def compute_lm_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -1,
    bytes_per_token: float | None = None,
    chunk_size: int = 1024,
) -> dict[str, float]:
    """Compute inspectable LM diagnostics from raw logits and targets.

    Processes tokens in chunks of `chunk_size` so float32 `(N, V)` intermediates
    stay bounded in VRAM even for large vocabularies and batch sizes.

    Returns:
        ce_loss:       mean cross-entropy in nats
        ppl:           perplexity = exp(ce_loss)
        bpb:           bits-per-byte (tokenizer-independent) when bytes_per_token is provided
        top1_acc:      fraction of positions where argmax == target
        top5_acc:      fraction of positions where target is in top-5 logits
        entropy:       mean predictive Shannon entropy H(p) in nats
        mean_log_z_sq: mean (log Z)^2 (tracks logit magnitude drift)
    """
    flat_logits = logits.view(-1, logits.size(-1))
    flat_targets = targets.view(-1)
    valid_mask = flat_targets != ignore_index
    valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return {}

    k = min(5, flat_logits.size(-1))
    ce_sum = 0.0
    entropy_sum = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    log_z_sq_sum = 0.0

    for start in range(0, n_valid, chunk_size):
        idx = valid_idx[start : start + chunk_size]
        z = flat_logits.index_select(0, idx).float()
        y = flat_targets.index_select(0, idx)

        max_z = z.max(dim=-1, keepdim=True).values
        shifted = z - max_z
        exp_z = torch.exp(shifted)
        sum_exp = exp_z.sum(dim=-1, keepdim=True)
        log_sum_exp = torch.log(sum_exp)
        log_z = max_z.squeeze(-1) + log_sum_exp.squeeze(-1)

        target_z = z.gather(dim=-1, index=y.unsqueeze(-1)).squeeze(-1)
        ce_sum += (log_z - target_z).sum().item()

        probs = exp_z / sum_exp
        log_probs = shifted - log_sum_exp
        entropy_sum += -(probs * log_probs).sum().item()

        topk = z.topk(k, dim=-1).indices
        top1_sum += (topk[:, 0] == y).float().sum().item()
        top5_sum += (topk == y.unsqueeze(-1)).any(dim=-1).float().sum().item()
        log_z_sq_sum += (log_z * log_z).sum().item()

    ce_loss = ce_sum / n_valid
    metrics = {
        "ce_loss": ce_loss,
        "ppl": math.exp(min(ce_loss, 20.0)),
        "top1_acc": top1_sum / n_valid,
        "top5_acc": top5_sum / n_valid,
        "entropy": entropy_sum / n_valid,
        "mean_log_z_sq": log_z_sq_sum / n_valid,
    }
    if bytes_per_token is not None and bytes_per_token > 0.0:
        metrics["bpb"] = ce_loss / (math.log(2.0) * bytes_per_token)
    return metrics
