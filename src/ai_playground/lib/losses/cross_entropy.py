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
) -> dict[str, float]:
    """Compute inspectable LM diagnostics from raw logits and targets.

    Returns:
        ce_loss:       mean cross-entropy in nats
        ppl:           perplexity = exp(ce_loss)
        bpb:           bits-per-byte (tokenizer-independent) when bytes_per_token is provided
        top1_acc:      fraction of positions where argmax == target
        top5_acc:      fraction of positions where target is in top-5 logits
        entropy:       mean predictive Shannon entropy H(p) in nats
        mean_log_z_sq: mean (log Z)^2 (tracks logit magnitude drift)
    """
    z = logits.view(-1, logits.size(-1)).float()
    y = targets.view(-1)
    valid = y != ignore_index
    z = z[valid]
    y = y[valid]
    if z.numel() == 0:
        return {}

    max_z = z.max(dim=-1, keepdim=True).values
    shifted = z - max_z
    exp_z = torch.exp(shifted)
    sum_exp = exp_z.sum(dim=-1, keepdim=True)
    log_z = max_z.squeeze(-1) + torch.log(sum_exp.squeeze(-1))

    target_z = z.gather(dim=-1, index=y.unsqueeze(-1)).squeeze(-1)
    ce_loss = (log_z - target_z).mean().item()

    probs = exp_z / sum_exp
    log_probs = shifted - torch.log(sum_exp)
    entropy = -(probs * log_probs).sum(dim=-1).mean().item()

    k = min(5, z.size(-1))
    topk = z.topk(k, dim=-1).indices
    top1_acc = (topk[:, 0] == y).float().mean().item()
    top5_acc = (topk == y.unsqueeze(-1)).any(dim=-1).float().mean().item()
    mean_log_z_sq = (log_z * log_z).mean().item()

    metrics = {
        "ce_loss": ce_loss,
        "ppl": math.exp(min(ce_loss, 20.0)),
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "entropy": entropy,
        "mean_log_z_sq": mean_log_z_sq,
    }
    if bytes_per_token is not None and bytes_per_token > 0.0:
        metrics["bpb"] = ce_loss / (math.log(2.0) * bytes_per_token)
    return metrics
