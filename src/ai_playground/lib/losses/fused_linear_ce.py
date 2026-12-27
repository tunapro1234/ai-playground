"""Fused chunked linear + cross-entropy + PaLM z-loss with explicit Triton kernel.

Avoids materializing the full `(B * T, V)` logit tensor in HBM by processing tokens in
chunks of `chunk_size` and fusing softmax + NLL + z-loss + in-place d_logits inside one
online Triton kernel per chunk.

Exact per-token math:
    z       = h @ W^T (+ b)
    log_Z   = log(sum_j exp(z_j))
    loss_i  = (log_Z - z_{y_i}) + z_loss_weight * (log_Z)^2
    dL/dz_j = (softmax(z)_j * (1 + 2 * z_loss_weight * log_Z) - 1[j == y_i]) / N_valid
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _ce_zloss_fwd_bwd_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        stride_row,
        n_cols,
        ignore_index,
        z_loss_weight,
        inv_n_valid,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Compute per-row CE + z-loss and overwrite logits row in-place with dL/dlogits."""
        row_idx = tl.program_id(0)
        row_ptr = logits_ptr + row_idx * stride_row
        target = tl.load(targets_ptr + row_idx).to(tl.int64)

        if target == ignore_index:
            tl.store(losses_ptr + row_idx, 0.0)
            for off in range(0, n_cols, BLOCK_SIZE):
                cols = off + tl.arange(0, BLOCK_SIZE)
                mask = cols < n_cols
                tl.store(row_ptr + cols, 0.0, mask=mask)
            return

        # Pass 1: online max and sum(exp(z - max)) across vocab chunks
        m = -float("inf")
        d = 0.0
        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            z = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            block_m = tl.max(z, axis=0)
            new_m = tl.maximum(m, block_m)
            d = d * tl.exp(m - new_m) + tl.sum(tl.exp(z - new_m), axis=0)
            m = new_m

        log_z = m + tl.log(d)
        target_z = tl.load(row_ptr + target).to(tl.float32)
        nll = log_z - target_z
        loss = nll + z_loss_weight * log_z * log_z
        tl.store(losses_ptr + row_idx, loss)

        # Pass 2: write exact gradient dL/dz_j in-place
        # d(nll + w * log_z^2) / dz_j = p_j * (1 + 2 * w * log_z) - 1[j == target]
        prob_scale = 1.0 + 2.0 * z_loss_weight * log_z
        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            z = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            p = tl.exp(z - log_z)
            grad = p * prob_scale
            grad = tl.where(cols == target, grad - 1.0, grad)
            grad = grad * inv_n_valid
            tl.store(row_ptr + cols, grad, mask=mask)


def _triton_ce_zloss_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float,
    inv_n_valid: float,
) -> torch.Tensor:
    """In-place fused CE + z-loss forward + gradient on a `(M, V)` CUDA tensor."""
    n_rows, n_cols = logits.shape
    losses = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
    block_size = min(4096, triton.next_power_of_2(n_cols))
    _ce_zloss_fwd_bwd_kernel[(n_rows,)](
        logits,
        targets,
        losses,
        logits.stride(0),
        n_cols,
        ignore_index,
        float(z_loss_weight),
        float(inv_n_valid),
        BLOCK_SIZE=block_size,
        num_warps=8 if block_size >= 2048 else 4,
    )
    return losses.sum()


def _explicit_ce_zloss_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    z_loss_weight: float,
    inv_n_valid: float,
) -> torch.Tensor:
    """Explicit PyTorch reference matching `_triton_ce_zloss_inplace` numerically."""
    z = logits.float()
    valid = targets != ignore_index
    safe_targets = targets.masked_fill(~valid, 0)

    max_z = z.max(dim=-1, keepdim=True).values
    shifted = z - max_z
    exp_z = torch.exp(shifted)
    sum_exp = exp_z.sum(dim=-1, keepdim=True)
    log_z = max_z.squeeze(-1) + torch.log(sum_exp.squeeze(-1))
    target_z = z.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    nll = log_z - target_z
    loss_per_tok = nll + z_loss_weight * (log_z * log_z)
    valid_f = valid.to(loss_per_tok.dtype)
    total_loss = (loss_per_tok * valid_f).sum()

    probs = exp_z / sum_exp
    prob_scale = (1.0 + 2.0 * z_loss_weight * log_z).unsqueeze(-1)
    grad = probs * prob_scale
    row_idx = torch.arange(z.size(0), device=z.device)
    grad[row_idx, safe_targets] -= 1.0
    grad.mul_(valid_f.unsqueeze(-1) * inv_n_valid)
    logits.copy_(grad.to(logits.dtype))
    return total_loss


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Chunked `linear -> CE + z-loss` computing exact `dh` and `dW` without full logits."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        z_loss_weight: float,
        chunk_size: int,
        use_fused: bool,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        hidden_2d = hidden.reshape(-1, orig_shape[-1])
        targets_1d = targets.reshape(-1)
        n_tokens = hidden_2d.size(0)

        n_valid = int((targets_1d != ignore_index).sum().item())
        if n_valid == 0:
            ctx.save_for_backward(
                torch.zeros_like(hidden_2d),
                torch.zeros_like(weight),
            )
            ctx.orig_shape = orig_shape
            return hidden.new_zeros((), dtype=torch.float32)

        inv_n_valid = 1.0 / float(n_valid)
        run_triton = use_fused and _TRITON_AVAILABLE and hidden.is_cuda

        # Use autocast dtype if active on CUDA, otherwise match hidden dtype
        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (hidden.is_cuda and torch.is_autocast_enabled("cuda"))
            else hidden.dtype
        )
        w_compute = weight.to(compute_dtype)

        # Keep in-place dL/dlogits well inside float16 normal range [6e-5, 65504] before GEMM:
        # for V=50304, uniform p_j ~= 2e-5; scaling by grad_scale=64 puts p_j*64 ~= 1.3e-3
        # and max target grad ~= 64, preventing float16 underflow of softmax repulsion terms.
        grad_scale = 64.0 if compute_dtype == torch.float16 else inv_n_valid
        post_scale = inv_n_valid / grad_scale

        grad_hidden = torch.empty_like(hidden_2d)
        grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        loss_acc = torch.zeros((), device=hidden.device, dtype=torch.float32)

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_chunk = hidden_2d[start:end].to(compute_dtype)
            t_chunk = targets_1d[start:end]

            # (chunk, V) materialized only for this chunk
            logits_chunk = F.linear(h_chunk, w_compute).contiguous()
            if run_triton:
                chunk_loss = _triton_ce_zloss_inplace(
                    logits_chunk, t_chunk, ignore_index, z_loss_weight, grad_scale
                )
            else:
                chunk_loss = _explicit_ce_zloss_inplace(
                    logits_chunk, t_chunk, ignore_index, z_loss_weight, grad_scale
                )
            loss_acc = loss_acc + chunk_loss

            # logits_chunk now holds (grad_scale * dL/dlogits_chunk) in compute_dtype
            dh_chunk = (logits_chunk @ w_compute).float() * post_scale
            grad_hidden[start:end] = dh_chunk.to(grad_hidden.dtype)
            grad_weight.add_((logits_chunk.T @ h_chunk).float(), alpha=post_scale)

        loss = loss_acc * inv_n_valid
        ctx.save_for_backward(grad_hidden, grad_weight.to(weight.dtype))
        ctx.orig_shape = orig_shape
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_hidden, grad_weight = ctx.saved_tensors
        scale = grad_output.to(grad_hidden.dtype)
        return (
            (grad_hidden * scale).view(ctx.orig_shape),
            grad_weight * grad_output.to(grad_weight.dtype),
            None,
            None,
            None,
            None,
            None,
        )


class FusedLinearCrossEntropyLoss(nn.Module):
    """Chunked fused linear projection + cross-entropy + PaLM z-loss.

    Set `use_fused=False` to run the exact same chunked math via explicit PyTorch ops.
    """

    def __init__(
        self,
        ignore_index: int = -1,
        z_loss_weight: float = 0.0,
        chunk_size: int = 1024,
        use_fused: bool = True,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.z_loss_weight = z_loss_weight
        self.chunk_size = chunk_size
        self.use_fused = use_fused

    @torch.compiler.disable
    def forward(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return _ChunkedLinearCrossEntropyFn.apply(
            hidden,
            weight,
            targets,
            self.ignore_index,
            self.z_loss_weight,
            self.chunk_size,
            self.use_fused,
        )
