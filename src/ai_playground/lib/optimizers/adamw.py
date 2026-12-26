from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn as nn


class ExplicitAdamW(torch.optim.Optimizer):
    """Self-contained AdamW with decoupled weight decay (Loshchilov & Hutter, 2017).

    Step equations for each parameter p with gradient g:
        p <- p * (1 - lr * weight_decay)
        m <- beta1 * m + (1 - beta1) * g
        v <- beta2 * v + (1 - beta2) * g^2
        m_hat = m / (1 - beta1^t)
        v_hat = v / (1 - beta2^t)
        p <- p - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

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

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step
                step_size = lr / bias_correction1
                denom = (v.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                p.addcdiv_(m, denom, value=-step_size)

        return loss


@dataclass
class AdamWBuilder:
    """nanoGPT AdamW builder: decays 2D+ weight tensors, skips decay on 1D biases/norms.

    Set `use_fused=False` to run our ExplicitAdamW step equations directly.
    """

    learning_rate: float = 1e-3
    weight_decay: float = 1e-1
    betas: tuple[float, float] = (0.9, 0.99)
    eps: float = 1e-8
    use_fused: bool = True
    verbose: bool = True

    def build(self, model: nn.Module, device_type: str) -> torch.optim.Optimizer:
        param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": self.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        run_fused = self.use_fused and fused_available and device_type == "cuda"
        if self.verbose:
            n_decay = sum(p.numel() for p in decay_params)
            n_nodecay = sum(p.numel() for p in nodecay_params)
            print(f"num decayed parameter tensors: {len(decay_params)}, with {n_decay:,} parameters")
            print(
                f"num non-decayed parameter tensors: {len(nodecay_params)}, with {n_nodecay:,} parameters"
            )
            print(f"optimizer: {'torch.optim.AdamW(fused=True)' if run_fused else 'ExplicitAdamW'}")

        if run_fused:
            return torch.optim.AdamW(
                optim_groups,
                lr=self.learning_rate,
                betas=self.betas,
                eps=self.eps,
                fused=True,
            )
        return ExplicitAdamW(
            optim_groups,
            lr=self.learning_rate,
            betas=self.betas,
            eps=self.eps,
        )
