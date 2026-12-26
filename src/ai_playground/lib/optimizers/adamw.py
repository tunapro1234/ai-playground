import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn

from .base import OptimizerBuilder


@dataclass
class AdamWBuilder(OptimizerBuilder):
    """nanoGPT AdamW: decays 2D+ weight tensors, skips decay on 1D biases/norms, uses fused on CUDA."""

    learning_rate: float = 1e-3
    weight_decay: float = 1e-1
    betas: tuple[float, float] = (0.9, 0.99)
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
        use_fused = fused_available and device_type == "cuda"
        extra_args = {"fused": True} if use_fused else {}
        if self.verbose:
            n_decay = sum(p.numel() for p in decay_params)
            n_nodecay = sum(p.numel() for p in nodecay_params)
            print(f"num decayed parameter tensors: {len(decay_params)}, with {n_decay:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {n_nodecay:,} parameters")
            print(f"using fused AdamW: {use_fused}")
        return torch.optim.AdamW(optim_groups, lr=self.learning_rate, betas=self.betas, **extra_args)
