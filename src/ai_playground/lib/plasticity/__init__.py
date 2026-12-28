"""Brain-inspired online plasticity, consistency sensing, and latent recurrence primitives."""

from .metrics import (
    activation_geometry,
    auroc_score,
    effective_rank_matrix,
    fpr_at_tpr,
    participation_ratio,
    pure_ce_and_z,
    safe_ratio,
)
from .fast_memory import (
    FastMemoryConfig,
    FastMemoryState,
    FastMemorySuiteDAdapter,
    SalienceGatedFastMemory,
)
from .recurrent_core import (
    EqualUpdateFlatAdapter,
    RecurrentMiddleCore,
    participation_ratio_guard_loss,
)
from .surprise import LayerConsistencySensor, SurpriseConfig, SurpriseModulator

__all__ = [
    "activation_geometry",
    "auroc_score",
    "effective_rank_matrix",
    "fpr_at_tpr",
    "participation_ratio",
    "pure_ce_and_z",
    "safe_ratio",
    "LayerConsistencySensor",
    "SurpriseConfig",
    "SurpriseModulator",
    "EqualUpdateFlatAdapter",
    "RecurrentMiddleCore",
    "participation_ratio_guard_loss",
    "FastMemoryConfig",
    "FastMemoryState",
    "FastMemorySuiteDAdapter",
    "SalienceGatedFastMemory",
]
