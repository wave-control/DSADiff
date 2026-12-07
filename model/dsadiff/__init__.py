"""
DSADiff: cross-model difficulty diagnostics + FiLM adapter + training policies.

Designed to plug into graph / diffusion backbones without modifying
their core architectures. Enable via --use_dsadiff in train.py.
"""

from model.dsadiff.diagnostics import (
    DatasetDiagnostics,
    compute_sample_diagnostics,
    gini_coefficient,
    sample_information_density,
)
from model.dsadiff.control_vector import (
    CONTROL_DIM,
    ControlVectorBuilder,
    collate_dsadiff,
)
from model.dsadiff.film_adapter import FiLMAdapter, FiLMStack
from model.dsadiff.training_policy import (
    DSADiffPolicy,
    CurriculumSampler,
    per_sample_loss_weights,
)

__all__ = [
    "DatasetDiagnostics",
    "compute_sample_diagnostics",
    "gini_coefficient",
    "sample_information_density",
    "CONTROL_DIM",
    "ControlVectorBuilder",
    "collate_dsadiff",
    "FiLMAdapter",
    "FiLMStack",
    "DSADiffPolicy",
    "CurriculumSampler",
    "per_sample_loss_weights",
]
