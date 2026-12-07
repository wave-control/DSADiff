"""
Complexity regulation: map (ρ, Gini) → intervention strengths.

Optimizes the data–model interaction (who needs stronger FiLM modulation), not internal architecture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from model.dsadiff.control_vector import CONTROL_DIM


@dataclass
class RegulationConfig:
    gini_ref: float = 0.25
    easy_rho_threshold: float = 0.55


def regulation_need(
    control: torch.Tensor,
    dataset_gini: float,
    cfg: Optional[RegulationConfig] = None,
) -> torch.Tensor:
    """
    Per-graph intervention need in [0, 1].
    High when: low ρ, high dataset Gini, high regulated_difficulty.
    Low for high-ρ samples → minimal intervention.
    """
    cfg = cfg or RegulationConfig()
    rho = control[:, 0].clamp(0.0, 1.0)
    difficulty = control[:, 3].clamp(0.0, 1.0) if control.size(-1) > 3 else (1.0 - rho)

    gini_scale = float(min(1.0, dataset_gini / max(cfg.gini_ref, 1e-6)))
    raw = 0.55 * (1.0 - rho) + 0.45 * difficulty
    need = raw * (0.55 + 0.45 * gini_scale)

    easy = rho >= cfg.easy_rho_threshold
    need = need * (~easy).float()
    return need.clamp(0.0, 1.0)
