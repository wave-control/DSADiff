"""
Training policies driven by information density (ρ) and dataset Gini (G).

  1. Sample reweighting — upweight low-ρ samples; scale by dataset imbalance G
  2. Curriculum learning — high-ρ (dense) samples first; stricter when G is high
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Sampler

from model.dsadiff.diagnostics import DatasetDiagnostics, SampleDiagnostics


def gini_scale(dataset_gini: float) -> float:
    """Map dataset Gini to a multiplicative factor in [0.5, 1.0]."""
    return 0.5 + 0.5 * float(np.clip(dataset_gini, 0.0, 1.0))


def per_sample_loss_weights(
    diags: Sequence[SampleDiagnostics],
    dataset_gini: float,
    *,
    density_power: float = 1.0,
    gini_power: float = 1.0,
    eps: float = 0.1,
) -> np.ndarray:
    """
    Higher weight for low information density; amplified when dataset Gini is high.
    Returns normalized weights with mean 1.
    """
    g_term = gini_scale(dataset_gini) ** gini_power
    w = np.empty(len(diags), dtype=np.float64)
    for i, d in enumerate(diags):
        density_term = (1.0 / (d.information_density + eps)) ** density_power
        w[i] = density_term * g_term
    w /= w.mean()
    return w.astype(np.float32)


@dataclass
class DSADiffPolicy:
    """Hyperparameters for ρ/Gini-driven reweighting and curriculum."""

    reweight: bool = True
    density_power: float = 1.0
    gini_power: float = 1.0
    curriculum: bool = True
    curriculum_warmup_epochs: float = 0.30
    dataset_gini: float = field(default=0.0, repr=False)

    def loss_weights(
        self,
        dataset_diag: DatasetDiagnostics,
        epoch: Optional[int] = None,
        max_epochs: Optional[int] = None,
    ) -> np.ndarray:
        del epoch, max_epochs
        if not self.reweight:
            return np.ones(len(dataset_diag.per_sample), dtype=np.float32)
        gini = self.dataset_gini if self.dataset_gini > 0 else dataset_diag.gini
        return per_sample_loss_weights(
            dataset_diag.per_sample,
            gini,
            density_power=self.density_power,
            gini_power=self.gini_power,
        )

    def curriculum_keep_probability(
        self,
        epoch: int,
        max_epochs: int,
        diag: SampleDiagnostics,
        dataset_gini: Optional[float] = None,
    ) -> float:
        if not self.curriculum:
            return 1.0
        gini = dataset_gini if dataset_gini is not None else self.dataset_gini
        progress = min(1.0, epoch / max(max_epochs * self.curriculum_warmup_epochs, 1))
        easiness = diag.information_density
        threshold = (1.0 - progress) * (0.7 + 0.3 * float(np.clip(gini, 0.0, 1.0)))
        if easiness >= threshold:
            return 1.0
        margin = 0.15
        return float(np.clip((easiness - threshold + margin) / margin, 0.0, 1.0))


class CurriculumSampler(Sampler[int]):
    """Epoch-dependent subsample: prefer high-ρ samples early; stricter when G is high."""

    def __init__(
        self,
        dataset_diag: DatasetDiagnostics,
        policy: DSADiffPolicy,
        epoch: int,
        max_epochs: int,
        num_samples: Optional[int] = None,
        seed: int = 0,
    ):
        self.diag = dataset_diag
        self.policy = policy
        self.epoch = epoch
        self.max_epochs = max_epochs
        self.num_samples = num_samples or len(dataset_diag.per_sample)
        self.seed = seed
        self._rng = np.random.RandomState(seed + epoch)

    def __iter__(self):
        n = len(self.diag.per_sample)
        gini = self.policy.dataset_gini if self.policy.dataset_gini > 0 else self.diag.gini
        probs = np.array(
            [
                self.policy.curriculum_keep_probability(
                    self.epoch, self.max_epochs, self.diag.per_sample[i], gini
                )
                for i in range(n)
            ],
            dtype=np.float64,
        )
        probs = np.clip(probs, 1e-3, 1.0)
        probs /= probs.sum()
        chosen = self._rng.choice(n, size=self.num_samples, replace=True, p=probs)
        return iter(chosen.tolist())

    def __len__(self) -> int:
        return self.num_samples


def weighted_graph_loss(
    per_graph_loss: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """per_graph_loss: [B], weights: [B] normalized."""
    w = weights / weights.sum().clamp_min(1e-8) * weights.numel()
    return (per_graph_loss * w).mean()
