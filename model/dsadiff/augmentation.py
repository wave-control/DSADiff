"""
Information augmentation for low-density samples (physics-preserving).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np
import torch


def _wrap_frac(frac: np.ndarray) -> np.ndarray:
    return frac - np.floor(frac)


def symmetry_equiv_perturb(
    frac_coords: np.ndarray,
    rng: np.random.RandomState,
    max_shift: float = 0.02,
) -> np.ndarray:
    """Random global fractional shift (periodic boundary)."""
    shift = rng.uniform(-max_shift, max_shift, size=3)
    return _wrap_frac(frac_coords + shift)


def local_geometry_perturb(
    frac_coords: np.ndarray,
    rng: np.random.RandomState,
    sigma: float = 0.01,
    max_atoms_perturb: int = 8,
) -> np.ndarray:
    """Light independent jitter on a subset of atoms."""
    out = frac_coords.copy()
    n = out.shape[0]
    k = min(max_atoms_perturb, n)
    idx = rng.choice(n, size=k, replace=False)
    out[idx] = _wrap_frac(out[idx] + rng.normal(0, sigma, size=(k, 3)))
    return out


def augment_cached_item(
    item: Dict[str, Any],
    rng: np.random.RandomState,
    *,
    symmetry: bool = True,
    local: bool = True,
) -> Dict[str, Any]:
    """Return a shallow copy with perturbed graph_arrays (structure unchanged in types)."""
    item = copy.copy(item)
    frac, atom_types, lengths, angles, edge_indices, to_jimages, num_atoms = item["graph_arrays"]
    frac = np.asarray(frac, dtype=np.float64)
    if symmetry:
        frac = symmetry_equiv_perturb(frac, rng)
    if local:
        frac = local_geometry_perturb(frac, rng)
    item["graph_arrays"] = (
        frac.astype(np.float32),
        atom_types,
        lengths,
        angles,
        edge_indices,
        to_jimages,
        num_atoms,
    )
    return item


class InformationAugmentor:
    """Apply augmentation with probability inversely related to information density."""

    def __init__(self, prob_base: float = 0.15, prob_max: float = 0.55):
        self.prob_base = prob_base
        self.prob_max = prob_max

    def augment_probability(self, information_density: float) -> float:
        return float(self.prob_base + (self.prob_max - self.prob_base) * (1.0 - information_density))

    def maybe_augment(
        self,
        item: Dict[str, Any],
        information_density: float,
        rng: np.random.RandomState,
    ) -> Dict[str, Any]:
        p = self.augment_probability(information_density)
        if rng.rand() < p:
            return augment_cached_item(item, rng)
        return item
