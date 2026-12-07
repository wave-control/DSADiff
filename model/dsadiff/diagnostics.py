"""
Input-side diagnostics for crystal structure learning.

Primary signals:
  - information_density ρ (sample): effective structural constraint strength
  - gini_imbalance G (dataset): composition-class frequency imbalance
"""

from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8
MAX_ATOMS_REF = 200.0


def gini_coefficient(counts: np.ndarray) -> float:
    """Gini on non-negative class counts (0 = perfectly balanced)."""
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts > 0]
    if counts.size == 0:
        return 0.0
    counts = np.sort(counts)
    n = counts.size
    cum = np.cumsum(counts)
    if cum[-1] <= 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * counts) / (n * cum[-1])) - (n + 1.0) / n)


def _element_entropy(atom_types: np.ndarray) -> Tuple[float, float]:
    """Return (entropy, max_entropy) over occupied element types."""
    atom_types = np.asarray(atom_types, dtype=np.int64).ravel()
    atom_types = atom_types[atom_types > 0]
    if atom_types.size == 0:
        return 0.0, 1.0
    _, counts = np.unique(atom_types, return_counts=True)
    p = counts.astype(np.float64) / counts.sum()
    h = float(-np.sum(p * np.log(p + EPS)))
    h_max = float(np.log(len(p))) if len(p) > 1 else 1.0
    return h, max(h_max, EPS)


def _local_geometry_complexity(frac_coords: np.ndarray) -> float:
    """
    Proxy for local geometric diversity: coefficient of variation of
    pairwise minimum-image fractional distances (O(n^2), capped at n=64).
    """
    frac = np.asarray(frac_coords, dtype=np.float64)
    n = frac.shape[0]
    if n < 2:
        return 0.0
    if n > 64:
        idx = np.random.choice(n, 64, replace=False)
        frac = frac[idx]
        n = frac.shape[0]
    diff = frac[:, None, :] - frac[None, :, :]
    diff = diff - np.round(diff)
    dist = np.linalg.norm(diff, axis=-1)
    triu = dist[np.triu_indices(n, k=1)]
    if triu.size == 0:
        return 0.0
    mu = float(triu.mean())
    if mu < EPS:
        return 0.0
    return float(np.clip(triu.std() / mu, 0.0, 3.0) / 3.0)


def sample_information_density(
    atom_types: np.ndarray,
    num_atoms: int,
    frac_coords: Optional[np.ndarray] = None,
    *,
    w_entropy: float = 0.40,
    w_size: float = 0.35,
    w_local: float = 0.25,
) -> float:
    """
    Sample-level information density in [0, 1].
    Higher => richer compositional + size + local geometric constraints.
    """
    h, h_max = _element_entropy(atom_types)
    h_norm = h / h_max

    n = max(int(num_atoms), 1)
    n_norm = float(np.log(n + 1.0) / np.log(MAX_ATOMS_REF + 1.0))
    n_norm = float(np.clip(n_norm, 0.0, 1.0))

    if frac_coords is not None:
        g_norm = _local_geometry_complexity(frac_coords)
    else:
        g_norm = 0.5 * h_norm

    rho = w_entropy * h_norm + w_size * n_norm + w_local * g_norm
    return float(np.clip(rho, 0.0, 1.0))


def structural_class_id(atom_types: np.ndarray) -> str:
    """Composition signature used as a structural 'class' for imbalance stats."""
    atom_types = np.asarray(atom_types, dtype=np.int64).ravel()
    uniq = tuple(sorted(int(z) for z in np.unique(atom_types) if z > 0))
    return "|".join(map(str, uniq)) if uniq else "empty"


@dataclass
class SampleDiagnostics:
    information_density: float
    element_entropy: float
    num_atoms_norm: float
    local_geometry_complexity: float
    class_id: str
    class_frequency: float
    class_rarity: float


def compute_sample_diagnostics(
    atom_types: np.ndarray,
    num_atoms: int,
    frac_coords: Optional[np.ndarray] = None,
    class_frequency: float = 1.0,
) -> SampleDiagnostics:
    h, h_max = _element_entropy(atom_types)
    h_norm = h / h_max
    n_norm = float(np.clip(np.log(max(num_atoms, 1) + 1.0) / np.log(MAX_ATOMS_REF + 1.0), 0.0, 1.0))
    local_c = _local_geometry_complexity(frac_coords) if frac_coords is not None else 0.5 * h_norm
    rho = sample_information_density(atom_types, num_atoms, frac_coords)
    freq = max(class_frequency, EPS)
    rarity = 1.0 / freq  # normalized across dataset in DatasetDiagnostics.build_from_cached_data
    return SampleDiagnostics(
        information_density=rho,
        element_entropy=h_norm,
        num_atoms_norm=n_norm,
        local_geometry_complexity=local_c,
        class_id=structural_class_id(atom_types),
        class_frequency=freq,
        class_rarity=rarity,
    )


@dataclass
class DatasetDiagnostics:
    """Precomputed dataset-level and per-sample diagnostics."""

    gini: float
    class_counts: Dict[str, int]
    per_sample: List[SampleDiagnostics]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "DatasetDiagnostics":
        with open(path, "rb") as f:
            return pickle.load(f)

    @classmethod
    def build_from_cached_data(
        cls,
        cached_data: Sequence[Dict[str, Any]],
        *,
        cache_path: Optional[str] = None,
        seed: int = 0,
    ) -> "DatasetDiagnostics":
        if cache_path and os.path.exists(cache_path):
            return cls.load(cache_path)

        rng = np.random.RandomState(seed)
        class_counts: Dict[str, int] = {}
        raw: List[Tuple[np.ndarray, int, Optional[np.ndarray], str]] = []

        for item in cached_data:
            frac_coords, atom_types, _, _, _, _, num_atoms = item["graph_arrays"]
            atom_types = np.asarray(atom_types, dtype=np.int64)
            frac_coords = np.asarray(frac_coords, dtype=np.float64)
            cid = structural_class_id(atom_types)
            class_counts[cid] = class_counts.get(cid, 0) + 1
            raw.append((atom_types, int(num_atoms), frac_coords, cid))

        counts_arr = np.array(list(class_counts.values()), dtype=np.float64)
        gini = gini_coefficient(counts_arr)
        n_samples = len(raw)

        per_sample: List[SampleDiagnostics] = []
        rarity_vals: List[float] = []
        for atom_types, num_atoms, frac_coords, cid in raw:
            freq = class_counts[cid] / n_samples
            diag = compute_sample_diagnostics(atom_types, num_atoms, frac_coords, class_frequency=freq)
            rarity_vals.append(1.0 / max(freq, EPS))
            per_sample.append(diag)

        # Normalize class_rarity to [0, 1] across dataset
        rarity_arr = np.array(rarity_vals, dtype=np.float64)
        r_min, r_max = rarity_arr.min(), rarity_arr.max()
        denom = max(r_max - r_min, EPS)
        for i, d in enumerate(per_sample):
            r_norm = float((rarity_arr[i] - r_min) / denom)
            per_sample[i] = SampleDiagnostics(
                information_density=d.information_density,
                element_entropy=d.element_entropy,
                num_atoms_norm=d.num_atoms_norm,
                local_geometry_complexity=d.local_geometry_complexity,
                class_id=d.class_id,
                class_frequency=d.class_frequency,
                class_rarity=r_norm,
            )

        out = cls(gini=gini, class_counts=class_counts, per_sample=per_sample)
        if cache_path:
            out.save(cache_path)
        return out
