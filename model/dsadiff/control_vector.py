"""
Unified control vector: model-agnostic sample / dataset difficulty descriptor.

Four main axes (ρ and Gini only):
  0  information_density   sample ρ, high = richer structural constraints
  1  gini_imbalance        dataset G, broadcast to every sample
  2  complexity_deficit    1 - ρ, low-density / high-complexity gap
  3  regulated_difficulty  (1 - ρ) × (0.5 + 0.5 G), combined hardness
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from model.dsadiff.diagnostics import DatasetDiagnostics, SampleDiagnostics

CONTROL_DIM = 4


class ControlVectorBuilder:
    """Assemble fixed 4-D control vectors for batches or single samples."""

    def __init__(self, dataset_gini: float, *, normalize: bool = True):
        self.dataset_gini = float(dataset_gini)
        self.normalize = normalize
        self.dim = CONTROL_DIM

    def from_sample_diag(self, diag: SampleDiagnostics) -> np.ndarray:
        rho = float(diag.information_density)
        gini = self.dataset_gini
        complexity_deficit = 1.0 - rho
        regulated_difficulty = complexity_deficit * (0.5 + 0.5 * gini)
        vec = np.array(
            [rho, gini, complexity_deficit, regulated_difficulty],
            dtype=np.float32,
        )
        if self.normalize:
            return np.clip(vec, 0.0, 1.0).astype(np.float32)
        return vec

    def batch_from_indices(
        self,
        indices: Sequence[int],
        dataset_diag: DatasetDiagnostics,
        *,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        vecs = [self.from_sample_diag(dataset_diag.per_sample[i]) for i in indices]
        t = torch.tensor(np.stack(vecs, axis=0), dtype=torch.float32)
        if device is not None:
            t = t.to(device)
        return t

    def batch_from_diagnostics(
        self,
        diags: Sequence[SampleDiagnostics],
        *,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        vecs = [self.from_sample_diag(d) for d in diags]
        t = torch.tensor(np.stack(vecs, axis=0), dtype=torch.float32)
        if device is not None:
            t = t.to(device)
        return t


def attach_control_to_batch(batch, control: torch.Tensor) -> None:
    """Store per-graph control on a PyG batch (shape [num_graphs, dim])."""
    batch.dsadiff = control


def collate_dsadiff(batch) -> Optional[torch.Tensor]:
    """
    Recover per-graph control matrix [num_graphs, dim] from a PyG Batch.

    PyG concatenates 1-D graph attributes along dim 0 into a flat vector of length
    num_graphs * dim; graph-level attrs must be stored as shape [1, dim] per sample.
    """
    if not hasattr(batch, "dsadiff"):
        return None
    ctrl = batch.dsadiff
    n = int(batch.num_graphs)
    if n == 0:
        return None
    if ctrl.dim() == 2 and ctrl.size(0) == n:
        return ctrl
    if ctrl.dim() == 1:
        if ctrl.numel() % n == 0:
            return ctrl.view(n, -1)
        if ctrl.numel() % (n * CONTROL_DIM) == 0:
            return ctrl.view(n, -1)
    if ctrl.dim() == 2 and ctrl.size(0) == 1 and n == 1:
        return ctrl
    raise ValueError(
        f"Cannot reshape dsadiff with shape {tuple(ctrl.shape)} "
        f"for num_graphs={n}"
    )
