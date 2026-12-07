"""
Hooks for wiring DSADiff into other backbones (DiffCSP, CDVAE, etc.).

Usage pattern (model-agnostic):
  1. Build DatasetDiagnostics / ControlVectorBuilder on your training set.
  2. Instantiate FiLMAdapter or FiLMStack on the target hidden_dim.
  3. Call modulate_hidden() after each message-passing / decoder block.
  4. Use DSADiffPolicy for loss weights and curriculum sampler.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn

from model.dsadiff.control_vector import ControlVectorBuilder, attach_control_to_batch
from model.dsadiff.film_adapter import FiLMAdapter, FiLMStack
from model.dsadiff.training_policy import DSADiffPolicy


class DSADiffBridge(nn.Module):
    """
    Thin wrapper: holds control builder metadata + FiLM stack for any backbone.

    Example (DiffCSP-style decoder block)::

        bridge = DSADiffBridge(control_dim=4, hidden_dim=512, num_layers=6)
        h = bridge.modulate(h, control, layer_idx=0, node2graph=batch.batch)
    """

    def __init__(
        self,
        control_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        policy: Optional[DSADiffPolicy] = None,
    ):
        super().__init__()
        self.control_dim = control_dim
        self.policy = policy or DSADiffPolicy()
        self.film = (
            FiLMStack(num_layers, control_dim, hidden_dim)
            if num_layers > 1
            else None
        )
        self.single_film = FiLMAdapter(control_dim, hidden_dim) if num_layers == 1 else None

    def modulate(
        self,
        h: torch.Tensor,
        control: torch.Tensor,
        *,
        layer_idx: int = 0,
        node2graph: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.film is not None:
            return self.film(h, control, layer_idx, node2graph=node2graph)
        return self.single_film(h, control, node2graph=node2graph)


def batch_control_from_builder(
    builder: ControlVectorBuilder,
    indices,
    dataset_diag,
    device: Optional[torch.device] = None,
):
    return builder.batch_from_indices(indices, dataset_diag, device=device)


__all__ = [
    "DSADiffBridge",
    "ControlVectorBuilder",
    "attach_control_to_batch",
    "FiLMAdapter",
    "FiLMStack",
    "DSADiffPolicy",
    "batch_control_from_builder",
]
