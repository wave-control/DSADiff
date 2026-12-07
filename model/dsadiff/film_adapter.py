"""
Lightweight FiLM adapter: h' = (1 + g * gamma) * h + g * beta

g, gamma, beta are produced by small MLPs from the unified control vector.
Does not modify backbone weights when disabled (identity path).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FiLMAdapter(nn.Module):
    """Per-layer or single-point feature modulation from control vector."""

    def __init__(
        self,
        control_dim: int,
        hidden_dim: int,
        *,
        mlp_hidden: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.control_dim = control_dim
        self.hidden_dim = hidden_dim

        def _head(out_dim: int) -> nn.Module:
            return nn.Sequential(
                nn.Linear(control_dim, mlp_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, out_dim),
            )

        self.gate_mlp = _head(hidden_dim)
        self.scale_mlp = _head(hidden_dim)
        self.shift_mlp = _head(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        control: torch.Tensor,
        node2graph=None,
    ) -> torch.Tensor:
        """
        Args:
            h: [N, hidden_dim] node features or [B, hidden_dim] graph features
            control: [B, control_dim] per-graph control
            node2graph: maps each row of h to graph index (required if h is per-node)
        """
        if node2graph is not None:
            control = control[node2graph]

        g = torch.sigmoid(self.gate_mlp(control))
        gamma = self.scale_mlp(control)
        beta = self.shift_mlp(control)
        return h * (1.0 + g * gamma) + g * beta


class FiLMStack(nn.Module):
    """One FiLM adapter per decoder layer (optional)."""

    def __init__(
        self,
        num_layers: int,
        control_dim: int,
        hidden_dim: int,
        *,
        mlp_hidden: int = 128,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                FiLMAdapter(control_dim, hidden_dim, mlp_hidden=mlp_hidden)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        h: torch.Tensor,
        control: torch.Tensor,
        layer_idx: int,
        node2graph: torch.Tensor,
    ) -> torch.Tensor:
        return self.layers[layer_idx](h, control, node2graph=node2graph)
