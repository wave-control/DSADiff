"""
Triple-path adapter: feature gating + representation calibration + output residual.

  Gate (from z_global):     whether to emphasize this sample
  Calibrate (z_local+z_dyn): h' = (1 + g·γ)⊙h + g·β
  Output (z_dyn+z_local):  Δy = g_out · MLP(z) on coord / lattice heads
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.dsadiff.control_vector import CONTROL_DIM


class TripleDSADiffLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        *,
        mlp_hidden: int = 128,
        global_dim: int = CONTROL_DIM,
        local_dim: int = 0,
        dynamic_dim: int = 0,
    ):
        super().__init__()
        calib_in = local_dim + dynamic_dim

        def _mlp(in_d: int, out_d: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_d, mlp_hidden),
                nn.SiLU(),
                nn.Linear(mlp_hidden, out_d),
            )

        self.gate_mlp = _mlp(global_dim, hidden_dim)
        self.scale_mlp = _mlp(calib_in, hidden_dim)
        self.shift_mlp = _mlp(calib_in, hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        z_global: torch.Tensor,
        z_local: torch.Tensor,
        z_dynamic: torch.Tensor,
        node2graph: torch.Tensor,
    ) -> torch.Tensor:
        zg = z_global[node2graph]
        zc = torch.cat([z_local, z_dynamic], dim=-1)[node2graph]
        g = torch.sigmoid(self.gate_mlp(zg))
        gamma = self.scale_mlp(zc)
        beta = self.shift_mlp(zc)
        return h * (1.0 + g * gamma) + g * beta


class OutputCalibrator(nn.Module):
    """Light residual on denoising outputs."""

    def __init__(
        self,
        *,
        local_dim: int = 0,
        dynamic_dim: int = 0,
        mlp_hidden: int = 64,
    ):
        super().__init__()
        d_in = local_dim + dynamic_dim
        self.coord_delta = nn.Sequential(
            nn.Linear(d_in, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 3),
        )
        self.lattice_delta = nn.Sequential(
            nn.Linear(d_in, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 9),
        )
        self.gate = nn.Sequential(nn.Linear(d_in, mlp_hidden), nn.SiLU(), nn.Linear(mlp_hidden, 1))

    def forward(
        self,
        coord_out: torch.Tensor,
        lattice_out: torch.Tensor,
        z_local: torch.Tensor,
        z_dynamic: torch.Tensor,
        node2graph: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([z_local, z_dynamic], dim=-1)
        g = torch.sigmoid(self.gate(z)).view(-1, 1)
        dc = self.coord_delta(z)[node2graph] * g[node2graph]
        dl = self.lattice_delta(z).view(-1, 3, 3) * g.view(-1, 1, 1)
        return coord_out + dc, lattice_out + dl


class TripleDSADiffStack(nn.Module):
    def __init__(self, num_layers: int, hidden_dim: int, *, mlp_hidden: int = 128, use_output_calibrator: bool = True):
        super().__init__()
        self.layers = nn.ModuleList(
            [TripleDSADiffLayer(hidden_dim, mlp_hidden=mlp_hidden) for _ in range(num_layers)]
        )
        self.output_calibrator = OutputCalibrator() if use_output_calibrator else None

    def forward_layer(
        self,
        h: torch.Tensor,
        z_global: torch.Tensor,
        z_local: torch.Tensor,
        z_dynamic: torch.Tensor,
        layer_idx: int,
        node2graph: torch.Tensor,
    ) -> torch.Tensor:
        return self.layers[layer_idx](h, z_global, z_local, z_dynamic, node2graph)

    def calibrate_outputs(
        self,
        coord_out: torch.Tensor,
        lattice_out: torch.Tensor,
        z_local: torch.Tensor,
        z_dynamic: torch.Tensor,
        node2graph: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.output_calibrator is None:
            return coord_out, lattice_out
        return self.output_calibrator(coord_out, lattice_out, z_local, z_dynamic, node2graph)
