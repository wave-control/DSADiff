"""
Learnable frequency-bucket difficulty calibration.

Maps fixed composition-count buckets to a scalar difficulty prior d_f in [0, 1],
allowing the model to learn non-monotonic frequency–difficulty relations
(e.g. higher frequency ⇒ harder on MP-20).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.dsadiff.diagnostics import NUM_FREQ_BUCKETS


class FrequencyCalibrator(nn.Module):
    """Embedding + MLP: bucket id → learnable difficulty d_f ∈ (0, 1)."""

    def __init__(
        self,
        num_buckets: int = NUM_FREQ_BUCKETS,
        embed_dim: int = 16,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.num_buckets = num_buckets
        self.embed = nn.Embedding(num_buckets, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, bucket_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bucket_ids: [B] long tensor of bucket indices in [0, num_buckets)
        Returns:
            d_f: [B] difficulty in (0, 1)
        """
        emb = self.embed(bucket_ids.clamp(0, self.num_buckets - 1))
        return torch.sigmoid(self.mlp(emb).squeeze(-1))
