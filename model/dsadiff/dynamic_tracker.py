"""
Layer-3 diagnostics: training-aware dynamic difficulty (EMA denoising error, uncertainty).
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

EPS = 1e-8


@dataclass
class DynamicSignalTracker:
    """
    Per-sample EMA of denoising loss and uncertainty proxy.

    uncertainty_i ≈ sqrt(EMA[(L_i - EMA[L_i])^2]) / (EMA[L_i] + eps)
    """

    num_samples: int
    ema_decay: float = 0.99
    error_ema: np.ndarray = field(init=False)
    sq_error_ema: np.ndarray = field(init=False)

    def __post_init__(self):
        self.error_ema = np.zeros(self.num_samples, dtype=np.float64)
        self.sq_error_ema = np.zeros(self.num_samples, dtype=np.float64)

    def update(self, sample_ids: Sequence[int], losses: Sequence[float]) -> None:
        for sid, loss in zip(sample_ids, losses):
            sid = int(sid)
            if sid < 0 or sid >= self.num_samples:
                continue
            l = float(loss)
            self.error_ema[sid] = self.ema_decay * self.error_ema[sid] + (1 - self.ema_decay) * l
            self.sq_error_ema[sid] = self.ema_decay * self.sq_error_ema[sid] + (1 - self.ema_decay) * (l ** 2)

    def normalized_error(self, sample_id: int) -> float:
        v = self.error_ema[sample_id]
        hi = float(np.percentile(self.error_ema, 95) + EPS)
        return float(np.clip(v / hi, 0.0, 1.0))

    def normalized_uncertainty(self, sample_id: int) -> float:
        mu = self.error_ema[sample_id]
        var = max(self.sq_error_ema[sample_id] - mu ** 2, 0.0)
        u = np.sqrt(var) / (mu + EPS)
        hi = float(np.percentile(np.sqrt(np.maximum(self.sq_error_ema - self.error_ema ** 2, 0)) / (self.error_ema + EPS), 95) + EPS)
        return float(np.clip(u / hi, 0.0, 1.0))

    def dynamic_vector(self, sample_id: int) -> np.ndarray:
        return np.array(
            [self.normalized_error(sample_id), self.normalized_uncertainty(sample_id)],
            dtype=np.float32,
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"error_ema": self.error_ema, "sq_error_ema": self.sq_error_ema, "ema_decay": self.ema_decay},
                f,
            )

    @classmethod
    def load(cls, path: str, num_samples: int) -> "DynamicSignalTracker":
        t = cls(num_samples=num_samples)
        if os.path.exists(path):
            with open(path, "rb") as f:
                d = pickle.load(f)
            t.error_ema = d["error_ema"]
            t.sq_error_ema = d["sq_error_ema"]
            t.ema_decay = d.get("ema_decay", 0.99)
        return t
