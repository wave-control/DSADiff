"""
DSADiff ablation configuration (complexity-only).

Hierarchy for ablation studies:
  - enabled:    master switch (L1 diagnostics always on when enabled)
  - film:       L2 FiLM feature modulation from control vector z
  - reweight:   L3 per-sample loss reweighting by ρ/G
  - curriculum: L3 curriculum sampling (high-ρ samples first)

L3 training = reweight OR curriculum. Use ``--no_dsa_training`` to disable both.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DSADiffConfig:
    """Master + per-component switches for complexity-driven DSADiff."""

    enabled: bool = False
    film: bool = True
    reweight: bool = True
    curriculum: bool = True
    density_power: float = 1.0
    gini_power: float = 1.0
    curriculum_warmup_epochs: float = 0.30
    curriculum_threshold: float = 0.70

    @property
    def l3_training(self) -> bool:
        """True when any L3 training policy is active."""
        return self.reweight or self.curriculum

    @classmethod
    def from_args(cls, args) -> "DSADiffConfig":
        """Build from train.py / evaluate.py argparse namespace."""
        return cls(
            enabled=getattr(args, "use_dsadiff", False),
            film=getattr(args, "dsa_film", True),
            reweight=getattr(args, "dsa_reweight", True),
            curriculum=getattr(args, "dsa_curriculum", True),
            density_power=getattr(args, "dsa_density_power", 1.0),
            gini_power=getattr(args, "dsa_gini_power", 1.0),
            curriculum_warmup_epochs=getattr(args, "dsa_curriculum_warmup", 0.30),
            curriculum_threshold=getattr(args, "dsa_curriculum_threshold", 0.70),
        )

    def active_components(self) -> list[str]:
        if not self.enabled:
            return []
        out = ["diagnostics"]
        if self.film:
            out.append("film")
        if self.reweight:
            out.append("reweight")
        if self.curriculum:
            out.append("curriculum")
        if len(out) == 1:
            return []
        return out

    def summary(self) -> str:
        if not self.enabled:
            return "disabled"
        parts = self.active_components()
        if not parts:
            return "enabled (no L2/L3 — diagnostics only)"
        return " + ".join(parts)
