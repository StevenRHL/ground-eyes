"""Evaluation settings, read from ``configs/eval.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml

from dipnet.io.registry import repo_root

__all__ = ["DEFAULT_CONFIG_PATH", "MIN_CALIBRATION_BINS", "EvalConfig"]

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "eval.yaml"
MIN_CALIBRATION_BINS: Final = 2
"""One bin cannot show miscalibration: it only reports the overall mean."""


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Tolerances and bin counts. Nothing here is defaulted in code."""

    depth_tolerances_m: tuple[float, ...]
    calibration_bins: int
    headline_tolerance_m: float | None = None
    """Which tolerance the headline numbers use. Defaults to the median one."""

    def __post_init__(self) -> None:
        if not self.depth_tolerances_m:
            raise ValueError("at least one depth tolerance is needed")
        if any(tolerance <= 0.0 for tolerance in self.depth_tolerances_m):
            raise ValueError(f"every depth tolerance must be positive: {self.depth_tolerances_m}")
        if self.calibration_bins < MIN_CALIBRATION_BINS:
            raise ValueError(
                f"need at least {MIN_CALIBRATION_BINS} calibration bins, "
                f"got {self.calibration_bins}"
            )
        object.__setattr__(self, "depth_tolerances_m", tuple(sorted(self.depth_tolerances_m)))
        if self.headline_tolerance_m is None:
            middle = self.depth_tolerances_m[len(self.depth_tolerances_m) // 2]
            object.__setattr__(self, "headline_tolerance_m", middle)
        elif self.headline_tolerance_m not in self.depth_tolerances_m:
            raise ValueError(
                f"headline tolerance {self.headline_tolerance_m} is not one of the "
                f"reported tolerances {self.depth_tolerances_m}"
            )

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> EvalConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            depth_tolerances_m=tuple(float(t) for t in raw["depth_tolerances_m"]),
            calibration_bins=int(raw["calibration_bins"]),
            headline_tolerance_m=float(raw["headline_tolerance_m"]),
        )
