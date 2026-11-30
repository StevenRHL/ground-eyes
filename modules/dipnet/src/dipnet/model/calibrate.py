"""A single model's pick confidence, turned into a probability and stored with it (GE-0076).

A fitted pick's raw confidence is the fitter's azimuth coverage times support
(:attr:`dipnet.fit.ransac.Candidate.confidence`). That is a score. GE-0075
measured what serving it as a probability costs on the real-label model: an
expected calibration error of 0.393 on 16B. This module fits the map from that
score to "how often a pick at this score matches an expert pick", and keeps it
beside the weights so whatever serves the checkpoint serves probabilities.

Three decisions are encoded here rather than left to each caller.

**"Correct" is matched at the headline tolerance, and a false positive counts.**
That is exactly what :func:`dipnet.eval.report.evaluate` scores ECE by, so the
curve fitted here and the ECE reported on a test well measure the same thing.
Fitting on matched picks only would teach the map that every pick is right.

**The map is fitted at one threshold, and says which.** Moving the on-feature
threshold changes which picks the fitter returns and how much support each
has, so a map fitted at 0.9 says nothing about picks made at 0.74.
:meth:`PickCalibration.applies_at` is how a caller checks.

**The fitting data is a validation block, never a scored well.** The function
takes whatever picks it is given; the experiment that calls it is where the
blocks are chosen, and its test asserts they lie inside the validation
interval of `configs/finetune.yaml`.

The map itself is :class:`dipnet.eval.calibration.Calibrator` - isotonic, the
one experiment 06 uses for the ensemble - so there is one calibration method in
the repository, not two.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch

from dipnet.eval.calibration import Calibrator
from dipnet.eval.matching import match_picks
from dipnet.io.picks import Pick

__all__ = [
    "BLOB_KEY",
    "PickCalibration",
    "fit_pick_calibration",
    "pick_outcomes",
    "write_calibration",
]

BLOB_KEY: Final = "calibration"
"""Where the map lives in a checkpoint's saved dictionary."""

_THRESHOLD_MATCH: Final = 1e-9


def pick_outcomes(
    predicted: Sequence[Pick], expert: Sequence[Pick], *, tolerance_m: float
) -> tuple[list[float], list[bool]]:
    """Raw confidence and "was it right" for every predicted pick.

    Matched picks are right; every unmatched prediction is wrong. Picks with no
    confidence are an error rather than a skip: a partial set would fit a map
    to whichever picks happened to carry a score.
    """
    matched = match_picks(list(predicted), list(expert), tolerance_m=tolerance_m)
    judged = [(m.predicted, True) for m in matched.matches]
    judged += [(pick, False) for pick in matched.unmatched_predicted]
    if any(pick.confidence is None for pick, _ in judged):
        raise ValueError("every predicted pick needs a raw confidence to be calibrated")
    return [float(pick.confidence) for pick, _ in judged], [hit for _, hit in judged]  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class PickCalibration:
    """A fitted score-to-probability map, and the operating point it holds at."""

    calibrator: Calibrator
    threshold: float
    """The on-feature threshold the fitted picks were made at."""

    tolerance_m: float
    """The depth tolerance "correct" was judged at."""

    fitted_on: str
    """Where the fitting picks came from, in words, for the record."""

    def applies_at(self, threshold: float) -> bool:
        """Was this map fitted on picks made at ``threshold``?"""
        return abs(threshold - self.threshold) < _THRESHOLD_MATCH

    def apply(self, picks: Iterable[Pick]) -> list[Pick]:
        """The same picks with their confidence replaced by the calibrated one."""
        picks = list(picks)
        if not picks:
            return []
        if any(pick.confidence is None for pick in picks):
            raise ValueError("a pick with no raw confidence cannot be calibrated")
        calibrated = self.calibrator([float(p.confidence) for p in picks])  # type: ignore[arg-type]
        return [
            dataclasses.replace(pick, confidence=float(value))
            for pick, value in zip(picks, calibrated, strict=True)
        ]

    def as_blob(self) -> dict[str, Any]:
        """Plain lists and numbers, so ``torch.load(weights_only=True)`` reads it."""
        return {
            "scores": [float(v) for v in self.calibrator.scores],
            "probabilities": [float(v) for v in self.calibrator.probabilities],
            "n_fitted": int(self.calibrator.n_fitted),
            "threshold": float(self.threshold),
            "tolerance_m": float(self.tolerance_m),
            "fitted_on": self.fitted_on,
        }

    @classmethod
    def from_blob(cls, blob: dict[str, Any]) -> PickCalibration:
        return cls(
            calibrator=Calibrator(
                scores=np.asarray(blob["scores"], dtype=np.float64),
                probabilities=np.asarray(blob["probabilities"], dtype=np.float64),
                n_fitted=int(blob["n_fitted"]),
            ),
            threshold=float(blob["threshold"]),
            tolerance_m=float(blob["tolerance_m"]),
            fitted_on=str(blob["fitted_on"]),
        )


def fit_pick_calibration(
    predicted: Sequence[Pick],
    expert: Sequence[Pick],
    *,
    threshold: float,
    tolerance_m: float,
    fitted_on: str,
) -> PickCalibration:
    """Fit the map on one set of predicted picks against the expert picks there."""
    scores, correct = pick_outcomes(predicted, expert, tolerance_m=tolerance_m)
    return PickCalibration(
        calibrator=Calibrator.fit(scores, correct),
        threshold=threshold,
        tolerance_m=tolerance_m,
        fitted_on=fitted_on,
    )


def write_calibration(path: Path | str, calibration: PickCalibration) -> Path:
    """Store the map in an existing checkpoint, leaving everything else as it was."""
    path = Path(path)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    blob[BLOB_KEY] = calibration.as_blob()
    torch.save(blob, path)
    return path
