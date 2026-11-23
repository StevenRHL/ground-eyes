"""Turning a confidence score into a probability, and measuring whether it is one (GE-0019).

The ensemble produces a number between 0 and 1 that is monotone in how much its
members disagreed (:mod:`dipnet.model.ensemble`). That is a *score*. MVP.md
section 6.4 asks for a calibrated confidence, which is a stronger claim: that
picks reported at 0.8 are right about 80 per cent of the time. Those are
different things, and reporting the first as the second is the single easiest
way to publish a misleading number here.

So this module does two jobs and keeps them apart.

:class:`Calibrator` learns the map from score to probability, by isotonic
regression - the pool-adjacent-violators algorithm, about twenty lines, rather
than a new dependency. Isotonic because the one thing actually known about the
score is that more agreement should not mean less accuracy; fitting anything
smoother would be assuming a shape nobody has evidence for.

:func:`reliability` measures whether a set of confidences is calibrated, which
is what produces the diagram and feeds
:func:`dipnet.eval.metrics.calibration_error`.

**The calibrator is fitted on the fine-tune block and nowhere else.** That block
is the only labelled real depth the splits allow a model to learn anything
from (`configs/splits.yaml`); fitting on the test blocks and reporting an ECE
there would be reporting how well a curve fits the data it was fitted to.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

__all__ = [
    "Calibrator",
    "ReliabilityBin",
    "ReliabilityCurve",
    "ReviewPoint",
    "reliability",
    "review_curve",
]

FloatArray = npt.NDArray[np.float64]

_MIN_FOR_FIT: Final = 2
"""Below this there is no curve to fit, only a point."""


def _pool_adjacent_violators(values: FloatArray, weights: FloatArray) -> FloatArray:
    """Least-squares fit of a non-decreasing sequence to ``values``.

    The standard algorithm: walk left to right, and whenever a block is lower
    than the one before it, merge the two into their weighted mean and
    reconsider. What comes out is the closest non-decreasing sequence in a
    weighted least-squares sense.
    """
    levels: list[float] = []
    masses: list[float] = []
    for value, weight in zip(values, weights, strict=True):
        levels.append(float(value))
        masses.append(float(weight))
        while len(levels) > 1 and levels[-2] > levels[-1]:
            mass = masses[-2] + masses[-1]
            merged = (levels[-2] * masses[-2] + levels[-1] * masses[-1]) / mass
            levels[-2:] = [merged]
            masses[-2:] = [mass]
    out: list[float] = []
    for level, mass in zip(levels, masses, strict=True):
        out += [level] * int(round(mass))
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Calibrator:
    """A monotone map from raw score to probability, fitted on held-out picks."""

    scores: FloatArray
    """Fitted scores, ascending. The knots of the step function."""

    probabilities: FloatArray
    """Calibrated probability at each knot, non-decreasing."""

    n_fitted: int

    def __post_init__(self) -> None:
        if self.scores.shape != self.probabilities.shape:
            raise ValueError("a calibrator needs one probability per score")
        if self.scores.size == 0:
            raise ValueError("a calibrator cannot be fitted to nothing")

    @classmethod
    def fit(cls, scores: Sequence[float] | FloatArray, correct: Sequence[bool]) -> Calibrator:
        """Fit the score-to-probability map by isotonic regression.

        ``correct`` is whatever "right" means for the run - this module does
        not decide it. The experiment does, and says so in the write-up.
        """
        if len(scores) != len(correct):
            raise ValueError(
                f"{len(scores)} score(s) and {len(correct)} outcome(s) cannot be paired"
            )
        if len(scores) < _MIN_FOR_FIT:
            raise ValueError(
                f"a calibration curve needs at least {_MIN_FOR_FIT} picks, got {len(scores)}"
            )
        values = np.asarray(scores, dtype=np.float64)
        if np.any(~np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError("every score must be finite and in [0, 1]")
        hits = np.asarray(correct, dtype=np.float64)
        order = np.argsort(values, kind="stable")
        fitted = _pool_adjacent_violators(hits[order], np.ones(hits.size))
        return cls(
            scores=values[order],
            probabilities=np.clip(fitted, 0.0, 1.0),
            n_fitted=len(scores),
        )

    def __call__(self, scores: Sequence[float] | FloatArray | float) -> FloatArray:
        """Apply the map. Scores outside the fitted range take the nearest end.

        Holding the ends rather than extrapolating is deliberate: beyond the
        data the curve has no evidence, and a straight line drawn past it would
        invent confidence exactly where there is least of it.
        """
        asked = np.atleast_1d(np.asarray(scores, dtype=np.float64))
        return np.asarray(np.interp(asked, self.scores, self.probabilities))


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One bin of a reliability diagram."""

    low: float
    high: float
    n: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        """How far this bin's confidence is from its accuracy."""
        return abs(self.mean_confidence - self.accuracy)


@dataclass(frozen=True, slots=True)
class ReliabilityCurve:
    """A reliability diagram's bins, and what they add up to."""

    bins: tuple[ReliabilityBin, ...]
    n: int

    @property
    def populated(self) -> tuple[ReliabilityBin, ...]:
        """Bins that actually hold picks. An empty bin says nothing and is not drawn."""
        return tuple(item for item in self.bins if item.n > 0)

    @property
    def expected_calibration_error(self) -> float:
        """Mean gap between confidence and accuracy, weighted by bin population."""
        if self.n == 0:
            return float("nan")
        return sum(item.n * item.gap for item in self.populated) / self.n

    def as_markdown(self) -> str:
        lines = [
            "| confidence | picks | mean confidence | accuracy | gap |",
            "|---|---|---|---|---|",
        ]
        for item in self.populated:
            lines.append(
                f"| {item.low:.1f}-{item.high:.1f} | {item.n} | {item.mean_confidence:.3f} "
                f"| {item.accuracy:.3f} | {item.gap:.3f} |"
            )
        return "\n".join(lines)


def reliability(
    confidences: Sequence[float] | FloatArray,
    correct: Sequence[bool],
    *,
    bins: int,
) -> ReliabilityCurve:
    """Group picks into equal-width confidence bins and score each one."""
    if len(confidences) != len(correct):
        raise ValueError(
            f"{len(confidences)} confidence(s) and {len(correct)} outcome(s) cannot be paired"
        )
    if bins < 1:
        raise ValueError(f"a reliability curve needs at least one bin, got {bins}")
    values = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=bool)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = (
        np.clip(np.digitize(values, edges[1:-1], right=False), 0, bins - 1)
        if values.size
        else np.empty(0, dtype=int)
    )
    made = []
    for number in range(bins):
        inside = index == number
        count = int(inside.sum())
        made.append(
            ReliabilityBin(
                low=float(edges[number]),
                high=float(edges[number + 1]),
                n=count,
                mean_confidence=float(values[inside].mean()) if count else 0.0,
                accuracy=float(hits[inside].mean()) if count else 0.0,
            )
        )
    return ReliabilityCurve(bins=tuple(made), n=int(values.size))


@dataclass(frozen=True, slots=True)
class ReviewPoint:
    """What a confidence threshold would cost and buy (experiment 7)."""

    threshold: float
    reviewed: int
    """Picks below the threshold: the ones a human is asked to look at."""

    kept: int
    """Picks at or above it: the ones shipped without review."""

    remaining_errors: int
    """Wrong picks among those kept. The ones the threshold failed to catch."""

    @property
    def review_share(self) -> float:
        total = self.reviewed + self.kept
        return self.reviewed / total if total else 0.0

    @property
    def remaining_error_rate(self) -> float:
        """Share of the kept picks that are wrong."""
        return self.remaining_errors / self.kept if self.kept else 0.0


def review_curve(
    confidences: Sequence[float] | FloatArray,
    correct: Sequence[bool],
    *,
    thresholds: Sequence[float],
) -> tuple[ReviewPoint, ...]:
    """Experiment 7: what each threshold sends to review, and what it misses.

    The point of a calibrated confidence is that it can be turned into a
    decision - review the bottom N per cent - so this reports both halves of
    that decision together. A threshold that sends everything to review has no
    remaining error and no value; one that sends nothing has whatever error the
    model has. The interesting part is in between.
    """
    if len(confidences) != len(correct):
        raise ValueError(
            f"{len(confidences)} confidence(s) and {len(correct)} outcome(s) cannot be paired"
        )
    values = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=bool)
    points = []
    for threshold in thresholds:
        kept = values >= threshold
        points.append(
            ReviewPoint(
                threshold=float(threshold),
                reviewed=int((~kept).sum()),
                kept=int(kept.sum()),
                remaining_errors=int((kept & ~hits).sum()),
            )
        )
    return tuple(points)
