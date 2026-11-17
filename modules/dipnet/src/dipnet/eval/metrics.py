"""The metrics themselves: F1, orientation error, type confusion, calibration.

Deliberate choices, because each one is a place where a flattering definition
could hide in plain sight:

* Orientation error is the angle between plane normals, not separate dip and
  azimuth errors (MVP.md section 3). It comes from
  :func:`dipnet.geometry.orientation_error_deg`, so the generator, the fitter
  and the scorer all share one definition.
* Metrics over an empty set return ``NaN``, never ``0.0``. A model that
  predicted nothing has an undefined orientation error, not a perfect one.
* Calibration error is bin-population weighted, so a handful of samples in one
  bin cannot dominate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, get_args

import numpy as np
from ge_contract import FeatureType

from dipnet.eval.matching import MatchResult
from dipnet.geometry import orientation_error_deg

__all__ = [
    "FEATURE_TYPES",
    "ConfusionMatrix",
    "OrientationErrors",
    "PickScore",
    "STRAIGHT_ANGLE_DEG",
    "calibration_error",
    "confusion_matrix",
    "orientation_errors_deg",
    "pick_f1",
]

FEATURE_TYPES: Final[tuple[FeatureType, ...]] = get_args(FeatureType)
"""The four classes, taken from the contract so the two cannot diverge."""

P90: Final = 90.0
STRAIGHT_ANGLE_DEG: Final = 180.0
"""An orientation error cannot exceed a right angle, so a tolerance at or above
this is not a tolerance. The bound is generous on purpose: it rejects nonsense
without pretending to know which angles are interesting."""


@dataclass(frozen=True, slots=True)
class PickScore:
    """Detection quality at one depth tolerance."""

    tolerance_m: float
    n_matched: int
    n_predicted: int
    n_expert: int

    @property
    def precision(self) -> float:
        """Share of predictions that were real. 0.0 when nothing was predicted."""
        return self.n_matched / self.n_predicted if self.n_predicted else 0.0

    @property
    def recall(self) -> float:
        """Share of expert picks found. 0.0 when there were none to find."""
        return self.n_matched / self.n_expert if self.n_expert else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2.0 * self.precision * self.recall / total if total else 0.0


@dataclass(frozen=True, slots=True)
class OrientationErrors:
    """Angles between predicted and expert plane normals, in degrees."""

    median_deg: float
    p90_deg: float
    count: int
    """Matched picks the statistics are over. Unmatched picks have no error."""

    within_deg: Mapping[float, float] = field(default_factory=dict)
    """Tolerance in degrees -> share of matched picks at or inside it.

    The statistic to gate on, and the reason it exists. These errors are
    sharply bimodal: a pick either lands on the feature, within a few degrees,
    or it is unrelated to it and lands anywhere. The deciles of one real run
    are 2, 3, 4, 6, 13, 37, 58, 68, 82 - a tight cluster and a junk tail, with
    almost nothing between them.

    A median in that gap measures which side of the gap it fell on, not
    quality: the same configuration measured 13, 29 and 43 degrees on three
    different seed blocks of the same generator. A share within a fixed angle
    moves with the thing that actually changed, so it is what
    ``configs/nightly.yaml`` gates on. The median and P90 stay because they
    describe the shape, but they are indicative, not bounds.
    """

    @property
    def is_measured(self) -> bool:
        """False when nothing matched, so there is no error to report."""
        return self.count > 0


@dataclass(frozen=True, slots=True)
class ConfusionMatrix:
    """Predicted class against expert class, over matched picks only."""

    counts: Mapping[tuple[FeatureType, FeatureType], int]
    """``(expert, predicted) -> count``, with every class pair present."""

    classes: tuple[FeatureType, ...] = FEATURE_TYPES

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def accuracy(self) -> float:
        if not self.total:
            return math.nan
        correct = sum(self.counts[(c, c)] for c in self.classes)
        return correct / self.total

    def as_markdown(self) -> str:
        """A table for ``docs/results.md``. Rows are expert, columns predicted."""
        header = "| expert \\ predicted | " + " | ".join(self.classes) + " |"
        divider = "|" + "---|" * (len(self.classes) + 1)
        rows = [
            f"| {expert} | "
            + " | ".join(str(self.counts[(expert, predicted)]) for predicted in self.classes)
            + " |"
            for expert in self.classes
        ]
        return "\n".join([header, divider, *rows])


def pick_f1(result: MatchResult, *, tolerance_m: float = math.nan) -> PickScore:
    """Precision, recall and F1 from a match result."""
    return PickScore(
        tolerance_m=tolerance_m,
        n_matched=len(result.matches),
        n_predicted=result.n_predicted,
        n_expert=result.n_expert,
    )


def orientation_errors_deg(
    result: MatchResult, *, tolerances_deg: Sequence[float] = ()
) -> OrientationErrors:
    """Median, P90, and the share of matched picks inside each tolerance.

    ``tolerances_deg`` is inclusive at the bound, matching how the depth
    tolerances treat theirs. With none given, only the median and P90 are
    measured; nothing is invented to fill the gap.

    Over an empty match set every statistic is ``NaN``, including the shares. A
    model that matched nothing has an unmeasured orientation, not a perfect one
    and not a zero one.
    """
    for tolerance in tolerances_deg:
        if not 0.0 < tolerance < STRAIGHT_ANGLE_DEG:
            raise ValueError(
                f"an orientation tolerance must be in (0, {STRAIGHT_ANGLE_DEG:g}) degrees, "
                f"got {tolerance}"
            )
    errors = [
        orientation_error_deg(match.predicted.as_plane(), match.expert.as_plane())
        for match in result.matches
    ]
    if not errors:
        return OrientationErrors(
            median_deg=math.nan,
            p90_deg=math.nan,
            count=0,
            within_deg={float(t): math.nan for t in tolerances_deg},
        )
    values = np.asarray(errors, dtype=np.float64)
    return OrientationErrors(
        median_deg=float(np.median(values)),
        p90_deg=float(np.percentile(values, P90)),
        count=len(errors),
        within_deg={float(t): float(np.mean(values <= t)) for t in sorted(tolerances_deg)},
    )


def confusion_matrix(result: MatchResult) -> ConfusionMatrix:
    """Type confusion over matched picks. Unmatched picks have no pair to compare."""
    counts = {(e, p): 0 for e in FEATURE_TYPES for p in FEATURE_TYPES}
    for match in result.matches:
        counts[(match.expert.feature_type, match.predicted.feature_type)] += 1
    return ConfusionMatrix(counts=counts)


def calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    bins: int,
) -> float:
    """Expected calibration error: mean gap between confidence and accuracy.

    Samples are grouped into equal-width confidence bins; each bin contributes
    ``|mean confidence - accuracy|`` weighted by how many samples it holds.
    Returns ``NaN`` for an empty input, because an unmeasured calibration is
    not a perfect one.
    """
    if len(confidences) != len(correct):
        raise ValueError(
            f"confidences and correctness must be the same length, "
            f"got {len(confidences)} and {len(correct)}"
        )
    if not confidences:
        return math.nan
    values = np.asarray(confidences, dtype=np.float64)
    if np.any(~np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("every confidence must be finite and in [0, 1]")

    hits = np.asarray(correct, dtype=np.float64)
    # Equal-width bins over [0, 1]; the top edge belongs to the last bin.
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(values, edges[1:-1], right=False), 0, bins - 1)
    error = 0.0
    for bin_number in range(bins):
        in_bin = index == bin_number
        population = int(in_bin.sum())
        if not population:
            continue
        gap = abs(float(values[in_bin].mean()) - float(hits[in_bin].mean()))
        error += gap * population / len(values)
    return error
