"""One evaluation run, and the row it writes into ``docs/results.md``.

MVP.md section 11: no number is reported unless a script produced it and
``docs/results.md`` records it. :func:`evaluate` is the only way DipNet
produces a score, and :meth:`EvalReport.as_markdown_row` is the shape those
scores take in the doc, so a figure in a write-up can always be traced back to
a run.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from dipnet.eval.config import EvalConfig
from dipnet.eval.matching import match_picks
from dipnet.eval.metrics import (
    ConfusionMatrix,
    OrientationErrors,
    PickScore,
    calibration_error,
    confusion_matrix,
    orientation_errors_deg,
    pick_f1,
)
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root

__all__ = ["RESULTS_PATH", "EvalReport", "evaluate"]

RESULTS_PATH: Final = repo_root() / "docs" / "results.md"
"""Where every reported number lives. Created by the first experiment to run."""

MARKDOWN_HEADER: Final = (
    "| run | well | tolerance (m) | precision | recall | F1 | "
    "orientation median (deg) | orientation P90 (deg) | type accuracy | ECE | matched / expert |"
)
MARKDOWN_DIVIDER: Final = "|" + "---|" * 11


def _format(value: float, places: int = 3) -> str:
    """Render a metric, keeping ``NaN`` visible rather than printing it as a number."""
    return "n/a" if math.isnan(value) else f"{value:.{places}f}"


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Everything one run measured."""

    name: str
    well: str
    by_tolerance: Mapping[float, PickScore]
    orientation: OrientationErrors
    confusion: ConfusionMatrix
    calibration_error: float
    headline_tolerance_m: float
    config: EvalConfig = field(repr=False)

    @property
    def headline(self) -> PickScore:
        """The score at the tolerance the headline numbers are quoted at."""
        return self.by_tolerance[self.headline_tolerance_m]

    def as_markdown_row(self) -> str:
        """One row for ``docs/results.md``, matching :data:`MARKDOWN_HEADER`."""
        score = self.headline
        return (
            f"| {self.name} | {self.well} | {self.headline_tolerance_m:g} "
            f"| {_format(score.precision)} | {_format(score.recall)} | {_format(score.f1)} "
            f"| {_format(self.orientation.median_deg, 1)} "
            f"| {_format(self.orientation.p90_deg, 1)} "
            f"| {_format(self.confusion.accuracy)} "
            f"| {_format(self.calibration_error)} "
            f"| {score.n_matched} / {score.n_expert} |"
        )

    def as_markdown(self) -> str:
        """The full picture: the tolerance sweep and the confusion table."""
        lines = [
            f"### {self.name}",
            "",
            f"Well {self.well}. Scored by `dipnet.eval` with "
            f"`configs/eval.yaml` ({self.config.calibration_bins} calibration bins).",
            "",
            "| tolerance (m) | precision | recall | F1 | matched / expert |",
            "|---|---|---|---|---|",
        ]
        for tolerance, score in sorted(self.by_tolerance.items()):
            lines.append(
                f"| {tolerance:g} | {_format(score.precision)} | {_format(score.recall)} "
                f"| {_format(score.f1)} | {score.n_matched} / {score.n_expert} |"
            )
        lines += [
            "",
            f"Orientation error: median {_format(self.orientation.median_deg, 1)} deg, "
            f"P90 {_format(self.orientation.p90_deg, 1)} deg "
            f"over {self.orientation.count} matched pick(s).",
            "",
            f"Expected calibration error: {_format(self.calibration_error)}.",
            "",
            "Type confusion on matched picks:",
            "",
            self.confusion.as_markdown(),
        ]
        return "\n".join(lines)


def evaluate(
    predicted: Sequence[Pick],
    expert: Sequence[Pick],
    *,
    config: EvalConfig,
    name: str = "unnamed",
) -> EvalReport:
    """Score a prediction against the expert picks for one well.

    Runs the match at every configured tolerance; the orientation, confusion and
    calibration figures are taken at the headline tolerance, so they describe
    the same matching the headline F1 does.
    """
    by_tolerance = {
        tolerance: pick_f1(
            match_picks(predicted, expert, tolerance_m=tolerance), tolerance_m=tolerance
        )
        for tolerance in config.depth_tolerances_m
    }
    assert config.headline_tolerance_m is not None  # set in EvalConfig.__post_init__
    headline = match_picks(predicted, expert, tolerance_m=config.headline_tolerance_m)

    # Calibration is measured over *every* predicted pick, counting a false
    # positive as incorrect — not over matched picks only. Scoring just the
    # matches would let a model be loudly confident about picks that are not
    # there and pay nothing for it, which is exactly the failure the review
    # queue of experiment 7 depends on catching.
    judged: list[tuple[Pick, bool]] = [(m.predicted, True) for m in headline.matches]
    judged += [(candidate, False) for candidate in headline.unmatched_predicted]
    if judged and all(candidate.confidence is not None for candidate, _ in judged):
        ece = calibration_error(
            [candidate.confidence for candidate, _ in judged],  # type: ignore[misc]
            [was_real for _, was_real in judged],
            bins=config.calibration_bins,
        )
    else:
        # Either nothing was predicted, or some prediction carried no
        # confidence. A number from a partial set would misstate what was
        # measured, so report nothing rather than something flattering.
        ece = math.nan

    wells = {pick.well for pick in [*predicted, *expert]}
    return EvalReport(
        name=name,
        well=next(iter(wells)) if wells else "",
        by_tolerance=by_tolerance,
        orientation=orientation_errors_deg(headline),
        confusion=confusion_matrix(headline),
        calibration_error=ece,
        headline_tolerance_m=config.headline_tolerance_m,
        config=config,
    )
