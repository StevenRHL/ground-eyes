"""Experiment 6: ensemble confidence, calibration, and the review queue (GE-0019).

MVP.md section 6.4 asks for a confidence built from ensemble disagreement and
section 6.6 experiment 7 asks what that confidence buys: the share of picks a
human has to look at, and the error left in the ones they do not.

    uv run python -m dipnet.model.train --seed 0 --steps 2000   # x5, one per seed
    uv run python experiments/06_ensemble_calibration.py

Three things about the shape of this run.

**The calibrator is fitted on the fine-tune block and nowhere else.** That 100 m
of 16A is the only labelled real depth `configs/splits.yaml` lets a model learn
anything from. Fitting on the test blocks and reporting the error there would
be reporting how well a curve fits the data it was fitted to.

**"Correct" means matched to an expert pick** at the headline depth tolerance
from `configs/eval.yaml`. It deliberately does *not* include getting the
orientation right: GE-0018 measured real-data orientation at chance for every
predictor tried, so a correctness label that required it would be almost all
zeros and would calibrate a confidence against noise. The orientation is
reported beside it rather than folded into it.

**Deterministic given the checkpoints**: the fitter is seeded from
`configs/fit.yaml` and nothing here samples.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from dipnet.eval import (  # noqa: E402
    BOREHOLE_FRAME,
    EvalConfig,
    EvalReport,
    evaluate,
    match_picks,
    record_result,
    to_borehole_frame,
)
from dipnet.eval.calibration import (  # noqa: E402
    Calibrator,
    ReliabilityCurve,
    ReviewPoint,
    reliability,
    review_curve,
)
from dipnet.eval.splits import (  # noqa: E402
    DepthBlock,
    Split,
    block_strip,
    load_splits,
    overlap,
    picks_inside,
)
from dipnet.io import forge  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.forge import ForgeDataError  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.model.ensemble import Candidate, Ensemble  # noqa: E402

log = logging.getLogger("experiment-06")

WELL: Final = "16A(78)-32"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
MODELS_DIR: Final = repo_root() / "models"
CHECKPOINT_GLOB: Final = "dipnet-ensemble-*.pt"
FIGURES: Final = repo_root() / "docs" / "figures"
RELIABILITY_FIGURE: Final = FIGURES / "ensemble-reliability.png"
REVIEW_FIGURE: Final = FIGURES / "ensemble-review-queue.png"

BLOCK_HEIGHT_M: Final = 2.0
"""The same block height GE-0018 scored on, so the two runs are comparable."""

DEFAULT_TEST_BLOCKS: Final = 80
"""Test blocks sampled for experiment 7. Five members make each block five times the work."""

RELIABILITY_BINS: Final = 10

REVIEW_STEPS: Final = 20
"""Points on the review curve, spaced by quantile rather than by value.

Absolute thresholds were the first attempt and they measured nothing: this
model's calibrated confidences all sit below 0.25, so steps of 0.05 put every
point at a review share of either 0 or 1 and the curve had no interior. Taking
the thresholds at quantiles of the observed confidence puts the resolution
where the data is, and is also how MVP.md section 6.6 phrases experiment 7 -
the *share* of picks needing review.
"""


def review_thresholds(confidences: npt.NDArray[np.float64]) -> tuple[float, ...]:
    """Thresholds at evenly spaced quantiles of the confidences actually seen.

    Deduplicated: a degenerate distribution gives repeated quantiles, and the
    same threshold twice is the same point on the curve twice.
    """
    if confidences.size == 0:
        return (0.0,)
    quantiles = np.quantile(confidences, np.linspace(0.0, 1.0, REVIEW_STEPS + 1))
    # A threshold above every confidence is what "review everything" means, and
    # the top quantile is only equal to the maximum, which keeps one pick.
    return tuple(dict.fromkeys([*quantiles.tolist(), float(confidences.max()) + 1e-9]))


def load_image_and_survey() -> tuple[FmiImage, Survey] | None:
    try:
        path = forge.require_processed_image()
    except ForgeDataError as error:
        log.warning("%s; cannot run", error)
        return None
    log.info("reading %s", path.name)
    image = read_fmi(path, ReadOptions(image_channel=IMAGE_CHANNEL, no_data=ABSENT_VALUES))
    return image, read_survey(path)


def checkpoints(directory: Path = MODELS_DIR) -> list[Path]:
    found = sorted(directory.glob(CHECKPOINT_GLOB))
    if not found:
        raise FileNotFoundError(
            f"no ensemble checkpoints in {directory}. Train them with:\n"
            "  for s in 0 1 2; do uv run python -m dipnet.model.train "
            "--seed $s; mv models/dipnet-synthetic.pt "
            "models/dipnet-ensemble-$s.pt; done\n"
            "The step count comes from `configs/train.yaml` and is no longer "
            "passed here: GE-0031 measured that the 2,000 this line used to ask "
            "for left the network underfitted, at held-out pixel F1 0.370 "
            "against a one-pixel ceiling of 0.785."
        )
    return found


def candidates_over(
    ensemble: Ensemble,
    image: FmiImage,
    survey: Survey,
    blocks: tuple[DepthBlock, ...],
    *,
    tolerance_m: float,
) -> list[Candidate]:
    """Run every member over every block and group their picks into candidates."""
    found: list[Candidate] = []
    for index, block in enumerate(blocks, start=1):
        strip = block_strip(image, survey, block)
        if not strip.pad_mask.any():
            continue
        found += ensemble.candidates(strip, well=WELL, tolerance_m=tolerance_m)
        if index % 10 == 0 or index == len(blocks):
            log.info(
                "block %d/%d (%.1f m): %d candidate(s)",
                index,
                len(blocks),
                block.md_start_m,
                len(found),
            )
    return found


def label(
    candidates: list[Candidate],
    expert: list[Pick],
    *,
    tolerance_m: float,
) -> tuple[list[float], list[bool]]:
    """Pair candidates with expert picks; a candidate is correct when it matched.

    Correctness is depth matching only, for the reason in the module docstring:
    real-data orientation is at chance (GE-0018), so folding it in would
    calibrate against noise.
    """
    scores = [candidate.confidence for candidate in candidates]
    picks = [candidate.as_pick() for candidate in candidates]
    if not picks or not expert:
        return scores, [False] * len(candidates)
    result = match_picks(picks, expert, tolerance_m=tolerance_m)
    matched = {id(match.predicted) for match in result.matches}
    return scores, [id(pick) in matched for pick in picks]


def reliability_figure(
    raw: ReliabilityCurve,
    calibrated: ReliabilityCurve,
    *,
    path: Path = RELIABILITY_FIGURE,
    title: str = f"Experiment 6: ensemble confidence on the {WELL} fine-tune block",
    raw_label: str = "raw ensemble score",
) -> Path:
    """The diagram MVP.md section 6.5 asks for, before and after calibration.

    Experiment 17 draws the single fine-tuned model's diagram with the same
    code, so the two figures read the same way (GE-0076).
    """
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for axis, curve, heading in (
        (axes[0], raw, raw_label),
        (axes[1], calibrated, "after calibration"),
    ):
        axis.plot([0, 1], [0, 1], color="grey", linestyle=":", linewidth=0.9, label="perfect")
        populated = curve.populated
        if populated:
            axis.plot(
                [item.mean_confidence for item in populated],
                [item.accuracy for item in populated],
                marker="o",
                markersize=5,
                linewidth=1.2,
                color="tab:blue",
                label=f"measured (ECE {curve.expected_calibration_error:.3f})",
            )
            axis.bar(
                [item.mean_confidence for item in populated],
                [item.n / max(curve.n, 1) for item in populated],
                width=0.06,
                alpha=0.25,
                color="tab:grey",
                label="share of picks",
            )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_title(heading, fontsize=10)
        axis.set_xlabel("confidence", fontsize=9)
        axis.legend(fontsize=8, loc="upper left")
        axis.tick_params(labelsize=8)
    axes[0].set_ylabel("share matched to an expert pick", fontsize=9)
    figure.suptitle(title, fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def review_figure(points: tuple[ReviewPoint, ...]) -> Path:
    """Experiment 7: what each threshold sends to review, and what it misses."""
    figure, axis = plt.subplots(figsize=(6.4, 4.4))
    shares = [point.review_share for point in points]
    axis.plot(
        shares,
        [point.remaining_error_rate for point in points],
        marker="o",
        markersize=4,
        linewidth=1.2,
        color="tab:blue",
    )
    for index, point in enumerate(points):
        if index % 5 == 0 and point.kept:
            axis.annotate(
                f"{point.threshold:.3f}",
                (point.review_share, point.remaining_error_rate),
                fontsize=7,
                xytext=(4, 4),
                textcoords="offset points",
            )
    axis.set_xlabel("share of picks sent for human review", fontsize=9)
    axis.set_ylabel("error rate among the picks kept", fontsize=9)
    axis.set_title(
        "Experiment 7: what a confidence threshold buys\n"
        "thresholds at quantiles of the calibrated confidence; labels are the threshold",
        fontsize=10,
    )
    axis.tick_params(labelsize=8)
    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(REVIEW_FIGURE, dpi=150)
    plt.close(figure)
    return REVIEW_FIGURE


def score(name: str, candidates: list[Candidate], expert: list[Pick]) -> EvalReport:
    return evaluate(
        [candidate.as_pick() for candidate in candidates],
        expert,
        config=EvalConfig.from_yaml(),
        name=name,
        frame=BOREHOLE_FRAME,
    )


@dataclass(frozen=True, slots=True)
class CalibrationRun:
    """One pass of this experiment: what was fitted, where, and what came out.

    Carried as one object so the figures and the write-up cannot describe
    different runs - the same mistake `RealRun` exists to prevent in
    experiment 5.
    """

    ensemble: Ensemble
    raw: ReliabilityCurve
    calibrated: ReliabilityCurve
    points: tuple[ReviewPoint, ...]
    fine_tune: Split
    n_test_blocks: int
    n_candidates: int
    n_expert: int
    tolerance_m: float

    @property
    def fitting_interval_m(self) -> tuple[float, float]:
        return self.fine_tune.include_md_range_m or (float("nan"), float("nan"))

    @property
    def candidates_per_block(self) -> float:
        return self.n_candidates / self.n_test_blocks if self.n_test_blocks else 0.0

    @property
    def slots_per_block(self) -> float:
        """How many candidates a block could hold at all.

        Two candidates closer than the grouping tolerance are one candidate, so
        a block of a given height has a fixed number of places to put one. When
        the ensemble produces nearly that many, it is not detecting features -
        it is filling the depth axis.
        """
        return BLOCK_HEIGHT_M / self.tolerance_m

    @property
    def saturation(self) -> float:
        return self.candidates_per_block / self.slots_per_block if self.slots_per_block else 0.0


def note(run: CalibrationRun) -> str:
    """The finding, written from the run rather than by hand."""
    ensemble, raw, calibrated = run.ensemble, run.raw, run.calibrated
    points = run.points
    n_test_blocks = run.n_test_blocks
    best = _best_threshold(points)
    none_reviewed = points[0]
    low, high = run.fitting_interval_m
    return f"""\
Ensemble confidence from disagreement, calibrated, and what it buys.

**The ensemble.** {ensemble.size} members, seeds {", ".join(str(s) for s in ensemble.seeds)},
each trained on synthetic strips alone with its own initialisation and its own
stream of generated data. Each member segments a block, each member's mask is
fitted separately, and the picks are grouped by depth into candidates. A
candidate's raw score is how many members found it times a decaying function of
how far apart their fitted orientations are - both forms of disagreement
(`dipnet.model.ensemble`). A pick one member found very precisely scores low,
which is the point: one model's opinion with nothing to disagree with it is not
confidence.

**Calibration, on the fine-tune block only.** The map from score to probability
is isotonic regression fitted on {low:.0f}-{high:.0f} m of {WELL} and nowhere
else (`configs/splits.yaml`). "Correct" means matched to an expert pick at the
headline depth tolerance. It deliberately excludes getting the orientation
right: GE-0018 measured real-data orientation at chance for every predictor
tried, so a label requiring it would be almost all zeros and would calibrate
the confidence against noise.

Expected calibration error on the fitting block: **{raw.expected_calibration_error:.3f}
raw, {calibrated.expected_calibration_error:.3f} calibrated.** The second number
is in-sample by construction and is not evidence the confidence transfers - it
says the curve was fitted, nothing more.

{raw.as_markdown()}

**Experiment 7: the review queue.** The calibrated confidence applied to
{n_test_blocks} test blocks, which the calibrator never saw. Reviewing nothing
leaves an error rate of {none_reviewed.remaining_error_rate:.3f} among
{none_reviewed.kept} picks. {_review_sentence(best)}

| sent to review | threshold | kept | error rate among kept |
|---|---|---|---|
{_review_rows(points)}

{_resolution_sentence(points)}

**The ensemble fills the depth axis rather than picking out of it.** Over the
test blocks it produced {run.n_candidates} candidates against {run.n_expert}
published picks, in {n_test_blocks} blocks of {BLOCK_HEIGHT_M:g} m -
{run.candidates_per_block:.1f} per block against the
{run.slots_per_block:.0f} that a {BLOCK_HEIGHT_M:g} m block can hold at a
{run.tolerance_m:g} m grouping tolerance, or {run.saturation:.0%} of them. Each
member is already at the fitter's 40-feature ceiling in every block
(`configs/fit.yaml`), so there is a candidate in very nearly every depth slot
and recall is high for the same reason a prediction of "fracture everywhere" has
high recall. That is why the confidence matters here and why the review curve,
not the F1, is the result: detection is not doing the discriminating, so
whatever discriminating happens has to come from the score.

**What this does not show.** The members are 2,000-step runs of a network
GE-0016 left still improving, and GE-0018 measured this family of predictors at
chance on real-data orientation. So the numbers here describe the *machinery* -
that disagreement can be turned into a score, that the score can be calibrated,
that the calibrated score can drive a review queue - rather than a model worth
deploying. The shape of the curve is the result; its height is not yet.

![Reliability]({RELIABILITY_FIGURE.relative_to(repo_root() / "docs").as_posix()})

![Review queue]({REVIEW_FIGURE.relative_to(repo_root() / "docs").as_posix()})
"""


def _best_threshold(points: tuple[ReviewPoint, ...]) -> ReviewPoint | None:
    """The threshold that halves the error while reviewing the fewest picks."""
    if not points:
        return None
    baseline = points[0].remaining_error_rate
    target = baseline / 2.0
    candidates = [
        point
        for point in points
        if point.kept > 0 and point.remaining_error_rate <= target and point.review_share < 1.0
    ]
    return min(candidates, key=lambda point: point.review_share) if candidates else None


def _review_sentence(best: ReviewPoint | None) -> str:
    if best is None:
        return (
            "No threshold halves that error rate while still keeping picks, so on this "
            "run the confidence does not yet buy a usable review queue - which is the "
            "honest reading of a model whose picks are mostly wrong at any confidence."
        )
    return (
        f"Reviewing the lowest-confidence {best.review_share:.0%} of picks "
        f"(threshold {best.threshold:.2f}) halves it to "
        f"{best.remaining_error_rate:.3f} over the {best.kept} picks kept."
    )


def _resolution_sentence(points: tuple[ReviewPoint, ...]) -> str:
    """Say why the curve has as few points as it does, when it has few.

    Without this the table reads as a formatting failure rather than as the
    measurement it is: thresholds are taken at quantiles of the calibrated
    confidence, so a table with three rows means the confidences themselves
    took three values.
    """
    # Against what was *asked* for, not against `points`: `review_thresholds`
    # already deduplicates, so comparing with len(points) is comparing a number
    # with itself and the test was always true.
    distinct = len(points)
    if distinct > REVIEW_STEPS // 2:
        return (
            f"The thresholds are quantiles of the calibrated confidence; {distinct} of the "
            f"{REVIEW_STEPS + 2} asked for came out distinct, so the curve above is sampled "
            f"across its whole range."
        )
    return (
        f"**The table is this short because the confidences are.** Thresholds are taken at "
        f"quantiles of the calibrated confidence, and only {distinct} of the "
        f"{REVIEW_STEPS + 2} asked for come out distinct: the isotonic fit collapsed almost "
        f"every pick onto a single probability, "
        f"because on the fitting block there was nothing to separate them by. A review queue "
        f"needs the confidence to *order* the picks, and this one does not yet - which is a "
        f"sharper statement than a poor error rate, and the one to carry into GE-0021."
    )


def _review_rows(points: tuple[ReviewPoint, ...]) -> str:
    """A handful of rows spread across the curve, by review share."""
    shown = [point for index, point in enumerate(points) if index % 4 == 0 or point.kept == 0]
    return "\n".join(
        f"| {point.review_share:.0%} | {point.threshold:.3f} | {point.kept} "
        f"| {point.remaining_error_rate:.3f} |"
        for point in shown
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-blocks", type=int, default=DEFAULT_TEST_BLOCKS)
    parser.add_argument(
        "--fit-blocks",
        type=int,
        default=None,
        help="sample the fine-tune interval instead of using all of it (for a quick run)",
    )
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    loaded = load_image_and_survey()
    if loaded is None:
        return 1
    image, survey = loaded
    ensemble = Ensemble.from_checkpoints(checkpoints())
    config = EvalConfig.from_yaml()
    tolerance = config.headline_tolerance_m
    if tolerance is None:
        raise ValueError("configs/eval.yaml must name a headline tolerance to group picks by")

    splits = load_splits()
    fine_tune, test = splits.fine_tune, splits.test_primary
    every_pick = list(load_picks(WELL))

    # The fitting half: the fine-tune block, entire.
    fit_range = overlap(image.md_range_m, fine_tune.logged_md_range_m(every_pick))
    fit_blocks = fine_tune.blocks(fit_range, BLOCK_HEIGHT_M, count=args.fit_blocks)
    log.info("fitting the calibrator on %d block(s) of the fine-tune interval", len(fit_blocks))
    fit_candidates = candidates_over(ensemble, image, survey, fit_blocks, tolerance_m=tolerance)
    fit_expert = to_borehole_frame(picks_inside(fine_tune.picks(every_pick), fit_blocks), survey)
    raw_scores, fit_correct = label(fit_candidates, fit_expert, tolerance_m=tolerance)
    if len(raw_scores) < RELIABILITY_BINS:
        log.warning("only %d candidate(s) on the fine-tune block", len(raw_scores))
    calibrator = Calibrator.fit(raw_scores, fit_correct)
    raw_curve = reliability(raw_scores, fit_correct, bins=RELIABILITY_BINS)
    calibrated_curve = reliability(calibrator(raw_scores), fit_correct, bins=RELIABILITY_BINS)

    # The reporting half: test blocks the calibrator never saw.
    test_range = overlap(image.md_range_m, test.logged_md_range_m(every_pick))
    test_blocks = test.blocks(test_range, BLOCK_HEIGHT_M, count=args.test_blocks)
    log.info("scoring %d test block(s)", len(test_blocks))
    test_candidates = candidates_over(ensemble, image, survey, test_blocks, tolerance_m=tolerance)
    test_expert = to_borehole_frame(picks_inside(test.picks(every_pick), test_blocks), survey)
    test_raw, test_correct = label(test_candidates, test_expert, tolerance_m=tolerance)
    calibrated_test = calibrator(test_raw)
    points = review_curve(
        calibrated_test, test_correct, thresholds=review_thresholds(calibrated_test)
    )

    figures = (reliability_figure(raw_curve, calibrated_curve), review_figure(points))
    report = score("06-ensemble-test", test_candidates, test_expert)
    print(f"\n{report.as_markdown()}\n")
    print(f"ECE raw {raw_curve.expected_calibration_error:.3f}")
    print(f"figures: {figures[0]}, {figures[1]}")
    if not args.no_record:
        wrote = record_result(
            report,
            notes=note(
                CalibrationRun(
                    ensemble=ensemble,
                    raw=raw_curve,
                    calibrated=calibrated_curve,
                    points=points,
                    fine_tune=fine_tune,
                    n_test_blocks=len(test_blocks),
                    n_candidates=len(test_candidates),
                    n_expert=len(test_expert),
                    tolerance_m=tolerance,
                )
            ),
        )
        print(f"recorded in {wrote}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
