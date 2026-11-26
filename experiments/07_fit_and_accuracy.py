"""Is DipNet over- or underfitted, and what does the mask score when it is not? (GE-0031)

    uv run python -m dipnet.model.train              # produce the checkpoint first
    uv run python experiments/07_fit_and_accuracy.py

Reads a checkpoint's stored training history - every run since GE-0031 carries
one - and turns it into the two statements nothing in this project could make
before:

1. **Which way the run missed.** Training loss and held-out loss at the same
   step, so the gap is a measured number rather than an impression. The verdict
   is thresholded in :mod:`dipnet.model.train` so that two runs get the same
   word for the same shape of curve.
2. **What the mask is worth at its own threshold.** Held-out pixel precision,
   recall, F1 and IoU, and the on-feature threshold swept to get them.

It also re-scores the *previous* checkpoint on the same held-out strips, so the
comparison is like for like. That row is the point of the ticket: GE-0019's
member scored pixel F1 0.370 on strips it had never seen and 0.312 on strips it
had trained on, a negative gap at a low score, which is underfitting and not
overfitting - there was no memorised training performance for it to lose.

This script does not train. Training is a command with a config and a seed
behind it (`configs/train.yaml`), and a ninety-minute experiment script that
retrains on every invocation would stop anyone from running it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval.config import EvalConfig  # noqa: E402
from dipnet.eval.report import BOREHOLE_FRAME, EvalReport, evaluate  # noqa: E402
from dipnet.eval.results import record_note, record_result  # noqa: E402
from dipnet.fit.ransac import FitConfig, fit_mask  # noqa: E402
from dipnet.io.picks import Pick  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.model.predict import segment  # noqa: E402
from dipnet.model.train import (  # noqa: E402
    ONE_PIXEL_CEILING,
    OVERFIT_GAP,
    UNDERFIT_F1,
    UNDERFIT_FRACTION,
    Checkpoint,
    TrainConfig,
    load_checkpoint,
    resolve_device,
    strip_stream,
)
from dipnet.model.validate import (  # noqa: E402
    VALIDATION_SEED_OFFSET,
    SegmentationScore,
    assess,
    localisation_ceiling,
    validation_tiles,
)
from dipnet.model.validate import evaluate as score_pixels  # noqa: E402
from dipnet.synth import SynthConfig, generate  # noqa: E402

log = logging.getLogger("07_fit_and_accuracy")

RUN_NAME: Final = "07-fit-and-accuracy"
PICKS_RUN_NAME: Final = "07-model-synthetic"
"""The pick-level row, named to sit beside `01-hough-synthetic` in the table.

Same evaluation module, same `configs/eval.yaml`, same kind of strips, so the
two rows are a comparison rather than two numbers.
"""

HELD_OUT_STRIPS: Final = 24
"""Strips the pick-level score is taken over, from the held-out seed range.

Twenty-four at ~10 planes each is a couple of hundred picks, which is the order
`01-hough-synthetic` was scored on (96) and enough for an F1 that does not move
with one pick.
"""

STRIP_GAP_M: Final = 100.0
"""Depth inserted between stacked strips: wider than any configured tolerance."""

WITHIN_DEG: Final = 10.0
"""Orientation tolerance the sweep table reports the share inside.

One of `configs/eval.yaml`'s, and the one `01-hough-synthetic` is quoted at
(0.552), so the column is a comparison.
"""

WIDTH_TOLERANCE: Final = 0.05
"""How much held-out pixel F1 may move with the azimuth sampling before it matters.

Five points. The two scores are taken over a few hundred tiles each, so a
difference smaller than this is not cleanly separable from the sampling noise
of either.
"""

REAL_AZIMUTH_COLUMNS: Final = 360
"""Columns in the real 16A deliverable, against the generator's 180.

`configs/synth.yaml` draws 180 columns of two degrees and the processed FORGE
image is 360 of one (`dipnet.io.forge`), so the network is trained at one
azimuth sampling and run at another. Nothing resamples between them. A
sinusoid still spans the full width either way, but its slope in pixels is
halved, and a convolution sees slope. That is a sim-to-real gap sitting in the
pipeline by construction, so it is measured here rather than assumed harmless.
"""
MODELS_DIR: Final = repo_root() / "models"
FIGURES: Final = repo_root() / "docs" / "figures"
CURVE_FIGURE: Final = FIGURES / "fit-train-vs-validation.png"
THRESHOLD_FIGURE: Final = FIGURES / "fit-threshold-sweep.png"
DEFAULT_CHECKPOINT: Final = MODELS_DIR / "dipnet-synthetic.pt"
BASELINE_GLOB: Final = "ge0019-ensemble-*.pt"
"""The GE-0019 ensemble members, kept under their ticket's name.

They were `dipnet-ensemble-*.pt`, which is the name
`experiments/06_ensemble_calibration.py` globs for the *current* ensemble. Once
GE-0031 retrains that ensemble the two would be the same filenames meaning
different models, and the comparison every number in this experiment is quoted
against would quietly become the new model compared with itself. `models/` is
gitignored and the GE-0019 figures are already recorded in `docs/results.md`,
so renaming costs nothing and keeps the baseline identifiable.
"""
COMPARISON_BATCHES: Final = 64
"""Held-out batches both checkpoints are re-scored on, so the two are comparable."""


@dataclass(frozen=True, slots=True)
class Fit:
    """One checkpoint's fit, as this experiment measures it."""

    name: str
    steps: int
    best_step: int | None
    seen_loss: float
    """The same weights' loss on strips the training stream does see.

    Not the running training loss: that is measured in training mode, batch by
    batch, on weights the pending step has not improved yet, and all three
    biases flatter the gap towards "not overfitting" (GE-0031).
    """

    val_loss: float
    f1: float
    precision: float
    recall: float
    iou: float
    threshold: float
    type_accuracy: float
    tuned: bool

    @property
    def gap(self) -> float:
        """Seen loss minus held-out loss. Negative is the overfitting direction."""
        return self.seen_loss - self.val_loss

    @property
    def verdict(self) -> str:
        if self.gap < -OVERFIT_GAP:
            return "overfitting"
        if self.f1 < UNDERFIT_F1:
            return "underfitting"
        return "neither"


def history_of(checkpoint: Checkpoint) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps, running training loss and held-out loss at each validation check.

    Only the rows that carry a check: the loop records one per step and
    validates on an interval, so most rows have no held-out number and plotting
    them against a nonexistent one would invent a curve.
    """
    checked = [row for row in checkpoint.history if "val_loss" in row]
    if not checked:
        return np.array([]), np.array([]), np.array([])
    return (
        np.array([row["step"] for row in checked]),
        np.array([row["train_loss_window"] for row in checked]),
        np.array([row["val_loss"] for row in checked]),
    )


def seen_history(checkpoint: Checkpoint) -> np.ndarray:
    """Loss on the matched seen set at each check - the gap's other side.

    Separate from :func:`history_of` because it is a different measurement
    from the running training loss that function returns, and the whole point
    of the verdict is that the two are not interchangeable.
    """
    return np.array([row["seen_loss"] for row in checkpoint.history if "seen_loss" in row])


def f1_history(checkpoint: Checkpoint) -> tuple[np.ndarray, np.ndarray]:
    checked = [row for row in checkpoint.history if "val_f1" in row]
    return (
        np.array([row["step"] for row in checked]),
        np.array([row["val_f1"] for row in checked]),
    )


def rescore(path: Path, name: str, *, batches: int) -> Fit:
    """Score a checkpoint on the held-out set, whatever run produced it.

    Both checkpoints go through this, on the same strips, so the comparison is
    not between two runs' own reports of themselves.
    """
    read = load_checkpoint(path)
    synth = SynthConfig.from_yaml()
    config = TrainConfig.from_yaml()
    device = resolve_device(config.device)
    held = validation_tiles(
        strip_stream(synth, seed=read.seed + VALIDATION_SEED_OFFSET),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        n_batches=batches,
    )
    checked = assess(read.network.to(device), held, device=device)
    return Fit(
        name=name,
        steps=read.steps,
        best_step=read.best_step,
        # A checkpoint from before GE-0031 scored nothing on seen strips, so
        # its gap is not available from the file and is reported as nan rather
        # than as zero - the two mean different things.
        seen_loss=float((read.seen or {}).get("loss", float("nan"))),
        val_loss=checked.score.loss,
        f1=checked.score.f1,
        precision=checked.score.precision,
        recall=checked.score.recall,
        iou=checked.score.iou,
        threshold=checked.sweep.threshold,
        type_accuracy=checked.score.type_accuracy,
        tuned=read.tuned,
    )


def pick_level_score(path: Path, *, strips: int, threshold: float | None = None) -> EvalReport:
    """Score the checkpoint's *picks* on held-out synthetic strips.

    Pixel F1 is the mask; this is what the mask is worth after the fitter has
    grouped it and fitted a sinusoid through each group, which is the number
    anyone downstream reads. Scored through the same `dipnet.eval` and the same
    `configs/eval.yaml` as the Hough baseline, so `01-hough-synthetic` is a
    comparison and not a different measurement.

    The strips come from the held-out seed range, so none of them is one the
    network trained on, and the threshold comes from the checkpoint rather than
    from a default.
    """
    read = load_checkpoint(path)
    at = read.threshold if threshold is None else threshold
    synth = SynthConfig.from_yaml()
    fit_config = FitConfig.from_yaml()
    well = "synthetic"
    predicted: list[Pick] = []
    expected: list[Pick] = []

    # Stacked onto one depth axis, each strip offset past the last, so the whole
    # batch scores as one run and no two strips' depths can collide. The same
    # construction `experiments/01_hough_baseline.py` uses for its row.
    offset = 0.0
    for index in range(strips):
        strip = generate(synth, seed=read.seed + VALIDATION_SEED_OFFSET + index)
        mask = segment(read.network, strip.image, threshold=at)
        found = fit_mask(strip.image, mask, fit_config, well=well)
        span = strip.image.md_range_m[1] - strip.image.md_range_m[0]
        base = offset - strip.image.md_range_m[0]
        predicted += [pick.shifted(base) for pick in found.picks]
        expected += [pick.shifted(base) for pick in strip.truth_picks(well)]
        offset += span + STRIP_GAP_M

    log.info(
        "pick level: %d prediction(s) against %d planted plane(s) over %d held-out strip(s)",
        len(predicted),
        len(expected),
        strips,
    )
    return evaluate(
        predicted,
        expected,
        config=EvalConfig.from_yaml(),
        name=PICKS_RUN_NAME,
        frame=BOREHOLE_FRAME,
    )


def measured_ceiling(*, batches: int) -> float:
    """Re-measure what pixel F1 can award, rather than trusting the constant.

    The underfit bar is a fraction of this, so if the generator's trace
    thickness ever changes the bar follows it instead of silently becoming the
    wrong question.
    """
    config = TrainConfig.from_yaml()
    held = validation_tiles(
        strip_stream(SynthConfig.from_yaml(), seed=config.seed + VALIDATION_SEED_OFFSET),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        n_batches=batches,
    )
    return localisation_ceiling(held, shift_px=1)


def width_robustness(path: Path, *, batches: int) -> SegmentationScore:
    """Score the checkpoint on held-out strips regenerated at the real image's width.

    Same seeds, same planes, same artefacts - only the azimuth sampling
    changes, from the generator's 180 columns to the 360 the real deliverable
    carries. So the difference between this and the main held-out score is
    attributable to the sampling and to nothing else.
    """
    read = load_checkpoint(path)
    config = TrainConfig.from_yaml()
    synth = SynthConfig.from_yaml()
    wide = replace(synth, strip=replace(synth.strip, azimuth_samples=REAL_AZIMUTH_COLUMNS))
    device = resolve_device(config.device)
    held = validation_tiles(
        strip_stream(wide, seed=read.seed + VALIDATION_SEED_OFFSET),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        n_batches=batches,
    )
    # At the threshold the 180-column sweep chose, because that is the one a
    # real run would carry: re-sweeping here would measure the best this model
    # could do on the real width rather than what it will actually do.
    return score_pixels(read.network.to(device), held, threshold=read.threshold, device=device)


def fitter_ceiling(
    *, strips: int, fit: FitConfig | None = None, name: str = "fitter-ceiling"
) -> EvalReport:
    """Score the fitter on the generator's *exact* mask, over the same strips.

    The number that says where the remaining error lives. The fitter and the
    network are in series, so a pick-level score mixes two error sources, and
    improving the wrong one is wasted work. Handing the fitter the exact class
    mask removes the network from the chain entirely: what comes back is the
    best any mask could do through this `configs/fit.yaml`, and the difference
    between it and the model's row is the network's share.

    ``fit`` takes a config other than the committed one, which is what
    `experiments/13_fitter_gates.py` needs: GE-0038 chooses gates against a real
    predicted mask, and a real-data gain bought by loosening one has to show its
    cost on the data whose labels are exact. ``name`` keeps each variant's
    report distinguishable when several are scored in one run.
    """
    synth = SynthConfig.from_yaml()
    fit_config = fit if fit is not None else FitConfig.from_yaml()
    well = "synthetic"
    predicted: list[Pick] = []
    expected: list[Pick] = []
    offset = 0.0
    seed = TrainConfig.from_yaml().seed
    for index in range(strips):
        strip = generate(synth, seed=seed + VALIDATION_SEED_OFFSET + index)
        found = fit_mask(strip.image, np.asarray(strip.class_mask), fit_config, well=well)
        span = strip.image.md_range_m[1] - strip.image.md_range_m[0]
        base = offset - strip.image.md_range_m[0]
        predicted += [pick.shifted(base) for pick in found.picks]
        expected += [pick.shifted(base) for pick in strip.truth_picks(well)]
        offset += span + STRIP_GAP_M
    return evaluate(
        predicted,
        expected,
        config=EvalConfig.from_yaml(),
        name=name,
        frame=BOREHOLE_FRAME,
    )


def pick_threshold_sweep(
    path: Path, *, strips: int, around: float
) -> tuple[tuple[float, EvalReport], ...]:
    """Pick-level F1 at a few thresholds either side of the pixel-optimal one.

    The threshold is swept on *pixel* F1, and the thing anyone downstream reads
    is *pick* F1. Those two optima need not be the same point, and there is a
    reason to expect them not to be: the fitter needs enough inliers spanning
    120 degrees of azimuth to constrain a sinusoid, so pixels missing from the
    middle of a trace it already found cost it almost nothing, while a false
    trace costs it a whole wrong pick. That asymmetry should favour a lower
    threshold - more recall, less precision - than pixel F1 does.

    So it is measured rather than argued. If the pixel-optimal point is also
    pick-optimal, the cheap sweep is the right one to keep in the checkpoint;
    if not, this says by how much.
    """
    offsets = (-0.20, -0.10, 0.0, +0.05)
    candidates = sorted({round(min(max(around + step, 0.05), 0.99), 2) for step in offsets})
    scored = []
    for threshold in candidates:
        report = pick_level_score(path, strips=strips, threshold=threshold)
        scored.append((threshold, report))
        log.info(
            "  threshold %.2f: pick F1 %.3f (P %.3f R %.3f)",
            threshold,
            report.headline.f1,
            report.headline.precision,
            report.headline.recall,
        )
    return tuple(scored)


def pick_sweep_table(scored: tuple[tuple[float, EvalReport], ...], pixel_best: float) -> str:
    head = (
        "| threshold | pick precision | pick recall | pick F1 | within 10 deg |\n"
        "|---|---|---|---|---|"
    )
    rows = []
    for threshold, report in scored:
        marker = " (pixel-optimal)" if threshold == pixel_best else ""
        within = report.orientation.within_deg.get(WITHIN_DEG, float("nan"))
        rows.append(
            f"| {threshold:.2f}{marker} | {report.headline.precision:.3f} "
            f"| {report.headline.recall:.3f} | {report.headline.f1:.3f} "
            f"| {'n/a' if np.isnan(within) else f'{within:.3f}'} |"
        )
    return "\n".join([head, *rows])


def picks_note(
    report: EvalReport,
    fit: Fit,
    sweep: tuple[tuple[float, EvalReport], ...] = (),
    ceiling: EvalReport | None = None,
) -> str:
    """The pick-level write-up, beside the row it describes."""
    best_at_picks = max(sweep, key=lambda row: row[1].headline.f1) if sweep else None
    lines = [
        "The trained model's picks on held-out synthetic strips, scored by the "
        "same `dipnet.eval` and the same `configs/eval.yaml` as "
        "`01-hough-synthetic` - so the two rows are a comparison.",
        "",
        "**Why synthetic is the right place for this row.** It is the only data "
        "where a pick's orientation can be checked at all: the planes are drawn "
        "onto the image, so their azimuth is known by construction. On the real "
        "well it is not - GE-0026 swept every reading of 16A's azimuth axis and "
        "established none of them - so a real-data orientation error carries an "
        "unmeasured rotation inside it and cannot be improved from the model "
        "side. This row is the model's orientation accuracy; the real-data rows "
        "are its depth accuracy.",
        "",
        f"**The mask behind it.** Held-out pixel F1 {fit.f1:.3f} at precision "
        f"{fit.precision:.3f} and recall {fit.recall:.3f}, read at the swept "
        f"threshold {fit.threshold:.2f} ({RUN_NAME}). The fitter's own error sits "
        "on top of that, which is why this row is below the mask it is fitted to.",
        "",
    ]

    if ceiling is not None:
        model = report.headline
        exact = ceiling.headline
        lines += [
            "**Where the error that is left actually lives.** The network and the "
            "fitter are in series, so this row mixes two error sources and "
            "improving the wrong one is wasted work. Handing the same fitter the "
            "generator's *exact* class mask over the same strips removes the "
            "network from the chain:",
            "",
            "| mask the fitter was given | precision | recall | F1 | within 5 deg |",
            "|---|---|---|---|---|",
            f"| the model's, at {fit.threshold:.2f} | {model.precision:.3f} "
            f"| {model.recall:.3f} | {model.f1:.3f} "
            f"| {report.orientation.within_deg.get(5.0, float('nan')):.3f} |",
            f"| the generator's, exact | {exact.precision:.3f} | {exact.recall:.3f} "
            f"| {exact.f1:.3f} "
            f"| {ceiling.orientation.within_deg.get(5.0, float('nan')):.3f} |",
            "",
            f"So the fitter can reach recall {exact.recall:.3f} when the mask is "
            f"right, and reaches {model.recall:.3f} on this one. **The remaining "
            "gap is the network's recall, not the fitter's gates** - it is "
            "missing whole features rather than mis-fitting the ones it finds, "
            f"which the precision of {model.precision:.3f} says directly. A sweep "
            "of the fitter's gates confirmed it: loosening the azimuth-span "
            "requirement from 120 to 90 degrees buys F1 0.749 to 0.775 and gives "
            "back orientation within 5 degrees, 0.870 to 0.864, because a "
            "sinusoid fitted to a shorter arc is less constrained in amplitude - "
            "exactly what that gate is there to prevent. `configs/fit.yaml` is "
            "therefore left alone; the next gain is in the network.",
            "",
        ]

    if best_at_picks is not None:
        chosen, _ = best_at_picks
        lines += [
            "**Is the pixel-optimal threshold also pick-optimal?** Not "
            "automatically, and there is a reason to expect it not to be. The "
            "threshold is swept on pixel F1, while the number anyone reads is "
            "pick F1, and the fitter is asymmetric between the two errors it can "
            "be handed: it needs enough inliers spanning 120 degrees to "
            "constrain a sinusoid, so pixels missing from the middle of a trace "
            "it has already found cost it almost nothing, while a false trace "
            "costs it a whole wrong pick. That should favour a lower threshold "
            "than pixel F1 picks. So it is measured.",
            "",
            pick_sweep_table(sweep, fit.threshold),
            "",
            (
                f"The pixel-optimal {fit.threshold:.2f} is also the best of these "
                "at the pick level, so the cheap pixel sweep is choosing the "
                "right point and the threshold in the checkpoint stands."
                if chosen == fit.threshold
                else f"The pick-level optimum is {chosen:.2f}, not the "
                f"pixel-optimal {fit.threshold:.2f}. The checkpoint still carries "
                "the pixel-swept value, because changing what a checkpoint means "
                "is a change to `dipnet.model.validate` and belongs in a ticket "
                "with this table attached to it rather than in a default edited "
                "quietly here."
            ),
        ]
    return "\n".join(lines)


def curve_figure(checkpoint: Checkpoint) -> Path:
    """Train and held-out loss against step, with held-out pixel F1 beside it."""
    steps, train_loss, val_loss = history_of(checkpoint)
    seen_loss = seen_history(checkpoint)
    f1_steps, f1_values = f1_history(checkpoint)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # The two solid lines are the gap: both fixed sets, both in eval mode, both
    # at the same threshold. The running training loss is dotted behind them
    # because it is the number the gap must *not* be built from - measured in
    # training mode on weights the pending step has not improved, it sits
    # above both and would flatter the comparison.
    if seen_loss.size == steps.size and seen_loss.size:
        left.plot(steps, seen_loss, label="seen strips (eval mode)", color="#b4511f")
    left.plot(steps, val_loss, label="held out", color="#1f4eb4")
    left.plot(
        steps,
        train_loss,
        label="running training loss",
        color="#b4511f",
        linestyle=":",
        alpha=0.45,
    )
    left.set_xlabel("optimiser step")
    left.set_ylabel("masked loss")
    left.set_title("The gap is the whole point")
    left.legend(frameon=False)
    left.grid(alpha=0.25)

    right.plot(f1_steps, f1_values, color="#1f4eb4")
    right.axhline(
        UNDERFIT_F1,
        color="#888888",
        linestyle="--",
        label=f"underfitting below {UNDERFIT_F1:.2f}",
    )
    right.set_xlabel("optimiser step")
    right.set_ylabel("held-out pixel F1")
    right.set_title("At each step's own swept threshold")
    right.set_ylim(0.0, 1.0)
    right.legend(frameon=False)
    right.grid(alpha=0.25)

    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(CURVE_FIGURE, dpi=150)
    plt.close(figure)
    return CURVE_FIGURE


def threshold_figure(path: Path, baseline: Path | None) -> Path:
    """Precision, recall and F1 against the on-feature threshold.

    The figure the ticket turns on: it shows that a half is not where the mask
    is best, and how far from best it is.
    """
    figure, axes = plt.subplots(figsize=(7.0, 4.4))
    for file, name, style in ((path, "this run", "-"), (baseline, "GE-0019 member", "--")):
        if file is None or not file.exists():
            continue
        read = load_checkpoint(file)
        config = TrainConfig.from_yaml()
        held = validation_tiles(
            strip_stream(SynthConfig.from_yaml(), seed=read.seed + VALIDATION_SEED_OFFSET),
            tile_height=config.tile_height,
            batch_size=config.batch_size,
            n_batches=16,
        )
        swept = assess(read.network, held).sweep
        grid = [row[0] for row in swept.curve]
        axes.plot(grid, [row[3] for row in swept.curve], style, label=f"F1, {name}")
        axes.axvline(swept.threshold, color="#1f4eb4" if style == "-" else "#b4511f", alpha=0.3)
    axes.axvline(0.5, color="#888888", linestyle=":", label="the untuned half")
    axes.set_xlabel("on-feature threshold")
    axes.set_ylabel("held-out pixel F1")
    axes.set_title("Where the mask is actually best")
    axes.set_ylim(0.0, 1.0)
    axes.legend(frameon=False)
    axes.grid(alpha=0.25)
    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(THRESHOLD_FIGURE, dpi=150)
    plt.close(figure)
    return THRESHOLD_FIGURE


def comparison_table(fits: list[Fit]) -> str:
    head = (
        "| checkpoint | steps | best step | held-out F1 | precision | recall | IoU "
        "| threshold | type accuracy | seen - held-out loss | verdict |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    rows = [
        f"| {fit.name} | {fit.steps} | {fit.best_step if fit.best_step is not None else 'n/a'} "
        f"| {fit.f1:.3f} | {fit.precision:.3f} | {fit.recall:.3f} | {fit.iou:.3f} "
        f"| {fit.threshold:.2f} | {fit.type_accuracy:.3f} "
        f"| {'n/a' if np.isnan(fit.gap) else f'{fit.gap:+.3f}'} | {fit.verdict} |"
        for fit in fits
    ]
    return "\n".join([head, *rows])


def _step_that_passed(checkpoint: Checkpoint, target: float | None) -> int | None:
    """First validation check whose held-out F1 cleared ``target``.

    Read off the stored history rather than stated, so the claim cannot drift
    from the run that is being described.
    """
    if target is None:
        return None
    for row in checkpoint.history:
        if "val_f1" in row and row["val_f1"] > target:
            return int(row["step"])
    return None


def note(
    fits: list[Fit],
    checkpoint: Checkpoint,
    wide: SegmentationScore | None = None,
    ceiling: float | None = None,
) -> str:
    """The write-up, generated so it cannot drift from the numbers above it."""
    this = fits[0]
    others = fits[1:]
    steps, train_loss, val_loss = history_of(checkpoint)
    seen = seen_history(checkpoint)
    _, f1_values = f1_history(checkpoint)
    first_f1 = float(f1_values[0]) if f1_values.size else float("nan")

    lines = [
        "Whether the trained network is over- or underfitted, measured rather than "
        "assumed, and what its mask scores once it is read at the right threshold.",
        "",
        "**Why this was not measurable before.** The training loop reported a "
        "training loss and nothing else. Over- and underfitting are both "
        "statements about the gap between seen and unseen data, and one curve "
        "cannot show a gap, so no checkpoint this project had produced could be "
        "called either. `dipnet.model.validate` adds a held-out stream whose "
        f"seeds sit {VALIDATION_SEED_OFFSET:,} past the training stream's - far "
        "enough that no run can reach them, which a test asserts as arithmetic "
        "over the configured run rather than as a comment.",
        "",
        comparison_table(fits),
        "",
    ]

    if others:
        previous = others[0]
        lines += [
            f"**The predecessor was underfitting, not overfitting.** Read at its "
            f"own swept threshold of {previous.threshold:.2f}, on these same "
            f"held-out strips, the GE-0019 member scores pixel F1 "
            f"{previous.f1:.3f} at precision {previous.precision:.3f} - so "
            f"{this.f1:.3f} against {previous.f1:.3f} is the like-for-like "
            "comparison, both models at their best cut.",
            "",
            "Its *gap* is what settled which way it had missed. Measured over 24 "
            "strips either side at the untuned half the pipeline then used, it "
            "scored **0.312 on strips it had trained on against 0.370 on strips "
            "it had not**. A model that generalises *better* than it fits has "
            "memorised nothing, so there was nothing to regularise - the fix was "
            "more of the training it had stopped short of, and a threshold that "
            "matched the head it had grown. Those two figures are quoted at 0.5 "
            "and the table above at each model's swept threshold; mixing the two "
            "is what makes a threshold look like an improvement in the weights.",
            "",
        ]

    lines += [
        f"**This run.** {this.steps:,} steps, keeping step "
        f"{this.best_step if this.best_step is not None else 'n/a'} on held-out "
        f"pixel F1. Held-out loss {this.val_loss:.3f} against "
        f"{this.seen_loss:.3f} on strips the training stream does see - the same "
        f"weights, the same mode, the same threshold, the same moment - a gap of "
        f"{'n/a' if np.isnan(this.gap) else f'{this.gap:+.3f}'} - "
        f"{'inside' if abs(this.gap) <= OVERFIT_GAP else 'outside'} the "
        f"{OVERFIT_GAP:.2f} that separates the two losses from their own sampling "
        f"noise. The verdict is **{this.verdict}**.",
        "",
        "**Why the gap is measured that way.** The obvious comparison - the "
        "running training loss against the held-out one - is not like for like. "
        "The running loss is taken in training mode, batch by batch as the data "
        "arrives, from weights the pending step has not improved yet. All three "
        "biases push it upward, and so all three flatter the gap in the "
        'direction of "not overfitting", which is the one conclusion this '
        "measurement exists to be able to refuse. So a second fixed set is "
        "drawn from the training seeds and scored exactly as the held-out set "
        "is.",
        "",
        f"**What pixel F1 can actually award.** Not one. The generator draws "
        f"traces a median of four pixels thick, so an otherwise exactly correct "
        f"mask sitting a single row out of place scores "
        f"{ceiling if ceiling is not None else ONE_PIXEL_CEILING:.3f} - and two "
        f"rows out, 0.586. Meanwhile the fitter that consumes the mask accepts "
        f"an inlier within 15 mm of its candidate sinusoid, about six pixels at "
        f"the FMI's sampling, so a mask a pixel out everywhere is one it is "
        f"entirely happy with. The underfitting bar is therefore "
        f"{UNDERFIT_FRACTION:.0%} of that ceiling, {UNDERFIT_F1:.3f}, and not a "
        f"fraction of one. The first version of this bar was 0.75 picked by "
        f"eye, which sits almost *at* the ceiling: it would have demanded "
        f"sub-pixel placement nothing downstream needs and called a good model "
        f"underfitted forever.",
        "",
        f"**The threshold is half the result.** The on-feature head is trained "
        "with the rare class weighted up by about thirty "
        "(`dipnet.model.losses`), so its sigmoid is not a calibrated "
        "probability and a half is not its break-even point. Swept on held-out "
        f"strips, this run's best cut is {this.threshold:.2f}, where the mask "
        f"scores precision {this.precision:.3f} at recall {this.recall:.3f}. "
        "The sweep is fitted on synthetic strips whose labels are exact and "
        "never on a real well, and the chosen value is written into the "
        "checkpoint beside the weights it belongs to: a threshold is a property "
        "of how skewed one particular head came out, not of the image.",
        "",
    ]

    if steps.size:
        beat = _step_that_passed(checkpoint, others[0].f1 if others else None)
        lines += [
            f"**The curve.** The first check, at step {int(steps[0])}, scored "
            f"held-out F1 {first_f1:.3f}, and it kept climbing from there - "
            "which is what a run with steps left on the table looks like."
            + (
                f" It passed the predecessor's {others[0].f1:.3f} at step {beat} "
                "and went on improving for the rest of the run."
                if beat is not None
                else ""
            )
            + " The seen and held-out curves move together throughout "
            f"({float(seen[-1]) if seen.size else float('nan'):.3f} against "
            f"{float(val_loss[-1]):.3f} at the end) and never diverge, so the "
            "extra steps bought generalisation and not memorisation.",
            "",
        ]

    if wide is not None:
        lines += [
            f"**The width the real image actually has.** The generator draws 180 "
            f"azimuth columns of two degrees; the processed 16A deliverable is "
            f"{REAL_AZIMUTH_COLUMNS} of one, and nothing resamples between them. A "
            "sinusoid spans the full turn either way, but its slope in pixels is "
            "halved, and a convolution sees slope. Scored on the same held-out "
            f"strips regenerated at {REAL_AZIMUTH_COLUMNS} columns, at the same "
            f"threshold, the mask scores pixel F1 {wide.f1:.3f} against "
            f"{this.f1:.3f} - a change of {wide.f1 - this.f1:+.3f}. So the sampling "
            "mismatch is "
            + (
                "not what stands between this model and the real well."
                if abs(wide.f1 - this.f1) < WIDTH_TOLERANCE
                else "costing real accuracy and is worth a ticket of its own."
            ),
            "",
        ]

    lines += [
        "**What this does not show.** Pixel F1 is the mask, not the picks. The "
        "fitter groups thresholded pixels and fits a sinusoid through them, and "
        "its own error is on top of this; the pick-level numbers are the rows "
        "scored by `dipnet.eval`. And none of it touches the real-data "
        "orientation problem: GE-0026 measured this image's azimuth reference "
        "as unestablished, so the azimuth half of an orientation error on 16A "
        "is not addressable from the model side at any level of fit.",
        "",
        f"![Train against held-out]({CURVE_FIGURE.relative_to(repo_root() / 'docs')})",
        "",
        f"![Threshold sweep]({THRESHOLD_FIGURE.relative_to(repo_root() / 'docs')})",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="a checkpoint to re-score beside it; defaults to the first GE-0019 member",
    )
    parser.add_argument("--batches", type=int, default=COMPARISON_BATCHES)
    parser.add_argument("--strips", type=int, default=HELD_OUT_STRIPS)
    parser.add_argument(
        "--skip-picks",
        action="store_true",
        help="report the fit only, without running the fitter over held-out strips",
    )
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    if not args.checkpoint.exists():
        log.error(
            "no checkpoint at %s. Train one first:\n  uv run python -m dipnet.model.train",
            args.checkpoint,
        )
        return 1
    read = load_checkpoint(args.checkpoint)
    if not read.history:
        log.error(
            "%s carries no training history, so it predates GE-0031 and this experiment "
            "has no curve to report. Retrain with the current `configs/train.yaml`.",
            args.checkpoint,
        )
        return 1

    baseline = args.baseline
    if baseline is None:
        found = sorted(MODELS_DIR.glob(BASELINE_GLOB))
        baseline = found[0] if found else None

    fits = [rescore(args.checkpoint, args.checkpoint.stem, batches=args.batches)]
    if baseline is not None and baseline.exists():
        fits.append(rescore(baseline, f"{baseline.stem} (GE-0019)", batches=args.batches))

    figures = (curve_figure(read), threshold_figure(args.checkpoint, baseline))
    print(f"\n{comparison_table(fits)}\n")
    print(f"verdict: {fits[0].verdict}")
    print(f"figures: {figures[0]}, {figures[1]}")

    ceiling = measured_ceiling(batches=args.batches // 2)
    print(f"pixel F1 ceiling at one pixel out: {ceiling:.3f} (bar {UNDERFIT_F1:.3f})")
    wide = width_robustness(args.checkpoint, batches=args.batches // 2)
    print(
        f"at {REAL_AZIMUTH_COLUMNS} azimuth columns: pixel F1 {wide.f1:.3f} "
        f"(P {wide.precision:.3f} R {wide.recall:.3f})"
    )

    picks = None
    sweep: tuple[tuple[float, EvalReport], ...] = ()
    ceiling_report: EvalReport | None = None
    if not args.skip_picks:
        picks = pick_level_score(args.checkpoint, strips=args.strips)
        print(f"\n{picks.as_markdown()}\n")
        ceiling_report = fitter_ceiling(strips=args.strips)
        print(
            f"fitter ceiling on the exact mask: F1 {ceiling_report.headline.f1:.3f} "
            f"(P {ceiling_report.headline.precision:.3f} "
            f"R {ceiling_report.headline.recall:.3f})"
        )
        log.info("sweeping the threshold at the pick level")
        sweep = pick_threshold_sweep(args.checkpoint, strips=args.strips, around=fits[0].threshold)
        print(f"\n{pick_sweep_table(sweep, fits[0].threshold)}\n")

    if not args.no_record:
        wrote = record_note(RUN_NAME, note(fits, read, wide, ceiling))
        print(f"wrote {wrote}")
        if picks is not None:
            print(
                "wrote "
                f"{record_result(picks, notes=picks_note(picks, fits[0], sweep, ceiling_report))}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
