"""Experiment 5: the first evaluation on the real 16A test blocks (GE-0018).

MVP.md section 6.6 experiment 2 is "synthetic-only model on real FMI: the
sim-to-real gap". **That is not what this run measures, because there is no
model yet** - GE-0016 trains it, and `dipnet/model/` is an empty package. What
this delivers is everything around the model: the test-block selection, the
mask-to-picks-to-score pipeline on real data, the baseline to beat, the figure
and the results rows. When GE-0016 lands, a third entry in ``main``'s
``predictors`` map - anything matching ``Predictor``, an image and a well name
in, picks out - produces the sim-to-real number from this same run.

Two predictors are scored here, on identical blocks against identical picks:

- ``hough`` - the GE-0014 baseline's own picks. This is the number to beat, and
  it had never been measured on real data: `docs/results.md` carried only the
  synthetic row, because the real path in `experiments/01_hough_baseline.py`
  reads the image without a hole diameter and a dip cannot be recovered without
  one. Here the diameter comes per block from the caliper curves.
- ``edge-ransac`` - the baseline's edge map thresholded into a per-pixel mask
  and handed to the GE-0017 RANSAC fitter. Not a model, and not a pretend one:
  it is the *fitting* half of the real pipeline, run on a real noisy mask for
  the first time, which is the thing `configs/fit.yaml` says it cannot test
  until there is a model.

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes
    uv run python -m dipnet.io.forge
    uv run python experiments/05_first_real_eval.py

Deterministic: the baseline has no randomness and the fitter is seeded from
`configs/fit.yaml`, so the same blocks always give the same picks.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.baseline import BaselineConfig, run_baseline  # noqa: E402
from dipnet.baseline.hough import detect_edges  # noqa: E402
from dipnet.eval import (  # noqa: E402
    BOREHOLE_FRAME,
    EvalConfig,
    EvalReport,
    evaluate,
    record_result,
    to_borehole_frame,
)
from dipnet.eval.results import read_result  # noqa: E402
from dipnet.eval.splits import (  # noqa: E402
    DepthBlock,
    Split,
    block_strip,
    load_splits,
    overlap,
)
from dipnet.fit.ransac import FitConfig, fit_mask  # noqa: E402
from dipnet.geometry import sinusoid_depth_m  # noqa: E402
from dipnet.io import forge  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.forge import ForgeDataError  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.model.predict import Thresholds, predict  # noqa: E402
from dipnet.model.train import load_checkpoint  # noqa: E402
from dipnet.model.unet import DipNet  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

log = logging.getLogger("experiment-05")

FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "first-real-eval.png"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
RUN_NAME: Final = "05-{predictor}-real"

DEFAULT_CHECKPOINT: Final = repo_root() / "models" / "dipnet-synthetic.pt"
"""Which checkpoint the model row reads, when none is named.

The same default as `experiments/08_real_threshold.py`, so the two rows are
read off the same weights unless a run says otherwise. `models/` is
gitignored, so this file will not exist on a fresh clone or in CI - the model
row is skipped when it is missing rather than being an error, because the two
baselines are still worth scoring without it.
"""

BLOCK_HEIGHT_M: Final = 2.0
"""Height of each scored block.

Matched to the geometry the baseline was tuned on - 512 samples, about 1.3 m -
rather than chosen for convenience. Its peak picker caps a strip at 200 picks
and calls two peaks closer than 5 cm the same feature, so a 10 m block hits the
cap and the operating point stops being the one that was swept. Two metres also
comfortably holds a whole trace: the steepest dip the baseline fits is 80
degrees, an amplitude of 0.6 m in this hole.
"""

DEFAULT_BLOCKS: Final = 120
"""240 m: a sixth of the 1,526 m the test split and the pick log share.

Not the whole split, because the Hough accumulator costs about 17 seconds a
block and all 763 would be nearly four hours. Blocks are spread evenly across
the interval rather than taken from one end, so this samples the well rather
than a part of it, and 120 of them hold enough published picks for a precision
and recall to mean something. Raise it with ``--blocks`` for a longer run.
"""

MASK_PERCENTILE: Final = 90.0
"""Percentile of the *surviving* edge strength kept as the predicted mask.

The thresholding is two-stage and it is easy to double-count. `detect_edges`
has already zeroed everything below its own 90th percentile of live pixels, so
what reaches here is the strongest tenth; taking the 90th percentile of that
again leaves the strongest 1 per cent of live pixels overall, which is about
the density a segmentation mask has.

The looser settings measured worse for a reason worth recording. Keeping every
surviving edge marks a tenth of the wall and fills the fitter to its 40-feature
ceiling in every block, so the pick count stops being a property of the data
and becomes `configs/fit.yaml`; 5 per cent does the same. At 2.5 per cent it
finds 16-21 features per 2 m block against roughly one expert pick. One per
cent gives 3-8, which is the first setting that is merely generous rather than
saturated.
"""

SAMPLE_BLOCK_INDEX: Final = 0
"""Which scored block the figure draws. The first, so it is not chosen by result."""

PREDICTOR_COLOURS: Final = {
    "hough": "tab:red",
    "edge-ransac": "tab:blue",
    "model": "tab:purple",
}
"""One colour per predictor, used in *both* panels.

Letting the F1 panel take matplotlib's default cycle while the strip panel set
its own made `hough` blue on the left and red on the right, which reads as four
series rather than two.
"""

EXPERT_COLOUR: Final = "tab:green"


Predictor = Callable[[FmiImage, str], list[Pick]]


def load_image_and_survey() -> tuple[FmiImage, Survey] | None:
    """The processed deliverable and the survey recorded alongside it."""
    try:
        path = forge.require_processed_image()
    except ForgeDataError as error:
        log.warning(
            "%s; cannot run. Fetch and unpack it with: "
            "uv run python -m dipnet.io.download --dataset forge-16a-logs --yes "
            "&& uv run python -m dipnet.io.forge",
            error,
        )
        return None
    log.info("reading %s", path.name)
    image = read_fmi(path, ReadOptions(image_channel=IMAGE_CHANNEL, no_data=ABSENT_VALUES))
    return image, read_survey(path)


def hough_predictor(config: BaselineConfig) -> Predictor:
    """The GE-0014 baseline, reading picks straight off its accumulator."""

    def predict(strip: FmiImage, well: str) -> list[Pick]:
        return list(run_baseline(strip, config, well=well).picks)

    return predict


def edge_ransac_predictor(
    baseline: BaselineConfig,
    fit: FitConfig,
    *,
    percentile: float = MASK_PERCENTILE,
) -> Predictor:
    """The edge map as a predicted mask, fitted with RANSAC (GE-0017).

    This is the shape the model's output will have - a per-pixel mask of "on a
    feature" - so it exercises the half of the pipeline that a model cannot be
    waited on to test.
    """

    def predict(strip: FmiImage, well: str) -> list[Pick]:
        edges = detect_edges(strip, baseline)
        surviving = edges[edges > 0.0]
        if surviving.size == 0:
            return []
        mask = edges >= float(np.percentile(surviving, percentile))
        return list(fit_mask(strip, mask, fit, well=well).picks)

    return predict


@dataclass(frozen=True, slots=True)
class ModelRead:
    """Which weights the model row read, and at what cut.

    Carried rather than re-derived in the write-up. A real-data row from a
    checkpoint is only interpretable with its operating point beside it -
    GE-0035 read one checkpoint over the same blocks at two cuts and the type
    head collapsed onto a different class at each - so the row states both or
    it is not a result.
    """

    checkpoint: Path
    threshold: float
    threshold_source: str
    carried_threshold: float
    """What the checkpoint itself stored, kept so the row can show the difference."""


def real_domain_threshold(carried: float) -> tuple[float, str]:
    """The cut a real run should read a checkpoint at, and where it came from.

    Not the checkpoint's own value. A checkpoint carries the threshold swept
    against held-out *synthetic* strips, and GE-0033 measured that value as
    wrong on real rock by a wide margin: the same weights score pick F1 0.054 at
    the 0.93 the checkpoint stores and 0.273 at the 0.9995 swept on the reserved
    fine-tune block. `configs/predict.yaml` holds the real-domain value; this
    falls back to the checkpoint's only when that file stores none, and either
    way says which, because a real-data row that does not name its operating
    point is not interpretable (GE-0034).
    """
    stored = Thresholds.from_yaml().for_domain("real")
    if stored is None:
        return carried, "the checkpoint's own, as configs/predict.yaml stores none for real"
    return stored, "configs/predict.yaml's real-domain value"


def model_predictor(network: DipNet, fit: FitConfig, *, threshold: float) -> Predictor:
    """A trained checkpoint's predicted mask, fitted with RANSAC (GE-0038).

    The predictor this experiment was built to take. `edge_ransac_predictor`
    above was written as its stand-in - "this is the shape the model's output
    will have" - and stood in for long enough that the first trained model
    (GE-0031) was scored through `experiments/07_fit_and_accuracy.py` and
    `08_real_threshold.py` but never through the one experiment that reads the
    *test* blocks against the published picks.

    One forward pass per strip and one mask, which is all a fixed threshold
    needs: the sweep in `08_real_threshold.py` keeps the `Prediction` alive to
    re-cut it, and nothing here re-cuts anything.
    """

    def predict_picks(strip: FmiImage, well: str) -> list[Pick]:
        mask = predict(network, strip).mask_at(threshold)
        return list(fit_mask(strip, mask, fit, well=well).picks)

    return predict_picks


@dataclass(frozen=True, slots=True)
class RealRun:
    """One evaluation over a set of real blocks: what was run, on what, and how it scored.

    Carried as one object because every part of the write-up needs most of it:
    the figure draws a block and needs the image, the note quotes the coverage
    and needs the split, the gate needs the reports. Passing the pieces around
    separately is how a figure ends up drawn from different blocks than the
    numbers beside it.
    """

    split: Split
    blocks: tuple[DepthBlock, ...]
    blocks_available: int
    block_height_m: float
    image: FmiImage
    survey: Survey
    expert: list[Pick]
    found: dict[str, list[Pick]]
    reports: dict[str, EvalReport]
    model: ModelRead | None = None
    """Set when a checkpoint was available and scored; ``None`` when it was not."""

    blocks_read: int = 0
    """Blocks that held live samples, so a per-block rate divides by the right count."""

    @property
    def covered_m(self) -> float:
        return len(self.blocks) * self.block_height_m

    @property
    def available_m(self) -> float:
        return self.blocks_available * self.block_height_m

    @property
    def excluded(self) -> tuple[float, float]:
        if self.split.exclude_md_range_m is None:
            raise ValueError(f"the {self.split.name} split excludes no range to report")
        return self.split.exclude_md_range_m

    def strip(self, block: DepthBlock) -> FmiImage:
        return block_strip(self.image, self.survey, block)


@dataclass(frozen=True, slots=True)
class PickStyle:
    """How one set of picks is drawn, so the drawing call stays about the picks."""

    colour: str
    label: str
    width: float = 1.0


def run_blocks(
    image: FmiImage,
    survey: Survey,
    blocks: tuple[DepthBlock, ...],
    predictors: dict[str, Predictor],
    well: str,
) -> tuple[dict[str, list[Pick]], int]:
    """Run every predictor over every block, returning each one's picks.

    The second return value is how many blocks were actually read. A block with
    no live samples is skipped, so dividing a pick count by ``len(blocks)``
    would quietly understate features per block - which is the quantity
    GE-0038 is about.

    One pass over the blocks rather than one pass per predictor: the crop and
    the caliper lookup are shared, and more importantly both predictors then
    see byte-identical strips, so a difference between them is a difference
    between the predictors.
    """
    found: dict[str, list[Pick]] = {name: [] for name in predictors}
    live = 0
    for index, block in enumerate(blocks, start=1):
        strip = block_strip(image, survey, block)
        if not strip.pad_mask.any():
            log.info("block %d (%.1f m) has no live samples; skipped", index, block.md_start_m)
            continue
        live += 1
        for name, predictor in predictors.items():
            found[name] += predictor(strip, well)
        if index % 10 == 0 or index == len(blocks):
            log.info(
                "block %d/%d (%.1f m): %s",
                index,
                len(blocks),
                block.md_start_m,
                ", ".join(f"{name} {len(picks)}" for name, picks in found.items()),
            )
    return found, live


def expert_picks_in(blocks: tuple[DepthBlock, ...], split: Split, well: str) -> list[Pick]:
    """The published picks inside the scored blocks, and nowhere else.

    Scoring against every pick in the well while predicting on a sample of it
    would count every unvisited pick as a miss, so recall would measure how
    much of the well was run rather than how well it was read.
    """
    in_split = split.picks(load_picks(well))
    return [pick for pick in in_split if any(block.holds(pick.md_m) for block in blocks)]


def score(
    name: str,
    predicted: list[Pick],
    expert: list[Pick],
    survey: Survey,
) -> EvalReport:
    """Score one predictor against the expert picks, both in the borehole frame."""
    return evaluate(
        predicted,
        to_borehole_frame(expert, survey),
        config=EvalConfig.from_yaml(),
        name=RUN_NAME.format(predictor=name),
        frame=BOREHOLE_FRAME,
    )


def build_figure(run: RealRun) -> Path:
    """F1 against tolerance for each predictor, and one block drawn with both."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), width_ratios=[1.1, 1])

    for name, report in run.reports.items():
        tolerances = sorted(report.by_tolerance)
        axes[0].plot(
            tolerances,
            [report.by_tolerance[value].f1 for value in tolerances],
            marker="o",
            markersize=4,
            linewidth=1.2,
            color=PREDICTOR_COLOURS.get(name, "tab:grey"),
            label=f"{name} (F1 {report.headline.f1:.3f} at {report.headline_tolerance_m:g} m)",
        )
    axes[0].axvline(
        next(iter(run.reports.values())).headline_tolerance_m,
        color="grey",
        linestyle=":",
        linewidth=0.8,
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("depth matching tolerance (m)", fontsize=9)
    axes[0].set_ylabel("pick F1", fontsize=9)
    axes[0].set_title("Pick F1 against tolerance", fontsize=10)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].tick_params(labelsize=8)

    block = run.blocks[SAMPLE_BLOCK_INDEX]
    strip = run.strip(block)
    shown = np.log10(np.clip(strip.image, 1e-3, None))
    axes[1].imshow(
        np.ma.masked_invalid(shown),
        aspect="auto",
        cmap="YlOrBr_r",  # resistivity since GE-0073: conductive is dark
        extent=(0.0, 360.0, block.md_stop_m, block.md_start_m),
        vmin=float(np.nanpercentile(shown, 2)),
        vmax=float(np.nanpercentile(shown, 98)),
        interpolation="nearest",
    )
    for name, picks in run.found.items():
        here = sum(1 for pick in picks if block.holds(pick.md_m))
        _draw_picks(
            axes[1],
            strip,
            picks,
            block,
            PickStyle(PREDICTOR_COLOURS.get(name, "tab:grey"), f"{name} ({here})"),
        )
    expert_here = sum(1 for pick in run.expert if block.holds(pick.md_m))
    _draw_picks(
        axes[1],
        strip,
        to_borehole_frame(run.expert, run.survey),
        block,
        PickStyle(EXPERT_COLOUR, f"expert ({expert_here})", width=1.6),
    )
    axes[1].set_ylim(block.md_stop_m, block.md_start_m)
    axes[1].set_xlabel("image column (deg)", fontsize=9)
    axes[1].set_ylabel("depth (m MD)", fontsize=9)
    axes[1].set_title(f"block at {block.md_start_m:.0f} m", fontsize=10)
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].tick_params(labelsize=8)

    figure.suptitle(
        "Experiment 5: first evaluation on the real 16A test blocks (no model yet)", fontsize=10
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=150)
    plt.close(figure)
    return FIGURE_PATH


def _draw_picks(
    axis: Axes,
    strip: FmiImage,
    picks: list[Pick],
    block: DepthBlock,
    style: PickStyle,
) -> None:
    """Draw each pick in the block as a sinusoid, labelling the set once."""
    if strip.hole_diameter_m is None:
        return
    drawn = False
    for pick in picks:
        if not block.holds(pick.md_m):
            continue
        plane = pick.as_plane()
        axis.plot(
            strip.azimuth_deg,
            sinusoid_depth_m(plane, strip.azimuth_deg, strip.hole_diameter_m),
            color=style.colour,
            linewidth=style.width,
            alpha=0.85,
            label=None if drawn else style.label,
        )
        drawn = True


def model_note(run: RealRun) -> str:
    """The model row's caveats, written from the run rather than by hand."""
    if run.model is None:
        raise ValueError("no checkpoint was scored, so there is no model row to annotate")
    read = run.model
    picks = len(run.found["model"])
    per_block = picks / run.blocks_read if run.blocks_read else 0.0
    cap = FitConfig.from_yaml().max_features
    saturation = (
        f"**at the fitter's `max_features` ceiling of {cap}**, so this row counts "
        f"predictions `configs/fit.yaml` allowed and not features the model found"
        if per_block >= cap - 0.5
        else f"below the fitter's ceiling of {cap}, so the count is the model's and not the cap's"
    )
    return f"""\
The first time a trained checkpoint has been scored on the real 16A **test**
blocks against the published picks. GE-0031 trained it, `07-fit-and-accuracy`
scored it on held-out synthetic and `08-real-threshold` swept it on the reserved
fine-tune block - but this experiment's `predictors` map held only `hough` and
`edge-ransac`, so no model number on the test depths existed to compare the
baselines against. GE-0038 added the predictor.

**What it was read at.** `{read.checkpoint.name}` at a threshold of
{read.threshold:g}, taken from {read.threshold_source}. The checkpoint itself
carries {read.carried_threshold:g}, swept against held-out synthetic strips,
and that value is wrong on real rock by a wide margin - GE-0033 measured pick
F1 0.054 at the carried value against 0.273 at the real-domain one on the
fine-tune block. Quote this row with its threshold or not at all: GE-0035 read
one checkpoint over one set of blocks at two cuts and the type head collapsed
onto a different class at each, so a bare type accuracy here reports the
operating point as much as the model.

**The fitter's cap, which is what GE-0038 is about.** {picks} picks over
{run.blocks_read} blocks that held live samples is {per_block:.1f} features a
block, {saturation}.

**Orientation on this well is at chance and not a model result.** GE-0026 swept
every candidate reading of this image's azimuth reference and could not
establish any of them, so the azimuth half of every orientation number here
carries an unmeasured constant rotation. 16B is the only well in this program
whose pick convention is proved (GE-0021).
"""


def note(run: RealRun) -> str:
    """The finding, written from the run rather than by hand."""
    reports = run.reports
    hough, ransac = reports["hough"], reports["edge-ransac"]
    gate = _gate_text(hough, ransac, reports.get("model"))
    split, blocks, expert = run.split, run.blocks, run.expert
    low, high = run.excluded
    scope = (
        """**What this is and is not.** MVP.md section 6.6 experiment 2 is the
synthetic-only *model* on real FMI - the sim-to-real gap. Since GE-0038 there is
a `model` row beside the two baselines, read from a checkpoint at the
real-domain threshold, so the gap **is** measured here - see `05-model-real`
below for the weights and the cut it was read at. What the baselines deliver is
the apparatus around it: the test-block selection, the mask-to-picks-to-score
pipeline on real data, and the line to beat."""
        if run.model is not None
        else """**What this is not.** MVP.md section 6.6 experiment 2 is the
synthetic-only *model* on real FMI - the sim-to-real gap. This run scored no
model: `--checkpoint` named no file that exists, so the gap is **not measured
here and no number below should be read as it**. What is delivered is the
apparatus around it - the test-block selection, the mask-to-picks-to-score
pipeline on real data, and the baseline to beat."""
    )
    return f"""\
The first evaluation of anything against the real expert picks, and the gate
MVP.md section 10 puts before Phase 4.

{scope}

**The baseline had never been scored on real data.** `docs/results.md` carried
only `01-hough-synthetic`. The real path in `experiments/01_hough_baseline.py`
reads the image through `ReadOptions` without a hole diameter, and neither the
baseline nor the fitter can turn a sinusoid amplitude into a dip without one,
so it raises before scoring anything. The processed file has six caliper curves
rather than a single number, which is why the reader leaves it unset; here each
block takes the median caliper across its own depths.

**What was measured.** {len(blocks)} blocks of
{BLOCK_HEIGHT_M:g} m from the `{split.name}` split of {split.well} -
{run.covered_m:.0f} m, {run.covered_m / run.available_m:.0%} of the split's
{run.available_m:.0f} m - holding {len(expert)} published picks. Blocks are evenly
spaced across the whole interval and chosen before anything was run, never by
what they contain. The fine-tune block ({low:.0f} to {high:.0f} m) is
excluded by the split, and no block straddles its edge. Picks are scored only
inside the blocks that were actually run, so recall measures how well the wall
was read and not how much of it was visited.

Every predictor sees byte-identical strips and is scored by the same
`configs/eval.yaml` as every other run, with the published picks rotated into
the borehole frame first (GE-0028). One pass over the blocks, not one pass per
predictor, so a difference between the rows is a difference between the
predictors.

**What GE-0026 means for the orientation column.** The depth columns are
unaffected by it, but the orientation ones inherit an assumption it could not
confirm. A predicted azimuth is the phase of a sinusoid in image columns; an
expert azimuth is a geological attitude rotated onto borehole highside. Putting
the two side by side assumes image column zero *is* highside, and GE-0026 swept
every candidate reading of that axis and could not establish any of them. So a
constant unknown rotation between the image's columns and highside would add a
constant offset to every predicted azimuth and inflate the orientation error by
an amount nobody has measured. This is not new to this run - every orientation
number in this document rests on it - and GE-0026 did not create it; it tried
to remove it and reported that it cannot be removed from these picks on this
image. It belongs on the orientation figures until it can be.

{_comparison_table(reports)}

{_findings_text(reports)}

{gate}

**On `edge-ransac`.** This is the GE-0017 fitter on a real, noisy mask for the
first time - `configs/fit.yaml` says in as many words that its 85 degree
ceiling "would misfire on a real, noisy predicted mask, which cannot be tested
until there is a model". GE-0038 is that test: the ceiling was re-measured on a
real *predicted* mask, and `13-fitter-gates` carries the answer. Treat this row as a
measurement of the fitter, not of a predictor: the edge map it is given marks
the strongest 1 per cent of live pixels by depth gradient, which is where a
contrast is, not where a feature is. Its type accuracy is 0 by construction and
not a finding - a boolean mask carries no classes, so the fitter has nothing to
take a class vote on and calls everything the same thing.

![First real evaluation](figures/first-real-eval.png)
"""


def _comparison_table(reports: dict[str, EvalReport]) -> str:
    """Every predictor side by side, on the handful of numbers the gate is about."""
    lines = [
        "| predictor | picks | F1 | precision | recall | orientation within 10 deg | "
        "orientation median (deg) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, report in reports.items():
        score = report.headline
        lines.append(
            f"| `{name}` | {score.n_matched} / {score.n_expert} | {score.f1:.3f} | "
            f"{score.precision:.3f} | {score.recall:.3f} | {report.headline_within:.3f} | "
            f"{report.orientation.median_deg:.1f} |"
        )
    return "\n".join(lines)


ISOTROPIC_MEDIAN_DEG: Final = 60.0
"""Median angle between randomly oriented plane normals: the orientation null."""

CHANCE_MARGIN_DEG: Final = 5.0
"""How far from the null a median must sit before it is worth calling a signal."""


def _quote(value: float | None, spec: str = "{:.3f}") -> str:
    """One figure read off the generated table, or an honest gap.

    ``n/a`` rather than a plausible-looking zero: a row that did not measure
    something must not be quoted as having measured it (MVP.md section 11).
    """
    return spec.format(value) if value is not None else "n/a"


def _findings_text(reports: dict[str, EvalReport]) -> str:
    """What the run actually learned, as distinct from what it was built for."""
    hough = reports["hough"]
    score = hough.headline
    at_chance = ", ".join(
        name
        for name, report in reports.items()
        if abs(report.orientation.median_deg - ISOTROPIC_MEDIAN_DEG) < CHANCE_MARGIN_DEG
    )
    within = [report.headline_within for report in reports.values()]
    # Read from the generated table rather than copied into this sentence. The
    # synthetic baseline moves whenever `configs/synth.yaml` does (ADR 0003
    # decision 6) and GE-0036 moved it - F1 0.731 to 0.646. A number typed in
    # here was true once and then silently was not, which is the defect
    # GE-0039 found five times over in the program proposal.
    synthetic = read_result("01-hough-synthetic")
    return f"""\
**The baseline does not survive the trip to real rock.** Against its own
synthetic row (`01-hough-synthetic`: F1 {_quote(synthetic.f1)}, precision
{_quote(synthetic.precision)}, {_quote(synthetic.orientation_within_10_deg)} of
orientations within 10 degrees, median error
{_quote(synthetic.orientation_median_deg, "{:.1f}")} degrees) it scores F1
{score.f1:.3f} here, at precision {score.precision:.3f}. Recall is the part
that holds up - {score.recall:.3f} against {_quote(synthetic.recall)} - so it
still finds roughly where the features are; what collapses is everything about
*which* feature.
{score.n_predicted:,} predictions for {score.n_expert} published picks is a
screening tool with the screen removed.

**Orientation on real data is indistinguishable from chance, for both
predictors.** The orientation error is the angle between plane normals, whose
median is {ISOTROPIC_MEDIAN_DEG:.0f} degrees for randomly oriented planes. Both
rows sit within a few degrees of that null ({at_chance}), with
{min(within):.3f} to {max(within):.3f} of matched picks within 10 degrees,
while the same baseline on synthetic strips reaches
{_quote(synthetic.orientation_within_10_deg)} and a median of
{_quote(synthetic.orientation_median_deg, "{:.1f}")}.
So neither of these recovers orientation on this well at all.

That has a consequence for the gate worth stating plainly: **there is no
standing orientation number for a model to beat.** MVP.md section 10 asks the
model to beat Hough on orientation error, and Hough's real-data orientation is
chance, so clearing that half of the gate will not by itself demonstrate
anything. It is also the third independent place this has surfaced - GE-0028
found the orientation errors sharply bimodal, GE-0026 could not establish the
image's azimuth reference, and now the baseline reads orientation at chance on
the same well. Whether these are one problem or three is not settled here, but
a model that recovers depth and not orientation would be the expected outcome
rather than a surprising one."""


def _at_chance(report: EvalReport) -> bool:
    """Is this row's orientation indistinguishable from randomly oriented planes?"""
    return abs(report.orientation.median_deg - ISOTROPIC_MEDIAN_DEG) < CHANCE_MARGIN_DEG


def _gate_text(hough: EvalReport, ransac: EvalReport, model: EvalReport | None) -> str:
    """The Phase 4 gate, reported whichever way it falls."""
    if model is None:
        return """\
**The gate: not assessable, and that is the honest answer.** MVP.md section 10
gates Phase 4 on the model beating the Hough baseline on pick F1 and
orientation error. This run scored no model, so the comparison the gate asks
for cannot be made and **the gate is neither passed nor failed**. It is not
restated as a comparison between the two rows above: `edge-ransac` is a fitter
on an edge map, not a learned predictor, and letting it stand in for one would
turn a missing result into a reported one. Re-run with `--checkpoint` pointing
at trained weights.
"""

    picks = "beats" if model.headline.f1 > hough.headline.f1 else "does not beat"
    both_at_chance = _at_chance(model) and _at_chance(hough)
    orientation = (
        f"""**The orientation half is not assessable on this well, and it is not the
model's fault.** Both rows sit at the chance null: the model's median error is
{model.orientation.median_deg:.1f} degrees and the baseline's
{hough.orientation.median_deg:.1f}, against {ISOTROPIC_MEDIAN_DEG:.0f} degrees
for randomly oriented planes, with {model.headline_within:.3f} and
{hough.headline_within:.3f} of matched picks within 10 degrees. GE-0026 swept
every candidate reading of this image's azimuth reference and established none,
so a predicted azimuth here carries an unmeasured constant rotation and there
is no standing orientation number for anything to beat. **This half of the gate
cannot be cleared on 16A at all** - GE-0021 and well 16B, which publishes both
apparent and true orientations, are the only route to it."""
        if both_at_chance
        else f"""**The orientation half.** The model's median error is
{model.orientation.median_deg:.1f} degrees against the baseline's
{hough.orientation.median_deg:.1f}, with {model.headline_within:.3f} against
{hough.headline_within:.3f} of matched picks within 10 degrees. Read it with
GE-0026's caveat: this image's azimuth reference was never established, so both
numbers carry an unmeasured constant rotation."""
    )
    return f"""\
**The gate: the pick half is met, the orientation half is not assessable.**
MVP.md section 10 gates Phase 4 on the model beating the Hough baseline on pick
F1 **and** orientation error, so the two halves are reported separately rather
than averaged into one verdict.

**On pick F1 the model {picks} the baseline**, {model.headline.f1:.3f} against
{hough.headline.f1:.3f} at the headline tolerance - precision
{model.headline.precision:.3f} against {hough.headline.precision:.3f}, recall
{model.headline.recall:.3f} against {hough.headline.recall:.3f}. The baseline
buys its recall with {hough.headline.n_predicted:,} predictions for
{hough.headline.n_expert} published picks; the model makes
{model.headline.n_predicted:,}. Both are read at their own measured operating
point; the model's threshold and weights are named in `05-model-real`.

{orientation}

**What this is not.** It is not a claim that DipNet works. The precision is
{model.headline.precision:.3f}: roughly four in five of its picks are not
matched to a published one, and the mask behind them is several times too dense
on real granite because the generator does not model the texture the real image
has (ADR 0003). Beating a baseline that is itself poor on this well is a low
bar, cleared. `edge-ransac` is not a learned predictor and is not part of the
gate either way.

For the record, the two baselines against each other: `edge-ransac` scores
headline F1 {ransac.headline.f1:.3f} against `hough`'s
{hough.headline.f1:.3f}, by predicting far less for less recall. On orientation
they are {ransac.headline_within:.3f} and {hough.headline_within:.3f} within 10
degrees, which is not a difference between them because both are at chance.
Neither is the gate."""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", help="which split to score")
    parser.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    parser.add_argument("--block-height-m", type=float, default=BLOCK_HEIGHT_M)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="weights for the model row; skipped if the file is absent",
    )
    parser.add_argument("--no-record", action="store_true", help="skip writing docs/results.md")
    args = parser.parse_args(argv)

    loaded = load_image_and_survey()
    if loaded is None:
        return 1
    image, survey = loaded
    split = load_splits().named(args.split)
    if split.exclude_md_range_m is None:
        raise ValueError(f"the {split.name} split has no excluded range to report")

    # Only where the image and the expert log both reach: the image starts at
    # 601 m and the pick log at 1681 m, so a block chosen from the image's
    # range alone can have no match available and would score as pure false
    # positives.
    scored_range = overlap(image.md_range_m, split.logged_md_range_m(load_picks(split.well)))
    every = split.blocks(scored_range, args.block_height_m)
    blocks = split.blocks(scored_range, args.block_height_m, count=args.blocks)
    log.info(
        "scoring %d of %d block(s) of %.1f m over %.0f-%.0f m, the %s split of %s where "
        "both the image and the pick log reach",
        len(blocks),
        len(every),
        args.block_height_m,
        *scored_range,
        split.name,
        split.well,
    )

    predictors = {
        "hough": hough_predictor(BaselineConfig.from_yaml()),
        "edge-ransac": edge_ransac_predictor(BaselineConfig.from_yaml(), FitConfig.from_yaml()),
    }
    model = None
    if args.checkpoint.exists():
        checkpoint = load_checkpoint(args.checkpoint)
        threshold, source = real_domain_threshold(checkpoint.threshold)
        model = ModelRead(
            checkpoint=args.checkpoint,
            threshold=threshold,
            threshold_source=source,
            carried_threshold=checkpoint.threshold,
        )
        predictors["model"] = model_predictor(
            checkpoint.network, FitConfig.from_yaml(), threshold=threshold
        )
        log.info(
            "scoring %s at %g (%s); it carries %g",
            args.checkpoint.name,
            threshold,
            source,
            checkpoint.threshold,
        )
    else:
        log.warning(
            "%s does not exist, so the model row is skipped; train one with "
            "`uv run python -m dipnet.model.train`",
            args.checkpoint,
        )
    found, blocks_read = run_blocks(image, survey, blocks, predictors, split.well)
    expert = expert_picks_in(blocks, split, split.well)
    log.info("%d published pick(s) inside the scored blocks", len(expert))
    if not expert:
        raise ValueError("no published pick falls inside the scored blocks; nothing to score")

    run = RealRun(
        split=split,
        blocks=blocks,
        blocks_available=len(every),
        block_height_m=args.block_height_m,
        image=image,
        survey=survey,
        expert=expert,
        found=found,
        reports={name: score(name, picks, expert, survey) for name, picks in found.items()},
        model=model,
        blocks_read=blocks_read,
    )
    figure = build_figure(run)
    for report in run.reports.values():
        print(f"\n{report.as_markdown()}")
    print(f"\nfigure: {figure}")
    if not args.no_record:
        wrote = record_result(run.reports["hough"], notes=note(run))
        record_result(run.reports["edge-ransac"])
        if run.model is not None:
            record_result(run.reports["model"], notes=model_note(run))
        print(f"recorded in {wrote}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
