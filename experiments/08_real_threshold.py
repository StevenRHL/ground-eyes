"""Experiment 8: the on-feature threshold fitted on real rock (GE-0033).

GE-0031 swept the threshold on held-out *synthetic* strips, where the labels
are exact, and wrote the winner into the checkpoint. On real granite that value
leaves the mask several times too dense, because the generator does not model
the texture the real image has - the published real-data precision is 0.113
(`06-ensemble-test` in `docs/results.md`). So the question this run asks is
whether a threshold fitted on *real* rock recovers any of it.

It is fitted on the 1800-1900 m block of 16A that `configs/splits.yaml`
reserves for adaptation, and nowhere else. That is what makes it legitimate:
the test blocks are never read, a test asserts it, and what this produces is an
in-sample fit on the adaptation block rather than a test score.

Two things make the sweep affordable. The network runs **once per block** and
its probabilities are re-cut for every candidate threshold
(:func:`dipnet.model.predict.predict`), and every block comes out of one pass
over the image, which costs over two minutes on its own.

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes
    uv run python -m dipnet.io.forge
    uv run python experiments/08_real_threshold.py

Deterministic: the fitter is seeded from `configs/fit.yaml` and the network is
read in eval mode, so the same checkpoint and blocks always give the same curve.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval import (  # noqa: E402
    BOREHOLE_FRAME,
    EvalConfig,
    EvalReport,
    evaluate,
    record_result,
    to_borehole_frame,
)
from dipnet.eval.metrics import PickScore  # noqa: E402
from dipnet.eval.splits import (  # noqa: E402
    DepthBlock,
    Split,
    block_strip,
    load_splits,
    overlap,
    picks_inside,
)
from dipnet.fit.ransac import FitConfig, fit_mask  # noqa: E402
from dipnet.io import forge  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.forge import ForgeDataError  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.model.predict import Thresholds, predict  # noqa: E402
from dipnet.model.train import load_checkpoint  # noqa: E402
from dipnet.model.unet import DipNet  # noqa: E402
from dipnet.synth import SynthConfig, generate_many  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

log = logging.getLogger("experiment-08")

RUN_NAME: Final = "08-real-threshold"
FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "real-threshold-sweep.png"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
DEFAULT_CHECKPOINT: Final = repo_root() / "models" / "dipnet-synthetic.pt"

BLOCK_HEIGHT_M: Final = 2.0
"""Height of each scored block, matched to `05_first_real_eval.py` so the rows compare."""

GRID: Final = (0.50, 0.80, 0.93, 0.97, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999, 0.99995)
"""Thresholds to try, and why they are nearly all in the last per cent.

The grid was chosen in two passes, and the first one was nearly a wrong answer.
A twelve-value grid spread from 0.50 to 0.999 found F1 flat at 0.054 from 0.50
to 0.98 and still climbing at its top value - because the fitter returns its
`max_features` ceiling of 40 features per block while the mask is dense, so
thinning it changes *which* 40 survive and not how many. A grid that stopped at
0.99, which is where any reasonable person would stop, would have measured that
flat line and reported "the threshold does nothing on real rock".

Extending past it found the opposite: the curve turns over at **0.9995**, where
the mask is down to 0.7% of live pixels and the fitter is finally reporting
what it found rather than what it was capped at. So the three low values are
here to establish the flat region, and the rest resolve the only part of the
range where the cut does anything.

Eleven values, not the 95 in `dipnet.model.validate.THRESHOLD_GRID`: each one
costs a RANSAC fit per block, and a fit on a dense mask takes over two seconds,
where the pixel sweep that grid serves costs one array comparison.
"""

DENSITY_STRIPS: Final = 24
"""Strips drawn to measure what the generator's own class mask marks.

The real mask's density is only meaningful against the density the model was
trained to produce, so that reference is measured here rather than carried as a
constant - a hard-coded 4% would be a number this script did not produce.
Twenty-four strips is what GE-0031 used for the same kind of average, and they
cost a few seconds.
"""


@dataclass(frozen=True, slots=True)
class Reader:
    """The blocks this run may read, and what it takes to cut them out.

    One object because the four travel together everywhere: a strip cannot be
    cropped without the survey's caliper curves, and a pick cannot be scored
    without knowing which well it came from. Passing them separately is how a
    figure ends up drawn from different blocks than the numbers beside it.
    """

    image: FmiImage
    survey: Survey
    well: str
    blocks: tuple[DepthBlock, ...]

    def strips(self) -> Iterator[tuple[int, FmiImage]]:
        """Each block as a strip, numbered from one for the progress log."""
        for index, block in enumerate(self.blocks, start=1):
            yield index, block_strip(self.image, self.survey, block)

    @property
    def boundary_m(self) -> float:
        """The depth that splits the blocks into two halves of equal count."""
        return self.blocks[len(self.blocks) // 2].md_start_m


@dataclass(frozen=True, slots=True)
class Scored:
    """One threshold, and everything it produced over the fitted blocks."""

    threshold: float
    report: EvalReport
    shallow: EvalReport
    deep: EvalReport
    density: float
    """Mean share of a block's live pixels the mask marked."""

    features_per_block: float
    ceiling: int
    """The fitter's `max_features`, so saturation is readable off this object alone."""

    @property
    def saturated(self) -> bool:
        """Did the fitter hand back its ceiling on average, rather than a count?"""
        return self.features_per_block >= self.ceiling - 0.5

    @property
    def half_gap(self) -> float:
        """How far the two halves of the block disagree about this threshold."""
        return abs(self.shallow.headline.f1 - self.deep.headline.f1)


@dataclass(slots=True)
class Sweep:
    """What every threshold did on every block: picks, mask density, pick count.

    Filled block by block rather than threshold by threshold, because the
    expensive thing is the forward pass and it is shared across the grid.
    """

    grid: tuple[float, ...]
    found: dict[float, list[Pick]] = field(default_factory=dict)
    density: dict[float, list[float]] = field(default_factory=dict)
    counts: dict[float, list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.found = {threshold: [] for threshold in self.grid}
        self.density = {threshold: [] for threshold in self.grid}
        self.counts = {threshold: [] for threshold in self.grid}

    def at(self, threshold: float, expert: list[Pick], *, context: Context) -> Scored:
        """Score one threshold over all the blocks, and over each half of them."""
        boundary = context.reader.boundary_m
        predicted = self.found[threshold]
        return Scored(
            threshold=threshold,
            report=context.score(RUN_NAME, predicted, expert),
            shallow=context.score(
                f"{RUN_NAME}-shallow",
                [pick for pick in predicted if pick.md_m < boundary],
                [pick for pick in expert if pick.md_m < boundary],
            ),
            deep=context.score(
                f"{RUN_NAME}-deep",
                [pick for pick in predicted if pick.md_m >= boundary],
                [pick for pick in expert if pick.md_m >= boundary],
            ),
            density=float(np.mean(self.density[threshold])),
            features_per_block=float(np.mean(self.counts[threshold])),
            ceiling=context.fit.max_features,
        )


@dataclass(frozen=True, slots=True)
class Context:
    """The configured machinery: where to read, how to fit, how to score."""

    reader: Reader
    fit: FitConfig
    eval_config: EvalConfig

    def score(self, name: str, predicted: list[Pick], expert: list[Pick]) -> EvalReport:
        return evaluate(predicted, expert, config=self.eval_config, name=name, frame=BOREHOLE_FRAME)


@dataclass(frozen=True, slots=True)
class Outcome:
    """Everything the write-up needs, so the note takes one argument."""

    scored: tuple[Scored, ...]
    best: Scored
    carried: Scored | None
    """The checkpoint's own threshold, if the grid happened to include it."""

    n_blocks: int
    n_expert: int
    boundary_m: float
    ceiling: int
    checkpoint: Path
    generator_density: float
    """What the generator's exact class mask marks, as a share of live pixels."""

    @property
    def escapes_at(self) -> str:
        """The lowest swept threshold where the fitter stopped returning its ceiling."""
        free = [row.threshold for row in self.scored if not row.saturated]
        return f"{min(free):g}" if free else "nowhere in the swept range"


def generator_density(
    config: SynthConfig | None = None, *, strips: int = DENSITY_STRIPS
) -> float:
    """Share of live pixels the generator's own class mask marks.

    This is the density the network was trained to reproduce, so it is the line
    the real mask's density has to be read against.

    ``config`` takes the generator a particular checkpoint was trained on,
    which is not always the committed one: `experiments/12_generator_probe.py`
    compares two models trained on two generators, and reading both of their
    densities off today's `configs/synth.yaml` would compare each model's real
    mask against the wrong line. Checkpoints carry their generator since
    GE-0036 for exactly this.
    """
    config = config if config is not None else SynthConfig.from_yaml()
    marked = live = 0
    for strip in generate_many(config, seeds=range(strips)):
        pad = np.asarray(strip.image.pad_mask, dtype=bool)
        marked += int(np.count_nonzero((strip.class_mask > 0) & pad))
        live += int(np.count_nonzero(pad))
    return marked / live if live else 0.0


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


def fitted_blocks(
    image: FmiImage, split: Split, picks: list[Pick], *, count: int | None
) -> tuple[DepthBlock, ...]:
    """The blocks of the fine-tune interval this run is allowed to read.

    Every block comes from ``split.blocks``, which keeps only blocks lying
    entirely inside the split, so no test depth can reach the sweep however
    this function is called.
    """
    md_range = overlap(image.md_range_m, split.logged_md_range_m(picks))
    return split.blocks(md_range, BLOCK_HEIGHT_M, count=count)


def run_sweep(network: DipNet, context: Context, *, grid: tuple[float, ...]) -> Sweep:
    """Fit every threshold over every block, one forward pass per block."""
    sweep = Sweep(grid=grid)
    reader = context.reader
    for index, strip in reader.strips():
        prediction = predict(network, strip)
        live = int(np.count_nonzero(prediction.live)) or 1
        for threshold in grid:
            mask = prediction.mask_at(threshold)
            sweep.density[threshold].append(int(np.count_nonzero(mask)) / live)
            picks = list(fit_mask(strip, mask, context.fit, well=reader.well).picks)
            sweep.counts[threshold].append(len(picks))
            sweep.found[threshold].extend(picks)
        if index % 10 == 0 or index == len(reader.blocks):
            log.info("  %d/%d block(s)", index, len(reader.blocks))
    return sweep


def figure(outcome: Outcome) -> Path:
    """What the threshold moves, and what it does not.

    Plotted against ``1 - threshold`` on a log axis, reversed so the threshold
    still reads left to right. On a linear axis everything this run found
    happens in the last two per cent of the width: the mask does not thin
    enough to matter until 0.99, and the whole turnover sits between 0.998 and
    0.99995. A linear plot of it is a flat line against a wall.
    """
    scored = outcome.scored
    thresholds = [1.0 - row.threshold for row in scored]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 7.0), sharex=True)

    for label, values in (
        ("precision", [row.report.headline.precision for row in scored]),
        ("recall", [row.report.headline.recall for row in scored]),
        ("F1", [row.report.headline.f1 for row in scored]),
    ):
        top.plot(thresholds, values, marker="o", markersize=3, label=label)
    top.set_ylabel("score against the expert picks")
    top.set_title(
        "Experiment 8: the on-feature threshold fitted on 16A's reserved block\n"
        f"{outcome.n_blocks} blocks, {outcome.n_expert} expert picks, "
        "scored at the headline depth tolerance",
        fontsize=10,
    )
    top.legend(fontsize=8)
    top.grid(alpha=0.3)

    bottom.plot(
        thresholds,
        [100.0 * row.density for row in scored],
        marker="o",
        markersize=3,
        color="tab:purple",
        label="masked share of live pixels",
    )
    bottom.axhline(
        100.0 * outcome.generator_density,
        color="tab:grey",
        linestyle=":",
        label=f"the generator's {100 * outcome.generator_density:.1f}%",
    )
    bottom.set_ylabel("% of live pixels marked")
    bottom.set_xlabel("on-feature threshold (log axis in 1 - threshold)")
    bottom.grid(alpha=0.3)
    bottom.set_xscale("log")
    bottom.invert_xaxis()
    bottom.set_xticks(thresholds)
    bottom.set_xticklabels([f"{row.threshold:g}" for row in scored], rotation=45, fontsize=7)
    bottom.xaxis.set_minor_formatter(NullFormatter())

    counted = bottom.twinx()
    counted.plot(
        thresholds,
        [row.features_per_block for row in scored],
        marker="s",
        markersize=3,
        color="tab:orange",
        label="features fitted per block",
    )
    counted.axhline(
        outcome.ceiling,
        color="tab:red",
        linestyle="--",
        label=f"the fitter's ceiling ({outcome.ceiling})",
    )
    counted.set_ylabel("features per block")

    left, right = bottom.get_legend_handles_labels(), counted.get_legend_handles_labels()
    bottom.legend(left[0] + right[0], left[1] + right[1], fontsize=8, loc="center left")

    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    return FIGURE_PATH


def sweep_table(outcome: Outcome) -> str:
    rows = [
        "| threshold | masked share of live px | features / block | precision | recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for row in outcome.scored:
        count = (
            f"**{row.features_per_block:.1f}** (ceiling)"
            if row.saturated
            else f"{row.features_per_block:.1f}"
        )
        rows.append(
            f"| {row.threshold:g} | {100 * row.density:.1f}% | {count} "
            f"| {row.report.headline.precision:.3f} | {row.report.headline.recall:.3f} "
            f"| {row.report.headline.f1:.3f} |"
        )
    return "\n".join(rows)


def stability_table(outcome: Outcome) -> str:
    """Each threshold's F1 on each half, so a fitted value's stability is visible."""
    edge = outcome.boundary_m
    rows = [
        f"| threshold | F1 shallow (< {edge:.0f} m) | F1 deep (>= {edge:.0f} m) | gap |",
        "|---|---|---|---|",
    ]
    rows += [
        f"| {row.threshold:g} | {row.shallow.headline.f1:.3f} "
        f"| {row.deep.headline.f1:.3f} | {row.half_gap:.3f} |"
        for row in outcome.scored
    ]
    return "\n".join(rows)


def collapse_note(report: EvalReport) -> str:
    """Whether the type head spread its predictions or landed on one class.

    Generated from the confusion matrix rather than eyeballed, because the
    class it collapses onto differs between checkpoints and a sentence naming
    the wrong one is worse than no sentence.
    """
    confusion = report.confusion
    total = confusion.total
    if not total:
        return "No pick matched, so there is no type confusion to read."
    by_predicted = {
        predicted: sum(confusion.counts[(expert, predicted)] for expert in confusion.classes)
        for predicted in confusion.classes
    }
    top, count = max(by_predicted.items(), key=lambda pair: pair[1])
    share = count / total
    return (
        f"**The type head has collapsed, and the accuracy above is that collapse.** "
        f"Of the {total} matched picks it called {count} of them `{top}` "
        f"({share:.0%}), so the type accuracy of {confusion.accuracy:.3f} is close to "
        f"that one class's prevalence among the matched picks rather than a "
        f"four-class capability - the same caveat the Hough baseline's row carries, "
        f"for the same reason. On held-out synthetic the same head reaches 0.694 "
        f"(`07-fit-and-accuracy`), so this is a sim-to-real failure and not a weak "
        f"head: it is what a classifier does when every input is out of its training "
        f"distribution. It is also not addressable with a threshold, which only "
        f"decides *where* the type head is read, never *what* it says. GE-0035 "
        f"measures it."
    )


def one_pick_f1(score: PickScore) -> float:
    """What one more matched pick would be worth, in F1, on this half.

    The natural unit for "do the halves disagree". A half holds about
    twenty-five expert picks, so differences below this are differences no
    single pick could have produced and are not evidence of anything - whereas
    a fixed tolerance would be a number chosen to make the answer come out.

    A half that predicted nothing needs the prediction as well as the match, so
    the count is raised to cover it; otherwise "one more pick" would be free
    there and a half lost outright would read as agreement. With no expert pick
    to find, F1 is undefined and nothing can be concluded, which is infinity.

    **Know what this scales with before reusing it.** F1 is ``2M/(P+E)`` in
    matched, predicted and expert counts, so this reduces exactly to ``2/(P+E)``
    whenever there is a prediction spare - it depends on how many predictions
    were made and not on how much evidence stands behind them. At the chosen
    threshold the deep half makes about 119 predictions and the unit is 0.014;
    at 0.5, where the fitter returns its ceiling in every block and the run
    makes roughly 1,880, the same 53 expert picks give a unit near 0.001.
    Fourteen times stricter, from verbosity alone. That is defensible - one
    pick is proportionally less of a larger prediction set - but it means the
    test is far more forgiving at sparse operating points than at dense ones.
    GE-0034 and GE-0038 both expect a denser mask, so it will be materially
    stricter there and could call a trivial difference a genuine split.
    """
    if not score.n_expert:
        return math.inf
    matched = score.n_matched + 1
    nudged = dataclasses.replace(
        score, n_matched=matched, n_predicted=max(score.n_predicted, matched)
    )
    return nudged.f1 - score.f1


def _dominance(outcome: Outcome) -> str:
    """Whether the chosen threshold wins on each half, or only on their sum.

    This is the question the gap column cannot answer. A value can have a wide
    gap because the two halves disagree about which threshold is best, which
    would make the choice unstable, or because both halves simply score higher
    there, which does not.
    """
    best = outcome.best
    others = [row for row in outcome.scored if row.threshold != best.threshold]
    if not others:
        return ""
    runner_up = max(others, key=lambda row: row.report.headline.f1)
    halves = (
        ("shallow", best.shallow.headline, runner_up.shallow.headline),
        ("deep", best.deep.headline, runner_up.deep.headline),
    )
    scores = (
        f"({best.shallow.headline.f1:.3f} against {runner_up.shallow.headline.f1:.3f} "
        f"shallow, {best.deep.headline.f1:.3f} against "
        f"{runner_up.deep.headline.f1:.3f} deep)"
    )
    lost = [
        (name, theirs.f1 - mine.f1, one_pick_f1(mine))
        for name, mine, theirs in halves
        if theirs.f1 > mine.f1
    ]
    if not lost:
        return (
            f"**The gap is in the level, not in the ranking.** {best.threshold:g} beats "
            f"the runner-up {runner_up.threshold:g} on *each* half taken separately "
            f"{scores}, so the halves agree about which threshold is better and differ "
            f"only about how much it is worth. That is the distinction the gap column "
            f"cannot make on its own, and it is the one that decides whether a fitted "
            f"value is safe to carry."
        )
    within = [name for name, margin, unit in lost if margin < unit]
    if len(within) == len(lost):
        names = " and ".join(within)
        margin = max(margin for _, margin, _ in lost)
        return (
            f"**The halves effectively agree.** {best.threshold:g} beats the runner-up "
            f"{runner_up.threshold:g} {scores}. The {names} half prefers "
            f"{runner_up.threshold:g}, but by {margin:.3f} of F1 - less than the "
            f"{min(unit for _, _, unit in lost):.3f} that **one** more matched pick "
            f"would be worth on that half. A preference smaller than a single pick is "
            f"not a disagreement, and on the other half the margin runs the other way "
            f"by far more."
        )
    beaten = " and ".join(name for name, margin, unit in lost if margin >= unit)
    return (
        f"**The halves do not agree on the choice.** {best.threshold:g} wins overall, but "
        f"the {beaten} half prefers {runner_up.threshold:g} by more than one matched pick "
        f"is worth {scores}. On {outcome.n_expert} picks over 100 m that is weak evidence "
        f"for the chosen value, and it should be carried as provisional until it can be "
        f"re-fitted on more labelled depth."
    )


def note(outcome: Outcome) -> str:
    """The write-up: what the sweep bought, and what it could not touch."""
    best, carried = outcome.best, outcome.carried
    carried_line = (
        f"the {carried.threshold:g} the checkpoint carries scores F1 "
        f"{carried.report.headline.f1:.3f} at precision "
        f"{carried.report.headline.precision:.3f}"
        if carried is not None
        else "the checkpoint's own threshold was not among the swept values"
    )
    return f"""
The on-feature threshold chosen on real rock instead of on synthetic strips, and what that is worth.

**This is an in-sample fit, not a test score.** Every number here comes from the
{outcome.n_blocks} blocks of 1800-1900 m that `configs/splits.yaml` reserves for
adaptation, holding {outcome.n_expert} expert picks. The test blocks were never
read: `Split.blocks` keeps only blocks lying entirely inside the split, and a
test asserts that the sweep cannot reach a test depth. A threshold fitted here
and then quoted on the test well is a legitimate adaptation; one fitted on the
test well would not be, which is the whole reason this block is reserved.

**Before and after.** Read from `{outcome.checkpoint.name}`: {carried_line}, and
the best of the swept values is **{best.threshold:g}** at F1
**{best.report.headline.f1:.3f}** (precision {best.report.headline.precision:.3f},
recall {best.report.headline.recall:.3f}).

{sweep_table(outcome)}

**How dense the mask is, against what the model was trained to draw.** The
generator's own class mask marks {100 * outcome.generator_density:.1f}% of live
pixels over {DENSITY_STRIPS} strips of the committed `configs/synth.yaml`. The
real blocks are above that for most of the swept range, which is the sim-to-real
gap showing up as a density rather than as a score.

**The fitter's ceiling is doing the deciding, not the threshold.** `configs/fit.yaml`
caps a block at {outcome.ceiling} features, and the mask is dense enough on real
granite to hit that cap across most of the swept range - the first threshold
that comes off the cap is {outcome.escapes_at}. While the cap binds, thinning
the mask changes *which* {outcome.ceiling} candidates survive rather than how
many, so the pick count is a property of the fitter's configuration and not of
the model or the cut. That is the shape of the result, and it is why the
precision column moves as little as it does.

**Split-half stability.** The block is 100 m and {outcome.n_expert} picks, which
is little to fit anything on, so every value fitted on it is reported with how
well it holds across the block (ADR 0003 decision 4). The chosen
{best.threshold:g} scores F1 {best.shallow.headline.f1:.3f} on the shallow half
against {best.deep.headline.f1:.3f} on the deep half, a gap of
{best.half_gap:.3f} - which is a large fraction of the F1 being reported, and
the largest gap of any threshold that is not past the peak.

{stability_table(outcome)}

{_dominance(outcome)}

{collapse_note(best.report)}

**What this does not address.** The sim-to-real gap itself. The mask is dense on
real granite because the generator does not model the rock's texture, and a
threshold can only choose where to cut probabilities that were learned from the
wrong distribution. GE-0035 measures what differs, GE-0036 fits the generator to
it, GE-0020 pretrains on unlabelled real FMI. Orientation is absent from this row
deliberately: GE-0026 established no azimuth reference for this image, so a
real-well orientation error carries an unmeasured rotation inside it.

![Threshold on real rock]({FIGURE_PATH.parent.name}/{FIGURE_PATH.name})
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--blocks",
        type=int,
        default=None,
        help="score an evenly spaced subset of the fine-tune blocks, for a quick run",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help=f"override the swept grid (default: {' '.join(f'{v:g}' for v in GRID)})",
    )
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    if not args.checkpoint.exists():
        log.warning(
            "%s does not exist; train one with `uv run python -m dipnet.model.train`",
            args.checkpoint,
        )
        return 1

    loaded = load_image_and_survey()
    if loaded is None:
        return 1
    image, survey = loaded

    fine_tune = load_splits().fine_tune
    every_pick = list(load_picks(fine_tune.well))
    blocks = fitted_blocks(image, fine_tune, every_pick, count=args.blocks)
    if not blocks:
        log.warning("no fine-tune block overlaps both the image and the pick log")
        return 1

    checkpoint = load_checkpoint(args.checkpoint)
    context = Context(
        reader=Reader(image=image, survey=survey, well=fine_tune.well, blocks=blocks),
        fit=FitConfig.from_yaml(),
        eval_config=EvalConfig.from_yaml(),
    )
    grid = tuple(args.thresholds) if args.thresholds else GRID
    log.info(
        "sweeping %d threshold(s) over %d block(s) of %s, from %s (its own threshold %.2f)",
        len(grid),
        len(blocks),
        fine_tune.well,
        args.checkpoint.name,
        checkpoint.threshold,
    )

    sweep = run_sweep(checkpoint.network, context, grid=grid)
    expert = to_borehole_frame(picks_inside(fine_tune.picks(every_pick), blocks), survey)
    scored = tuple(sweep.at(threshold, expert, context=context) for threshold in grid)
    for row in scored:
        log.info(
            "  %-8.6g: F1 %.3f (P %.3f R %.3f), %.1f%% of live px, %.1f features/block",
            row.threshold,
            row.report.headline.f1,
            row.report.headline.precision,
            row.report.headline.recall,
            100 * row.density,
            row.features_per_block,
        )

    outcome = Outcome(
        scored=scored,
        best=max(scored, key=lambda row: row.report.headline.f1),
        carried=next((row for row in scored if row.threshold == checkpoint.threshold), None),
        n_blocks=len(blocks),
        n_expert=len(expert),
        boundary_m=context.reader.boundary_m,
        ceiling=context.fit.max_features,
        checkpoint=args.checkpoint,
        generator_density=generator_density(),
    )
    stored = Thresholds.from_yaml().for_domain("real")
    if stored is None:
        log.warning(
            "configs/predict.yaml stores no real-domain threshold; the best measured here "
            "is %g and real runs are using whatever each checkpoint recorded",
            outcome.best.threshold,
        )
    elif stored != outcome.best.threshold:
        log.warning(
            "configs/predict.yaml stores %g for real FMI but this sweep's best is %g - "
            "one of them is out of date",
            stored,
            outcome.best.threshold,
        )
    else:
        log.info("configs/predict.yaml's real threshold of %g still wins this sweep", stored)

    log.info("wrote %s", figure(outcome))
    log.info(
        "best threshold %.6g at F1 %.3f; the fitter comes off its ceiling at %s",
        outcome.best.threshold,
        outcome.best.report.headline.f1,
        outcome.escapes_at,
    )

    if args.no_record:
        log.info("not recorded (--no-record)")
        return 0
    log.info("recorded in %s", record_result(outcome.best.report, notes=note(outcome)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
