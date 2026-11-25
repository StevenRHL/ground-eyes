"""Experiment 12: does the fitted generator change the network, or only the strips (GE-0036)?

Experiment 11 moved the texture knobs to the values GE-0048's statistics ask
for and closed 7 of 8. That is a statement about *images*. Nothing in it says a
network trained on those images behaves differently on real granite, and the
retrain that would answer it costs 2.5 hours on `mps` - so this run buys the
answer for 17 minutes first.

Two 1,500-step runs that differ in **nothing but the generator**, scored on
16A's reserved fine-tune block. GE-0031 established matched short runs as
enough to compare two recipes; 24,000 steps is what an absolute number needs,
and this produces no absolute number.

**The metric is mask density, not F1.** GE-0036's own note: "F1 can move for
reasons that have nothing to do with the gap, density cannot." The two
generators draw the *same class masks* - dropping `bed_boundary` changed which
label a feature carries, not where features are, so
:func:`generator_density` returns 0.0379 for both. That equality is the whole
reason this probe can attribute a density change to the texture fit: the
training labels are identical and only the pixels around them moved.

**Read as a curve, not a point.** A 1,500-step run reaches only three
validation checks, so the threshold it stores is noisy, and reading each model
at its own noisy threshold would confound the comparison with
threshold-selection noise. GE-0033 measured density falling 26% to 6% across
experiment 8's grid, so the curve is both more informative and immune to that.
Each model's own threshold is marked on it.

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes
    uv run python -m dipnet.io.forge
    uv run python experiments/12_generator_probe.py
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval import EvalConfig, to_borehole_frame  # noqa: E402
from dipnet.eval.results import record_note  # noqa: E402
from dipnet.eval.splits import load_splits, picks_inside  # noqa: E402
from dipnet.fit.ransac import FitConfig as RansacConfig  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.model.train import TrainConfig, load_checkpoint, synth_fingerprint, train  # noqa: E402
from dipnet.model.unet import DipNet  # noqa: E402
from dipnet.synth import SynthConfig  # noqa: E402
from dipnet.synth.fit import FitConfig, apply_knobs  # noqa: E402

experiment8 = importlib.import_module("08_real_threshold")

log = logging.getLogger("experiment-12")

RUN_NAME: Final = "12-generator-probe"
FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "generator-probe.png"

PROBE_STEPS: Final = 1_500
"""Steps per member. GE-0031's matched-comparison length, and the reason this is cheap."""

PROBE_SEED: Final = 0
"""The same seed for both members, so the strip *stream* is matched too.

`strip_stream` advances seeds from this one, so with the same seed the two runs
see generated strip `n` drawn from the same RNG state and differing only in the
config that shaped it. A different seed per member would add sampling noise to
the one difference this run is trying to measure.
"""

GE0041_WEIGHTS: Final = {
    "bed_boundary": 0.15,
    "conductive_fracture": 0.5,
    "resistive_fracture": 0.25,
    "induced_fracture": 0.1,
}
"""The class weights every recorded model row was trained under (GE-0041).

Written out rather than read from a duplicated YAML, which would rot the first
time `configs/synth.yaml` moved and silently stop describing the baseline.
"""

MATERIAL_SHARE: Final = 0.25
"""How much of the distance to the generator's own density counts as material.

The before-model's density minus 3.79% is the whole gap a perfect texture fit
could close. Closing a quarter of it is the bar for spending 2.5 hours of GPU,
chosen before the run: small enough that a real effect clears it, large enough
that a fit worth a retrain is distinguishable from one worth a footnote.
"""

SAME_DENSITY: Final = 1e-6
"""How close the two generators' own class masks must be to call them equal.

The attribution this whole probe rests on: equal class masks mean a density
difference on real rock came from the texture and not from the labels. Checked
rather than assumed, because dropping a class *could* have moved it and the
next generator change might.
"""

SEPARATED_SHARE: Final = 0.6
"""Share of the swept grid that must separate for the verdict to be a go.

Not all of it: the grid's low end is the flat region GE-0033 found, where the
fitter returns its ceiling and the mask is dense whatever the model, so a
difference there is neither expected nor interesting. Not a single point
either, which is what makes this a curve.
"""


def committed_generator() -> SynthConfig:
    """The fitted generator, as `configs/synth.yaml` holds it."""
    return SynthConfig.from_yaml()


def baseline_generator() -> SynthConfig:
    """The generator every recorded model row in `docs/results.md` describes.

    Built from two committed sources rather than from a copied file: the
    by-eye knob values are `configs/synthfit.yaml`'s stated `baseline`, which
    is what experiment 11 reports its fit *against*, and the class weights are
    GE-0041's. So "before" means the same thing here as it does in the fit's
    own table, and nothing has to be kept in step by hand.
    """
    base = apply_knobs(committed_generator(), FitConfig.from_yaml().baseline)
    return dataclasses.replace(
        base,
        features=dataclasses.replace(
            base.features,
            class_weights=dict(GE0041_WEIGHTS),  # type: ignore[arg-type]
            # GE-0041 measured the ceiling on a generator with no per-class
            # ranges, and the rows this is the baseline for predate them.
            class_thickness_m={},
            class_contrast={},
        ),
    )


@dataclass(frozen=True, slots=True)
class Member:
    """One side of the comparison: a generator, and what it is called."""

    name: str
    label: str
    generator: SynthConfig
    checkpoint_name: str

    @property
    def fingerprint(self) -> str:
        return synth_fingerprint(self.generator)

    @property
    def own_density(self) -> float:
        """What this generator's exact class mask marks, as a share of live pixels.

        The line its model's real-data density should be read against: it is
        the density the network was trained to reproduce.
        """
        return float(experiment8.generator_density(self.generator))


def members() -> tuple[Member, Member]:
    """The pair, before first, so every table and curve reads in that order."""
    return (
        Member(
            name="before",
            label="by-eye generator (GE-0015)",
            generator=baseline_generator(),
            checkpoint_name="ge0036-probe-before.pt",
        ),
        Member(
            name="after",
            label="fitted generator (GE-0036)",
            generator=committed_generator(),
            checkpoint_name="ge0036-probe-after.pt",
        ),
    )


@dataclass(frozen=True, slots=True)
class Trained:
    """A trained member, read back from the checkpoint it wrote.

    The network here is the one :func:`load_checkpoint` hands over - on the
    CPU, in eval mode - rather than the one left on `mps` at the end of
    training. Two reasons, and the second is the better one. Experiment 8's
    sweep feeds CPU tensors, so an `mps` network simply fails. And scoring the
    *file* rather than the live object means these numbers describe the
    artefact that survives the run, which is what makes the fingerprint
    assertion worth making.
    """

    member: Member
    network: DipNet
    threshold: float
    steps: int
    checkpoint: Path | None
    stored_fingerprint: str | None
    """The generator digest the checkpoint recorded, read back off the file."""


def train_member(member: Member, *, steps: int, seed: int) -> Trained:
    """Train one member in-process, so the pair cannot differ in anything else.

    Through :func:`train` with an explicit ``synth`` rather than by shelling
    out with ``--synth-config``: a subprocess would read `configs/train.yaml`
    twice and the two runs could drift apart on any value in it. Here they are
    handed the same :class:`TrainConfig` object with only the generator and the
    checkpoint name differing.
    """
    config = TrainConfig.from_yaml(steps=steps, seed=seed, checkpoint_name=member.checkpoint_name)
    log.info(
        "training %s on %s (generator %s), %d step(s)",
        member.checkpoint_name,
        member.name,
        member.fingerprint,
        steps,
    )
    result = train(config, synth=member.generator)
    if result.checkpoint is not None and result.checkpoint.exists():
        saved = load_checkpoint(result.checkpoint)
        return Trained(
            member=member,
            network=saved.network,
            threshold=saved.threshold,
            steps=result.steps,
            checkpoint=result.checkpoint,
            stored_fingerprint=saved.synth_fingerprint,
        )
    # Only reachable with saving off, which no path here uses - kept so a
    # caller that wants the loop exercised without an artefact still works.
    log.warning("%s wrote no checkpoint; scoring the in-memory network", member.name)
    network = result.network.to("cpu")
    network.eval()
    return Trained(
        member=member,
        network=network,
        threshold=float(result.best.sweep.threshold) if result.best is not None else 0.5,
        steps=result.steps,
        checkpoint=None,
        stored_fingerprint=None,
    )


@dataclass(frozen=True, slots=True)
class Scored:
    """One member, scored over the whole grid.

    ``per_block`` keeps the individual block densities rather than only their
    mean, because the decision rule needs the block-to-block spread and a mean
    cannot supply it.
    """

    trained: Trained
    density: dict[float, float]
    per_block: dict[float, tuple[float, ...]]
    f1: dict[float, float]
    features_per_block: dict[float, float]
    saturated: dict[float, bool]

    @property
    def member(self) -> Member:
        return self.trained.member

    def at_own_threshold(self, grid: tuple[float, ...]) -> float | None:
        """Density at the nearest swept threshold to this model's own."""
        if not grid:
            return None
        nearest = min(grid, key=lambda value: abs(value - self.trained.threshold))
        return self.density[nearest]


def score_member(
    trained: Trained, context: object, expert: list[Pick], grid: tuple[float, ...]
) -> Scored:
    """Run one member over every block at every threshold, through experiment 8.

    Experiment 8's sweep is reused whole rather than reimplemented: it already
    runs the network once per block and re-cuts the probabilities per
    threshold, and its :class:`Scored` already carries density,
    features-per-block and saturation. A second implementation here would be a
    second thing to keep correct.
    """
    log.info("scoring %s over %d threshold(s)", trained.member.name, len(grid))
    sweep = experiment8.run_sweep(trained.network, context, grid=grid)
    rows = {threshold: sweep.at(threshold, expert, context=context) for threshold in grid}
    return Scored(
        trained=trained,
        density={threshold: row.density for threshold, row in rows.items()},
        per_block={
            threshold: tuple(float(value) for value in sweep.density[threshold])
            for threshold in grid
        },
        f1={threshold: row.report.headline.f1 for threshold, row in rows.items()},
        features_per_block={threshold: row.features_per_block for threshold, row in rows.items()},
        saturated={threshold: row.saturated for threshold, row in rows.items()},
    )


@dataclass(frozen=True, slots=True)
class Point:
    """What the two models did at one threshold, and whether they differed."""

    threshold: float
    before: float
    after: float
    spread: float
    """Block-to-block standard deviation of the *paired* difference.

    Paired because both models are scored on the same blocks, so the block's
    own character - how much live rock it has, how broken it is - cancels.
    Pairing is what makes a difference smaller than either model's own
    block-to-block variation still readable.
    """

    @property
    def difference(self) -> float:
        """How much lower the fitted generator's mask is. Negative means higher."""
        return self.before - self.after

    @property
    def separated(self) -> bool:
        """Did the pair differ by more than the blocks disagree about the difference?"""
        return abs(self.difference) > self.spread

    def closed_share(self, target: float) -> float:
        """Share of the before-model's distance to the generator's own density closed.

        The denominator is the whole gap a perfect texture fit could close, so
        1.0 means the fitted model marks exactly what it was trained to mark
        and 0.0 means the fit bought nothing.
        """
        gap = self.before - target
        return self.difference / gap if gap > 0 else 0.0


def curve(before: Scored, after: Scored, grid: tuple[float, ...]) -> tuple[Point, ...]:
    points = []
    for threshold in grid:
        paired = np.asarray(before.per_block[threshold]) - np.asarray(after.per_block[threshold])
        points.append(
            Point(
                threshold=threshold,
                before=before.density[threshold],
                after=after.density[threshold],
                spread=float(np.std(paired, ddof=1)) if paired.size > 1 else float("inf"),
            )
        )
    return tuple(points)


GO: Final = "go"
NO_GO: Final = "no-go"
INCONCLUSIVE: Final = "inconclusive"


@dataclass(frozen=True, slots=True)
class Verdict:
    """What the curve says about spending 2.5 hours of GPU on the retrain.

    Three outcomes, not two. A curve that moves at some thresholds and not
    others is the likeliest real result, and the honest name for it is
    `inconclusive` rather than whichever of go and no-go it is nearer. Both
    `no-go` and `inconclusive` decline the retrain: the difference is what they
    say about the generator, not what happens next.
    """

    outcome: str
    points: tuple[Point, ...]
    target: float
    separated: tuple[Point, ...]
    median_closed: float

    @property
    def retrain(self) -> bool:
        """Only a clear go buys the GPU."""
        return self.outcome == GO

    @property
    def downward(self) -> tuple[Point, ...]:
        """Separated thresholds where the fitted generator's mask is the thinner one."""
        return tuple(point for point in self.separated if point.difference > 0)

    @property
    def share_separated(self) -> float:
        return len(self.separated) / len(self.points) if self.points else 0.0


def decide(points: tuple[Point, ...], *, target: float) -> Verdict:
    """Apply the rule written down before the run.

    A go needs three things at once: the curves apart by more than the blocks
    disagree, over most of the grid, in the direction the fit predicts, and by
    a material share of the distance to the generator's own density. Any two
    without the third is not a go - a large move at one threshold is noise with
    a good story, and a reliable move of half a per cent is a footnote.
    """
    separated = tuple(point for point in points if point.separated)
    downward = tuple(point for point in separated if point.difference > 0)
    closed = sorted(point.closed_share(target) for point in points)
    median_closed = float(np.median(closed)) if closed else 0.0

    if not separated:
        outcome = NO_GO
    elif (
        len(downward) >= SEPARATED_SHARE * len(points)
        and len(downward) == len(separated)
        and median_closed >= MATERIAL_SHARE
    ):
        outcome = GO
    elif not downward:
        outcome = NO_GO
    else:
        outcome = INCONCLUSIVE
    return Verdict(
        outcome=outcome,
        points=points,
        target=target,
        separated=separated,
        median_closed=median_closed,
    )


def figure(verdict: Verdict, before: Scored, after: Scored) -> Path:
    """The two density curves, with both reference lines and both own thresholds.

    Plotted against ``1 - threshold`` on a log axis as experiment 8 does, so
    the two figures read the same way round: the cut tightens to the right.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 7.0), sharex=True)
    x = [1.0 - point.threshold for point in verdict.points]

    for scored, colour, marker in ((before, "tab:red", "o"), (after, "tab:blue", "s")):
        top.plot(
            x,
            [100 * scored.density[point.threshold] for point in verdict.points],
            marker=marker,
            color=colour,
            label=f"{scored.member.name}: {scored.member.label}",
        )
        own = scored.at_own_threshold(tuple(point.threshold for point in verdict.points))
        if own is not None:
            top.axvline(
                1.0 - scored.trained.threshold,
                color=colour,
                linestyle=":",
                alpha=0.6,
                label=f"{scored.member.name}'s own threshold ({scored.trained.threshold:g})",
            )

    top.axhline(
        100 * verdict.target,
        color="tab:green",
        linestyle="--",
        label=f"both generators' own class mask ({100 * verdict.target:.2f}%)",
    )
    top.set_ylabel("masked pixels, % of live")
    top.set_yscale("log")
    top.set_title(
        f"Experiment 12: mask density on real 16A, {before.trained.steps} steps "
        f"- {verdict.outcome}",
        fontsize=10,
    )
    top.legend(fontsize=7)
    top.grid(alpha=0.3)

    difference = [100 * point.difference for point in verdict.points]
    spread = [100 * point.spread for point in verdict.points]
    bottom.errorbar(x, difference, yerr=spread, marker="o", color="tab:purple", capsize=3)
    bottom.axhline(0.0, color="black", linewidth=0.8)
    bottom.set_ylabel("before - after, percentage points")
    bottom.set_xlabel("1 - threshold (log scale, cut tightens to the right)")
    bottom.set_xscale("log")
    bottom.invert_xaxis()
    bottom.grid(alpha=0.3)
    bottom.set_title(
        "The difference, with the block-to-block spread of the paired difference", fontsize=9
    )

    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    return FIGURE_PATH


def density_table(verdict: Verdict, before: Scored, after: Scored) -> str:
    rows = [
        "| threshold | before, % of live | after, % of live | difference | block spread "
        "| apart? | share of gap closed |",
        "|---|---|---|---|---|---|---|",
    ]
    for point in verdict.points:
        rows.append(
            f"| {point.threshold:g} | {100 * point.before:.2f} | {100 * point.after:.2f} "
            f"| {100 * point.difference:+.2f} | {100 * point.spread:.2f} "
            f"| {'**yes**' if point.separated else 'no'} "
            f"| {point.closed_share(verdict.target):+.0%} |"
        )
    return "\n".join(rows)


def saturation_table(verdict: Verdict, before: Scored, after: Scored) -> str:
    """What the fitter did, so a density read below its ceiling is readable as such."""
    rows = [
        "| threshold | before: features/block | after: features/block | either saturated? |",
        "|---|---|---|---|",
    ]
    for point in verdict.points:
        t = point.threshold
        saturated = before.saturated[t] or after.saturated[t]
        rows.append(
            f"| {t:g} | {before.features_per_block[t]:.1f} | {after.features_per_block[t]:.1f} "
            f"| {'yes' if saturated else 'no'} |"
        )
    return "\n".join(rows)


def verdict_paragraph(verdict: Verdict) -> str:
    """What the rule decided, and what it commits the ticket to.

    One branch per outcome, each naming the criterion it met or missed, so the
    decision is readable as a rule applied rather than as a conclusion
    reached.
    """
    apart = (
        f"{len(verdict.separated)} of {len(verdict.points)} swept threshold(s) separate by more "
        f"than the blocks disagree about the difference, "
        f"{len(verdict.downward)} of them in the direction the fit predicts"
    )
    closed = f"the median threshold closes {verdict.median_closed:+.0%} of the distance"
    bar = (
        f"The bar, set before the run: {SEPARATED_SHARE:.0%} of the grid apart and downward, "
        f"and a median {MATERIAL_SHARE:.0%} of the gap closed."
    )
    if verdict.outcome == GO:
        return f"""**Verdict: go.** {apart}, and {closed} to the density the
network was trained to reproduce. {bar} Both criteria are met, so the texture
fit changed what the network does on real rock and not only what the strips
look like.

What that buys is the 24,000-step retrain at the committed recipe, seed 0, and
the three criteria it unlocks: held-out synthetic through experiment 7, the
per-class type accuracy against the 0.884 ceiling, and real 16A on the test
split. The ablation follows it."""
    if verdict.outcome == NO_GO:
        return f"""**Verdict: no-go.** {apart}, and {closed} to the density the
network was trained to reproduce. {bar} The curves do not clear it.

So the texture fit did not change what the network does on real granite, which
is what GE-0048's honest negative predicted. That is a result and not a
failure: experiment 11 closed 7 of 8 statistics and the one it could not close
- `gradient p50`, at +1.34 of the within-real spread - is the first
explanation to reach for, because it is the statistic nearest the scale a
convolutional first layer sees. Closing it means replacing bilinearly
upsampled octaves with correlated fine-scale texture, which is a change to the
noise *model* and so an ADR rather than another knob.

The retrain and the ablation do not run, their criteria are recorded as
explicitly unmet, and the GPU goes to GE-0020's pretraining instead."""
    return f"""**Verdict: inconclusive.** {apart}, and {closed} to the density
the network was trained to reproduce. {bar} Part of it is met and part is not.

This was named before the run as the likeliest real outcome, and it is
recorded as itself rather than argued into a go: a curve that moves at some
thresholds and not others, or moves reliably but by a share of the gap too
small to be worth 2.5 hours, is evidence of a small effect and not of the
lever this program is looking for.

It declines the retrain on the same terms as a no-go. What separates the two
is what they say about the generator - there is something here, and
`gradient p50` at +1.34 is still the residual that would explain why it is not
more - so the next move is the noise model, which is an ADR, and the GPU goes
to GE-0020 meanwhile."""


def note(verdict: Verdict, before: Scored, after: Scored, *, n_blocks: int, n_expert: int) -> str:
    members_table = "\n".join(
        f"| `{scored.member.name}` | {scored.member.label} | `{scored.member.fingerprint}` | "
        f"{scored.trained.threshold:g} | {100 * scored.member.own_density:.2f}% |"
        for scored in (before, after)
    )
    return f"""
Does the fitted generator change the network, or only the strips?

Two {before.trained.steps}-step runs differing in **nothing but the
generator** - same `configs/train.yaml`, same seed {PROBE_SEED}, same strip
stream, trained in-process so they cannot drift apart on anything else - scored
over {n_blocks} block(s) of 16A's reserved fine-tune interval against
{n_expert} published pick(s). No test depth is read. This decides whether the
24,000-step retrain is worth 2.5 hours of GPU; it produces no absolute number
and nothing here should be quoted as one.

| member | generator | fingerprint | own threshold | its class mask |
|---|---|---|---|---|
{members_table}

**Why density and not F1.** GE-0036's note: F1 can move for reasons that have
nothing to do with the sim-to-real gap, density cannot. And the two generators
draw the *same* class masks - both {100 * verdict.target:.2f}% of live pixels,
because dropping `bed_boundary` changed which label a feature carries and not
where features are. That equality is what lets a density difference here be
attributed to the texture fit rather than to the labels.

**Read as a curve.** A {before.trained.steps}-step run reaches three
validation checks, so the threshold it stores is noisy; reading each model at
its own would confound the comparison with threshold-selection noise. Both
models are read across experiment 8's whole grid instead, and each one's own
threshold is marked on the figure.

{density_table(verdict, before, after)}

The spread column is the block-to-block standard deviation of the **paired**
difference - both models see the same blocks, so the block's own character
cancels and a difference smaller than either model's own variation is still
readable. A row counts as apart when the difference exceeds it.

{verdict_paragraph(verdict)}

**What the fitter was doing.** A density is only a density; below the
threshold where RANSAC stops returning its `max_features` ceiling it is also
what the fitter had to work with.

{saturation_table(verdict, before, after)}

**What this does not say.** Nothing about held-out synthetic, nothing about the
test split, and nothing about F1 at any length of training. Both members are
short runs whose purpose is a comparison, and both are labelled
`{before.trained.steps}`-step for that reason.

![Generator probe](figures/generator-probe.png)
""".strip()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=PROBE_STEPS)
    parser.add_argument("--seed", type=int, default=PROBE_SEED)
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
        help="override the swept grid (default: experiment 8's)",
    )
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    loaded = experiment8.load_image_and_survey()
    if loaded is None:
        return 1
    image, survey = loaded

    fine_tune = load_splits().fine_tune
    every_pick = list(load_picks(fine_tune.well))
    blocks = experiment8.fitted_blocks(image, fine_tune, every_pick, count=args.blocks)
    if not blocks:
        log.warning("no fine-tune block overlaps both the image and the pick log")
        return 1

    context = experiment8.Context(
        reader=experiment8.Reader(image=image, survey=survey, well=fine_tune.well, blocks=blocks),
        fit=RansacConfig.from_yaml(),
        eval_config=EvalConfig.from_yaml(),
    )
    expert = to_borehole_frame(picks_inside(fine_tune.picks(every_pick), blocks), survey)
    grid = tuple(args.thresholds) if args.thresholds else experiment8.GRID

    before_member, after_member = members()
    if before_member.fingerprint == after_member.fingerprint:
        log.error(
            "both members fingerprint as %s, so this would compare a generator with "
            "itself. configs/synth.yaml is at its by-eye baseline.",
            before_member.fingerprint,
        )
        return 1

    scored = []
    for member in (before_member, after_member):
        trained = train_member(member, steps=args.steps, seed=args.seed)
        stored = trained.stored_fingerprint
        if stored is not None and stored != member.fingerprint:
            log.error(
                "%s saved fingerprint %s but was handed %s",
                member.checkpoint_name,
                stored,
                member.fingerprint,
            )
            return 1
        log.info(
            "%s: threshold %.5g, checkpoint %s (generator %s)",
            member.name,
            trained.threshold,
            trained.checkpoint.name if trained.checkpoint else "not saved",
            stored or member.fingerprint,
        )
        scored.append(score_member(trained, context, expert, grid))
    before, after = scored

    target = before_member.own_density
    if abs(target - after_member.own_density) > SAME_DENSITY:
        log.warning(
            "the two generators' own class masks differ (%.4f against %.4f), so a density "
            "difference below cannot be attributed to texture alone",
            target,
            after_member.own_density,
        )
    verdict = decide(curve(before, after, grid), target=target)

    for point in verdict.points:
        log.info(
            "  %-8.6g: before %.2f%%  after %.2f%%  diff %+.2f  spread %.2f  %s",
            point.threshold,
            100 * point.before,
            100 * point.after,
            100 * point.difference,
            100 * point.spread,
            "apart" if point.separated else "-",
        )
    log.info(
        "verdict %s: %d/%d apart, median %.0f%% of the gap closed",
        verdict.outcome,
        len(verdict.separated),
        len(verdict.points),
        100 * verdict.median_closed,
    )

    log.info("figure: %s", figure(verdict, before, after))
    if args.no_record:
        log.info("not recorded (--no-record)")
        return 0
    recorded = record_note(
        RUN_NAME,
        note(verdict, before, after, n_blocks=len(blocks), n_expert=len(expert)),
    )
    log.info("recorded in %s", recorded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
