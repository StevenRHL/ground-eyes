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
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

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
"""GE-0036's row, and the default comparison's name.

Kept as the default rather than removed: `docs/data/generator-probe.json` and
the recorded row both use it, and `--from-json` must keep re-recording the row
it measured.
"""

KNOWN_RUN_NAMES: Final = frozenset({"12-generator-probe", "12-emission-probe"})
"""Every row this script may write.

A saved measurement is only accepted if it names one of these, so a JSON file
from some other experiment cannot be re-recorded as a probe row.
"""
FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "generator-probe.png"
"""GE-0036's figure. Each comparison gets its own; see :func:`figure_path`."""


def figure_path(comparison: str) -> Path:
    """Where a comparison's figure lives.

    Separate files for the same reason the measurements are separate: a shared
    path means the second comparison silently overwrites the first one's
    picture, leaving a row pointing at a figure of someone else's curves.
    """
    if comparison == "ge0036":
        return FIGURE_PATH
    return FIGURE_PATH.with_name(f"{comparison}-probe.png")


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
    declared_fingerprint: str | None = None
    """Set when this arm's generator no longer exists in the code (GE-0060).

    Normally an arm's fingerprint is computed from its config, and the stored
    one in the checkpoint must match. That assumes the generator is a function
    of the config, which GE-0059 established it is not: the digest now covers
    the generator's *code* too, so an arm trained before a code change can
    never be recomputed - the code that produced it is gone.

    `models/ge0049-probe-before.pt` is exactly that. It was trained on the
    generator before GE-0058 fixed its emission, on a laptop, and it is
    gitignored, so it cannot be regenerated from this repository at all. Its
    fingerprint is declared here rather than derived, and the assertion in
    :func:`read_member` still does its job - it refuses any checkpoint that is
    not the one this arm names.
    """

    @property
    def fingerprint(self) -> str:
        if self.declared_fingerprint is not None:
            return self.declared_fingerprint
        return synth_fingerprint(self.generator)

    @property
    def own_density(self) -> float:
        """What this generator's exact class mask marks, as a share of live pixels.

        The line its model's real-data density should be read against: it is
        the density the network was trained to reproduce.
        """
        return float(experiment8.generator_density(self.generator))


CLIPPED_GENERATOR_FINGERPRINT: Final = "f3da5caa1ca82a98"
"""What `models/ge0049-probe-before.pt` carries, and no current generator does.

A config-only digest, from before GE-0059 widened the scheme, naming the
generator from before GE-0058 fixed its emission. Both facts are why it has to
be a literal: that generator's code is deleted and its digest scheme is
replaced, so there is nothing left to recompute it from.
"""


@dataclass(frozen=True, slots=True)
class Comparison:
    """Two arms, what the row is called, and whether it can be trained."""

    key: str
    run_name: str
    question: str
    decides: str
    """What running it buys, in the recorded row's own words."""
    attribution: str
    """Why the two arms' class masks are equal, which is the probe's premise.

    Specific to the comparison and therefore not writable once in the
    template: GE-0036's arms matched because dropping `bed_boundary` changed
    which label a feature carries and not where features are, while GE-0058's
    match because both arms carry the same config outright.
    """
    before: Member
    after: Member
    trainable: bool
    """False when one arm's generator is not in the code any more.

    Such a comparison can only ever be ``--score-only``: training its ``before``
    arm would train the *current* generator and silently compare it with
    itself. The flag makes that a refusal instead of a wrong number.
    """


def ge0036_comparison() -> Comparison:
    """Did fitting the texture knobs change the network, or only the strips?"""
    return Comparison(
        key="ge0036",
        run_name="12-generator-probe",
        question="does the fitted generator change the network, or only the strips?",
        decides=("whether the 24,000-step retrain is worth 2.5 hours of GPU"),
        attribution=(
            "because dropping `bed_boundary` changed which label a feature carries and not\n"
            "where features are. That equality is what lets a density difference here be\n"
            "attributed to the texture fit rather than to the labels"
        ),
        before=Member(
            name="before",
            label="by-eye generator (GE-0015)",
            generator=baseline_generator(),
            checkpoint_name="ge0036-probe-before.pt",
        ),
        after=Member(
            name="after",
            label="fitted generator (GE-0036)",
            generator=committed_generator(),
            checkpoint_name="ge0036-probe-after.pt",
        ),
        trainable=True,
    )


def ge0058_comparison() -> Comparison:
    """Did fixing the emission make the network less trigger-happy on real granite?

    The cheap test of GE-0058. Its `before` arm is a checkpoint trained on the
    generator that pinned 64.8% of live synthetic pixels to the log floor, so
    this is the one comparison in the project that asks whether a *defect* was
    costing real-data performance, rather than whether a knob was.

    Both arms carry the committed config, so `own_density` is identical by
    construction and the attribution this probe rests on holds exactly: the
    class masks never moved, only the pixel values around them.
    """
    committed = committed_generator()
    return Comparison(
        key="ge0058",
        run_name="12-emission-probe",
        question="does fixing the generator's emission change the network on real granite?",
        decides=(
            "whether GE-0058's emission fix is worth a 24,000-step retrain, and whether "
            "the clipping was costing real-data performance"
        ),
        attribution=(
            "because both arms carry the *same* `configs/synth.yaml`: GE-0058 changed what a\n"
            "pixel is worth, not where features are. That equality is what lets a density\n"
            "difference here be attributed to the emission alone"
        ),
        before=Member(
            name="before",
            label="clipped emission (pre-GE-0058)",
            generator=committed,
            checkpoint_name="ge0049-probe-before.pt",
            declared_fingerprint=CLIPPED_GENERATOR_FINGERPRINT,
        ),
        after=Member(
            name="after",
            label="resistivity emission (GE-0058)",
            generator=committed,
            checkpoint_name="ge0060-probe-after.pt",
        ),
        trainable=False,
    )


COMPARISONS: Final = {
    "ge0036": ge0036_comparison,
    "ge0058": ge0058_comparison,
}
"""Every comparison this probe can run, by name.

Replaces a hardcoded pair. That pair could express only the comparison it was
written for, and GE-0058 needed a different one three weeks later - so the next
generator change would have had to edit this file's internals again, which is
how a measurement script turns into a one-off.
"""


def comparison_for_run(run_name: str) -> Comparison:
    """The comparison that owns a row, so a re-record describes what it measured.

    `--from-json` re-decides and rewrites the prose from a saved measurement,
    and the prose is comparison-specific. Looking it up by row name means a
    GE-0058 re-record cannot be written up as GE-0036's question, which is
    exactly what happened before this existed.
    """
    for builder in COMPARISONS.values():
        comparison = builder()
        if comparison.run_name == run_name:
            return comparison
    raise ValueError(f"no comparison owns row {run_name!r}")


def members(comparison: str = "ge0036") -> tuple[Member, Member]:
    """The pair, before first, so every table and curve reads in that order."""
    return (COMPARISONS[comparison]().before, COMPARISONS[comparison]().after)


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
    held_out: dict[str, float] | None = None
    """The checkpoint's own held-out synthetic validation at its best check."""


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
            held_out=saved.validation,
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


def checkpoint_path(member: Member) -> Path:
    """Where this member's weights live, from the same config the run uses."""
    return TrainConfig.from_yaml().checkpoint_dir / member.checkpoint_name


def read_member(member: Member) -> Trained:
    """One member read off disk, trained earlier, scored now.

    What makes a killed run recoverable rather than wasted. GE-0047 gave every
    run its own checkpoint name precisely so a half-finished comparison leaves
    identifiable artefacts, and this is the other half of that: the weights
    already measured can be re-scored without spending the GPU on weights that
    would only be the same again.

    The stored fingerprint is checked against the generator this member
    describes, so a stale checkpoint from a different generator is refused
    rather than silently scored as if it were this one.
    """
    path = checkpoint_path(member)
    saved = load_checkpoint(path)
    if saved.synth_fingerprint != member.fingerprint:
        raise ValueError(
            f"{path.name} was trained on generator {saved.synth_fingerprint}, but "
            f"{member.name} is {member.fingerprint}. Retrain it rather than scoring it."
        )
    log.info(
        "read %s: generator %s, threshold %g, %d step(s)",
        path.name,
        saved.synth_fingerprint,
        saved.threshold,
        saved.steps,
    )
    return Trained(
        member=member,
        network=saved.network,
        threshold=saved.threshold,
        steps=saved.steps,
        checkpoint=path,
        stored_fingerprint=saved.synth_fingerprint,
        held_out=saved.validation,
    )


@dataclass(frozen=True, slots=True)
class MemberResult:
    """One member's measurement: everything the write-up needs, and no network.

    Deliberately holds no :class:`DipNet` and no :class:`SynthConfig`, so it
    serialises. A 30-minute run whose write-up cannot be regenerated without
    retraining is a trap - the prose gets one attempt, and the second attempt
    costs the GPU again. `--json` writes this and `--from-json` reads it back.

    ``per_block`` keeps the individual block densities rather than only their
    mean, because the decision rule needs the block-to-block spread and a mean
    cannot supply it.
    """

    name: str
    label: str
    fingerprint: str
    stored_fingerprint: str | None
    threshold: float
    steps: int
    own_density: float
    density: dict[float, float]
    per_block: dict[float, tuple[float, ...]]
    f1: dict[float, float]
    features_per_block: dict[float, float]
    saturated: dict[float, bool]
    held_out: dict[str, float] | None = None
    """This arm's own held-out synthetic validation, from its checkpoint.

    Added in GE-0060. The row had been reporting only real-data density, which
    cannot show the thing ADR 0003 decision 6 asks every retrain to make
    visible: a realism gain bought with a synthetic loss. GE-0058's two arms
    differ here by almost a factor of two, and without this column the row
    would not have said so.

    ``None`` for a measurement saved before this existed.
    """

    def as_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "fingerprint": self.fingerprint,
            "stored_fingerprint": self.stored_fingerprint,
            "threshold": self.threshold,
            "steps": self.steps,
            "own_density": self.own_density,
            "density": {repr(k): v for k, v in self.density.items()},
            "per_block": {repr(k): list(v) for k, v in self.per_block.items()},
            "f1": {repr(k): v for k, v in self.f1.items()},
            "features_per_block": {repr(k): v for k, v in self.features_per_block.items()},
            "saturated": {repr(k): v for k, v in self.saturated.items()},
            "held_out": self.held_out,
        }

    @classmethod
    def from_json(cls, blob: dict[str, Any]) -> MemberResult:
        return cls(
            name=str(blob["name"]),
            label=str(blob["label"]),
            fingerprint=str(blob["fingerprint"]),
            stored_fingerprint=blob["stored_fingerprint"],
            threshold=float(blob["threshold"]),
            steps=int(blob["steps"]),
            own_density=float(blob["own_density"]),
            density={float(k): float(v) for k, v in blob["density"].items()},
            per_block={float(k): tuple(float(x) for x in v) for k, v in blob["per_block"].items()},
            f1={float(k): float(v) for k, v in blob["f1"].items()},
            features_per_block={float(k): float(v) for k, v in blob["features_per_block"].items()},
            held_out=blob.get("held_out"),
            saturated={float(k): bool(v) for k, v in blob["saturated"].items()},
        )

    def at_own_threshold(self, grid: tuple[float, ...]) -> float | None:
        """Density at the nearest swept threshold to this model's own."""
        if not grid:
            return None
        nearest = min(grid, key=lambda value: abs(value - self.threshold))
        return self.density[nearest]


def score_member(
    trained: Trained, context: object, expert: list[Pick], grid: tuple[float, ...]
) -> MemberResult:
    """Run one member over every block at every threshold, through experiment 8.

    Experiment 8's sweep is reused whole rather than reimplemented: it already
    runs the network once per block and re-cuts the probabilities per
    threshold, and its own ``Scored`` already carries density,
    features-per-block and saturation. A second implementation here would be a
    second thing to keep correct.
    """
    log.info("scoring %s over %d threshold(s)", trained.member.name, len(grid))
    sweep = experiment8.run_sweep(trained.network, context, grid=grid)
    rows = {threshold: sweep.at(threshold, expert, context=context) for threshold in grid}
    return MemberResult(
        name=trained.member.name,
        label=trained.member.label,
        fingerprint=trained.member.fingerprint,
        stored_fingerprint=trained.stored_fingerprint,
        threshold=trained.threshold,
        steps=trained.steps,
        own_density=trained.member.own_density,
        density={threshold: row.density for threshold, row in rows.items()},
        per_block={
            threshold: tuple(float(value) for value in sweep.density[threshold])
            for threshold in grid
        },
        f1={threshold: row.report.headline.f1 for threshold, row in rows.items()},
        features_per_block={threshold: row.features_per_block for threshold, row in rows.items()},
        saturated={threshold: row.saturated for threshold, row in rows.items()},
        held_out=trained.held_out,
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

    def improvement(self, target: float) -> float:
        """How much *closer to the target* the after-model's mask is.

        Positive means the after-model sits nearer the density the generator
        was trained to produce, whichever side of it either model is on.

        **This replaced :attr:`difference` as what the rule reads (GE-0061),
        and the distinction is the whole of that ticket.** `difference` asks
        only whether the mask got thinner, so a mask collapsing toward 0.00% of
        live pixels against a 3.79% target scored as the best possible
        outcome - while :meth:`closed_share`, in the same rule, refused to
        score those very thresholds. Below the target, thinner is further away.
        """
        return abs(self.before - target) - abs(self.after - target)

    def closed_share(self, target: float) -> float | None:
        """Share of the before-model's distance to the generator's own density closed.

        The denominator is the whole distance a perfect texture fit could
        close, so 1.0 means the after-model marks exactly what it was trained
        to mark and 0.0 means the change bought nothing. Negative means it
        moved away.

        ``None`` only when the before-model is already *exactly* at the target,
        where there is no distance to close and a share is undefined.

        **Widened by GE-0061**, which changed nothing in the regime this was
        written for: where both models sit above the target, the distance
        closed is exactly `before - after`, so this agrees with the old
        `difference / (before - target)` to the last decimal - a test pins
        that. What it no longer does is return ``None`` whenever the
        before-model is under the target, which on this grid was 8 of 11
        thresholds, including the 0.9995 that `configs/predict.yaml` actually
        serves.
        """
        distance = abs(self.before - target)
        return self.improvement(target) / distance if distance > 0 else None


def curve(before: MemberResult, after: MemberResult, grid: tuple[float, ...]) -> tuple[Point, ...]:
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
    median_closed: float | None
    """Median share of the gap closed, over the thresholds where there *is* a gap.

    ``None`` when no threshold has one, which would mean the before-model was
    already at or below its training density everywhere and this comparison
    has nothing to measure.
    """

    n_applicable: int
    """How many thresholds the median was taken over, so a median of one is visible."""

    @property
    def retrain(self) -> bool:
        """Only a clear go buys the GPU."""
        return self.outcome == GO

    @property
    def improved(self) -> tuple[Point, ...]:
        """Separated thresholds where the after-model sits nearer the target density."""
        return tuple(point for point in self.separated if point.improvement(self.target) > 0)

    @property
    def worsened(self) -> tuple[Point, ...]:
        """Separated thresholds where the after-model sits *further* from the target.

        The outcome nobody wrote a paragraph for: the change moving the network
        away from the density it was trained to produce. It is a no-go like any
        other, but it is not the null result and must not be written as one.
        """
        return tuple(point for point in self.separated if point.improvement(self.target) < 0)

    @property
    def thinner(self) -> tuple[Point, ...]:
        """Separated thresholds where the after-model's mask is simply thinner.

        Not what the rule reads - :attr:`improved` is - and kept because the
        superseded target-blind rule read exactly this, so the write-up can say
        what that rule would have returned and the change stays auditable
        (GE-0061). Never decide anything with it.
        """
        return tuple(point for point in self.separated if point.difference > 0)

    @property
    def share_separated(self) -> float:
        return len(self.separated) / len(self.points) if self.points else 0.0


def decide(points: tuple[Point, ...], *, target: float) -> Verdict:
    """Apply the rule written down before the run.

    A go needs three things at once: the curves apart by more than the blocks
    disagree, over most of the grid, **toward** the generator's own density,
    and by a material share of the distance to it. Any two without the third is
    not a go - a large move at one threshold is noise with a good story, and a
    reliable move of half a per cent is a footnote.

    "Toward" is :meth:`Point.improvement`, not :attr:`Point.difference`
    (GE-0061). Reading the plain difference made a mask collapsing toward zero
    the best possible result, which is not selectivity but a dead mask - and it
    contradicted `closed_share`, which already declined to score those
    thresholds.
    """
    separated = tuple(point for point in points if point.separated)
    improved = tuple(point for point in separated if point.improvement(target) > 0)
    closed = [
        share for share in (point.closed_share(target) for point in points) if share is not None
    ]
    median_closed = float(np.median(closed)) if closed else None

    if not separated:
        outcome = NO_GO
    elif (
        len(improved) >= SEPARATED_SHARE * len(points)
        and len(improved) == len(separated)
        and median_closed is not None
        and median_closed >= MATERIAL_SHARE
    ):
        outcome = GO
    elif not improved:
        outcome = NO_GO
    else:
        outcome = INCONCLUSIVE
    return Verdict(
        outcome=outcome,
        points=points,
        target=target,
        separated=separated,
        median_closed=median_closed,
        n_applicable=len(closed),
    )


def figure(verdict: Verdict, before: MemberResult, after: MemberResult, destination: Path) -> Path:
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
            label=f"{scored.name}: {scored.label}",
        )
        own = scored.at_own_threshold(tuple(point.threshold for point in verdict.points))
        if own is not None:
            top.axvline(
                1.0 - scored.threshold,
                color=colour,
                linestyle=":",
                alpha=0.6,
                label=f"{scored.name}'s own threshold ({scored.threshold:g})",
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
        f"Experiment 12: mask density on real 16A, {before.steps} steps - {verdict.outcome}",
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
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination


def density_table(verdict: Verdict, before: MemberResult, after: MemberResult) -> str:
    rows = [
        "| threshold | before, % of live | after, % of live | difference | block spread "
        "| apart? | share of gap closed |",
        "|---|---|---|---|---|---|---|",
    ]
    for point in verdict.points:
        share = point.closed_share(verdict.target)
        # `n/a` rather than 0%: at a tight threshold the before-model is
        # already below the density it was trained to produce, so there is no
        # gap for the fit to close and a percentage of it would be fiction.
        closed = f"{share:+.0%}" if share is not None else "n/a"
        rows.append(
            f"| {point.threshold:g} | {100 * point.before:.2f} | {100 * point.after:.2f} "
            f"| {100 * point.difference:+.2f} | {100 * point.spread:.2f} "
            f"| {'**yes**' if point.separated else 'no'} | {closed} |"
        )
    return "\n".join(rows)


def saturation_table(verdict: Verdict, before: MemberResult, after: MemberResult) -> str:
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


@dataclass(frozen=True, slots=True)
class Measurement:
    """A finished probe, with no network in it, so a re-record costs nothing.

    The 1,500-step pair plus 1,034 RANSAC fits take half an hour. Writing the
    prose correctly took two attempts, and without this the second attempt
    would have cost the GPU a second time - which is also the state the
    seven-member ablation would have been in.
    """

    before: MemberResult
    after: MemberResult
    grid: tuple[float, ...]
    target: float
    seed: int
    n_blocks: int
    n_expert: int
    run_name: str = "12-generator-probe"
    """Which row this measurement is. Defaults to GE-0036's for old files.

    Carried in the JSON so `--from-json` re-records the row it measured rather
    than whichever comparison happens to be the default. Without it a GE-0058
    re-record would overwrite GE-0036's row with GE-0058's numbers, which is
    the kind of mistake that is invisible afterwards.
    """

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "run": self.run_name,
                    "before": self.before.as_json(),
                    "after": self.after.as_json(),
                    "grid": list(self.grid),
                    "target": self.target,
                    "seed": self.seed,
                    "n_blocks": self.n_blocks,
                    "n_expert": self.n_expert,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return path

    @classmethod
    def read(cls, path: Path) -> Measurement:
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
        run_name = blob.get("run")
        if run_name not in KNOWN_RUN_NAMES:
            raise ValueError(f"{path} records {run_name!r}, not one of {sorted(KNOWN_RUN_NAMES)}")
        return cls(
            before=MemberResult.from_json(blob["before"]),
            after=MemberResult.from_json(blob["after"]),
            grid=tuple(float(value) for value in blob["grid"]),
            target=float(blob["target"]),
            seed=int(blob["seed"]),
            n_blocks=int(blob["n_blocks"]),
            n_expert=int(blob["n_expert"]),
            run_name=str(run_name),
        )


def verdict_paragraph(verdict: Verdict) -> str:
    """What the rule decided, and what it commits the ticket to.

    One branch per outcome, each naming the criterion it met or missed, so the
    decision is readable as a rule applied rather than as a conclusion
    reached. The no-go branch splits again on *direction*, because "the fit
    changed nothing" and "the fit made it worse" are different findings and
    only one of them is the null result.
    """
    apart = (
        f"{len(verdict.separated)} of {len(verdict.points)} swept threshold(s) separate by more "
        f"than the blocks disagree about the difference, "
        f"{len(verdict.improved)} of them toward the density the generator draws"
    )
    if verdict.median_closed is None:
        closed = (
            "no swept threshold leaves the before-model above the density it was trained to "
            "produce, so there is no gap for the fit to close"
        )
    else:
        closed = (
            f"over the {verdict.n_applicable} threshold(s) where there is a gap to close, the "
            f"median one closes {verdict.median_closed:+.0%} of it"
        )
    bar = (
        f"The bar, set before the run: {SEPARATED_SHARE:.0%} of the grid apart and toward the "
        f"target, "
        f"and a median {MATERIAL_SHARE:.0%} of the gap closed."
    )
    if verdict.outcome == GO:
        return f"""**Verdict: go.** {apart}, and {closed}. {bar} Both criteria are
met, so the texture fit changed what the network does on real rock and not only
what the strips look like.

What that buys is the 24,000-step retrain at the committed recipe, seed 0, and
the three criteria it unlocks: held-out synthetic through experiment 7, the
per-class type accuracy against the 0.884 ceiling, and real 16A on the test
split. The ablation follows it."""

    if verdict.outcome == NO_GO and verdict.worsened:
        worst = min(verdict.worsened, key=lambda point: point.improvement(verdict.target))
        return f"""**Verdict: no-go, and not the null result.** {apart}, and
{closed}. {bar}

**The fit moved the network the wrong way.** This is the outcome no paragraph
was written for in advance, and it is a stronger finding than the one that
was. The fitted generator's model does not mark *less* of the real image than
the by-eye generator's - it marks **more**, at every threshold on the grid, and
by more than the blocks disagree at {len(verdict.worsened)} of them. At
{worst.threshold:g} it marks {100 * worst.after:.2f}% of live pixels against
{100 * worst.before:.2f}%, where the density it was trained to produce is
{100 * verdict.target:.2f}% and real 16A's published mask sits near 11.6%.

So matching the generator's marginal texture statistics to real granite did not
make the network more selective on real granite. It made it less selective.
The mechanism the fit changed most is the one to suspect:
`background.fractal_amplitude` went from 0.25 to 1.6, a x6.4 correction, which
is what closed `contrast 8px` from +2.77 to -0.18 - and a network trained on
strips whose background now carries six times the variance has every reason to
fire on textured rock. The statistic was matched; what the statistic stands for
was not.

That is a result about the *approach* and not only about these knobs, so it is
worth more than the retrain it declines. ADR 0003 decision 1 fits texture on
the premise that matching measured statistics narrows the domain gap, and this
is the first direct test of that premise on the thing that matters - a network,
on real rock. It failed. `gradient p50`, left at +1.34 of the within-real
spread because no knob closes it, is the residual that points at why: the fit
could match contrast at 4, 8 and 16 px and the depth spectrum while leaving the
*pixel-scale* structure wrong, and a convolutional first layer sees pixel
scale. A sum of bilinearly upsampled octaves has no correlated fine detail to
give it, so the only way to raise fine-scale contrast was to raise coarse
amplitude - which is what the search did, and what the network then learned.

**What this does not license.** It does not say the generator is worse overall:
held-out synthetic says the fitted strips are a harder task, not a worse one,
and each model is validated on its own generator's strips so those two numbers
are not a like-for-like comparison. And it does not vindicate the by-eye
values, which were never measured against anything - it says the measured ones
are not better *by this test*, which is the only test that has been run.

The retrain and the ablation do not run, their criteria are recorded as
explicitly unmet, and the GPU goes to GE-0020's pretraining. Replacing the
noise model is an ADR, and this row is the evidence for opening one."""

    if verdict.outcome == NO_GO:
        return f"""**Verdict: no-go.** {apart}, and {closed}. {bar} The curves do
not clear it.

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

    return f"""**Verdict: inconclusive.** {apart}, and {closed}. {bar} Part of it
is met and part is not.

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


def _held_out(scored: MemberResult, key: str) -> str:
    """One held-out figure, or ``n/a`` for a measurement saved before GE-0060.

    ``n/a`` rather than a blank or a zero: `docs/results.md`'s own header says a
    metric shown as `n/a` was not measurable for that run, which is not the
    same as zero.
    """
    if scored.held_out is None or key not in scored.held_out:
        return "n/a"
    return f"{scored.held_out[key]:.3f}"


def audit_paragraph(verdict: Verdict) -> str:
    """What the superseded target-blind rule would have returned (GE-0061).

    Written into every row so the rule change is auditable from the row
    itself rather than from a ticket. It reports counts, not a second verdict:
    the old rule's directional test was "did the mask get thinner", which is
    :attr:`Verdict.thinner`, and that is data this measurement already holds.
    """
    return (
        f"**Read by the superseded rule.** Until GE-0061 the directional test here was "
        f"whether the mask simply got *thinner*, with no reference to the target, while "
        f"`closed_share` in the same rule declined to score any threshold where the "
        f"before-model was already under it. Of the {len(verdict.separated)} separated "
        f"threshold(s), {len(verdict.thinner)} are thinner and {len(verdict.improved)} are "
        f"nearer the {100 * verdict.target:.2f}% the generator draws. Where those two counts "
        f"disagree, the old rule was rewarding a mask for vanishing - at the tight end of "
        f"this grid a thinner mask is further from the target, not closer to it."
    )


def note(verdict: Verdict, measurement: Measurement, comparison: Comparison) -> str:
    """The recorded row's prose.

    Takes the whole measurement rather than its parts: every field used here
    comes from it, and threading four of them separately is how the signature
    grew past what it could carry.
    """
    before, after = measurement.before, measurement.after
    n_blocks, n_expert = measurement.n_blocks, measurement.n_expert
    members_table = "\n".join(
        f"| `{scored.name}` | {scored.label} | `{scored.fingerprint}` | "
        f"{scored.threshold:g} | {100 * scored.own_density:.2f}% | "
        f"{_held_out(scored, 'f1')} | {_held_out(scored, 'type_accuracy')} |"
        for scored in (before, after)
    )
    question = comparison.question[0].upper() + comparison.question[1:]
    return f"""
{question}

Two {before.steps}-step runs differing in **nothing but the
generator** - same `configs/train.yaml`, same seed {PROBE_SEED}, same strip
stream, scored over {n_blocks} block(s) of 16A's reserved fine-tune interval
against {n_expert} published pick(s). No test depth is read. This decides
{comparison.decides}; it produces no absolute number and nothing here should be
quoted as one.

| member | generator | fingerprint | own threshold | its class mask | held-out F1 | held-out type |
|---|---|---|---|---|---|---|
{members_table}

**Why density and not F1.** GE-0036's note: F1 can move for reasons that have
nothing to do with the sim-to-real gap, density cannot. And the two generators
draw the *same* class masks - both {100 * verdict.target:.2f}% of live pixels,
{comparison.attribution}.

**Read as a curve.** A {before.steps}-step run reaches three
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

{audit_paragraph(verdict)}

**What the fitter was doing.** A density is only a density; below the
threshold where RANSAC stops returning its `max_features` ceiling it is also
what the fitter had to work with.

{saturation_table(verdict, before, after)}

**What this does not say.** Nothing about held-out synthetic, nothing about the
test split, and nothing about F1 at any length of training. Both members are
short runs whose purpose is a comparison, and both are labelled
`{before.steps}`-step for that reason.

![Generator probe](figures/generator-probe.png)
""".strip()


DEFAULT_JSON: Final = repo_root() / "docs" / "data" / "generator-probe.json"
"""GE-0036's measurement. Each comparison gets its own file; see :func:`json_path`."""


def json_path(comparison: str) -> Path:
    """Where a comparison's measurement lives.

    Separate files per comparison, because `--from-json` re-decides and
    re-records from one, and a shared path would mean the second comparison
    silently destroyed the first one's evidence.
    """
    if comparison == "ge0036":
        return DEFAULT_JSON
    return DEFAULT_JSON.with_name(f"{comparison}-probe.json")


"""Where the measurement is written, so the write-up can be regenerated."""


def report(measurement: Measurement, *, record: bool) -> Verdict:
    """Decide, draw and record from a measurement. No GPU, no data loading."""
    verdict = decide(
        curve(measurement.before, measurement.after, measurement.grid), target=measurement.target
    )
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
    closed = "n/a" if verdict.median_closed is None else f"{100 * verdict.median_closed:.0f}%"
    log.info(
        "verdict %s: %d/%d apart (%d toward target, %d away), median %s of the distance "
        "closed over %d threshold(s)",
        verdict.outcome,
        len(verdict.separated),
        len(verdict.points),
        len(verdict.improved),
        len(verdict.worsened),
        closed,
        verdict.n_applicable,
    )
    log.info(
        "figure: %s",
        figure(
            verdict,
            measurement.before,
            measurement.after,
            figure_path(comparison_for_run(measurement.run_name).key),
        ),
    )
    if record:
        log.info(
            "recorded in %s",
            record_note(
                measurement.run_name,
                note(verdict, measurement, comparison_for_run(measurement.run_name)),
            ),
        )
    return verdict


def refuse(comparison: Comparison, *, score_only: bool) -> str | None:
    """Why this comparison cannot be run, or ``None`` if it can.

    Both checks guard the same mistake from opposite sides - a probe that
    compares a generator with itself and reports the difference as a result -
    and both are cheap to make before the GPU is touched. Returned as a string
    rather than raised so `main` keeps one exit path for user error.
    """
    before, after = comparison.before, comparison.after
    if not comparison.trainable and not score_only:
        return (
            f"comparison {comparison.key!r} cannot be trained: its 'before' arm "
            f"({before.label}) was trained on a generator this repository no longer "
            f"contains, so training it now would compare the current generator with "
            f"itself. Pass --score-only, with models/{before.checkpoint_name} present."
        )
    if before.fingerprint == after.fingerprint:
        return (
            f"both members fingerprint as {before.fingerprint}, so this would compare a "
            f"generator with itself. For {comparison.key!r}, check whether "
            f"configs/synth.yaml is at its by-eye baseline."
        )
    return None


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparison",
        choices=sorted(COMPARISONS),
        default="ge0036",
        help="which pair to compare (default: GE-0036's fitted-generator probe)",
    )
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
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="where to write the measurement (default: per --comparison)",
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help="re-decide, redraw and re-record from a saved measurement, training nothing",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="score the checkpoints already on disk instead of training new ones",
    )
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)
    comparison = COMPARISONS[args.comparison]()
    log.info("comparison %s: %s", comparison.key, comparison.question)

    # Re-recording a finished run costs nothing and trains nothing. This is the
    # path to use when the prose is wrong, which is the common case: the
    # numbers are measured once and described more than once.
    if args.from_json is not None:
        log.info("re-recording from %s; training nothing", args.from_json)
        report(Measurement.read(args.from_json), record=not args.no_record)
        return 0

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

    before_member, after_member = comparison.before, comparison.after
    refusal = refuse(comparison, score_only=args.score_only)
    if refusal is not None:
        log.error("%s", refusal)
        return 1

    measured = []
    for member in (before_member, after_member):
        if args.score_only:
            trained = read_member(member)
        else:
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
        measured.append(score_member(trained, context, expert, grid))
    before, after = measured

    target = before_member.own_density
    if abs(target - after_member.own_density) > SAME_DENSITY:
        log.warning(
            "the two generators' own class masks differ (%.4f against %.4f), so a density "
            "difference below cannot be attributed to texture alone",
            target,
            after_member.own_density,
        )

    measurement = Measurement(
        before=before,
        after=after,
        grid=grid,
        target=target,
        seed=args.seed,
        n_blocks=len(blocks),
        n_expert=len(expert),
        run_name=comparison.run_name,
    )
    destination = args.json if args.json is not None else json_path(comparison.key)
    log.info("measurement written to %s", measurement.write(destination))
    report(measurement, record=not args.no_record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
