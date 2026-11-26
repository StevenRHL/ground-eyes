"""Experiment 13: choose the fitter's gates against a real predicted mask (GE-0038).

`configs/fit.yaml` sets two values this run is about, and says in writing that
neither could be chosen yet.

`max_features: 40` is justified there by one sentence - "Most features read off
one strip" - and was never measured. GE-0033 then found it **binding**: sweeping
the on-feature threshold over the reserved fine-tune block, the fitter returned
its ceiling of 40 features in every block at every threshold from 0.50 to 0.98,
while the masked share of live pixels fell from about 26% to about 6%. Across
that whole range the number of picks a block reports is a property of the config
file and not of the model, the image or the threshold - so the precision of
0.113 published on 16A counts predictions the cap chose.

`max_dip_deg: 85` is the opposite case: the measurement exists and was refused.
88 scored better on synthetic (F1 0.880 against 0.869, recall 0.819 against
0.799) and was not taken because at 88 degrees the amplitude is 3.1 m, five
times the height of the strip it is fitted in, so the fit extrapolates far
beyond its 120 degrees of azimuth span - "exactly what would misfire on a real,
noisy predicted mask - which cannot be tested until there is a model to produce
one (GE-0016). **Revisit this value then, with a real mask, rather than on the
simulator.**" This is that revisit.

**Read on the fine-tune block, never a test depth.** Every block comes from
`Split.blocks`, which keeps only blocks lying wholly inside the split, so a
value fitted here cannot have seen the depths it will be scored on - and each
chosen value carries the F1 of each half of the block separately, which is the
stability ADR 0003 decision 4 asks of a fitted number.

**One forward pass and one mask per block.** Unlike experiment 8, where the
swept axis moved the mask, every gate setting here fits the *same* pixels: the
network runs once per strip, the mask is cut once, and the gates differ only in
what the fitter is allowed to do with it. A difference between two rows is
therefore a difference between the gates and nothing else.

**A real-data gain has to show its synthetic cost.** A looser gate can lift a
real score by reporting more of a mask that is still wrong, so any value this
run changes is also re-scored on the generator's *exact* mask through
`experiments/07_fit_and_accuracy.py`'s `fitter_ceiling`, where the labels leave
no doubt about what a wrong pick is.

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes
    uv run python -m dipnet.io.forge
    uv run python experiments/13_fitter_gates.py
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval import EvalConfig, EvalReport, record_result, to_borehole_frame  # noqa: E402
from dipnet.eval.splits import load_splits, picks_inside  # noqa: E402
from dipnet.fit.ransac import FitConfig, fit_mask  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.model.predict import Thresholds, predict  # noqa: E402
from dipnet.model.train import load_checkpoint  # noqa: E402
from dipnet.model.unet import DipNet  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

experiment7 = importlib.import_module("07_fit_and_accuracy")
experiment8 = importlib.import_module("08_real_threshold")

log = logging.getLogger("experiment-13")

RUN_NAME: Final = "13-fitter-gates"
FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "fitter-gates.png"

CAPS: Final = (5, 10, 20, 40, 80, 200)
"""Feature ceilings to try, spanning the committed 40 in both directions.

Roughly doubling, because the question is an order of magnitude rather than a
unit: GE-0033 measured the fitter pinned at 40, so what matters is whether a
real 2 m block wants five features or two hundred. The top value is there to
stop binding - a cap the fitter does not reach is the measurement of what a
block actually holds, which is the number `configs/fit.yaml` has never had.
"""

DIP_CEILINGS: Final = (85.0, 88.0)
"""The committed ceiling and the one that beat it on synthetic and was refused.

Both are swept at every cap rather than only at the chosen one, because the two
gates interact: a dip ceiling that admits wild extrapolations costs nothing
while the cap is binding - the extra candidates are discarded anyway - and
starts costing precision the moment it is not.
"""

CEILING_STRIPS: Final = 24
"""Held-out synthetic strips for the exact-mask re-score, matching experiment 7.

The same count as `07-fit-and-accuracy`'s `fitter-ceiling` row, so a changed
gate's synthetic cost is read against that row rather than against a number
measured over a different amount of data.
"""


@dataclass(frozen=True, slots=True)
class Gate:
    """One setting of the two gates this run chooses."""

    max_features: int
    max_dip_deg: float

    @property
    def label(self) -> str:
        return f"cap {self.max_features}, dip {self.max_dip_deg:g}"

    def applied(self, base: FitConfig) -> FitConfig:
        """``base`` with these two values replaced and everything else untouched.

        The other five settings stay at the committed values deliberately: this
        run changes two gates, and a config rebuilt from scratch here would
        quietly drift from `configs/fit.yaml` on the rest.
        """
        return dataclasses.replace(
            base, max_features=self.max_features, max_dip_deg=self.max_dip_deg
        )


@dataclass(slots=True)
class Trial:
    """What one gate setting produced over every block."""

    gate: Gate
    found: list[Pick] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    """Features fitted in each block."""

    leftover: list[int] = field(default_factory=list)
    """Masked pixels in each block that ended up on no fitted feature."""


@dataclass(frozen=True, slots=True)
class Scored:
    """One gate setting, scored over the blocks and over each half of them."""

    gate: Gate
    report: EvalReport
    shallow: EvalReport
    deep: EvalReport
    features_per_block: float
    leftover_per_block: float
    min_inliers: int
    min_azimuth_span_deg: float
    plateau_features: float
    """Features a block reports under the most permissive cap in the sweep."""

    @property
    def saturated(self) -> bool:
        """Did the fitter hand back its ceiling on average, rather than a count?"""
        return self.features_per_block >= self.gate.max_features - 0.5

    @property
    def binds(self) -> bool:
        """Did this cap cost the fitter features the most permissive one found?

        Not the same question as :attr:`saturated`, and the difference is why
        this exists. A mean over blocks sits well below a small cap as soon as
        one block holds few pixels, so a cap of 5 averaging 2.3 features looks
        unsaturated while still binding in the blocks that had more to report -
        in this run it costs recall 0.528 against 0.415. Measuring against the
        plateau asks the question that matters: is this ceiling costing
        anything at all?
        """
        return self.features_per_block < self.plateau_features - BINDING_TOLERANCE

    @property
    def half_gap(self) -> float:
        """How far the two halves of the block disagree about this setting."""
        return abs(self.shallow.headline.f1 - self.deep.headline.f1)

    @property
    def binding_gate(self) -> str:
        """Which gate stopped the fitter, read off its loop's own exit conditions.

        `fit_mask` leaves while it is under `max_features` *and* at least
        `min_inliers` pixels are unexplained, and breaks when no remaining
        candidate passes. So the three exits are distinguishable without
        instrumenting the fitter: at the ceiling it was the cap; under the
        ceiling with too few pixels left it was the mask running out; under the
        ceiling with pixels to spare it was a quality gate refusing them.
        """
        if self.saturated:
            return f"`max_features` ({self.gate.max_features})"
        if self.leftover_per_block < self.min_inliers:
            return f"`min_inliers` ({self.min_inliers}), the mask running out"
        return (
            f"`min_azimuth_span_deg` ({self.min_azimuth_span_deg:g}) or "
            f"`max_dip_deg` ({self.gate.max_dip_deg:g}), refusing the pixels left"
        )


@dataclass(frozen=True, slots=True)
class Outcome:
    """Everything the write-up needs, so the note takes one argument."""

    scored: tuple[Scored, ...]
    chosen: Scored
    committed: Scored
    steeper: Scored
    """The chosen cap at the 88 degree ceiling, which is the value GE-0017 refused."""

    density: float
    threshold: float
    threshold_source: str
    checkpoint: Path
    n_blocks: int
    n_expert: int
    boundary_m: float
    synthetic: dict[str, EvalReport]

    @property
    def at_committed_dip(self) -> tuple[Scored, ...]:
        """The cap sweep at the committed dip ceiling, which is what chooses the cap."""
        return tuple(row for row in self.scored if row.gate.max_dip_deg == COMMITTED_DIP_DEG)

    @property
    def binding_stops_at(self) -> str:
        """The smallest swept cap that costs the fitter nothing."""
        free = [row.gate.max_features for row in self.at_committed_dip if not row.binds]
        return f"{min(free)}" if free else "nowhere in the swept range"

    @property
    def plateau(self) -> float:
        """Features a real block reports when no cap is constraining it."""
        return max(row.features_per_block for row in self.at_committed_dip)

    @property
    def f1_spread(self) -> float:
        """How far F1 moves across the whole cap sweep, at the committed dip."""
        scores = [row.report.headline.f1 for row in self.at_committed_dip]
        return max(scores) - min(scores)

    @property
    def one_pick(self) -> float:
        """What a single extra matched pick is worth in F1, at the committed setting."""
        return float(experiment8.one_pick_f1(self.committed.report.headline))

    @property
    def worst_half_gap(self) -> float:
        """The widest disagreement between the halves across the sweep."""
        return max(row.half_gap for row in self.scored)

    @property
    def keeps_committed_cap(self) -> bool:
        """Does `configs/fit.yaml`'s cap already cost the fitter nothing?

        When it does, this run changes no value: every non-binding cap is
        measurement-identical, so there is nothing to buy by moving it, and the
        committed one carries more headroom for the thinner, better masks
        GE-0049 and GE-0020 are expected to produce - a tighter ceiling could
        start binding on one of those without anything noticing.
        """
        return not self.committed.binds

    @property
    def changes_dip(self) -> bool:
        return self.chosen.gate.max_dip_deg != COMMITTED_DIP_DEG


COMMITTED_DIP_DEG: Final = 85.0
"""The ceiling in `configs/fit.yaml` today, so "changed" is measured against it."""

BINDING_TOLERANCE: Final = 0.05
"""Features a block, below which a cap counts as costing nothing.

A twentieth of a feature over tens of blocks: small enough that a cap which
truly constrains one block in twenty still reads as binding, large enough
that two settings returning the same candidates are not separated by
floating-point noise in a mean.
"""


def run_trials(
    network: DipNet,
    context: Any,
    gates: tuple[Gate, ...],
    *,
    threshold: float,
) -> tuple[dict[Gate, Trial], float]:
    """Fit every gate setting over every block, one forward pass and one mask each.

    Returns the trials and the mean masked share of live pixels - which belongs
    to the mask rather than to any gate, so it is measured once.
    """
    reader = context.reader
    base = context.fit
    trials = {gate: Trial(gate=gate) for gate in gates}
    configs = {gate: gate.applied(base) for gate in gates}
    density: list[float] = []
    for index, strip in reader.strips():
        prediction = predict(network, strip)
        live = int(np.count_nonzero(prediction.live)) or 1
        mask = prediction.mask_at(threshold)
        marked = int(np.count_nonzero(mask))
        density.append(marked / live)
        for gate in gates:
            found = fit_mask(strip, mask, configs[gate], well=reader.well)
            trial = trials[gate]
            trial.found += list(found.picks)
            trial.counts.append(len(found.candidates))
            trial.leftover.append(found.pixels_total - found.pixels_used)
        if index % 10 == 0 or index == len(reader.blocks):
            log.info("  %d/%d block(s)", index, len(reader.blocks))
    return trials, float(np.mean(density)) if density else 0.0


def score_trial(trial: Trial, expert: list[Pick], *, context: Any, plateau: float) -> Scored:
    """Score one gate setting over all the blocks, and over each half of them."""
    boundary = context.reader.boundary_m
    base = context.fit
    name = f"{RUN_NAME}-cap{trial.gate.max_features}-dip{trial.gate.max_dip_deg:g}"
    return Scored(
        gate=trial.gate,
        report=context.score(name, trial.found, expert),
        shallow=context.score(
            f"{name}-shallow",
            [pick for pick in trial.found if pick.md_m < boundary],
            [pick for pick in expert if pick.md_m < boundary],
        ),
        deep=context.score(
            f"{name}-deep",
            [pick for pick in trial.found if pick.md_m >= boundary],
            [pick for pick in expert if pick.md_m >= boundary],
        ),
        features_per_block=float(np.mean(trial.counts)) if trial.counts else 0.0,
        leftover_per_block=float(np.mean(trial.leftover)) if trial.leftover else 0.0,
        min_inliers=base.min_inliers,
        min_azimuth_span_deg=base.min_azimuth_span_deg,
        plateau_features=plateau,
    )


def synthetic_cost(
    chosen: Scored, committed: Scored, *, base: FitConfig, strips: int
) -> dict[str, EvalReport]:
    """Score the committed gates, and the chosen ones if they differ, on exact masks.

    Only those two. Every extra entry is ``strips`` strips of generation and a
    RANSAC fit each, and a table of rows that are identical by construction is
    not a measurement. The committed row is always present because it is the
    line the chosen one has to be read against.
    """
    reports = {
        f"committed ({committed.gate.label})": experiment7.fitter_ceiling(
            strips=strips,
            fit=committed.gate.applied(base),
            name=f"{RUN_NAME}-synthetic-committed",
        )
    }
    if chosen.gate != committed.gate:
        reports[f"chosen ({chosen.gate.label})"] = experiment7.fitter_ceiling(
            strips=strips,
            fit=chosen.gate.applied(base),
            name=f"{RUN_NAME}-synthetic-chosen",
        )
    return reports


def choose(rows: tuple[Scored, ...]) -> Scored:
    """The smallest cap that costs the fitter nothing: where binding stops.

    **Not the best F1, and that is the finding rather than a shortcut.** This
    sweep's F1 spans 0.004 across every cap from 5 to 200, while the two halves
    of the same block disagree by about 0.103 at every one of them - twenty-five
    times more. A cap picked by F1 here would be picked from a difference
    smaller than `one_pick_f1`, the unit experiment 8 established for exactly
    this judgement, and smaller still than the disagreement between the halves
    it was fitted on. ADR 0003 decision 4 asks for split-half stability so that
    this kind of choice is caught rather than made.

    What the sweep does separate cleanly is *where the ceiling stops costing
    anything*: below it a cap removes features the fitter found, at and above it
    every setting returns the same candidates and is measurement-identical. The
    smallest such cap is therefore the one value in the sweep that states
    something about the data - what a real 2 m block actually holds - instead of
    being an arbitrary pick from a flat region.
    """
    free = [row for row in rows if not row.binds]
    if not free:
        # Every cap tried constrains the fitter, so the sweep never reached the
        # plateau and the largest is the best information it has.
        return max(rows, key=lambda row: row.gate.max_features)
    return min(free, key=lambda row: row.gate.max_features)


def figure(outcome: Outcome) -> Path:
    """Two panels: what the cap buys, and where it stops binding."""
    rows = outcome.at_committed_dip
    caps = [row.gate.max_features for row in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for label, values, colour in (
        ("precision", [row.report.headline.precision for row in rows], "tab:blue"),
        ("recall", [row.report.headline.recall for row in rows], "tab:orange"),
        ("F1", [row.report.headline.f1 for row in rows], "tab:green"),
    ):
        left.plot(caps, values, marker="o", color=colour, label=label)
    left.axvline(
        outcome.committed.gate.max_features,
        color="tab:grey",
        linestyle=":",
        label=f"configs/fit.yaml ({outcome.committed.gate.max_features})",
    )
    # Labelled by what it is rather than as "chosen": when the committed cap
    # already costs nothing, this run changes no value, and a line reading
    # "chosen" beside a different number would say otherwise.
    left.axvline(
        outcome.chosen.gate.max_features,
        color="tab:red",
        linestyle="--",
        label=f"binding stops ({outcome.chosen.gate.max_features})",
    )
    left.set_xscale("log")
    left.set_xticks(caps)
    left.get_xaxis().set_major_formatter(ScalarFormatter())
    left.set_xlabel("max_features")
    left.set_ylabel(f"score at +/-{outcome.chosen.report.headline_tolerance_m:g} m")
    left.set_title(f"What the cap buys on real {outcome.chosen.report.well}")
    left.set_ylim(0.0, 1.0)
    left.legend(fontsize="small")
    left.grid(alpha=0.3)

    counts = [row.features_per_block for row in rows]
    right.plot(caps, counts, marker="o", color="tab:purple", label="features fitted / block")
    right.plot(caps, caps, color="tab:grey", linestyle=":", label="the cap itself")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xticks(caps)
    right.get_xaxis().set_major_formatter(ScalarFormatter())
    right.set_xlabel("max_features")
    right.set_ylabel("features a block reports")
    right.set_title("Where the cap stops binding")
    right.legend(fontsize="small")
    right.grid(alpha=0.3)

    fig.suptitle(
        f"Fitter gates on a real predicted mask: {outcome.checkpoint.name} at "
        f"{outcome.threshold:g}, {outcome.n_blocks} fine-tune blocks",
        fontsize="medium",
    )
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    return FIGURE_PATH


def sweep_table(outcome: Outcome) -> str:
    """Every gate setting, with what stopped the fitter in each."""
    rows = [
        "| max_features | max_dip_deg | features / block | precision | recall | F1 "
        "| what stopped the fitter |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in outcome.scored:
        count = (
            f"**{row.features_per_block:.1f}** (ceiling)"
            if row.saturated
            else f"{row.features_per_block:.1f}"
        )
        rows.append(
            f"| {row.gate.max_features} | {row.gate.max_dip_deg:g} | {count} "
            f"| {row.report.headline.precision:.3f} | {row.report.headline.recall:.3f} "
            f"| {row.report.headline.f1:.3f} | {row.binding_gate} |"
        )
    return "\n".join(rows)


def stability_table(outcome: Outcome) -> str:
    """Each setting's F1 on each half of the block, so a fitted value's stability shows."""
    edge = outcome.boundary_m
    rows = [
        f"| setting | F1 shallow (< {edge:.0f} m) | F1 deep (>= {edge:.0f} m) | gap |",
        "|---|---|---|---|",
    ]
    rows += [
        f"| {row.gate.label} | {row.shallow.headline.f1:.3f} "
        f"| {row.deep.headline.f1:.3f} | {row.half_gap:.3f} |"
        for row in outcome.scored
    ]
    return "\n".join(rows)


def synthetic_table(outcome: Outcome) -> str:
    """The exact-mask score at each setting this run changed, where the labels are exact."""
    rows = [
        "| setting | precision | recall | F1 | orientation within 10 deg |",
        "|---|---|---|---|---|",
    ]
    for label, report in outcome.synthetic.items():
        rows.append(
            f"| {label} | {report.headline.precision:.3f} | {report.headline.recall:.3f} "
            f"| {report.headline.f1:.3f} | {report.headline_within:.3f} |"
        )
    return "\n".join(rows)


def cap_finding(outcome: Outcome) -> str:
    """What the cap sweep established, written from the rows rather than by hand."""
    verdict = (
        f"**`max_features` stays at {outcome.committed.gate.max_features}, and this is the "
        f"first run entitled to say so.** It costs the fitter nothing: it returns the same "
        f"{outcome.committed.features_per_block:.1f} features a block as a cap of "
        f"{outcome.at_committed_dip[-1].gate.max_features}, for the same precision, recall "
        f"and F1. Every non-binding cap is measurement-identical, so there is nothing to buy "
        f"by moving it - and the committed value keeps headroom for the thinner masks GE-0049 "
        f"and GE-0020 are meant to produce, where a tighter ceiling could start binding with "
        f"nothing to notice it. What changes in `configs/fit.yaml` is the justification, from "
        f'"Most features read off one strip" to this measurement.'
        if outcome.keeps_committed_cap
        else f"**`max_features` moves from {outcome.committed.gate.max_features} to "
        f"{outcome.chosen.gate.max_features}**, because the committed value binds: it returns "
        f"{outcome.committed.features_per_block:.1f} features a block where an unconstrained "
        f"fitter returns {outcome.plateau:.1f}, so it was discarding candidates the model "
        f"found."
    )
    return f"""\
**The cap cannot be chosen on F1, and measuring that is half the result.**
Across every cap from {outcome.at_committed_dip[0].gate.max_features} to
{outcome.at_committed_dip[-1].gate.max_features} the headline F1 moves
{outcome.f1_spread:.3f} - against {outcome.one_pick:.3f} for a single extra
matched pick, and against a {outcome.worst_half_gap:.3f} disagreement between
the two halves of the very block the value would be fitted on. The sweep is
flat to well inside its own noise, so any cap picked by score here would be
picked from nothing. ADR 0003 decision 4 asks for split-half stability so that
this is caught rather than committed.

**What the sweep does separate is where the ceiling stops costing anything.**
Binding stops at {outcome.binding_stops_at}: below it a cap removes features the
fitter found - a cap of {outcome.at_committed_dip[0].gate.max_features} returns
{outcome.at_committed_dip[0].features_per_block:.1f} features a block for recall
{outcome.at_committed_dip[0].report.headline.recall:.3f} against
{outcome.committed.report.headline.recall:.3f} - and at or above it every
setting returns the same candidates. So a real 2 m block of 16A holds
**{outcome.plateau:.1f} fitted features** at this operating point, which is the
number `configs/fit.yaml` has never carried and the answer to the question it
left open.

{verdict}

**What that means for the precision published before this run.** GE-0033's
finding stands for the thresholds it swept - at 0.50 to 0.98 the mask is dense
and the fitter does sit on its ceiling, so the 0.113 precision on 16A was
indeed a count the cap chose. It does not stand at the threshold a real run now
uses: at {outcome.threshold:g} the mask is {100 * outcome.density:.2f}% of live
pixels and the cap is irrelevant. The confound GE-0038 was opened to remove was
real and is now bounded to the operating points where it applies.
"""


def dip_finding(outcome: Outcome) -> str:
    """Whether 88 degrees misfires on a real mask, the question left open in writing."""
    steeper = outcome.steeper
    at_committed_dip = next(
        row
        for row in outcome.scored
        if row.gate.max_features == steeper.gate.max_features
        and row.gate.max_dip_deg == COMMITTED_DIP_DEG
    )
    identical = (
        abs(steeper.report.headline.f1 - at_committed_dip.report.headline.f1) < outcome.one_pick
        and abs(steeper.features_per_block - at_committed_dip.features_per_block)
        < BINDING_TOLERANCE
    )
    if identical:
        return f"""\
**`max_dip_deg`: 85 against 88 on a real mask, and the answer is that it does
not matter here.** At every cap in the sweep the two ceilings return the same
features a block and the same precision, recall and F1 - at the chosen cap of
{steeper.gate.max_features}, {at_committed_dip.features_per_block:.1f} features
for F1 {at_committed_dip.report.headline.f1:.3f} against
{steeper.features_per_block:.1f} for {steeper.report.headline.f1:.3f}. No
candidate with a dip between 85 and 88 degrees survives the other gates on this
mask, so the ceiling is not load-bearing on real 16A at this operating point.

`configs/fit.yaml` refused 88 on a prediction: at 88 degrees the amplitude is
3.1 m, five times the height of the strip it is fitted in, against 120 degrees
of required azimuth span, which "is exactly what would misfire on a real, noisy
predicted mask - which cannot be tested until there is a model to produce one".
The prediction is neither confirmed nor refuted: the misfire it feared cannot
happen here because nothing reaches the ceiling at all. **85 stays**, which is
the conservative reading, and the file now records that the revisit happened
and what it found rather than still asking for it. On synthetic, where the mask
is exact and features really do reach 85 degrees, 88 measured better (F1 0.880
against 0.869) - so the two values remain separable there and not here, and a
future mask dense enough to reach the ceiling should re-measure this.
"""
    direction = (
        "better" if steeper.report.headline.f1 > at_committed_dip.report.headline.f1 else "worse"
    )
    return f"""\
**`max_dip_deg`: 85 against 88 on a real mask.** At the chosen cap of
{steeper.gate.max_features}, 85 degrees scores F1
{at_committed_dip.report.headline.f1:.3f} (precision
{at_committed_dip.report.headline.precision:.3f}, recall
{at_committed_dip.report.headline.recall:.3f}) and 88 degrees scores
{steeper.report.headline.f1:.3f} ({steeper.report.headline.precision:.3f},
{steeper.report.headline.recall:.3f}), with {steeper.features_per_block:.1f}
features a block against {at_committed_dip.features_per_block:.1f} - so 88 is
{direction} on a real predicted mask, which is the condition
`configs/fit.yaml` asked for this to be judged under. On synthetic 88 measured
better (F1 0.880 against 0.869) and was refused because at 88 degrees the
amplitude is 3.1 m, five times the strip it is fitted in.
"""


def note(outcome: Outcome) -> str:
    """The finding, written from the run rather than by hand."""
    chosen = outcome.chosen
    return f"""\
The two values `configs/fit.yaml` could not choose, chosen against a real
predicted mask. GE-0033 found the first of them binding - the fitter returned
its `max_features` ceiling of 40 in every block at every threshold from 0.50 to
0.98 - which means the pick counts, and so the precision, of every real-data row
published before this one were partly a property of that file. This run is the
measurement that was missing.

**What was read.** `{outcome.checkpoint.name}` at a threshold of
{outcome.threshold:g}, from {outcome.threshold_source}, over {outcome.n_blocks}
blocks of the reserved fine-tune interval holding {outcome.n_expert} published
picks. The mask marks {100 * outcome.density:.2f}% of live pixels, and it is the
*same* mask for every row below: the network runs once per strip and the gates
differ only in what the fitter may do with those pixels.

**No test depth was read.** Every block comes from `Split.blocks` on the
`fine_tune` split, which keeps only blocks lying wholly inside it. The values
chosen here are therefore fitted on depths that are never scored, and each
carries the F1 of each half of the block separately below (ADR 0003 decision 4).

{sweep_table(outcome)}

{cap_finding(outcome)}

**The plateau is still three times the expert's count, and that is the real
gap.** An unconstrained fitter reports {outcome.plateau:.1f} features a 2 m
block against roughly {outcome.n_expert / outcome.n_blocks:.1f} published picks
per block. No setting of these two gates closes that: the mask is several times
too dense on real granite because the generator does not model the texture the
real image has (ADR 0003), and loosening a gate only lets the fitter report
more of a mask that is still wrong. GE-0049 and GE-0020 are the two levers on
it; this run's job was to stop the fitter's configuration from standing in
front of the measurement, not to improve it.

{dip_finding(outcome)}

**This cap and that threshold were each chosen under the other, and that is a
real limit on both.** GE-0033 swept the on-feature threshold with
`max_features` pinned at 40, found the fitter at its ceiling from 0.50 to 0.98,
and chose {outcome.threshold:g} - a value that far out is partly a statement
about the cap, as `configs/predict.yaml` says in writing. This run sweeps the
cap at that threshold. So where the cap no longer binds, the reason is in part
that the threshold was pushed until it stopped binding. The entanglement is not
removed by either run on its own, and neither value should be read as
independently optimal. What *is* established here is narrower and still worth
having: at the operating point a real run actually uses, these are the gates'
measured scores, and the gate that limits the picks is named rather than
assumed. GE-0038's own note asks for the cap to be re-measured after a
generator or pretraining change (GE-0049, GE-0020) rather than assumed to
survive a better mask; `configs/predict.yaml` asks for the threshold to be
re-fitted at the same time. They should be re-fitted together, and jointly,
which neither ticket currently says.

**The gate underneath.** A cap that stops binding exposes whichever gate is
next, so the chosen setting's is named in the table above: at
{chosen.gate.label} it was stopped by {chosen.binding_gate}, with
{chosen.leftover_per_block:.0f} masked pixels a block left unexplained against
a `min_inliers` of {chosen.min_inliers} and a `min_azimuth_span_deg` of
{chosen.min_azimuth_span_deg:g}. Those two values are unchanged by this run and
are reported, not fitted.

### Split-half stability

{stability_table(outcome)}

### The same gates on the generator's exact mask

{synthetic_table(outcome)}

A real-data gain can be bought by loosening a gate until the fitter reports
more of a mask that is still wrong, which is why any changed value is re-scored
here on {CEILING_STRIPS} held-out synthetic strips through
`experiments/07_fit_and_accuracy.py`'s `fitter_ceiling` - the generator's exact
class mask, where a wrong pick is unambiguous. Read this as the cost side of
the choice above.

**Orientation on 16A is not a result of this run.** GE-0026 swept every
candidate reading of this image's azimuth reference and established none, so the
azimuth half of every real-16A orientation number carries an unmeasured constant
rotation. The gates chosen here are chosen on the depth columns.

![Fitter gates on a real mask](figures/fitter-gates.png)
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=experiment8.DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--blocks",
        type=int,
        default=None,
        help="score an evenly spaced subset of the fine-tune blocks, for a quick run",
    )
    parser.add_argument(
        "--caps",
        type=int,
        nargs="+",
        default=None,
        help=f"override the swept feature ceilings (default: {' '.join(map(str, CAPS))})",
    )
    parser.add_argument(
        "--strips",
        type=int,
        default=CEILING_STRIPS,
        help="held-out synthetic strips for the exact-mask re-score",
    )
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    if not args.checkpoint.exists():
        log.warning(
            "%s does not exist; train one with `uv run python -m dipnet.model.train`",
            args.checkpoint,
        )
        return 1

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

    checkpoint = load_checkpoint(args.checkpoint)
    stored = Thresholds.from_yaml().for_domain("real")
    threshold = stored if stored is not None else checkpoint.threshold
    source = (
        "configs/predict.yaml's real-domain value"
        if stored is not None
        else "the checkpoint's own, as configs/predict.yaml stores none for real"
    )
    context = experiment8.Context(
        reader=experiment8.Reader(image=image, survey=survey, well=fine_tune.well, blocks=blocks),
        fit=FitConfig.from_yaml(),
        eval_config=EvalConfig.from_yaml(),
    )

    # The committed cap is always swept, whatever `--caps` asks for: every
    # finding below is stated as a change from it, so a sweep that omitted it
    # would have nothing to compare against.
    caps = tuple(sorted({*(args.caps or CAPS), context.fit.max_features}))
    gates = tuple(Gate(cap, dip) for dip in DIP_CEILINGS for cap in caps)
    log.info(
        "fitting %d gate setting(s) over %d block(s) of %s, from %s at %g (%s)",
        len(gates),
        len(blocks),
        fine_tune.well,
        args.checkpoint.name,
        threshold,
        source,
    )

    trials, density = run_trials(checkpoint.network, context, gates, threshold=threshold)
    expert = to_borehole_frame(picks_inside(fine_tune.picks(every_pick), blocks), survey)
    if not expert:
        raise ValueError("no published pick falls inside the fitted blocks; nothing to score")
    # The plateau is a property of the sweep, not of a row, so it is measured
    # before anything is scored: a cap "binds" only relative to what the most
    # permissive setting managed to find.
    plateau = max(
        float(np.mean(trial.counts)) if trial.counts else 0.0 for trial in trials.values()
    )
    scored = tuple(
        score_trial(trials[gate], expert, context=context, plateau=plateau) for gate in gates
    )
    for row in scored:
        log.info(
            "  %-18s: F1 %.3f (P %.3f R %.3f), %.1f features/block, stopped by %s",
            row.gate.label,
            row.report.headline.f1,
            row.report.headline.precision,
            row.report.headline.recall,
            row.features_per_block,
            row.binding_gate,
        )
    log.info("an unconstrained fitter reports %.1f feature(s) a block", plateau)

    at_committed = tuple(row for row in scored if row.gate.max_dip_deg == COMMITTED_DIP_DEG)
    chosen = choose(at_committed)
    steeper = next(
        row
        for row in scored
        if row.gate.max_features == chosen.gate.max_features
        and row.gate.max_dip_deg != COMMITTED_DIP_DEG
    )
    # The steeper ceiling is taken only if it is worth more than one matched
    # pick. `configs/fit.yaml` refused 88 degrees for a stated reason, and
    # overturning that on a difference smaller than a single pick would be
    # replacing an argument with noise.
    if steeper.report.headline.f1 - chosen.report.headline.f1 > experiment8.one_pick_f1(
        chosen.report.headline
    ):
        chosen = steeper
    committed = next(
        row
        for row in scored
        if row.gate.max_features == context.fit.max_features
        and row.gate.max_dip_deg == COMMITTED_DIP_DEG
    )

    synthetic = synthetic_cost(chosen, committed, base=context.fit, strips=args.strips)
    outcome = Outcome(
        scored=scored,
        chosen=chosen,
        committed=committed,
        steeper=steeper,
        density=density,
        threshold=threshold,
        threshold_source=source,
        checkpoint=args.checkpoint,
        n_blocks=len(blocks),
        n_expert=len(expert),
        boundary_m=context.reader.boundary_m,
        synthetic=synthetic,
    )
    drawn = figure(outcome)
    headline = context.score(RUN_NAME, trials[chosen.gate].found, expert)
    print(f"\n{headline.as_markdown()}")
    print(f"\nchosen: {chosen.gate.label}, stopped by {chosen.binding_gate}")
    print(f"figure: {drawn}")
    if not args.no_record:
        print(f"recorded in {record_result(headline, notes=note(outcome))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
