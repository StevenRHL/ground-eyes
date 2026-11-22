"""Experiment 3: which depth tolerance should the headline be quoted at? (GE-0029)

The headline tolerance was +/- 0.3 m because MVP.md section 6.5 said so before
anyone had measured how close together the picks being matched actually sit.
This script measures it instead:

    uv run python experiments/03_depth_tolerance.py

Three measurements, and one decision taken from them.

* **Pick spacing.** How far apart consecutive picks sit, per population
  (`dipnet.eval.matching.pick_spacing`). A tolerance wider than that spacing
  cannot attribute a prediction to one pick: several are inside it and the
  pairing is decided by centimetres of depth.
* **The sweep.** Precision, recall, F1, matched/expert *and* the orientation
  shares at every tolerance in `configs/eval.yaml`, for the real fixture window
  and for synthetic strips. The orientation shares are the point: matching is
  already one-to-one and nearest-first (so the counts are sound at any
  tolerance), and what a loose tolerance damages is attribution. If the
  ambiguity is costing orientation accuracy, tightening the tolerance moves the
  shares; if it is not, they stay flat and the attribution story is wrong.
* **The decision.** Encoded in :func:`choose`, not eyeballed: the smallest
  tolerance that keeps recall on every population, floored by the depth
  registration uncertainty GE-0010 measured on the real well. 0.1 m is
  *tighter than that uncertainty*, so it is only chosen if the real fixture is
  measured to survive it.

Deterministic: the fixture window is fixed and the synthetic strips come from
``--seed``. Nothing here is fitted, so there is no training run to repeat.

The number this script chooses is the one that belongs in
`configs/eval.yaml` as ``headline_tolerance_m``; it does not write the config,
because a measurement that edits the settings it was measured under cannot be
re-run to check itself.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from dipnet.baseline import BaselineConfig, run_baseline
from dipnet.eval import (
    BOREHOLE_FRAME,
    EvalConfig,
    EvalReport,
    PickSpacing,
    evaluate,
    pick_spacing,
    record_note,
    to_borehole_frame,
)
from dipnet.io.fixtures import (
    IMAGE_WINDOW_M,
    load_image_fixture,
    load_survey_fixture,
    load_window_picks,
)
from dipnet.io.picks import Pick
from dipnet.synth import SynthConfig, generate

log = logging.getLogger("experiment-03")

RUN_NAME: Final = "depth matching tolerance"
FIXTURE_WELL: Final = "16A(78)-32"
"""The spelling the pick log uses; matching refuses to pair across names."""

SYNTHETIC_WELL: Final = "synthetic"
SYNTHETIC_SEED: Final = 0
SYNTHETIC_STRIPS: Final = (6, 12)
"""Both synthetic populations anything in this repo reports: the nightly gate
runs 6 strips at seed 0, experiment 1 runs 12. A tolerance that suits one and
not the other would be a property of the batch size rather than of the data."""

STRIP_GAP_M: Final = 100.0
"""Depth gap between stacked synthetic strips: wider than any tolerance."""

REFERENCE_TOLERANCE_M: Final = 0.3
"""The inherited headline (MVP.md section 6.5), measured against here.

Not a bound on anything. Tightening is only worth doing if it keeps the picks
the old tolerance was finding, so the old tolerance is the comparison.
"""

REGISTRATION_UNCERTAINTY_M: Final = 0.190
"""How well the real picks are known to be registered to the image, in metres.

GE-0010 fitted the 16A depth shift at +0.150 m with a one-standard-error band
of -0.180 to +0.190 m, and deliberately applied no shift because zero is inside
that band. The wide edge of that band is this number. A matching tolerance
below it rejects pairs for registration reasons that say nothing about pick
quality, so it is a floor on the real data - overridable only by measuring that
the fixture survives a tighter one, which is what :func:`choose` does.
"""

RECALL_MARGIN: Final = 0.10
"""Share of the reference tolerance's recall a tighter tolerance may give up.

Some loss is the point: picks matched only because the tolerance was wide were
matched ambiguously. Losing a tenth of them is tightening; losing more is a
different measurement, not a sharper one.
"""

MATERIAL_SHARE_SHIFT: Final = 0.05
"""How much an orientation share has to move for attribution to explain it.

GE-0029 was raised partly on the suspicion that the sharply bimodal
orientation errors GE-0028 documented are partly a matching artefact: a
prediction paired to a neighbouring plane has a large orientation error that is
nothing to do with how well it found its own. If that is the story, tightening
the tolerance removes those pairings and the share within a fixed angle rises.
Five points is the bar for calling that effect real rather than noise - a
twentieth of the matched picks changing side. Stated here so the claim is
tested by the run instead of being settled by eye.
"""


@dataclass(frozen=True, slots=True)
class Population:
    """One prediction/expert pair to sweep the tolerance over."""

    name: str
    predicted: tuple[Pick, ...]
    expert: tuple[Pick, ...]
    is_real: bool
    """True when the depths carry real registration uncertainty.

    The synthetic generator draws its planes onto the image itself, so its
    truth is registered exactly by construction and the GE-0010 floor does not
    apply to it. The fixture's picks come from a published log and the image
    from a DLIS, and nothing guarantees the two agree to better than GE-0010
    measured.
    """

    note: str


def fixture_population(*, config: BaselineConfig) -> Population:
    """The baseline over the committed 5 m of real 16A FMI and its picks.

    The published picks are geological attitudes and the baseline reads the
    image, so they are rotated into the borehole frame first (GE-0028). The
    rotation does not touch depth, so it changes nothing this script decides -
    but it is what makes the orientation shares in the sweep mean anything.
    """
    image = load_image_fixture()
    survey = load_survey_fixture()
    expert = to_borehole_frame(load_window_picks(), survey)
    result = run_baseline(image, config, well=FIXTURE_WELL)
    low, high = IMAGE_WINDOW_M
    return Population(
        name="fixture",
        predicted=tuple(result.picks),
        expert=tuple(expert),
        is_real=True,
        note=(
            f"Hough baseline over the committed {low:.0f}-{high:.0f} m window of real 16A "
            f"FMI, scored against the published picks inside it, rotated into the "
            f"borehole frame."
        ),
    )


def synthetic_population(*, seed: int, strips: int, config: BaselineConfig) -> Population:
    """The baseline over a batch of synthetic strips, stacked onto one axis."""
    synth_config = SynthConfig.from_yaml()
    predicted: list[Pick] = []
    expert: list[Pick] = []
    offset = 0.0
    for index in range(strips):
        strip = generate(synth_config, seed=seed + index)
        result = run_baseline(strip.image, config, well=SYNTHETIC_WELL)
        low, high = strip.image.md_range_m
        base = offset - low
        predicted += [pick.shifted(base) for pick in result.picks]
        expert += [pick.shifted(base) for pick in strip.truth_picks(SYNTHETIC_WELL)]
        offset += (high - low) + STRIP_GAP_M
    return Population(
        name=f"synthetic-{strips}",
        predicted=tuple(predicted),
        expert=tuple(expert),
        is_real=False,
        note=(
            f"The same baseline over {strips} synthetic strips at seed {seed}, where the "
            f"truth is exact and registered by construction."
        ),
    )


def sweep(population: Population, config: EvalConfig) -> dict[float, EvalReport]:
    """Score the population at every configured tolerance.

    One full report per tolerance, rather than one report with a sweep inside
    it: `dipnet.eval` measures orientation, class and calibration at the
    headline tolerance only, so moving the headline is the only honest way to
    ask what those figures would have been at another one.
    """
    return {
        tolerance: evaluate(
            population.predicted,
            population.expert,
            config=dataclasses.replace(config, headline_tolerance_m=tolerance),
            name=f"{population.name} at {tolerance:g} m",
            frame=BOREHOLE_FRAME,
        )
        for tolerance in config.depth_tolerances_m
    }


@dataclass(frozen=True, slots=True)
class Verdict:
    """Whether one population keeps its picks at one tolerance."""

    population: str
    tolerance_m: float
    recall: float
    reference_recall: float
    is_real: bool

    @property
    def kept(self) -> float:
        """Share of the reference tolerance's recall this tolerance keeps."""
        if not self.reference_recall:
            return math.nan
        return self.recall / self.reference_recall

    @property
    def survives(self) -> bool:
        kept = self.kept
        if math.isnan(kept):
            return False
        return kept >= 1.0 - RECALL_MARGIN

    @property
    def below_registration(self) -> bool:
        """True when this tolerance is tighter than the real data is known to."""
        return self.is_real and self.tolerance_m < REGISTRATION_UNCERTAINTY_M


@dataclass(frozen=True, slots=True)
class Decision:
    """The chosen tolerance, and what it was chosen over."""

    chosen_m: float
    reason: str
    verdicts: tuple[Verdict, ...]

    def at(self, tolerance_m: float) -> tuple[Verdict, ...]:
        return tuple(v for v in self.verdicts if v.tolerance_m == tolerance_m)


def choose(
    sweeps: Mapping[str, Mapping[float, EvalReport]], populations: Sequence[Population]
) -> Decision:
    """Pick the headline tolerance from the sweep, by a stated rule.

    The rule, in order:

    1. A tolerance has to keep at least ``1 - RECALL_MARGIN`` of the recall the
       reference tolerance found, on **every** population. Anything else is a
       different measurement rather than a tighter one.
    2. The tightest tolerance in the config wins if the real fixture survives
       it, however far below :data:`REGISTRATION_UNCERTAINTY_M` it is - a
       measurement beats an a-priori bound.
    3. Otherwise the winner is the smallest surviving tolerance at or above
       :data:`REGISTRATION_UNCERTAINTY_M`, because below that the real picks
       are not known to sit where the matcher is asking them to.
    4. If nothing survives, the reference tolerance stands and the reason says
       so. A tolerance change has to be earned.
    """
    is_real = {population.name: population.is_real for population in populations}
    tolerances = sorted({t for scores in sweeps.values() for t in scores})
    verdicts = tuple(
        Verdict(
            population=name,
            tolerance_m=tolerance,
            recall=scores[tolerance].headline.recall,
            reference_recall=scores[REFERENCE_TOLERANCE_M].headline.recall,
            is_real=is_real[name],
        )
        for name, scores in sweeps.items()
        for tolerance in tolerances
    )
    by_tolerance = {t: [v for v in verdicts if v.tolerance_m == t] for t in tolerances}
    surviving = [t for t in tolerances if all(v.survives for v in by_tolerance[t])]

    if not surviving:
        return Decision(
            chosen_m=REFERENCE_TOLERANCE_M,
            reason=(
                f"no tolerance kept {1.0 - RECALL_MARGIN:.0%} of the recall measured at the "
                f"reference {REFERENCE_TOLERANCE_M:g} m on every population, so the inherited "
                f"headline stands and the tightening is not earned"
            ),
            verdicts=verdicts,
        )

    tightest = tolerances[0]
    if tightest in surviving:
        return Decision(
            chosen_m=tightest,
            reason=(
                f"{tightest:g} m is the tightest tolerance measured and every population keeps "
                f"at least {1.0 - RECALL_MARGIN:.0%} of its reference recall there, including "
                f"the real fixture - so the measurement overrides the "
                f"{REGISTRATION_UNCERTAINTY_M:g} m registration floor rather than deferring to it"
            ),
            verdicts=verdicts,
        )

    above_floor = [t for t in surviving if t >= REGISTRATION_UNCERTAINTY_M]
    if not above_floor:
        return Decision(
            chosen_m=REFERENCE_TOLERANCE_M,
            reason=(
                f"every surviving tolerance ({', '.join(f'{t:g}' for t in surviving)} m) is below "
                f"the {REGISTRATION_UNCERTAINTY_M:g} m registration uncertainty GE-0010 measured, "
                f"so the inherited headline stands"
            ),
            verdicts=verdicts,
        )

    lost = [t for t in tolerances if t < above_floor[0] and t not in surviving]
    return Decision(
        chosen_m=above_floor[0],
        reason=(
            f"{above_floor[0]:g} m is the smallest tolerance at or above the "
            f"{REGISTRATION_UNCERTAINTY_M:g} m depth registration uncertainty GE-0010 measured "
            f"that keeps {1.0 - RECALL_MARGIN:.0%} of the reference recall on every population; "
            f"{', '.join(f'{t:g}' for t in lost)} m did not"
        ),
        verdicts=verdicts,
    )


def _format(value: float, places: int = 3) -> str:
    return "n/a" if math.isnan(value) else f"{value:.{places}f}"


def sweep_table(population: Population, scores: Mapping[float, EvalReport]) -> str:
    """One population's sweep: detection and orientation at every tolerance."""
    angles = sorted(next(iter(scores.values())).orientation.within_deg)
    header = (
        "| tolerance (m) | precision | recall | F1 | matched / expert | "
        + " | ".join(f"within {angle:g} deg" for angle in angles)
        + " | orientation median (deg) |"
    )
    lines = [header, "|" + "---|" * (6 + len(angles))]
    for tolerance, report in sorted(scores.items()):
        score = report.headline
        shares = " | ".join(_format(report.orientation.within_deg[angle]) for angle in angles)
        lines.append(
            f"| {tolerance:g} | {_format(score.precision)} | {_format(score.recall)} "
            f"| {_format(score.f1)} | {score.n_matched} / {score.n_expert} | {shares} "
            f"| {_format(report.orientation.median_deg, 1)} |"
        )
    return "\n".join(lines)


def spacing_table(spacings: Mapping[str, PickSpacing], *, chosen_m: float) -> str:
    """How close together the expert picks sit, per population."""
    lines = [
        "| population | consecutive pairs | median gap (m) | smallest gap (m) | "
        f"pairs closer than {REFERENCE_TOLERANCE_M:g} m | pairs closer than {chosen_m:g} m | "
        f"pairs inside one prediction's {chosen_m:g} m window |",
        "|" + "---|" * 7,
    ]
    for name, spacing in spacings.items():
        lines.append(
            f"| {name} | {spacing.n_pairs} | {_format(spacing.median_m)} "
            f"| {_format(spacing.smallest_m)} "
            f"| {spacing.count_below(REFERENCE_TOLERANCE_M)} "
            f"({_format(spacing.share_below(REFERENCE_TOLERANCE_M), 2)}) "
            f"| {spacing.count_below(chosen_m)} "
            f"({_format(spacing.share_below(chosen_m), 2)}) "
            f"| {spacing.count_below(2.0 * chosen_m)} |"
        )
    return "\n".join(lines)


def note(
    populations: Sequence[Population],
    sweeps: Mapping[str, Mapping[float, EvalReport]],
    spacings: Mapping[str, PickSpacing],
    decision: Decision,
    config: EvalConfig,
) -> str:
    """The finding, as it is recorded in ``docs/results.md``."""
    chosen = decision.chosen_m
    lines = [
        "The tolerance a predicted pick has to land inside to count as finding an "
        "expert pick, measured rather than inherited (GE-0029).",
        "",
        f"**Chosen: +/- {chosen:g} m.** {decision.reason[0].upper()}{decision.reason[1:]}.",
        "",
        "Matching is one-to-one and globally nearest-first, so no prediction is ever "
        "credited twice and the counts below are sound at every tolerance. What a wide "
        "tolerance costs is *attribution*: when several expert picks sit inside it, which "
        "one a prediction is paired to is decided by centimetres of depth, and the "
        "orientation and class figures are then computed against whichever neighbour won. "
        "That is why the orientation shares are swept alongside the counts.",
        "",
        "**How close together the picks sit.** The population the tolerance has to be "
        "chosen against: a tolerance wider than the gaps between the picks being matched "
        "is ambiguous, not lenient. The last column counts pairs that both fall inside one "
        "prediction's window at the chosen tolerance, which is the ambiguous case itself.",
        "",
        spacing_table(spacings, chosen_m=chosen),
        "",
        "**The sweep.** Every tolerance in `configs/eval.yaml` "
        f"({', '.join(f'{t:g}' for t in config.depth_tolerances_m)} m), scored through "
        "`dipnet.eval`. Orientation figures are measured at the matching of that row, so "
        "each row is what the headline would have said at that tolerance.",
    ]
    for population in populations:
        lines += [
            "",
            f"_{population.name}_ - {population.note}",
            "",
            sweep_table(population, sweeps[population.name]),
        ]

    lines += [
        "",
        "**What survives the tightening.** Recall at each tolerance as a share of recall "
        f"at the inherited {REFERENCE_TOLERANCE_M:g} m headline. A tolerance has to keep "
        f"{1.0 - RECALL_MARGIN:.0%} of it on every population; on the real fixture it also has "
        f"to sit at or above the {REGISTRATION_UNCERTAINTY_M:g} m depth registration "
        "uncertainty GE-0010 measured, because below that a rejected pair says more about "
        "the alignment of the log to the image than about the prediction.",
        "",
        "| tolerance (m) | " + " | ".join(p.name for p in populations) + " | verdict |",
        "|" + "---|" * (len(populations) + 2),
    ]
    for tolerance in config.depth_tolerances_m:
        verdicts = {v.population: v for v in decision.at(tolerance)}
        cells = " | ".join(
            f"{_format(verdicts[p.name].kept, 2)}" + ("" if verdicts[p.name].survives else " x")
            for p in populations
        )
        floored = any(v.below_registration for v in verdicts.values())
        if all(v.survives for v in verdicts.values()):
            verdict = "below registration floor" if floored else "survives"
        else:
            verdict = "recall lost"
        mark = " **<- chosen**" if tolerance == chosen else ""
        lines.append(f"| {tolerance:g} | {cells} | {verdict}{mark} |")

    lines += [
        "",
        "Produced by `experiments/03_depth_tolerance.py`. The chosen value is carried in "
        "`configs/eval.yaml` as `headline_tolerance_m`; this script measures it and does "
        "not write it, so the measurement can be re-run against the config it produced.",
    ]
    return "\n".join(lines)


def as_json(
    sweeps: Mapping[str, Mapping[float, EvalReport]],
    spacings: Mapping[str, PickSpacing],
    decision: Decision,
) -> dict[str, object]:
    """The same numbers, for anything that would rather not parse markdown."""
    return {
        "chosen_headline_tolerance_m": decision.chosen_m,
        "reason": decision.reason,
        "registration_uncertainty_m": REGISTRATION_UNCERTAINTY_M,
        "reference_tolerance_m": REFERENCE_TOLERANCE_M,
        "recall_margin": RECALL_MARGIN,
        "spacing": {
            name: {
                "n_pairs": spacing.n_pairs,
                "median_m": spacing.median_m,
                "smallest_m": spacing.smallest_m,
                "largest_m": spacing.largest_m,
                "closer_than_reference": spacing.count_below(REFERENCE_TOLERANCE_M),
            }
            for name, spacing in spacings.items()
        },
        "sweep": {
            name: {
                f"{tolerance:g}": {
                    "precision": report.headline.precision,
                    "recall": report.headline.recall,
                    "f1": report.headline.f1,
                    "matched": report.headline.n_matched,
                    "expert": report.headline.n_expert,
                    "orientation_median_deg": report.orientation.median_deg,
                    "orientation_p90_deg": report.orientation.p90_deg,
                    **{
                        f"orientation_within_{angle:g}deg": share
                        for angle, share in report.orientation.within_deg.items()
                    },
                }
                for tolerance, report in sorted(scores.items())
            }
            for name, scores in sweeps.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SYNTHETIC_SEED)
    parser.add_argument(
        "--strips",
        type=int,
        nargs="+",
        default=list(SYNTHETIC_STRIPS),
        help="synthetic batch sizes to measure, one population each",
    )
    parser.add_argument("--json", type=Path, default=None, help="write the metrics here")
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="print the finding without writing it into docs/results.md",
    )
    args = parser.parse_args(argv)

    config = EvalConfig.from_yaml()
    if REFERENCE_TOLERANCE_M not in config.depth_tolerances_m:
        raise ValueError(
            f"configs/eval.yaml must still report the inherited {REFERENCE_TOLERANCE_M:g} m "
            f"tolerance, because the tightening is measured against it; "
            f"got {config.depth_tolerances_m}"
        )
    baseline = BaselineConfig.from_yaml()

    populations = [
        fixture_population(config=baseline),
        *(
            synthetic_population(seed=args.seed, strips=strips, config=baseline)
            for strips in args.strips
        ),
    ]
    for population in populations:
        log.info(
            "%s: %d predicted, %d expert pick(s)",
            population.name,
            len(population.predicted),
            len(population.expert),
        )

    sweeps = {population.name: sweep(population, config) for population in populations}
    spacings = {population.name: pick_spacing(population.expert) for population in populations}
    decision = choose(sweeps, populations)

    body = note(populations, sweeps, spacings, decision, config)
    print(f"\n### {RUN_NAME}\n\n{body}\n")
    log.info(
        "chosen headline tolerance: %g m (configs/eval.yaml currently says %g m)",
        decision.chosen_m,
        config.headline_tolerance_m,
    )

    if args.json is not None:
        args.json.write_text(
            json.dumps(as_json(sweeps, spacings, decision), indent=2) + "\n", encoding="utf-8"
        )
        print(f"metrics written to {args.json}")
    if not args.no_record:
        print(f"recorded in {record_note(RUN_NAME, body)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
