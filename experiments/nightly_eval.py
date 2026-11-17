"""Nightly regression gate: score the pipeline on committed fixtures (GE-0027).

Run by `.github/workflows/nightly-eval.yml` every night, and by hand with:

    uv run python experiments/nightly_eval.py

Two runs, both reproducible from a config and a seed, and both scored through
`dipnet.eval` with `configs/eval.yaml` so they are comparable with every other
number in `docs/results.md`:

* ``nightly-hough-synthetic`` - the Hough baseline over a fixed batch of
  synthetic strips, where the truth is exact.
* ``nightly-hough-fixture`` - the same baseline over the committed five metres
  of real 16A FMI (`modules/dipnet/tests/fixtures/16a_image_window.npz`),
  scored against the published expert picks inside that window.

CI must never need the real datasets (MVP.md section 9), so the real-data side
runs on the committed window rather than the full well. That makes this a
*regression gate*, not a result: it answers "did anything get worse?" and
nothing else. The headline numbers stay in `docs/results.md`, written by the
numbered experiments.

Thresholds live in `configs/nightly.yaml`; each is a floor (``min_*``) or a
ceiling (``max_*``) on a metric this script measures. Exits 1 if any is
breached, so the nightly workflow fails loudly instead of drifting quietly.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import yaml
from dipnet.baseline import BaselineConfig, run_baseline
from dipnet.eval import (
    BOREHOLE_FRAME,
    EvalConfig,
    EvalReport,
    evaluate,
    to_borehole_frame,
)
from dipnet.io.fixtures import (
    IMAGE_WINDOW_M,
    load_image_fixture,
    load_survey_fixture,
    load_window_picks,
)
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root
from dipnet.synth import SynthConfig, SyntheticStrip, generate

log = logging.getLogger("nightly-eval")

THRESHOLDS_PATH: Final = repo_root() / "configs" / "nightly.yaml"
RUN_SYNTHETIC: Final = "nightly-hough-synthetic"
RUN_FIXTURE: Final = "nightly-hough-fixture"
SYNTHETIC_STRIPS: Final = 6
SYNTHETIC_SEED: Final = 0
STRIP_GAP_M: Final = 100.0
"""Depth gap between stacked synthetic strips: wider than any tolerance."""

FIXTURE_WELL: Final = "16A(78)-32"
"""The well the fixture picks are keyed by.

The DLIS header spells the same well ``Forge 16A(78)-32``, and matching refuses
to pair picks whose well names differ, so the pick log's spelling wins here
(the same choice the fixture tests make).
"""


class GateScore(Protocol):
    """The detection numbers a threshold may name."""

    @property
    def f1(self) -> float: ...
    @property
    def precision(self) -> float: ...
    @property
    def recall(self) -> float: ...
    @property
    def n_matched(self) -> int: ...
    @property
    def n_expert(self) -> int: ...


class GateOrientation(Protocol):
    """The orientation numbers a threshold may name."""

    @property
    def median_deg(self) -> float: ...
    @property
    def p90_deg(self) -> float: ...
    @property
    def within_deg(self) -> Mapping[float, float]: ...


class GateReport(Protocol):
    """Everything the gate reads off a run, and nothing else.

    Stated as a protocol rather than as `EvalReport` because this is the gate's
    actual dependency: four pieces of surface. Writing it down means a test can
    hand the gate a small stand-in honestly instead of silencing the type
    checker, and it keeps the gate from quietly growing a dependency on the
    whole report.
    """

    @property
    def name(self) -> str: ...
    @property
    def headline(self) -> GateScore: ...
    @property
    def orientation(self) -> GateOrientation: ...

    def as_markdown(self) -> str: ...


@dataclass(frozen=True, slots=True)
class Check:
    """One threshold, and what the run actually measured."""

    run: str
    metric: str
    bound: str
    limit: float
    measured: float

    @property
    def passed(self) -> bool:
        if self.measured != self.measured:  # NaN: not measurable, not a pass
            return False
        return self.measured >= self.limit if self.bound == "min" else self.measured <= self.limit

    def as_row(self) -> str:
        mark = "pass" if self.passed else "**FAIL**"
        comparison = ">=" if self.bound == "min" else "<="
        return (
            f"| {self.run} | {self.metric} | {comparison} {self.limit:g} "
            f"| {self.measured:.3f} | {mark} |"
        )


def truth_picks(strip: SyntheticStrip, well: str) -> list[Pick]:
    """The generator's ground-truth planes as picks, so eval can consume them."""
    return [
        Pick(
            well=well,
            md_m=plane.z0_m,
            dip_deg=plane.dip_deg,
            azimuth_deg=plane.azimuth_deg,
            label=label,
            feature_type=label,
        )
        for plane, label in zip(strip.planes, strip.labels, strict=True)
    ]


def _shifted(pick: Pick, base: float) -> Pick:
    return Pick(
        well=pick.well,
        md_m=pick.md_m + base,
        dip_deg=pick.dip_deg,
        azimuth_deg=pick.azimuth_deg,
        label=pick.label,
        feature_type=pick.feature_type,
        confidence=pick.confidence,
    )


def run_synthetic(*, seed: int, strips: int, config: BaselineConfig) -> EvalReport:
    """The baseline over a fixed batch of synthetic strips, stacked into one run."""
    synth_config = SynthConfig.from_yaml()
    well = "synthetic"
    predicted: list[Pick] = []
    expected: list[Pick] = []
    offset = 0.0
    for index in range(strips):
        strip = generate(synth_config, seed=seed + index)
        result = run_baseline(strip.image, config, well=well)
        low, high = strip.image.md_range_m
        base = offset - low
        predicted += [_shifted(pick, base) for pick in result.picks]
        expected += [_shifted(pick, base) for pick in truth_picks(strip, well)]
        offset += (high - low) + STRIP_GAP_M
    # The generator draws its planes onto the image directly, so its truth is
    # already in the borehole frame and needs no rotation.
    return evaluate(
        predicted,
        expected,
        config=EvalConfig.from_yaml(),
        name=RUN_SYNTHETIC,
        frame=BOREHOLE_FRAME,
    )


def run_fixture(*, config: BaselineConfig) -> EvalReport:
    """The baseline over the committed real 16A window and its published picks.

    The published picks are geological attitudes and the baseline reads the
    image, so the picks are rotated into the borehole frame before anything is
    compared. Skipping that step was GE-0028: over this window the rotation
    moves each pick's normal by a median of 75 degrees, so the orientation
    figure it produced was not an error measurement at all.
    """
    image = load_image_fixture()
    survey = load_survey_fixture()
    expert = to_borehole_frame(load_window_picks(), survey)
    result = run_baseline(image, config, well=FIXTURE_WELL)
    low, high = IMAGE_WINDOW_M
    log.info(
        "fixture window %.1f-%.1f m: %d expert pick(s) rotated to the borehole frame, %d predicted",
        low,
        high,
        len(expert),
        len(result.picks),
    )
    return evaluate(
        list(result.picks),
        expert,
        config=EvalConfig.from_yaml(),
        name=RUN_FIXTURE,
        frame=BOREHOLE_FRAME,
    )


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, dict[str, float]]:
    """The gate's floors and ceilings, keyed by run name."""
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "runs" not in raw:
        raise ValueError(f"{path}: expected a mapping with a `runs` key")
    runs: dict[str, dict[str, float]] = {}
    for name, limits in raw["runs"].items():
        if not isinstance(limits, dict):
            raise ValueError(f"{path}: runs.{name} must be a mapping of threshold -> number")
        runs[str(name)] = {str(key): float(value) for key, value in limits.items()}
    return runs


def _measured(report: GateReport) -> dict[str, float]:
    """The metrics a threshold may be written against."""
    score = report.headline
    measured: dict[str, float] = {
        "f1": score.f1,
        "precision": score.precision,
        "recall": score.recall,
        "orientation_median_deg": report.orientation.median_deg,
        "orientation_p90_deg": report.orientation.p90_deg,
        "matched": float(score.n_matched),
        "expert": float(score.n_expert),
    }
    # The share within each configured angle, as `orientation_within_<n>deg`.
    # These are the orientation metrics worth gating on: the median moves with
    # which side of a bimodal gap it lands on rather than with quality
    # (GE-0028), so it is reported above but should not carry a bound.
    for tolerance, share in report.orientation.within_deg.items():
        measured[f"orientation_within_{tolerance:g}deg"] = share
    return measured


def check_run(report: GateReport, limits: dict[str, float]) -> list[Check]:
    """Compare one run against its thresholds. Unknown metric names are an error."""
    measured = _measured(report)
    checks: list[Check] = []
    for key, limit in limits.items():
        bound, _, metric = key.partition("_")
        if bound not in {"min", "max"} or metric not in measured:
            raise ValueError(
                f"configs/nightly.yaml: runs.{report.name}.{key} is not a known threshold; "
                f"use min_<metric> or max_<metric> with metric in {sorted(measured)}"
            )
        checks.append(
            Check(
                run=report.name,
                metric=metric,
                bound=bound,
                limit=limit,
                measured=measured[metric],
            )
        )
    return sorted(checks, key=lambda check: check.metric)


def summary(reports: Sequence[GateReport], checks: Sequence[Check]) -> str:
    """A markdown report for the workflow's job summary."""
    lines = [
        "## Nightly eval gate",
        "",
        "Regression gate on the committed CI fixtures, not a reported result.",
        "Thresholds: `configs/nightly.yaml`. Scoring: `dipnet.eval` with `configs/eval.yaml`.",
        "",
        "| run | metric | threshold | measured | |",
        "|---|---|---|---|---|",
        *(check.as_row() for check in checks),
        "",
    ]
    for report in reports:
        lines += [report.as_markdown(), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SYNTHETIC_SEED)
    parser.add_argument("--strips", type=int, default=SYNTHETIC_STRIPS)
    parser.add_argument(
        "--thresholds", type=Path, default=THRESHOLDS_PATH, help="gate file to check against"
    )
    parser.add_argument("--json", type=Path, default=None, help="write the metrics here")
    parser.add_argument("--summary", type=Path, default=None, help="write the markdown report here")
    args = parser.parse_args(argv)

    config = BaselineConfig.from_yaml()
    thresholds = load_thresholds(args.thresholds)
    reports = [
        run_synthetic(seed=args.seed, strips=args.strips, config=config),
        run_fixture(config=config),
    ]
    by_name = {report.name: report for report in reports}

    missing = sorted(set(thresholds) - set(by_name))
    if missing:
        raise ValueError(f"{args.thresholds} names runs this script does not produce: {missing}")

    checks: list[Check] = []
    for report in reports:
        if report.name not in thresholds:
            log.warning("%s has no thresholds in configs/nightly.yaml", report.name)
            continue
        checks += check_run(report, thresholds[report.name])

    text = summary(reports, checks)
    print(f"\n{text}")
    if args.summary is not None:
        args.summary.write_text(text, encoding="utf-8")
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    "runs": {name: _measured(report) for name, report in by_name.items()},
                    "checks": [
                        {
                            "run": check.run,
                            "metric": check.metric,
                            "bound": check.bound,
                            "limit": check.limit,
                            "measured": check.measured,
                            "passed": check.passed,
                        }
                        for check in checks
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    failed = [check for check in checks if not check.passed]
    for check in failed:
        log.error(
            "gate breached: %s %s is %.3f, threshold %s %g",
            check.run,
            check.metric,
            check.measured,
            check.bound,
            check.limit,
        )
    if not checks:
        log.error("no thresholds were checked; configs/nightly.yaml is empty or mismatched")
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
