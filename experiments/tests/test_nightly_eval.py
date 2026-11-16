"""The nightly gate's own logic: thresholds in, pass or fail out.

The scores themselves are `dipnet.eval`'s business and are tested there. What
is tested here is the part that decides whether a night fails - because a gate
that passes silently is worse than no gate at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from nightly_eval import (
    RUN_FIXTURE,
    RUN_SYNTHETIC,
    THRESHOLDS_PATH,
    Check,
    check_run,
    load_thresholds,
    summary,
)


@dataclass(frozen=True)
class FakeScore:
    f1: float
    precision: float
    recall: float
    n_matched: int
    n_expert: int


@dataclass(frozen=True)
class FakeOrientation:
    median_deg: float
    p90_deg: float


@dataclass(frozen=True)
class FakeReport:
    """Just the surface the gate reads off an `EvalReport`."""

    name: str = "fake-run"
    headline: FakeScore = FakeScore(f1=0.8, precision=0.7, recall=0.9, n_matched=9, n_expert=10)
    orientation: FakeOrientation = FakeOrientation(median_deg=12.0, p90_deg=40.0)

    def as_markdown(self) -> str:
        return f"### {self.name}"


@pytest.fixture
def report() -> FakeReport:
    return FakeReport()


def check(bound: str, limit: float, measured: float) -> Check:
    return Check(run="a-run", metric="f1", bound=bound, limit=limit, measured=measured)


def write_thresholds(directory: Path, text: str) -> Path:
    path = directory / "nightly.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestCheck:
    def test_floor_passes_at_the_limit(self) -> None:
        assert check("min", 0.5, 0.5).passed

    def test_floor_fails_below(self) -> None:
        assert not check("min", 0.5, 0.499).passed

    def test_ceiling_passes_at_the_limit(self) -> None:
        assert check("max", 60.0, 60.0).passed

    def test_ceiling_fails_above(self) -> None:
        assert not check("max", 60.0, 60.1).passed

    def test_nan_fails_either_bound(self) -> None:
        # A metric that could not be measured must not slip through a floor of
        # zero or a ceiling of infinity: "not measurable" is not "fine".
        assert not check("min", 0.0, math.nan).passed
        assert not check("max", 1e9, math.nan).passed

    def test_row_marks_a_breach(self) -> None:
        assert "FAIL" in check("min", 0.9, 0.1).as_row()
        assert "FAIL" not in check("min", 0.1, 0.9).as_row()


class TestThresholdFile:
    def test_the_committed_file_covers_both_runs(self) -> None:
        runs = load_thresholds()
        assert set(runs) == {RUN_SYNTHETIC, RUN_FIXTURE}
        assert all(limits for limits in runs.values()), "a run with no thresholds gates nothing"

    def test_every_committed_threshold_is_a_metric_the_gate_measures(
        self, report: FakeReport
    ) -> None:
        # The typo a nightly gate dies of is `min_fl` for `min_f1`, at 03:00,
        # unnoticed. check_run rejects it, so running the committed file
        # through it here fails in CI instead.
        for limits in load_thresholds().values():
            check_run(report, limits)  # type: ignore[arg-type]

    def test_the_file_is_valid_yaml_with_numeric_limits(self) -> None:
        raw = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8"))
        for limits in raw["runs"].values():
            assert all(isinstance(value, (int, float)) for value in limits.values())

    def test_rejects_a_file_with_no_runs_key(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="runs"):
            load_thresholds(write_thresholds(tmp_path, "thresholds: {}\n"))

    def test_rejects_a_run_that_is_not_a_mapping(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="must be a mapping"):
            load_thresholds(write_thresholds(tmp_path, "runs:\n  a-run: 0.5\n"))


class TestCheckRun:
    def test_unknown_metric_is_an_error(self, report: FakeReport) -> None:
        with pytest.raises(ValueError, match="not a known threshold"):
            check_run(report, {"min_fl": 0.5})  # type: ignore[arg-type]

    def test_unknown_bound_is_an_error(self, report: FakeReport) -> None:
        with pytest.raises(ValueError, match="not a known threshold"):
            check_run(report, {"exactly_f1": 0.5})  # type: ignore[arg-type]

    def test_reads_the_metrics_off_the_report(self, report: FakeReport) -> None:
        checks = check_run(  # type: ignore[arg-type]
            report, {"min_f1": 0.5, "max_orientation_median_deg": 10.0}
        )
        assert {c.metric: c.measured for c in checks} == {
            "f1": 0.8,
            "orientation_median_deg": 12.0,
        }
        assert [c.passed for c in checks] == [True, False]

    def test_summary_carries_every_check_and_every_run(self, report: FakeReport) -> None:
        checks = check_run(report, {"min_f1": 0.5})  # type: ignore[arg-type]
        text = summary([report], checks)  # type: ignore[arg-type]
        assert "Nightly eval gate" in text
        assert "| fake-run | f1 | >= 0.5 | 0.800 | pass |" in text
        assert "### fake-run" in text
