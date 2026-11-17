"""The nightly gate's own logic: thresholds in, pass or fail out.

The scores themselves are `dipnet.eval`'s business and are tested there. What
is tested here is the part that decides whether a night fails - because a gate
that passes silently is worse than no gate at all.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import yaml
from dipnet.baseline import BaselineConfig, run_baseline
from dipnet.eval import (
    BOREHOLE_FRAME,
    EvalConfig,
    EvalReport,
    evaluate,
    to_borehole_frame,
)
from dipnet.geometry import orientation_error_deg
from dipnet.io.fixtures import load_image_fixture, load_survey_fixture, load_window_picks
from nightly_eval import (
    FIXTURE_WELL,
    RUN_FIXTURE,
    RUN_SYNTHETIC,
    THRESHOLDS_PATH,
    Check,
    _measured,
    check_run,
    load_thresholds,
    run_fixture,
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
    within_deg: Mapping[float, float] = field(
        default_factory=lambda: {5.0: 0.3, 10.0: 0.5, 20.0: 0.6}
    )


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


LARGE_ROTATION_DEG = 30.0
"""A rotation this big cannot be dismissed as a detail of convention."""


@pytest.fixture(scope="module")
def fixture_report() -> EvalReport:
    """The gate's real fixture run, as it is actually scored."""
    return run_fixture(config=BaselineConfig.from_yaml())


@pytest.fixture(scope="module")
def unrotated_report() -> EvalReport:
    """The same predictions against the PUBLISHED attitudes: the old bug."""
    picks = run_baseline(load_image_fixture(), BaselineConfig.from_yaml(), well=FIXTURE_WELL).picks
    return evaluate(
        list(picks),
        list(load_window_picks()),
        config=EvalConfig.from_yaml(),
        name="unrotated-control",
    )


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
            check_run(report, limits)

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
            check_run(report, {"min_fl": 0.5})

    def test_unknown_bound_is_an_error(self, report: FakeReport) -> None:
        with pytest.raises(ValueError, match="not a known threshold"):
            check_run(report, {"exactly_f1": 0.5})

    def test_reads_the_metrics_off_the_report(self, report: FakeReport) -> None:
        checks = check_run(report, {"min_f1": 0.5, "max_orientation_median_deg": 10.0})
        assert {c.metric: c.measured for c in checks} == {
            "f1": 0.8,
            "orientation_median_deg": 12.0,
        }
        assert [c.passed for c in checks] == [True, False]

    def test_summary_carries_every_check_and_every_run(self, report: FakeReport) -> None:
        checks = check_run(report, {"min_f1": 0.5})
        text = summary([report], checks)
        assert "Nightly eval gate" in text
        assert "| fake-run | f1 | >= 0.5 | 0.800 | pass |" in text
        assert "### fake-run" in text


class TestMeasuredMetrics:
    """What a threshold is allowed to name."""

    def test_the_orientation_shares_are_gateable(self, report: FakeReport) -> None:
        measured = _measured(report)
        assert measured["orientation_within_5deg"] == pytest.approx(0.3)
        assert measured["orientation_within_10deg"] == pytest.approx(0.5)
        assert measured["orientation_within_20deg"] == pytest.approx(0.6)

    def test_a_share_can_carry_a_floor(self, report: FakeReport) -> None:
        (passing,) = check_run(report, {"min_orientation_within_10deg": 0.4})
        (failing,) = check_run(report, {"min_orientation_within_10deg": 0.6})
        assert passing.passed
        assert not failing.passed

    def test_a_share_that_was_not_measured_cannot_pass(self, report: FakeReport) -> None:
        """NaN is "unmeasured", which must never satisfy a floor of zero."""
        unmeasured = FakeReport(
            orientation=FakeOrientation(
                median_deg=math.nan, p90_deg=math.nan, within_deg={10.0: math.nan}
            )
        )
        (checked,) = check_run(unmeasured, {"min_orientation_within_10deg": 0.0})
        assert not checked.passed

    def test_the_committed_gate_does_not_bound_the_unstable_median(self) -> None:
        """GE-0028: the median is reported, never gated.

        It sits in the empty gap of a bimodal distribution, so it moves without
        the pipeline changing. A bound on it is a flaky gate.
        """
        for run, limits in load_thresholds().items():
            assert "max_orientation_median_deg" not in limits, run
            assert "min_orientation_median_deg" not in limits, run

    def test_the_synthetic_run_gates_on_a_share(self) -> None:
        limits = load_thresholds()[RUN_SYNTHETIC]
        assert any(key.startswith("min_orientation_within_") for key in limits)


class TestFixtureFrame:
    """GE-0028: the fixture run's two sides have to be in the same frame.

    This is the bug the ticket was written for. The baseline measures the
    unrolled image and the published picks are geological attitudes, and over
    this window the rotation between them moves a pick's normal by a median of
    75 degrees - so the unrotated comparison was not a loose measurement, it
    was not a measurement.
    """

    def test_the_run_declares_the_borehole_frame(self, fixture_report: EvalReport) -> None:
        assert fixture_report.frame == BOREHOLE_FRAME

    def test_the_expert_picks_are_rotated_before_scoring(self) -> None:
        """The picks the run scores against are not the published ones."""
        published = list(load_window_picks())
        rotated = to_borehole_frame(published, load_survey_fixture())
        moves = [
            orientation_error_deg(a.as_plane(), b.as_plane())
            for a, b in zip(published, rotated, strict=True)
        ]
        assert float(np.median(moves)) > LARGE_ROTATION_DEG

    def test_rotating_changes_the_orientation_figure(
        self, fixture_report: EvalReport, unrotated_report: EvalReport
    ) -> None:
        """A regression guard on the fix itself.

        Scoring against the published attitudes gives a different orientation
        error. If these two ever agree, the rotation has stopped happening.
        """
        assert fixture_report.orientation.median_deg != pytest.approx(
            unrotated_report.orientation.median_deg
        )

    def test_the_depths_are_untouched_by_the_rotation(
        self, fixture_report: EvalReport, unrotated_report: EvalReport
    ) -> None:
        """Only orientation rotates, so detection must be unaffected."""
        assert fixture_report.headline.f1 == pytest.approx(unrotated_report.headline.f1)
        assert fixture_report.headline.n_expert == unrotated_report.headline.n_expert

    def test_the_rotated_run_is_the_honest_one(
        self, fixture_report: EvalReport, unrotated_report: EvalReport
    ) -> None:
        """The fix makes the number worse, which is the whole point.

        The baseline has no orientation skill on real FMI. Compared across
        frames it scored near an isotropic null (60 degrees) and looked merely
        weak; compared properly it is plainly worse than that.
        """
        assert fixture_report.orientation.median_deg > unrotated_report.orientation.median_deg
        assert fixture_report.orientation.within_deg[10.0] == pytest.approx(0.0)
