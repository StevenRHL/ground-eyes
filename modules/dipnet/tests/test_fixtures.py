"""The committed real-data fixtures, and what CI can do with them (GE-0011).

Everything here runs in CI with no downloads. That is the point: until this
file existed, every test that touched real FORGE pixels was skipped unless the
full 6.34 GB archive happened to be on the machine, so the loaders, the
baseline and the alignment scoring were only ever exercised on data this
repository generated itself.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from dipnet.baseline import BaselineConfig, run_baseline
from dipnet.eval import EvalConfig, evaluate
from dipnet.eval.alignment import AlignmentConfig, align_picks, apparent_plane, normalised_ranks
from dipnet.io.fixtures import (
    IMAGE_FIXTURE,
    IMAGE_WINDOW_M,
    WINDOW_PICKS_FIXTURE,
    _save_workbook,
    load_image_fixture,
    load_survey_fixture,
    load_window_picks,
)
from openpyxl import Workbook, load_workbook

MAX_FIXTURE_BYTES = 4_000_000
"""MVP.md section 9: a few MB at most, so a clone stays small."""

MIN_WINDOW_PICKS = 10
MIN_DEVIATION_DEG = 60.0  # the window sits in the deviated section on purpose
EXPECTED_COLUMNS = 360
FMI_SPACING_M = 0.1 * 0.0254
MIN_COVERAGE, MAX_COVERAGE = 0.3, 0.8  # four pads on an 8.75 in hole
ACCUMULATOR_DIMENSIONS = 3  # depth, dip, azimuth
MAX_DIP_DEG = 90.0
MIN_HOLE_D_M, MAX_HOLE_D_M = 0.2, 0.3


class TestTheFixturesThemselves:
    def test_the_image_fixture_is_small_enough_to_commit(self) -> None:
        assert IMAGE_FIXTURE.stat().st_size < MAX_FIXTURE_BYTES

    def test_the_image_covers_the_window_it_claims(self) -> None:
        image = load_image_fixture()
        start, stop = IMAGE_WINDOW_M
        low, high = image.md_range_m
        assert start <= low < high < stop
        assert image.image.shape[1] == EXPECTED_COLUMNS

    def test_the_image_keeps_its_pad_gaps(self) -> None:
        # Four pads on an 8.75 in hole cover about half the wall. A fixture
        # with no gaps would have had them filled somewhere, which is exactly
        # what the reader forbids.
        image = load_image_fixture()
        assert MIN_COVERAGE < image.coverage < MAX_COVERAGE
        assert np.isnan(image.image[~image.pad_mask]).all()

    def test_the_image_carries_the_hole_size(self) -> None:
        # Needed to turn a dip into a sinusoid amplitude, and it lives in a
        # different channel from the image, so the fixture has to carry it.
        diameter = load_image_fixture().hole_diameter_m
        assert diameter is not None
        assert MIN_HOLE_D_M < diameter < MAX_HOLE_D_M

    def test_the_depth_axis_is_sampled_at_the_fmi_rate(self) -> None:
        assert load_image_fixture().sample_spacing_m == pytest.approx(FMI_SPACING_M, rel=0.1)

    def test_the_survey_says_the_hole_is_deviated_here(self) -> None:
        survey = load_survey_fixture()
        assert float(survey.deviation_deg.min()) > MIN_DEVIATION_DEG

    def test_every_committed_pick_falls_inside_the_window(self) -> None:
        start, stop = IMAGE_WINDOW_M
        picks = load_window_picks()
        assert len(picks.picks) >= MIN_WINDOW_PICKS
        assert all(start <= pick.md_m < stop for pick in picks)

    def test_the_picks_load_through_the_published_format(self) -> None:
        # Read with the real 16A loader, so the fixture exercises the
        # spreadsheet path rather than something this repo invented.
        picks = load_window_picks()
        assert picks.source_path == WINDOW_PICKS_FIXTURE
        assert {pick.feature_type for pick in picks} <= {
            "conductive_fracture",
            "resistive_fracture",
            "induced_fracture",
        }


class TestTheSpreadsheetWriterIsReproducible:
    """GE-0011 promises a regeneration script, which is only worth having if
    re-running it on unchanged data leaves the tree clean.
    """

    @staticmethod
    def _build(target: Path) -> bytes:
        workbook = Workbook()
        sheet = workbook.create_sheet("Sheet1", 0)
        sheet.append(["MD", "Dip", "Azimuth"])
        sheet.append([10580.5, 62.0, 118.0])
        _save_workbook(workbook, target)
        return target.read_bytes()

    def test_saving_the_same_rows_twice_gives_the_same_bytes(self, tmp_path: Path) -> None:
        # A plain Workbook.save stamps the clock into the zip entries and into
        # docProps/core.xml, so this failed before _save_workbook existed.
        first = self._build(tmp_path / "first.xlsx")
        second = self._build(tmp_path / "second.xlsx")
        assert first == second

    def test_the_saved_workbook_is_still_readable(self, tmp_path: Path) -> None:
        target = tmp_path / "readable.xlsx"
        self._build(target)
        workbook = load_workbook(target, read_only=True, data_only=True)
        try:
            rows = [
                list(row) for row in workbook[workbook.sheetnames[0]].iter_rows(values_only=True)
            ]
        finally:
            workbook.close()
        assert rows == [["MD", "Dip", "Azimuth"], [10580.5, 62.0, 118.0]]


class TestWhatCiCanNowRun:
    def test_the_hough_baseline_runs_on_real_pixels(self) -> None:
        result = run_baseline(load_image_fixture(), BaselineConfig.from_yaml(), well="16A(78)-32")
        assert result.accumulator.ndim == ACCUMULATOR_DIMENSIONS
        assert np.isfinite(result.accumulator).all()
        assert all(0.0 <= pick.dip_deg < MAX_DIP_DEG for pick in result.picks)

    def test_the_baseline_can_be_scored_against_the_real_picks(self) -> None:
        """Not a quality bar - the published numbers come from `experiments/`.

        This asserts only that the whole chain runs end to end on real data,
        which is the thing that used to be untested in CI.
        """
        image = load_image_fixture()
        predicted = list(run_baseline(image, BaselineConfig.from_yaml(), well="16A(78)-32").picks)
        report = evaluate(
            predicted, list(load_window_picks()), config=EvalConfig.from_yaml(), name="fixture"
        )
        headline = report.config.headline_tolerance_m
        assert headline is not None
        assert 0.0 <= report.by_tolerance[headline].f1 <= 1.0

    def test_ranking_a_real_window_leaves_the_gaps_absent(self) -> None:
        image = load_image_fixture()
        ranks = normalised_ranks(image.image)
        assert np.isnan(ranks[~image.pad_mask]).all()
        assert np.isfinite(ranks[image.pad_mask]).all()

    def test_a_real_pick_rotates_into_the_borehole_frame(self) -> None:
        # At 68 degrees of deviation the apparent attitude differs from the
        # published one; if this comes back identical, the survey was ignored.
        picks = list(load_window_picks())
        survey = load_survey_fixture()
        differences = [
            abs(apparent_plane(pick, survey)[0].dip_deg - pick.dip_deg) for pick in picks
        ]
        assert max(differences) > 1.0

    def test_alignment_scoring_runs_on_the_window(self) -> None:
        image = load_image_fixture()
        # The window is five metres, so the shift scan has to be narrower than
        # the one used over the whole well.
        config = dataclasses.replace(
            AlignmentConfig.from_yaml(), half_window_m=0.5, shift_limit_m=0.1
        )
        report = align_picks(image, load_window_picks(), load_survey_fixture(), config)
        assert report.n_picks >= 1
        assert np.isfinite(report.mean_contrast).any()
