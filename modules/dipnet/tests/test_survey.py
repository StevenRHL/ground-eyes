"""Tests for the borehole survey loader (GE-0010).

The arithmetic is tested on constructed surveys; the DLIS path is exercised
against the real processed 16A image when it has been unpacked, and skipped
otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest
from dipnet.io.dlis import DlisError
from dipnet.io.forge import processed_image_path
from dipnet.io.survey import Survey, read_survey

MAX_16A_DEVIATION_DEG = 69.5
MIN_16A_DEVIATION_DEG = 60.0  # the deviated section the picks sit in
HOLE_D_MIN_M, HOLE_D_MAX_M = 0.2, 0.3


def make_survey(**overrides: object) -> Survey:
    """A two-point survey, so a test can change one thing about it."""
    fields: dict[str, object] = {
        "depth_m": np.array([1000.0, 2000.0]),
        "deviation_deg": np.array([0.0, 60.0]),
        "azimuth_deg": np.array([100.0, 100.0]),
        "hole_diameter_m": np.array([0.2159, 0.2159]),
    }
    fields.update(overrides)
    return Survey(**fields)  # type: ignore[arg-type]


class TestSurveyInvariants:
    def test_depth_must_increase_downward(self) -> None:
        with pytest.raises(DlisError, match="increase downward"):
            make_survey(depth_m=np.array([2000.0, 1000.0]))

    def test_a_curve_of_the_wrong_length_is_rejected(self) -> None:
        with pytest.raises(DlisError, match="deviation_deg"):
            make_survey(deviation_deg=np.array([0.0, 30.0, 60.0]))

    def test_one_sample_is_not_a_survey(self) -> None:
        with pytest.raises(DlisError, match="at least"):
            make_survey(
                depth_m=np.array([1000.0]),
                deviation_deg=np.array([0.0]),
                azimuth_deg=np.array([0.0]),
                hole_diameter_m=np.array([0.2]),
            )


class TestInterpolation:
    def test_it_interpolates_between_stations(self) -> None:
        point = make_survey().at(1500.0)
        assert point.deviation_deg == pytest.approx(30.0)
        assert point.hole_diameter_m == pytest.approx(0.2159)

    def test_azimuth_interpolates_the_short_way_round(self) -> None:
        """359 and 1 degrees average to 0, not to 180.

        Interpolating the numbers instead would swing the hole azimuth half a
        turn every time a survey crosses north, and every pick rotated with it
        would come out facing backwards.
        """
        survey = make_survey(azimuth_deg=np.array([359.0, 1.0]))
        assert survey.at(1500.0).azimuth_deg == pytest.approx(0.0, abs=1e-9)

    def test_outside_the_logged_interval_the_nearest_station_is_held(self) -> None:
        survey = make_survey()
        assert survey.at(500.0).deviation_deg == pytest.approx(0.0)
        assert survey.at(5000.0).deviation_deg == pytest.approx(60.0)

    def test_a_survey_without_a_bearing_curve_reports_none(self) -> None:
        assert make_survey().at(1500.0).relative_bearing_deg is None

    def test_a_bearing_curve_is_interpolated_like_an_azimuth(self) -> None:
        survey = make_survey(relative_bearing_deg=np.array([350.0, 10.0]))
        assert survey.at(1500.0).relative_bearing_deg == pytest.approx(0.0, abs=1e-9)


@pytest.fixture(scope="module")
def survey() -> Survey:
    """The real survey, read once: it comes out of a 3 GB file."""
    path = processed_image_path()
    if path is None:
        pytest.skip("processed 16A image not unpacked: uv run python -m dipnet.io.forge")
    return read_survey(path)


@pytest.mark.skipif(
    processed_image_path() is None,
    reason="processed 16A image not unpacked: uv run python -m dipnet.io.forge",
)
class TestReal16A:
    """Against the real processed image, once it has been unpacked."""

    def test_it_reads_the_whole_logged_interval(self, survey: Survey) -> None:
        low, high = survey.md_range_m
        assert low < high
        assert np.all(np.diff(survey.depth_m) > 0.0)

    def test_the_hole_is_strongly_deviated_at_the_bottom(self, survey: Survey) -> None:
        # 16A is drilled to about 65 degrees: if this comes back near zero the
        # deviation channel has been read as something else.
        assert MIN_16A_DEVIATION_DEG < survey.deviation_deg.max() < MAX_16A_DEVIATION_DEG

    def test_the_caliper_is_a_plausible_hole_in_metres(self, survey: Survey) -> None:
        # 8.75 in bit. In inches this would read about 8.8, which is the error
        # this test exists to catch.
        median = float(np.median(survey.hole_diameter_m))
        assert HOLE_D_MIN_M < median < HOLE_D_MAX_M

    def test_every_curve_is_finite_after_gap_filling(self, survey: Survey) -> None:
        assert np.isfinite(survey.deviation_deg).all()
        assert np.isfinite(survey.azimuth_deg).all()
        assert np.isfinite(survey.hole_diameter_m).all()
