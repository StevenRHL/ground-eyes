"""Tests for the pick-alignment gate (GE-0010).

The important test here is the positive control: the measurement is run over
synthetic strips whose traces were planted deliberately, and has to find both
the depth and the azimuth. Without that, a null result on the real image would
be unreadable - it could mean the data does not line up, or it could mean the
measurement cannot see anything at all.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from dipnet.eval.alignment import (
    AlignmentConfig,
    AlignmentReport,
    PickTrace,
    TraceScorer,
    align_picks,
    apparent_plane,
    normalised_ranks,
    picks_in_image,
    to_borehole_frame,
)
from dipnet.geometry import (
    Plane,
    apparent_to_true,
    orientation_error_deg,
    sinusoid_depth_m,
)
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.io.survey import Survey
from dipnet.synth import SynthConfig, generate

HOLE_D_M = 0.2159
SPACING_M = 0.00254
CONTROL_SAMPLES = 4000  # about 10 m, so a whole scoring window fits in one strip
CONTROL_STRIPS = 8
LARGE_FRAME_ROTATION_DEG = 30.0
"""A rotation this big cannot be dismissed as a detail of convention."""
MIN_CONTROL_T = 2.0
"""The control has to clear this, or the measurement is not measuring anything."""

TRACE_HALF_WIDTH_M = 0.004
"""Half-thickness of a planted trace: a few image rows, like a real fracture."""

MIN_PLANTED_CONTRAST = 0.3
"""A trace drawn on purpose should score far above the 0.0 of chance."""

MIN_DEVIATION_EFFECT_DEG = 10.0
MAX_CONTROL_SHIFT_M = 0.05


def make_config(**overrides: object) -> AlignmentConfig:
    fields: dict[str, object] = {
        "half_window_m": 1.2,
        "trace_tolerance_m": 0.005,
        "shift_limit_m": 0.6,
        "shift_step_m": 0.01,
        "min_dip_deg": 20.0,
        "max_dip_deg": 70.0,
        "min_coverage": 0.4,
        "min_trace_pixels": 100,
        "image_is_conductivity": True,
    }
    fields.update(overrides)
    return AlignmentConfig(**fields)  # type: ignore[arg-type]


def flat_survey(image: FmiImage, diameter_m: float = HOLE_D_M) -> Survey:
    """A vertical hole of constant width, so apparent and true attitudes agree."""
    return Survey(
        depth_m=np.array(image.md_range_m),
        deviation_deg=np.zeros(2),
        azimuth_deg=np.zeros(2),
        hole_diameter_m=np.full(2, diameter_m),
    )


def planted_image(
    plane: Plane,
    *,
    rows: int = 1200,
    columns: int = 180,
    contrast: float = 1.0,
    diameter_m: float = HOLE_D_M,
) -> FmiImage:
    """A flat image with one conductive trace drawn along ``plane``."""
    depth_m = np.asarray(
        plane.z0_m - 0.5 * rows * SPACING_M + np.arange(rows) * SPACING_M, dtype=np.float64
    )
    azimuth_deg = np.linspace(0.0, 360.0, columns, endpoint=False)
    image = np.ones((rows, columns))
    predicted = sinusoid_depth_m(plane, azimuth_deg, diameter_m)
    on_trace = np.abs(depth_m[:, None] - predicted[None, :]) <= TRACE_HALF_WIDTH_M
    image[on_trace] += contrast
    return FmiImage(
        image=image,
        depth_m=depth_m,
        azimuth_deg=azimuth_deg,
        pad_mask=np.ones_like(image, dtype=bool),
        azimuth_reference=AzimuthReference.UNKNOWN,
        well="planted",
        hole_diameter_m=diameter_m,
    )


def conductive(md_m: float, dip_deg: float, azimuth_deg: float) -> Pick:
    return Pick(
        well="planted",
        md_m=md_m,
        dip_deg=dip_deg,
        azimuth_deg=azimuth_deg,
        label="Conductive fracture",
        feature_type="conductive_fracture",
    )


class TestConfig:
    def test_the_shift_grid_contains_zero_exactly(self) -> None:
        shifts = make_config().shifts_m
        assert shifts[shifts.size // 2] == 0.0
        assert shifts.min() == pytest.approx(-0.6)
        assert shifts.max() == pytest.approx(0.6)

    def test_a_shift_search_wider_than_the_window_is_rejected(self) -> None:
        # Otherwise the far end of the scan measures how much of the trace is
        # still inside the window, not what the trace landed on.
        with pytest.raises(ValueError, match="wider than"):
            make_config(half_window_m=0.3, shift_limit_m=0.6)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("trace_tolerance_m", 0.0),
            ("shift_step_m", -0.01),
            ("min_coverage", 0.0),
            ("min_trace_pixels", 0),
        ],
    )
    def test_nonsense_settings_are_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ValueError, match=".+"):
            make_config(**{field: value})

    def test_the_dip_range_must_be_a_range(self) -> None:
        with pytest.raises(ValueError, match="min_dip"):
            make_config(min_dip_deg=70.0, max_dip_deg=20.0)

    def test_it_loads_from_the_committed_config(self) -> None:
        config = AlignmentConfig.from_yaml()
        assert config.half_window_m > config.shift_limit_m
        # Since GE-0073 the reader converts published conductivity to the
        # resistivity FmiImage documents, so what is measured is resistivity.
        assert config.image_is_conductivity is False


class TestNormalisedRanks:
    def test_ranks_span_zero_to_one_and_average_a_half(self) -> None:
        rng = np.random.default_rng(0)
        ranks = normalised_ranks(rng.lognormal(size=(200, 36)))
        assert ranks.min() == pytest.approx(0.0)
        assert ranks.max() == pytest.approx(1.0)
        assert float(ranks.mean()) == pytest.approx(0.5, abs=1e-9)

    def test_absent_pixels_stay_absent(self) -> None:
        values = np.ones((10, 4))
        values[3, 2] = np.nan
        ranks = normalised_ranks(values)
        assert np.isnan(ranks[3, 2])
        assert np.isfinite(ranks).sum() == values.size - 1

    def test_a_column_offset_does_not_change_the_ranking(self) -> None:
        """Azimuthal banding must not decide which pixels look anomalous.

        A column that is uniformly brighter than its neighbours would
        otherwise take every high rank, and a trace crossing it would score
        well wherever it sat.
        """
        rng = np.random.default_rng(1)
        values = rng.lognormal(size=(120, 12))
        banded = values * np.linspace(1.0, 8.0, 12)[None, :]
        assert np.allclose(normalised_ranks(values), normalised_ranks(banded))

    def test_an_entirely_absent_window_is_all_absent(self) -> None:
        assert np.isnan(normalised_ranks(np.full((5, 5), np.nan))).all()


class TestTraceScorer:
    def test_a_planted_trace_scores_well_above_chance(self) -> None:
        plane = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=120.0)
        image = planted_image(plane)
        scorer = TraceScorer.for_pick("conductive_fracture", make_config())
        score = scorer.score(normalised_ranks(image.image), image, plane, HOLE_D_M)
        assert score is not None
        assert score > MIN_PLANTED_CONTRAST

    def test_the_same_trace_turned_half_a_turn_scores_badly(self) -> None:
        plane = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=120.0)
        image = planted_image(plane)
        scorer = TraceScorer.for_pick("conductive_fracture", make_config())
        ranks = normalised_ranks(image.image)
        turned = Plane(z0_m=plane.z0_m, dip_deg=plane.dip_deg, azimuth_deg=300.0)
        right = scorer.score(ranks, image, plane, HOLE_D_M)
        wrong = scorer.score(ranks, image, turned, HOLE_D_M)
        assert right is not None
        assert wrong is not None
        assert right > wrong

    def test_polarity_flips_with_the_feature_type(self) -> None:
        config = make_config()
        assert TraceScorer.for_pick("conductive_fracture", config).polarity == 1.0
        assert TraceScorer.for_pick("resistive_fracture", config).polarity == -1.0

    def test_polarity_flips_again_on_a_resistivity_image(self) -> None:
        config = make_config(image_is_conductivity=False)
        assert TraceScorer.for_pick("conductive_fracture", config).polarity == -1.0

    def test_a_trace_outside_the_window_is_unmeasurable_not_zero(self) -> None:
        plane = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=0.0)
        image = planted_image(plane)
        far = Plane(z0_m=1100.0, dip_deg=45.0, azimuth_deg=0.0)
        scorer = TraceScorer.for_pick("conductive_fracture", make_config())
        assert scorer.score(normalised_ranks(image.image), image, far, HOLE_D_M) is None


class TestApparentPlane:
    def test_a_vertical_hole_leaves_the_attitude_alone(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        pick = conductive(1000.0, 40.0, 90.0)
        plane, diameter = apparent_plane(pick, flat_survey(image))
        assert plane.dip_deg == pytest.approx(40.0)
        assert plane.azimuth_deg == pytest.approx(90.0)
        assert diameter == pytest.approx(HOLE_D_M)

    def test_a_deviated_hole_changes_it(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        survey = dataclasses.replace(flat_survey(image), deviation_deg=np.full(2, 60.0))
        plane, _ = apparent_plane(conductive(1000.0, 40.0, 90.0), survey)
        assert abs(plane.dip_deg - 40.0) > MIN_DEVIATION_EFFECT_DEG


class TestToBoreholeFrame:
    """The conversion GE-0028 was about: without it, nothing is comparable.

    A prediction read off an unrolled image is in the borehole frame and a
    published pick is a geological attitude. These tests pin down that the
    conversion happens, that it is the identity exactly when the two frames
    coincide, and that it leaves everything except the orientation alone.
    """

    def test_a_vertical_hole_is_the_identity(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        picks = [conductive(1000.0, 40.0, 90.0)]
        (converted,) = to_borehole_frame(picks, flat_survey(image))
        assert converted.dip_deg == pytest.approx(40.0)
        assert converted.azimuth_deg == pytest.approx(90.0)

    def test_a_deviated_hole_moves_the_orientation(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        survey = dataclasses.replace(flat_survey(image), deviation_deg=np.full(2, 60.0))
        (converted,) = to_borehole_frame([conductive(1000.0, 40.0, 90.0)], survey)
        assert abs(converted.dip_deg - 40.0) > MIN_DEVIATION_EFFECT_DEG

    def test_it_agrees_with_apparent_plane_pick_for_pick(self) -> None:
        """One conversion, one definition: this is a loop over `apparent_plane`."""
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        survey = dataclasses.replace(
            flat_survey(image),
            deviation_deg=np.full(2, 67.7),
            azimuth_deg=np.full(2, 103.7),
        )
        picks = [
            conductive(1000.0, dip, azimuth)
            for dip, azimuth in ((10.0, 0.0), (40.0, 90.0), (75.0, 250.0), (89.0, 359.0))
        ]
        for original, converted in zip(picks, to_borehole_frame(picks, survey), strict=True):
            plane, _ = apparent_plane(original, survey)
            assert converted.dip_deg == pytest.approx(plane.dip_deg)
            assert converted.azimuth_deg == pytest.approx(plane.azimuth_deg)

    def test_it_round_trips_through_apparent_to_true(self) -> None:
        """The rotation is a rotation: undoing it returns the published attitude."""
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        deviation, hole_azimuth = 67.7, 103.7
        survey = dataclasses.replace(
            flat_survey(image),
            deviation_deg=np.full(2, deviation),
            azimuth_deg=np.full(2, hole_azimuth),
        )
        for dip, azimuth in ((10.0, 0.0), (40.0, 90.0), (75.0, 250.0)):
            (converted,) = to_borehole_frame([conductive(1000.0, dip, azimuth)], survey)
            back_dip, back_azimuth = apparent_to_true(
                converted.dip_deg, converted.azimuth_deg, deviation, hole_azimuth
            )
            assert back_dip == pytest.approx(dip, abs=1e-6)
            assert back_azimuth == pytest.approx(azimuth, abs=1e-6)

    def test_everything_but_the_orientation_is_carried_through(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        survey = dataclasses.replace(flat_survey(image), deviation_deg=np.full(2, 60.0))
        original = dataclasses.replace(conductive(1234.5, 40.0, 90.0), confidence=0.42)
        (converted,) = to_borehole_frame([original], survey)
        assert converted.md_m == original.md_m
        assert converted.well == original.well
        assert converted.label == original.label
        assert converted.feature_type == original.feature_type
        assert converted.confidence == original.confidence

    def test_it_preserves_order_and_count(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        survey = dataclasses.replace(flat_survey(image), deviation_deg=np.full(2, 45.0))
        picks = [conductive(1000.0 + index, 40.0, 90.0) for index in range(5)]
        converted = to_borehole_frame(picks, survey)
        assert len(converted) == len(picks)
        assert [c.md_m for c in converted] == [p.md_m for p in picks]

    def test_nothing_in_gives_nothing_out(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        assert to_borehole_frame([], flat_survey(image)) == []

    def test_it_takes_an_iterator_not_only_a_list(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        wanted = 3
        picks = (conductive(1000.0, 40.0, 90.0) for _ in range(wanted))
        assert len(to_borehole_frame(picks, flat_survey(image))) == wanted

    def test_the_rotation_is_large_at_16a_deviation(self) -> None:
        """The size of the bug, as a number.

        At 16A's deviation the two frames are not nearly the same thing: the
        published dips and the borehole-frame dips differ by far more than any
        orientation tolerance the project reports at.
        """
        image = planted_image(Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0))
        survey = dataclasses.replace(
            flat_survey(image),
            deviation_deg=np.full(2, 67.7),
            azimuth_deg=np.full(2, 103.7),
        )
        picks = [
            conductive(1000.0, dip, azimuth)
            for dip in (20.0, 40.0, 60.0, 80.0)
            for azimuth in (0.0, 90.0, 180.0, 270.0)
        ]
        moves = [
            orientation_error_deg(original.as_plane(), converted.as_plane())
            for original, converted in zip(picks, to_borehole_frame(picks, survey), strict=True)
        ]
        assert float(np.median(moves)) > LARGE_FRAME_ROTATION_DEG


class TestAlignPicks:
    def test_it_finds_a_planted_trace_at_zero_shift(self) -> None:
        plane = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=200.0)
        image = planted_image(plane, rows=2400)
        report = align_picks(
            image,
            [conductive(1000.0, 45.0, 200.0)],
            flat_survey(image),
            make_config(),
        )
        assert report.n_picks == 1
        assert report.best_shift_m == pytest.approx(0.0, abs=0.02)
        assert report.traces[0].at_zero > report.traces[0].control

    def test_a_pick_outside_the_dip_range_is_not_scored(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=0.0), rows=2400)
        with pytest.raises(ValueError, match="no pick could be scored"):
            align_picks(image, [conductive(1000.0, 5.0, 0.0)], flat_survey(image), make_config())

    def test_an_induced_pick_is_not_scored(self) -> None:
        # Near-vertical by definition: it has no sinusoid and no stated contrast.
        image = planted_image(Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=0.0), rows=2400)
        pick = dataclasses.replace(
            conductive(1000.0, 45.0, 0.0),
            feature_type="induced_fracture",
            label="Induced fracture",
        )
        with pytest.raises(ValueError, match="no pick could be scored"):
            align_picks(image, [pick], flat_survey(image), make_config())

    def test_a_pick_too_near_the_edge_of_the_image_is_not_scored(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=0.0), rows=600)
        with pytest.raises(ValueError, match="no pick could be scored"):
            align_picks(image, [conductive(1000.0, 45.0, 0.0)], flat_survey(image), make_config())

    def test_picks_in_image_keeps_only_those_inside(self) -> None:
        image = planted_image(Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=0.0))
        kept = picks_in_image([conductive(1000.0, 45.0, 0.0), conductive(5000.0, 45.0, 0.0)], image)
        assert [pick.md_m for pick in kept] == [1000.0]


class TestReportSummary:
    @staticmethod
    def make_report(contrasts: list[list[float]], controls: list[float]) -> AlignmentReport:
        config = make_config(shift_limit_m=0.02, shift_step_m=0.01)
        traces = tuple(
            PickTrace(
                md_m=1000.0 + index,
                feature_type="conductive_fracture",
                contrast=np.array(row),
                control=control,
            )
            for index, (row, control) in enumerate(zip(contrasts, controls, strict=True))
        )
        return AlignmentReport(well="test", shifts_m=config.shifts_m, traces=traces, config=config)

    def test_the_best_shift_is_where_the_mean_contrast_peaks(self) -> None:
        report = self.make_report(
            [[0.0, 0.1, 0.5, 0.1, 0.0], [0.0, 0.1, 0.5, 0.1, 0.0]], [0.0, 0.0]
        )
        assert report.best_shift_m == pytest.approx(0.0)

    def test_a_flat_curve_gives_an_interval_that_contains_zero(self) -> None:
        report = self.make_report([[0.1] * 5, [0.1] * 5, [0.12] * 5], [0.0, 0.0, 0.0])
        low, high = report.shift_interval_m
        assert low <= 0.0 <= high
        assert report.shift_is_significant is False

    def test_a_sharp_offset_peak_is_called_significant(self) -> None:
        rows = [[0.0, 0.0, 0.0, 0.0, 0.9], [0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.95]]
        report = self.make_report(rows, [0.0, 0.0, 0.0])
        assert report.best_shift_m == pytest.approx(0.02)
        assert report.shift_is_significant is True

    def test_the_markdown_reports_both_t_statistics(self) -> None:
        report = self.make_report([[0.2] * 5, [0.3] * 5, [0.25] * 5], [0.0, 0.1, 0.05])
        text = report.as_markdown()
        assert "picks scored | 3" in text
        assert "half-turn control" in text


@pytest.fixture(scope="module")
def control_report() -> AlignmentReport:
    synth = SynthConfig.from_yaml()
    synth = dataclasses.replace(
        synth, strip=dataclasses.replace(synth.strip, depth_samples=CONTROL_SAMPLES)
    )
    # The generator draws a resistivity image: resistive features bright.
    config = make_config(image_is_conductivity=False)
    traces: list[PickTrace] = []
    for seed in range(CONTROL_STRIPS):
        strip = generate(synth, seed=seed)
        picks = [
            Pick(
                well="synthetic",
                md_m=plane.z0_m,
                dip_deg=plane.dip_deg,
                azimuth_deg=plane.azimuth_deg,
                label=label,
                feature_type=label,
            )
            for plane, label in zip(strip.planes, strip.labels, strict=True)
        ]
        try:
            traces += list(align_picks(strip.image, picks, flat_survey(strip.image), config).traces)
        except ValueError:
            continue
    return AlignmentReport(
        well="synthetic", shifts_m=config.shifts_m, traces=tuple(traces), config=config
    )


class TestSyntheticControl:
    """The measurement has to find traces that were planted on purpose."""

    def test_it_scores_some_planted_traces(self, control_report: AlignmentReport) -> None:
        assert control_report.n_picks >= CONTROL_STRIPS

    def test_it_recovers_the_depth(self, control_report: AlignmentReport) -> None:
        assert control_report.depth_t > MIN_CONTROL_T
        assert abs(control_report.best_shift_m) <= MAX_CONTROL_SHIFT_M

    def test_it_recovers_the_azimuth(self, control_report: AlignmentReport) -> None:
        """The half-turn control has to score worse when the trace is real.

        This is the test that makes the real-data result readable: the same
        comparison comes out flat on the FORGE image (docs/results.md), and
        that only means something because it passes here.
        """
        assert control_report.phase_t > MIN_CONTROL_T
