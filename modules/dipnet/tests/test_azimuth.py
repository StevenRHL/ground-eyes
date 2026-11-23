"""Tests for the image azimuth-reference sweep (GE-0026).

Two kinds of test matter here, and they pull in opposite directions.

The positive controls plant a trace on an image under a known reading of the
azimuth axis and require the sweep to recover that reading - the frame, the
handedness and the offset. Without them a null on the real image says nothing.

The negative controls are the ones that make the null trustworthy. A sweep over
4,320 trials will always return a best candidate, so the statistics that decide
a verdict have to be shown *not* to fire on contrast that carries no azimuthal
information: a constant pedestal, or picks whose preferences are scattered.
That is what separates "the image does not say" from "the measurement found its
own reflection".
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from dipnet.eval.alignment import (
    AlignmentConfig,
    TraceScorer,
    apparent_plane,
    normalised_ranks,
)
from dipnet.eval.azimuth import (
    AzimuthConfig,
    AzimuthReport,
    AzimuthSweep,
    ColumnFrame,
    ColumnSums,
    Handedness,
    ImageAxis,
    TraceKernel,
    TraceSweep,
    radial_angles_deg,
    sweep_azimuth,
)
from dipnet.geometry import Plane, borehole_frame, sinusoid_depth_m
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.io.survey import Survey, SurveyPoint

HOLE_D_M = 0.2159
SPACING_M = 0.00254
TRACE_HALF_WIDTH_M = 0.004
DEVIATED = SurveyPoint(
    md_m=1000.0,
    deviation_deg=68.0,
    azimuth_deg=106.0,
    hole_diameter_m=HOLE_D_M,
    relative_bearing_deg=188.0,
)
VERTICAL = SurveyPoint(md_m=1000.0, deviation_deg=0.0, azimuth_deg=0.0, hole_diameter_m=HOLE_D_M)
PLANTED_OFFSET_DEG = 73.0
OFFSET_TOLERANCE_DEG = 6.0
"""How close a recovered offset must be. The image has one-degree columns."""

STRONG_AGREEMENT = 0.9
"""Picks that all prefer the same offset should resolve near 1, not merely above chance."""

MAP_TOLERANCE_DEG = 0.5
"""How exactly a frame's map must round-trip. Well inside the one-degree columns."""

MIN_FRAME_SPREAD_DEG = 20.0
"""How far the north map must depart from a rotation before the distinction earns its code."""

MATCHED_NULL = 0.05
"""A matched filter on a background with no local anomaly should read as nothing."""

SIGNIFICANT_P = 0.01
NOT_SIGNIFICANT_P = 0.05
MEAN_PHASE_TOLERANCE_DEG = 10.0
CHANCE_AGREEMENT_MULTIPLE = 3.0
"""Scattered picks must stay within this multiple of the 1/sqrt(n) expected by chance."""

MIN_HELD_OUT_T = 2.0
TABLE_ROWS_FOR_TWO_SWEEPS = 3
"""One header plus one row per sweep."""

FULL_TURN_COLUMNS = 360


def make_config(**overrides: object) -> AzimuthConfig:
    fields: dict[str, object] = {
        "alignment": AlignmentConfig(
            half_window_m=1.2,
            trace_tolerance_m=0.005,
            shift_limit_m=0.6,
            shift_step_m=0.01,
            min_dip_deg=20.0,
            max_dip_deg=70.0,
            min_coverage=0.4,
            min_trace_pixels=20,
            image_is_conductivity=True,
        ),
        "sweep_step_deg": 5.0,
        "matched_gap_m": 0.005,
        "matched_flank_m": 0.015,
        "frames": (ColumnFrame.HIGHSIDE,),
        "handedness": (Handedness.CLOCKWISE,),
        "kernels": (TraceKernel.BOXCAR,),
        "min_peak_t": 4.0,
        "min_held_out_t": 2.0,
        "max_rayleigh_p": 0.01,
    }
    fields.update(overrides)
    return AzimuthConfig(**fields)  # type: ignore[arg-type]


def planted_image(
    planes: list[Plane],
    axis: ImageAxis,
    point: SurveyPoint,
    *,
    rows: int = 3000,
    columns: int = 360,
) -> FmiImage:
    """A flat image with a conductive trace drawn along each plane.

    The planes are given in the borehole frame, which is where a sinusoid
    lives. The traces are drawn *through* ``axis``, so the image genuinely is
    one whose columns mean what that axis says they mean, and recovering it is
    a real test rather than a restatement of the drawing code.
    """
    centre = float(np.mean([plane.z0_m for plane in planes]))
    depth_m = np.asarray(
        centre - 0.5 * rows * SPACING_M + np.arange(rows) * SPACING_M, dtype=np.float64
    )
    azimuth_deg = np.linspace(0.0, 360.0, columns, endpoint=False)
    radial = radial_angles_deg(axis, azimuth_deg, point)
    image = np.ones((rows, columns))
    for plane in planes:
        predicted = sinusoid_depth_m(plane, radial, HOLE_D_M)
        image[np.abs(depth_m[:, None] - predicted[None, :]) <= TRACE_HALF_WIDTH_M] += 1.0
    return FmiImage(
        image=image,
        depth_m=depth_m,
        azimuth_deg=azimuth_deg,
        pad_mask=np.ones_like(image, dtype=bool),
        azimuth_reference=AzimuthReference.UNKNOWN,
        well="planted",
        hole_diameter_m=HOLE_D_M,
    )


def _survey_at(point: SurveyPoint) -> Survey:
    """A survey holding ``point``'s attitude at every depth a test uses."""
    return Survey(
        depth_m=np.array([0.0, 100000.0]),
        deviation_deg=np.full(2, point.deviation_deg),
        azimuth_deg=np.full(2, point.azimuth_deg),
        hole_diameter_m=np.full(2, HOLE_D_M),
        relative_bearing_deg=(
            None if point.relative_bearing_deg is None else np.full(2, point.relative_bearing_deg)
        ),
    )


def conductive(md_m: float, dip_deg: float, azimuth_deg: float) -> Pick:
    """A published pick, in the earth frame the FORGE logs use."""
    return Pick(
        well="planted",
        md_m=md_m,
        dip_deg=dip_deg,
        azimuth_deg=azimuth_deg,
        label="Conductive fracture",
        feature_type="conductive_fracture",
    )


def cosine_sweep(
    offsets_deg: np.ndarray,
    phases_deg: list[float],
    *,
    pedestal: float = 0.0,
    amplitude: float = 1.0,
) -> AzimuthSweep:
    """A sweep built from contrast curves with known phases, for the statistics."""
    traces = []
    for index, phase in enumerate(phases_deg):
        contrast = pedestal + amplitude * np.cos(np.radians(offsets_deg - phase))
        traces.append(
            TraceSweep(md_m=1000.0 + index, feature_type="conductive_fracture", contrast=contrast)
        )
    return AzimuthSweep(
        frame=ColumnFrame.HIGHSIDE,
        handedness=Handedness.CLOCKWISE,
        kernel=TraceKernel.BOXCAR,
        offsets_deg=offsets_deg,
        traces=tuple(traces),
    )


def angular_gap_deg(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


class TestRadialAngles:
    def test_highside_is_the_identity(self) -> None:
        columns = np.array([0.0, 90.0, 215.0, 359.0])
        angles = radial_angles_deg(ImageAxis(ColumnFrame.HIGHSIDE), columns, DEVIATED)
        assert angles == pytest.approx(columns)

    def test_tool_is_shifted_by_the_relative_bearing(self) -> None:
        columns = np.array([0.0, 90.0])
        angles = radial_angles_deg(ImageAxis(ColumnFrame.TOOL), columns, DEVIATED)
        assert angles == pytest.approx([188.0, 278.0])

    def test_the_tool_frame_refuses_a_survey_with_no_bearing(self) -> None:
        point = dataclasses.replace(DEVIATED, relative_bearing_deg=None)
        with pytest.raises(ValueError, match="relative bearing"):
            radial_angles_deg(ImageAxis(ColumnFrame.TOOL), np.array([0.0]), point)

    def test_north_inverts_the_compass_bearing_of_the_radial_direction(self) -> None:
        # Walk round the hole, take each direction's compass bearing, and ask
        # the map to turn it back into the angle it came from.
        highside, across, _ = borehole_frame(DEVIATED.deviation_deg, DEVIATED.azimuth_deg)
        radial_deg = np.arange(0.0, 360.0, 7.0)
        radians = np.radians(radial_deg)
        vectors = np.cos(radians)[:, None] * highside + np.sin(radians)[:, None] * across
        bearing = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])) % 360.0
        recovered = radial_angles_deg(ImageAxis(ColumnFrame.NORTH), bearing, DEVIATED)
        assert np.max(np.abs((recovered - radial_deg + 180.0) % 360.0 - 180.0)) < MAP_TOLERANCE_DEG

    def test_north_and_highside_agree_in_a_vertical_hole(self) -> None:
        columns = np.array([0.0, 45.0, 200.0])
        north = radial_angles_deg(ImageAxis(ColumnFrame.NORTH), columns, VERTICAL)
        highside = radial_angles_deg(ImageAxis(ColumnFrame.HIGHSIDE), columns, VERTICAL)
        assert np.max(np.abs(north - highside)) < MAP_TOLERANCE_DEG

    def test_north_is_not_a_rotation_of_highside_in_a_deviated_hole(self) -> None:
        # The whole reason each frame needs its own map: if this were a
        # constant offset, a sweep over offsets would cover it for free.
        columns = np.arange(0.0, 360.0, 3.0)
        north = radial_angles_deg(ImageAxis(ColumnFrame.NORTH), columns, DEVIATED)
        difference = (north - columns) % 360.0
        spread = np.ptp((difference - difference[0] + 180.0) % 360.0 - 180.0)
        assert spread > MIN_FRAME_SPREAD_DEG

    def test_counterclockwise_mirrors_the_column_axis(self) -> None:
        columns = np.array([0.0, 30.0, 120.0])
        mirrored = radial_angles_deg(
            ImageAxis(ColumnFrame.HIGHSIDE, Handedness.COUNTERCLOCKWISE), columns, DEVIATED
        )
        assert mirrored == pytest.approx((-columns) % 360.0)

    def test_the_offset_rotates_the_reference(self) -> None:
        columns = np.array([10.0, 200.0])
        rotated = radial_angles_deg(
            ImageAxis(ColumnFrame.HIGHSIDE, offset_deg=40.0), columns, DEVIATED
        )
        assert rotated == pytest.approx([50.0, 240.0])


class TestColumnSums:
    def test_band_totals_match_a_mask_over_the_window(self) -> None:
        rng = np.random.default_rng(0)
        image = FmiImage(
            image=rng.uniform(1.0, 5.0, size=(300, 36)),
            depth_m=np.asarray(1000.0 + np.arange(300) * SPACING_M, dtype=np.float64),
            azimuth_deg=np.linspace(0.0, 360.0, 36, endpoint=False),
            pad_mask=np.ones((300, 36), dtype=bool),
            azimuth_reference=AzimuthReference.UNKNOWN,
            hole_diameter_m=HOLE_D_M,
        )
        ranks = normalised_ranks(image.image)
        sums = ColumnSums.from_window(image)
        centres = 1000.0 + 0.2 + 0.05 * np.cos(np.radians(image.azimuth_deg))
        half = 0.01
        total, count = sums.band_totals(centres, half)
        mask = np.abs(image.depth_m[:, None] - centres[None, :]) <= half
        assert total == pytest.approx(float(np.nansum(np.where(mask, ranks, 0.0))))
        assert count == pytest.approx(float(np.count_nonzero(mask & np.isfinite(ranks))))

    def test_the_boxcar_kernel_reproduces_the_ge_0010_scorer(self) -> None:
        # Continuity matters: if this sweep scored differently from the gate it
        # is following up, the two measurements would not be comparable.
        plane = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=100.0)
        image = planted_image([plane], ImageAxis(ColumnFrame.HIGHSIDE), VERTICAL)
        config = make_config()
        scorer = TraceScorer.for_pick("conductive_fracture", config.alignment)
        sums = ColumnSums.from_window(image)
        centres = sinusoid_depth_m(plane, image.azimuth_deg, HOLE_D_M)

        expected = scorer.score(normalised_ranks(image.image), image, plane, HOLE_D_M)
        got = sums.score(centres, TraceKernel.BOXCAR, scorer, config)
        assert expected is not None
        assert float(got) == pytest.approx(expected, abs=1e-9)

    def test_the_matched_kernel_ignores_a_background_with_no_local_anomaly(self) -> None:
        rows, columns = 800, 36
        depth = np.asarray(1000.0 + np.arange(rows) * SPACING_M, dtype=np.float64)
        # A smooth depth ramp: plenty of structure, none of it local to a trace.
        image = FmiImage(
            image=np.tile(np.linspace(1.0, 5.0, rows)[:, None], (1, columns)),
            depth_m=depth,
            azimuth_deg=np.linspace(0.0, 360.0, columns, endpoint=False),
            pad_mask=np.ones((rows, columns), dtype=bool),
            azimuth_reference=AzimuthReference.UNKNOWN,
            hole_diameter_m=HOLE_D_M,
        )
        config = make_config()
        scorer = TraceScorer.for_pick("conductive_fracture", config.alignment)
        sums = ColumnSums.from_window(image)
        centres = np.full(columns, 1000.0 + 0.5 * rows * SPACING_M)
        matched = sums.score(centres, TraceKernel.MATCHED, scorer, config)
        assert abs(float(matched)) < MATCHED_NULL


class TestSweepStatistics:
    def test_the_peak_finds_the_phase_the_picks_share(self) -> None:
        offsets = np.arange(0.0, 360.0, 5.0)
        sweep = cosine_sweep(offsets, [120.0] * 8)
        assert angular_gap_deg(sweep.peak_offset_deg, 120.0) <= OFFSET_TOLERANCE_DEG

    def test_picks_that_share_a_phase_agree(self) -> None:
        offsets = np.arange(0.0, 360.0, 5.0)
        sweep = cosine_sweep(offsets, [120.0, 124.0, 116.0, 121.0, 119.0, 122.0])
        assert sweep.mean_resultant > STRONG_AGREEMENT
        assert sweep.rayleigh_p < SIGNIFICANT_P
        assert (
            angular_gap_deg(float(np.mean(sweep.preferred_offsets_deg)), 120.0)
            < MEAN_PHASE_TOLERANCE_DEG
        )

    def test_scattered_picks_do_not_agree(self) -> None:
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(7)
        phases = list(rng.uniform(0.0, 360.0, 40))
        sweep = cosine_sweep(offsets, phases)
        # Chance alone gives about 1/sqrt(n); the test is that it is not more.
        assert sweep.mean_resultant < CHANCE_AGREEMENT_MULTIPLE / math.sqrt(len(phases))
        assert sweep.rayleigh_p > NOT_SIGNIFICANT_P

    def test_a_pedestal_does_not_create_agreement(self) -> None:
        # The failure this guards against: a contrast that is positive at every
        # offset, which is what the real 16A boxcar produces, must not read as
        # the picks agreeing on an offset.
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(3)
        phases = list(rng.uniform(0.0, 360.0, 40))
        plain = cosine_sweep(offsets, phases)
        raised = cosine_sweep(offsets, phases, pedestal=50.0)
        assert raised.mean_resultant == pytest.approx(plain.mean_resultant)
        assert raised.rayleigh_p == pytest.approx(plain.rayleigh_p)

    def test_a_pedestal_alone_still_lifts_the_mean_contrast(self) -> None:
        # ...which is exactly why the peak t cannot be the deciding statistic.
        offsets = np.arange(0.0, 360.0, 5.0)
        raised = cosine_sweep(offsets, [0.0, 90.0, 180.0, 270.0], pedestal=50.0)
        assert float(np.min(raised.mean_contrast)) > 0.0

    def test_the_half_turn_control_is_the_peak_minus_its_opposite(self) -> None:
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(2)
        sweep = cosine_sweep(offsets, list(45.0 + rng.normal(0.0, 7.0, 12)))
        assert sweep.half_turn_t > 0.0
        opposite = sweep.mean_contrast[(sweep.peak_index + 36) % 72]
        assert opposite < sweep.mean_contrast[sweep.peak_index]

    def test_the_held_out_halves_survive_a_real_shared_phase(self) -> None:
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(11)
        phases = list(200.0 + rng.normal(0.0, 8.0, 30))
        sweep = cosine_sweep(offsets, phases)
        first, second = sweep.held_out_t
        assert min(first, second) > MIN_HELD_OUT_T

    def test_the_axis_carries_the_peak_offset(self) -> None:
        offsets = np.arange(0.0, 360.0, 5.0)
        sweep = cosine_sweep(offsets, [95.0] * 5)
        assert sweep.axis.frame is ColumnFrame.HIGHSIDE
        assert angular_gap_deg(sweep.axis.offset_deg, 95.0) <= OFFSET_TOLERANCE_DEG


class TestClears:
    def strong(self) -> AzimuthSweep:
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(5)
        return cosine_sweep(offsets, list(140.0 + rng.normal(0.0, 10.0, 40)))

    def test_a_strong_candidate_clears(self) -> None:
        assert self.strong().clears(make_config())

    def test_a_scattered_candidate_is_refused_on_the_rayleigh_test(self) -> None:
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(9)
        scattered = cosine_sweep(offsets, list(rng.uniform(0.0, 360.0, 40)))
        assert not scattered.clears(make_config())

    def test_each_threshold_can_refuse_on_its_own(self) -> None:
        sweep = self.strong()
        assert not sweep.clears(make_config(min_peak_t=1e6))
        assert not sweep.clears(make_config(min_held_out_t=1e6))
        assert not sweep.clears(make_config(max_rayleigh_p=1e-300))


class TestReport:
    def report(self, *sweeps: AzimuthSweep) -> AzimuthReport:
        return AzimuthReport(well="planted", sweeps=sweeps, config=make_config())

    def strong(self, frame: ColumnFrame, hand: Handedness = Handedness.CLOCKWISE) -> AzimuthSweep:
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(5)
        base = cosine_sweep(offsets, list(140.0 + rng.normal(0.0, 10.0, 40)))
        return dataclasses.replace(base, frame=frame, handedness=hand)

    def weak(self, frame: ColumnFrame) -> AzimuthSweep:
        offsets = np.arange(0.0, 360.0, 5.0)
        rng = np.random.default_rng(9)
        base = cosine_sweep(offsets, list(rng.uniform(0.0, 360.0, 40)))
        return dataclasses.replace(base, frame=frame)

    def test_no_winner_when_nothing_clears(self) -> None:
        report = self.report(self.weak(ColumnFrame.NORTH), self.weak(ColumnFrame.TOOL))
        assert report.winner is None

    def test_the_one_candidate_that_clears_wins(self) -> None:
        report = self.report(self.strong(ColumnFrame.NORTH), self.weak(ColumnFrame.TOOL))
        winner = report.winner
        assert winner is not None
        assert winner.frame is ColumnFrame.NORTH

    def test_no_winner_when_two_frames_both_clear(self) -> None:
        # Two references cannot both be what column zero is measured from, so
        # this is a failure to identify one, not a tie to be broken.
        report = self.report(self.strong(ColumnFrame.NORTH), self.strong(ColumnFrame.TOOL))
        assert report.winner is None

    def test_no_winner_when_the_handedness_disagrees(self) -> None:
        report = self.report(
            self.strong(ColumnFrame.NORTH, Handedness.CLOCKWISE),
            self.strong(ColumnFrame.NORTH, Handedness.COUNTERCLOCKWISE),
        )
        assert report.winner is None

    def test_the_best_candidate_per_frame_is_available_even_with_no_winner(self) -> None:
        report = self.report(self.weak(ColumnFrame.NORTH), self.strong(ColumnFrame.TOOL))
        assert report.best_for_frame(ColumnFrame.TOOL).frame is ColumnFrame.TOOL
        with pytest.raises(ValueError, match="no candidate"):
            report.best_for_frame(ColumnFrame.HIGHSIDE)

    def test_the_table_has_a_row_for_every_candidate(self) -> None:
        report = self.report(self.weak(ColumnFrame.NORTH), self.strong(ColumnFrame.TOOL))
        body = [line for line in report.as_markdown().splitlines() if line.startswith("| ")]
        assert len(body) == TABLE_ROWS_FOR_TWO_SWEEPS

    def test_a_report_needs_a_sweep(self) -> None:
        with pytest.raises(ValueError, match="at least one sweep"):
            AzimuthReport(well="planted", sweeps=(), config=make_config())


class TestConfig:
    def test_the_committed_file_loads(self) -> None:
        config = AzimuthConfig.from_yaml()
        assert config.offsets_deg.size == FULL_TURN_COLUMNS
        assert ColumnFrame.NORTH in config.frames
        assert TraceKernel.MATCHED in config.kernels

    def test_the_offsets_cover_the_turn_without_repeating_it(self) -> None:
        offsets = make_config(sweep_step_deg=10.0).offsets_deg
        assert offsets[0] == 0.0
        assert offsets[-1] == pytest.approx(350.0)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("sweep_step_deg", 0.0),
            ("sweep_step_deg", 400.0),
            ("matched_flank_m", 0.0),
            ("matched_gap_m", -1.0),
            ("frames", ()),
            ("kernels", ()),
            ("min_peak_t", 0.0),
            ("max_rayleigh_p", 0.0),
            ("max_rayleigh_p", 1.0),
        ],
    )
    def test_a_setting_that_would_break_the_sweep_is_refused(
        self, field: str, value: object
    ) -> None:
        with pytest.raises(ValueError, match=".+"):
            make_config(**{field: value})


class TestSweepEndToEnd:
    def picks(self) -> list[Pick]:
        """Published picks spread over depth and azimuth, all inside the scored dip band."""
        return [
            conductive(1000.0 + index * 0.5, dip, azimuth)
            for index, (dip, azimuth) in enumerate(
                [(35.0, 20.0), (45.0, 150.0), (55.0, 260.0), (40.0, 310.0), (50.0, 85.0)]
            )
        ]

    def run(self, axis: ImageAxis, point: SurveyPoint, **overrides: object) -> AzimuthReport:
        picks = self.picks()
        # Draw each trace where that pick would sit if the image's axis really
        # were `axis`: rotate into the borehole frame exactly as the sweep
        # does, then let `planted_image` apply the axis.
        planes = [apparent_plane(pick, _survey_at(point))[0] for pick in picks]
        image = planted_image(planes, axis, point)
        config = make_config(**overrides)
        return sweep_azimuth(image, picks, _survey_at(point), config)

    def test_it_recovers_an_offset_planted_in_a_vertical_hole(self) -> None:
        axis = ImageAxis(ColumnFrame.HIGHSIDE, offset_deg=PLANTED_OFFSET_DEG)
        report = self.run(axis, VERTICAL)
        assert angular_gap_deg(report.sweeps[0].peak_offset_deg, PLANTED_OFFSET_DEG) <= (
            OFFSET_TOLERANCE_DEG
        )

    def test_it_recovers_the_north_frame_of_a_deviated_hole(self) -> None:
        # The case a constant-offset model cannot reach: the trace is drawn
        # through the non-linear bearing map, so the highside candidate has no
        # offset that fits it and the north one does.
        axis = ImageAxis(ColumnFrame.NORTH, offset_deg=0.0)
        report = self.run(axis, DEVIATED, frames=(ColumnFrame.NORTH, ColumnFrame.HIGHSIDE))
        north = report.best_for_frame(ColumnFrame.NORTH)
        highside = report.best_for_frame(ColumnFrame.HIGHSIDE)
        assert angular_gap_deg(north.peak_offset_deg, 0.0) <= OFFSET_TOLERANCE_DEG
        assert north.mean_resultant > highside.mean_resultant

    def test_it_recovers_the_handedness(self) -> None:
        axis = ImageAxis(ColumnFrame.HIGHSIDE, Handedness.COUNTERCLOCKWISE, 40.0)
        report = self.run(
            axis, VERTICAL, handedness=(Handedness.CLOCKWISE, Handedness.COUNTERCLOCKWISE)
        )
        best = max(report.sweeps, key=lambda sweep: sweep.mean_resultant)
        assert best.handedness is Handedness.COUNTERCLOCKWISE
        assert angular_gap_deg(best.peak_offset_deg, 40.0) <= OFFSET_TOLERANCE_DEG

    def test_a_pick_with_no_stated_contrast_is_not_scored(self) -> None:
        picks = self.picks()
        planes = [apparent_plane(pick, _survey_at(VERTICAL))[0] for pick in picks]
        image = planted_image(planes, ImageAxis(ColumnFrame.HIGHSIDE), VERTICAL)
        picks = [
            dataclasses.replace(pick, feature_type="induced_fracture", label="Induced")
            for pick in picks
        ]
        with pytest.raises(ValueError, match="no pick can be scored"):
            sweep_azimuth(image, picks, _survey_at(VERTICAL), make_config())
