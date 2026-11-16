"""Tests for RANSAC sinusoid fitting (GE-0017).

The headline test is recovery: planes drawn by the synthetic generator have to
come back out of their own class mask within tolerance. Everything else guards
a way the fitter could look like it works while quietly inventing features.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from dipnet.eval import EvalConfig, evaluate
from dipnet.fit import FitConfig, fit_mask, fit_sinusoid
from dipnet.geometry import Plane, amplitude_m, orientation_error_deg, sinusoid_depth_m
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.synth import SynthConfig, generate

HOLE_D_M = 0.2159
SPACING_M = 0.00254
ROWS, COLUMNS = 1200, 180
TRACE_HALF_WIDTH_M = 0.004
CLASS_BED, CLASS_CONDUCTIVE, CLASS_RESISTIVE = 1, 2, 3
MAX_FITTABLE_AMPLITUDE_M = 0.5
MATCH_DEPTH_TOL_M = 0.1
MIN_SENSIBLE_INLIERS = 3
MAX_DIP_DEG = 90.0
EXPECTED_CROSSING_FEATURES = 2

RECOVERY_DEPTH_TOL_M = 0.02
RECOVERY_ORIENTATION_TOL_DEG = 3.0
SYNTH_ORIENTATION_TOL_DEG = 10.0
SYNTH_SAMPLES = 4000
SYNTH_STRIPS = 6
MIN_RECALL = 0.5


def make_config(**overrides: object) -> FitConfig:
    fields: dict[str, object] = {
        "inlier_tolerance_m": 0.015,
        "min_inliers": 60,
        "min_azimuth_span_deg": 120.0,
        "max_dip_deg": 80.0,
        "max_features": 40,
        "iterations": 400,
        "seed": 0,
    }
    fields.update(overrides)
    return FitConfig(**fields)  # type: ignore[arg-type]


def blank_strip(*, rows: int = ROWS, columns: int = COLUMNS, z0: float = 1000.0) -> FmiImage:
    depth_m = np.asarray(
        z0 - 0.5 * rows * SPACING_M + np.arange(rows) * SPACING_M, dtype=np.float64
    )
    azimuth_deg = np.linspace(0.0, 360.0, columns, endpoint=False)
    return FmiImage(
        image=np.zeros((rows, columns)),
        depth_m=depth_m,
        azimuth_deg=azimuth_deg,
        pad_mask=np.ones((rows, columns), dtype=bool),
        azimuth_reference=AzimuthReference.UNKNOWN,
        well="test",
        hole_diameter_m=HOLE_D_M,
    )


def draw(
    image: FmiImage, planes: list[Plane], *, class_index: int = CLASS_CONDUCTIVE
) -> np.ndarray:
    """A class mask with each plane's trace drawn on it."""
    mask = np.zeros(image.image.shape, dtype=np.int16)
    for plane in planes:
        predicted = sinusoid_depth_m(plane, image.azimuth_deg, HOLE_D_M)
        on_trace = np.abs(image.depth_m[:, None] - predicted[None, :]) <= TRACE_HALF_WIDTH_M
        mask[on_trace] = class_index
    return mask


class TestFitSinusoid:
    def test_it_recovers_the_coefficients_it_was_given(self) -> None:
        azimuth = np.array([0.0, 90.0, 200.0, 310.0])
        phi = np.radians(azimuth)
        depth = 1000.0 + 0.05 * np.cos(phi) - 0.03 * np.sin(phi)
        z0, a, b = fit_sinusoid(depth, azimuth)
        assert (z0, a, b) == pytest.approx((1000.0, 0.05, -0.03))

    def test_pixels_in_one_column_do_not_determine_a_sinusoid(self) -> None:
        # Three pixels stacked vertically describe a line, not a plane; the
        # fitter has to say so rather than return an arbitrary solution.
        with pytest.raises(np.linalg.LinAlgError):
            fit_sinusoid(np.array([1.0, 2.0, 3.0]), np.array([45.0, 45.0, 45.0]))

    def test_too_few_pixels_is_an_error(self) -> None:
        with pytest.raises(np.linalg.LinAlgError, match="at least"):
            fit_sinusoid(np.array([1.0, 2.0]), np.array([0.0, 90.0]))

    def test_azimuth_wrap_is_not_a_special_case(self) -> None:
        """A trace straddling north fits like any other.

        The fit is linear in cos and sin, so no angle is ever subtracted from
        another and there is no wrap to handle. This test is what would catch
        a future refactor that reintroduces one.
        """
        plane = Plane(z0_m=1000.0, dip_deg=50.0, azimuth_deg=2.0)
        azimuth = np.array([350.0, 358.0, 5.0, 12.0, 180.0])
        depth = sinusoid_depth_m(plane, azimuth, HOLE_D_M)
        z0, a, b = fit_sinusoid(depth, azimuth)
        assert z0 == pytest.approx(1000.0)
        assert float(np.degrees(np.arctan2(b, a))) % 360.0 == pytest.approx(2.0, abs=1e-6)


class TestRecovery:
    def test_one_drawn_plane_comes_back(self) -> None:
        image = blank_strip()
        truth = Plane(z0_m=1000.0, dip_deg=55.0, azimuth_deg=140.0)
        result = fit_mask(image, draw(image, [truth]), make_config())
        assert len(result.candidates) == 1
        found = result.candidates[0].plane
        assert found.z0_m == pytest.approx(truth.z0_m, abs=RECOVERY_DEPTH_TOL_M)
        assert orientation_error_deg(found, truth) < RECOVERY_ORIENTATION_TOL_DEG

    def test_two_crossing_planes_are_separated(self) -> None:
        """Connected components would return this as one blob.

        The two traces overlap in depth and touch where they cross, so pixel
        adjacency cannot tell them apart; their geometry can.
        """
        image = blank_strip()
        truth = [
            Plane(z0_m=1000.0, dip_deg=50.0, azimuth_deg=0.0),
            Plane(z0_m=1000.0, dip_deg=50.0, azimuth_deg=180.0),
        ]
        result = fit_mask(image, draw(image, truth), make_config())
        assert len(result.candidates) == EXPECTED_CROSSING_FEATURES
        for plane in truth:
            best = min(orientation_error_deg(c.plane, plane) for c in result.candidates)
            assert best < RECOVERY_ORIENTATION_TOL_DEG

    def test_pad_gaps_cost_support_but_not_the_feature(self) -> None:
        image = blank_strip()
        truth = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=90.0)
        mask = draw(image, [truth])
        # Blank out four wide stripes, as four pads on a round hole do.
        pad_mask = np.ones_like(mask, dtype=bool)
        for start in (20, 110, 200, 290):
            pad_mask[:, start : start // 2 + start // 2 + 25] = False
        gapped = dataclasses.replace(
            image, image=np.where(pad_mask, image.image, np.nan), pad_mask=pad_mask
        )
        result = fit_mask(gapped, mask, make_config())
        assert len(result.candidates) == 1
        assert orientation_error_deg(result.candidates[0].plane, truth) < (
            RECOVERY_ORIENTATION_TOL_DEG
        )

    def test_scattered_false_positives_do_not_become_a_feature(self) -> None:
        image = blank_strip()
        rng = np.random.default_rng(0)
        mask = np.zeros(image.image.shape, dtype=np.int16)
        rows = rng.integers(0, ROWS, size=4000)
        columns = rng.integers(0, COLUMNS, size=4000)
        mask[rows, columns] = 2
        result = fit_mask(image, mask, make_config())
        assert result.candidates == ()

    def test_the_fit_is_reproducible(self) -> None:
        image = blank_strip()
        mask = draw(image, [Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=300.0)])
        first = fit_mask(image, mask, make_config())
        second = fit_mask(image, mask, make_config())
        assert [c.plane for c in first.candidates] == [c.plane for c in second.candidates]

    def test_a_steeper_feature_than_allowed_is_not_fitted(self) -> None:
        image = blank_strip(rows=3000)
        truth = Plane(z0_m=1000.0, dip_deg=75.0, azimuth_deg=10.0)
        mask = draw(image, [truth])
        assert fit_mask(image, mask, make_config(max_dip_deg=40.0)).candidates == ()
        assert fit_mask(image, mask, make_config()).candidates != ()

    def test_a_boolean_mask_works_and_takes_the_first_class(self) -> None:
        image = blank_strip()
        truth = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=20.0)
        result = fit_mask(image, draw(image, [truth]) > 0, make_config())
        assert len(result.candidates) == 1
        assert result.candidates[0].feature_type == "bed_boundary"

    def test_the_class_comes_from_the_inliers_vote(self) -> None:
        image = blank_strip()
        truth = Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=20.0)
        mask = draw(image, [truth], class_index=CLASS_RESISTIVE)
        # One pixel in five votes for the wrong class, as a real mask would.
        on_trace = mask == CLASS_RESISTIVE
        mask[on_trace] = np.where(
            np.arange(int(on_trace.sum())) % 5 == 0, CLASS_CONDUCTIVE, CLASS_RESISTIVE
        )
        result = fit_mask(image, mask, make_config())
        assert result.candidates[0].feature_type == "resistive_fracture"


class TestOutputs:
    def test_picks_come_out_in_depth_order(self) -> None:
        image = blank_strip(rows=3000)
        truth = [
            Plane(z0_m=1001.0, dip_deg=40.0, azimuth_deg=10.0),
            Plane(z0_m=999.0, dip_deg=40.0, azimuth_deg=200.0),
        ]
        picks = fit_mask(image, draw(image, truth), make_config()).picks
        assert [pick.md_m for pick in picks] == sorted(pick.md_m for pick in picks)

    def test_a_pick_becomes_a_contract_record(self) -> None:
        image = blank_strip()
        result = fit_mask(
            image, draw(image, [Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=20.0)]), make_config()
        )
        record = result.as_records()[0]
        assert record.source == "dipnet"
        assert record.quantity == "dip_pick"
        assert 0.0 <= record.confidence <= 1.0

    def test_confidence_rewards_wide_support(self) -> None:
        image = blank_strip()
        full = fit_mask(
            image, draw(image, [Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=180.0)]), make_config()
        )
        half = draw(image, [Plane(z0_m=1000.0, dip_deg=45.0, azimuth_deg=180.0)])
        half[:, COLUMNS // 2 :] = 0
        partial = fit_mask(image, half, make_config(min_azimuth_span_deg=90.0))
        assert partial.candidates
        assert partial.candidates[0].confidence < full.candidates[0].confidence

    def test_a_strip_without_a_hole_diameter_is_refused(self) -> None:
        image = dataclasses.replace(blank_strip(), hole_diameter_m=None)
        with pytest.raises(ValueError, match="hole diameter"):
            fit_mask(image, np.zeros(image.image.shape, dtype=np.int16), make_config())

    def test_a_mask_of_the_wrong_shape_is_refused(self) -> None:
        image = blank_strip()
        with pytest.raises(ValueError, match="does not match"):
            fit_mask(image, np.zeros((10, 10), dtype=np.int16), make_config())

    def test_an_empty_mask_gives_no_picks_and_no_error(self) -> None:
        image = blank_strip()
        result = fit_mask(image, np.zeros(image.image.shape, dtype=np.int16), make_config())
        assert result.picks == ()
        assert result.explained == 0.0


class TestConfig:
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("inlier_tolerance_m", 0.0),
            ("min_inliers", 2),
            ("min_azimuth_span_deg", 0.0),
            ("max_dip_deg", 90.0),
            ("max_features", 0),
            ("iterations", 0),
        ],
    )
    def test_nonsense_settings_are_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ValueError, match=".+"):
            make_config(**{field: value})

    def test_it_loads_from_the_committed_config(self) -> None:
        config = FitConfig.from_yaml()
        assert config.min_inliers > MIN_SENSIBLE_INLIERS
        assert 0.0 < config.max_dip_deg < MAX_DIP_DEG


class TestOnTheSyntheticGenerator:
    """End to end on the generator's own strips and class masks."""

    def test_it_recovers_most_of_the_planted_planes(self) -> None:
        synth = SynthConfig.from_yaml()
        synth = dataclasses.replace(
            synth, strip=dataclasses.replace(synth.strip, depth_samples=SYNTH_SAMPLES)
        )
        config = make_config()
        found_total = 0
        wanted_total = 0
        errors: list[float] = []
        for seed in range(SYNTH_STRIPS):
            strip = generate(synth, seed=seed)
            fittable = [
                plane
                for plane in strip.planes
                if plane.dip_deg <= config.max_dip_deg
                and amplitude_m(plane.dip_deg, strip.image.hole_diameter_m or HOLE_D_M)
                < MAX_FITTABLE_AMPLITUDE_M
            ]
            wanted_total += len(fittable)
            result = fit_mask(strip.image, strip.class_mask, config)
            for plane in fittable:
                nearest = min(
                    (
                        (orientation_error_deg(c.plane, plane), abs(c.plane.z0_m - plane.z0_m))
                        for c in result.candidates
                    ),
                    default=(180.0, 1e9),
                )
                if nearest[0] < SYNTH_ORIENTATION_TOL_DEG and nearest[1] < MATCH_DEPTH_TOL_M:
                    found_total += 1
                    errors.append(nearest[0])
        assert wanted_total > 0
        assert found_total / wanted_total >= MIN_RECALL, (
            f"recovered {found_total} of {wanted_total} planted planes"
        )
        assert float(np.median(errors)) < SYNTH_ORIENTATION_TOL_DEG

    def test_the_output_scores_through_the_eval_module_unchanged(self) -> None:
        # One scoring path for the baseline, the fitter and the model: if the
        # fitter's picks needed massaging first, the comparison would not be one.
        synth = SynthConfig.from_yaml()
        synth = dataclasses.replace(
            synth, strip=dataclasses.replace(synth.strip, depth_samples=SYNTH_SAMPLES)
        )
        strip = generate(synth, seed=0)
        result = fit_mask(strip.image, strip.class_mask, make_config())
        assert result.picks
        expert = [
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
        report = evaluate(
            list(result.picks), expert, config=EvalConfig.from_yaml(), name="fit-on-synthetic"
        )
        headline = report.config.headline_tolerance_m
        assert headline is not None
        assert report.by_tolerance[headline].n_matched >= 1
