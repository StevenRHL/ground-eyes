"""Tests for the Hough baseline (GE-0014).

Driven on synthetic strips, where the ground truth is exact, so the baseline's
own accuracy can be measured rather than guessed. The point is not that it is
good - it is that it is honestly implemented, since every later claim is
relative to it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from dipnet.baseline import (
    AXIS_SPACINGS,
    BASELINE_CLASS,
    BaselineConfig,
    detect_edges,
    hough_accumulate,
    run_baseline,
)
from dipnet.eval import EvalConfig, evaluate, match_picks, orientation_errors_deg
from dipnet.geometry import Plane, amplitude_m, orientation_error_deg
from dipnet.io.picks import Pick
from dipnet.synth import SynthConfig, generate
from dipnet.synth.config import (
    ArtefactConfig,
    BackgroundConfig,
    FeatureConfig,
    PadGapConfig,
    StripConfig,
)

STRIP = StripConfig(
    depth_samples=256,
    azimuth_samples=90,
    sample_spacing_m=0.00254,
    start_depth_m=2000.0,
    hole_diameter_m=0.2159,
)
SEED = 5
HOLE_DIAMETER_M = STRIP.hole_diameter_m
EVEN_SPACING_TOLERANCE = 0.01
"""Amplitude steps count as even below this coefficient of variation."""
UNEVEN_SPACING_RATIO = 10.0
"""Largest over smallest amplitude step that counts as wildly uneven."""
# The accumulator is a grid, so the best the baseline can do on orientation is
# one bin: 10 degrees of azimuth, and a dip step that is even in amplitude.
BIN_LIMITED_ORIENTATION_DEG = 12.0
DEPTH_TOLERANCE_M = 0.01
ACCUMULATOR_NDIM = 3
FULL_TURN_DEG = 360.0
# The tuned operating point favours recall (configs/baseline.yaml), so pure
# texture does produce some false positives. The bound is what keeps that an
# acceptable cost rather than an unbounded hallucination: roughly one per
# 0.05 m of the 0.65 m strip would be the peak-separation limit, and the
# baseline must stay far below it.
MAX_FALSE_POSITIVES_ON_TEXTURE = 10
INVALID_PERCENTILE = 100.0


def clean_config(**overrides: Any) -> SynthConfig:
    """A strip with no artefacts and no background: just the features."""
    defaults: dict[str, Any] = {
        "strip": STRIP,
        "features": FeatureConfig(
            count=(1, 1),
            class_weights={"conductive_fracture": 1.0},
            visible_fraction=(1.0, 1.0),
            contrast=(0.8, 0.8),
        ),
        "artefacts": ArtefactConfig().all_disabled(),
        "background": BackgroundConfig(enabled=False),
    }
    defaults.update(overrides)
    return SynthConfig(**defaults)


class TestConfig:
    def test_committed_config_loads(self) -> None:
        config = BaselineConfig.from_yaml()
        assert config.dip_bins > 1
        assert config.dip_axis[0] == config.dip_deg[0]
        assert config.azimuth_axis[0] == 0.0

    def test_azimuth_axis_does_not_repeat_the_wrap_point(self) -> None:
        assert BaselineConfig.from_yaml().azimuth_axis[-1] < FULL_TURN_DEG

    def test_dip_axis_spans_the_range_under_either_spacing(self) -> None:
        for spacing in AXIS_SPACINGS:
            axis = replace(BaselineConfig.from_yaml(), dip_spacing=spacing).dip_axis
            low, high = BaselineConfig.from_yaml().dip_deg
            assert axis[0] == pytest.approx(low)
            assert axis[-1] == pytest.approx(high)
            assert np.all(np.diff(axis) > 0.0), "the dip axis must ascend"

    def test_amplitude_spacing_steps_evenly_in_amplitude(self) -> None:
        """The point of the spacing: every bin moves the trace the same distance.

        Uniform-in-degrees does not. It is fine near flat and useless near
        vertical, which is where the votes for a steep feature get lost.
        """
        config = replace(BaselineConfig.from_yaml(), dip_spacing="amplitude", dip_bins=32)
        steps = np.diff([amplitude_m(float(dip), HOLE_DIAMETER_M) for dip in config.dip_axis])
        assert steps.std() / steps.mean() < EVEN_SPACING_TOLERANCE

        uneven = np.diff(
            [
                amplitude_m(float(dip), HOLE_DIAMETER_M)
                for dip in replace(config, dip_spacing="dip").dip_axis
            ]
        )
        assert uneven.max() / uneven.min() > UNEVEN_SPACING_RATIO, (
            "uniform-in-degrees is wildly uneven"
        )

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("dip_bins", 0, "at least one bin"),
            ("edge_percentile", INVALID_PERCENTILE, "edge percentile"),
            ("min_separation_m", 0.0, "separation must be positive"),
            ("dip_deg", (80.0, 10.0), "reversed"),
            ("dip_spacing", "degrees", "dip spacing must be one of"),
        ],
    )
    def test_invalid_settings_are_rejected(self, field: str, value: object, message: str) -> None:
        base = BaselineConfig.from_yaml()
        settings = {
            name: getattr(base, name)
            for name in (
                "smoothing_rows",
                "smoothing_columns",
                "edge_percentile",
                "dip_bins",
                "azimuth_bins",
                "dip_deg",
                "dip_spacing",
                "threshold_sigma",
                "min_separation_m",
                "max_picks",
            )
        }
        settings[field] = value
        with pytest.raises(ValueError, match=message):
            BaselineConfig(**settings)


class TestEdges:
    def test_edges_are_zero_in_pad_gaps(self) -> None:
        strip = generate(clean_config(artefacts=ArtefactConfig()), seed=SEED)
        edges = detect_edges(strip.image, BaselineConfig.from_yaml())
        gaps = ~strip.image.pad_mask
        assert gaps.any()
        assert np.all(edges[gaps] == 0.0), "a gap holds no measurement, so no edge"

    def test_edges_are_finite_everywhere(self) -> None:
        # The temporary fill used for the gradient must not leak out as NaN.
        strip = generate(clean_config(artefacts=ArtefactConfig()), seed=SEED)
        assert np.isfinite(detect_edges(strip.image, BaselineConfig.from_yaml())).all()

    def test_a_feature_produces_the_strongest_edges(self) -> None:
        strip = generate(clean_config(), seed=SEED)
        edges = detect_edges(strip.image, BaselineConfig.from_yaml())
        on_feature = strip.class_mask != 0
        assert edges[on_feature].mean() > edges[~on_feature].mean()

    def test_a_strip_with_no_measurements_is_rejected(self) -> None:
        strip = generate(clean_config(), seed=SEED)
        blanked = type(strip.image)(
            image=np.full_like(strip.image.image, np.nan),
            depth_m=strip.image.depth_m,
            azimuth_deg=strip.image.azimuth_deg,
            pad_mask=np.zeros_like(strip.image.pad_mask),
            azimuth_reference=strip.image.azimuth_reference,
            hole_diameter_m=STRIP.hole_diameter_m,
        )
        with pytest.raises(ValueError, match="no measured samples"):
            detect_edges(blanked, BaselineConfig.from_yaml())


class TestAccumulator:
    def test_shape_follows_the_config(self) -> None:
        config = BaselineConfig.from_yaml()
        strip = generate(clean_config(), seed=SEED)
        accumulator = hough_accumulate(strip.image, detect_edges(strip.image, config), config)
        assert accumulator.shape == (
            STRIP.depth_samples,
            config.dip_bins,
            config.azimuth_bins,
        )
        assert accumulator.ndim == ACCUMULATOR_NDIM

    def test_the_peak_lands_on_the_true_plane(self) -> None:
        config = BaselineConfig.from_yaml()
        strip = generate(clean_config(), seed=SEED)
        accumulator = hough_accumulate(strip.image, detect_edges(strip.image, config), config)
        row, dip_bin, azimuth_bin = np.unravel_index(int(np.argmax(accumulator)), accumulator.shape)
        truth = strip.planes[0]
        found = Plane(
            z0_m=float(strip.image.depth_m[row]),
            dip_deg=float(config.dip_axis[dip_bin]),
            azimuth_deg=float(config.azimuth_axis[azimuth_bin]),
        )
        assert abs(found.z0_m - truth.z0_m) <= DEPTH_TOLERANCE_M
        assert orientation_error_deg(found, truth) <= BIN_LIMITED_ORIENTATION_DEG

    def test_a_strip_without_a_hole_diameter_is_rejected(self) -> None:
        config = BaselineConfig.from_yaml()
        strip = generate(clean_config(), seed=SEED)
        without = type(strip.image)(
            image=strip.image.image,
            depth_m=strip.image.depth_m,
            azimuth_deg=strip.image.azimuth_deg,
            pad_mask=strip.image.pad_mask,
            azimuth_reference=strip.image.azimuth_reference,
            hole_diameter_m=None,
        )
        with pytest.raises(ValueError, match="no hole diameter"):
            hough_accumulate(without, detect_edges(without, config), config)


class TestPicks:
    def test_it_finds_an_isolated_fracture(self) -> None:
        strip = generate(clean_config(), seed=SEED)
        result = run_baseline(strip.image)
        assert result.picks
        truth = strip.planes[0]
        best = min(result.picks, key=lambda pick: abs(pick.md_m - truth.z0_m))
        assert abs(best.md_m - truth.z0_m) <= DEPTH_TOLERANCE_M
        assert orientation_error_deg(best.as_plane(), truth) <= BIN_LIMITED_ORIENTATION_DEG

    def test_picks_come_out_sorted_by_depth(self) -> None:
        strip = generate(clean_config(features=FeatureConfig(count=(5, 5))), seed=SEED)
        depths = [pick.md_m for pick in run_baseline(strip.image).picks]
        assert depths == sorted(depths)

    def test_picks_are_never_closer_than_the_configured_separation(self) -> None:
        config = BaselineConfig.from_yaml()
        strip = generate(clean_config(features=FeatureConfig(count=(8, 8))), seed=SEED)
        depths = [pick.md_m for pick in run_baseline(strip.image, config).picks]
        gaps = np.diff(depths)
        assert all(gap >= config.min_separation_m * 0.999 for gap in gaps)

    def test_it_is_deterministic(self) -> None:
        strip = generate(clean_config(), seed=SEED)
        first, second = run_baseline(strip.image), run_baseline(strip.image)
        assert first.picks == second.picks

    def test_every_pick_carries_the_one_class_the_baseline_can_claim(self) -> None:
        # A Hough transform finds where a feature is, not what kind it is.
        strip = generate(clean_config(features=FeatureConfig(count=(4, 4))), seed=SEED)
        picks = run_baseline(strip.image).picks
        assert picks
        assert {pick.feature_type for pick in picks} == {BASELINE_CLASS}

    def test_confidence_is_a_relative_score_in_range(self) -> None:
        strip = generate(clean_config(features=FeatureConfig(count=(4, 4))), seed=SEED)
        for pick in run_baseline(strip.image).picks:
            assert pick.confidence is not None
            assert 0.0 <= pick.confidence <= 1.0

    def test_it_respects_pad_gaps(self) -> None:
        """With gaps present it should still find the feature, not the gap edges."""
        config = clean_config(
            artefacts=ArtefactConfig(
                pad_gaps=PadGapConfig(pads=8, pad_coverage=0.6),
                button_noise=ArtefactConfig().all_disabled().button_noise,
                stick_slip=ArtefactConfig().all_disabled().stick_slip,
                oval_hole=ArtefactConfig().all_disabled().oval_hole,
                breakouts=ArtefactConfig().all_disabled().breakouts,
                induced_fractures=ArtefactConfig().all_disabled().induced_fractures,
            )
        )
        strip = generate(config, seed=SEED)
        assert not strip.image.pad_mask.all(), "this strip should have gaps"
        result = run_baseline(strip.image)
        assert result.picks
        truth = strip.planes[0]
        best = min(result.picks, key=lambda pick: abs(pick.md_m - truth.z0_m))
        assert abs(best.md_m - truth.z0_m) <= 5 * DEPTH_TOLERANCE_M

    def test_a_featureless_strip_yields_few_picks(self) -> None:
        # Pure texture, no planes: whatever comes out is a false positive.
        config = clean_config(
            features=FeatureConfig(count=(0, 0), class_weights={"conductive_fracture": 1.0}),
            background=BackgroundConfig(enabled=True, bed_contrast=(0.0, 0.0)),
        )
        strip = generate(config, seed=SEED)
        assert len(run_baseline(strip.image).picks) <= MAX_FALSE_POSITIVES_ON_TEXTURE


class TestScoredThroughTheSharedEval:
    """The baseline must go through `dipnet.eval` like the model will."""

    def test_it_scores_against_its_own_ground_truth(self) -> None:
        strip = generate(clean_config(features=FeatureConfig(count=(4, 4))), seed=SEED)
        truth = [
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
        picks = [
            Pick(
                well="synthetic",
                md_m=pick.md_m,
                dip_deg=pick.dip_deg,
                azimuth_deg=pick.azimuth_deg,
                label=pick.label,
                feature_type=pick.feature_type,
                confidence=pick.confidence,
            )
            for pick in run_baseline(strip.image).picks
        ]
        report = evaluate(picks, truth, config=EvalConfig.from_yaml(), name="hough-unit-test")
        assert 0.0 <= report.headline.f1 <= 1.0
        assert report.as_markdown_row().startswith("| hough-unit-test |")

    def test_matched_orientations_are_within_the_grid_resolution(self) -> None:
        strip = generate(clean_config(), seed=SEED)
        truth = [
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
        result = match_picks(list(run_baseline(strip.image).picks), truth, tolerance_m=0.3)
        errors = orientation_errors_deg(result)
        assert errors.count >= 1
        assert errors.median_deg <= BIN_LIMITED_ORIENTATION_DEG
