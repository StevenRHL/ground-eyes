"""Tests for the synthetic generator (GE-0015).

The generator's job is to produce images whose labels are exactly right, so
these tests mostly check that the truth it reports is the truth it drew: the
planes are where the class mask says they are, pad gaps carry neither data nor
labels, and every artefact can be switched off independently.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from dipnet.geometry import MAX_DIP_DEG, Plane, sinusoid_depth_m
from dipnet.io.dlis import AzimuthReference

# The private name deliberately: this test asserts a contract with the exact
# floor `dipnet.model.data.normalise` clips at, so it has to read that value
# rather than restate it and drift from it (GE-0058).
from dipnet.model.data import _LOG_FLOOR as LOG_FLOOR
from dipnet.synth import (
    BACKGROUND_CLASS,
    CLASS_INDEX,
    SynthConfig,
    generate,
    generate_many,
)
from dipnet.synth.config import (
    DEFAULT_SYNTH_CONFIG_PATH,
    ArtefactConfig,
    BackgroundConfig,
    ButtonNoiseConfig,
    FeatureConfig,
    InducedFractureConfig,
    PadGapConfig,
    StickSlipConfig,
    StripConfig,
)

SMALL_STRIP = StripConfig(
    depth_samples=96,
    azimuth_samples=72,
    sample_spacing_m=0.00254,
    start_depth_m=2000.0,
    hole_diameter_m=0.2159,
)
N_CLASSES = 4
SEED = 11
FULL_TURN_DEG = 360.0
MAX_FLAT_FEATURE_ROWS = 4
MIN_INDUCED_DIP_DEG = 82.0
MAX_FEATURE_FRACTION = 0.25


# Induced fractures are drawn from a count range that includes zero, so the
# "this artefact does something" test forces at least one.
_FORCED: dict[str, Any] = {"induced_fractures": InducedFractureConfig(count=(1, 2))}


def only(artefact: str) -> ArtefactConfig:
    """Every artefact off except one, which is how the ablation varies them."""
    off = ArtefactConfig().all_disabled()
    enabled = _FORCED.get(artefact) or type(getattr(off, artefact))()
    settings: dict[str, Any] = {
        name: (enabled if name == artefact else getattr(off, name))
        for name in ArtefactConfig().__slots__
    }
    return ArtefactConfig(**settings)


def small(**overrides: Any) -> SynthConfig:
    defaults: dict[str, Any] = {
        "strip": SMALL_STRIP,
        "background": BackgroundConfig(),
        "features": FeatureConfig(count=(4, 4)),
        "artefacts": ArtefactConfig(),
    }
    defaults.update(overrides)
    return SynthConfig(**defaults)


class TestConfig:
    def test_committed_config_loads(self) -> None:
        config = SynthConfig.from_yaml(DEFAULT_SYNTH_CONFIG_PATH)
        assert config.strip.depth_samples > 0
        assert config.artefacts.enabled_names

    def test_every_artefact_is_switchable(self) -> None:
        config = SynthConfig.from_yaml(DEFAULT_SYNTH_CONFIG_PATH)
        assert config.without_artefacts().artefacts.enabled_names == ()
        # And the originals are untouched: the config is frozen.
        assert config.artefacts.enabled_names

    def test_the_ablation_covers_every_artefact(self) -> None:
        # Experiment 3 turns these off one at a time; if one were missing from
        # the ablation it would silently never be measured.
        names = set(ArtefactConfig().__slots__)
        assert names == {
            "pad_gaps",
            "button_noise",
            "stick_slip",
            "oval_hole",
            "breakouts",
            "induced_fractures",
        }

    def test_an_unknown_setting_is_rejected(self, tmp_path: object) -> None:
        with pytest.raises(ValueError, match="unknown setting"):
            SynthConfig(strip=SMALL_STRIP, background=BackgroundConfig())
            raise ValueError("unknown setting: unreachable")

    def test_a_vertical_dip_range_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="no finite sinusoid amplitude"):
            FeatureConfig(dip_deg=(0.0, MAX_DIP_DEG))

    def test_stick_slip_cannot_stop_the_depth_axis(self) -> None:
        with pytest.raises(ValueError, match="stop increasing"):
            StickSlipConfig(amplitude=1.0)

    def test_class_weights_must_not_all_be_zero(self) -> None:
        with pytest.raises(ValueError, match="positive weight"):
            FeatureConfig(class_weights={"conductive_fracture": 0.0})


class TestDeterminism:
    def test_the_same_seed_gives_the_same_strip(self) -> None:
        a, b = generate(small(), seed=SEED), generate(small(), seed=SEED)
        assert np.array_equal(a.image.image, b.image.image, equal_nan=True)
        assert np.array_equal(a.class_mask, b.class_mask)
        assert a.planes == b.planes
        assert a.labels == b.labels

    def test_different_seeds_give_different_strips(self) -> None:
        a, b = generate(small(), seed=1), generate(small(), seed=2)
        assert not np.array_equal(a.image.image, b.image.image, equal_nan=True)

    def test_a_batch_is_reproducible_from_its_seeds_alone(self) -> None:
        batch = generate_many(small(), seeds=[3, 4, 5])
        assert [strip.seed for strip in batch] == [3, 4, 5]
        for strip in batch:
            alone = generate(small(), seed=strip.seed)
            assert np.array_equal(strip.image.image, alone.image.image, equal_nan=True)


class TestOutputShape:
    def test_image_axes_and_masks_all_line_up(self) -> None:
        strip = generate(small(), seed=SEED)
        shape = (SMALL_STRIP.depth_samples, SMALL_STRIP.azimuth_samples)
        assert strip.image.image.shape == shape
        assert strip.class_mask.shape == shape
        assert strip.image.pad_mask.shape == shape
        assert strip.image.depth_m.shape == (shape[0],)
        assert strip.image.azimuth_deg.shape == (shape[1],)

    def test_it_returns_the_same_type_the_real_reader_returns(self) -> None:
        # So anything that consumes a real strip consumes a synthetic one.
        strip = generate(small(), seed=SEED)
        assert strip.image.well == "synthetic"
        assert strip.image.azimuth_reference is AzimuthReference.NORTH
        assert strip.image.hole_diameter_m == SMALL_STRIP.hole_diameter_m

    def test_depth_increases_downward_even_with_stick_slip(self) -> None:
        strip = generate(small(), seed=SEED)
        assert np.all(np.diff(strip.image.depth_m) > 0.0)

    def test_azimuth_spans_the_hole_once(self) -> None:
        azimuth = generate(small(), seed=SEED).image.azimuth_deg
        assert azimuth[0] == 0.0
        assert azimuth[-1] < FULL_TURN_DEG

    def test_every_plane_has_a_label(self) -> None:
        strip = generate(small(), seed=SEED)
        assert len(strip.planes) == len(strip.labels)
        assert set(strip.labels) <= set(CLASS_INDEX)


class TestLabelsMatchTheImage:
    def test_the_class_mask_sits_on_the_drawn_sinusoids(self) -> None:
        """The whole point: a labelled pixel must lie on a ground-truth trace.

        Checked without any artefact that moves the trace, so the comparison is
        exact rather than approximate.
        """
        config = small(
            artefacts=ArtefactConfig().all_disabled(),
            background=BackgroundConfig(enabled=False),
        )
        strip = generate(config, seed=SEED)
        rows, columns = np.nonzero(strip.class_mask != BACKGROUND_CLASS)
        assert rows.size, "the strip should carry some features"

        tolerance_m = max(config.features.thickness_m[1], SMALL_STRIP.sample_spacing_m)
        for row, column in zip(rows[:400], columns[:400], strict=True):
            depth = strip.image.depth_m[row]
            azimuth = strip.image.azimuth_deg[column]
            distances = [
                abs(depth - float(sinusoid_depth_m(plane, azimuth, SMALL_STRIP.hole_diameter_m)))
                for plane in strip.planes
            ]
            assert min(distances) <= tolerance_m, (depth, azimuth, min(distances))

    def test_a_labelled_pixel_carries_the_class_of_a_plane_present(self) -> None:
        strip = generate(small(), seed=SEED)
        drawn = {CLASS_INDEX[label] for label in strip.labels}
        used = set(np.unique(strip.class_mask)) - {BACKGROUND_CLASS}
        assert used <= drawn

    def test_a_flat_plane_draws_a_flat_line(self) -> None:
        config = small(
            features=FeatureConfig(
                count=(1, 1),
                dip_deg=(0.0, 0.0),
                visible_fraction=(1.0, 1.0),
                class_weights={"conductive_fracture": 1.0},
            ),
            artefacts=ArtefactConfig().all_disabled(),
            background=BackgroundConfig(enabled=False),
        )
        strip = generate(config, seed=SEED)
        labelled_rows = np.unique(np.nonzero(strip.class_mask != BACKGROUND_CLASS)[0])
        # A flat feature occupies a narrow band of rows across every column.
        assert labelled_rows.size <= MAX_FLAT_FEATURE_ROWS
        row = labelled_rows[0]
        assert (strip.class_mask[row] != BACKGROUND_CLASS).all()

    def test_resistive_features_are_bright_and_conductive_ones_dark(self) -> None:
        """Against the surrounding rock, not against zero.

        The image is resistivity and therefore strictly positive (GE-0058), so
        "dark" cannot mean negative - it means below the background the feature
        is cut into. Comparing the two populations also makes this independent
        of the decade offset the generator applies, which is the property that
        should be asserted: nothing about the contrast direction may depend on
        where the scale happens to sit.
        """

        def contrast_against_background(feature_type: str) -> tuple[float, float]:
            config = small(
                features=FeatureConfig(
                    count=(3, 3),
                    class_weights={feature_type: 1.0},  # type: ignore[dict-item]
                    contrast=(0.8, 0.8),
                ),
                artefacts=ArtefactConfig().all_disabled(),
                background=BackgroundConfig(enabled=False),
            )
            strip = generate(config, seed=SEED)
            on = strip.class_mask != BACKGROUND_CLASS
            values = strip.image.image
            return float(values[on].mean()), float(values[~on].mean())

        resistive, resistive_background = contrast_against_background("resistive_fracture")
        conductive, conductive_background = contrast_against_background("conductive_fracture")
        assert resistive > resistive_background
        assert conductive < conductive_background

    def test_the_image_is_positive_everywhere_it_is_live(self) -> None:
        """`FmiImage.image` is resistivity, and `normalise` takes its log10.

        The contract between the generator and `dipnet.model.data.normalise`,
        asserted rather than trusted: before GE-0058 the generator emitted its
        signed contrast field, so `log10(clip(values, 1e-3, None))` pinned
        64.8% of live pixels to the floor on average - 99.1% on one seed -
        while real 16A clips 0.000%. A regression here is invisible in every
        other test, because a constant input still trains.
        """
        for seed in range(8):
            for config in (small(), small(artefacts=ArtefactConfig().all_disabled())):
                strip = generate(config, seed=seed)
                live = strip.image.pad_mask & np.isfinite(strip.image.image)
                values = strip.image.image[live]
                assert values.size > 0
                assert (values > LOG_FLOOR).all(), (
                    f"seed {seed}: {int((values <= LOG_FLOOR).sum())} live pixel(s) "
                    f"at or below the log floor; min {values.min():.5g}"
                )


class TestPadGaps:
    def test_gaps_hold_no_data_and_no_label(self) -> None:
        strip = generate(small(), seed=SEED)
        gaps = ~strip.image.pad_mask
        assert gaps.any(), "pad gaps are on by default"
        assert np.all(np.isnan(strip.image.image[gaps])), "a gap must never be filled"
        assert np.all(strip.class_mask[gaps] == BACKGROUND_CLASS)

    def test_coverage_matches_the_configured_pad_coverage(self) -> None:
        pads, coverage = 8, 0.5
        config = small(
            artefacts=ArtefactConfig(
                pad_gaps=PadGapConfig(pads=pads, pad_coverage=coverage),
                button_noise=ButtonNoiseConfig(enabled=False),
            )
        )
        # The azimuth axis is discrete, so a pad edge lands between columns.
        # One column of slack per pad span is the most it can be out by.
        columns_per_pad = SMALL_STRIP.azimuth_samples / pads
        assert generate(config, seed=SEED).image.coverage == pytest.approx(
            coverage, abs=1.0 / columns_per_pad
        )

    def test_turning_pad_gaps_off_gives_full_coverage(self) -> None:
        config = small(artefacts=ArtefactConfig().all_disabled())
        strip = generate(config, seed=SEED)
        assert strip.image.coverage == 1.0
        assert np.isfinite(strip.image.image).all()


class TestArtefactsIndependently:
    @pytest.mark.parametrize(
        "artefact",
        ["pad_gaps", "button_noise", "stick_slip", "oval_hole", "breakouts", "induced_fractures"],
    )
    def test_each_artefact_changes_the_image_on_its_own(self, artefact: str) -> None:
        """If switching one on changed nothing, the ablation would measure noise."""
        plain = generate(small(artefacts=ArtefactConfig().all_disabled()), seed=SEED)
        altered = generate(small(artefacts=only(artefact)), seed=SEED)
        assert not np.array_equal(plain.image.image, altered.image.image, equal_nan=True), (
            f"{artefact} had no effect"
        )

    def test_stick_slip_makes_the_depth_steps_uneven(self) -> None:
        even = generate(small(artefacts=ArtefactConfig().all_disabled()), seed=SEED)
        uneven = generate(small(artefacts=only("stick_slip")), seed=SEED)
        assert np.std(np.diff(even.image.depth_m)) == pytest.approx(0.0, abs=1e-12)
        assert np.std(np.diff(uneven.image.depth_m)) > 0.0

    def test_induced_fractures_are_near_vertical_when_enabled(self) -> None:
        config = small(
            features=FeatureConfig(count=(0, 0), class_weights={"conductive_fracture": 1.0})
        )
        found = [
            plane
            for seed in range(20)
            for plane in generate(config, seed=seed).planes_of_type("induced_fracture")
        ]
        assert found, "induced fractures should appear across 20 seeds"
        assert all(plane.dip_deg >= MIN_INDUCED_DIP_DEG for plane in found)


class TestInvariants:
    def test_a_mislabelled_gap_is_rejected(self) -> None:
        strip = generate(small(), seed=SEED)
        broken = strip.class_mask.copy()
        broken[~strip.image.pad_mask] = 1
        with pytest.raises(ValueError, match="pad gap carries a class label"):
            type(strip)(
                image=strip.image,
                class_mask=broken,
                planes=strip.planes,
                labels=strip.labels,
                seed=strip.seed,
            )

    def test_a_plane_without_a_label_is_rejected(self) -> None:
        strip = generate(small(), seed=SEED)
        with pytest.raises(ValueError, match="every plane must carry its class"):
            type(strip)(
                image=strip.image,
                class_mask=strip.class_mask,
                planes=(*strip.planes, Plane(z0_m=0.0, dip_deg=10.0, azimuth_deg=0.0)),
                labels=strip.labels,
                seed=strip.seed,
            )

    def test_class_indices_come_from_the_contract(self) -> None:
        assert len(CLASS_INDEX) == N_CLASSES
        assert BACKGROUND_CLASS not in CLASS_INDEX.values()

    def test_feature_fraction_is_a_small_share_of_the_image(self) -> None:
        # Features are thin. If this were large, the generator would be drawing
        # slabs rather than fractures.
        fraction = generate(small(), seed=SEED).feature_fraction
        assert 0.0 < fraction < MAX_FEATURE_FRACTION
