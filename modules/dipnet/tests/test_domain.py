"""Tests for the domain-gap statistics (GE-0035).

One property matters more than all the others here and it is the first class
below: **what is inside a pad gap must not change any statistic.**
``dipnet.model.data.normalise`` writes 0.0 into gaps, which is also the mean of
the live pixels, so an unmasked gradient sees a step at every pad boundary. The
real 16A image and the generator have different coverage and different pad
counts, so that artefact differs *between the two populations being compared*
and would be read as a domain gap when it is a measurement error - sending
GE-0036 to tune a knob against an artefact of this module. Every statistic is
therefore tested for indifference to gap contents.

The rest check that each statistic separates the thing it claims to: that run
length tells a trace from speckle with the same gradient distribution, and that
the spectrum slope tells white noise from red.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
from dipnet.eval.domain import (
    DomainConfig,
    column_gain_std,
    contrast_at,
    depth_gradient,
    depth_spectrum_slope,
    live_mask,
    measure,
    normalised,
    run_length_mean,
)
from dipnet.io.dlis import AzimuthReference, FmiImage

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
SPACING_M = 0.00254
ROWS = 256
COLUMNS = 72
GAP_COLUMNS = 16
QUANTILE = 0.9
WHITE_SLOPE_BOUND = -0.5
"""A flat spectrum must come out above this; red noise must come out below it."""


def strip(values: np.ndarray, *, gap_columns: int = GAP_COLUMNS) -> FmiImage:
    """An image whose first ``gap_columns`` columns are pad gap.

    ``FmiImage`` refuses a gap that carries a finite value, so a gap is always
    ``NaN`` here - the trap this module guards against is not a stray value in
    the raw image, it is the **zero** ``normalise`` writes into the gap of its
    own output, which is indistinguishable from an ordinary live pixel at the
    mean.
    """
    pad = np.ones(values.shape, dtype=bool)
    pad[:, :gap_columns] = False
    held = np.array(values, dtype=np.float64, copy=True)
    held[~pad] = np.nan
    return FmiImage(
        image=held,
        depth_m=np.asarray(2000.0 + np.arange(values.shape[0]) * SPACING_M, dtype=np.float64),
        azimuth_deg=np.linspace(0.0, 360.0, values.shape[1], endpoint=False),
        pad_mask=pad,
        azimuth_reference=AzimuthReference.UNKNOWN,
        well=WELL,
        hole_diameter_m=HOLE_D_M,
    )


def speckle(seed: int = 0, *, rows: int = ROWS, columns: int = COLUMNS) -> np.ndarray:
    """Positive values, because the reader's images are resistivities and are logged."""
    rng = np.random.default_rng(seed)
    return np.asarray(10.0 ** rng.normal(0.0, 0.2, size=(rows, columns)), dtype=np.float64)


def config() -> DomainConfig:
    return DomainConfig(
        gradient_percentiles=(50.0, 90.0),
        contrast_windows_px=(4, 8),
        run_length_quantile=QUANTILE,
        spectrum_band_px=(4, 128),
    )


class TestGapsCannotReachTheStatistics:
    """The property the whole module exists to hold.

    Stated as strongly as it can be: a strip with a pad gap must measure
    *identically* to a strip holding only its live columns and no gap at all.
    If any statistic sees the gap - through ``normalise``'s zero-fill, through
    a window straddling the boundary, through a column of zeros entering a
    spectrum - the two cannot agree.
    """

    def test_a_gap_measures_the_same_as_no_gap_at_all(self) -> None:
        values = speckle()
        gapped = measure(strip(values), config())
        cropped = measure(strip(values[:, GAP_COLUMNS:], gap_columns=0), config())

        assert cropped.gradient == pytest.approx(gapped.gradient)
        assert cropped.contrast == pytest.approx(gapped.contrast)
        assert cropped.run_length_mean == pytest.approx(gapped.run_length_mean)
        assert cropped.column_gain_std == pytest.approx(gapped.column_gain_std)
        assert cropped.depth_spectrum_slope == pytest.approx(gapped.depth_spectrum_slope)

    def test_but_the_live_fraction_does_see_it(self) -> None:
        # The control. If this matched too, the comparison above would be
        # comparing a strip with itself and proving nothing.
        values = speckle()
        gapped = measure(strip(values), config())
        cropped = measure(strip(values[:, GAP_COLUMNS:], gap_columns=0), config())
        assert gapped.live_fraction == pytest.approx(1.0 - GAP_COLUMNS / COLUMNS)
        assert cropped.live_fraction == pytest.approx(1.0)

    def test_the_zero_fill_would_have_been_seen(self) -> None:
        # Evidence that the property above is not free: the naive gradient,
        # taken across the whole normalised array, differs from the masked one
        # precisely because of the step at the pad boundary.
        image = strip(speckle())
        values = normalised(image)
        masked = depth_gradient(values, live_mask(image))
        naive = np.abs(np.diff(values, axis=0)).ravel()
        assert naive.size > masked.size
        assert float(naive.mean()) != pytest.approx(float(masked.mean()))

    def test_the_gradient_is_taken_only_over_live_pairs(self) -> None:
        image = strip(speckle())
        gradients = depth_gradient(normalised(image), live_mask(image))
        assert gradients.size == (ROWS - 1) * (COLUMNS - GAP_COLUMNS)

    def test_a_value_that_is_not_finite_is_not_live(self) -> None:
        # `normalise` decides liveness by mask *and* finiteness, and this must
        # agree with it or the statistics describe different pixels than the
        # network's input was built from.
        values = speckle()
        values[0, GAP_COLUMNS] = np.nan
        image = strip(values)
        live = live_mask(image)
        assert not live[0, GAP_COLUMNS]
        assert live[1, GAP_COLUMNS]


class TestRunLengthSeparatesTraceFromTexture:
    """A percentile cannot tell a long edge from a scatter of short ones."""

    def test_a_planted_trace_runs_longer_than_speckle(self) -> None:
        plain = speckle()
        traced = speckle()
        # A band of alternating rows: strong gradient repeated down every column.
        traced[100:140:2, :] *= 6.0
        plain_image, traced_image = strip(plain), strip(traced)
        plain_runs = run_length_mean(
            normalised(plain_image), live_mask(plain_image), quantile=QUANTILE
        )
        traced_runs = run_length_mean(
            normalised(traced_image), live_mask(traced_image), quantile=QUANTILE
        )
        assert traced_runs > plain_runs

    def test_a_strip_with_no_gradient_at_all_has_no_run_length(self) -> None:
        flat = np.ones((ROWS, COLUMNS), dtype=np.float64)
        image = strip(flat)
        assert math.isnan(run_length_mean(normalised(image), live_mask(image), quantile=QUANTILE))


class TestContrast:
    def test_a_flat_strip_has_none(self) -> None:
        image = strip(np.ones((ROWS, COLUMNS), dtype=np.float64))
        assert contrast_at(normalised(image), live_mask(image), 4) == pytest.approx(0.0)

    def test_speckle_has_some(self) -> None:
        image = strip(speckle())
        assert contrast_at(normalised(image), live_mask(image), 4) > 0.0

    def test_a_window_larger_than_the_strip_is_not_a_number(self) -> None:
        image = strip(speckle(rows=8, columns=COLUMNS))
        assert math.isnan(contrast_at(normalised(image), live_mask(image), 16))


class TestSpectrumSlope:
    """The statistic that maps onto the generator's fractal knobs."""

    def test_white_noise_is_flat_and_red_noise_is_not(self) -> None:
        white = strip(speckle(1))
        rough = speckle(1)
        # A cumulative sum down depth is a random walk: power-law, steeply
        # falling, which is what a fractal background looks like.
        red = strip(10.0 ** (np.cumsum(np.log10(rough), axis=0) / ROWS**0.5))

        white_slope = depth_spectrum_slope(normalised(white), live_mask(white), band=(4, 128))
        red_slope = depth_spectrum_slope(normalised(red), live_mask(red), band=(4, 128))

        assert white_slope > WHITE_SLOPE_BOUND
        assert red_slope < WHITE_SLOPE_BOUND
        assert red_slope < white_slope

    def test_a_band_wider_than_the_strip_is_not_a_number(self) -> None:
        image = strip(speckle(rows=64, columns=COLUMNS))
        assert math.isnan(depth_spectrum_slope(normalised(image), live_mask(image), band=(4, 128)))


class TestColumnGain:
    def test_a_planted_per_column_offset_shows_up(self) -> None:
        plain = speckle(2)
        drifted = speckle(2) * np.linspace(0.5, 2.0, COLUMNS)[None, :]
        plain_image, drifted_image = strip(plain), strip(drifted)
        assert column_gain_std(
            normalised(drifted_image), live_mask(drifted_image)
        ) > column_gain_std(normalised(plain_image), live_mask(plain_image))


class TestConfig:
    def test_the_committed_file_loads(self) -> None:
        loaded = DomainConfig.from_yaml()
        assert loaded.gradient_percentiles
        assert loaded.contrast_windows_px
        assert 0.0 < loaded.run_length_quantile < 1.0

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("gradient_percentiles", ()),
            ("gradient_percentiles", (101.0,)),
            ("contrast_windows_px", (1,)),
            ("run_length_quantile", 1.0),
            ("spectrum_band_px", (128, 4)),
            ("spectrum_band_px", (1, 128)),
        ],
    )
    def test_settings_that_cannot_mean_anything_are_refused(self, field: str, value: Any) -> None:
        changed: dict[str, Any] = {field: value}
        with pytest.raises(ValueError, match=".+"):
            dataclasses.replace(config(), **changed)
