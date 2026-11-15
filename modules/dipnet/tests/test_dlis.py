"""Tests for the FMI DLIS reader (GE-0008).

The real 16A image archive is 6.34 GB and sits behind the MVP.md section 11
download gate, so these tests drive everything that can be driven without it:
the image assembly, the pad-gap rules, the depth-unit handling and the
invariants `FmiImage` enforces. The `dlisio` call itself is one thin function,
and the test at the bottom runs against the real file when it is present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dipnet.geometry import FULL_TURN_DEG
from dipnet.io.dlis import (
    DLIS_ABSENT_VALUE,
    FEET_TO_M,
    INCH_TO_M,
    AzimuthReference,
    ChannelLike,
    DlisError,
    FmiImage,
    assemble_image,
    depth_to_metres,
    read_fmi,
)

ROWS, BUTTONS = 40, 16
PAD_GAP_COLUMNS = (4, 5, 12)
FMI_SAMPLE_SPACING_M = 0.1 * INCH_TO_M
DLIS_NULL = -9999.0  # a common DLIS absent-value sentinel, special only if declared
IMAGE_NDIM = 2


class FakeChannel:
    """Satisfies :class:`ChannelLike` without a DLIS file in sight."""

    def __init__(self, name: str, units: str, curves: np.ndarray) -> None:
        self.name = name
        self.units = units
        self._curves = curves

    def curves(self) -> np.ndarray:
        return self._curves


def make_raw(
    *, gaps: tuple[int, ...] = PAD_GAP_COLUMNS, no_data: float | None = None
) -> np.ndarray:
    """A small (depth, button) array with vertical pad gaps, as FMI really has."""
    rng = np.random.default_rng(0)
    raw = rng.uniform(1.0, 100.0, size=(ROWS, BUTTONS))
    raw[:, list(gaps)] = np.nan if no_data is None else no_data
    return raw


def make_image(**kwargs: object) -> FmiImage:
    raw = make_raw()
    image, azimuth, mask = assemble_image(raw)
    defaults: dict[str, object] = {
        "image": image,
        "depth_m": np.arange(ROWS) * FMI_SAMPLE_SPACING_M + 1800.0,
        "azimuth_deg": azimuth,
        "pad_mask": mask,
        "azimuth_reference": AzimuthReference.UNKNOWN,
    }
    defaults.update(kwargs)
    return FmiImage(**defaults)  # type: ignore[arg-type]


class TestFakeSatisfiesTheProtocol:
    def test_fake_channel_is_a_channel_like(self) -> None:
        channel = FakeChannel("FMI_DYN", "ohm.m", make_raw())
        assert isinstance(channel, ChannelLike)


class TestAssembleImage:
    def test_shapes_line_up(self) -> None:
        image, azimuth, mask = assemble_image(make_raw())
        assert image.shape == (ROWS, BUTTONS)
        assert azimuth.shape == (BUTTONS,)
        assert mask.shape == image.shape

    def test_pad_gaps_stay_nan_and_are_masked_out(self) -> None:
        image, _, mask = assemble_image(make_raw())
        for column in PAD_GAP_COLUMNS:
            assert np.all(np.isnan(image[:, column])), "a gap must never be filled"
            assert not mask[:, column].any()

    def test_measured_columns_are_masked_in(self) -> None:
        image, _, mask = assemble_image(make_raw())
        measured = [c for c in range(BUTTONS) if c not in PAD_GAP_COLUMNS]
        assert mask[:, measured].all()
        assert np.isfinite(image[:, measured]).all()

    def test_mask_and_finiteness_always_agree(self) -> None:
        image, _, mask = assemble_image(make_raw())
        assert np.array_equal(mask, np.isfinite(image))

    def test_a_declared_null_value_becomes_a_gap(self) -> None:
        image, _, mask = assemble_image(make_raw(no_data=DLIS_NULL), no_data=DLIS_NULL)
        for column in PAD_GAP_COLUMNS:
            assert np.all(np.isnan(image[:, column]))
            assert not mask[:, column].any()

    def test_an_undeclared_null_value_is_left_alone(self) -> None:
        # Guards against inventing nulls: -9999 is only special if the file says so.
        image, _, mask = assemble_image(make_raw(no_data=DLIS_NULL))
        assert mask.all()
        assert (image == DLIS_NULL).any()

    def test_default_azimuth_axis_spans_the_hole_evenly(self) -> None:
        _, azimuth, _ = assemble_image(make_raw())
        assert azimuth[0] == 0.0
        assert azimuth[-1] < FULL_TURN_DEG
        assert np.allclose(np.diff(azimuth), FULL_TURN_DEG / BUTTONS)

    def test_a_supplied_azimuth_axis_is_wrapped(self) -> None:
        supplied = np.linspace(-180.0, 180.0, BUTTONS, endpoint=False)
        _, azimuth, _ = assemble_image(make_raw(), azimuth_deg=supplied)
        assert np.all((azimuth >= 0.0) & (azimuth < FULL_TURN_DEG))

    def test_a_mismatched_azimuth_axis_is_rejected(self) -> None:
        with pytest.raises(DlisError, match="azimuth axis"):
            assemble_image(make_raw(), azimuth_deg=np.zeros(BUTTONS + 1))

    @pytest.mark.parametrize("shape", [(5,), (2, 3, 4)])
    def test_wrong_dimensionality_is_rejected(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(DlisError, match="2-D"):
            assemble_image(np.zeros(shape))

    def test_an_empty_array_is_rejected(self) -> None:
        with pytest.raises(DlisError, match="empty"):
            assemble_image(np.zeros((0, 8)))


class TestDepthUnits:
    def test_metres_pass_through(self) -> None:
        assert depth_to_metres([1.0, 2.0], "m").tolist() == [1.0, 2.0]

    def test_feet_are_converted(self) -> None:
        assert depth_to_metres([1.0], "ft")[0] == pytest.approx(FEET_TO_M)

    def test_tenths_of_an_inch_are_not_treated_as_inches(self) -> None:
        # DLIS's usual index unit. Reading it as inches scales every depth by 10.
        assert depth_to_metres([1.0], "0.1 in")[0] == pytest.approx(0.1 * INCH_TO_M)
        assert depth_to_metres([1.0], "in")[0] == pytest.approx(INCH_TO_M)

    @pytest.mark.parametrize("unit", ["M", " ft ", "Feet"])
    def test_unit_matching_ignores_case_and_padding(self, unit: str) -> None:
        assert depth_to_metres([1.0], unit).size == 1

    def test_an_unknown_unit_is_an_error_not_a_guess(self) -> None:
        with pytest.raises(DlisError, match="not one this reader knows"):
            depth_to_metres([1.0], "fathoms")


class TestFmiImageInvariants:
    def test_a_well_formed_image_is_accepted(self) -> None:
        image = make_image()
        assert image.image.shape == (ROWS, BUTTONS)
        assert image.azimuth_reference is AzimuthReference.UNKNOWN

    def test_coverage_counts_only_real_samples(self) -> None:
        expected = (BUTTONS - len(PAD_GAP_COLUMNS)) / BUTTONS
        assert make_image().coverage == pytest.approx(expected)

    def test_sample_spacing_is_the_median_step(self) -> None:
        assert make_image().sample_spacing_m == pytest.approx(FMI_SAMPLE_SPACING_M)

    def test_md_range_reads_off_the_ends(self) -> None:
        low, high = make_image().md_range_m
        assert low == pytest.approx(1800.0)
        assert high == pytest.approx(1800.0 + (ROWS - 1) * FMI_SAMPLE_SPACING_M)

    def test_a_mismatched_depth_axis_is_rejected(self) -> None:
        with pytest.raises(DlisError, match="depth axis"):
            make_image(depth_m=np.arange(ROWS + 3, dtype=float))

    def test_a_mismatched_mask_is_rejected(self) -> None:
        with pytest.raises(DlisError, match="pad mask"):
            make_image(pad_mask=np.ones((ROWS, BUTTONS + 1), dtype=bool))

    def test_depth_must_increase_downward(self) -> None:
        with pytest.raises(DlisError, match="increase downward"):
            make_image(depth_m=np.arange(ROWS, 0, -1, dtype=float))

    def test_repeated_depths_are_rejected(self) -> None:
        depths = np.arange(ROWS, dtype=float)
        depths[5] = depths[4]
        with pytest.raises(DlisError, match="increase downward"):
            make_image(depth_m=depths)

    def test_a_masked_sample_may_not_still_hold_a_value(self) -> None:
        # The invariant that keeps "never fill a pad gap" honest.
        image, _, mask = assemble_image(make_raw())
        mask[:, PAD_GAP_COLUMNS[0]] = False
        mask[0, 0] = False
        with pytest.raises(DlisError, match="pad gap but still carries a value"):
            make_image(image=image, pad_mask=mask)

    def test_a_single_row_strip_is_allowed(self) -> None:
        image, azimuth, mask = assemble_image(make_raw()[:1])
        strip = FmiImage(
            image=image,
            depth_m=np.array([1800.0]),
            azimuth_deg=azimuth,
            pad_mask=mask,
            azimuth_reference=AzimuthReference.NORTH,
        )
        assert strip.sample_spacing_m == 0.0


class TestCrop:
    def test_crop_is_half_open_and_keeps_the_axes(self) -> None:
        image = make_image()
        first_row, last_row = 5, 9
        start = 1800.0 + first_row * FMI_SAMPLE_SPACING_M
        stop = 1800.0 + last_row * FMI_SAMPLE_SPACING_M
        cropped = image.crop(start, stop)
        assert cropped.image.shape[0] == last_row - first_row
        assert cropped.depth_m[0] == pytest.approx(start)
        assert cropped.depth_m[-1] < stop
        assert np.array_equal(cropped.azimuth_deg, image.azimuth_deg)
        assert cropped.azimuth_reference is image.azimuth_reference

    def test_crop_keeps_the_gaps_as_gaps(self) -> None:
        cropped = make_image().crop(1800.0, 1800.0 + 5 * FMI_SAMPLE_SPACING_M)
        assert np.array_equal(cropped.pad_mask, np.isfinite(cropped.image))

    def test_an_empty_crop_says_what_the_strip_covers(self) -> None:
        with pytest.raises(DlisError, match="strip covers"):
            make_image().crop(9000.0, 9100.0)


class TestAzimuthReference:
    def test_the_three_references_are_distinct_strings(self) -> None:
        assert {r.value for r in AzimuthReference} == {"north", "highside", "unknown"}

    def test_the_reference_is_carried_not_inferred(self) -> None:
        # A guessed reference would silently rotate every orientation reported,
        # so it is a parameter the caller has to state.
        assert make_image(azimuth_reference=AzimuthReference.NORTH).azimuth_reference is (
            AzimuthReference.NORTH
        )


class TestReadFmi:
    def test_a_missing_file_is_a_plain_file_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_fmi(tmp_path / "nope.dlis")

    def test_a_non_dlis_file_is_rejected_clearly(self, tmp_path: Path) -> None:
        # dlisio's own error is a bare RuntimeError about envelope patterns and
        # does not name the file. MVP.md section 9 wants better than that.
        path = tmp_path / "not-really.dlis"
        path.write_bytes(b"this is not a DLIS file")
        with pytest.raises(DlisError, match="not-really.dlis is not readable as DLIS"):
            read_fmi(path)


class TestRealDlis:
    """Runs only once the gated archive is present and unpacked.

    These are the tests that could not exist until the 6.8 GB archive was
    downloaded; each one pins a behaviour the real file turned out to need.
    """

    def test_reads_an_image_with_axes_and_gaps(self, real_16a_image: FmiImage) -> None:
        image = real_16a_image
        assert image.image.ndim == IMAGE_NDIM
        assert image.depth_m.size == image.image.shape[0]
        assert 0.0 < image.coverage <= 1.0
        assert image.well.startswith("Forge 16A")

    def test_depth_increases_downward_even_though_the_log_runs_bottom_up(
        self, real_16a_image: FmiImage
    ) -> None:
        # The real 16A image is recorded coming out of the hole, so TDEP runs
        # from 3320 m back to 447 m. Depth increases downward by definition
        # here, so the reader flips it.
        image = real_16a_image
        assert np.all(np.diff(image.depth_m) > 0.0)
        low, high = image.md_range_m
        assert low < high

    def test_the_absent_value_becomes_a_pad_gap(self, real_16a_image: FmiImage) -> None:
        # The file does not declare one, so -999.25 is opt-in; without it those
        # samples would be read as an extreme resistivity.
        image = real_16a_image
        assert image.coverage < 1.0, "a real FMI has pad gaps"
        assert not np.any(image.image[image.pad_mask] == DLIS_ABSENT_VALUE)

    def test_the_depth_unit_is_tenths_of_an_inch_and_is_handled(
        self, real_16a_image: FmiImage
    ) -> None:
        image = real_16a_image
        # 0.1 in sampling: about 2.5 mm per row.
        assert image.sample_spacing_m == pytest.approx(0.1 * INCH_TO_M, rel=0.2)
