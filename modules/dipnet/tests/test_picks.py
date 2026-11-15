"""Tests for the LAS reader, the expert pick loaders and the class mapping (GE-0009).

The committed fixtures are a few kB cut from the real published files, so the
loaders are exercised in CI without the datasets. The tests that need the full
logs are marked and skip when the data is absent.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from dipnet.geometry import FULL_TURN_DEG, MAX_DIP_DEG
from dipnet.io.las import LasError, read_las
from dipnet.io.picks import (
    FEET_TO_M,
    LABEL_MAP,
    Pick,
    UnmappedLabelError,
    load_16a_picks,
    load_16b_picks,
    load_picks,
)
from dipnet.io.registry import repo_root
from ge_contract import UncertaintyRecord
from openpyxl import Workbook

from .conftest import requires_16a, requires_16b

SPLITS_PATH = repo_root() / "configs" / "splits.yaml"

# Row 4 of the real 16B log, which is the one induced fracture in the fixture.
FIXTURE_16B_ROWS = 9
FIXTURE_16A_ROWS = 6
MAX_ORIENTATION_RESIDUAL_DEG = 1e-3
LAS_NULL = -9999.0
FEET_TO_M_EXACT = 0.3048
# Both wells' logged intervals sit inside this depth window, in metres MD.
SHALLOWEST_M, DEEPEST_M = 1000.0, 4000.0
# 16B was drilled with a 9.5 in bit, so the calliper reads about 0.24 m.
MIN_HOLE_D_M, MAX_HOLE_D_M = 0.2, 0.25
MIN_INDUCED_DIP_RESIDUAL_DEG = 1.0


def write_16a_workbook(path: Path, rows: list[list[object]], *, header: bool = True) -> Path:
    """Write a 16A-shaped spreadsheet. Used to drive the loader's error paths."""
    workbook = Workbook()
    sheet = workbook.create_sheet("Sheet1", 0)
    if header:
        sheet.append(["MD", "TVD", "Azimuth", "Dip Direction", "Dip", "Type"])
    for row in rows:
        sheet.append(row)
    workbook.save(path)
    return path


@pytest.fixture
def las_16b(fixtures_dir: Path) -> Path:
    return fixtures_dir / "16b_picks_head.las"


@pytest.fixture
def xlsx_16a(fixtures_dir: Path) -> Path:
    return fixtures_dir / "16a_picks_sample.xlsx"


class TestLasReader:
    def test_reads_header_curves_and_data(self, las_16b: Path) -> None:
        las = read_las(las_16b)
        assert las.well["WELL"] == "FORGE 16B (78)-32"
        assert las.units["STRT"] == "ft"
        assert las.curve_names[:3] == ["MD", "AvgCali", "Azimuth"]
        assert len(las.rows) == FIXTURE_16B_ROWS

    def test_quoted_type_column_is_kept_as_text(self, las_16b: Path) -> None:
        types = read_las(las_16b).strings("Type")
        assert "Conductive Continuous Fracture" in types
        assert "Tensile Drilling Induced Fracture" in types

    def test_null_sentinel_becomes_none(self, las_16b: Path) -> None:
        las = read_las(las_16b)
        assert las.null_value == LAS_NULL
        induced = las.floats("Induced_Fracture_Azimuth_TOH")
        assert any(value is None for value in induced), "the -9999s should be None"
        assert all(value != las.null_value for value in induced if value is not None)

    def test_unknown_curve_names_the_alternatives(self, las_16b: Path) -> None:
        with pytest.raises(LasError, match="no curve 'Nope'"):
            read_las(las_16b).column("Nope")

    def test_text_column_read_as_numbers_is_rejected(self, las_16b: Path) -> None:
        with pytest.raises(LasError, match="holds text"):
            read_las(las_16b).floats("Type")

    def test_wrapped_las_is_rejected(self, tmp_path: Path, las_16b: Path) -> None:
        text = las_16b.read_text().replace(
            "WRAP              .         NO", "WRAP              .         YES"
        )
        path = tmp_path / "wrapped.las"
        path.write_text(text)
        with pytest.raises(LasError, match="wrapped"):
            read_las(path)

    def test_column_count_mismatch_is_rejected(self, tmp_path: Path, las_16b: Path) -> None:
        lines = las_16b.read_text().splitlines(keepends=True)
        lines.append("1.0 2.0\n")
        path = tmp_path / "ragged.las"
        path.write_text("".join(lines))
        with pytest.raises(LasError, match="curves declared"):
            read_las(path)

    def test_missing_curve_section_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bare.las"
        path.write_text("~Version\n VERS . 3.0 : x\n")
        with pytest.raises(LasError, match="no ~Curve"):
            read_las(path)


class TestLabelMap:
    def test_every_class_is_one_of_the_contract_four(self) -> None:
        allowed = {
            "bed_boundary",
            "conductive_fracture",
            "resistive_fracture",
            "induced_fracture",
            None,
        }
        assert set(LABEL_MAP.values()) <= allowed

    def test_keys_are_lowercase_and_single_spaced(self) -> None:
        for key in LABEL_MAP:
            assert key == " ".join(key.split()).lower()

    def test_an_unknown_label_raises_rather_than_defaulting(self, tmp_path: Path) -> None:
        path = write_16a_workbook(
            tmp_path / "unknown.xlsx", [[5000.0, 4990.0, 100.0, None, 45.0, "Stylolite"]]
        )
        with pytest.raises(UnmappedLabelError, match="Stylolite"):
            load_16a_picks(path)

    def test_label_matching_ignores_case_and_spacing(self, tmp_path: Path) -> None:
        path = write_16a_workbook(
            tmp_path / "messy.xlsx",
            [[5000.0, 4990.0, 100.0, None, 45.0, "  CONDUCTIVE   fracture "]],
        )
        assert load_16a_picks(path).picks[0].feature_type == "conductive_fracture"


class TestLoad16A:
    def test_loads_the_fixture_and_excludes_by_name(self, xlsx_16a: Path) -> None:
        table = load_16a_picks(xlsx_16a)
        assert table.well == "16A(78)-32"
        assert set(table.excluded) == {"Fault", "True Vertical Feature"}
        assert len(table) == FIXTURE_16A_ROWS - len(table.excluded)

    def test_depths_are_converted_from_feet(self, xlsx_16a: Path) -> None:
        table = load_16a_picks(xlsx_16a)
        # The FORGE logs are in feet; nothing downstream should ever see feet.
        assert all(SHALLOWEST_M < pick.md_m < DEEPEST_M for pick in table)
        assert FEET_TO_M == FEET_TO_M_EXACT

    def test_picks_are_sorted_by_depth(self, xlsx_16a: Path) -> None:
        depths = [pick.md_m for pick in load_16a_picks(xlsx_16a)]
        assert depths == sorted(depths)

    def test_unexpected_columns_are_rejected(self, tmp_path: Path) -> None:
        path = write_16a_workbook(
            tmp_path / "wrong.xlsx", [["Depth", "Dip", "Azimuth"]], header=False
        )
        with pytest.raises(ValueError, match="expected columns"):
            load_16a_picks(path)

    def test_a_pick_missing_its_orientation_is_an_error_not_a_guess(self, tmp_path: Path) -> None:
        path = write_16a_workbook(
            tmp_path / "noazi.xlsx", [[5000.0, 4990.0, None, None, 45.0, "Resistive fracture"]]
        )
        with pytest.raises(ValueError, match="missing"):
            load_16a_picks(path)

    def test_a_non_numeric_cell_is_rejected(self, tmp_path: Path) -> None:
        path = write_16a_workbook(
            tmp_path / "text.xlsx", [[5000.0, 4990.0, "N30E", None, 45.0, "Resistive fracture"]]
        )
        with pytest.raises(ValueError, match="not a number"):
            load_16a_picks(path)


class TestLoad16B:
    def test_loads_the_fixture(self, las_16b: Path) -> None:
        table = load_16b_picks(las_16b)
        assert table.well == "16B(78)-32"
        assert len(table) == FIXTURE_16B_ROWS
        assert table.excluded == {}

    def test_keeps_the_apparent_pair_and_the_hole_geometry(self, las_16b: Path) -> None:
        pick = load_16b_picks(las_16b).picks[0]
        assert pick.apparent_dip_deg is not None
        assert pick.apparent_azimuth_deg is not None
        assert pick.hole_deviation_deg is not None
        assert pick.hole_azimuth_deg is not None
        # AvgCali is in inches; the hole diameter must come out in metres.
        assert pick.hole_diameter_m is not None
        assert MIN_HOLE_D_M < pick.hole_diameter_m < MAX_HOLE_D_M

    def test_apparent_and_true_orientations_agree_under_the_highside_rotation(
        self, las_16b: Path
    ) -> None:
        """The check that proves the convention (docs/pick-conventions.md).

        Rotating the apparent pole out of the borehole frame must reproduce the
        published true orientation. If this fails, the azimuth reference has
        changed and every orientation number downstream is wrong.

        Dip is only checked for natural fractures: the induced picks carry a
        different quantity in the apparent-dip column (see the doc).
        """
        for pick in load_16b_picks(las_16b):
            assert pick.apparent_dip_deg is not None
            dip, azimuth = _rotate_to_earth(
                pick.apparent_dip_deg,
                pick.apparent_azimuth_deg,
                pick.hole_deviation_deg,
                pick.hole_azimuth_deg,
            )
            delta = (azimuth - pick.azimuth_deg + 180.0) % 360.0 - 180.0
            assert abs(delta) < MAX_ORIENTATION_RESIDUAL_DEG, pick.label
            if pick.feature_type != "induced_fracture":
                assert dip == pytest.approx(pick.dip_deg, abs=MAX_ORIENTATION_RESIDUAL_DEG)

    def test_wrong_depth_unit_is_rejected(self, tmp_path: Path, las_16b: Path) -> None:
        text = las_16b.read_text().replace("MD                 .ft ", "MD                 .m  ")
        path = tmp_path / "metres.las"
        path.write_text(text)
        with pytest.raises(ValueError, match="expected 'ft'"):
            load_16b_picks(path)


def _rotate_to_earth(
    apparent_dip_deg: float,
    apparent_azimuth_deg: float | None,
    deviation_deg: float | None,
    hole_azimuth_deg: float | None,
) -> tuple[float, float]:
    """Apparent (borehole-frame, azimuth from highside) -> true (earth-frame)."""
    assert apparent_azimuth_deg is not None
    assert deviation_deg is not None and hole_azimuth_deg is not None
    deviation, hole_azimuth = math.radians(deviation_deg), math.radians(hole_azimuth_deg)
    axis = np.array(
        [
            math.sin(deviation) * math.cos(hole_azimuth),
            math.sin(deviation) * math.sin(hole_azimuth),
            math.cos(deviation),
        ]
    )
    up = np.array([0.0, 0.0, -1.0])
    highside = up - float(np.dot(up, axis)) * axis
    highside /= float(np.linalg.norm(highside))
    across = np.cross(axis, highside)

    dip, azimuth = math.radians(apparent_dip_deg), math.radians(apparent_azimuth_deg)
    local = (
        math.sin(dip) * math.cos(azimuth),
        math.sin(dip) * math.sin(azimuth),
        -math.cos(dip),
    )
    normal = local[0] * highside + local[1] * across + local[2] * axis
    if normal[2] > 0.0:  # fold to the upward pole, so the azimuth is the dip azimuth
        normal = -normal
    true_dip = math.degrees(math.acos(min(1.0, abs(float(normal[2])))))
    true_azimuth = math.degrees(math.atan2(float(normal[1]), float(normal[0]))) % 360.0
    return true_dip, true_azimuth


class TestContractIntegration:
    def test_a_pick_becomes_a_valid_contract_record(self, las_16b: Path) -> None:
        records = load_16b_picks(las_16b).as_records()
        assert all(isinstance(record, UncertaintyRecord) for record in records)
        first = records[0]
        assert first.quantity == "dip_pick"
        assert first.confidence == 1.0
        assert first.where.well == "16B(78)-32"

    def test_a_pick_becomes_a_valid_plane(self, las_16b: Path) -> None:
        for pick in load_16b_picks(las_16b):
            plane = pick.as_plane()
            assert plane.dip_deg < MAX_DIP_DEG
            assert 0.0 <= plane.azimuth_deg < FULL_TURN_DEG

    def test_near_vertical_dips_are_pulled_just_below_vertical(self) -> None:
        pick = Pick(
            well="x",
            md_m=100.0,
            dip_deg=90.0,
            azimuth_deg=0.0,
            label="Resistive fracture",
            feature_type="resistive_fracture",
        )
        # Constructed through the loader's clamp in practice; check the plane is
        # still buildable, since tan(90) is unbounded.
        assert pick.dip_deg == MAX_DIP_DEG
        with pytest.raises(ValueError, match="dip"):
            pick.as_plane()


class TestDepthBlocks:
    def test_in_depth_range_is_half_open(self, las_16b: Path) -> None:
        table = load_16b_picks(las_16b)
        start, stop = table.md_range_m
        assert table.in_depth_range(start, stop)[0].md_m == start
        assert all(pick.md_m < stop for pick in table.in_depth_range(start, stop))
        assert table.picks[-1] not in table.in_depth_range(start, stop)


class TestSplits:
    """The draft splits must stay consistent with the data they describe."""

    def test_splits_file_parses_and_is_marked_draft(self) -> None:
        text = SPLITS_PATH.read_text(encoding="utf-8")
        assert "DRAFT" in text, "the splits must stay flagged until Steven approves them"
        splits = yaml.safe_load(text)
        assert set(splits) == {"train", "fine_tune", "test", "observed"}

    def test_training_uses_no_labelled_real_depth(self) -> None:
        train = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))["train"]
        assert train["synthetic"] is True
        assert "labelled_wells" not in train

    def test_the_fine_tune_block_is_excluded_from_the_test_set(self) -> None:
        splits = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))
        block = (splits["fine_tune"]["md_start_m"], splits["fine_tune"]["md_stop_m"])
        assert splits["test"]["primary"]["well"] == splits["fine_tune"]["well"]
        assert tuple(splits["test"]["primary"]["exclude_md_range_m"]) == block

    def test_label_efficiency_stops_are_nested_prefixes_of_the_block(self) -> None:
        fine_tune = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))["fine_tune"]
        stops = fine_tune["label_efficiency_md_stops_m"]
        assert stops == sorted(stops)
        assert stops[0] == fine_tune["md_start_m"]
        assert stops[-1] == fine_tune["md_stop_m"]

    def test_no_split_is_random(self) -> None:
        # MVP.md section 4: splitting randomly leaks neighbouring image rows.
        text = SPLITS_PATH.read_text(encoding="utf-8").lower()
        assert "random" in text, "the file should say why it is not random"
        assert "seed" not in text


@requires_16a
class TestReal16A:
    def test_loads_the_published_log(self) -> None:
        table = load_picks("16A(78)-32")
        splits = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))
        observed = splits["observed"]["16A(78)-32"]
        assert len(table) == observed["usable_picks"]
        assert table.excluded == observed["excluded"]
        low, high = table.md_range_m
        assert (round(low, 1), round(high, 1)) == tuple(observed["md_range_m"])

    def test_no_bed_boundaries_exist_in_granite(self) -> None:
        # Recorded as a test because it constrains what can be reported.
        assert load_picks("16A(78)-32").of_type("bed_boundary") == ()

    def test_the_fine_tune_block_covers_all_three_observed_classes(self) -> None:
        splits = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))["fine_tune"]
        block = load_picks("16A(78)-32").in_depth_range(splits["md_start_m"], splits["md_stop_m"])
        assert {pick.feature_type for pick in block} == {
            "conductive_fracture",
            "resistive_fracture",
            "induced_fracture",
        }

    def test_every_label_efficiency_prefix_has_picks(self) -> None:
        fine_tune = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))["fine_tune"]
        table = load_picks("16A(78)-32")
        for stop in fine_tune["label_efficiency_md_stops_m"][1:]:
            assert table.in_depth_range(fine_tune["md_start_m"], stop), stop


@requires_16b
class TestReal16B:
    def test_loads_the_published_log(self) -> None:
        table = load_picks("16B(78)-32")
        observed = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))["observed"]["16B(78)-32"]
        assert len(table) == observed["usable_picks"]
        low, high = table.md_range_m
        assert (round(low, 1), round(high, 1)) == tuple(observed["md_range_m"])

    def test_has_no_resistive_fractures(self) -> None:
        # So the resistive class is testable on 16A only.
        assert load_picks("16B(78)-32").of_type("resistive_fracture") == ()

    def test_the_azimuth_convention_holds_across_every_published_row(self) -> None:
        worst = 0.0
        for pick in load_picks("16B(78)-32"):
            assert pick.apparent_dip_deg is not None
            _, azimuth = _rotate_to_earth(
                pick.apparent_dip_deg,
                pick.apparent_azimuth_deg,
                pick.hole_deviation_deg,
                pick.hole_azimuth_deg,
            )
            worst = max(worst, abs((azimuth - pick.azimuth_deg + 180.0) % 360.0 - 180.0))
        assert worst < MAX_ORIENTATION_RESIDUAL_DEG, worst

    def test_the_dip_convention_holds_for_every_natural_fracture(self) -> None:
        worst = 0.0
        for pick in load_picks("16B(78)-32"):
            if pick.feature_type == "induced_fracture":
                continue
            assert pick.apparent_dip_deg is not None
            dip, _ = _rotate_to_earth(
                pick.apparent_dip_deg,
                pick.apparent_azimuth_deg,
                pick.hole_deviation_deg,
                pick.hole_azimuth_deg,
            )
            worst = max(worst, abs(dip - pick.dip_deg))
        assert worst < MAX_ORIENTATION_RESIDUAL_DEG, worst

    def test_induced_picks_do_not_carry_a_usable_apparent_dip(self) -> None:
        """Recorded so GE-0010 does not try to draw them from the apparent pair.

        Their `TBI_DYN_TOH_Final_DipHeight` is null too, which is consistent: a
        vertical fracture has no finite sinusoid height on the image.
        """
        induced = load_picks("16B(78)-32").of_type("induced_fracture")
        assert induced
        residuals = []
        for pick in induced:
            assert pick.apparent_dip_deg is not None
            dip, _ = _rotate_to_earth(
                pick.apparent_dip_deg,
                pick.apparent_azimuth_deg,
                pick.hole_deviation_deg,
                pick.hole_azimuth_deg,
            )
            residuals.append(abs(dip - pick.dip_deg))
        assert min(residuals) > MIN_INDUCED_DIP_RESIDUAL_DEG, (
            "if these now agree, the log changed; update the doc"
        )


class TestLoadPicks:
    def test_unknown_well_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="no pick loader"):
            load_picks("42-7")
