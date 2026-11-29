"""Tests for the LAS reader, the expert pick loaders and the class mapping (GE-0009).

The committed fixtures are a few kB cut from the real published files, so the
loaders are exercised in CI without the datasets. The tests that need the full
logs are marked and skip when the data is absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from dipnet.geometry import FULL_TURN_DEG, MAX_DIP_DEG, apparent_to_true
from dipnet.io.fixtures import IMAGE_5832_WINDOW_M
from dipnet.io.las import LasError, LasFile, read_las
from dipnet.io.picks import (
    FEET_TO_M,
    LABEL_MAP,
    WELL_LABELS,
    Pick,
    UnmappedLabelError,
    load_16a_picks,
    load_16b_picks,
    load_5832_picks,
    load_picks,
)
from dipnet.io.registry import repo_root
from ge_contract import UncertaintyRecord
from openpyxl import Workbook

from .conftest import requires_16a, requires_16b, requires_5832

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
# 58-32's calliper runs 8.6 to 11.5 in over the dip log, washouts included.
MAX_5832_HOLE_D_M = 0.3
MIN_INDUCED_DIP_RESIDUAL_DEG = 1.0
# 58-32 reproduces its true pair less tightly than 16B: the worst fixture row
# is 0.001 degrees, and over the whole log 2,071 of 2,074 natural picks sit
# inside half a degree (the other three are steep, above 75 degrees).
MAX_5832_FIXTURE_RESIDUAL_DEG = 1e-2
MAX_5832_LOG_RESIDUAL_DEG = 0.5
MIN_5832_SHARE_WITHIN = 0.998
FIXTURE_5832_PICKS = 5
FIXTURE_5832_EXCLUDED = {"MicroFault": 1, "Fault": 1}


def _true_attitude(pick: Pick) -> tuple[float, float]:
    """The pick's published apparent pair rotated into the earth frame.

    Every caller would otherwise repeat the same four narrowing asserts: the
    apparent fields are optional on :class:`Pick` because 16A does not publish
    them, but each test below reads picks from 16B, where they are always set.
    """
    assert pick.apparent_dip_deg is not None
    assert pick.apparent_azimuth_deg is not None
    assert pick.hole_deviation_deg is not None
    assert pick.hole_azimuth_deg is not None
    return apparent_to_true(
        pick.apparent_dip_deg,
        pick.apparent_azimuth_deg,
        pick.hole_deviation_deg,
        pick.hole_azimuth_deg,
    )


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
def las_5832(fixtures_dir: Path) -> Path:
    return fixtures_dir / "5832_picks_sample.las"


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
            assert pick.apparent_azimuth_deg is not None
            assert pick.hole_deviation_deg is not None
            assert pick.hole_azimuth_deg is not None
            dip, azimuth = _true_attitude(pick)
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


class TestLoad5832:
    def test_loads_the_fixture_with_both_exclusions_counted(self, las_5832: Path) -> None:
        table = load_5832_picks(las_5832)
        assert table.well == "58-32"
        assert len(table) == FIXTURE_5832_PICKS
        assert table.excluded == FIXTURE_5832_EXCLUDED

    def test_every_class_including_bed_boundary_is_present(self, las_5832: Path) -> None:
        classes = {pick.feature_type for pick in load_5832_picks(las_5832)}
        assert classes == {
            "bed_boundary",
            "conductive_fracture",
            "resistive_fracture",
            "induced_fracture",
        }

    def test_published_labels_are_kept_verbatim(self, las_5832: Path) -> None:
        labels = {pick.label for pick in load_5832_picks(las_5832)}
        assert "Conductive_Part_Resistive_Fracture" in labels

    def test_apparent_azimuth_is_stored_from_highside_not_north(self, las_5832: Path) -> None:
        """The check that proves the convention (docs/pick-conventions.md).

        58-32 publishes its apparent azimuth clockwise from north. The loader
        stores it from highside, so the same rotation as 16B's must reproduce
        the published true pair. Dip is checked for natural fractures only.
        """
        for pick in load_5832_picks(las_5832):
            dip, azimuth = _true_attitude(pick)
            delta = (azimuth - pick.azimuth_deg + 180.0) % 360.0 - 180.0
            if pick.feature_type != "induced_fracture":
                assert abs(delta) < MAX_5832_FIXTURE_RESIDUAL_DEG, pick.label
                assert dip == pytest.approx(pick.dip_deg, abs=MAX_5832_FIXTURE_RESIDUAL_DEG)

    def test_reading_the_apparent_azimuth_from_highside_would_be_wrong(
        self, las_5832: Path
    ) -> None:
        """The 16B reading, applied unconverted, misses - which is why it is converted."""
        las = read_las(las_5832)
        raw = las.floats("FMI_STAT_Azimuth")
        misses = []
        for pick, published in zip(load_5832_picks(las_5832), _kept_rows(las), strict=True):
            assert pick.apparent_dip_deg is not None
            assert pick.hole_deviation_deg is not None
            assert pick.hole_azimuth_deg is not None
            north = raw[published]
            assert north is not None
            _, azimuth = apparent_to_true(
                pick.apparent_dip_deg, north, pick.hole_deviation_deg, pick.hole_azimuth_deg
            )
            misses.append(abs((azimuth - pick.azimuth_deg + 180.0) % 360.0 - 180.0))
        assert max(misses) > 1.0

    def test_hole_diameter_is_in_metres(self, las_5832: Path) -> None:
        for pick in load_5832_picks(las_5832):
            assert pick.hole_diameter_m is not None
            assert MIN_HOLE_D_M < pick.hole_diameter_m < MAX_5832_HOLE_D_M

    def test_wrong_depth_unit_is_rejected(self, tmp_path: Path, las_5832: Path) -> None:
        text = las_5832.read_text().replace("TDEP               .ft ", "TDEP               .m  ")
        path = tmp_path / "metres.las"
        path.write_text(text)
        with pytest.raises(ValueError, match="expected 'ft'"):
            load_5832_picks(path)

    def test_a_pick_becomes_a_valid_plane(self, las_5832: Path) -> None:
        for pick in load_5832_picks(las_5832):
            plane = pick.as_plane()
            assert plane.dip_deg < MAX_DIP_DEG
            assert 0.0 <= plane.azimuth_deg < FULL_TURN_DEG


def _kept_rows(las: LasFile) -> list[int]:
    """Row indices of the fixture's picks that the loader keeps, in order."""
    return [
        index
        for index, label in enumerate(las.strings("Type"))
        if LABEL_MAP[" ".join(label.replace("_", " ").split()).lower()] is not None
    ]


class TestWellLabels:
    def test_every_well_label_is_in_the_map_and_every_map_key_has_a_well(self) -> None:
        listed = set().union(*WELL_LABELS.values())
        assert listed == set(LABEL_MAP)

    @pytest.mark.parametrize(
        ("well", "fixture", "loader"),
        [
            ("16A(78)-32", "16a_picks_sample.xlsx", load_16a_picks),
            ("16B(78)-32", "16b_picks_head.las", load_16b_picks),
            ("58-32", "5832_picks_sample.las", load_5832_picks),
        ],
    )
    def test_every_label_a_well_publishes_is_listed_for_it(
        self, fixtures_dir: Path, well: str, fixture: str, loader: Any
    ) -> None:
        table = loader(fixtures_dir / fixture)
        seen = {" ".join(p.label.replace("_", " ").split()).lower() for p in table}
        seen |= {" ".join(k.replace("_", " ").split()).lower() for k in table.excluded}
        assert seen <= WELL_LABELS[well]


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
    """The approved splits must stay consistent with the data they describe."""

    def test_splits_file_parses_and_records_its_approval(self) -> None:
        text = SPLITS_PATH.read_text(encoding="utf-8")
        assert "STATUS: APPROVED" in text, (
            "Steven approved these splits in GE-0045; losing the line loses the "
            "record that the boundaries were signed off before any training run"
        )
        assert "STATUS: DRAFT" not in text
        splits = yaml.safe_load(text)
        assert set(splits) == {"train", "fine_tune", "test", "validation", "observed"}

    def test_labelled_training_depth_never_touches_a_test_well(self) -> None:
        """ADR 0005 added 58-32's labels; 16A and 16B must stay out of training."""
        splits = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))
        train = splits["train"]
        assert train["synthetic"] is True
        test_wells = {splits["test"]["primary"]["well"], splits["test"]["cross_well"]["well"]}
        assert set(train["labelled"]).isdisjoint(test_wells)

    def test_the_validation_block_is_withheld_from_training(self) -> None:
        splits = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))
        for well, intervals in splits["train"]["labelled"].items():
            low, high = splits["validation"][well]
            for start, stop in intervals:
                assert stop <= low or start >= high, (well, start, stop)

    def test_finetune_config_names_exactly_the_split_file_intervals(self) -> None:
        splits = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))
        tuning = yaml.safe_load(
            (repo_root() / "configs" / "finetune.yaml").read_text(encoding="utf-8")
        )["wells"]
        assert set(tuning) == set(splits["train"]["labelled"])
        for well, spec in tuning.items():
            assert spec["train_m"] == splits["train"]["labelled"][well]
            assert spec["validation_m"] == splits["validation"][well]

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
            _, azimuth = _true_attitude(pick)
            worst = max(worst, abs((azimuth - pick.azimuth_deg + 180.0) % 360.0 - 180.0))
        assert worst < MAX_ORIENTATION_RESIDUAL_DEG, worst

    def test_the_dip_convention_holds_for_every_natural_fracture(self) -> None:
        worst = 0.0
        for pick in load_picks("16B(78)-32"):
            if pick.feature_type == "induced_fracture":
                continue
            dip, _ = _true_attitude(pick)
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
            dip, _ = _true_attitude(pick)
            residuals.append(abs(dip - pick.dip_deg))
        assert min(residuals) > MIN_INDUCED_DIP_RESIDUAL_DEG, (
            "if these now agree, the log changed; update the doc"
        )


class TestLoadPicks:
    def test_unknown_well_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="no pick loader"):
            load_picks("42-7")


@requires_5832
class TestReal5832:
    def test_loads_the_published_log(self) -> None:
        table = load_picks("58-32")
        observed = yaml.safe_load(SPLITS_PATH.read_text(encoding="utf-8"))["observed"]["58-32"]
        assert len(table) == observed["usable_picks"]
        assert table.excluded == observed["excluded"]
        low, high = table.md_range_m
        assert (round(low, 1), round(high, 1)) == tuple(observed["md_range_m"])

    def test_has_bed_boundaries_and_all_lie_above_the_run_3_image(self) -> None:
        """The only real bed-boundary labels, and all in the sediment cover.

        Experiment 09 measures 58-32's run 3 as granite; this is what entitles
        it to (`experiments/09_domain_gap.py` `GRANITE_WELLS`).
        """
        beds = load_picks("58-32").of_type("bed_boundary")
        assert beds
        assert max(pick.md_m for pick in beds) < IMAGE_5832_WINDOW_M[0]

    def test_the_convention_holds_for_almost_every_natural_pick(self) -> None:
        residuals = []
        for pick in load_picks("58-32"):
            if pick.feature_type == "induced_fracture":
                continue
            dip, azimuth = _true_attitude(pick)
            delta = abs((azimuth - pick.azimuth_deg + 180.0) % 360.0 - 180.0)
            residuals.append(max(abs(dip - pick.dip_deg), delta))
        within = sum(r < MAX_5832_LOG_RESIDUAL_DEG for r in residuals) / len(residuals)
        assert within >= MIN_5832_SHARE_WITHIN, within
