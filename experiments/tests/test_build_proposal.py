"""The proposal's figures come from `docs/results.md`, not from memory (GE-0039).

The proposal is the program's most outward-facing document, and it drifted:
five hard-coded figures that had each been true once, four understating the
baseline and one flattering it. The fix is that the numbers are read at build
time, so what is tested here is that they still are - a future edit that pastes
a figure back in fails this file.
"""

from __future__ import annotations

import dataclasses
import datetime as dt

import pytest
from build_proposal import REAL_RUN, SYNTHETIC_RUN, baseline_rows, figures_as_of
from dipnet.eval.results import RecordedRow, read_result

ROW = RecordedRow(
    name="test-run",
    well="synthetic",
    frame="borehole",
    tolerance_m=0.2,
    precision=0.613,
    recall=0.906,
    f1=0.731,
    orientation_within_10_deg=0.552,
    orientation_median_deg=6.6,
    orientation_p90_deg=80.4,
    type_accuracy=0.414,
    calibration_error=0.089,
    n_matched=87,
    n_expert=96,
)


def rendered(row: RecordedRow) -> str:
    return " ".join(" ".join(cells) for cells in baseline_rows(row))


class TestBaselineTable:
    def test_every_figure_comes_from_the_row(self) -> None:
        text = rendered(ROW)
        for figure in ("0.731", "0.613", "0.906", "6.6", "80.4", "0.414", "0.089", "87", "96"):
            assert figure in text

    def test_no_stale_figure_survives(self) -> None:
        """The figures GE-0039 found in the document, none of them current."""
        text = rendered(ROW)
        for stale in ("0.776", "0.691", "0.885", "30.9", "0.400", "0.269", "0.630"):
            assert stale not in text

    def test_the_tolerance_is_the_one_the_row_was_scored_at(self) -> None:
        """GE-0029 replaced the inherited +/-0.3 m with a measured +/-0.2 m."""
        heading = baseline_rows(ROW)[0][0]
        assert "+/- 0.2 m" in heading
        assert "0.3" not in heading

    def test_a_rescored_row_moves_every_figure_with_it(self) -> None:
        """The property that makes drift impossible, stated as a test."""
        rescored = dataclasses.replace(ROW, f1=0.5, orientation_median_deg=44.4)
        text = rendered(rescored)
        assert "0.500" in text
        assert "44.4" in text
        assert "0.731" not in text

    def test_an_unmeasured_metric_is_not_printed_as_a_number(self) -> None:
        """`n/a` in the document means not measurable, which is not zero."""
        blank = dataclasses.replace(
            ROW,
            orientation_within_10_deg=None,
            orientation_median_deg=None,
            orientation_p90_deg=None,
            type_accuracy=None,
            calibration_error=None,
        )
        text = rendered(blank)
        assert "not measurable" in text
        assert "0.000" not in text


class TestFiguresAsOf:
    def test_the_stamp_carries_the_date(self) -> None:
        assert figures_as_of(dt.date(2026, 11, 25)) == (
            "Figures as of 25 November 2026, read from docs/results.md at build time."
        )

    def test_the_stamp_names_where_the_figures_came_from(self) -> None:
        """A copy already sent is reconcilable only if it says what it quotes."""
        assert "docs/results.md" in figures_as_of(dt.date(2026, 11, 25))


class TestTheRunsItQuotes:
    @pytest.mark.parametrize("name", [SYNTHETIC_RUN, REAL_RUN])
    def test_each_quoted_run_is_recorded(self, name: str) -> None:
        """The document cannot build at all if a run it quotes is not in the table."""
        assert read_result(name).name == name

    def test_the_real_row_is_the_well_not_the_fixture_window(self) -> None:
        """The one figure that flattered: a 5 m window read as the whole well."""
        assert read_result(REAL_RUN).well == "16A(78)-32"
