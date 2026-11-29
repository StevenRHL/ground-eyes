"""The class-mapping table in `docs/pick-conventions.md`, asserted (GE-0037).

The table publishes a per-label count for both wells and says exclusions are
"counted and reported, never silently dropped". Nothing checked it. A publisher
revising a log would have left a committed document stating counts the loader
no longer produces, with nothing failing.

The counts are **parsed out of the document** rather than restated here. A test
that hard-coded them would pass while the document said something else, which
is the failure it is supposed to prevent: what is under test is the agreement
between the document and the data, so the document has to be one of the two
inputs.

These counts are not an MVP.md section 11 matter. They describe the inventory
of the input, not a measured result, so they belong in a committed document
rather than in `docs/results.md` - but a document asserting numbers still needs
a test behind it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import pytest
from dipnet.io.picks import WELL_16A, WELL_16B, WELL_5832, PickTable, load_picks
from dipnet.io.registry import repo_root

from .conftest import requires_16a, requires_16b, requires_5832

CONVENTIONS_PATH = repo_root() / "docs" / "pick-conventions.md"

TABLE_HEADER = "| Published label | Well | Count | DipNet class |"

EXCLUDED = "excluded"
"""What the document's "DipNet class" column says for a label that is dropped."""

WELLS = {"16A": WELL_16A, "16B": WELL_16B, "58-32": WELL_5832}

_ROW = re.compile(
    r"^\|\s*`(?P<label>[^`]+)`\s*\|\s*(?P<well>\S+)\s*\|\s*(?P<count>[\d,]+)\s*\|\s*"
    r"(?P<mapped>`[^`]+`|excluded)\s*\|$"
)


@dataclass(frozen=True)
class Published:
    """One row of the document's class-mapping table."""

    label: str
    well: str
    count: int
    mapped: str | None
    """The DipNet class, or ``None`` where the document says ``excluded``."""

    @property
    def key(self) -> str:
        """Normalised the way `dipnet.io.picks._map_label` normalises."""
        return _normalise(self.label)


def _normalise(label: str) -> str:
    """As `dipnet.io.picks._map_label` reads a label: underscores are spaces."""
    return " ".join(label.replace("_", " ").split()).lower()


def published_rows() -> tuple[Published, ...]:
    """The table, read out of the committed document."""
    lines = CONVENTIONS_PATH.read_text(encoding="utf-8").splitlines()
    start = lines.index(TABLE_HEADER)
    rows: list[Published] = []
    for line in lines[start + 2 :]:
        match = _ROW.match(line.strip())
        if match is None:
            break
        mapped = match["mapped"]
        rows.append(
            Published(
                label=match["label"],
                well=WELLS[match["well"]],
                count=int(match["count"].replace(",", "")),
                mapped=None if mapped == EXCLUDED else mapped.strip("`"),
            )
        )
    return tuple(rows)


ROWS = published_rows()


def rows_for(well: str) -> tuple[Published, ...]:
    return tuple(row for row in ROWS if row.well == well)


def counted(table: PickTable) -> Counter[str]:
    """Included picks per published label, normalised like the loader's map."""
    return Counter(_normalise(pick.label) for pick in table)


class TestTheDocumentParses:
    """If the table stops being readable, every test below silently passes."""

    def test_the_table_was_found(self) -> None:
        assert ROWS, f"no class-mapping table in {CONVENTIONS_PATH.name}"

    def test_every_loaded_well_appears(self) -> None:
        assert {row.well for row in ROWS} == {WELL_16A, WELL_16B, WELL_5832}

    def test_it_holds_both_mapped_and_excluded_labels(self) -> None:
        """The claim being protected is about exclusions, so one must be there."""
        assert any(row.mapped is None for row in ROWS)
        assert any(row.mapped is not None for row in ROWS)


@pytest.fixture(scope="module")
def table_16a() -> PickTable:
    return load_picks(WELL_16A)


@pytest.fixture(scope="module")
def table_16b() -> PickTable:
    return load_picks(WELL_16B)


@pytest.fixture(scope="module")
def table_5832() -> PickTable:
    return load_picks(WELL_5832)


@requires_16a
class TestWell16A:
    @pytest.fixture(autouse=True)
    def table(self, table_16a: PickTable) -> PickTable:
        return table_16a

    def test_every_published_count_matches_the_loader(self, table: PickTable) -> None:
        seen = counted(table)
        for row in rows_for(WELL_16A):
            if row.mapped is None:
                continue
            assert seen[row.key] == row.count, f"{row.label}: document says {row.count}"

    def test_every_label_maps_to_the_class_the_document_states(self, table: PickTable) -> None:
        by_key = {_normalise(pick.label): pick for pick in table}
        for row in rows_for(WELL_16A):
            if row.mapped is None:
                continue
            assert by_key[row.key].feature_type == row.mapped

    def test_exclusions_are_counted_by_name(self, table: PickTable) -> None:
        """`True Vertical Feature` and `Fault`: reported, never silently dropped."""
        expected = {row.label: row.count for row in rows_for(WELL_16A) if row.mapped is None}
        assert expected, "16A should publish at least one excluded label"
        assert table.excluded == expected

    def test_the_counts_account_for_every_row_in_the_log(self, table: PickTable) -> None:
        """Included plus excluded is the whole log, so nothing is unaccounted for."""
        published = sum(row.count for row in rows_for(WELL_16A))
        assert len(table) + sum(table.excluded.values()) == published


@requires_16b
class TestWell16B:
    @pytest.fixture(autouse=True)
    def table(self, table_16b: PickTable) -> PickTable:
        return table_16b

    def test_every_published_count_matches_the_loader(self, table: PickTable) -> None:
        seen = counted(table)
        for row in rows_for(WELL_16B):
            if row.mapped is None:
                continue
            assert seen[row.key] == row.count, f"{row.label}: document says {row.count}"

    def test_every_label_maps_to_the_class_the_document_states(self, table: PickTable) -> None:
        by_key = {_normalise(pick.label): pick for pick in table}
        for row in rows_for(WELL_16B):
            if row.mapped is None:
                continue
            assert by_key[row.key].feature_type == row.mapped

    def test_nothing_is_excluded_on_16b(self, table: PickTable) -> None:
        """The document lists no excluded label for 16B, so the loader must drop none."""
        assert [row for row in rows_for(WELL_16B) if row.mapped is None] == []
        assert table.excluded == {}

    def test_the_counts_account_for_every_row_in_the_log(self, table: PickTable) -> None:
        published = sum(row.count for row in rows_for(WELL_16B))
        assert len(table) + sum(table.excluded.values()) == published


@requires_5832
class TestWell5832:
    @pytest.fixture(autouse=True)
    def table(self, table_5832: PickTable) -> PickTable:
        return table_5832

    def test_every_published_count_matches_the_loader(self, table: PickTable) -> None:
        seen = counted(table)
        for row in rows_for(WELL_5832):
            if row.mapped is None:
                continue
            assert seen[row.key] == row.count, f"{row.label}: document says {row.count}"

    def test_every_label_maps_to_the_class_the_document_states(self, table: PickTable) -> None:
        by_key = {_normalise(pick.label): pick for pick in table}
        for row in rows_for(WELL_5832):
            if row.mapped is None:
                continue
            assert by_key[row.key].feature_type == row.mapped

    def test_exclusions_are_counted_by_name(self, table: PickTable) -> None:
        """`MicroFault` and `Fault`: reported, never silently dropped."""
        expected = {row.label: row.count for row in rows_for(WELL_5832) if row.mapped is None}
        assert expected, "58-32 should publish at least one excluded label"
        assert table.excluded == expected

    def test_the_counts_account_for_every_row_in_the_log(self, table: PickTable) -> None:
        published = sum(row.count for row in rows_for(WELL_5832))
        assert len(table) + sum(table.excluded.values()) == published


class TestOnlyTheSedimentCoverHasBedding:
    """The caveat `docs/results.md` carries on every row, asserted once.

    It holds for the two scored wells. 58-32 publishes the only real
    bed-boundary picks, and that is asserted too so the caveat cannot quietly
    be widened back to every well.
    """

    def test_no_label_on_the_scored_wells_maps_to_bed_boundary(self) -> None:
        scored = (row for row in ROWS if row.well in (WELL_16A, WELL_16B))
        assert all(row.mapped != "bed_boundary" for row in scored)

    def test_5832_publishes_bed_boundaries(self) -> None:
        assert any(row.mapped == "bed_boundary" for row in rows_for(WELL_5832))
