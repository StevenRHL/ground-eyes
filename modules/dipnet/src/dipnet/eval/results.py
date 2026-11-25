"""Writing results into ``docs/results.md``.

MVP.md section 11: no number is reported unless a script in ``experiments/``
produced it and ``docs/results.md`` records it. This module is how an
experiment does the recording, so the doc is always generated rather than
typed, and a row can always be traced back to the run that made it.

Rows are keyed by run name: re-running an experiment replaces its row instead
of appending a second one, so the file cannot accumulate two contradictory
answers to the same question.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final

from dipnet.eval.report import MARKDOWN_DIVIDER, MARKDOWN_HEADER, RESULTS_PATH, EvalReport

__all__ = [
    "RESULTS_PATH",
    "RecordedRow",
    "ResultsSchemaError",
    "read_result",
    "record_note",
    "record_result",
    "results_header",
]

_TABLE_MARKER: Final = "<!-- results-table -->"
_DETAIL_MARKER: Final = "<!-- results-detail -->"

HEADER: Final = f"""\
# Results

<!-- Rows are written by scripts in `experiments/` through
     `dipnet.eval.results.record_result`. Do not edit the table by hand:
     MVP.md section 11 requires every number here to come from a run. -->

Every figure in this file was produced by a script in `experiments/` and can be
reproduced from its config and seed. A metric shown as `n/a` was not measurable
for that run, which is not the same as zero.

**Caveat carried through all of it:** the FORGE wells are in crystalline
granite at a geothermal site, not a sedimentary oil reservoir, and neither well
contains a single bed-boundary pick (see `docs/pick-conventions.md`).

## Summary

{_TABLE_MARKER}
{MARKDOWN_HEADER}
{MARKDOWN_DIVIDER}

## Detail

{_DETAIL_MARKER}
"""


def results_header() -> str:
    """The skeleton of a fresh results document."""
    return HEADER


class ResultsSchemaError(ValueError):
    """The document on disk was written against a different set of columns."""


@dataclass(frozen=True, slots=True)
class RecordedRow:
    """One row of the summary table, read back out of ``docs/results.md``.

    Mirrors :data:`dipnet.eval.report.MARKDOWN_HEADER` column for column. A
    metric the run could not measure is recorded as ``n/a`` and read back as
    ``None``, which is not the same as zero.
    """

    name: str
    well: str
    frame: str
    tolerance_m: float
    precision: float | None
    recall: float | None
    f1: float | None
    orientation_within_10_deg: float | None
    orientation_median_deg: float | None
    orientation_p90_deg: float | None
    type_accuracy: float | None
    calibration_error: float | None
    n_matched: int
    n_expert: int

    _COLUMNS: ClassVar[int] = 13

    @classmethod
    def parse(cls, row: str) -> RecordedRow:
        """Read one pipe-delimited row written by ``as_markdown_row``."""
        cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
        if len(cells) != cls._COLUMNS:
            raise ResultsSchemaError(
                f"a results row has {len(cells)} columns, not {cls._COLUMNS}: {row!r}. "
                "The table was written against different columns than "
                "`dipnet.eval.report.MARKDOWN_HEADER` now defines."
            )
        matched, _, expert = cells[12].partition("/")
        return cls(
            name=cells[0],
            well=cells[1],
            frame=cells[2],
            tolerance_m=float(cells[3]),
            precision=_optional(cells[4]),
            recall=_optional(cells[5]),
            f1=_optional(cells[6]),
            orientation_within_10_deg=_optional(cells[7]),
            orientation_median_deg=_optional(cells[8]),
            orientation_p90_deg=_optional(cells[9]),
            type_accuracy=_optional(cells[10]),
            calibration_error=_optional(cells[11]),
            n_matched=int(matched.strip()),
            n_expert=int(expert.strip()),
        )


def _optional(cell: str) -> float | None:
    """``n/a`` means the run could not measure it, which is not zero."""
    return None if cell == "n/a" else float(cell)


def _split(text: str) -> tuple[list[str], list[str], list[str]]:
    """Split the document into (preamble+table head, rows, detail).

    The table is found by its divider rather than by counting lines, so the
    preamble can be edited freely. A divider that is not there means the
    document predates the current columns, and every row in it is a row of a
    different table - which is a migration, not something to paper over.
    """
    lines = text.splitlines()
    if MARKDOWN_DIVIDER not in lines:
        raise ResultsSchemaError(
            "docs/results.md was written against different columns than "
            "`dipnet.eval.report.MARKDOWN_HEADER` now defines, so its rows cannot be "
            "read as rows of this table. Every number in the document has to come from "
            "a run (MVP.md section 11), so the migration is to delete the file and "
            "re-run the experiments in `experiments/` that record into it, rather than "
            "to reshape the old rows by hand."
        )
    table_at = lines.index(MARKDOWN_DIVIDER)
    detail_at = lines.index(_DETAIL_MARKER)
    rows = [line for line in lines[table_at + 1 : detail_at] if line.startswith("|")]
    return lines[: table_at + 1], rows, lines[detail_at:]


def _without_section(detail: list[str], name: str) -> list[str]:
    """The detail lines with any existing ``### name`` section removed."""
    kept: list[str] = []
    skipping = False
    for line in detail:
        if line.startswith("### "):
            skipping = line == f"### {name}"
        if not skipping:
            kept.append(line)
    return kept


def _ensure(path: Path) -> tuple[list[str], list[str], list[str]]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(results_header(), encoding="utf-8")
    return _split(path.read_text(encoding="utf-8"))


def _write(path: Path, head: list[str], rows: list[str], body: list[str]) -> Path:
    text = "\n".join([*head, *rows, "", *body, ""])
    path.write_text(text.replace("\n\n\n", "\n\n"), encoding="utf-8")
    return path


def record_result(
    report: EvalReport,
    *,
    path: Path = RESULTS_PATH,
    notes: str = "",
) -> Path:
    """Add or replace this run's row and detail section in the results document."""
    head, rows, detail = _ensure(path)
    prefix = f"| {report.name} |"
    rows = [row for row in rows if not row.startswith(prefix)]
    rows.append(report.as_markdown_row())
    rows.sort()

    stamp = dt.datetime.now(tz=dt.UTC).date().isoformat()
    section = [report.as_markdown(), "", f"_Run {stamp}._"]
    if notes:
        section += ["", notes]
    return _write(path, head, rows, [*_without_section(detail, report.name), "", *section])


def record_note(name: str, body: str, *, path: Path = RESULTS_PATH) -> Path:
    """Add or replace a detail section that has no row in the summary table.

    Some runs produce a finding rather than a score: the GE-0010 alignment
    gate measures whether the real data can be used at all, which has no
    precision or F1 to put in the table but must still be a generated section
    rather than something typed by hand (MVP.md section 11).
    """
    if not name.strip():
        raise ValueError("a recorded note needs a name to key it by")
    head, rows, detail = _ensure(path)
    stamp = dt.datetime.now(tz=dt.UTC).date().isoformat()
    section = [f"### {name}", "", body.rstrip(), "", f"_Run {stamp}._"]
    return _write(path, head, rows, [*_without_section(detail, name), "", *section])


def read_result(name: str, *, path: Path = RESULTS_PATH) -> RecordedRow:
    """The summary row this run recorded, parsed back out of the document.

    The inverse of :meth:`EvalReport.as_markdown_row`, so a document that
    quotes a score can read it from the generated table instead of copying it.
    A copied number cannot be kept in step: GE-0039 found the program proposal
    quoting five figures that were each true once, four of which had drifted to
    *understate* the baseline.

    Raises :class:`KeyError` if no row is keyed by ``name`` - which is the
    useful failure, because it means the quoting document would otherwise
    invent a number that no run produced (MVP.md section 11).
    """
    _, rows, _ = _split(path.read_text(encoding="utf-8"))
    prefix = f"| {name} |"
    for row in rows:
        if row.startswith(prefix):
            return RecordedRow.parse(row)
    recorded = ", ".join(sorted(row.split("|")[1].strip() for row in rows)) or "nothing yet"
    raise KeyError(
        f"docs/results.md records no run called {name!r}. It holds: {recorded}. "
        "Run the experiment that records it rather than quoting a number by hand."
    )
