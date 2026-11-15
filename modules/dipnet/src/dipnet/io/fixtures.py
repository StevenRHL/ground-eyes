"""Regenerate the small CI fixtures from the full published files.

CI must never need the real datasets, so a few kB of each pick log is committed
(MVP.md section 9). This script is how those excerpts are produced, so they are
reproducible rather than mystery files someone once cut by hand.

    uv run python -m dipnet.io.fixtures

Needs the real data present; fetch it with ``python -m dipnet.io.download``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

from openpyxl import Workbook, load_workbook

from dipnet.io.picks import load_picks
from dipnet.io.registry import repo_root

__all__ = ["LAS_DATA_ROWS", "main", "write_16a_fixture", "write_16b_fixture"]

FIXTURE_DIR: Final = repo_root() / "modules" / "dipnet" / "tests" / "fixtures"
LAS_DATA_ROWS: Final = 9
"""Enough rows to include at least one induced pick alongside the conductive ones."""

_WELL_16A: Final = "16A(78)-32"
_WELL_16B: Final = "16B(78)-32"


def write_16a_fixture(target: Path) -> Path:
    """One row per published label, with the original header row."""
    source = load_picks(_WELL_16A).source_path
    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        rows = list(workbook[workbook.sheetnames[0]].iter_rows(values_only=True))
    finally:
        workbook.close()

    header = rows[0]
    per_label: dict[object, list[object]] = {}
    for row in rows[1:]:
        if row[0] is not None:
            per_label.setdefault(row[5], list(row[:6]))

    out = Workbook()
    sheet = out.create_sheet("Sheet1", 0)
    sheet.append(list(header[:6]))
    for trimmed in per_label.values():
        sheet.append(trimmed)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.save(target)
    return target


def write_16b_fixture(target: Path) -> Path:
    """The full LAS header plus the first :data:`LAS_DATA_ROWS` data rows."""
    source = load_picks(_WELL_16B).source_path
    lines = source.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    start = next(index for index, line in enumerate(lines) if line.startswith("~A"))
    header = lines[: start + 1]
    data = [line for line in lines[start + 1 :] if line.strip()][:LAS_DATA_ROWS]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(header + data), encoding="utf-8")
    return target


def main() -> int:
    for target in (
        write_16a_fixture(FIXTURE_DIR / "16a_picks_sample.xlsx"),
        write_16b_fixture(FIXTURE_DIR / "16b_picks_head.las"),
    ):
        print(f"wrote {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
