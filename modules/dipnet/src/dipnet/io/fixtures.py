"""Regenerate the small CI fixtures from the full published files.

CI must never need the real datasets (MVP.md section 9), so small excerpts of
each published file are committed. This script is how they are produced, so
they are reproducible rather than mystery files someone once cut by hand.

    uv run python -m dipnet.io.fixtures

Needs the real data present; fetch it with ``python -m dipnet.io.download``
and unpack the processed image with ``python -m dipnet.io.forge``.

Four fixtures, and why each is the shape it is:

* ``16a_picks_sample.xlsx`` and ``16b_picks_head.las`` - a few rows of each
  pick log in its published format, so the pick loaders are exercised on real
  bytes rather than on something this repo wrote.
* ``16a_image_window.npz`` - five metres of the processed 16A image with its
  axes, mask and survey. It is an array rather than a DLIS because `dlisio`
  reads DLIS and nothing writes it: a cut-down DLIS would be a file this
  project invented, which is worse than honest arrays. The consequence is
  recorded rather than hidden - the `dlisio` parsing path itself is only
  covered by the real-data tests that run when the full file is present, and
  everything downstream of :class:`~dipnet.io.dlis.FmiImage` is covered in CI.
* ``16a_window_picks.xlsx`` - the published picks inside exactly that window,
  in the 16A spreadsheet format, so a test can score real picks against real
  pixels.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import numpy as np
from openpyxl import Workbook, load_workbook

from dipnet.io import forge
from dipnet.io.dlis import ABSENT_VALUES, AzimuthReference, FmiImage, ReadOptions, read_fmi
from dipnet.io.picks import FEET_TO_M, PickTable, load_16a_picks, load_picks
from dipnet.io.registry import repo_root
from dipnet.io.survey import Survey, read_survey

__all__ = [
    "IMAGE_FIXTURE",
    "IMAGE_WINDOW_M",
    "LAS_DATA_ROWS",
    "WINDOW_PICKS_FIXTURE",
    "load_image_fixture",
    "load_survey_fixture",
    "load_window_picks",
    "main",
    "write_16a_fixture",
    "write_16b_fixture",
    "write_image_fixture",
    "write_window_picks_fixture",
]

FIXTURE_DIR: Final = repo_root() / "modules" / "dipnet" / "tests" / "fixtures"
LAS_DATA_ROWS: Final = 9
"""Enough rows to include at least one induced pick alongside the conductive ones."""

IMAGE_FIXTURE: Final = FIXTURE_DIR / "16a_image_window.npz"
WINDOW_PICKS_FIXTURE: Final = FIXTURE_DIR / "16a_window_picks.xlsx"

IMAGE_WINDOW_M: Final = (3226.0, 3231.0)
"""The cropped interval, in metres MD.

Chosen because it is the densest five metres of picks in the well and sits in
the strongly deviated section (about 68 degrees), so a test that ignores the
borehole frame fails here rather than passing by luck. Pinned rather than
recomputed, so regenerating the fixture gives the same bytes.
"""

_WELL_16A: Final = "16A(78)-32"
_WELL_16B: Final = "16B(78)-32"
_IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"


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


def write_image_fixture(target: Path = IMAGE_FIXTURE) -> Path:
    """Crop :data:`IMAGE_WINDOW_M` out of the processed 16A image and save it.

    Saved as a compressed array archive holding the image, its axes, its pad
    mask and the survey over the same interval, plus where it came from. The
    pixels are kept at full `float32` precision: quantising a real measurement
    to save a megabyte would make every test that reads it a test of the
    quantisation.
    """
    source = forge.require_processed_image()
    start, stop = IMAGE_WINDOW_M
    image = read_fmi(source, ReadOptions(image_channel=_IMAGE_CHANNEL, no_data=ABSENT_VALUES))
    window = image.crop(start, stop)
    survey = read_survey(source)
    inside = (survey.depth_m >= start) & (survey.depth_m < stop)
    # The reader cannot know the hole size - it is a different channel - so
    # the caliper's median over the window is attached here. Without it the
    # baseline cannot turn a dip into an amplitude and refuses to run.
    diameter = float(np.median(survey.hole_diameter_m[inside]))

    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        image=window.image.astype(np.float32),
        depth_m=window.depth_m,
        azimuth_deg=window.azimuth_deg,
        pad_mask=window.pad_mask,
        well=window.well,
        hole_diameter_m=np.array(diameter),
        azimuth_reference=str(window.azimuth_reference),
        survey_depth_m=survey.depth_m[inside],
        survey_deviation_deg=survey.deviation_deg[inside],
        survey_azimuth_deg=survey.azimuth_deg[inside],
        survey_hole_diameter_m=survey.hole_diameter_m[inside],
        source=source.name,
        licence="CC BY 4.0, Utah FORGE; see data/MANIFEST.md",
    )
    return target


def write_window_picks_fixture(target: Path = WINDOW_PICKS_FIXTURE) -> Path:
    """The published 16A picks inside the image window, in the published format."""
    table = load_picks(_WELL_16A)
    source = load_workbook(table.source_path, read_only=True, data_only=True)
    try:
        rows = list(source[source.sheetnames[0]].iter_rows(values_only=True))
    finally:
        source.close()

    start, stop = IMAGE_WINDOW_M
    header = [str(cell).strip() if cell is not None else "" for cell in rows[0]]
    md_column = header.index("MD")
    out = Workbook()
    sheet = out.create_sheet("Sheet1", 0)
    sheet.append(list(rows[0][:6]))
    kept = 0
    for row in rows[1:]:
        depth_ft = row[md_column]
        if not isinstance(depth_ft, (int, float)):
            continue
        if start <= float(depth_ft) * FEET_TO_M < stop:
            sheet.append(list(row[:6]))
            kept += 1
    if kept == 0:
        raise ValueError(f"no published pick falls in {start}-{stop} m; the window is useless")
    target.parent.mkdir(parents=True, exist_ok=True)
    out.save(target)
    return target


def load_image_fixture(path: Path = IMAGE_FIXTURE) -> FmiImage:
    """The committed image window, as the reader would have returned it."""
    with np.load(path, allow_pickle=False) as held:
        diameter = float(held["hole_diameter_m"])
        return FmiImage(
            image=held["image"].astype(np.float64),
            depth_m=held["depth_m"],
            azimuth_deg=held["azimuth_deg"],
            pad_mask=held["pad_mask"],
            azimuth_reference=AzimuthReference(str(held["azimuth_reference"])),
            well=str(held["well"]),
            hole_diameter_m=None if np.isnan(diameter) else diameter,
            source_path=path,
        )


def load_survey_fixture(path: Path = IMAGE_FIXTURE) -> Survey:
    """The survey over the committed image window."""
    with np.load(path, allow_pickle=False) as held:
        return Survey(
            depth_m=held["survey_depth_m"],
            deviation_deg=held["survey_deviation_deg"],
            azimuth_deg=held["survey_azimuth_deg"],
            hole_diameter_m=held["survey_hole_diameter_m"],
            source_path=path,
        )


def load_window_picks(path: Path = WINDOW_PICKS_FIXTURE) -> PickTable:
    """The committed picks for the image window, through the real loader."""
    return load_16a_picks(path)


def main() -> int:
    for target in (
        write_16a_fixture(FIXTURE_DIR / "16a_picks_sample.xlsx"),
        write_16b_fixture(FIXTURE_DIR / "16b_picks_head.las"),
        write_window_picks_fixture(),
        write_image_fixture(),
    ):
        print(f"wrote {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
