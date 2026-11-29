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
* ``5832_picks_sample.las`` - the 58-32 dip log's full header plus the first
  data row of each published label, so every mapping in ``LABEL_MAP`` for that
  well, both exclusions included, is exercised on real bytes.
"""

from __future__ import annotations

import datetime
import io
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Final

import numpy as np
from openpyxl import Workbook, load_workbook

from dipnet.io import forge, unlabelled
from dipnet.io.dlis import (
    ABSENT_VALUES,
    AzimuthReference,
    FmiImage,
    ImagePolarity,
    ReadOptions,
    read_fmi,
    to_resistivity,
)
from dipnet.io.picks import FEET_TO_M, PickTable, load_16a_picks, load_picks
from dipnet.io.registry import repo_root
from dipnet.io.survey import Survey, read_survey

__all__ = [
    "IMAGE_5832_FIXTURE",
    "IMAGE_5832_WINDOW_M",
    "IMAGE_FIXTURE",
    "IMAGE_WINDOW_M",
    "LAS_DATA_ROWS",
    "WINDOW_PICKS_FIXTURE",
    "load_5832_image_fixture",
    "load_image_fixture",
    "load_survey_fixture",
    "load_window_picks",
    "main",
    "write_16a_fixture",
    "write_16b_fixture",
    "write_5832_fixture",
    "write_5832_image_fixture",
    "write_image_fixture",
    "write_window_picks_fixture",
]

FIXTURE_DIR: Final = repo_root() / "modules" / "dipnet" / "tests" / "fixtures"
LAS_DATA_ROWS: Final = 9
"""Enough rows to include at least one induced pick alongside the conductive ones."""

IMAGE_FIXTURE: Final = FIXTURE_DIR / "16a_image_window.npz"
IMAGE_5832_FIXTURE: Final = FIXTURE_DIR / "5832_image_window.npz"
WINDOW_PICKS_FIXTURE: Final = FIXTURE_DIR / "16a_window_picks.xlsx"

IMAGE_WINDOW_M: Final = (3226.0, 3231.0)
"""The cropped interval, in metres MD.

Chosen because it is the densest five metres of picks in the well and sits in
the strongly deviated section (about 68 degrees), so a test that ignores the
borehole frame fails here rather than passing by luck. Pinned rather than
recomputed, so regenerating the fixture gives the same bytes.
"""

IMAGE_5832_WINDOW_M: Final = (2270.0, 2274.0)
"""The cropped interval of well 58-32, in metres MD.

Four metres rather than 16A's five, because this image is 360 columns at 66%
pad coverage against 16A's 51% - more live pixels per row, so the same number
of bytes buys less depth. Taken from the middle of run 3's 41.76 m so the crop
is not the first or last block, which are where a tool is still settling.
Pinned rather than recomputed, so regenerating the fixture gives the same bytes.
"""

_WELL_16A: Final = "16A(78)-32"
_WELL_16B: Final = "16B(78)-32"
_WELL_5832: Final = "58-32"
_IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"

_FIXTURE_EPOCH: Final = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
"""Timestamp written into every generated spreadsheet.

An arbitrary fixed instant. Its only job is to not be "now": see
:func:`_save_workbook`.
"""

_CORE_PROPERTIES: Final = "docProps/core.xml"

_MODIFIED_PATTERN: Final = re.compile(rb"(<dcterms:modified\b[^>]*>)[^<]*")
"""Matches the ``modified`` element's open tag and its text, keeping the tag.

The attributes have to be matched as "whatever is there" rather than spelled
out. openpyxl writes the namespace declarations between the tag name and
``xsi:type`` - ``<dcterms:modified xmlns:dcterms="..." xmlns:xsi="..."
xsi:type="dcterms:W3CDTF">`` - so a pattern naming ``xsi:type`` immediately
after the name never matches, and the substitution becomes a silent no-op that
leaves the clock in the file. That is the defect GE-0040 found in the inherited
commit, and it survived because its test saved twice in the same second, where
the clock string is identical either way.
"""


def _save_workbook(workbook: Workbook, target: Path) -> None:
    """Save a workbook so that regenerating it gives the same bytes.

    An ``.xlsx`` is a zip of XML, and a plain ``Workbook.save`` stamps the
    current time into three places: the zip entries' mtimes, and ``created``
    and ``modified`` in ``docProps/core.xml``. The fixtures are committed, so
    a clock-dependent save means every regeneration dirties the working tree
    with a diff that carries no change in the data - which is exactly what
    GE-0011's "a script regenerates the fixtures" is meant to rule out.

    ``created`` can be pinned on the workbook, but openpyxl overwrites
    ``modified`` while saving, so it is substituted afterwards. The archive is
    then rewritten with a fixed mtime per entry, preserving entry order so the
    result is still a valid package.
    """
    workbook.properties.created = _FIXTURE_EPOCH
    workbook.properties.modified = _FIXTURE_EPOCH

    held = io.BytesIO()
    workbook.save(held)
    held.seek(0)

    stamp = _FIXTURE_EPOCH.strftime("%Y-%m-%dT%H:%M:%SZ").encode()
    entry_time = _FIXTURE_EPOCH.timetuple()[:6]
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(held) as source,
        zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out,
    ):
        for entry in source.infolist():
            data = source.read(entry.filename)
            if entry.filename == _CORE_PROPERTIES:
                data = _MODIFIED_PATTERN.sub(rb"\g<1>" + stamp, data)
            pinned = zipfile.ZipInfo(entry.filename, date_time=entry_time)
            pinned.compress_type = zipfile.ZIP_DEFLATED
            pinned.external_attr = entry.external_attr
            out.writestr(pinned, data)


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
    _save_workbook(out, target)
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


def write_5832_fixture(target: Path) -> Path:
    """The full LAS header plus the first data row of each published ``Type``.

    ``Type`` is the last column of the log, so it is read as the row's final
    field rather than through the parser, which keeps the written rows byte for
    byte what was published.
    """
    source = load_picks(_WELL_5832).source_path
    lines = source.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    start = next(index for index, line in enumerate(lines) if line.startswith("~A"))
    header = lines[: start + 1]
    per_label: dict[str, str] = {}
    for line in lines[start + 1 :]:
        fields = line.split()
        if fields:
            per_label.setdefault(fields[-1], line)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(header + list(per_label.values())), encoding="utf-8")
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
        polarity=str(ImagePolarity.RESISTIVITY),
        survey_depth_m=survey.depth_m[inside],
        survey_deviation_deg=survey.deviation_deg[inside],
        survey_azimuth_deg=survey.azimuth_deg[inside],
        survey_hole_diameter_m=survey.hole_diameter_m[inside],
        source=source.name,
        licence="CC BY 4.0, Utah FORGE; see data/MANIFEST.md",
    )
    return target


def write_5832_image_fixture(target: Path = IMAGE_5832_FIXTURE) -> Path:
    """Crop :data:`IMAGE_5832_WINDOW_M` out of well 58-32's image and save it.

    The same archive as :func:`write_image_fixture` and deliberately thinner:
    no survey arrays, because 58-32 is unlabelled data and nothing that reads
    it needs a hole diameter to turn an amplitude into a dip (see
    :mod:`dipnet.io.unlabelled`). Pixels stay at full `float32`.
    """
    image = unlabelled.read_image()
    start, stop = IMAGE_5832_WINDOW_M
    window = image.crop(start, stop)

    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        image=window.image.astype(np.float32),
        depth_m=window.depth_m,
        azimuth_deg=window.azimuth_deg,
        pad_mask=window.pad_mask,
        well=window.well,
        azimuth_reference=str(window.azimuth_reference),
        polarity=str(ImagePolarity.RESISTIVITY),
        source=unlabelled.IMAGE_NAME,
        licence="CC BY 4.0, Utah FORGE; see data/MANIFEST.md",
    )
    return target


def _stored_as_resistivity(held: Any) -> np.ndarray:
    """The fixture's pixels as resistivity, whatever it was written as.

    The committed windows predate GE-0073 and hold the image as published -
    conductivity on the 0-255 dynamic scale - and carry no ``polarity`` key.
    A fixture regenerated since is already resistivity and says so. Reading the
    key rather than assuming either way means regenerating a fixture cannot
    convert it twice.
    """
    pixels = held["image"].astype(np.float64)
    stored = str(held["polarity"]) if "polarity" in held.files else str(ImagePolarity.CONDUCTIVITY)
    return to_resistivity(pixels) if stored == ImagePolarity.CONDUCTIVITY else pixels


def load_5832_image_fixture(path: Path = IMAGE_5832_FIXTURE) -> FmiImage:
    """The committed 58-32 window, as :func:`dipnet.io.unlabelled.read_image` returns it."""
    with np.load(path, allow_pickle=False) as held:
        return FmiImage(
            image=_stored_as_resistivity(held),
            depth_m=held["depth_m"],
            azimuth_deg=held["azimuth_deg"],
            pad_mask=held["pad_mask"],
            azimuth_reference=AzimuthReference(str(held["azimuth_reference"])),
            well=str(held["well"]),
            hole_diameter_m=None,
            source_path=path,
        )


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
    _save_workbook(out, target)
    return target


def load_image_fixture(path: Path = IMAGE_FIXTURE) -> FmiImage:
    """The committed image window, as the reader would have returned it."""
    with np.load(path, allow_pickle=False) as held:
        diameter = float(held["hole_diameter_m"])
        return FmiImage(
            image=_stored_as_resistivity(held),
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
        write_5832_fixture(FIXTURE_DIR / "5832_picks_sample.las"),
        write_window_picks_fixture(),
        write_image_fixture(),
        write_5832_image_fixture(),
    ):
        print(f"wrote {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
