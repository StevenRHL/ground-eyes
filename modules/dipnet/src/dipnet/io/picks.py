"""Expert picks for wells 16A(78)-32, 16B(78)-32 and 58-32, in one typed table.

These are the published interpretations DipNet is scored and trained against
(MVP.md section 4). The wells ship in different formats by different authors,
so this module's job is to land them in one shape, with one explicit mapping
from their labels to DipNet's four classes.

Conventions, established empirically and recorded in
``docs/pick-conventions.md``:

* Depths are published in feet and converted to metres here. ``md_m`` is
  measured depth, which is what the images are indexed by.
* ``azimuth_deg`` is the **true dip azimuth** (direction of steepest descent,
  clockwise from north), matching :mod:`dipnet.geometry`.
* ``dip_deg`` is **true dip** from horizontal, corrected for hole deviation.
* For 16B and 58-32 the published apparent dip and azimuth (relative to the
  borehole axis and measured clockwise from highside) are kept as well, because
  that is what a feature's trace on the unrolled image actually shows. 58-32
  publishes its apparent azimuth clockwise from *north*; the loader converts it
  to highside so every well's :class:`Pick` means the same thing.

Nothing is dropped silently: a label this module has never seen raises, and
labels that are known but outside DipNet's four classes are excluded with a
counted, named reason.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from ge_contract import DipPickValue, FeatureType, UncertaintyRecord, Where
from openpyxl import load_workbook

from dipnet.geometry import MAX_DIP_DEG, Plane, wrap_azimuth_deg
from dipnet.io.las import read_las
from dipnet.io.registry import Registry, load_registry, repo_root

__all__ = [
    "FEET_TO_M",
    "LABEL_MAP",
    "Pick",
    "PickTable",
    "UnmappedLabelError",
    "WELL_LABELS",
    "load_16a_picks",
    "load_16b_picks",
    "load_5832_picks",
    "load_picks",
]

log = logging.getLogger(__name__)

FEET_TO_M: Final = 0.3048
"""Exact, by definition of the international foot."""

WELL_16A: Final = "16A(78)-32"
WELL_16B: Final = "16B(78)-32"
WELL_5832: Final = "58-32"

LABEL_MAP: Mapping[str, FeatureType | None] = {
    # --- well 16A(78)-32, Handwerger reinterpretation (xlsx) ---
    "conductive fracture": "conductive_fracture",
    "partially conductive fracture": "conductive_fracture",
    "resistive fracture": "resistive_fracture",
    "induced fracture": "induced_fracture",
    "true vertical feature": None,
    "fault": None,
    # --- well 16B(78)-32, reinterpreted Thrubit log (las) ---
    "conductive continuous fracture": "conductive_fracture",
    "conductive non-continuous fracture": "conductive_fracture",
    "tensile drilling induced fracture": "induced_fracture",
    # --- well 58-32 (MU-ESW1), first-run FMI dip log (las) ---
    # Published with underscores; `_map_label` reads them as spaces.
    "bed boundary": "bed_boundary",
    "conductive part resistive fracture": "conductive_fracture",
    "resistive continuous fracture": "resistive_fracture",
    "tensile induced fracture": "induced_fracture",
    "microfault": None,
}
"""The one explicit mapping from published labels to DipNet's four classes.

Keys are lowercased published labels. ``None`` means "recognised, but outside
the four classes": such picks are kept out of scoring and counted, never
quietly folded into a class they do not belong to.

* ``true vertical feature`` - near-vertical features (dips here are 88-90
  degrees) with no stated origin. They could be natural, drilling-induced or
  tool artefacts, and the published log does not say. Calling them
  ``induced_fracture`` would be inventing a label.
* ``fault`` - a fault is not one of the four classes. There are three of them
  in 16A and eighteen in 58-32.
* ``microfault`` - 58-32's small faults. A fault is a fault at any size, so
  these are excluded for the same reason.
* ``conductive part resistive fracture`` - 58-32's commonest label (1,878 of
  2,353): a fracture conductive along part of its trace and resistive along the
  rest, the pattern of a partly healed or partly mineralised fracture. It is
  mapped to ``conductive_fracture`` as 16A's ``partially conductive fracture``
  is, because the label names conductive first and an open, conductive trace is
  what defines the class. That is a judgement, recorded in
  ``docs/pick-conventions.md``, and it moves a lot of picks: change it there
  and here together.

Note what 16A and 16B lack: neither has a single bed-boundary pick. Both are
in crystalline granite, so there is no bedding to pick (MVP.md section 3's
caveat, made concrete). 58-32 publishes 71, which are the only real
bed-boundary labels this project has.
"""

WELL_LABELS: Mapping[str, frozenset[str]] = {
    WELL_16A: frozenset(
        {
            "conductive fracture",
            "partially conductive fracture",
            "resistive fracture",
            "induced fracture",
            "true vertical feature",
            "fault",
        }
    ),
    WELL_16B: frozenset(
        {
            "conductive continuous fracture",
            "conductive non-continuous fracture",
            "tensile drilling induced fracture",
        }
    ),
    WELL_5832: frozenset(
        {
            "bed boundary",
            "conductive part resistive fracture",
            "conductive continuous fracture",
            "resistive continuous fracture",
            "tensile induced fracture",
            "microfault",
            "fault",
        }
    ),
}
"""Which :data:`LABEL_MAP` keys each well's log publishes.

:data:`LABEL_MAP` stays the one table of *what a label means*; this says *where
it occurs*, so a question like "does the rock this experiment measures have any
bedding?" can be answered per well instead of over every log at once. 58-32's
bed boundaries are the reason: they sit in the sediment cover above the granite,
and a granite-only claim must not be undone by them. A test holds every key here
to :data:`LABEL_MAP` and every loaded label to its well's set.
"""

EXCLUSION_REASONS: Mapping[str, str] = {
    "true vertical feature": "near-vertical feature of unstated origin",
    "fault": "fault: not one of DipNet's four classes",
    "microfault": "fault: not one of DipNet's four classes",
}


class UnmappedLabelError(ValueError):
    """A published label that :data:`LABEL_MAP` does not cover."""


@dataclass(frozen=True, slots=True)
class Pick:
    """One expert-interpreted planar feature."""

    well: str
    md_m: float
    """Measured depth, metres. The axis the images are indexed by."""

    dip_deg: float
    """True dip from horizontal, degrees."""

    azimuth_deg: float
    """True dip azimuth, degrees clockwise from north."""

    label: str
    """The published label, verbatim."""

    feature_type: FeatureType
    tvd_m: float | None = None
    apparent_dip_deg: float | None = None
    """Dip relative to the borehole axis: what the unrolled image shows."""

    apparent_azimuth_deg: float | None = None
    """Azimuth of the apparent dip, clockwise from borehole highside."""

    hole_deviation_deg: float | None = None
    hole_azimuth_deg: float | None = None
    hole_diameter_m: float | None = None
    confidence: float | None = None
    """Calibrated confidence for a predicted pick; ``None`` for an expert pick.

    Expert picks carry no confidence because the published log states none.
    They are a reference interpretation rather than perfect truth, and that is
    a caveat for the write-up, not a number we are entitled to invent.
    """

    def as_plane(self) -> Plane:
        """The pick as a :class:`~dipnet.geometry.Plane` in true orientation."""
        return Plane(z0_m=self.md_m, dip_deg=self.dip_deg, azimuth_deg=self.azimuth_deg)

    def shifted(self, by_m: float) -> Pick:
        """The same pick moved along the depth axis, orientation untouched.

        What the experiment scripts use to stack several strips onto one depth
        axis so a batch scores as a single run. Only ``md_m`` moves: a shift
        along the hole does not change a plane's attitude.
        """
        return dataclasses.replace(self, md_m=self.md_m + by_m)

    def as_record(
        self, *, source: str = "forge-expert", version: str = "1.0.0"
    ) -> UncertaintyRecord:
        """The pick as a contract record, so expert and predicted picks compare directly.

        An expert pick carries no confidence of its own, so it records 1.0: it
        is the reference interpretation. That a reference is not the same as
        perfect truth is a caveat for the write-up, not a number we can invent.
        """
        return UncertaintyRecord(
            source=source,
            version=version,
            where=Where(well=self.well, md_m=self.md_m),
            quantity="dip_pick",
            value=DipPickValue(
                dip_deg=self.dip_deg,
                azimuth_deg=self.azimuth_deg,
                type=self.feature_type,
            ),
            confidence=1.0 if self.confidence is None else self.confidence,
        )


@dataclass(frozen=True, slots=True)
class PickTable:
    """Every pick for one well, plus what was excluded and why."""

    well: str
    picks: tuple[Pick, ...]
    excluded: Mapping[str, int]
    """Count of excluded picks per published label."""

    source_path: Path

    def __len__(self) -> int:
        return len(self.picks)

    def __iter__(self) -> Iterator[Pick]:
        return iter(self.picks)

    @property
    def md_range_m(self) -> tuple[float, float]:
        depths = [pick.md_m for pick in self.picks]
        return min(depths), max(depths)

    def of_type(self, feature_type: FeatureType) -> tuple[Pick, ...]:
        return tuple(pick for pick in self.picks if pick.feature_type == feature_type)

    def in_depth_range(self, start_m: float, stop_m: float) -> tuple[Pick, ...]:
        """Picks within ``[start_m, stop_m)``: how a depth-block split is taken."""
        return tuple(pick for pick in self.picks if start_m <= pick.md_m < stop_m)

    def as_records(self) -> tuple[UncertaintyRecord, ...]:
        return tuple(pick.as_record() for pick in self.picks)


def _map_label(label: str, well: str) -> FeatureType | None:
    key = " ".join(label.replace("_", " ").split()).lower()
    if key not in LABEL_MAP:
        raise UnmappedLabelError(
            f"{well}: label {label!r} is not in dipnet.io.picks.LABEL_MAP. "
            "Add it there with a deliberate class (or None to exclude it) "
            "rather than letting it through unmapped."
        )
    return LABEL_MAP[key]


def _number(value: object, where: str, column: str) -> float | None:
    """Coerce one spreadsheet cell to a float.

    openpyxl cells can hold dates, formulas or rich text. Anything that is not
    blank and not a number is a problem with the file, not something to coerce
    quietly.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{where}: column {column} holds {value!r}, which is not a number")
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{where}: column {column} holds {value!r}, not a number") from error


def _clamp_dip(dip_deg: float) -> float:
    """Keep dip inside the geometry module's ``[0, 90)``.

    Published dips reach 89.97 degrees, and a later revision could publish a
    round 90. A plane that vertical has no finite sinusoid amplitude, so it is
    pulled a hair below vertical rather than rejected: the pick is real data and
    throwing it away would bias the test set towards shallower features.
    """
    return min(dip_deg, MAX_DIP_DEG - 1e-6)


def load_16a_picks(path: Path | str) -> PickTable:
    """Load the Handwerger reinterpretation spreadsheet for well 16A(78)-32.

    Columns: ``MD``, ``TVD`` (feet), ``Azimuth``, ``Dip Direction``, ``Dip``
    (degrees), ``Type``.

    ``Azimuth`` is taken as the true dip azimuth; ``Dip Direction`` is ignored.
    See ``docs/pick-conventions.md`` for the evidence: ``Dip Direction`` is
    populated on only 48 of 985 rows and is exactly ``Azimuth + 90`` on all of
    them, while ``Azimuth`` reproduces well 16B's dip-azimuth distribution,
    where the convention is provable from the published apparent/true pair.
    """
    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        rows = list(sheet.iter_rows(values_only=True))
    finally:
        workbook.close()

    header = [str(cell).strip() if cell is not None else "" for cell in rows[0]]
    expected = ["MD", "TVD", "Azimuth", "Dip Direction", "Dip", "Type"]
    if header[: len(expected)] != expected:
        raise ValueError(f"{path}: expected columns {expected}, found {header}")

    picks: list[Pick] = []
    excluded: dict[str, int] = {}
    for number, row in enumerate(rows[1:], start=2):
        raw_md, raw_tvd, raw_azimuth, _dip_direction, raw_dip, label = row[:6]
        if raw_md is None:
            continue  # trailing blank row
        if label is None:
            raise ValueError(f"{path} row {number}: a pick with no Type")
        where = f"{path} row {number}"
        md = _number(raw_md, where, "MD")
        tvd = _number(raw_tvd, where, "TVD")
        azimuth = _number(raw_azimuth, where, "Azimuth")
        dip = _number(raw_dip, where, "Dip")
        feature_type = _map_label(str(label), WELL_16A)
        if feature_type is None:
            excluded[str(label)] = excluded.get(str(label), 0) + 1
            continue
        if md is None or azimuth is None or dip is None:
            raise ValueError(
                f"{where}: {label} pick is missing MD, Azimuth or Dip, "
                "so its orientation cannot be used"
            )
        picks.append(
            Pick(
                well=WELL_16A,
                md_m=md * FEET_TO_M,
                tvd_m=None if tvd is None else tvd * FEET_TO_M,
                dip_deg=_clamp_dip(dip),
                azimuth_deg=wrap_azimuth_deg(azimuth),
                label=str(label),
                feature_type=feature_type,
            )
        )
    return _finish(WELL_16A, picks, excluded, path)


def load_16b_picks(path: Path | str) -> PickTable:
    """Load the reinterpreted Thrubit FMI dip log for well 16B(78)-32.

    Uses ``Dip_TRU`` and ``Azimuth`` as the true orientation, and keeps
    ``TBI_DYN_TOH_Final_Dip_APP`` / ``TBI_DYN_TOH_Final_Azimuth`` as the
    apparent pair, which is what the unrolled image shows. The two are
    consistent to 3.5e-5 degrees under the standard highside rotation using
    ``HDev`` and ``HAzi``, which is what proves the convention.
    """
    path = Path(path)
    las = read_las(path)
    for curve, unit in (("MD", "ft"), ("Dip_TRU", "dega"), ("Azimuth", "dega")):
        actual = next(c.unit for c in las.curves if c.name == curve)
        if actual != unit:
            raise ValueError(f"{path}: curve {curve} is in {actual!r}, expected {unit!r}")

    md = las.floats("MD")
    dip_true = las.floats("Dip_TRU")
    azimuth = las.floats("Azimuth")
    dip_apparent = las.floats("TBI_DYN_TOH_Final_Dip_APP")
    azimuth_apparent = las.floats("TBI_DYN_TOH_Final_Azimuth")
    deviation = las.floats("HDev")
    hole_azimuth = las.floats("HAzi")
    calliper = las.floats("AvgCali")
    labels = las.strings("Type")

    picks: list[Pick] = []
    excluded: dict[str, int] = {}
    for index, label in enumerate(labels):
        if not label:
            raise ValueError(f"{path} row {index + 1}: a pick with no Type")
        feature_type = _map_label(label, WELL_16B)
        if feature_type is None:
            excluded[label] = excluded.get(label, 0) + 1
            continue
        depth, dip, dip_azimuth = md[index], dip_true[index], azimuth[index]
        if depth is None or dip is None or dip_azimuth is None:
            raise ValueError(
                f"{path} row {index + 1}: {label} pick is missing MD, Dip_TRU or Azimuth"
            )
        diameter = calliper[index]
        picks.append(
            Pick(
                well=WELL_16B,
                md_m=depth * FEET_TO_M,
                dip_deg=_clamp_dip(dip),
                azimuth_deg=wrap_azimuth_deg(dip_azimuth),
                label=label,
                feature_type=feature_type,
                apparent_dip_deg=dip_apparent[index],
                apparent_azimuth_deg=azimuth_apparent[index],
                hole_deviation_deg=deviation[index],
                hole_azimuth_deg=hole_azimuth[index],
                hole_diameter_m=None if diameter is None else diameter * 0.0254,
            )
        )
    return _finish(WELL_16B, picks, excluded, path)


def load_5832_picks(path: Path | str) -> PickTable:
    """Load the first-run FMI dip log for well 58-32 (MU-ESW1).

    Same curve set as 16B under different names: ``TDEP`` for depth,
    ``Dip_TRU`` and ``Azimuth`` for the true orientation, and
    ``FMI_STAT_Dip_APP`` / ``FMI_STAT_Azimuth`` for the apparent pair. The
    difference is the apparent azimuth's reference. Read as clockwise from
    highside, as on 16B, it misses the published true azimuth by a median of 51
    to 115 degrees depending on class; read as clockwise from **north** and moved to highside by
    subtracting ``HAzi``, the standard rotation reproduces ``Dip_TRU`` and
    ``Azimuth`` to a median under 0.003 degrees for every natural class
    (``docs/pick-conventions.md``). It is stored here already converted, so a
    58-32 :class:`Pick` means the same thing as a 16B one.

    Induced picks are the same exception as on 16B: their apparent-dip column
    holds a different quantity, so only their true pair is usable.
    """
    path = Path(path)
    las = read_las(path)
    for curve, unit in (("TDEP", "ft"), ("Dip_TRU", "dega"), ("Azimuth", "dega")):
        actual = next(c.unit for c in las.curves if c.name == curve)
        if actual != unit:
            raise ValueError(f"{path}: curve {curve} is in {actual!r}, expected {unit!r}")

    md = las.floats("TDEP")
    dip_true = las.floats("Dip_TRU")
    azimuth = las.floats("Azimuth")
    dip_apparent = las.floats("FMI_STAT_Dip_APP")
    azimuth_apparent_north = las.floats("FMI_STAT_Azimuth")
    deviation = las.floats("HDev")
    hole_azimuth = las.floats("HAzi")
    calliper = las.floats("AvgCali")
    labels = las.strings("Type")

    picks: list[Pick] = []
    excluded: dict[str, int] = {}
    for index, label in enumerate(labels):
        if not label:
            raise ValueError(f"{path} row {index + 1}: a pick with no Type")
        feature_type = _map_label(label, WELL_5832)
        if feature_type is None:
            excluded[label] = excluded.get(label, 0) + 1
            continue
        depth, dip, dip_azimuth = md[index], dip_true[index], azimuth[index]
        if depth is None or dip is None or dip_azimuth is None:
            raise ValueError(
                f"{path} row {index + 1}: {label} pick is missing TDEP, Dip_TRU or Azimuth"
            )
        apparent_north, hole_az = azimuth_apparent_north[index], hole_azimuth[index]
        apparent_highside = (
            None
            if apparent_north is None or hole_az is None
            else wrap_azimuth_deg(apparent_north - hole_az)
        )
        diameter = calliper[index]
        picks.append(
            Pick(
                well=WELL_5832,
                md_m=depth * FEET_TO_M,
                dip_deg=_clamp_dip(dip),
                azimuth_deg=wrap_azimuth_deg(dip_azimuth),
                label=label,
                feature_type=feature_type,
                apparent_dip_deg=dip_apparent[index],
                apparent_azimuth_deg=apparent_highside,
                hole_deviation_deg=deviation[index],
                hole_azimuth_deg=hole_az,
                hole_diameter_m=None if diameter is None else diameter * 0.0254,
            )
        )
    return _finish(WELL_5832, picks, excluded, path)


def _finish(
    well: str,
    picks: Sequence[Pick],
    excluded: Mapping[str, int],
    path: Path,
) -> PickTable:
    if not picks:
        raise ValueError(f"{path}: no usable picks for {well}")
    ordered = tuple(sorted(picks, key=lambda pick: pick.md_m))
    for label, count in sorted(excluded.items()):
        reason = EXCLUSION_REASONS.get(label.lower(), "outside DipNet's four classes")
        log.info("%s: excluded %d %r pick(s) - %s", well, count, label, reason)
    return PickTable(well=well, picks=ordered, excluded=dict(excluded), source_path=path)


_LOADERS: Mapping[str, tuple[str, str]] = {
    WELL_16A: ("forge-16a-picks", "16A(78)-32 FMI_Handwerger reinterpretation_GDR upload.xlsx"),
    WELL_16B: (
        "forge-16b-picks",
        "Univ of Utah Forge 16B-78-32 TBFMI T3 TOH 6252-10914 DIPS Mar25 REV.las",
    ),
    WELL_5832: (
        "forge-58-32-fmi",
        "University_of_Utah_MU_ESW1_FMI_HD_2226_7550ft_Dip_1stRun_Final.las",
    ),
}


def load_picks(well: str, *, registry: Registry | None = None) -> PickTable:
    """Load a well's picks from wherever the download script put them.

    Resolves the path through the dataset registry, so there is one definition
    of where data lives (``configs/data.yaml``) rather than paths spread
    through the code.
    """
    if well not in _LOADERS:
        raise ValueError(f"no pick loader for well {well!r}; have {', '.join(_LOADERS)}")
    registry = registry if registry is not None else load_registry()
    key, filename = _LOADERS[well]
    path = repo_root() / registry.root / key / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is not there. Fetch it with:\n"
            f"    uv run python -m dipnet.io.download --dataset {key}"
        )
    if well == WELL_16A:
        return load_16a_picks(path)
    return load_16b_picks(path) if well == WELL_16B else load_5832_picks(path)
