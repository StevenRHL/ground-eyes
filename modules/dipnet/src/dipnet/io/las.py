"""A small reader for the LAS files the FORGE expert pick logs ship as.

`lasio` is the usual choice, but these are LAS 3.0 with a quoted string column
(the fracture `Type`), which is outside what LAS 2.0 readers expect. The format
we actually need is narrow enough that a focused parser is more predictable
than bending a general one, and it keeps the dependency list short.

Supported: `~Section` headers, ``MNEM .UNIT VALUE : DESCRIPTION`` header lines,
``#`` comments, and a whitespace-delimited ``~ASCII`` block in which the last
column may be a double-quoted string. Wrapped data (``WRAP = YES``) is not
supported and is rejected rather than mis-parsed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = ["Curve", "LasError", "LasFile", "read_las"]

_SECTION: Final = re.compile(r"^~(\w+)")
_HEADER_LINE: Final = re.compile(
    r"^\s*(?P<mnem>\S+)\s*\.(?P<unit>\S*)\s*(?P<value>.*?)\s*:\s*(?P<description>.*?)\s*$"
)
_QUOTED: Final = re.compile(r'"([^"]*)"')
_DEFAULT_NULL: Final = -9999.0


class LasError(ValueError):
    """The file is not LAS we can read."""


@dataclass(frozen=True, slots=True)
class Curve:
    """One column of the data block."""

    name: str
    unit: str
    description: str


@dataclass(frozen=True, slots=True)
class LasFile:
    """Header fields, curve definitions and the data block, as parsed."""

    well: Mapping[str, str]
    """``~Well Information`` values, keyed by mnemonic."""

    parameters: Mapping[str, str]
    """``~Parameter Information`` values, keyed by mnemonic."""

    units: Mapping[str, str]
    """Unit string per header mnemonic, for the places where units matter."""

    curves: tuple[Curve, ...]
    rows: tuple[tuple[float | str | None, ...], ...]
    """Data rows. Null-valued numbers are ``None``, not a sentinel."""

    null_value: float

    def column(self, name: str) -> tuple[float | str | None, ...]:
        """One column by curve name. Raises :class:`LasError` if it is absent."""
        try:
            index = self.curve_names.index(name)
        except ValueError:
            raise LasError(f"no curve {name!r}; available: {', '.join(self.curve_names)}") from None
        return tuple(row[index] for row in self.rows)

    def floats(self, name: str) -> tuple[float | None, ...]:
        """One numeric column, asserting it really is numeric."""
        values = self.column(name)
        for value in values:
            if isinstance(value, str):
                raise LasError(f"curve {name!r} holds text, not numbers: {value!r}")
        return tuple(v for v in values)  # type: ignore[misc]

    def strings(self, name: str) -> tuple[str, ...]:
        """One text column, with nulls rendered as empty strings."""
        return tuple("" if value is None else str(value) for value in self.column(name))

    @property
    def curve_names(self) -> list[str]:
        return [curve.name for curve in self.curves]


def _parse_data_line(line: str, null_value: float) -> tuple[float | str | None, ...]:
    """Split one data line, honouring a trailing quoted string."""
    quoted = _QUOTED.search(line)
    text: str | None = None
    if quoted is not None:
        text = quoted.group(1)
        line = line[: quoted.start()]
    values: list[float | str | None] = []
    for token in line.split():
        try:
            number = float(token)
        except ValueError:
            values.append(token)
            continue
        values.append(None if number == null_value else number)
    if text is not None:
        values.append(text)
    return tuple(values)


def _iter_lines(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.strip() and not line.lstrip().startswith("#"):
                yield line


def read_las(path: Path | str) -> LasFile:
    """Parse a LAS file into a :class:`LasFile`."""
    path = Path(path)
    well: dict[str, str] = {}
    parameters: dict[str, str] = {}
    units: dict[str, str] = {}
    curves: list[Curve] = []
    rows: list[tuple[float | str | None, ...]] = []
    section = ""
    null_value = _DEFAULT_NULL

    for line in _iter_lines(path):
        if match := _SECTION.match(line.lstrip()):
            section = match.group(1).lower()
            continue
        if not section:
            raise LasError(f"{path}: content before the first ~section header")
        if section.startswith(("ascii", "a")) and section != "well":
            rows.append(_parse_data_line(line, null_value))
            continue
        fields = _HEADER_LINE.match(line)
        if fields is None:
            continue
        mnem, unit, value = fields["mnem"], fields["unit"], fields["value"]
        units[mnem] = unit
        if mnem == "WRAP" and value.upper() == "YES":
            raise LasError(f"{path}: wrapped LAS data is not supported")
        if section.startswith("curve"):
            curves.append(Curve(name=mnem, unit=unit, description=fields["description"]))
        elif section.startswith("well"):
            well[mnem] = value
            if mnem == "NULL" and value:
                null_value = float(value)
        elif section.startswith("param"):
            parameters[mnem] = value

    if not curves:
        raise LasError(f"{path}: no ~Curve Information section")
    if not rows:
        raise LasError(f"{path}: no data rows")
    _check_widths(path, curves, rows)
    return LasFile(
        well=well,
        parameters=parameters,
        units=units,
        curves=tuple(curves),
        rows=tuple(rows),
        null_value=null_value,
    )


def _check_widths(
    path: Path,
    curves: Sequence[Curve],
    rows: Sequence[tuple[float | str | None, ...]],
) -> None:
    widths = {len(row) for row in rows}
    if widths != {len(curves)}:
        raise LasError(
            f"{path}: {len(curves)} curves declared but data rows have {sorted(widths)} column(s)"
        )
