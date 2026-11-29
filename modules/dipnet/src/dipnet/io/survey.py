"""The borehole survey that goes with an image: deviation, azimuth, calipers.

An unrolled image is drawn in the borehole's own frame, so a pick's published
geological attitude cannot be drawn on it without knowing where the hole was
pointing and how wide it was at that depth (:func:`dipnet.geometry.true_to_apparent`).
FORGE 16A reaches 69 degrees of deviation, so this is the difference between a
sinusoid that sits on a feature and one that does not.

The processed 16A image carries all of it in the same frame as the image, which
is the only reason the two can be trusted to share a depth axis.

Null handling is deliberate rather than convenient. SLB products mark absent
samples with ``-999.25`` or ``-9999``; both are treated as absent here, and a
gap is filled by interpolating between the real samples on either side, which
is what a survey curve supports (a borehole's attitude is continuous). A curve
that is absent *everywhere* is an error instead, because interpolating nothing
into everything would quietly invent a vertical hole.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from dipnet.geometry import FULL_TURN_DEG, wrap_azimuth_deg
from dipnet.io.dlis import ABSENT_VALUES, DlisError, depth_to_metres

__all__ = [
    "INCH_TO_M",
    "Survey",
    "SurveyPoint",
    "read_survey",
]

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

INCH_TO_M: Final = 0.0254

_DEPTH_CHANNELS: Final = ("TDEP", "DEPTH", "DEPT", "MD")
# `DEVIM_S`, `HAZIM_S` and `RB_FBST_S` are 58-32 run 1's names (FMI-HD's
# magnetometer-derived survey and its fast-sampled relative bearing), and
# `TBEI_DEVI` and `TBEI_RB1_1_SHIFT` are 16B's processed deliverable's: pad 1,
# button row 1, depth-shifted onto the image (GE-0071).
_DEVIATION_CHANNELS: Final = (
    "BOREHOLE_DEVIATION",
    "HOLEDEVDIP",
    "DEVI",
    "HDEV",
    "DEVIM_S",
    "TBEI_DEVI",
)
_AZIMUTH_CHANNELS: Final = ("BOREHOLE_AZIMUTH", "AZIM", "HAZI", "HAZIM_S")
_BEARING_CHANNELS: Final = ("TBEI_RB", "RB", "RB_FBST_S", "TBEI_RB1_1_SHIFT")
_CALIPER_PREFIXES: Final = ("C1_", "C2_", "C3_")
_MIN_SAMPLES: Final = 2


@dataclass(frozen=True, slots=True)
class SurveyPoint:
    """The borehole's state at one depth."""

    md_m: float
    deviation_deg: float
    """Angle of the hole from vertical, degrees."""

    azimuth_deg: float
    """Direction the hole is heading, degrees clockwise from north."""

    hole_diameter_m: float
    relative_bearing_deg: float | None = None
    """Angle from borehole highside to the tool's reference, degrees. ``None`` if unlogged."""


@dataclass(frozen=True, slots=True)
class Survey:
    """Deviation, azimuth and hole size against measured depth."""

    depth_m: FloatArray
    deviation_deg: FloatArray
    azimuth_deg: FloatArray
    hole_diameter_m: FloatArray
    relative_bearing_deg: FloatArray | None = None
    source_path: Path | None = None

    def __post_init__(self) -> None:
        size = self.depth_m.size
        if size < _MIN_SAMPLES:
            raise DlisError(f"a survey needs at least {_MIN_SAMPLES} samples, got {size}")
        for name in ("deviation_deg", "azimuth_deg", "hole_diameter_m", "relative_bearing_deg"):
            curve = getattr(self, name)
            if curve is not None and curve.shape != (size,):
                raise DlisError(f"{name} has {curve.shape} entries for {size} depths")
        if not bool(np.all(np.diff(self.depth_m) > 0.0)):
            raise DlisError("survey depth must increase downward with no repeats")

    @property
    def md_range_m(self) -> tuple[float, float]:
        return float(self.depth_m[0]), float(self.depth_m[-1])

    def at(self, md_m: float) -> SurveyPoint:
        """The survey interpolated to one depth.

        Outside the logged interval the nearest end is held, which `numpy`'s
        interpolation does anyway; a pick that far outside has no image to be
        drawn on, so the caller will have dropped it before reaching here.
        """
        bearing = (
            None
            if self.relative_bearing_deg is None
            else _interp_angle(md_m, self.depth_m, self.relative_bearing_deg)
        )
        return SurveyPoint(
            md_m=md_m,
            deviation_deg=float(np.interp(md_m, self.depth_m, self.deviation_deg)),
            azimuth_deg=_interp_angle(md_m, self.depth_m, self.azimuth_deg),
            hole_diameter_m=float(np.interp(md_m, self.depth_m, self.hole_diameter_m)),
            relative_bearing_deg=bearing,
        )


def _interp_angle(md_m: float, depth: FloatArray, angle_deg: FloatArray) -> float:
    """Interpolate an angle the long way round rather than through the wrap.

    Averaging 359 and 1 degrees as numbers gives 180, which is the opposite
    direction. Interpolating the unit vector and taking its argument gives 0.
    """
    radians = np.radians(angle_deg)
    north = float(np.interp(md_m, depth, np.cos(radians)))
    east = float(np.interp(md_m, depth, np.sin(radians)))
    return wrap_azimuth_deg(np.degrees(np.arctan2(east, north)))


def _blank_absent(values: npt.ArrayLike) -> FloatArray:
    curve = np.asarray(values, dtype=np.float64).ravel()
    absent = ~np.isfinite(curve)
    for sentinel in ABSENT_VALUES:
        absent |= np.isclose(curve, sentinel)
    return np.where(absent, np.nan, curve)


def _fill_gaps(curve: FloatArray, what: str) -> FloatArray:
    """Interpolate across absent samples; refuse a curve that is absent throughout."""
    present = np.isfinite(curve)
    if not present.any():
        raise DlisError(
            f"the {what} curve is absent at every depth. Without it a pick cannot be "
            "drawn on a deviated hole's image, and assuming a vertical hole would be "
            "wrong by up to the hole's deviation."
        )
    if present.all():
        return curve
    log.info("%s: filling %d absent sample(s) by interpolation", what, int((~present).sum()))
    index = np.arange(curve.size, dtype=np.float64)
    return np.interp(index, index[present], curve[present])


def _find(channels: dict[str, object], names: tuple[str, ...], what: str) -> str:
    for name in names:
        if name in channels:
            return name
    raise DlisError(
        f"no {what} channel found. Looked for {', '.join(names)}; the frame has "
        f"{', '.join(sorted(channels)) or 'none'}."
    )


def read_survey(path: Path | str, *, frame_index: int = 0) -> Survey:
    """Read the survey curves from a DLIS frame.

    Caliper channels are averaged, so a tool with several arms gives one hole
    diameter; the processed 16A image has six (``C1_13_SHIFT`` and friends).
    """
    from dlisio import dlis  # noqa: PLC0415  (deferred: importing dlisio is slow)

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    with dlis.load(str(path)) as files:
        if not files:
            raise DlisError(f"{path} holds no logical files")
        frames = list(files[0].frames)
        if frame_index >= len(frames):
            raise DlisError(f"{path} has {len(frames)} frame(s); asked for index {frame_index}")
        frame = frames[frame_index]
        by_name = {channel.name.upper(): channel for channel in frame.channels}

        depth_channel = by_name[_find(by_name, _DEPTH_CHANNELS, "depth")]
        depth_m = depth_to_metres(depth_channel.curves(), depth_channel.units)
        deviation_name = _find(by_name, _DEVIATION_CHANNELS, "deviation")
        azimuth_name = _find(by_name, _AZIMUTH_CHANNELS, "hole azimuth")
        deviation = _blank_absent(by_name[deviation_name].curves())
        azimuth = _blank_absent(by_name[azimuth_name].curves())
        calipers = [
            _blank_absent(channel.curves())
            for name, channel in by_name.items()
            if name.startswith(_CALIPER_PREFIXES) and channel.units.strip().lower() == "in"
        ]
        bearing_name = next((name for name in _BEARING_CHANNELS if name in by_name), None)
        bearing = _blank_absent(by_name[bearing_name].curves()) if bearing_name else None

    if not calipers:
        raise DlisError(
            f"{path} frame {frame_index} has no caliper channel in inches; the hole "
            "diameter sets every sinusoid's amplitude, so it is not defaulted."
        )
    with np.errstate(invalid="ignore"):
        diameter = np.nanmean(np.vstack(calipers), axis=0) * INCH_TO_M

    order = np.argsort(depth_m) if depth_m[0] > depth_m[-1] else slice(None)
    survey = Survey(
        depth_m=np.asarray(depth_m[order], dtype=np.float64),
        deviation_deg=_fill_gaps(deviation[order], "deviation"),
        azimuth_deg=_fill_gaps(azimuth[order], "hole azimuth") % FULL_TURN_DEG,
        hole_diameter_m=_fill_gaps(diameter[order], "caliper"),
        relative_bearing_deg=None if bearing is None else _fill_gaps(bearing[order], "bearing"),
        source_path=path,
    )
    log.info(
        "%s: survey over %.1f-%.1f m, deviation up to %.1f deg",
        path.name,
        *survey.md_range_m,
        float(survey.deviation_deg.max()),
    )
    return survey
