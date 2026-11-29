"""Read FMI image arrays out of DLIS files.

An FMI tool presses pads of electrodes against the borehole wall and records
resistivity all the way around. A DLIS file stores that as one channel per
measurement position, which `dlisio` hands back as a 2-D array of shape
``(depth, button)``. This module turns that into the four things the rest of
DipNet needs (MVP.md section 3):

* the image, ``(depth, azimuth)``, with no-data left as ``NaN``
* the depth axis, metres measured depth, increasing downward
* the azimuth axis, degrees, and whether it is referenced to north or to the
  tool's own highside
* a pad mask marking which samples are real measurements

**Pad gaps are never filled.** The pads do not cover the whole wall, so an
unrolled image has vertical stripes with no data in them. Interpolating across
those stripes would invent features, so the gaps stay ``NaN`` and the mask says
where they are; every consumer is expected to respect the mask.

The `dlisio`-specific part is deliberately thin: :func:`read_fmi` does the file
handling, and everything that needs testing works on the
:class:`FmiImage` it produces or through the small :class:`ChannelLike`
protocol, which a fake can satisfy. See the handoff note on GE-0008 for what
still needs checking against the real 16A file.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from dipnet.geometry import FULL_TURN_DEG

__all__ = [
    "ABSENT_VALUES",
    "DLIS_ABSENT_VALUE",
    "AzimuthReference",
    "DYNAMIC_FULL_SCALE",
    "ImagePolarity",
    "to_resistivity",
    "ReadOptions",
    "ChannelLike",
    "DlisError",
    "FmiImage",
    "INCH_TO_M",
    "assemble_image",
    "depth_to_metres",
    "read_fmi",
]

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

INCH_TO_M: Final = 0.0254
FEET_TO_M: Final = 0.3048

_DEPTH_UNITS: Final = {
    "m": 1.0,
    "metre": 1.0,
    "meter": 1.0,
    "ft": FEET_TO_M,
    "feet": FEET_TO_M,
    "foot": FEET_TO_M,
    "0.1 in": 0.1 * INCH_TO_M,
    "in": INCH_TO_M,
}
"""Depth units seen in DLIS, mapped to metres. Anything else is an error.

``0.1 in`` is not a typo: it is DLIS's common index unit, and silently treating
it as inches would scale every depth by ten.
"""

# Channel names SLB's FMI processing uses for the image itself. Checked in
# order; the first one present wins. The TB_IMAGE_* pair comes first because
# it is the processed FORGE 16A deliverable, and its dynamic version is the
# one the published picks were made on (:mod:`dipnet.io.forge`).
_IMAGE_CHANNELS: Final = (
    "TB_IMAGE_DYNAMIC_FINAL",
    "TB_IMAGE_STATIC_FINAL",
    "FMI_DYN",
    "FMI_STAT",
    "IMAGE",
    "FMI_IMAGE",
    "DYN",
    "STAT",
)
_DEPTH_CHANNELS: Final = ("TDEP", "DEPTH", "DEPT", "MD")

# Names seen on the real FORGE 16A file: a through-bit electrical imager
# records its image as TBEI<n>_IMAGE.
_IMAGE_CHANNEL_SUFFIX: Final = "_IMAGE"

DLIS_ABSENT_VALUE: Final = -999.25
"""The value SLB's DLIS products use for an absent sample, by convention.

It is a convention, not a declaration: the FORGE 16A image file carries no
parameter saying so, and nothing in DLIS requires it. So it is never applied
automatically - a caller passes ``no_data=DLIS_ABSENT_VALUE`` once they have
confirmed it for the file in hand. Applying it unasked would punch holes in any
log that legitimately records that value.
"""

ABSENT_VALUES: Final = (DLIS_ABSENT_VALUE, -9999.0)
"""Every absent-sample sentinel seen in the FORGE products.

The raw 16A button log uses ``-999.25``; the processed image uses ``-9999``.
Neither file declares its own, so the pair is offered as a convenience for a
caller who has confirmed which applies - it is still never applied unasked.
"""

_IMAGE_NDIM: Final = 2
"""An unrolled strip is (depth, azimuth) and nothing else."""

_MIN_ROWS_FOR_SPACING: Final = 2


class DlisError(ValueError):
    """The DLIS file is not what the reader needs, with a reason that says why."""


class ImagePolarity(StrEnum):
    """Which way an image channel's values run: up with resistivity, or with conductivity.

    :class:`FmiImage` is resistivity, which is what the synthetic generator
    draws and so what the network learns. A processed FORGE image is not: 16A's
    channel is labelled ``1/OHMM`` and on all three labelled wells the picks
    only land on the image if high values are read as conductive (GE-0010,
    GE-0072). ``normalise`` takes a log and standardises, which removes scale
    and offset but not sign - so an image read as it is published reaches the
    network with every contrast inverted (GE-0073). The reader converts; this
    says when.
    """

    RESISTIVITY = "resistivity"
    CONDUCTIVITY = "conductivity"


_CONDUCTIVITY_UNITS: Final = frozenset({"1/ohmm", "1/ohm.m", "mho/m", "mmho/m", "s/m", "ms/m"})
_RESISTIVITY_UNITS: Final = frozenset({"ohmm", "ohm.m", "ohm-m", "ohm m"})

DYNAMIC_FULL_SCALE: Final = 255.0
"""Top of the 8-bit scale processed FMI deliverables are equalised onto.

Every labelled FORGE image holds 0-255 (16A and 16B 1-255, 58-32 0-255): a
histogram-equalised display product, not a physical conductivity. Equalising
a resistivity image gives the reflection of the equalised conductivity one, so
on this scale conversion is ``FULL + 1 - v`` - a rank reversal, nothing more.
A reciprocal would be wrong here, turning a uniform scale into a hyperbola.
"""

_DYNAMIC_SCALE_SLACK: Final = 1e-3
"""How far past 0-255 a value may sit and still be on the dynamic scale.

58-32's deliverable tops out at 255.00002 once stored as float32. Without
slack that one rounding sends a whole image down the reciprocal branch.
"""


def polarity_from_units(units: str) -> ImagePolarity | None:
    """The polarity a channel's units declare, or ``None`` when they say nothing."""
    key = units.strip().lower()
    if key in _CONDUCTIVITY_UNITS:
        return ImagePolarity.CONDUCTIVITY
    if key in _RESISTIVITY_UNITS:
        return ImagePolarity.RESISTIVITY
    return None


def to_resistivity(values: npt.ArrayLike) -> FloatArray:
    """Turn a conductivity image into the resistivity :class:`FmiImage` promises.

    Reflected on the dynamic scale when every finite value sits on it, else
    reciprocated, with non-positive conductivities left absent (``NaN``)
    because they have no resistivity. ``NaN`` gaps pass through unchanged.
    """
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return array.copy()
    if (
        float(finite.min()) >= -_DYNAMIC_SCALE_SLACK
        and float(finite.max()) <= DYNAMIC_FULL_SCALE + _DYNAMIC_SCALE_SLACK
    ):
        return DYNAMIC_FULL_SCALE + 1.0 - array
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(array > 0.0, 1.0 / array, np.nan)


class AzimuthReference(StrEnum):
    """What the image's azimuth axis is measured from.

    This is not a detail: a plane's dip azimuth is only meaningful once the
    reference is known, and getting it wrong rotates every orientation the
    model reports. A magnetically oriented tool gives north; an unoriented one
    gives highside, which needs the hole deviation to convert.
    """

    NORTH = "north"
    """Degrees clockwise from magnetic/true north; orientations are usable directly."""

    HIGHSIDE = "highside"
    """Degrees clockwise from borehole highside; needs HAzi/HDev to reach north."""

    UNKNOWN = "unknown"
    """The file does not say. Orientations must not be reported until it is resolved."""


@runtime_checkable
class ChannelLike(Protocol):
    """The slice of `dlisio`'s ``Channel`` this module actually uses.

    Declared so the assembly logic can be tested against a fake, instead of
    being reachable only with a multi-gigabyte DLIS file to hand.
    """

    name: str
    units: str

    def curves(self) -> npt.NDArray[np.generic]: ...


@dataclass(frozen=True, slots=True)
class FmiImage:
    """One unrolled FMI image strip with its axes and mask."""

    image: FloatArray
    """``(depth, azimuth)`` resistivity. No-data samples are ``NaN``."""

    depth_m: FloatArray
    """Measured depth per row, metres, strictly increasing."""

    azimuth_deg: FloatArray
    """Azimuth per column, degrees, in ``[0, 360)``."""

    pad_mask: BoolArray
    """``True`` where a sample is a real measurement; ``False`` in pad gaps."""

    azimuth_reference: AzimuthReference
    well: str = ""
    hole_diameter_m: float | None = None
    source_path: Path | None = None

    def __post_init__(self) -> None:
        rows, columns = self.image.shape
        if self.depth_m.shape != (rows,):
            raise DlisError(
                f"depth axis has {self.depth_m.shape} entries for an image of {rows} rows"
            )
        if self.azimuth_deg.shape != (columns,):
            raise DlisError(
                f"azimuth axis has {self.azimuth_deg.shape} entries "
                f"for an image of {columns} columns"
            )
        if self.pad_mask.shape != self.image.shape:
            raise DlisError(
                f"pad mask shape {self.pad_mask.shape} does not match image {self.image.shape}"
            )
        if rows >= _MIN_ROWS_FOR_SPACING and not bool(np.all(np.diff(self.depth_m) > 0.0)):
            raise DlisError("depth axis must increase downward with no repeats")
        if np.any(np.isfinite(self.image) & ~self.pad_mask):
            raise DlisError("a sample is marked as a pad gap but still carries a value")

    @property
    def coverage(self) -> float:
        """Fraction of the image that is real measurement rather than pad gap."""
        return float(self.pad_mask.mean())

    @property
    def md_range_m(self) -> tuple[float, float]:
        return float(self.depth_m[0]), float(self.depth_m[-1])

    @property
    def sample_spacing_m(self) -> float:
        """Median depth step. FMI is typically 0.1 in, about 2.5 mm."""
        if self.depth_m.size < _MIN_ROWS_FOR_SPACING:
            return 0.0
        return float(np.median(np.diff(self.depth_m)))

    def crop(self, start_m: float, stop_m: float) -> FmiImage:
        """The part of the strip within ``[start_m, stop_m)``.

        How a depth block is taken for evaluation or for a CI fixture.
        """
        rows = (self.depth_m >= start_m) & (self.depth_m < stop_m)
        if not rows.any():
            raise DlisError(
                f"no samples in {start_m}-{stop_m} m; strip covers "
                f"{self.md_range_m[0]:.1f}-{self.md_range_m[1]:.1f} m"
            )
        return FmiImage(
            image=self.image[rows],
            depth_m=self.depth_m[rows],
            azimuth_deg=self.azimuth_deg,
            pad_mask=self.pad_mask[rows],
            azimuth_reference=self.azimuth_reference,
            well=self.well,
            hole_diameter_m=self.hole_diameter_m,
            source_path=self.source_path,
        )


def depth_to_metres(values: npt.ArrayLike, unit: str) -> FloatArray:
    """Convert a depth axis to metres, refusing units we do not recognise."""
    key = unit.strip().lower()
    if key not in _DEPTH_UNITS:
        raise DlisError(
            f"depth unit {unit!r} is not one this reader knows "
            f"({', '.join(sorted(_DEPTH_UNITS))}). Refusing to guess: a wrong "
            "factor here would shift every pick."
        )
    return np.asarray(values, dtype=np.float64) * _DEPTH_UNITS[key]


def assemble_image(
    raw: npt.ArrayLike,
    *,
    no_data: float | Sequence[float] | None = None,
    azimuth_deg: npt.ArrayLike | None = None,
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Turn a raw ``(depth, button)`` array into an image, azimuth axis and mask.

    ``no_data`` is the file's null value, or several of them, if it declares
    any; samples equal to one become ``NaN``. ``NaN`` in the raw array is treated as no-data too,
    which is how `dlisio` represents absent samples.

    When no azimuth axis is given, buttons are assumed to be evenly spaced
    around the hole, which is what an unrolled, already-regridded FMI product
    looks like. Pass the real axis when the file provides one.
    """
    image = np.asarray(raw, dtype=np.float64)
    if image.ndim != _IMAGE_NDIM:
        raise DlisError(f"expected a 2-D (depth, button) array, got shape {image.shape}")
    if image.size == 0:
        raise DlisError("the image array is empty")

    missing = ~np.isfinite(image)
    sentinels = (no_data,) if isinstance(no_data, (int, float)) else (no_data or ())
    for sentinel in sentinels:
        if np.isfinite(sentinel):
            missing |= image == sentinel
    image = np.where(missing, np.nan, image)

    columns = image.shape[1]
    if azimuth_deg is None:
        axis = np.linspace(0.0, FULL_TURN_DEG, columns, endpoint=False)
    else:
        axis = np.asarray(azimuth_deg, dtype=np.float64) % FULL_TURN_DEG
        if axis.shape != (columns,):
            raise DlisError(f"azimuth axis has {axis.shape} entries for {columns} image columns")
    return image, axis, ~missing


def _find_channel(channels: Sequence[ChannelLike], names: Sequence[str], what: str) -> ChannelLike:
    by_name = {channel.name.upper(): channel for channel in channels}
    for name in names:
        if name in by_name:
            return by_name[name]
    if what == "image":
        # Fall back to any channel whose name looks like an image, so a tool
        # this list has never seen still works. The real 16A file is
        # TBEI3_IMAGE, which no fixed list would have guessed.
        suffixed = sorted(n for n in by_name if n.endswith(_IMAGE_CHANNEL_SUFFIX))
        if len(suffixed) == 1:
            log.info("using channel %s as the image", suffixed[0])
            return by_name[suffixed[0]]
        if len(suffixed) > 1:
            raise DlisError(
                f"several channels look like images ({', '.join(suffixed)}); "
                "pass image_channel to say which one"
            )
    raise DlisError(
        f"no {what} channel found. Looked for {', '.join(names)}; "
        f"the frame has {', '.join(sorted(by_name)) or 'none'}. "
        "Pass the channel name explicitly if this file uses another."
    )


@dataclass(frozen=True, slots=True)
class ReadOptions:
    """What the reader cannot safely work out for itself.

    Every field here is something that, guessed wrongly, would corrupt results
    quietly rather than loudly: the wrong channel, a rotated azimuth frame, a
    sentinel treated as data. They are defaults-off on purpose.
    """

    image_channel: str | None = None
    depth_channel: str | None = None
    azimuth_reference: AzimuthReference = AzimuthReference.UNKNOWN
    frame_index: int = 0
    no_data: float | Sequence[float] | None = None
    """Absent-sample sentinel, or several. See :data:`DLIS_ABSENT_VALUE`."""

    hole_diameter_m: float | None = None
    """Bit or calliper diameter, needed to turn an amplitude into a dip."""

    polarity: ImagePolarity | None = None
    """How the image channel's values run. ``None`` reads it from the channel's units.

    A file whose units say nothing (58-32's ``FMI_DYN``, 16B's
    ``TBI_DYN_TOH_FINAL``) is read as resistivity with a warning unless this
    is given: guessing conductivity would be as silent a choice as guessing
    resistivity, and resistivity is at least the contract.
    """


def read_fmi(path: Path | str, options: ReadOptions | None = None) -> FmiImage:
    """Read one FMI image frame from a DLIS file.

    Thin on purpose: it locates the frame and channels, hands the arrays to
    :func:`assemble_image` and :func:`depth_to_metres`, and does no
    interpretation of its own.

    ``azimuth_reference`` is a parameter rather than something guessed from the
    file, because getting it wrong silently rotates every orientation. Leave it
    ``UNKNOWN`` until it has been confirmed for the file in hand.

    ``no_data`` is likewise opt-in. Pass :data:`DLIS_ABSENT_VALUE` for a file
    that follows the usual SLB convention; the real FORGE 16A image does follow
    it but declares nothing, so the caller has to say so.
    """
    from dlisio import dlis  # noqa: PLC0415  (deferred: importing dlisio is slow)

    options = options if options is not None else ReadOptions()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")

    try:
        handle = dlis.load(str(path))
    except (RuntimeError, OSError) as error:
        # dlisio raises a bare RuntimeError that does not name the file, e.g.
        # "could not find visible record envelope pattern". MVP.md section 9
        # asks for clear errors on bad DLIS input, so say which file and why.
        raise DlisError(f"{path} is not readable as DLIS: {error}") from error

    with handle as files:
        if not files:
            raise DlisError(f"{path} holds no logical files")
        logical = files[0]
        frames = list(logical.frames)
        if not frames:
            raise DlisError(f"{path} holds no frames")
        if options.frame_index >= len(frames):
            raise DlisError(
                f"{path} has {len(frames)} frame(s); asked for index {options.frame_index}"
            )
        frame = frames[options.frame_index]
        if frame.encrypted:
            raise DlisError(f"{path} frame {options.frame_index} is encrypted")

        channels: list[ChannelLike] = list(frame.channels)
        image = _find_channel(
            channels,
            [options.image_channel.upper()] if options.image_channel else _IMAGE_CHANNELS,
            "image",
        )
        depth = _find_channel(
            channels,
            [options.depth_channel.upper()] if options.depth_channel else _DEPTH_CHANNELS,
            "depth",
        )
        well = next((origin.well_name or "" for origin in logical.origins), "")
        raw_image = image.curves()
        raw_depth = depth.curves()
        depth_unit = depth.units
        image_units = image.units

    pixels, azimuth_axis, mask = assemble_image(raw_image, no_data=options.no_data)
    polarity = options.polarity or polarity_from_units(image_units)
    if polarity is None:
        log.warning(
            "%s: image channel %s has units %r, which do not say whether it is resistivity "
            "or conductivity; reading it as resistivity. Pass ReadOptions(polarity=...) "
            "if that is wrong - it inverts every contrast the network sees (GE-0073).",
            path.name,
            image.name,
            image_units,
        )
    elif polarity is ImagePolarity.CONDUCTIVITY:
        log.info("%s: converting conductivity to resistivity", path.name)
        pixels = to_resistivity(pixels)
        mask = mask & np.isfinite(pixels)
    depth_m = depth_to_metres(raw_depth, depth_unit)
    if depth_m.size > 1 and depth_m[0] > depth_m[-1]:
        # Logs recorded coming out of the hole run bottom-up. Depth increases
        # downward by definition here, so the strip is flipped rather than
        # rejected: the real 16A image is recorded this way.
        log.info("%s: depth runs bottom-up; reversing to increase downward", path.name)
        depth_m = depth_m[::-1].copy()
        pixels = pixels[::-1].copy()
        mask = mask[::-1].copy()
    log.info(
        "%s: %d x %d image over %.1f-%.1f m, %.0f%% coverage",
        path.name,
        *pixels.shape,
        depth_m[0],
        depth_m[-1],
        100.0 * mask.mean(),
    )
    return FmiImage(
        image=pixels,
        depth_m=depth_m,
        azimuth_deg=azimuth_axis,
        pad_mask=mask,
        azimuth_reference=options.azimuth_reference,
        well=str(well),
        hole_diameter_m=options.hole_diameter_m,
        source_path=path,
    )
