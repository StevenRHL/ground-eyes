"""Rendering a borehole image strip for a viewer (GE-0023).

The viewer reads everything from the API (GE-0023's fourth criterion), and an
image strip is one of the things it needs. Serving the pixels as numbers would
be a megabyte of JSON per metre of hole, so the strip is rendered here and sent
as a PNG with the extent it covers.

The extent is the part that matters. A picture without it cannot be drawn
against anything: the viewer overlays fitted sinusoids on this strip, and the
only way those land in the right place is if the image says which depths and
which azimuths its edges correspond to. So :class:`StripImage` carries both,
and the viewer never has to guess.

The colour map and the percentile clip are the same ones the experiment figures
use, so the strip a reviewer sees in the browser is the strip in
`docs/figures/`.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.io.dlis import FmiImage

__all__ = ["CLIP_PERCENTILES", "COLOUR_MAP", "StripImage", "render_strip"]

log = logging.getLogger(__name__)

COLOUR_MAP: Final = "YlOrBr_r"
"""Conductive dark, resistive light: the FMI display convention.

Reversed because `FmiImage` is resistivity. Until GE-0073 the reader returned
the published conductivity, and the plain map drew that the conventional way
round by accident of the inversion; with the reader corrected, the map is.
"""
CLIP_PERCENTILES: Final = (2.0, 98.0)
"""Where the colour scale starts and stops.

The same clip the experiment figures use. A borehole image is log-normal with a
long tail, so without it a handful of extreme pixels take the whole scale and
the strip reads as flat.
"""

_LOG_FLOOR: Final = 1e-3
MAX_ROWS: Final = 4000
"""Rows sent at most.

A metre of FMI is 400 rows and a viewer's strip is a few hundred pixels tall,
so beyond this the extra rows are discarded by the browser rather than seen.
Downsampling is by striding, which keeps the extent exact.
"""


@dataclass(frozen=True, slots=True)
class StripImage:
    """A rendered strip and the extent it covers."""

    png: bytes
    md_start_m: float
    md_stop_m: float
    azimuth_start_deg: float
    azimuth_stop_deg: float
    n_rows: int
    n_columns: int
    hole_diameter_m: float | None = None
    """Needed to turn a pick's dip into a trace on this strip, so it travels with it."""

    def __post_init__(self) -> None:
        if not self.png:
            raise ValueError("a rendered strip cannot be empty")
        if self.md_stop_m <= self.md_start_m:
            raise ValueError(
                f"the strip covers {self.md_start_m} to {self.md_stop_m} m, which is "
                "empty or reversed"
            )


def render_strip(image: FmiImage, *, max_rows: int = MAX_ROWS) -> StripImage:
    """Render one strip to a PNG, carrying the extent a caller needs to draw on it.

    Pad gaps come out transparent rather than coloured. They hold no
    measurement, and painting them any colour at all invites a reader to
    interpret rock that was never touched (MVP.md section 3).
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    from matplotlib import colors  # noqa: PLC0415
    from matplotlib import image as mpimage  # noqa: PLC0415

    if max_rows < 1:
        raise ValueError(f"max_rows must be positive, got {max_rows}")
    stride = max(1, image.image.shape[0] // max_rows)
    pixels = image.image[::stride]
    live = image.pad_mask[::stride]

    shown = np.log10(np.clip(pixels, _LOG_FLOOR, None))
    finite = shown[np.isfinite(shown) & live]
    if finite.size == 0:
        raise ValueError("this strip has no measured samples to render")
    low, high = (float(value) for value in np.percentile(finite, CLIP_PERCENTILES))
    if high <= low:
        high = low + 1.0
    scaled = colors.Normalize(vmin=low, vmax=high, clip=True)(np.nan_to_num(shown, nan=low))
    rgba = matplotlib.colormaps[COLOUR_MAP](scaled)
    rgba[..., 3] = live.astype(float)

    sink = io.BytesIO()
    mpimage.imsave(sink, rgba, format="png")
    log.info("rendered a %d x %d strip (stride %d)", *pixels.shape, stride)
    return StripImage(
        png=sink.getvalue(),
        md_start_m=float(image.depth_m[0]),
        md_stop_m=float(image.depth_m[-1]),
        azimuth_start_deg=float(image.azimuth_deg[0]),
        azimuth_stop_deg=float(image.azimuth_deg[-1]),
        n_rows=int(pixels.shape[0]),
        n_columns=int(pixels.shape[1]),
        hole_diameter_m=image.hole_diameter_m,
    )
