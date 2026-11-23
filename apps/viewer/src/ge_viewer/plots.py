"""The four pictures the viewer draws (GE-0023).

All of them take ``ge_contract`` records and nothing else, so they can be tested
without a browser, a service or a borehole - and so the viewer keeps its promise
to read only what the API gave it.

One duplication is deliberate and worth flagging. :func:`trace_depths` repeats
the sinusoid equation from MVP.md section 3, which `dipnet.geometry` owns. The
alternative was for `apps/viewer` to depend on `dipnet`, which would pull torch
and dlisio into a presentation layer and cross the module boundary MVP.md
section 5 draws. Three lines of cosine, pointed at their source of truth, is
the cheaper of the two mistakes - and the overlay makes any error in them
immediately visible, which is not true of most duplicated code.

Confidence colours the picks everywhere it appears, because the review queue is
the product (experiment 7) and a reviewer should be able to see at a glance
which picks the model was unsure about.
"""

from __future__ import annotations

import io
import math
from typing import Final, cast

import numpy as np
import numpy.typing as npt
from ge_contract import DipPickValue, UncertaintyRecord
from matplotlib import colormaps
from matplotlib import image as mpimage
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.projections.polar import PolarAxes

__all__ = [
    "CONFIDENCE_MAP",
    "dip_value",
    "image_strip",
    "rose_diagram",
    "stereonet",
    "tadpole",
    "trace_depths",
]

FloatArray = npt.NDArray[np.float64]

CONFIDENCE_MAP: Final = "viridis"
"""Colour scale for confidence. Perceptually uniform, so "darker" means one thing."""

FULL_TURN_DEG: Final = 360.0
ROSE_BINS: Final = 24
"""15-degree petals: fine enough to show a fracture set, coarse enough to be stable."""

_MIN_FOR_PLOT: Final = 1


def _legend(axis: PolarAxes) -> None:
    """Draw a legend only when there is something in it.

    Matplotlib warns rather than skipping, and a run with no picks at all is a
    normal thing for the viewer to be asked to draw.
    """
    if axis.get_legend_handles_labels()[1]:
        axis.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.18, 1.1))


def _polar(figure: Figure) -> PolarAxes:
    """A polar axis, typed as one.

    ``add_subplot(projection="polar")`` is annotated as returning a plain
    ``Axes``, so the polar-only calls below are invisible to the type checker
    without this.
    """
    return cast(PolarAxes, figure.add_subplot(111, projection="polar"))


def dip_value(record: UncertaintyRecord) -> DipPickValue:
    """The pick inside a ``dip_pick`` record.

    The contract's ``value`` is a union - continuous quantities put a bare
    number there - so every plot would otherwise need a type-checker escape at
    each field it touches. Narrowing once, and raising on a record that is not
    a pick, turns a scattering of ignores into one honest check.
    """
    value = record.value
    if not isinstance(value, DipPickValue):
        raise TypeError(
            f"this record carries {record.quantity!r}, not a dip pick, so it has no "
            "dip or azimuth to draw"
        )
    return value


def _confidence(record: UncertaintyRecord) -> float:
    """A record's confidence. ``ge_contract`` requires one, so this cannot be absent."""
    return float(record.confidence)


def _dip(record: UncertaintyRecord) -> float:
    return float(dip_value(record).dip_deg)


def _azimuth(record: UncertaintyRecord) -> float:
    return float(dip_value(record).azimuth_deg)


def trace_depths(
    record: UncertaintyRecord,
    azimuth_deg: FloatArray,
    hole_diameter_m: float,
) -> FloatArray:
    """Where this pick's trace crosses each azimuth, in metres MD.

    ``z(phi) = z0 + (D / 2) * tan(theta) * cos(phi - alpha)`` - MVP.md section
    3. The canonical implementation is
    :func:`dipnet.geometry.sinusoid_depth_m`; see the module docstring for why
    it is repeated here rather than imported.
    """
    if hole_diameter_m <= 0.0:
        raise ValueError(f"the hole diameter must be positive, got {hole_diameter_m}")
    amplitude = 0.5 * hole_diameter_m * math.tan(math.radians(_dip(record)))
    return np.asarray(
        record.where.md_m + amplitude * np.cos(np.radians(azimuth_deg - _azimuth(record)))
    )


def image_strip(
    png: bytes,
    extent: tuple[float, float, float, float],
    records: list[UncertaintyRecord],
    hole_diameter_m: float | None,
) -> Figure:
    """The strip with every pick drawn on it, coloured by confidence.

    Without a hole diameter the picks cannot be drawn at all - a dip becomes a
    trace only through the borehole's width - so the strip is shown bare and
    says so, rather than drawing flat lines that look like near-horizontal
    features.
    """
    figure = Figure(figsize=(6.0, 9.0))
    axis = figure.add_subplot(111)
    axis.imshow(mpimage.imread(io.BytesIO(png)), aspect="auto", extent=extent)

    if hole_diameter_m is None:
        axis.set_title("no hole diameter: picks cannot be drawn on this strip", fontsize=9)
    elif records:
        azimuth = np.linspace(extent[0], extent[1], 361)
        scale = Normalize(vmin=0.0, vmax=1.0)
        colours = colormaps[CONFIDENCE_MAP]
        for record in records:
            axis.plot(
                azimuth,
                trace_depths(record, azimuth, hole_diameter_m),
                color=colours(scale(_confidence(record))),
                linewidth=1.1,
                alpha=0.9,
            )
        figure.colorbar(
            ScalarMappable(norm=scale, cmap=CONFIDENCE_MAP),
            ax=axis,
            label="confidence",
            fraction=0.046,
        )
    axis.set_ylim(extent[2], extent[3])
    axis.set_xlabel("image column (deg)", fontsize=9)
    axis.set_ylabel("depth (m MD)", fontsize=9)
    figure.tight_layout()
    return figure


def tadpole(records: list[UncertaintyRecord]) -> Figure:
    """Dip against depth, each pick a dot with a tail pointing down-dip.

    The standard way a dipmeter log is read: the dot's position gives depth and
    dip, and the tail's direction gives azimuth, so all three are legible at
    once without a second axis.
    """
    figure = Figure(figsize=(4.4, 9.0))
    axis = figure.add_subplot(111)
    if len(records) >= _MIN_FOR_PLOT:
        scale = Normalize(vmin=0.0, vmax=1.0)
        colours = colormaps[CONFIDENCE_MAP]
        for record in records:
            dip, depth = _dip(record), record.where.md_m
            colour = colours(scale(_confidence(record)))
            axis.plot([dip], [depth], marker="o", markersize=4, color=colour)
            # The tail is drawn in axis units, so its length is cosmetic and
            # only its direction carries meaning.
            angle = math.radians(_azimuth(record))
            axis.plot(
                [dip, dip + 6.0 * math.sin(angle)],
                [depth, depth - 0.06 * math.cos(angle)],
                color=colour,
                linewidth=0.9,
            )
    axis.set_xlim(0.0, 90.0)
    axis.invert_yaxis()
    axis.set_xlabel("dip (deg)", fontsize=9)
    axis.set_ylabel("depth (m MD)", fontsize=9)
    axis.set_title("Tadpole: tail points down-dip", fontsize=10)
    figure.tight_layout()
    return figure


def stereonet(
    predicted: list[UncertaintyRecord],
    expert: list[UncertaintyRecord],
) -> Figure:
    """Equal-area lower-hemisphere plot of both sets' poles.

    Poles rather than planes: a fracture set is a cluster of poles, and reading
    clusters is what this plot is for (MVP.md section 6.5). Expert picks are
    drawn behind the predictions so a reader sees what was expected first.
    """
    figure = Figure(figsize=(5.4, 5.4))
    axis = _polar(figure)
    axis.set_theta_zero_location("N")
    axis.set_theta_direction(-1)

    for records, style in (
        (expert, {"color": "tab:green", "marker": "o", "label": "expert", "s": 26}),
        (predicted, {"color": "tab:blue", "marker": "^", "label": "predicted", "s": 18}),
    ):
        if not records:
            continue
        # A plane dipping theta towards alpha has its pole plunging (90 - theta)
        # towards alpha + 180. Equal-area radius: sqrt(2) sin((90 - plunge)/2).
        azimuth = np.radians([(_azimuth(r) + 180.0) % FULL_TURN_DEG for r in records])
        plunge = np.radians([90.0 - _dip(r) for r in records])
        radius = np.sqrt(2.0) * np.sin((np.pi / 2.0 - plunge) / 2.0)
        axis.scatter(azimuth, radius, alpha=0.75, **style)  # type: ignore[arg-type]

    axis.set_rmax(1.0)
    axis.set_yticklabels([])
    axis.set_title("Stereonet: poles to planes, equal area", fontsize=10)
    _legend(axis)
    figure.tight_layout()
    return figure


def rose_diagram(
    predicted: list[UncertaintyRecord],
    expert: list[UncertaintyRecord],
) -> Figure:
    """Dip-azimuth histogram, predicted against expert.

    Normalised to each set's own maximum. The two sets are rarely the same size
    - this model returns far more picks than the expert logged (GE-0019) - and
    without normalising, the shape of the smaller one is invisible.
    """
    figure = Figure(figsize=(5.4, 5.4))
    axis = _polar(figure)
    axis.set_theta_zero_location("N")
    axis.set_theta_direction(-1)

    edges = np.linspace(0.0, FULL_TURN_DEG, ROSE_BINS + 1)
    width = np.radians(FULL_TURN_DEG / ROSE_BINS)
    for records, colour, label in (
        (expert, "tab:green", "expert"),
        (predicted, "tab:blue", "predicted"),
    ):
        if not records:
            continue
        counts, _ = np.histogram([_azimuth(r) for r in records], bins=edges)
        peak = counts.max()
        axis.bar(
            np.radians(edges[:-1]) + width / 2.0,
            counts / peak if peak else counts,
            width=width,
            color=colour,
            alpha=0.45,
            label=label,
        )
    axis.set_yticklabels([])
    axis.set_title("Rose: dip azimuth, each set to its own maximum", fontsize=10)
    _legend(axis)
    figure.tight_layout()
    return figure
