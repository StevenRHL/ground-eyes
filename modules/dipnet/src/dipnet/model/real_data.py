"""Real labelled strips for training: expert picks drawn onto real FMI (GE-0074).

Until GE-0074 the network learned from synthetic strips alone, plus a threshold
fitted on 54 real picks. GE-0070 to GE-0073 made a real alternative possible:
58-32 publishes 2,312 picks, GE-0071 put the image under every one of them,
GE-0072 established that image's azimuth axis (north, clockwise, -1 deg), and
GE-0073 made `read_fmi` hand back resistivity the way the generator draws it.

So a pick can be drawn here the way the generator draws a plane: the same
sinusoid equation (:func:`dipnet.geometry.sinusoid_depth_m`), the pick rotated
into the borehole frame by the logged survey
(:func:`dipnet.eval.alignment.apparent_plane`), and the image columns mapped to
angles around the hole by the established axis
(:func:`dipnet.eval.azimuth.radial_angles_deg`). The result is a
:class:`~dipnet.model.data.StripTensors` like any synthetic one, so the loss
and the network need no change.

Two things are different from synthetic labels and are worth knowing:

* **Expert picks are not every feature.** A real strip's background is "not
  picked", not "certainly not a fracture". Nothing is down-weighted for that
  here; the per-batch positive weight in :mod:`dipnet.model.losses` already
  balances a sparse mask, and the handoff of GE-0074 records the choice.
* **Only wells with an established axis can be drawn.** A pick drawn on an
  axis nobody could establish (16A, GE-0026) would put the label on the wrong
  side of the hole. :class:`LabelledWell` refuses a well without one.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch

from dipnet.eval.alignment import apparent_plane
from dipnet.eval.azimuth import ColumnFrame, Handedness, ImageAxis, radial_angles_deg
from dipnet.geometry import sinusoid_depth_m
from dipnet.io import wells
from dipnet.io.dlis import FmiImage
from dipnet.io.picks import Pick, load_picks
from dipnet.io.survey import Survey, read_survey
from dipnet.model.data import StripTensors, normalise
from dipnet.synth.generator import BACKGROUND_CLASS, CLASS_INDEX

__all__ = [
    "DEFAULT_HALF_BAND_M",
    "DrawnPick",
    "LabelledWell",
    "label_window",
    "load_labelled_well",
    "prepare_picks",
    "real_strips",
    "to_real_tensors",
]

log = logging.getLogger(__name__)

DEFAULT_HALF_BAND_M: Final = 0.005
"""Half the drawn thickness of a labelled trace, metres.

Five millimetres either side, so about four rows at FMI's 2.5 mm sampling:
the median thickness the generator draws (`07-fit-and-accuracy`), and the
trace tolerance the alignment gate scored these picks at
(`configs/alignment.yaml`). Wider would teach the network that a trace is the
disturbed rock beside it; narrower would ask for a registration the depth gate
measured only to about a centimetre on 58-32.
"""

MIN_WINDOW_COVERAGE: Final = 0.3
"""A window whose pads measured less than this is skipped: too little rock to learn from."""


@dataclass(frozen=True)
class DrawnPick:
    """A pick with everything drawing it needs, computed once rather than per window."""

    pick: Pick
    plane: object
    """The pick in the borehole frame (`dipnet.geometry.Plane`)."""

    diameter_m: float
    reach_m: float
    """How far above or below its centre depth the trace can extend."""

    angles_deg: np.ndarray
    """Angle around the hole for each image column, under the well's axis, at this depth."""


def prepare_picks(
    picks: Sequence[Pick], survey: Survey, axis: ImageAxis, azimuth_deg: np.ndarray
) -> tuple[DrawnPick, ...]:
    """Rotate every pick into the borehole frame once, in depth order."""
    prepared = []
    for pick in sorted(picks, key=lambda p: p.md_m):
        plane, diameter = apparent_plane(pick, survey)
        prepared.append(
            DrawnPick(
                pick=pick,
                plane=plane,
                diameter_m=diameter,
                reach_m=_reach_m(pick, diameter),
                angles_deg=radial_angles_deg(axis, azimuth_deg, survey.at(pick.md_m)),
            )
        )
    return tuple(prepared)


@dataclass(frozen=True)
class LabelledWell:
    """One well's image, survey, picks and established axis, held for drawing."""

    well: str
    image: FmiImage
    survey: Survey
    picks: tuple[Pick, ...]
    axis: ImageAxis
    allowed_m: tuple[tuple[float, float], ...]
    """Depth intervals strips may be cut from; everything else is withheld."""

    drawn: tuple[DrawnPick, ...] = ()
    """The picks prepared for drawing; filled in by :func:`load_labelled_well`."""

    def __post_init__(self) -> None:
        if not self.allowed_m:
            raise ValueError(f"{self.well}: no depth interval is allowed for training")
        if not self.drawn:
            object.__setattr__(
                self,
                "drawn",
                prepare_picks(self.picks, self.survey, self.axis, self.image.azimuth_deg),
            )
        object.__setattr__(
            self, "_centres", np.array([d.pick.md_m for d in self.drawn], dtype=np.float64)
        )
        object.__setattr__(self, "_max_reach", max((d.reach_m for d in self.drawn), default=0.0))

    def near(self, top_m: float, bottom_m: float, margin_m: float) -> tuple[DrawnPick, ...]:
        """The prepared picks whose trace could reach ``[top_m, bottom_m]``."""
        centres: np.ndarray = self._centres  # type: ignore[attr-defined]
        reach: float = self._max_reach + margin_m  # type: ignore[attr-defined]
        low = int(np.searchsorted(centres, top_m - reach, side="left"))
        high = int(np.searchsorted(centres, bottom_m + reach, side="right"))
        return self.drawn[low:high]


def load_labelled_well(well: str, allowed_m: Sequence[tuple[float, float]]) -> LabelledWell:
    """Read a well's image, survey and picks, refusing one whose axis is not established."""
    spec = wells.WELL_IMAGES.get(well)
    if spec is None or spec.axis is None:
        raise ValueError(
            f"{well!r} has no established image axis (experiments/14_well_alignment.py), "
            "so its picks cannot be drawn as masks"
        )
    frame, hand, offset = spec.axis
    path = wells.image_path(well)
    image = wells.read_well_image(well)
    assert path is not None  # read_well_image raised otherwise
    return LabelledWell(
        well=well,
        image=image,
        survey=read_survey(path),
        picks=tuple(load_picks(well)),
        axis=ImageAxis(ColumnFrame(frame), Handedness(hand), offset),
        allowed_m=tuple((float(a), float(b)) for a, b in allowed_m),
    )


def _reach_m(pick: Pick, diameter_m: float) -> float:
    """How far up or down the hole a pick's trace can reach from its centre depth."""
    return 0.5 * diameter_m * math.tan(math.radians(min(pick.dip_deg, 89.5)))


def label_window(
    window: FmiImage,
    drawn: Sequence[DrawnPick],
    *,
    half_band_m: float = DEFAULT_HALF_BAND_M,
) -> np.ndarray:
    """``(H, W)`` int64 class mask of every prepared pick whose trace crosses ``window``.

    Picks are drawn in depth order, so where two traces cross the deeper one
    wins - the same rule the generator uses. Pad gaps are left as background;
    the loss ignores them anyway, because they are not measured. ``window``
    must share the image's columns the picks were prepared against.
    """
    classes = np.full(window.image.shape, BACKGROUND_CLASS, dtype=np.int64)
    top, bottom = window.md_range_m
    for item in drawn:
        reach = item.reach_m + half_band_m
        if item.pick.md_m + reach < top or item.pick.md_m - reach > bottom:
            continue
        depth = sinusoid_depth_m(item.plane, item.angles_deg, item.diameter_m)  # type: ignore[arg-type]
        on = np.abs(window.depth_m[:, None] - depth[None, :]) <= half_band_m
        classes[on] = CLASS_INDEX[item.pick.feature_type]
    classes[~window.pad_mask] = BACKGROUND_CLASS
    return classes


def to_real_tensors(window: FmiImage, classes: np.ndarray) -> StripTensors:
    """One labelled real window as tensors, exactly as a synthetic strip is built."""
    pad_mask = torch.from_numpy(np.asarray(window.pad_mask, dtype=bool))
    normalised = normalise(window.image, window.pad_mask)
    labels = torch.from_numpy(np.asarray(classes, dtype=np.int64))
    return StripTensors(
        features=torch.stack([normalised, pad_mask.to(torch.float32)]),
        on_feature=(labels != BACKGROUND_CLASS).to(torch.float32),
        classes=labels,
        pad_mask=pad_mask,
    )


def real_strips(
    sources: Sequence[LabelledWell],
    *,
    rows: int,
    seed: int,
    half_band_m: float = DEFAULT_HALF_BAND_M,
) -> Iterator[StripTensors]:
    """An endless, seeded stream of labelled real windows of ``rows`` rows.

    Each draw picks a well in proportion to its allowed depth, then a start
    depth uniformly inside one of its allowed intervals, so every allowed metre
    is equally likely and no withheld metre is ever read. Windows whose pads
    measured too little are skipped rather than drawn again from the same spot.
    """
    if rows < 1:
        raise ValueError(f"rows must be positive, got {rows}")
    rng = np.random.default_rng(seed)
    spans = [
        (source, start, stop)
        for source in sources
        for start, stop in source.allowed_m
        if stop - start > rows * source.image.sample_spacing_m
    ]
    if not spans:
        raise ValueError("no allowed interval is long enough for one window")
    lengths = np.array([stop - start for _, start, stop in spans], dtype=np.float64)
    weights = lengths / lengths.sum()
    while True:
        source, start, stop = spans[int(rng.choice(len(spans), p=weights))]
        height = rows * source.image.sample_spacing_m
        top = float(rng.uniform(start, stop - height))
        window = _rows_from(source.image, top, rows)
        if window is None or window.coverage < MIN_WINDOW_COVERAGE:
            continue
        low, high = window.md_range_m
        classes = label_window(window, source.near(low, high, half_band_m), half_band_m=half_band_m)
        yield to_real_tensors(window, classes)


def _rows_from(image: FmiImage, top_m: float, rows: int) -> FmiImage | None:
    """Exactly ``rows`` rows of ``image`` starting at the first sample at or below ``top_m``."""
    first = int(np.searchsorted(image.depth_m, top_m))
    if first + rows > image.depth_m.size:
        return None
    sl = slice(first, first + rows)
    return dataclasses.replace(
        image,
        image=image.image[sl],
        depth_m=image.depth_m[sl],
        pad_mask=image.pad_mask[sl],
    )
