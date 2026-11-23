"""What is the image's azimuth axis measured from? (GE-0026)

GE-0010 drew the published 16A picks over the real image and found their depths
confirmed and their azimuths not: turning every sinusoid half a turn scored the
same (t = -1.0), while the identical measurement recovered the azimuth of
traces planted on synthetic strips (t = +7.0). So the null was about the real
image. This module is the follow-up it asked for.

Three things were wrong with treating that null as "the azimuth is unconfirmed".

**The half-turn control was not a control.** It rotates the trace by exactly
180 degrees. Over the picked interval of 16A the tool's relative bearing runs
147 to 234 degrees, a median of 188 - so "half a turn" is, to within 8 degrees,
the rotation between a highside-referenced axis and a tool-referenced one. If
the image is one and the reader assumes the other, the control is a second
near-correct hypothesis rather than a wrong one, and scoring the same as it is
what a *successful* measurement looks like. One alternative tested one way
round cannot tell that apart from no signal, which is why this module sweeps
the whole turn instead.

**A reference is not a constant offset.** An unrolled image is drawn by angle
around the borehole axis, and a compass bearing is a horizontal projection. The
two agree only in a vertical hole. Over a full turn at 16A's 69 degrees of
deviation they drift apart by up to 27 degrees (19 degrees rms), so the
north hypothesis is not the highside hypothesis plus a number - it is a
different, non-linear map from column to angle, and modelling it as a rotation
leaves an error the size of the thing being measured. :func:`radial_angles_deg`
builds each candidate map properly.

**The scored band was wider than the trace.** A boxcar of +/- 5 mm centred on
the trace responds to the disturbed rock around a fracture as much as to the
fracture, and that halo is roughly symmetric, so a half-turn error still lands
in it. :class:`TraceKernel` offers a matched filter - the same band minus two
flanking bands - which answers to a local anomaly and not to a broad one.

The sweep searches 360 offsets for each candidate frame, handedness and kernel,
so a peak found by searching is not evidence on its own, and two further
statistics carry the verdict instead. Every peak is refitted on half the picks
and scored on the other half, where the offset arrives fixed and nothing is
searched (:attr:`AzimuthSweep.held_out_t`). And because even that still asks
only whether *some* offset scores well on average - which a boxcar partly
answers in depth rather than azimuth - :attr:`AzimuthSweep.rayleigh_p` asks the
question actually in doubt: do the individual picks concentrate on one offset
at all? That one no search can inflate.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import yaml

from dipnet.eval.alignment import (
    AlignmentConfig,
    TraceScorer,
    apparent_plane,
    normalised_ranks,
)
from dipnet.geometry import FULL_TURN_DEG, borehole_frame, sinusoid_depth_m
from dipnet.io.dlis import FmiImage
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root
from dipnet.io.survey import Survey, SurveyPoint

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "AzimuthConfig",
    "AzimuthReport",
    "AzimuthSweep",
    "ColumnFrame",
    "ColumnSums",
    "Handedness",
    "ImageAxis",
    "TraceKernel",
    "TraceSweep",
    "radial_angles_deg",
    "sweep_azimuth",
]

FloatArray = npt.NDArray[np.float64]

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "azimuth.yaml"

_MIN_PICKS_FOR_T: Final = 2
_INVERSE_GRID_STEP_DEG: Final = 0.25
"""Resolution of the north-to-highside map's inversion. Finer than the 1 degree columns."""


class ColumnFrame(StrEnum):
    """What an image column's angle might be measured from.

    These are not interchangeable rotations of one another: only
    :attr:`HIGHSIDE` and :attr:`TOOL` differ by an angle, and even that angle
    varies with depth. :attr:`NORTH` is a different map (see the module
    docstring).
    """

    NORTH = "north"
    """Compass bearing of the radial direction: a horizontal projection."""

    HIGHSIDE = "highside"
    """Angle around the hole axis from the hole's up-facing side."""

    TOOL = "tool"
    """Angle around the hole axis from the tool's own reference, ``TBEI_RB`` from highside."""


class Handedness(StrEnum):
    """Which way an image column's angle increases, looking down the hole.

    Swept because it is the one convention error a rotation cannot absorb: a
    mirrored axis is a reflection, so no offset in the sweep can stand in for
    it, and every orientation read off the image would be reflected about the
    reference direction rather than rotated away from it.
    """

    CLOCKWISE = "clockwise"
    COUNTERCLOCKWISE = "counterclockwise"

    @property
    def sign(self) -> float:
        return 1.0 if self is Handedness.CLOCKWISE else -1.0


@dataclass(frozen=True, slots=True)
class ImageAxis:
    """One complete reading of an image's azimuth axis.

    An axis needs three things settled before a trace can be drawn on it: what
    column zero is measured from, which way the angle runs, and how far the
    whole thing is rotated from that nominal reference. A sweep is a search
    over these, and its verdict is one of them - so the same object that
    describes a candidate also describes the answer, and an overlay drawn from
    it cannot quietly mean something else.
    """

    frame: ColumnFrame
    handedness: Handedness = Handedness.CLOCKWISE
    offset_deg: float = 0.0

    def __str__(self) -> str:
        return f"{self.frame}, {self.handedness}, {self.offset_deg:+.0f} deg"


class TraceKernel(StrEnum):
    """How the pixels near a trace are turned into one contrast number."""

    BOXCAR = "boxcar"
    """Mean rank within the tolerance band: the GE-0010 measurement, kept for continuity."""

    MATCHED = "matched"
    """Band mean minus the mean of two flanking bands: answers to a local anomaly only."""


@dataclass(frozen=True, slots=True)
class AzimuthConfig:
    """Settings for the azimuth sweep, from ``configs/azimuth.yaml``."""

    alignment: AlignmentConfig
    """The GE-0010 scoring settings, inherited unchanged so the two measurements compare."""

    sweep_step_deg: float
    matched_gap_m: float
    matched_flank_m: float
    frames: tuple[ColumnFrame, ...]
    handedness: tuple[Handedness, ...]
    kernels: tuple[TraceKernel, ...]
    min_peak_t: float
    min_held_out_t: float
    max_rayleigh_p: float

    def __post_init__(self) -> None:
        if not 0.0 < self.sweep_step_deg <= FULL_TURN_DEG:
            raise ValueError(f"sweep step must be in (0, 360], got {self.sweep_step_deg}")
        if self.matched_gap_m < 0.0 or self.matched_flank_m <= 0.0:
            raise ValueError("the matched filter needs a non-negative gap and a positive flank")
        if not (self.frames and self.handedness and self.kernels):
            raise ValueError("the sweep needs at least one frame, handedness and kernel")
        if self.min_peak_t <= 0.0 or self.min_held_out_t <= 0.0:
            raise ValueError("the verdict thresholds must be positive")
        if not 0.0 < self.max_rayleigh_p < 1.0:
            raise ValueError(f"max_rayleigh_p must be in (0, 1), got {self.max_rayleigh_p}")

    @property
    def offsets_deg(self) -> FloatArray:
        """The offsets swept, from zero up to just under a full turn."""
        count = int(round(FULL_TURN_DEG / self.sweep_step_deg))
        return np.arange(count, dtype=np.float64) * self.sweep_step_deg

    @classmethod
    def from_yaml(
        cls,
        path: Path | str = DEFAULT_CONFIG_PATH,
        *,
        alignment: AlignmentConfig | None = None,
    ) -> AzimuthConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            alignment=alignment if alignment is not None else AlignmentConfig.from_yaml(),
            sweep_step_deg=float(raw["sweep_step_deg"]),
            matched_gap_m=float(raw["matched_gap_m"]),
            matched_flank_m=float(raw["matched_flank_m"]),
            frames=tuple(ColumnFrame(name) for name in raw["frames"]),
            handedness=tuple(Handedness(name) for name in raw["handedness"]),
            kernels=tuple(TraceKernel(name) for name in raw["kernels"]),
            min_peak_t=float(raw["min_peak_t"]),
            min_held_out_t=float(raw["min_held_out_t"]),
            max_rayleigh_p=float(raw["max_rayleigh_p"]),
        )


def radial_angles_deg(
    axis: ImageAxis,
    column_deg: npt.ArrayLike,
    point: SurveyPoint,
) -> FloatArray:
    """Angle around the hole axis, clockwise from highside, for image columns.

    This is the conversion the sweep is really testing, and the only place that
    knows what a reading of the axis means. The sinusoid equation lives in the
    borehole frame - a trace's depth is a cosine of the angle around the hole
    axis - so every candidate reference has to be turned into that angle before
    a pick can be drawn on it.

    Pass the result to :func:`dipnet.geometry.sinusoid_depth_m` to get the
    trace's depths. Returns an array shaped like ``column_deg``.
    """
    requested = axis.handedness.sign * np.asarray(column_deg, dtype=np.float64) + axis.offset_deg
    return _frame_angles_deg(axis.frame, requested, point)


def _frame_angles_deg(
    frame: ColumnFrame,
    column_deg: npt.ArrayLike,
    point: SurveyPoint,
) -> FloatArray:
    """The frame's own map, with handedness and offset already applied.

    ``HIGHSIDE`` is the identity and ``TOOL`` a shift by the logged relative
    bearing. ``NORTH`` is neither: it inverts the compass bearing of the radial
    direction, which is a horizontal projection and so non-linear in a deviated
    hole.
    """
    columns = np.asarray(column_deg, dtype=np.float64)
    if frame is ColumnFrame.HIGHSIDE:
        return columns % FULL_TURN_DEG
    if frame is ColumnFrame.TOOL:
        if point.relative_bearing_deg is None:
            raise ValueError(
                "the tool-referenced frame needs a relative bearing, and the survey "
                "carries none at this depth (TBEI_RB is absent from the file)"
            )
        return (columns + point.relative_bearing_deg) % FULL_TURN_DEG
    return _bearing_to_radial_deg(columns, point)


def _bearing_to_radial_deg(bearing_deg: FloatArray, point: SurveyPoint) -> FloatArray:
    """Invert the radial-angle-to-compass-bearing map for one survey point.

    The forward map is built on a fine grid and inverted by interpolating the
    radial direction's unit vector rather than its angle, so the wrap at 360
    degrees needs no special case. The grid is tiled over three turns because
    the bearing is periodic and a target may sit either side of the seam.
    """
    highside, across, _ = borehole_frame(point.deviation_deg, point.azimuth_deg)
    grid = np.arange(0.0, FULL_TURN_DEG, _INVERSE_GRID_STEP_DEG)
    radians = np.radians(grid)
    radial = np.cos(radians)[:, None] * highside + np.sin(radians)[:, None] * across
    bearing = np.degrees(np.arctan2(radial[:, 1], radial[:, 0])) % FULL_TURN_DEG

    order = np.argsort(bearing)
    known = np.concatenate(
        [bearing[order] - FULL_TURN_DEG, bearing[order], bearing[order] + FULL_TURN_DEG]
    )
    cosines = np.tile(np.cos(radians[order]), 3)
    sines = np.tile(np.sin(radians[order]), 3)
    targets = np.asarray(bearing_deg, dtype=np.float64) % FULL_TURN_DEG
    flat = targets.ravel()
    angle = np.arctan2(np.interp(flat, known, sines), np.interp(flat, known, cosines))
    return np.asarray(np.degrees(angle).reshape(targets.shape) % FULL_TURN_DEG)


@dataclass(frozen=True, slots=True)
class ColumnSums:
    """Per-column running sums of a window's ranks, so a band mean is two lookups.

    The sweep scores tens of thousands of traces against the same window. Each
    one needs the mean rank in a narrow depth band whose centre varies by
    column, which as a mask over the window would be a million element reads
    per trace. Cumulative sums down each column turn it into a subtraction, and
    the whole sweep into index arithmetic.
    """

    depth_m: FloatArray
    rank_cumsum: FloatArray
    """``(rows + 1, columns)``; absent pixels contribute nothing."""

    live_cumsum: FloatArray
    """``(rows + 1, columns)`` count of real measurements, so a mean has a denominator."""

    @classmethod
    def from_window(cls, window: FmiImage) -> ColumnSums:
        ranks = normalised_ranks(window.image)
        live = np.isfinite(ranks)
        values = np.where(live, ranks, 0.0)
        zero = np.zeros((1, ranks.shape[1]), dtype=np.float64)
        return cls(
            depth_m=window.depth_m,
            rank_cumsum=np.concatenate([zero, np.cumsum(values, axis=0)]),
            live_cumsum=np.concatenate([zero, np.cumsum(live, axis=0, dtype=np.float64)]),
        )

    def band_totals(self, centres_m: FloatArray, half_m: float) -> tuple[FloatArray, FloatArray]:
        """Summed ranks and live-pixel counts in each column's band.

        ``centres_m`` is ``(..., columns)``; the result keeps the leading axes,
        summed over the columns, so a whole sweep comes back at once.
        """
        if centres_m.shape[-1] != self.rank_cumsum.shape[1]:
            raise ValueError(
                f"{centres_m.shape[-1]} trace centres for {self.rank_cumsum.shape[1]} image columns"
            )
        low = np.searchsorted(self.depth_m, centres_m - half_m, side="left")
        high = np.searchsorted(self.depth_m, centres_m + half_m, side="right")
        columns = np.arange(centres_m.shape[-1])
        ranks = self.rank_cumsum[high, columns] - self.rank_cumsum[low, columns]
        counts = self.live_cumsum[high, columns] - self.live_cumsum[low, columns]
        return ranks.sum(axis=-1), counts.sum(axis=-1)

    def score(
        self,
        centres_m: FloatArray,
        kernel: TraceKernel,
        scorer: TraceScorer,
        config: AzimuthConfig,
    ) -> FloatArray:
        """Contrast of each trace in ``centres_m``; ``NaN`` where it cannot be measured."""
        band, count = self.band_totals(centres_m, scorer.tolerance_m)
        enough = count >= scorer.min_pixels
        centre = np.divide(band, count, out=np.full(band.shape, np.nan), where=enough)
        if kernel is TraceKernel.BOXCAR:
            return np.asarray(scorer.polarity * (centre - 0.5))
        inner = scorer.tolerance_m + config.matched_gap_m
        outer = inner + config.matched_flank_m
        wide, wide_count = self.band_totals(centres_m, outer)
        near, near_count = self.band_totals(centres_m, inner)
        flank_count = wide_count - near_count
        flank = np.divide(
            wide - near,
            flank_count,
            out=np.full(band.shape, np.nan),
            where=flank_count >= scorer.min_pixels,
        )
        return np.asarray(scorer.polarity * (centre - flank))


@dataclass(frozen=True, slots=True)
class TraceSweep:
    """One pick's contrast against offset, for one frame, handedness and kernel."""

    md_m: float
    feature_type: str
    contrast: FloatArray
    """Contrast at each offset in :attr:`AzimuthConfig.offsets_deg`; ``NaN`` where unmeasurable."""


@dataclass(frozen=True, slots=True)
class AzimuthSweep:
    """The sweep across picks for one frame, handedness and kernel."""

    frame: ColumnFrame
    handedness: Handedness
    kernel: TraceKernel
    offsets_deg: FloatArray
    traces: tuple[TraceSweep, ...]

    @property
    def n_picks(self) -> int:
        return len(self.traces)

    @property
    def contrast(self) -> FloatArray:
        """``(picks, offsets)`` contrast."""
        return np.vstack([trace.contrast for trace in self.traces])

    @property
    def mean_contrast(self) -> FloatArray:
        with np.errstate(invalid="ignore"):
            return np.asarray(np.nanmean(self.contrast, axis=0), dtype=np.float64)

    @property
    def harmonics(self) -> npt.NDArray[np.complex128]:
        """Each pick's first Fourier coefficient over the offsets.

        A pick that knows which way it faces has a contrast curve shaped like
        one cosine over the turn: high where its trace is drawn correctly, low
        half a turn away. The first harmonic is that cosine - its phase is the
        offset the pick prefers and its modulus how strongly - and it is the
        natural summary for two reasons.

        It drops the pedestal. A boxcar score is mostly *depth* alignment: a
        sinusoid centred at the right depth crosses the disturbed rock around
        the pick whichever way it faces, so every offset scores positively and
        a t at the peak largely measures that constant. The first harmonic has
        no constant term, so only the azimuthal modulation survives.

        And it is per pick, which makes :attr:`mean_resultant` a test of the
        thing actually in doubt: not whether some offset scores well on average
        - one always will - but whether the picks agree about which.
        """
        contrast = self.contrast
        with np.errstate(invalid="ignore"):
            centred = contrast - np.nanmean(contrast, axis=1, keepdims=True)
        phases = np.exp(1j * np.radians(self.offsets_deg))
        return np.asarray(np.nan_to_num(centred) @ phases, dtype=np.complex128)

    @property
    def preferred_offsets_deg(self) -> FloatArray:
        """The offset each pick prefers on its own, from its first harmonic."""
        return np.asarray(np.degrees(np.angle(self.harmonics)) % FULL_TURN_DEG)

    @property
    def mean_resultant(self) -> float:
        """How tightly the picks agree on an offset, in ``[0, 1]``.

        The mean resultant length of the per-pick preferred offsets. One means
        every pick points the same way; zero means they are scattered. With no
        azimuthal information at all the expected value is not zero but about
        ``1 / sqrt(n)``, which is what :attr:`rayleigh_p` accounts for.
        """
        unit = self.harmonics[np.abs(self.harmonics) > 0.0]
        if unit.size == 0:
            return math.nan
        return float(np.abs((unit / np.abs(unit)).mean()))

    @property
    def rayleigh_p(self) -> float:
        """p of the picks' preferred offsets being uniform around the turn.

        Rayleigh's test, in the standard approximation. This is the one number
        here that no search inflates: it asks whether the picks concentrate
        anywhere at all, so it does not matter that the sweep looked at every
        offset to find out where.
        """
        resultant = self.mean_resultant
        count = int(np.count_nonzero(np.abs(self.harmonics) > 0.0))
        if not math.isfinite(resultant) or count < _MIN_PICKS_FOR_T:
            return math.nan
        total = count * resultant
        bound = math.sqrt(1.0 + 4.0 * count + 4.0 * (count**2 - total**2)) - (1.0 + 2.0 * count)
        return float(min(1.0, math.exp(bound)))

    @property
    def peak_index(self) -> int:
        return int(np.nanargmax(self.mean_contrast))

    @property
    def peak_offset_deg(self) -> float:
        """The offset that best lines the picks up with the image."""
        return float(self.offsets_deg[self.peak_index])

    @property
    def axis(self) -> ImageAxis:
        """This candidate at the offset the sweep prefers: the thing a verdict returns."""
        return ImageAxis(
            frame=self.frame, handedness=self.handedness, offset_deg=self.peak_offset_deg
        )

    @property
    def peak_t(self) -> float:
        """t of the picks' contrast at the best offset.

        Searched over every offset in the sweep, so this is an upper bound on
        the evidence rather than a test. :attr:`held_out_t` is the test.
        """
        return _t_statistic(self.contrast[:, self.peak_index])

    @property
    def half_turn_t(self) -> float:
        """t of the contrast at the peak minus the contrast half a turn away.

        The GE-0010 control, recomputed at the offset this sweep prefers rather
        than at the one the reader happened to assume.
        """
        opposite = (self.peak_index + self.offsets_deg.size // 2) % self.offsets_deg.size
        return _t_statistic(self.contrast[:, self.peak_index] - self.contrast[:, opposite])

    @property
    def held_out_t(self) -> tuple[float, float]:
        """t on each half of the picks at the offset fitted on the other half.

        Alternate picks, so both halves span the well. Nothing is searched on
        the half being scored: the offset arrives fixed, which is what makes
        this a test of a 360-way search rather than a report of its best luck.
        """
        contrast = self.contrast
        halves = (np.arange(self.n_picks) % 2 == 0, np.arange(self.n_picks) % 2 == 1)
        scores = []
        for fit, test in (halves, halves[::-1]):
            with np.errstate(invalid="ignore"):
                fitted = np.nanmean(contrast[fit], axis=0)
            if not np.isfinite(fitted).any():
                scores.append(math.nan)
                continue
            scores.append(_t_statistic(contrast[test][:, int(np.nanargmax(fitted))]))
        return scores[0], scores[1]

    @property
    def worst_held_out_t(self) -> float:
        """The weaker of the two held-out halves: the number a verdict may lean on."""
        first, second = self.held_out_t
        if not (math.isfinite(first) and math.isfinite(second)):
            return math.nan
        return min(first, second)

    def row(self, config: AzimuthConfig) -> str:
        first, second = self.held_out_t
        verdict = "yes" if self.clears(config) else "no"
        return (
            f"| {self.frame} | {self.handedness} | {self.kernel} | "
            f"{self.peak_offset_deg:+.0f} | {self.peak_t:+.1f} | {self.half_turn_t:+.1f} | "
            f"{first:+.1f} / {second:+.1f} | {self.mean_resultant:.3f} | "
            f"{self.rayleigh_p:.3f} | {verdict} |"
        )

    def clears(self, config: AzimuthConfig) -> bool:
        """Whether this candidate passes every threshold.

        Three hurdles, and the order matters. The searched peak only says the
        sweep found something; the held-out halves say it survives having the
        offset fixed in advance; the Rayleigh p says the picks concentrate on
        an offset at all, which is the one test no search can inflate. A
        candidate that fails the last one has not identified a reference
        however large its peak, because the picks never agreed on one.
        """
        return (
            math.isfinite(self.peak_t)
            and self.peak_t >= config.min_peak_t
            and math.isfinite(self.worst_held_out_t)
            and self.worst_held_out_t >= config.min_held_out_t
            and math.isfinite(self.rayleigh_p)
            and self.rayleigh_p <= config.max_rayleigh_p
        )


@dataclass(frozen=True, slots=True)
class AzimuthReport:
    """Every candidate the sweep tried, and which one the image supports."""

    well: str
    sweeps: tuple[AzimuthSweep, ...]
    config: AzimuthConfig

    def __post_init__(self) -> None:
        if not self.sweeps:
            raise ValueError("an azimuth report needs at least one sweep")

    @property
    def n_picks(self) -> int:
        return self.sweeps[0].n_picks

    def for_kernel(self, kernel: TraceKernel) -> tuple[AzimuthSweep, ...]:
        return tuple(sweep for sweep in self.sweeps if sweep.kernel is kernel)

    def best_for_frame(self, frame: ColumnFrame) -> AzimuthSweep:
        """The strongest candidate that reads column zero as this frame.

        Used to draw what each reference would look like even when none of
        them is supported, which is the only way to show a reader that the
        null is not one bad guess but every guess.
        """
        candidates = [sweep for sweep in self.sweeps if sweep.frame is frame]
        if not candidates:
            raise ValueError(f"the sweep tried no candidate in the {frame} frame")
        return max(candidates, key=lambda sweep: sweep.peak_t)

    @property
    def ranked(self) -> tuple[AzimuthSweep, ...]:
        """Candidates, strongest held-out evidence first."""
        return tuple(
            sorted(
                self.sweeps,
                key=lambda sweep: (
                    -sweep.worst_held_out_t if math.isfinite(sweep.worst_held_out_t) else math.inf
                ),
            )
        )

    @property
    def winner(self) -> AzimuthSweep | None:
        """The one candidate the image supports, or ``None`` if it supports none.

        ``None`` is returned rather than a best guess when nothing clears the
        thresholds, and also when candidates that disagree about the frame both
        clear them: two frames cannot both be what the axis is measured from,
        and picking the larger t would be reading noise as a decision.
        """
        clearing = [sweep for sweep in self.sweeps if sweep.clears(self.config)]
        if not clearing:
            return None
        frames = {sweep.frame for sweep in clearing}
        handedness = {sweep.handedness for sweep in clearing}
        if len(frames) > 1 or len(handedness) > 1:
            return None
        return max(clearing, key=lambda sweep: sweep.worst_held_out_t)

    def as_markdown(self) -> str:
        lines = [
            "| frame | handedness | kernel | peak offset (deg) | t at peak | "
            "t vs half turn | t held out (each half) | pick agreement | Rayleigh p | clears |",
            "|---|---|---|---|---|---|---|---|---|---|",
            *(sweep.row(self.config) for sweep in self.ranked),
        ]
        return "\n".join(lines)


def _t_statistic(values: FloatArray) -> float:
    """One-sample t of the finite entries. ``nan`` when there is nothing to test."""
    finite = values[np.isfinite(values)]
    if finite.size < _MIN_PICKS_FOR_T:
        return math.nan
    spread = float(finite.std(ddof=1))
    if spread == 0.0:
        return math.nan
    return float(finite.mean() / (spread / math.sqrt(finite.size)))


def _scorable(
    picks: Iterable[Pick],
    image: FmiImage,
    alignment: AlignmentConfig,
) -> list[Pick]:
    """The picks GE-0010's gate would score, on the same terms.

    Kept identical to :func:`dipnet.eval.alignment.align_picks` on purpose: a
    sweep over a different population would not be comparable with the null it
    is following up.
    """
    low, high = image.md_range_m
    keep = []
    for pick in picks:
        if pick.feature_type not in ("conductive_fracture", "resistive_fracture"):
            continue
        if not alignment.min_dip_deg <= pick.dip_deg <= alignment.max_dip_deg:
            continue
        if not low + alignment.half_window_m <= pick.md_m <= high - alignment.half_window_m:
            continue
        keep.append(pick)
    return keep


def sweep_azimuth(
    image: FmiImage,
    picks: Sequence[Pick],
    survey: Survey,
    config: AzimuthConfig,
    *,
    well: str = "",
) -> AzimuthReport:
    """Score every candidate reference for the image's azimuth axis.

    One window and one set of running sums per pick, reused across every frame,
    handedness, kernel and offset, because the window is the expensive part and
    the candidates differ only in where the trace is drawn.
    """
    alignment = config.alignment
    usable = _scorable(picks, image, alignment)
    if not usable:
        raise ValueError(
            "no pick can be scored: none falls inside the image with a stated contrast "
            f"and a dip in [{alignment.min_dip_deg}, {alignment.max_dip_deg}]"
        )
    offsets = config.offsets_deg
    combinations = [
        (frame, hand, kernel)
        for frame in config.frames
        for hand in config.handedness
        for kernel in config.kernels
    ]
    collected: dict[tuple[ColumnFrame, Handedness, TraceKernel], list[TraceSweep]] = {
        key: [] for key in combinations
    }

    for pick in usable:
        window = image.crop(
            pick.md_m - alignment.half_window_m, pick.md_m + alignment.half_window_m
        )
        if window.coverage < alignment.min_coverage:
            continue
        sums = ColumnSums.from_window(window)
        plane, diameter = apparent_plane(pick, survey)
        point = survey.at(pick.md_m)
        scorer = TraceScorer.for_pick(pick.feature_type, alignment)
        for frame in config.frames:
            for hand in config.handedness:
                requested = hand.sign * window.azimuth_deg[None, :] + offsets[:, None]
                centres = sinusoid_depth_m(
                    plane, _frame_angles_deg(frame, requested, point), diameter
                )
                for kernel in config.kernels:
                    contrast = sums.score(centres, kernel, scorer, config)
                    if not np.isfinite(contrast).any():
                        continue
                    collected[frame, hand, kernel].append(
                        TraceSweep(
                            md_m=pick.md_m,
                            feature_type=pick.feature_type,
                            contrast=contrast,
                        )
                    )

    sweeps = tuple(
        AzimuthSweep(
            frame=frame,
            handedness=hand,
            kernel=kernel,
            offsets_deg=offsets,
            traces=tuple(collected[frame, hand, kernel]),
        )
        for frame, hand, kernel in combinations
        if collected[frame, hand, kernel]
    )
    if not sweeps:
        raise ValueError("no pick produced a measurable contrast under any candidate frame")
    return AzimuthReport(well=well or image.well, sweeps=sweeps, config=config)
