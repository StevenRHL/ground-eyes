"""Does an expert pick sit on the feature it claims? (GE-0010, the week-1 gate)

The test is deliberately crude, because anything clever would be able to find
alignment that is not there. For one pick:

1. Take the image window around its depth and rank every live pixel within it,
   after removing each column's median. The ranking makes the measure immune
   to the image's scaling, and removing the column median removes the
   azimuthal banding that otherwise dominates any average.
2. Draw the sinusoid the pick implies and collect the pixels it passes
   through.
3. Score the mean rank of those pixels, signed by what the pick claims: a
   conductive fracture should sit on anomalously conductive pixels, a
   resistive one on anomalously resistive pixels. Chance is zero.

Repeating that over a grid of depth shifts gives a curve whose peak is the
constant depth shift between the pick log and the image; repeating it with the
sinusoid's phase turned half a turn gives a control that keeps the trace's
depths and destroys only its orientation, which is what separates "the pick is
at the right depth" from "the pick is at the right depth *and* azimuth".

Reported as a t statistic across picks rather than a correlation over pixels:
pixels within one window are not independent of each other, picks largely are.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import yaml

from dipnet.geometry import HALF_TURN_DEG, MAX_DIP_DEG, Plane, sinusoid_depth_m, true_to_apparent
from dipnet.io.dlis import FmiImage
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root
from dipnet.io.survey import Survey

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "AlignmentConfig",
    "AlignmentReport",
    "PickTrace",
    "align_picks",
    "apparent_plane",
    "normalised_ranks",
    "picks_in_image",
    "to_borehole_frame",
    "TraceScorer",
]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "alignment.yaml"

_CONDUCTIVE: Final = "conductive_fracture"
_RESISTIVE: Final = "resistive_fracture"
_SCORED_TYPES: Final = (_CONDUCTIVE, _RESISTIVE)
"""Types with a stated contrast. A bed boundary or an induced fracture has none."""

_MIN_PICKS_FOR_T: Final = 2
_LOG_FLOOR: Final = 1e-3
"""Below this the image is noise; taking its log would amplify that noise."""


@dataclass(frozen=True, slots=True)
class AlignmentConfig:
    """Settings for the alignment check, from ``configs/alignment.yaml``."""

    half_window_m: float
    trace_tolerance_m: float
    shift_limit_m: float
    shift_step_m: float
    min_dip_deg: float
    max_dip_deg: float
    min_coverage: float
    min_trace_pixels: int
    image_is_conductivity: bool

    def __post_init__(self) -> None:
        if self.half_window_m <= self.shift_limit_m:
            raise ValueError(
                f"the window ({self.half_window_m} m) must be wider than the shift "
                f"search ({self.shift_limit_m} m), or a shifted trace leaves the window "
                "and the score measures how much of it is left rather than what it hit"
            )
        if self.trace_tolerance_m <= 0.0 or self.shift_step_m <= 0.0:
            raise ValueError("trace tolerance and shift step must be positive")
        if not 0.0 <= self.min_dip_deg < self.max_dip_deg < MAX_DIP_DEG:
            raise ValueError(
                f"need 0 <= min_dip < max_dip < {MAX_DIP_DEG}, got "
                f"{self.min_dip_deg} and {self.max_dip_deg}"
            )
        if not 0.0 < self.min_coverage <= 1.0:
            raise ValueError(f"min_coverage must be in (0, 1], got {self.min_coverage}")
        if self.min_trace_pixels < 1:
            raise ValueError(f"min_trace_pixels must be positive, got {self.min_trace_pixels}")

    @property
    def shifts_m(self) -> FloatArray:
        """The depth shifts searched, always including zero exactly."""
        steps = int(round(self.shift_limit_m / self.shift_step_m))
        return np.arange(-steps, steps + 1, dtype=np.float64) * self.shift_step_m

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> AlignmentConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            half_window_m=float(raw["half_window_m"]),
            trace_tolerance_m=float(raw["trace_tolerance_m"]),
            shift_limit_m=float(raw["shift_limit_m"]),
            shift_step_m=float(raw["shift_step_m"]),
            min_dip_deg=float(raw["min_dip_deg"]),
            max_dip_deg=float(raw["max_dip_deg"]),
            min_coverage=float(raw["min_coverage"]),
            min_trace_pixels=int(raw["min_trace_pixels"]),
            image_is_conductivity=bool(raw["image_is_conductivity"]),
        )


def normalised_ranks(window: npt.ArrayLike) -> FloatArray:
    """Rank the window's live pixels into ``[0, 1]``, column banding removed.

    The log is taken first because a resistivity or conductivity image is
    log-normal in character, so a plain median would be pulled around by the
    few extreme pixels. Absent pixels stay ``NaN`` and take no part.
    """
    values = np.asarray(window, dtype=np.float64)
    live = np.isfinite(values)
    if not live.any():
        return np.full(values.shape, np.nan)
    logged = np.log10(np.clip(values, _LOG_FLOOR, None))
    logged[~live] = np.nan
    with warnings.catch_warnings():
        # A column that is absent end to end has no median; the next line
        # leaves it undetrended, which is right, so the warning is noise.
        warnings.simplefilter("ignore", RuntimeWarning)
        column_median = np.nanmedian(logged, axis=0, keepdims=True)
    detrended = logged - np.where(np.isfinite(column_median), column_median, 0.0)

    ranks = np.full(values.shape, np.nan)
    flat = detrended[live]
    order = np.argsort(flat, kind="stable")
    positions = np.empty(flat.size, dtype=np.float64)
    # Ranks are spread over [0, 1] so a trace's mean rank is directly
    # comparable between windows with different numbers of live pixels.
    positions[order] = np.linspace(0.0, 1.0, flat.size)
    ranks[live] = positions
    return ranks


def apparent_plane(pick: Pick, survey: Survey) -> tuple[Plane, float]:
    """The pick as the image sees it, with the hole diameter at that depth.

    The published attitude is geological. An image is drawn in the borehole's
    frame, so it has to be rotated there first - at 69 degrees of deviation
    the two differ by tens of degrees (:mod:`dipnet.io.survey`).
    """
    point = survey.at(pick.md_m)
    dip_deg, azimuth_deg = true_to_apparent(
        pick.dip_deg,
        pick.azimuth_deg,
        point.deviation_deg,
        point.azimuth_deg,
    )
    return Plane(z0_m=pick.md_m, dip_deg=dip_deg, azimuth_deg=azimuth_deg), point.hole_diameter_m


@dataclass(frozen=True, slots=True)
class TraceScorer:
    """Scores one sinusoid against a prepared window.

    Holds the knobs so the scoring call itself is just "this plane, this
    window", which is what makes the shift scan and its half-turn control
    read as the same measurement with one thing changed.
    """

    tolerance_m: float
    polarity: float
    """+1 where the feature should read high on the image, -1 where it should read low."""

    min_pixels: int

    @classmethod
    def for_pick(cls, feature_type: str, config: AlignmentConfig) -> TraceScorer:
        sign = 1.0 if feature_type == _CONDUCTIVE else -1.0
        return cls(
            tolerance_m=config.trace_tolerance_m,
            polarity=sign if config.image_is_conductivity else -sign,
            min_pixels=config.min_trace_pixels,
        )

    def score(
        self,
        ranks: FloatArray,
        window: FmiImage,
        plane: Plane,
        hole_diameter_m: float,
    ) -> float | None:
        """Mean rank along the plane's trace, centred on zero and signed by polarity.

        ``None`` when the trace is too far outside the window to be measured,
        which is not the same as a score of zero.
        """
        predicted = sinusoid_depth_m(plane, window.azimuth_deg, hole_diameter_m)
        on_trace = np.abs(window.depth_m[:, None] - predicted[None, :]) <= self.tolerance_m
        sampled = ranks[on_trace & np.isfinite(ranks)]
        if sampled.size < self.min_pixels:
            return None
        return float(self.polarity * (sampled.mean() - 0.5))


@dataclass(frozen=True, slots=True)
class PickTrace:
    """One pick's contrast against depth shift, and its half-turn control."""

    md_m: float
    feature_type: str
    contrast: FloatArray
    """Contrast at each shift in :attr:`AlignmentConfig.shifts_m`; ``NaN`` where unmeasurable."""

    control: float
    """Contrast at zero shift with the trace turned half a turn in azimuth."""

    @property
    def at_zero(self) -> float:
        return float(self.contrast[self.contrast.size // 2])


@dataclass(frozen=True, slots=True)
class AlignmentReport:
    """What the gate found, for one well."""

    well: str
    shifts_m: FloatArray
    traces: tuple[PickTrace, ...]
    config: AlignmentConfig

    @property
    def n_picks(self) -> int:
        return len(self.traces)

    @property
    def mean_contrast(self) -> FloatArray:
        """Mean contrast across picks at each shift."""
        stack = np.vstack([trace.contrast for trace in self.traces])
        with np.errstate(invalid="ignore"):
            return np.asarray(np.nanmean(stack, axis=0), dtype=np.float64)

    @property
    def best_shift_m(self) -> float:
        """The depth shift that best lines the picks up with the image."""
        return float(self.shifts_m[int(np.nanargmax(self.mean_contrast))])

    @property
    def depth_t(self) -> float:
        """t of the picks' contrast at the best shift: is the depth alignment real?"""
        index = int(np.nanargmax(self.mean_contrast))
        return _t_statistic(np.array([trace.contrast[index] for trace in self.traces]))

    @property
    def contrast_error(self) -> float:
        """Standard error of the mean contrast at the best shift, across picks."""
        index = int(np.nanargmax(self.mean_contrast))
        values = np.array([trace.contrast[index] for trace in self.traces])
        finite = values[np.isfinite(values)]
        if finite.size < _MIN_PICKS_FOR_T:
            return math.nan
        return float(finite.std(ddof=1) / math.sqrt(finite.size))

    @property
    def shift_interval_m(self) -> tuple[float, float]:
        """Shifts whose mean contrast is within one standard error of the peak.

        The contrast curve is a broad hump, not a spike: a fracture trace is
        millimetres wide but the rock around it is disturbed over centimetres,
        so neighbouring shifts score almost alike. Quoting only the argmax
        would read as a precision the measurement does not have, and would
        have the loader move every pick by what is really noise.
        """
        contrast = self.mean_contrast
        threshold = float(np.nanmax(contrast)) - self.contrast_error
        within = self.shifts_m[np.nan_to_num(contrast, nan=-np.inf) >= threshold]
        return float(within.min()), float(within.max())

    @property
    def shift_is_significant(self) -> bool:
        """Whether the fitted shift is distinguishable from no shift at all."""
        low, high = self.shift_interval_m
        return not low <= 0.0 <= high

    @property
    def phase_t(self) -> float:
        """t of contrast minus its half-turn control: is the *azimuth* confirmed?

        Near zero means the image cannot tell the published azimuth from one
        pointing the opposite way. That is a statement about this measurement,
        not proof the azimuth is wrong.
        """
        paired = np.array([trace.at_zero - trace.control for trace in self.traces])
        return _t_statistic(paired)

    def as_markdown(self) -> str:
        contrast = self.mean_contrast
        index = int(np.nanargmax(contrast))
        lines = [
            "| quantity | value |",
            "|---|---|",
            f"| picks scored | {self.n_picks} |",
            f"| fitted depth shift | {self.best_shift_m:+.3f} m |",
            f"| shifts within one standard error of the peak | "
            f"{self.shift_interval_m[0]:+.3f} to {self.shift_interval_m[1]:+.3f} m |",
            f"| mean trace contrast at that shift | "
            f"{contrast[index]:+.4f} +/- {self.contrast_error:.4f} |",
            f"| mean trace contrast at zero shift | {contrast[contrast.size // 2]:+.4f} |",
            f"| t (contrast vs no alignment) | {self.depth_t:+.2f} |",
            f"| t (contrast vs half-turn control) | {self.phase_t:+.2f} |",
            f"| trace tolerance | +/- {self.config.trace_tolerance_m * 1000:.0f} mm |",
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


def align_picks(
    image: FmiImage,
    picks: Iterable[Pick],
    survey: Survey,
    config: AlignmentConfig,
    *,
    well: str = "",
) -> AlignmentReport:
    """Score every usable pick against the image over the shift grid."""
    shifts = config.shifts_m
    traces: list[PickTrace] = []
    for pick in picks:
        trace = _score_pick(image, pick, survey, config, shifts)
        if trace is not None:
            traces.append(trace)
    if not traces:
        raise ValueError(
            "no pick could be scored: none of them fall inside the image with a dip "
            f"in [{config.min_dip_deg}, {config.max_dip_deg}] and enough live pixels"
        )
    return AlignmentReport(
        well=well or image.well,
        shifts_m=shifts,
        traces=tuple(traces),
        config=config,
    )


def _score_pick(
    image: FmiImage,
    pick: Pick,
    survey: Survey,
    config: AlignmentConfig,
    shifts: FloatArray,
) -> PickTrace | None:
    if pick.feature_type not in _SCORED_TYPES:
        return None
    if not config.min_dip_deg <= pick.dip_deg <= config.max_dip_deg:
        return None
    low, high = image.md_range_m
    if not low + config.half_window_m <= pick.md_m <= high - config.half_window_m:
        return None

    window = image.crop(pick.md_m - config.half_window_m, pick.md_m + config.half_window_m)
    if window.coverage < config.min_coverage:
        return None
    ranks = normalised_ranks(window.image)
    plane, diameter = apparent_plane(pick, survey)
    scorer = TraceScorer.for_pick(pick.feature_type, config)
    scored = [scorer.score(ranks, window, _shifted(plane, shift), diameter) for shift in shifts]
    contrast = np.array([math.nan if value is None else value for value in scored])
    if not np.isfinite(contrast).any():
        return None
    # The control keeps the trace's depths and turns only its azimuth, so it
    # separates "right depth" from "right depth and right way round".
    control = scorer.score(ranks, window, _turned(plane), diameter)
    return PickTrace(
        md_m=pick.md_m,
        feature_type=pick.feature_type,
        contrast=contrast,
        control=math.nan if control is None else control,
    )


def _shifted(plane: Plane, shift_m: float) -> Plane:
    return Plane(z0_m=plane.z0_m + shift_m, dip_deg=plane.dip_deg, azimuth_deg=plane.azimuth_deg)


def _turned(plane: Plane) -> Plane:
    return Plane(
        z0_m=plane.z0_m,
        dip_deg=plane.dip_deg,
        azimuth_deg=plane.azimuth_deg + HALF_TURN_DEG,
    )


def picks_in_image(picks: Sequence[Pick], image: FmiImage) -> list[Pick]:
    """The picks that fall inside the image's depth range."""
    low, high = image.md_range_m
    return [pick for pick in picks if low <= pick.md_m <= high]


def to_borehole_frame(picks: Iterable[Pick], survey: Survey) -> list[Pick]:
    """Published geological attitudes, rotated into the frame the image draws.

    This is the conversion that has to happen before a predicted pick and an
    expert pick can be compared at all. A model reading an unrolled image
    measures dip from the sinusoid's amplitude and azimuth from its phase: that
    is the borehole frame. A published pick is a geological attitude in the
    earth frame. In a vertical hole the two coincide and the distinction is
    invisible; at 16A's 68 degrees of deviation they differ by a median of 75
    degrees, which is more than the whole range an orientation error can
    meaningfully take.

    Scoring one against the other without this step is not a strict measurement
    of a weak model - it is not a measurement of anything, and it reads as
    roughly chance however good the model is (GE-0028).

    Only the orientation changes. Depth, class and confidence are the pick's
    own and are carried through untouched, so the result still matches and
    scores like any other pick.
    """
    converted = []
    for pick in picks:
        plane, _ = apparent_plane(pick, survey)
        converted.append(
            Pick(
                well=pick.well,
                md_m=pick.md_m,
                dip_deg=plane.dip_deg,
                azimuth_deg=plane.azimuth_deg,
                label=pick.label,
                feature_type=pick.feature_type,
                confidence=pick.confidence,
            )
        )
    return converted
