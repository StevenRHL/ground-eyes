"""Turning a per-pixel mask into discrete picks (GE-0017).

A segmentation model says "this pixel is on a feature". An interpretation says
"there is a conductive fracture at 2410.5 m dipping 62 degrees towards 118".
This module is the step between, and it is RANSAC rather than a least-squares
fit for one reason: the mask is wrong in places, and a single stray blob of
false positives pulls a least-squares sinusoid off every real feature it
touches.

**Why no connected components.** The obvious grouping - label the mask's
connected blobs, fit one sinusoid per blob - fails on exactly the data this
project has. Four pads cover about half the wall, so a real trace arrives as
five or six disconnected arcs, and two features crossing in the same metre
arrive as one blob. Sequential RANSAC over all the mask's pixels at once has
neither problem: a candidate is defined by the sinusoid that explains it, so
pad gaps cost support rather than splitting a feature, and crossing features
are separated by their geometry instead of by their pixels touching.

The fit itself is linear. Writing the geometry (MVP.md section 3) as

    z(phi) = z0 + a * cos(phi) + b * sin(phi)

makes ``z0``, ``a`` and ``b`` linear in the data, with amplitude
``A = hypot(a, b)`` and dip azimuth ``alpha = atan2(b, a)``. Three pixels at
distinct azimuths determine it exactly, which is the RANSAC sample; the inliers
are then refitted by least squares in the same basis. Azimuth wrap never
arises, because no angle is ever subtracted from another.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import yaml
from ge_contract import FeatureType, UncertaintyRecord

from dipnet.eval.metrics import FEATURE_TYPES
from dipnet.geometry import (
    MAX_DIP_DEG,
    Plane,
    amplitude_m,
    plane_from_sinusoid,
    sinusoid_depth_m,
)
from dipnet.io.dlis import FmiImage
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "Candidate",
    "FitConfig",
    "FitResult",
    "fit_mask",
    "fit_sinusoid",
]

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int16]
BoolArray = npt.NDArray[np.bool_]

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "fit.yaml"

_SAMPLE_SIZE: Final = 3
"""Pixels needed to determine a sinusoid exactly: z0, and the two amplitudes."""

_FULL_TURN_DEG: Final = 360.0
_BACKGROUND_CLASS: Final = 0
_MIN_FOR_SPAN: Final = 2
"""One azimuth covers no arc at all."""


@dataclass(frozen=True, slots=True)
class FitConfig:
    """Settings for the fitter, from ``configs/fit.yaml``."""

    inlier_tolerance_m: float
    min_inliers: int
    min_azimuth_span_deg: float
    max_dip_deg: float
    max_features: int
    iterations: int
    seed: int

    def __post_init__(self) -> None:
        if self.inlier_tolerance_m <= 0.0:
            raise ValueError(f"inlier tolerance must be positive, got {self.inlier_tolerance_m}")
        if self.min_inliers < _SAMPLE_SIZE:
            raise ValueError(
                f"a fit needs at least {_SAMPLE_SIZE} inliers to be determined at all, "
                f"got min_inliers={self.min_inliers}"
            )
        if not 0.0 < self.min_azimuth_span_deg <= _FULL_TURN_DEG:
            raise ValueError(
                f"min_azimuth_span_deg must be in (0, 360], got {self.min_azimuth_span_deg}"
            )
        if not 0.0 < self.max_dip_deg < MAX_DIP_DEG:
            raise ValueError(f"max_dip_deg must be in (0, {MAX_DIP_DEG}), got {self.max_dip_deg}")
        if self.max_features < 1 or self.iterations < 1:
            raise ValueError("max_features and iterations must both be positive")

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> FitConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            inlier_tolerance_m=float(raw["inlier_tolerance_m"]),
            min_inliers=int(raw["min_inliers"]),
            min_azimuth_span_deg=float(raw["min_azimuth_span_deg"]),
            max_dip_deg=float(raw["max_dip_deg"]),
            max_features=int(raw["max_features"]),
            iterations=int(raw["iterations"]),
            seed=int(raw["seed"]),
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    """One fitted feature and the pixels that voted for it."""

    plane: Plane
    feature_type: FeatureType
    inliers: IntArray
    """Indices into the pixel lists the fit was given, in no particular order."""

    azimuth_span_deg: float
    """How much of the wall the supporting pixels cover. Narrow support is weak support."""

    residual_m: float
    """Root-mean-square depth residual of the inliers."""

    support: float
    """Inliers as a fraction of the pixels still unexplained when it was found."""

    @property
    def confidence(self) -> float:
        """A placeholder until GE-0019 calibrates one.

        Deliberately crude - azimuth coverage times support - and deliberately
        not called a probability. Reporting it as one before it has been
        calibrated is how an uncalibrated score ends up in a results table.
        """
        return float(min(1.0, self.azimuth_span_deg / _FULL_TURN_DEG) * min(1.0, self.support))

    def as_pick(self, well: str) -> Pick:
        return Pick(
            well=well,
            md_m=self.plane.z0_m,
            dip_deg=self.plane.dip_deg,
            azimuth_deg=self.plane.azimuth_deg,
            label=self.feature_type,
            feature_type=self.feature_type,
            confidence=self.confidence,
        )


@dataclass(frozen=True, slots=True)
class FitResult:
    """Everything one strip's mask turned into."""

    well: str
    candidates: tuple[Candidate, ...]
    pixels_used: int
    pixels_total: int

    @property
    def picks(self) -> tuple[Pick, ...]:
        """Candidates as picks, deepest-first by measured depth."""
        return tuple(
            sorted(
                (candidate.as_pick(self.well) for candidate in self.candidates),
                key=lambda pick: pick.md_m,
            )
        )

    def as_records(self, *, version: str = "0.1.0") -> tuple[UncertaintyRecord, ...]:
        """Contract records, so a fitted pick compares directly with an expert one."""
        return tuple(pick.as_record(source="dipnet", version=version) for pick in self.picks)

    @property
    def explained(self) -> float:
        """Fraction of the mask's pixels that ended up on a fitted feature."""
        return self.pixels_used / self.pixels_total if self.pixels_total else 0.0


def fit_sinusoid(depth_m: FloatArray, azimuth_deg: FloatArray) -> tuple[float, float, float]:
    """Least-squares ``(z0, a, b)`` for ``z = z0 + a cos(phi) + b sin(phi)``.

    Raises :class:`numpy.linalg.LinAlgError` when the azimuths do not pin a
    sinusoid down - three pixels in the same column, for instance, which
    describe a vertical line and not a plane.
    """
    if depth_m.size < _SAMPLE_SIZE:
        raise np.linalg.LinAlgError(f"need at least {_SAMPLE_SIZE} pixels, got {depth_m.size}")
    phi = np.radians(azimuth_deg)
    design = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi)])
    if np.linalg.matrix_rank(design) < _SAMPLE_SIZE:
        raise np.linalg.LinAlgError("the sampled azimuths do not determine a sinusoid")
    solution, *_ = np.linalg.lstsq(design, depth_m, rcond=None)
    return float(solution[0]), float(solution[1]), float(solution[2])


def _azimuth_span_deg(azimuth_deg: FloatArray) -> float:
    """How much of the wall these azimuths cover, as the complement of their widest gap.

    Measured through the gaps rather than as a max-minus-min, which would call
    two arcs either side of north a full turn apart when they are neighbours.
    """
    if azimuth_deg.size < _MIN_FOR_SPAN:
        return 0.0
    ordered = np.sort(np.mod(azimuth_deg, _FULL_TURN_DEG))
    gaps = np.diff(ordered, append=ordered[0] + _FULL_TURN_DEG)
    return float(_FULL_TURN_DEG - gaps.max())


def _mask_pixels(image: FmiImage, mask: npt.ArrayLike) -> tuple[FloatArray, FloatArray, IntArray]:
    """The masked pixels as (depth, azimuth, class), pad gaps dropped."""
    classes = np.asarray(mask)
    if classes.shape != image.image.shape:
        raise ValueError(f"mask {classes.shape} does not match image {image.image.shape}")
    if classes.dtype == bool:
        classes = classes.astype(np.int16)
    on_feature = (classes != _BACKGROUND_CLASS) & image.pad_mask
    rows, columns = np.nonzero(on_feature)
    return (
        image.depth_m[rows],
        image.azimuth_deg[columns],
        classes[rows, columns].astype(np.int16),
    )


def _dominant_type(classes: IntArray) -> FeatureType:
    """The class most of the inliers voted for.

    A trace's pixels rarely agree perfectly, and a fitted feature has one type,
    so the vote is taken rather than the disagreement being hidden by picking
    the first pixel's class.
    """
    counts = np.bincount(np.clip(classes, 1, len(FEATURE_TYPES)), minlength=len(FEATURE_TYPES) + 1)
    chosen: FeatureType = FEATURE_TYPES[int(counts.argmax()) - 1]
    return chosen


def _best_fit(
    depth_m: FloatArray,
    azimuth_deg: FloatArray,
    config: FitConfig,
    rng: np.random.Generator,
    max_amplitude_m: float,
) -> tuple[BoolArray, tuple[float, float, float]] | None:
    """One RANSAC pass: the ``(z0, a, b)`` with the most inliers, or ``None``."""
    best: tuple[int, BoolArray, tuple[float, float, float]] | None = None
    size = depth_m.size
    for _ in range(config.iterations):
        sample = rng.choice(size, size=_SAMPLE_SIZE, replace=False)
        try:
            z0, a, b = fit_sinusoid(depth_m[sample], azimuth_deg[sample])
        except np.linalg.LinAlgError:
            continue
        if np.hypot(a, b) > max_amplitude_m:
            continue
        phi = np.radians(azimuth_deg)
        predicted = z0 + a * np.cos(phi) + b * np.sin(phi)
        inliers = np.abs(depth_m - predicted) <= config.inlier_tolerance_m
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, inliers, (z0, a, b))

    if best is None or best[0] < config.min_inliers:
        return None
    inliers = best[1]
    # Refit on everything that agreed: the three-pixel sample located the
    # feature, the inliers measure it.
    z0, a, b = fit_sinusoid(depth_m[inliers], azimuth_deg[inliers])
    if np.hypot(a, b) > max_amplitude_m:
        return None
    phi = np.radians(azimuth_deg)
    predicted = z0 + a * np.cos(phi) + b * np.sin(phi)
    inliers = np.abs(depth_m - predicted) <= config.inlier_tolerance_m
    if int(inliers.sum()) < config.min_inliers:
        return None
    if _azimuth_span_deg(azimuth_deg[inliers]) < config.min_azimuth_span_deg:
        return None
    return inliers, (z0, a, b)


def fit_mask(
    image: FmiImage,
    mask: npt.ArrayLike,
    config: FitConfig | None = None,
    *,
    well: str | None = None,
) -> FitResult:
    """Fit sinusoids to a per-pixel mask, strongest feature first.

    ``mask`` is either a boolean "on a feature" mask or the integer class mask
    the synthetic generator and the model produce; with classes, each fitted
    feature takes the class most of its inliers voted for.

    Deterministic for a given config: the sampling is seeded from
    ``config.seed``, so the same mask always gives the same picks.
    """
    config = config if config is not None else FitConfig.from_yaml()
    if image.hole_diameter_m is None:
        raise ValueError(
            "the strip has no hole diameter, so an amplitude cannot be turned into "
            "a dip; set FmiImage.hole_diameter_m"
        )
    depth_m, azimuth_deg, classes = _mask_pixels(image, mask)
    total = depth_m.size
    max_amplitude = amplitude_m(config.max_dip_deg, image.hole_diameter_m)
    rng = np.random.default_rng(config.seed)

    remaining = np.ones(total, dtype=bool)
    candidates: list[Candidate] = []
    used = 0
    while len(candidates) < config.max_features and int(remaining.sum()) >= config.min_inliers:
        index = np.nonzero(remaining)[0]
        found = _best_fit(depth_m[index], azimuth_deg[index], config, rng, max_amplitude)
        if found is None:
            break
        local_inliers, (z0, a, b) = found
        chosen = index[local_inliers]
        plane = plane_from_sinusoid(
            z0_m=z0,
            amplitude=float(np.hypot(a, b)),
            phase_deg=float(np.degrees(np.arctan2(b, a))),
            hole_diameter_m=image.hole_diameter_m,
        )
        residual = _residual_m(depth_m[chosen], azimuth_deg[chosen], plane, image.hole_diameter_m)
        candidates.append(
            Candidate(
                plane=plane,
                feature_type=_dominant_type(classes[chosen]),
                inliers=chosen.astype(np.int16),
                azimuth_span_deg=_azimuth_span_deg(azimuth_deg[chosen]),
                residual_m=residual,
                support=float(chosen.size / max(int(remaining.sum()), 1)),
            )
        )
        used += int(chosen.size)
        remaining[chosen] = False

    log.info(
        "fitted %d feature(s) from %d masked pixel(s) (%.0f%% explained)",
        len(candidates),
        total,
        100.0 * used / total if total else 0.0,
    )
    return FitResult(
        well=well if well is not None else image.well,
        candidates=tuple(candidates),
        pixels_used=used,
        pixels_total=total,
    )


def _residual_m(
    depth_m: FloatArray, azimuth_deg: FloatArray, plane: Plane, hole_diameter_m: float
) -> float:
    predicted = sinusoid_depth_m(plane, azimuth_deg, hole_diameter_m)
    return float(np.sqrt(np.mean((depth_m - predicted) ** 2)))
