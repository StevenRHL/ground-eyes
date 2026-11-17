"""Edge detection plus a Hough transform over sinusoid parameter space.

The classical way to find planar features on a borehole image, and the thing
DipNet has to beat. It is built to be a fair opponent rather than a straw man:
it is scored by the same :mod:`dipnet.eval` code with the same
``configs/eval.yaml`` as the model, so "the model beats the baseline" means
something.

How it works:

1. Smooth, then take the depth-direction gradient. A planar feature is a
   depth-wise contrast; the across-azimuth gradient mostly finds pad edges and
   button striping.
2. Keep the strongest edges and drop the rest as texture.
3. For every (dip, azimuth) on a grid, the feature's trace is a known curve, so
   shifting each column by that curve's depth offset makes the trace
   horizontal. Summing across azimuth then votes for its centre depth.
4. Peaks in that three-dimensional accumulator are the picks.

Pad gaps never vote. They hold no measurement, so letting them contribute zero
would quietly bias every vote towards whatever the gap pattern happens to line
up with; instead each candidate is normalised by how many real samples it
actually crossed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import yaml
from ge_contract import FeatureType

from dipnet.geometry import FULL_TURN_DEG, amplitude_m
from dipnet.io.dlis import FmiImage
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root

__all__ = [
    "DEFAULT_BASELINE_CONFIG_PATH",
    "AXIS_SPACINGS",
    "BaselineConfig",
    "HoughResult",
    "detect_edges",
    "hough_accumulate",
    "run_baseline",
]

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

DEFAULT_BASELINE_CONFIG_PATH: Final = repo_root() / "configs" / "baseline.yaml"

MAX_PERCENTILE: Final = 100.0

AXIS_SPACINGS: Final = ("dip", "amplitude")
"""How the dip axis is spaced.

``dip`` steps uniformly in degrees. ``amplitude`` steps uniformly in
``tan(dip)``, which is uniform in sinusoid amplitude for any hole diameter,
because ``A = (D/2) tan(theta)``.

Uniform-in-degrees is the obvious choice and the wrong one. What a bin costs is
how far it moves the trace, and that is set by amplitude, not by dip: with 24
bins over 0-85 degrees, one step is 2.7 rows of trace at dip 0 and 144 rows at
dip 80, against a feature 1-8 rows thick. Above about 30 degrees no grid
orientation lands on a steep feature at all, so its votes scatter and the
zero-amplitude bin - the only one that is exact everywhere - wins by default.
Spacing uniformly in amplitude gives every bin the same cost.
"""

MIN_VOTING_FRACTION: Final = 0.25
"""A candidate crossing fewer real samples than this is not evidence of anything."""

BASELINE_CLASS: Final[FeatureType] = "conductive_fracture"
"""The one class this baseline can claim.

A Hough transform over sinusoid space finds *where a planar feature is*, not
what kind it is. Assigning the majority class is the honest choice: inventing a
classifier here would flatter the baseline in the type-accuracy column while
telling us nothing. The write-up has to say so.
"""


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    """Every knob, from ``configs/baseline.yaml``. Nothing defaulted in code."""

    smoothing_rows: int
    smoothing_columns: int
    edge_percentile: float
    dip_bins: int
    azimuth_bins: int
    dip_deg: tuple[float, float]
    dip_spacing: str
    """One of :data:`AXIS_SPACINGS`."""

    threshold_sigma: float
    min_separation_m: float
    max_picks: int

    def __post_init__(self) -> None:
        if self.dip_bins < 1 or self.azimuth_bins < 1:
            raise ValueError("the accumulator needs at least one bin on each axis")
        if not 0.0 <= self.edge_percentile < MAX_PERCENTILE:
            raise ValueError(f"edge percentile must be in [0, 100), got {self.edge_percentile}")
        if self.min_separation_m <= 0.0:
            raise ValueError("peak separation must be positive")
        if self.dip_deg[0] > self.dip_deg[1]:
            raise ValueError(f"dip range is reversed: {self.dip_deg}")
        if self.dip_spacing not in AXIS_SPACINGS:
            raise ValueError(
                f"dip spacing must be one of {AXIS_SPACINGS}, got {self.dip_spacing!r}"
            )

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_BASELINE_CONFIG_PATH) -> BaselineConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        low, high = (float(value) for value in raw["accumulator"]["dip_deg"])
        return cls(
            smoothing_rows=int(raw["edges"]["smoothing_rows"]),
            smoothing_columns=int(raw["edges"]["smoothing_columns"]),
            edge_percentile=float(raw["edges"]["edge_percentile"]),
            dip_bins=int(raw["accumulator"]["dip_bins"]),
            azimuth_bins=int(raw["accumulator"]["azimuth_bins"]),
            dip_deg=(low, high),
            dip_spacing=str(raw["accumulator"]["spacing"]),
            threshold_sigma=float(raw["peaks"]["threshold_sigma"]),
            min_separation_m=float(raw["peaks"]["min_separation_m"]),
            max_picks=int(raw["peaks"]["max_picks"]),
        )

    @property
    def dip_axis(self) -> FloatArray:
        """The dips voted on, always ascending and always spanning :attr:`dip_deg`."""
        low, high = self.dip_deg
        if self.dip_spacing == "dip":
            return np.linspace(low, high, self.dip_bins)
        tangents = np.linspace(np.tan(np.radians(low)), np.tan(np.radians(high)), self.dip_bins)
        return np.asarray(np.degrees(np.arctan(tangents)), dtype=np.float64)

    @property
    def azimuth_axis(self) -> FloatArray:
        return np.linspace(0.0, FULL_TURN_DEG, self.azimuth_bins, endpoint=False)


@dataclass(frozen=True, slots=True)
class HoughResult:
    """The accumulator and the picks read off it."""

    picks: tuple[Pick, ...]
    accumulator: FloatArray
    """``(depth, dip, azimuth)`` vote strength, normalised by samples crossed."""

    dip_axis: FloatArray
    azimuth_axis: FloatArray
    depth_m: FloatArray
    edges: FloatArray


def _smooth_axis(values: FloatArray, width: int, axis: int) -> FloatArray:
    kernel = np.ones(width) / width
    return np.asarray(
        np.apply_along_axis(lambda line: np.convolve(line, kernel, mode="same"), axis, values),
        dtype=np.float64,
    )


def _box_blur(values: FloatArray, rows: int, columns: int) -> FloatArray:
    """Separable moving average, treating azimuth as circular.

    A plain blur would damp the texture at 0 and 360 degrees differently from
    everywhere else, which is a seam no real hole has.
    """
    out = values
    if rows > 1:
        out = _smooth_axis(out, rows, axis=0)
    if columns > 1:
        pad = columns // 2
        wrapped = np.concatenate([out[:, -pad:], out, out[:, :pad]], axis=1)
        out = _smooth_axis(wrapped, columns, axis=1)[:, pad : pad + values.shape[1]]
    return out


def detect_edges(strip: FmiImage, config: BaselineConfig) -> FloatArray:
    """Depth-direction edge strength, zero wherever there is no measurement.

    Pad gaps are filled with the mean of the measured samples purely so the
    gradient operator has something finite to work on. The result is zeroed
    there immediately, so nothing invented by that fill survives into the vote.
    """
    mask = strip.pad_mask
    if not mask.any():
        raise ValueError("the strip has no measured samples at all")

    filled = np.where(mask, strip.image, float(np.mean(strip.image[mask])))
    smoothed = _box_blur(filled, config.smoothing_rows, config.smoothing_columns)
    strength = np.abs(np.gradient(smoothed, axis=0))
    strength[~mask] = 0.0

    cutoff = float(np.percentile(strength[mask], config.edge_percentile))
    strength[strength < cutoff] = 0.0
    return np.asarray(strength, dtype=np.float64)


def hough_accumulate(strip: FmiImage, edges: FloatArray, config: BaselineConfig) -> FloatArray:
    """Vote for every (depth, dip, azimuth) candidate.

    For a fixed (dip, azimuth) the trace is a known curve, so shifting each
    column by that curve's depth offset makes it horizontal and the vote is a
    sum across azimuth. Each candidate is normalised by how many real samples
    it crossed, so a trace spending most of its length in pad gaps cannot win
    on thin evidence.
    """
    rows, columns = edges.shape
    if strip.hole_diameter_m is None:
        raise ValueError(
            "the strip has no hole diameter, so a dip cannot be turned into an "
            "amplitude; set FmiImage.hole_diameter_m"
        )
    spacing = strip.sample_spacing_m
    if spacing <= 0.0:
        raise ValueError("the strip has no usable depth spacing")

    row_index = np.arange(rows)[:, None]
    column_index = np.arange(columns)[None, :]
    accumulator = np.zeros((rows, config.dip_bins, config.azimuth_bins), dtype=np.float64)

    for dip_bin, dip in enumerate(config.dip_axis):
        amplitude = amplitude_m(float(dip), strip.hole_diameter_m)
        for azimuth_bin, dip_azimuth in enumerate(config.azimuth_axis):
            offsets = np.rint(
                amplitude * np.cos(np.radians(strip.azimuth_deg - dip_azimuth)) / spacing
            ).astype(int)
            source = row_index + offsets[None, :]
            inside = (source >= 0) & (source < rows)
            clipped = np.clip(source, 0, rows - 1)
            usable = inside & strip.pad_mask[clipped, column_index]
            votes = np.where(usable, edges[clipped, column_index], 0.0).sum(axis=1)
            crossed = usable.sum(axis=1)
            accumulator[:, dip_bin, azimuth_bin] = np.where(
                crossed >= MIN_VOTING_FRACTION * columns, votes / np.maximum(crossed, 1), 0.0
            )
    return accumulator


def _pick_peaks(
    strip: FmiImage,
    accumulator: FloatArray,
    config: BaselineConfig,
    *,
    well: str,
) -> list[Pick]:
    """Read picks off the accumulator, strongest first, suppressing neighbours.

    Depth suppression rather than full three-dimensional suppression: two
    features at the same depth with different orientations are rare, and the
    evaluation matches on depth anyway, so a second pick at the same depth
    could only ever be a false positive.
    """
    # Best orientation per depth, and how strong that best was.
    flat = accumulator.reshape(accumulator.shape[0], -1)
    best_flat = np.argmax(flat, axis=1)
    best_score = flat[np.arange(flat.shape[0]), best_flat]
    dip_bin, azimuth_bin = np.unravel_index(best_flat, accumulator.shape[1:])

    voting = best_score[best_score > 0.0]
    if voting.size == 0:
        return []
    threshold = float(voting.mean() + config.threshold_sigma * voting.std())

    separation_rows = max(1, int(round(config.min_separation_m / strip.sample_spacing_m)))
    order = np.argsort(best_score)[::-1]
    taken: list[int] = []
    for row in order:
        score = float(best_score[row])
        if score <= threshold or len(taken) >= config.max_picks:
            break
        if any(abs(int(row) - other) < separation_rows for other in taken):
            continue
        taken.append(int(row))

    strongest = max(float(best_score.max()), np.finfo(float).tiny)
    picks = []
    for row in sorted(taken):
        picks.append(
            Pick(
                well=well,
                md_m=float(strip.depth_m[row]),
                dip_deg=float(config.dip_axis[dip_bin[row]]),
                azimuth_deg=float(config.azimuth_axis[azimuth_bin[row]]),
                label="hough",
                feature_type=BASELINE_CLASS,
                # Vote strength relative to the strongest vote in the strip.
                # It is a score, not a calibrated probability, and the results
                # write-up has to say so.
                confidence=min(1.0, float(best_score[row]) / strongest),
            )
        )
    return picks


def run_baseline(
    strip: FmiImage,
    config: BaselineConfig | None = None,
    *,
    well: str | None = None,
) -> HoughResult:
    """Run the whole baseline over one strip.

    Deterministic: there is no randomness anywhere in it, so the same strip and
    config always give the same picks.
    """
    config = config if config is not None else BaselineConfig.from_yaml()
    edges = detect_edges(strip, config)
    accumulator = hough_accumulate(strip, edges, config)
    picks = _pick_peaks(strip, accumulator, config, well=well or strip.well or "unknown")
    log.info(
        "hough baseline: %d pick(s) from a %s accumulator",
        len(picks),
        "x".join(str(n) for n in accumulator.shape),
    )
    return HoughResult(
        picks=tuple(picks),
        accumulator=accumulator,
        dip_axis=config.dip_axis,
        azimuth_axis=config.azimuth_axis,
        depth_m=strip.depth_m,
        edges=edges,
    )
