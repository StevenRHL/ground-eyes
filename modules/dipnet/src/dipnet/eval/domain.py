"""What a real FMI strip has that a generated one does not (GE-0035).

Every statistic here is measured on the tensor
:func:`dipnet.model.data.normalise` returns, because that is what the network
is handed, and a difference normalisation removes is not one the model can see.
That constraint does most of the work. ``normalise`` takes ``log10`` and then
standardises by each strip's own live pixels, so the first two moments are
matched between any two strips **by construction** and cannot be the gap.
Neither can pad coverage, which is 51% on the real 16A deliverable against the
generator's 55%, nor the column count, which GE-0031 measured at +0.005 pixel
F1. What is left is higher-order texture - exactly the part of
``configs/synth.yaml`` that GE-0015 chose by eye.

**Gaps are the trap, and they are why this module exists rather than three
lines of numpy.** ``normalise`` writes 0.0 into pad gaps, which is also the
mean of the live pixels, so a gradient taken across the whole array sees a step
at every pad boundary. The real image and the generator have different
coverage and different numbers of pads, so that artefact *differs between the
two populations* and would be measured as a domain gap when it is a
measurement error - a false positive that would then send GE-0036 to tune the
wrong knob. Every statistic below therefore reads only windows that are
entirely live, and :func:`live_mask` is the one definition of "live", matching
``normalise``'s own: a pad measured it *and* the value is finite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import yaml

from dipnet.io.registry import repo_root

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.io.dlis import FmiImage

__all__ = [
    "flatten",
    "DEFAULT_CONFIG_PATH",
    "DomainConfig",
    "StripStats",
    "column_gain_std",
    "contrast_at",
    "depth_gradient",
    "depth_spectrum_slope",
    "live_mask",
    "measure",
    "normalised",
    "run_length_mean",
]

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "domain.yaml"

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class DomainConfig:
    """Settings for the domain-gap statistics. Nothing is defaulted in code."""

    gradient_percentiles: tuple[float, ...]
    contrast_windows_px: tuple[int, ...]
    run_length_quantile: float
    """Gradient quantile above which a pixel counts as part of a run."""

    spectrum_band_px: tuple[int, int]
    """Wavelengths, in depth samples, over which the power-law slope is fitted."""

    def __post_init__(self) -> None:
        if not self.gradient_percentiles:
            raise ValueError("at least one gradient percentile is needed")
        if any(not 0.0 <= p <= 100.0 for p in self.gradient_percentiles):  # noqa: PLR2004
            raise ValueError(f"percentiles must be in [0, 100], got {self.gradient_percentiles}")
        if any(w < 2 for w in self.contrast_windows_px):  # noqa: PLR2004
            raise ValueError(
                f"a contrast window must span 2 px or more, got {self.contrast_windows_px}"
            )
        if not 0.0 < self.run_length_quantile < 1.0:
            raise ValueError(
                f"the run-length quantile must be in (0, 1), got {self.run_length_quantile}"
            )
        low, high = self.spectrum_band_px
        if not 1 < low < high:
            raise ValueError(
                "the spectrum band must be an increasing range above 1 px, "
                f"got {self.spectrum_band_px}"
            )

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> DomainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        band = raw["spectrum_band_px"]
        return cls(
            gradient_percentiles=tuple(float(p) for p in raw["gradient_percentiles"]),
            contrast_windows_px=tuple(int(w) for w in raw["contrast_windows_px"]),
            run_length_quantile=float(raw["run_length_quantile"]),
            spectrum_band_px=(int(band[0]), int(band[1])),
        )


@dataclass(frozen=True, slots=True)
class StripStats:
    """One strip's higher-order structure, as the network is handed it."""

    live_fraction: float
    """The control. Known to be close between the two populations (51% against
    55%), so a large difference here means the comparison is wrong."""

    gradient: dict[float, float]
    """Percentile to magnitude of the depth gradient, over live-adjacent pairs."""

    contrast: dict[int, float]
    """Window size in pixels to the standard deviation inside fully live windows."""

    run_length_mean: float
    """Mean vertical run of above-quantile gradient pixels. A trace is a long
    run and granite speckle is short ones, so this separates texture from
    feature where a percentile cannot."""

    column_gain_std: float
    """Spread of per-column means. Button gain drift, which the generator models."""

    depth_spectrum_slope: float
    """Slope of log power against log frequency down depth. Fractal texture is a
    power law, and `fractal_lacunarity` and `fractal_gain` set its exponent, so
    this statistic maps onto a knob rather than onto a feeling."""


def flatten(stats: StripStats) -> dict[str, float]:
    """The statistics as one flat mapping, keyed as the tables report them.

    The shared vocabulary between the measurement, the ranked table and the
    generator fit: `experiments/09_domain_gap.py` names its rows from these
    keys and :mod:`dipnet.synth.fit` names its objective from them, so a
    statistic cannot be called one thing in the report and another in the fit.
    """
    flat = {f"gradient p{percentile:g}": value for percentile, value in stats.gradient.items()}
    flat.update({f"contrast {window}px": value for window, value in stats.contrast.items()})
    flat["run length"] = stats.run_length_mean
    flat["column gain"] = stats.column_gain_std
    flat["spectrum slope"] = stats.depth_spectrum_slope
    flat["live fraction"] = stats.live_fraction
    return flat


def live_mask(image: FmiImage) -> BoolArray:
    """Pixels a pad measured *and* whose value is finite.

    The same definition :func:`dipnet.model.data.normalise` uses to decide what
    to standardise by, so the statistics describe the pixels the network's
    input was actually built from.
    """
    values = np.asarray(image.image, dtype=np.float64)
    return np.asarray(np.asarray(image.pad_mask, dtype=bool) & np.isfinite(values), dtype=bool)


def normalised(image: FmiImage) -> FloatArray:
    """The strip as the network receives it: log, standardised, gaps at zero."""
    from dipnet.model.data import normalise  # noqa: PLC0415  (deferred: torch is slow)

    return np.asarray(normalise(image.image, image.pad_mask).numpy(), dtype=np.float64)


def depth_gradient(values: FloatArray, live: BoolArray) -> FloatArray:
    """Absolute first difference down depth, over pairs where both rows are live.

    Down depth rather than across azimuth because a trace is a near-horizontal
    feature, so that is the direction its edge lives in and the one a
    convolution responds to.
    """
    both_live = live[:-1, :] & live[1:, :]
    if not both_live.any():
        return np.zeros(0, dtype=np.float64)
    difference = np.abs(np.diff(values, axis=0))
    return np.asarray(difference[both_live], dtype=np.float64)


def contrast_at(values: FloatArray, live: BoolArray, window: int) -> float:
    """Standard deviation inside fully live ``window`` x ``window`` boxes.

    Computed from summed-area tables so every placement is considered at once;
    a Python loop over a 787 x 360 strip and three window sizes would dominate
    the run. Boxes that touch a pad gap are dropped rather than filled, because
    a filled gap is a zero and zeros would read as low contrast.
    """
    rows, columns = values.shape
    if window > rows or window > columns:
        return math.nan
    counts = _box_sums(live.astype(np.float64), window)
    full = counts >= window * window - 0.5
    if not full.any():
        return math.nan
    total = _box_sums(np.where(live, values, 0.0), window)[full]
    squares = _box_sums(np.where(live, values * values, 0.0), window)[full]
    n = float(window * window)
    variance = np.maximum(squares / n - (total / n) ** 2, 0.0)
    return float(np.sqrt(variance).mean())


def _box_sums(values: FloatArray, window: int) -> FloatArray:
    """Sum inside every ``window`` x ``window`` box, by summed-area table."""
    padded = np.zeros((values.shape[0] + 1, values.shape[1] + 1), dtype=np.float64)
    padded[1:, 1:] = values.cumsum(axis=0).cumsum(axis=1)
    return np.asarray(
        padded[window:, window:]
        - padded[:-window, window:]
        - padded[window:, :-window]
        + padded[:-window, :-window],
        dtype=np.float64,
    )


def run_length_mean(values: FloatArray, live: BoolArray, *, quantile: float) -> float:
    """Mean vertical run of pixels whose depth gradient is above ``quantile``.

    A fracture trace is a long run of strong gradient down a column; granite
    speckle is a scatter of short ones. Two strips can therefore match on every
    gradient percentile and still differ completely here, which is why a
    distribution alone is not enough.
    """
    gradients = depth_gradient(values, live)
    if gradients.size == 0:
        return math.nan
    cut = float(np.quantile(gradients, quantile))
    both_live = live[:-1, :] & live[1:, :]
    strong = (np.abs(np.diff(values, axis=0)) > cut) & both_live
    lengths: list[int] = []
    for column in range(strong.shape[1]):
        lengths.extend(_runs(strong[:, column]))
    return float(np.mean(lengths)) if lengths else math.nan


def _runs(flags: BoolArray) -> list[int]:
    """Lengths of the consecutive ``True`` stretches in a 1-D mask."""
    if not flags.any():
        return []
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [int(stop - start) for start, stop in zip(edges[::2], edges[1::2], strict=True)]


def column_gain_std(values: FloatArray, live: BoolArray) -> float:
    """Spread of the per-column means, over columns that hold any live pixel."""
    counts = live.sum(axis=0)
    usable = counts > 0
    if usable.sum() < 2:  # noqa: PLR2004 - a spread needs two columns
        return math.nan
    totals = np.where(live, values, 0.0).sum(axis=0)[usable]
    means = totals / counts[usable]
    return float(means.std())


def depth_spectrum_slope(values: FloatArray, live: BoolArray, *, band: tuple[int, int]) -> float:
    """Power-law slope of the depth spectrum, over fully live columns.

    Only whole columns are used, and that is not a convenience: the pad gaps in
    both the real deliverable and the generator are contiguous column ranges,
    so a fully live column is a clean, gap-free signal to transform. Zero-filled
    gaps inside a column would put a step into the spectrum and flatten the
    slope towards noise.
    """
    whole = live.all(axis=0)
    if not whole.any():
        return math.nan
    columns = values[:, whole]
    rows = columns.shape[0]
    low, high = band
    if high >= rows:
        return math.nan
    power = (np.abs(np.fft.rfft(columns - columns.mean(axis=0), axis=0)) ** 2).mean(axis=1)
    # Index k of an rfft is a wavelength of rows/k samples, so the band in
    # pixels becomes a band in k the other way round.
    k_low, k_high = max(1, rows // high), min(rows // low, power.size - 1)
    if k_high <= k_low:
        return math.nan
    k = np.arange(k_low, k_high + 1, dtype=np.float64)
    spectrum = power[k_low : k_high + 1]
    if not np.all(spectrum > 0.0):
        return math.nan
    slope, _ = np.polyfit(np.log(k), np.log(spectrum), 1)
    return float(slope)


def measure(image: FmiImage, config: DomainConfig) -> StripStats:
    """Every statistic for one strip, on the tensor the network is handed."""
    values = normalised(image)
    live = live_mask(image)
    gradients = depth_gradient(values, live)
    return StripStats(
        live_fraction=float(live.mean()),
        gradient={
            percentile: (
                float(np.percentile(gradients, percentile)) if gradients.size else math.nan
            )
            for percentile in config.gradient_percentiles
        },
        contrast={
            window: contrast_at(values, live, window) for window in config.contrast_windows_px
        },
        run_length_mean=run_length_mean(values, live, quantile=config.run_length_quantile),
        column_gain_std=column_gain_std(values, live),
        depth_spectrum_slope=depth_spectrum_slope(values, live, band=config.spectrum_band_px),
    )
