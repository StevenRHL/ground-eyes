"""Generate synthetic FMI strips with exact labels.

The bet the whole project rests on: labelled real data is scarce, images are
not, so train on physics-based synthetic strips where every label is exact by
construction and test on real FMI (MVP.md section 2).

What makes that work is that the generator draws features with the *same*
sinusoid equation the fitter uses to recover them
(:mod:`dipnet.geometry`), so the geometry cannot drift between training and
inference. What makes it believable is the artefacts, and what makes the
artefacts honest is that each one can be switched off, so experiment 3 can
report which of them actually matter instead of assuming they all do.

The output shares :class:`~dipnet.io.dlis.FmiImage` with the real-data reader,
so anything that consumes a real strip consumes a synthetic one unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from ge_contract import FeatureType

from dipnet.eval.metrics import FEATURE_TYPES
from dipnet.geometry import FULL_TURN_DEG, HALF_TURN_DEG, Plane, amplitude_m
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.synth.config import Range, SynthConfig

__all__ = [
    "BACKGROUND_CLASS",
    "CLASS_INDEX",
    "SyntheticStrip",
    "generate",
]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int16]

BACKGROUND_CLASS: Final = 0
"""Per-pixel class index for "not on a feature"."""

CLASS_INDEX: Final[dict[FeatureType, int]] = {
    name: index for index, name in enumerate(FEATURE_TYPES, start=1)
}
"""Feature class to per-pixel index, derived from the contract's class list."""

_SYNTH_WELL: Final = "synthetic"


@dataclass(frozen=True, slots=True)
class SyntheticStrip:
    """One generated strip: the image, and the truth behind it."""

    image: FmiImage
    """Image, axes and pad mask, in the same type the real reader returns."""

    class_mask: IntArray
    """Per-pixel class index: 0 for background, else :data:`CLASS_INDEX`."""

    planes: tuple[Plane, ...]
    """Ground-truth planes, in the order they were drawn."""

    labels: tuple[FeatureType, ...]
    """Class of each plane, parallel to :attr:`planes`."""

    seed: int

    def __post_init__(self) -> None:
        if len(self.planes) != len(self.labels):
            raise ValueError(
                f"{len(self.planes)} planes but {len(self.labels)} labels: "
                "every plane must carry its class"
            )
        if self.class_mask.shape != self.image.image.shape:
            raise ValueError(
                f"class mask {self.class_mask.shape} does not match image {self.image.image.shape}"
            )
        if np.any(self.class_mask[~self.image.pad_mask] != BACKGROUND_CLASS):
            raise ValueError(
                "a pad gap carries a class label; a gap has no measurement, so "
                "it cannot be labelled"
            )

    @property
    def feature_fraction(self) -> float:
        """Share of measured pixels that sit on a feature."""
        measured = self.image.pad_mask
        if not measured.any():
            return 0.0
        return float((self.class_mask[measured] != BACKGROUND_CLASS).mean())

    def planes_of_type(self, feature_type: FeatureType) -> tuple[Plane, ...]:
        return tuple(
            plane
            for plane, label in zip(self.planes, self.labels, strict=True)
            if label == feature_type
        )

    def truth_picks(self, well: str) -> list[Pick]:
        """The generator's planes as picks, so `dipnet.eval` can consume them.

        The planes are drawn straight onto the image, so these picks are
        already in the borehole frame: nothing has to be rotated before they
        are scored against a prediction read off the image.
        """
        return [
            Pick(
                well=well,
                md_m=plane.z0_m,
                dip_deg=plane.dip_deg,
                azimuth_deg=plane.azimuth_deg,
                label=label,
                feature_type=label,
            )
            for plane, label in zip(self.planes, self.labels, strict=True)
        ]


_RESISTIVITY_DECADE_OFFSET: Final = 2.0
"""Decades added to the contrast field before it becomes resistivity (GE-0058).

Two, so a typical strip sits around 10**2 - the order of real 16A's median,
which is 110 to 180 in [1, 255] - and the most negative field value a default
config reaches stays clear of `normalise`'s 1e-3 floor. The network cannot see
this value: standardisation removes it. A test pins the margin.
"""


def _uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return float(rng.uniform(low, high)) if high > low else float(low)


def _integers(rng: np.random.Generator, bounds: tuple[int, int]) -> int:
    low, high = bounds
    return int(rng.integers(low, high + 1)) if high > low else int(low)


def _bilinear_upsample(coarse: FloatArray, shape: tuple[int, int]) -> FloatArray:
    """Resize a coarse grid to ``shape``, interpolating rather than repeating.

    Azimuth wraps, so the column axis is interpolated circularly: a seam at
    0/360 degrees would be a feature the model could learn that no real hole
    has. Nearest-neighbour upsampling was tried first and produced visible
    rectangular blocks - texture a network would happily latch onto.
    """
    rows, columns = shape
    grid_rows, grid_columns = coarse.shape

    row_positions = np.linspace(0.0, grid_rows - 1, rows)
    row_low = np.floor(row_positions).astype(int)
    row_high = np.minimum(row_low + 1, grid_rows - 1)
    row_fraction = (row_positions - row_low)[:, None]

    column_positions = np.linspace(0.0, grid_columns, columns, endpoint=False)
    column_low = np.floor(column_positions).astype(int) % grid_columns
    column_high = (column_low + 1) % grid_columns
    column_fraction = (column_positions - np.floor(column_positions))[None, :]

    top = (
        coarse[np.ix_(row_low, column_low)] * (1.0 - column_fraction)
        + coarse[np.ix_(row_low, column_high)] * column_fraction
    )
    bottom = (
        coarse[np.ix_(row_high, column_low)] * (1.0 - column_fraction)
        + coarse[np.ix_(row_high, column_high)] * column_fraction
    )
    return np.asarray(top * (1.0 - row_fraction) + bottom * row_fraction, dtype=np.float64)


def _fractal_noise(
    rng: np.random.Generator,
    shape: tuple[int, int],
    *,
    octaves: int,
    lacunarity: float,
    gain: float,
) -> FloatArray:
    """Sum of interpolated random grids: cheap 1/f texture, no dependency needed.

    Real rock texture has structure at every scale, so white noise reads as
    obviously synthetic while a single smooth field reads as too clean.
    """
    rows, columns = shape
    total = np.zeros(shape, dtype=np.float64)
    amplitude = 1.0
    frequency = 1.0
    norm = 0.0
    for _ in range(octaves):
        grid_rows = max(2, min(rows, int(rows * frequency / 16.0)))
        grid_columns = max(2, min(columns, int(columns * frequency / 16.0)))
        coarse = rng.normal(size=(grid_rows, grid_columns))
        total += amplitude * _bilinear_upsample(coarse, shape)
        norm += amplitude
        amplitude *= gain
        frequency *= lacunarity
    return np.asarray(total / norm, dtype=np.float64)


def _layered_background(
    rng: np.random.Generator,
    config: SynthConfig,
) -> tuple[FloatArray, list[tuple[float, float]]]:
    """Beds of differing resistivity, plus fractal texture."""
    strip = config.strip
    background = config.background
    shape = (strip.depth_samples, strip.azimuth_samples)
    image = np.zeros(shape, dtype=np.float64)
    beds: list[tuple[float, float]] = []
    if not background.enabled:
        return image, beds

    depth = 0.0
    level = float(rng.uniform(-0.2, 0.2))
    while depth < strip.height_m:
        thickness = _uniform(rng, background.bed_thickness_m)
        level += _uniform(rng, background.bed_contrast) * float(rng.choice([-1.0, 1.0]))
        level = float(np.clip(level, -1.0, 1.0))
        start = int(depth / strip.sample_spacing_m)
        stop = min(strip.depth_samples, int((depth + thickness) / strip.sample_spacing_m))
        image[start:stop, :] = level
        beds.append((strip.start_depth_m + depth, level))
        depth += thickness

    image += background.fractal_amplitude * _fractal_noise(
        rng,
        shape,
        octaves=background.fractal_octaves,
        lacunarity=background.fractal_lacunarity,
        gain=background.fractal_gain,
    )
    return image, beds


@dataclass(frozen=True, slots=True)
class _Draw:
    """One feature's randomised appearance. These values always travel together."""

    plane: Plane
    label: FeatureType
    thickness_m: float
    contrast: float
    visible_fraction: float


@dataclass(frozen=True, slots=True)
class _Canvas:
    """The arrays a feature is painted onto, and the axes they are indexed by."""

    image: FloatArray
    class_mask: IntArray
    depth_axis: FloatArray
    azimuth_axis: FloatArray


def _draw_feature(
    canvas: _Canvas,
    draw: _Draw,
    *,
    config: SynthConfig,
    rng: np.random.Generator,
) -> None:
    """Paint one sinusoid onto the image and into the class mask.

    Uses the amplitude from :func:`dipnet.geometry.amplitude_m`, modulated by
    the hole's ellipticity when that artefact is on, so the trace is not a
    perfect sine and the model cannot learn to assume one.
    """
    strip = config.strip
    oval = config.artefacts.oval_hole
    image, class_mask = canvas.image, canvas.class_mask
    azimuth_axis = canvas.azimuth_axis
    amplitude = amplitude_m(draw.plane.dip_deg, strip.hole_diameter_m)
    phase = np.radians(azimuth_axis - draw.plane.azimuth_deg)
    if oval.enabled and oval.ellipticity > 0.0:
        # An oval hole makes the effective radius azimuth-dependent.
        long_axis_deg = float(rng.uniform(0.0, FULL_TURN_DEG))
        radius_scale = 1.0 + oval.ellipticity * np.cos(
            2.0 * np.radians(azimuth_axis - long_axis_deg)
        )
    else:
        radius_scale = np.ones_like(azimuth_axis)
    trace_m = draw.plane.z0_m + amplitude * radius_scale * np.cos(phase)

    # Partial visibility: a real trace fades out rather than circling forever.
    visible = np.ones_like(azimuth_axis, dtype=bool)
    if draw.visible_fraction < 1.0:
        centre = float(rng.uniform(0.0, FULL_TURN_DEG))
        offset = np.abs((azimuth_axis - centre + HALF_TURN_DEG) % FULL_TURN_DEG - HALF_TURN_DEG)
        visible = offset <= draw.visible_fraction * HALF_TURN_DEG

    half = max(draw.thickness_m, strip.sample_spacing_m) / 2.0
    distance = np.abs(canvas.depth_axis[:, None] - trace_m[None, :])
    on_feature = (distance <= half) & visible[None, :]
    # Conductive features and bed contacts read dark, resistive ones bright.
    sign = 1.0 if draw.label == "resistive_fracture" else -1.0
    image[on_feature] = np.clip(image[on_feature] + sign * draw.contrast, -1.5, 1.5)
    class_mask[on_feature] = CLASS_INDEX[draw.label]


def _pad_mask(rng: np.random.Generator, config: SynthConfig) -> BoolArray:
    """Which samples the pads actually measured.

    FMI pads leave vertical stripes of no data. They are returned as a mask and
    the image is set to NaN there; nothing ever interpolates across them.
    """
    strip = config.strip
    gaps = config.artefacts.pad_gaps
    mask = np.ones((strip.depth_samples, strip.azimuth_samples), dtype=bool)
    if not gaps.enabled or gaps.pad_coverage >= 1.0:
        return mask
    azimuth = np.linspace(0.0, FULL_TURN_DEG, strip.azimuth_samples, endpoint=False)
    pad_span = FULL_TURN_DEG / gaps.pads
    rotation = float(rng.uniform(0.0, pad_span))
    within = (azimuth - rotation) % pad_span
    covered = within <= pad_span * gaps.pad_coverage
    mask[:, ~covered] = False
    return mask


def _apply_button_noise(
    image: FloatArray, mask: BoolArray, rng: np.random.Generator, config: SynthConfig
) -> None:
    noise = config.artefacts.button_noise
    if not noise.enabled:
        return
    columns = image.shape[1]
    if noise.column_gain_sigma > 0.0:
        # Per-button gain drift: the vertical striping real FMI always shows.
        gain: FloatArray = 1.0 + np.asarray(
            rng.normal(0.0, noise.column_gain_sigma, size=columns), dtype=np.float64
        )
        image *= gain[None, :]
    if noise.sigma > 0.0:
        image += rng.normal(0.0, noise.sigma, size=image.shape)
    if noise.dead_button_probability > 0.0:
        dead = rng.random(columns) < noise.dead_button_probability
        mask[:, dead] = False


def _depth_axis(rng: np.random.Generator, config: SynthConfig) -> FloatArray:
    """Depth per row, with stick-slip stretch if that artefact is on.

    Stays strictly increasing: the amplitude is bounded below 1 in config, so a
    stuck tool slows the axis but never reverses it.
    """
    strip = config.strip
    steps: FloatArray = np.full(strip.depth_samples, strip.sample_spacing_m, dtype=np.float64)
    slip = config.artefacts.stick_slip
    if slip.enabled and slip.amplitude > 0.0:
        phase = float(rng.uniform(0.0, FULL_TURN_DEG))
        position = np.arange(strip.depth_samples) * strip.sample_spacing_m
        wobble = np.sin(2.0 * np.pi * position / slip.wavelength_m + np.radians(phase))
        steps = steps * (1.0 + slip.amplitude * wobble)
    return np.asarray(strip.start_depth_m + np.cumsum(steps) - steps[0], dtype=np.float64)


def _apply_breakouts(
    image: FloatArray, rng: np.random.Generator, config: SynthConfig, azimuth_axis: FloatArray
) -> None:
    """A pair of spalled zones 180 degrees apart, as stress-induced breakouts are."""
    breakouts = config.artefacts.breakouts
    if not breakouts.enabled:
        return
    width = _uniform(rng, breakouts.width_deg)
    centre = float(rng.uniform(0.0, FULL_TURN_DEG))
    for offset in (0.0, HALF_TURN_DEG):
        distance = np.abs(
            (azimuth_axis - centre - offset + HALF_TURN_DEG) % FULL_TURN_DEG - HALF_TURN_DEG
        )
        inside = distance <= width / 2.0
        image[:, inside] -= breakouts.contrast


def _choose_labels(rng: np.random.Generator, config: SynthConfig, count: int) -> list[FeatureType]:
    names = list(config.features.class_weights)
    weights = np.asarray([config.features.class_weights[name] for name in names], dtype=np.float64)
    weights = weights / weights.sum()
    return [names[int(i)] for i in rng.choice(len(names), size=count, p=weights)]


def generate(config: SynthConfig, *, seed: int) -> SyntheticStrip:
    """Generate one strip. Identical ``config`` and ``seed`` give an identical strip."""
    rng = np.random.default_rng(seed)
    strip = config.strip
    features = config.features

    depth_axis = _depth_axis(rng, config)
    azimuth_axis = np.linspace(0.0, FULL_TURN_DEG, strip.azimuth_samples, endpoint=False)
    image, _beds = _layered_background(rng, config)
    class_mask = np.full(image.shape, BACKGROUND_CLASS, dtype=np.int16)

    planes: list[Plane] = []
    labels: list[FeatureType] = []

    canvas = _Canvas(
        image=image, class_mask=class_mask, depth_axis=depth_axis, azimuth_axis=azimuth_axis
    )

    def place(label: FeatureType, dip_range: Range, visible: float | None) -> None:
        plane = Plane(
            z0_m=float(rng.uniform(depth_axis[0], depth_axis[-1])),
            dip_deg=_uniform(rng, dip_range),
            azimuth_deg=float(rng.uniform(0.0, FULL_TURN_DEG)),
        )
        _draw_feature(
            canvas,
            _Draw(
                plane=plane,
                label=label,
                # Per class, so a class is not drawn pixel-identically to
                # another and left unlearnable (GE-0041). Defaults to the
                # shared range when a class has no override.
                thickness_m=_uniform(rng, features.thickness_for(label)),
                contrast=_uniform(rng, features.contrast_for(label)),
                visible_fraction=(
                    _uniform(rng, features.visible_fraction) if visible is None else visible
                ),
            ),
            config=config,
            rng=rng,
        )
        planes.append(plane)
        labels.append(label)

    for label in _choose_labels(rng, config, _integers(rng, features.count)):
        place(label, features.dip_deg, None)

    induced = config.artefacts.induced_fractures
    if induced.enabled:
        for _ in range(_integers(rng, induced.count)):
            # A drilling-induced fracture runs the length of the window, so it
            # is drawn at full visibility rather than fading out.
            place("induced_fracture", induced.dip_deg, 1.0)

    _apply_breakouts(image, rng, config, azimuth_axis)
    mask = _pad_mask(rng, config)
    _apply_button_noise(image, mask, rng, config)

    # Everything above built a *contrast* field, centred on zero: bed levels in
    # [-1, 1], with features, breakouts and button noise added as signed
    # contrast on top. `FmiImage.image` is documented as resistivity, and the
    # one path both real and synthetic strips take into the network
    # (`dipnet.model.data.normalise`) is `log10(clip(values, 1e-3, None))`.
    # Emitting the field directly pinned every non-positive pixel to the log
    # floor - 64.8% of live pixels on average and up to 99.1% of one strip, so
    # most of a strip reached the network as a single constant, against 0.000%
    # on real 16A whose values sit in [1, 255] (GE-0058).
    #
    # Exponentiating is the inverse of that log, so the network sees the
    # contrast the generator drew. Adding noise in field space before this is
    # the physically right order too: button gain and texture are
    # multiplicative on resistivity, which is additive in a log.
    #
    # **The offset takes no knob, deliberately.** `normalise` standardises each
    # strip by its own live pixels, so any `a * 10**(k * field)` reaches the
    # network identically: a and k cancel. It is not free of *all* purpose
    # though - it buys headroom above the clip, and it puts synthetic values on
    # the same order as a real deliverable so anything that reads raw values,
    # the viewer included, is not looking at a different scale.
    image = np.power(10.0, image + _RESISTIVITY_DECADE_OFFSET)

    # Pad gaps carry no measurement and therefore no label.
    image[~mask] = np.nan
    class_mask[~mask] = BACKGROUND_CLASS

    return SyntheticStrip(
        image=FmiImage(
            image=image,
            depth_m=depth_axis,
            azimuth_deg=azimuth_axis,
            pad_mask=mask,
            azimuth_reference=AzimuthReference.NORTH,
            well=_SYNTH_WELL,
            hole_diameter_m=strip.hole_diameter_m,
        ),
        class_mask=class_mask,
        planes=tuple(planes),
        labels=tuple(labels),
        seed=seed,
    )


def generate_many(config: SynthConfig, *, seeds: Sequence[int]) -> tuple[SyntheticStrip, ...]:
    """Generate a batch. Each strip is reproducible from its own seed alone."""
    return tuple(generate(config, seed=seed) for seed in seeds)
