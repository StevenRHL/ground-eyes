"""Settings for the synthetic generator, read from ``configs/synth.yaml``.

Every artefact carries its own ``enabled`` flag so the realism ablation
(experiment 3) can turn one thing off at a time and measure what it was worth.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Final, Self, get_type_hints

import yaml
from ge_contract import FeatureType

from dipnet.geometry import MAX_DIP_DEG
from dipnet.io.registry import repo_root

__all__ = [
    "DEFAULT_SYNTH_CONFIG_PATH",
    "ArtefactConfig",
    "BackgroundConfig",
    "BreakoutConfig",
    "ButtonNoiseConfig",
    "FeatureConfig",
    "InducedFractureConfig",
    "OvalHoleConfig",
    "PadGapConfig",
    "Range",
    "StickSlipConfig",
    "StripConfig",
    "SynthConfig",
]

DEFAULT_SYNTH_CONFIG_PATH: Final = repo_root() / "configs" / "synth.yaml"

Range = tuple[float, float]


def _check_range(name: str, value: Range) -> None:
    low, high = value
    if low > high:
        raise ValueError(f"{name}: range low {low} is above high {high}")


@dataclass(frozen=True, slots=True)
class StripConfig:
    """Size and depth scale of one generated strip."""

    depth_samples: int
    azimuth_samples: int
    sample_spacing_m: float
    start_depth_m: float
    hole_diameter_m: float

    def __post_init__(self) -> None:
        if self.depth_samples < 1 or self.azimuth_samples < 1:
            raise ValueError("a strip needs at least one sample on each axis")
        if self.sample_spacing_m <= 0.0:
            raise ValueError(f"sample spacing must be positive, got {self.sample_spacing_m}")
        if self.hole_diameter_m <= 0.0:
            raise ValueError(f"hole diameter must be positive, got {self.hole_diameter_m}")

    @property
    def height_m(self) -> float:
        return self.depth_samples * self.sample_spacing_m


@dataclass(frozen=True, slots=True)
class BackgroundConfig:
    """Layered beds plus one power-law texture field (ADR 0005).

    The three ``texture_*`` settings replaced four ``fractal_*`` ones. The old
    model summed bilinearly upsampled octaves, which put 98.9% of its variance
    into ramps interpolated from grids as coarse as 32x11 and left exactly one
    pixel-scale term carrying 1.1% - and that one was uncorrelated. So
    fine-scale contrast was only reachable by raising coarse amplitude, which
    is what drove GE-0036's x6.4 correction and made the network fire on real
    textured rock. A power law has correlated detail at every scale, and
    separates how much texture there is from how it is distributed across
    scales.
    """

    enabled: bool = True
    bed_thickness_m: Range = (0.05, 0.4)
    bed_contrast: Range = (0.05, 0.35)
    # The field's standard deviation, directly: it is normalised to unit
    # variance before this scales it. Under the octave sum the equivalent knob
    # scaled an un-normalised sum, so its fitted 1.6 does not carry over.
    texture_amplitude: float = 0.25
    # Exponent of the power spectrum, `P(k) ~ k**-beta`. Larger is redder:
    # more of the variance at coarse scales, less fine detail. This is what
    # `gradient p50` and the depth spectrum slope answer to, and the whole
    # reason for the new model is that it is a knob at all.
    texture_beta: float = 2.5
    # How much faster the envelope falls along depth than along azimuth.
    # Above 1 smooths depth relative to azimuth; 1 is isotropic in samples.
    # Not in samples-per-metre: the two axes are sampled differently (2.54 mm
    # in depth against about 3.77 mm per column at 8.5 in), so an isotropic
    # *field* is not an isotropic *array* and the fit decides which is wanted.
    texture_anisotropy: float = 1.0

    def __post_init__(self) -> None:
        _check_range("bed_thickness_m", self.bed_thickness_m)
        _check_range("bed_contrast", self.bed_contrast)
        if self.bed_thickness_m[0] <= 0.0:
            raise ValueError("bed thickness must be positive")
        if self.texture_amplitude < 0.0:
            raise ValueError("texture amplitude must not be negative")
        if self.texture_beta < 0.0:
            raise ValueError("texture beta must not be negative")
        if self.texture_anisotropy <= 0.0:
            raise ValueError("texture anisotropy must be positive")


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """The planar features themselves: the things the model has to find."""

    count: tuple[int, int] = (3, 10)
    dip_deg: Range = (0.0, 85.0)
    thickness_m: Range = (0.002, 0.02)
    contrast: Range = (0.25, 0.9)
    visible_fraction: Range = (0.45, 1.0)
    class_weights: Mapping[FeatureType, float] = field(
        default_factory=lambda: {
            "bed_boundary": 0.15,
            "conductive_fracture": 0.5,
            "resistive_fracture": 0.25,
            "induced_fracture": 0.1,
        }
    )

    class_thickness_m: Mapping[FeatureType, Range] = field(default_factory=dict)
    """Per-class thickness ranges, overriding :attr:`thickness_m`.

    Exists because without it a class can be undrawable (GE-0041).
    ``_draw_feature`` reads the label for one thing only - the polarity - so
    ``bed_boundary`` and ``conductive_fracture`` came out pixel-identical:
    same sign, same thickness, same contrast, same dip, same visibility. No
    classifier can separate two classes with identical likelihoods, and the
    generator capped every type accuracy the project could report at 0.771.

    A bed is not a fracture-width feature, so giving it bed-like thickness is
    what the geology says anyway rather than a trick to make a metric move.
    """

    class_contrast: Mapping[FeatureType, Range] = field(default_factory=dict)
    """Per-class contrast ranges, overriding :attr:`contrast`. See above."""

    def thickness_for(self, label: FeatureType) -> Range:
        """The thickness range this class is drawn from."""
        return self.class_thickness_m.get(label, self.thickness_m)

    def contrast_for(self, label: FeatureType) -> Range:
        """The contrast range this class is drawn from."""
        return self.class_contrast.get(label, self.contrast)

    def separable_by_thickness(self, label: FeatureType) -> bool:
        """Whether this class's thickness range overlaps no other class's.

        What makes a class identifiable at all, and the reason
        :mod:`dipnet.synth.identifiability` can treat it as fully recoverable:
        a feature whose thickness could only have come from one class is
        labelled by its own pixels.
        """
        low, high = self.thickness_for(label)
        for other in self.class_weights:
            if other == label or not self.class_weights.get(other, 0.0):
                continue
            other_low, other_high = self.thickness_for(other)
            if low < other_high and other_low < high:
                return False
        return True

    def __post_init__(self) -> None:
        for name in ("dip_deg", "thickness_m", "contrast", "visible_fraction"):
            _check_range(name, getattr(self, name))
        for label, bounds in self.class_thickness_m.items():
            _check_range(f"class_thickness_m[{label}]", bounds)
            if bounds[0] <= 0.0:
                raise ValueError(f"class_thickness_m[{label}] must be positive")
        for label, bounds in self.class_contrast.items():
            _check_range(f"class_contrast[{label}]", bounds)
        if self.count[0] < 0 or self.count[0] > self.count[1]:
            raise ValueError(f"feature count range is nonsense: {self.count}")
        if not self.dip_deg[0] >= 0.0 or self.dip_deg[1] >= MAX_DIP_DEG:
            raise ValueError(
                f"dip range must sit inside [0, {MAX_DIP_DEG}), got {self.dip_deg}: "
                "a vertical plane has no finite sinusoid amplitude"
            )
        if not self.visible_fraction[0] > 0.0 or self.visible_fraction[1] > 1.0:
            raise ValueError(f"visible_fraction must be in (0, 1], got {self.visible_fraction}")
        if any(weight < 0.0 for weight in self.class_weights.values()):
            raise ValueError("class weights must not be negative")
        if sum(self.class_weights.values()) <= 0.0:
            raise ValueError("at least one class must have a positive weight")


@dataclass(frozen=True, slots=True)
class PadGapConfig:
    """Pads do not cover the whole wall. The gaps are masked, never filled."""

    enabled: bool = True
    pads: int = 8
    pad_coverage: float = 0.55

    def __post_init__(self) -> None:
        if self.pads < 1:
            raise ValueError("need at least one pad")
        if not 0.0 < self.pad_coverage <= 1.0:
            raise ValueError(f"pad coverage must be in (0, 1], got {self.pad_coverage}")


@dataclass(frozen=True, slots=True)
class ButtonNoiseConfig:
    """Per-sample noise, per-button gain drift and the occasional dead button."""

    enabled: bool = True
    sigma: float = 0.04
    column_gain_sigma: float = 0.05
    dead_button_probability: float = 0.01

    def __post_init__(self) -> None:
        if self.sigma < 0.0 or self.column_gain_sigma < 0.0:
            raise ValueError("noise sigmas must not be negative")
        if not 0.0 <= self.dead_button_probability <= 1.0:
            raise ValueError("dead button probability must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class StickSlipConfig:
    """The tool sticks then jumps, so depth is sampled unevenly."""

    enabled: bool = True
    amplitude: float = 0.35
    wavelength_m: float = 0.15

    def __post_init__(self) -> None:
        if not 0.0 <= self.amplitude < 1.0:
            raise ValueError(
                f"stick-slip amplitude must be in [0, 1), got {self.amplitude}: "
                "at 1 the depth axis would stop increasing"
            )
        if self.wavelength_m <= 0.0:
            raise ValueError("stick-slip wavelength must be positive")


@dataclass(frozen=True, slots=True)
class OvalHoleConfig:
    """An oval hole modulates sinusoid amplitude with azimuth."""

    enabled: bool = True
    ellipticity: float = 0.06

    def __post_init__(self) -> None:
        if not 0.0 <= self.ellipticity < 1.0:
            raise ValueError(f"ellipticity must be in [0, 1), got {self.ellipticity}")


@dataclass(frozen=True, slots=True)
class BreakoutConfig:
    """Stress-induced spalling, in a pair 180 degrees apart."""

    enabled: bool = True
    width_deg: Range = (12.0, 30.0)
    contrast: float = 0.5

    def __post_init__(self) -> None:
        _check_range("width_deg", self.width_deg)
        if self.width_deg[0] <= 0.0:
            raise ValueError("breakout width must be positive")


@dataclass(frozen=True, slots=True)
class InducedFractureConfig:
    """Near-vertical drilling-induced fractures, which real logs are full of."""

    enabled: bool = True
    count: tuple[int, int] = (0, 2)
    dip_deg: Range = (82.0, 89.5)

    def __post_init__(self) -> None:
        _check_range("dip_deg", self.dip_deg)
        if self.dip_deg[1] >= MAX_DIP_DEG:
            raise ValueError(f"induced dip must stay below {MAX_DIP_DEG}, got {self.dip_deg}")


@dataclass(frozen=True, slots=True)
class ArtefactConfig:
    """Every artefact, each independently switchable for the ablation."""

    pad_gaps: PadGapConfig = field(default_factory=PadGapConfig)
    button_noise: ButtonNoiseConfig = field(default_factory=ButtonNoiseConfig)
    stick_slip: StickSlipConfig = field(default_factory=StickSlipConfig)
    oval_hole: OvalHoleConfig = field(default_factory=OvalHoleConfig)
    breakouts: BreakoutConfig = field(default_factory=BreakoutConfig)
    induced_fractures: InducedFractureConfig = field(default_factory=InducedFractureConfig)

    def all_disabled(self) -> ArtefactConfig:
        """The same settings with every artefact off: the ablation's clean end."""
        return ArtefactConfig(
            **{item.name: type(getattr(self, item.name))(enabled=False) for item in fields(self)}
        )

    @property
    def enabled_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in fields(self) if getattr(self, item.name).enabled)


def _build(cls: type[Any], raw: Mapping[str, Any]) -> Any:
    """Build a config dataclass from YAML, converting lists to tuples.

    Annotations are resolved with ``get_type_hints`` rather than read off the
    field: ``from __future__ import annotations`` makes ``field.type`` a string,
    so a nested section would silently stay a plain dict.
    """
    hints = get_type_hints(cls)
    unknown = set(raw) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown setting(s) {', '.join(sorted(unknown))}")
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        annotation = hints[name]
        if isinstance(annotation, type) and is_dataclass(annotation) and isinstance(value, Mapping):
            kwargs[name] = _build(annotation, value)
        elif isinstance(value, list):
            kwargs[name] = tuple(value)
        elif isinstance(value, Mapping):
            # A mapping of ranges, such as `class_thickness_m`. Its *values*
            # arrive as YAML lists and have to become tuples too, or
            # `_check_range` is handed a list and the config silently holds a
            # different type than every other range in the file.
            kwargs[name] = {
                key: tuple(inner) if isinstance(inner, list) else inner
                for key, inner in value.items()
            }
        else:
            kwargs[name] = value
    return cls(**kwargs)


@dataclass(frozen=True, slots=True)
class SynthConfig:
    """The whole generator configuration."""

    strip: StripConfig
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    artefacts: ArtefactConfig = field(default_factory=ArtefactConfig)

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_SYNTH_CONFIG_PATH) -> Self:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or "strip" not in raw:
            raise ValueError(f"{path}: needs a top-level 'strip' section")
        return cls(
            strip=_build(StripConfig, raw["strip"]),
            background=_build(BackgroundConfig, raw.get("background", {})),
            features=_build(FeatureConfig, raw.get("features", {})),
            artefacts=_build(ArtefactConfig, raw.get("artefacts", {})),
        )

    def without_artefacts(self) -> SynthConfig:
        """This configuration with every artefact switched off."""
        return SynthConfig(
            strip=self.strip,
            background=self.background,
            features=self.features,
            artefacts=self.artefacts.all_disabled(),
        )
