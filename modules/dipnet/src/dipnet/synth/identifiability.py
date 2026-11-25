"""The best type accuracy the generator permits, whatever the network (GE-0041).

GE-0035 measured the type head predicting ``bed_boundary`` on **nothing** -
not on real rock, and not on generated strips either, where
``configs/synth.yaml`` draws it at a class weight of 0.15. Reading
``synth.generator`` says why, and it is not a training failure:

    for label in _choose_labels(rng, config, _integers(rng, features.count)):
        place(label, features.dip_deg, None)

``place`` draws every feature with ``features.thickness_m``,
``features.contrast``, ``features.visible_fraction`` and ``features.dip_deg``
*whatever the label is*, and the only route from the label to the pixels is one
line in ``_draw_feature``::

    sign = 1.0 if draw.label == "resistive_fracture" else -1.0

So ``bed_boundary`` and ``conductive_fracture`` are drawn **pixel-identically**:
same polarity, same thickness and contrast distributions, same dip range, same
visibility. They differ in nothing but the integer written to ``class_mask``.
No classifier can separate two classes with identical likelihoods, and the
Bayes-optimal answer is to always predict the one with the larger prior - which
is exactly what the head does.

**What is observable, and what therefore bounds the accuracy.** Three things.
The polarity, which identifies ``resistive_fracture`` outright. The dip,
because induced fractures have a *second* placement path at 82-89.5 degrees
and full visibility that the others do not::

    place("induced_fracture", induced.dip_deg, 1.0)

That is why a class at weight 0.1 is separable while one at 0.15 was not,
which the priors alone get backwards.

And, since GE-0036, the **thickness**: ``features.class_thickness_m`` lets a
class be drawn from its own range, and a range overlapping no other class's
identifies that class from its own pixels. Without that override, contrast,
thickness and visibility all come from one distribution for every label, so
conditioning on them changes no posterior and they carry no information -
which is the state this module was written to measure.

**What GE-0036 did with it, which was not the obvious thing.** The override
makes ``bed_boundary`` fully recoverable and lifts the ceiling to 0.901, but
GE-0036 rejected that and **dropped the class from
``features.class_weights``** instead, reaching 0.884. A bed is 10-20x thicker
than a fracture, so drawing 15% of features as beds raises the generator's own
class-mask density from 3.79% to 12.98% of live pixels - and that density is
the diagnostic ADR 0003's whole sim-to-real program turns on, with real 16A at
11.6% against this generator's 4%. A generator marking 12.98% would make the
two coincide while the training distribution became *less* like the rock;
FORGE is granite, and ``docs/pick-conventions.md`` records neither real well
holding a single bedding pick.

So the committed generator has no unlearnable class, and the override above is
kept because this module must stay correct for a generator that uses it -
a sedimentary one would, the moment one is built.

**Computed rather than sampled.** The ceiling is an integral over the generator's
own densities, so it is evaluated directly instead of estimated by binning
drawn features - binning finely enough to resolve the 82-85 degree overlap
would leave a handful of features per bin, and an empirical maximum over small
bins overestimates the ceiling it is meant to bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from dipnet.synth.config import SynthConfig

__all__ = ["DIP_SAMPLES", "Ceiling", "ceiling"]

DIP_SAMPLES: Final = 20_001
"""Points the dip axis is integrated over.

Odd, for Simpson-free midpoint symmetry, and fine enough that the 82-89.5
degree induced window - the only place the densities cross - is resolved to
better than a thousandth of a degree.
"""

_RESISTIVE: Final = "resistive_fracture"
_INDUCED: Final = "induced_fracture"


@dataclass(frozen=True, slots=True)
class Ceiling:
    """The best type accuracy the generator permits, and where the loss sits."""

    accuracy: float
    """Share of drawn features a perfect classifier would label correctly."""

    recall: dict[str, float]
    """Per class, the share of *its* features that any classifier could recover."""

    share: dict[str, float]
    """Per class, the share of all drawn features it accounts for."""

    @property
    def loss(self) -> float:
        """The share no classifier can get right, because the pixels do not say."""
        return 1.0 - self.accuracy

    def unlearnable(self, *, tolerance: float = 0.01) -> list[str]:
        """Classes a perfect classifier would still essentially never predict."""
        return sorted(name for name, value in self.recall.items() if value <= tolerance)


def ceiling(config: SynthConfig | None = None, *, samples: int = DIP_SAMPLES) -> Ceiling:
    """Integrate the generator's own densities for the Bayes-optimal accuracy.

    A feature is identifiable only through its polarity and its dip, so the
    densities are built over dip for each class, split by polarity, and the
    pointwise maximum is integrated: that is what a classifier with perfect
    knowledge of the generator would achieve.
    """
    config = config or SynthConfig.from_yaml()
    features = config.features
    induced = config.artefacts.induced_fractures

    weights = {str(name): float(value) for name, value in features.class_weights.items()}
    total_weight = sum(weights.values())
    expected_features = float(np.mean(features.count))
    expected_induced = float(np.mean(induced.count)) if induced.enabled else 0.0

    low, high = float(features.dip_deg[0]), float(features.dip_deg[1])
    induced_low, induced_high = float(induced.dip_deg[0]), float(induced.dip_deg[1])
    axis = np.linspace(min(low, induced_low), max(high, induced_high), samples)
    step = float(axis[1] - axis[0])

    # Expected count per class per degree of dip. The ordinary path spreads
    # each class over `features.dip_deg`; the induced artefact adds a second,
    # narrower band that nothing else occupies above `features.dip_deg`'s top.
    density = {
        name: expected_features * (weight / total_weight) * _uniform(axis, low, high)
        for name, weight in weights.items()
    }
    if expected_induced > 0.0:
        density[_INDUCED] = density.get(_INDUCED, np.zeros_like(axis)) + (
            expected_induced * _uniform(axis, induced_low, induced_high)
        )

    drawn = {name: float(values.sum() * step) for name, values in density.items()}
    total = sum(drawn.values())
    if total <= 0.0:
        raise ValueError("the generator draws no features, so there is no ceiling to compute")

    # Two things split the classes into groups that can never be confused:
    # polarity, and a thickness range that overlaps no other class's. A class
    # with both to itself is identifiable from its own pixels, so it competes
    # with nothing and recovers everything drawn of it.
    groups: dict[tuple[str, str], list[str]] = {}
    for name in density:
        polarity = "bright" if name == _RESISTIVE else "dark"
        separable = features.separable_by_thickness(name)  # type: ignore[arg-type]
        groups.setdefault((polarity, name if separable else "shared"), []).append(name)

    correct = {name: 0.0 for name in density}
    for group in groups.values():
        if not group:
            continue
        stacked = np.vstack([density[name] for name in group])
        winner = stacked.argmax(axis=0)
        strongest = stacked.max(axis=0)
        for index, name in enumerate(group):
            correct[name] += float((strongest * (winner == index)).sum() * step)

    return Ceiling(
        accuracy=sum(correct.values()) / total,
        recall={
            name: (correct[name] / drawn[name] if drawn[name] > 0.0 else 0.0) for name in density
        },
        share={name: drawn[name] / total for name in density},
    )


def _uniform(axis: np.ndarray, low: float, high: float) -> np.ndarray:
    """Density of a uniform distribution over ``[low, high]``, on ``axis``."""
    if high <= low:
        raise ValueError(f"a dip range must increase, got [{low}, {high}]")
    inside = (axis >= low) & (axis <= high)
    return np.where(inside, 1.0 / (high - low), 0.0)
