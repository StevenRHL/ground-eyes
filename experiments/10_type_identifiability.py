"""Experiment 10: the best type accuracy the generator permits (GE-0041).

Two type accuracies are published and neither carries a ceiling beside it:
0.694 at the pixel level (`07-fit-and-accuracy`) and 0.760 at the pick level
(`07-model-synthetic`). Both read as model quality. This run measures how much
of the gap between those and 1.0 is a labelling defect in
`configs/synth.yaml` rather than anything the network could fix.

It needs no data and no network: the ceiling is an integral over the
generator's own densities (:mod:`dipnet.synth.identifiability`), so it runs in
under a second and is exact rather than estimated.

    uv run python experiments/10_type_identifiability.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Final

import numpy as np
from dipnet.eval.results import record_note
from dipnet.synth import SynthConfig
from dipnet.synth.identifiability import Ceiling, ceiling

log = logging.getLogger("experiment-10")

RUN_NAME: Final = "10-type-identifiability"

PUBLISHED: Final = {
    "07-fit-and-accuracy": 0.694,
    "07-model-synthetic": 0.760,
}
"""Type accuracies already in `docs/results.md`, by the row that carries them.

Quoted with their row names so a reader can check them, which is the only form
MVP.md section 11 permits: every one of these is a recorded number.
"""


def table(measured: Ceiling) -> str:
    rows = [
        "| class | share of drawn features | best achievable recall |",
        "|---|---|---|",
    ]
    for name in sorted(measured.share):
        recall = measured.recall[name]
        marker = f"**{recall:.3f}**" if recall <= 0.01 else f"{recall:.3f}"  # noqa: PLR2004
        rows.append(f"| `{name}` | {measured.share[name]:.3f} | {marker} |")
    return "\n".join(rows)


def comparison(measured: Ceiling) -> str:
    rows = [
        "| row | reported type accuracy | share of the ceiling it reaches |",
        "|---|---|---|",
    ]
    for name, value in PUBLISHED.items():
        rows.append(f"| `{name}` | {value:.3f} | {value / measured.accuracy:.0%} |")
    return "\n".join(rows)


def mechanism(measured: Ceiling, weights: dict[str, float]) -> str:
    """The paragraph about what the label does and does not reach.

    Branches, because the generator's defect was fixed by subtraction and the
    prose that described it no longer has a subject. Written for whichever
    generator it is handed rather than for the committed one, so GE-0041's
    paragraph stays reachable - and under test - from the configuration it
    actually described.
    """
    route = """`synth.generator.place` draws every feature
with `features.thickness_m`, `features.contrast`, `features.visible_fraction`
and `features.dip_deg` whatever its label, and the only route from the label to
the pixels is one line of `_draw_feature`:

```python
sign = 1.0 if draw.label == "resistive_fracture" else -1.0
```
"""
    unlearnable = measured.unlearnable()
    if not unlearnable:
        return f"""**Why nothing it draws is unlearnable.** {route}
Everything else comes from one distribution per strip rather than per class,
so a label the pixels do not distinguish cannot be recovered from them by any
amount of training. GE-0041 measured that happening: `bed_boundary` and
`conductive_fracture` came out **pixel-identically** - same polarity, same
thickness and contrast distributions, same dip range, same visibility,
differing in nothing but the integer written to `class_mask` - and that class
sat at 0.000 achievable recall, holding the ceiling at 0.771.

GE-0036 removed the class from `features.class_weights` instead of drawing it
as a bed, so the defect is gone by subtraction rather than by fix: every class
this generator still draws is one a classifier could in principle predict. The
machinery that would have drawn it - `features.class_thickness_m`, and
`separable_by_thickness` above - is still live and still measured, because a
sedimentary generator would need it the moment one is built."""
    names = ", ".join(f"`{name}`" for name in unlearnable)
    drawn = ", ".join(
        f"`{name}` at a class weight of {weights.get(name, 0.0):g}" for name in unlearnable
    )
    return f"""**Why {names} cannot be learned.** {route}
So {names} and `conductive_fracture` are drawn **pixel-identically** - same
polarity, same thickness and contrast distributions, same dip range, same
visibility - and differ in nothing but the integer written to `class_mask`.
That is an identifiability failure rather than a training one: no classifier
separates two classes with identical likelihoods, and the Bayes-optimal
response is to always predict the larger prior. GE-0035 measured exactly that,
finding the type head predicting {names} on nothing at all - not on real rock,
and not on generated strips either, where the generator draws {drawn}."""


def overlap(measured: Ceiling, config: SynthConfig) -> str:
    """Where the loss sits once no class is outright unlearnable.

    The two paragraphs are one subject: `induced_fracture` is partially
    recoverable and `conductive_fracture` is not quite complete for the same
    reason, which is the band where the two densities cross.
    """
    top = float(config.features.dip_deg[1])
    low, high = (float(bound) for bound in config.artefacts.induced_fractures.dip_deg)
    recovered = measured.recall.get("induced_fracture", 0.0)
    # The two routes `induced_fracture` is drawn by, as shares of its own
    # features: `ceiling` recovers everything it draws above `features.dip_deg`,
    # so these are what its recall is made of rather than a restatement of it.
    expected = float(np.mean(config.features.count))
    weights = config.features.class_weights
    total_weight = sum(float(value) for value in weights.values())
    ordinary = expected * float(weights.get("induced_fracture", 0.0)) / total_weight
    artefact_count = float(np.mean(config.artefacts.induced_fractures.count))
    drawn = ordinary + artefact_count
    artefact = artefact_count / drawn if drawn else 0.0
    crossing = (ordinary * (top - low) / top) / drawn if drawn and top else 0.0
    lost = 1.0 - measured.recall.get("conductive_fracture", 1.0)
    return f"""**Where the remaining {measured.loss:.1%} sits.** In the two classes
that share a polarity and a dip range. Both `conductive_fracture` and
`induced_fracture` are drawn dark, and both are drawn over the 0-{top:g} degrees
of `features.dip_deg`, so across that range their likelihoods differ only in
their priors and the Bayes-optimal answer is always the larger one. What saves
`induced_fracture` from `bed_boundary`'s fate is a second placement path the
others do not have:

```python
place("induced_fracture", induced.dip_deg, 1.0)  # {low:g}-{high:g} degrees, full visibility
```

Above `features.dip_deg`'s ceiling that band belongs to nothing else, so a
feature dipping past {top:g} degrees is labelled by its dip alone. Its
{recovered:.3f} recall is exactly what it draws at {low:g} degrees or steeper:
the artefact path, which is {artefact:.1%} of its features, plus the
{crossing:.1%} of its ordinary copies that happen to land in the
{low:g}-{top:g} overlap. Nothing it draws shallower than that is recoverable at
all, which is why a class at weight 0.1 is separable while one at 0.15 was
not - an asymmetry the priors alone get backwards.

The same crossing is what costs `conductive_fracture` its last {lost:.1%}:
between {low:g} and {top:g} degrees both induced paths are live, so the induced
density is the larger one there and those pixels are better explained as
induced."""


def note(measured: Ceiling, *, synth: SynthConfig | None = None) -> str:
    config = synth if synth is not None else SynthConfig.from_yaml()
    weights = {str(name): float(weight) for name, weight in config.features.class_weights.items()}
    return f"""
The best type accuracy `configs/synth.yaml` permits, whatever the network.

**The ceiling is {measured.accuracy:.3f}.** So {measured.loss:.1%} of every type
accuracy this project reports on synthetic is a property of the generator and
not of the model, and no amount of training closes it.

{table(measured)}

{mechanism(measured, weights)}

{overlap(measured, config)}

**What this does to the published numbers.** Both read very differently
against a ceiling than against 1.0:

{comparison(measured)}

Both of those rows were measured on the generator GE-0036 replaced, so ADR
0003 decision 6 voids them until a retrain regenerates them: the shares above
say what they *would* be worth against this ceiling, not what this generator's
model scores. The point that survives the void is the one GE-0041 made - that
neither number should ever be quoted against 1.0.

**What it does not say.** Nothing about real data. This is the ceiling on
*synthetic* strips, where the labels are exact; a real-data type accuracy has
this defect underneath it plus the sim-to-real gap on top, and GE-0035 found
the real-data class also moves with the threshold and the depth interval. And
it is a statement about the committed config: change `features.class_weights`,
or give a class its own thickness and contrast, and re-running this is how you
learn what the new ceiling is.
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    measured = ceiling()
    log.info("type-accuracy ceiling %.4f (loss %.4f)", measured.accuracy, measured.loss)
    for name in sorted(measured.share):
        log.info(
            "  %-20s share %.3f  best recall %.3f",
            name,
            measured.share[name],
            measured.recall[name],
        )
    for name, value in PUBLISHED.items():
        log.info(
            "  %s reports %.3f, which is %.0f%% of the ceiling",
            name,
            value,
            100 * value / measured.accuracy,
        )

    if args.no_record:
        log.info("not recorded (--no-record)")
        return 0
    log.info("recorded in %s", record_note(RUN_NAME, note(measured)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
