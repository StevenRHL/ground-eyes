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


def note(measured: Ceiling) -> str:
    weights = {
        str(name): float(weight)
        for name, weight in SynthConfig.from_yaml().features.class_weights.items()
    }
    unlearnable = measured.unlearnable()
    names = ", ".join(f"`{name}`" for name in unlearnable) or "none"
    drawn = ", ".join(
        f"`{name}` at a class weight of {weights.get(name, 0.0):g}" for name in unlearnable
    )
    return f"""
The best type accuracy `configs/synth.yaml` permits, whatever the network.

**The ceiling is {measured.accuracy:.3f}.** So {measured.loss:.1%} of every type
accuracy this project reports on synthetic is a property of the generator and
not of the model, and no amount of training closes it.

{table(measured)}

**Why {names} cannot be learned.** `synth.generator.place` draws every feature
with `features.thickness_m`, `features.contrast`, `features.visible_fraction`
and `features.dip_deg` whatever its label, and the only route from the label to
the pixels is one line of `_draw_feature`:

```python
sign = 1.0 if draw.label == "resistive_fracture" else -1.0
```

So `bed_boundary` and `conductive_fracture` are drawn **pixel-identically** -
same polarity, same thickness and contrast distributions, same dip range, same
visibility - and differ in nothing but the integer written to `class_mask`.
That is an identifiability failure rather than a training one: no classifier
separates two classes with identical likelihoods, and the Bayes-optimal
response is to always predict the larger prior. GE-0035 measured exactly that,
finding the type head predicting {names} on nothing at all - not on real rock,
and not on generated strips either, where the generator draws {drawn}.

**Why `induced_fracture` escapes at a lower weight.** It has a second
placement path the others do not:

```python
place("induced_fracture", induced.dip_deg, 1.0)   # 82-89.5 degrees, full visibility
```

Above `features.dip_deg`'s ceiling that band belongs to nothing else, so those
copies are identifiable. The copies drawn through `class_weights` are not,
which is why its recall is partial rather than complete - and why a class at
weight 0.1 is separable while one at 0.15 is not, an asymmetry the priors alone
get backwards.

**What this does to the published numbers.** Both read very differently
against a ceiling than against 1.0:

{comparison(measured)}

So the pick-level 0.760 is close to everything the generator allows, and the
remaining shortfall is mostly not the network's to fix. Neither row should be
quoted again without this number beside it.

**What it does not say.** Nothing about real data. This is the ceiling on
*synthetic* strips, where the labels are exact; a real-data type accuracy has
this defect underneath it plus the sim-to-real gap on top, and GE-0035 found
the real-data class also moves with the threshold and the depth interval. And
it is a statement about the committed config: change `features.class_weights`
or give `bed_boundary` its own thickness and contrast, and re-running this is
how you learn what the new ceiling is.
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
