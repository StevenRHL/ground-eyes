---
id: GE-0041
title: bed_boundary is unidentifiable by construction, and it bounds every type number
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0035]
branch: ge-0041-bed-boundary-unidentifiable
---
## Goal
Give `bed_boundary` pixel evidence that distinguishes it from
`conductive_fracture`, or stop drawing it - and measure the ceiling the
current generator puts on every type accuracy the project reports.

## Acceptance criteria
- [ ] The achievable type accuracy on the committed generator **measured**,
      not assumed: the share of drawn features whose class cannot be
      identified from pixels, taken from the generator rather than reasoned
      about
- [ ] `bed_boundary` given its own thickness and contrast ranges - the
      bed-like ones already in `configs/synth.yaml` under `background` - or
      removed from `features.class_weights` with the reason recorded
- [ ] Type accuracy on held-out synthetic re-measured per class, so the change
      is shown to have fixed the class it targets rather than the average
- [ ] The cost to the other three classes reported
- [ ] `libs/contract` keeps all four classes either way; this is about what the
      *generator draws*, not about the contract (a change there needs an ADR)
- [ ] A row or note in `docs/results.md` carrying the measured ceiling, so any
      future type number can be read against it

## Notes / handoff
Found by GE-0035 and diagnosed by a second session reading `generator.py`.
Verified here against the source before filing.

### The defect

`generate` places every feature chosen by `_choose_labels` through one call:

```python
for label in _choose_labels(rng, config, _integers(rng, features.count)):
    place(label, features.dip_deg, None)
```

and `place` draws it with `features.thickness_m`, `features.contrast`,
`features.visible_fraction` and `features.dip_deg` **regardless of the label**.
The only place the label reaches the pixels is the polarity:

```python
sign = 1.0 if draw.label == "resistive_fracture" else -1.0
```

So `bed_boundary` and `conductive_fracture` are drawn **pixel-identically**:
same polarity, same thickness distribution, same contrast distribution, same
dip range, same visibility. They differ in nothing but the integer written to
`class_mask`.

That is not a training failure, it is an **identifiability failure**. No
classifier can separate two classes with identical likelihoods, and the
Bayes-optimal behaviour is to always predict the one with the higher prior -
`conductive_fracture` at 0.5 against `bed_boundary` at 0.15. Which is exactly
what the head does: GE-0035 measured `bed_boundary` at **0.000 of marked
pixels on synthetic strips as well as on both real populations**.

### Why `induced_fracture` escapes this at a *lower* weight

It has a second path that the others do not:

```python
induced = config.artefacts.induced_fractures  # dip_deg: [82.0, 89.5]
place("induced_fracture", induced.dip_deg, 1.0)  # full visibility
```

Near-vertical and non-fading is a real geometric cue, so induced is separable
despite being rarer at 0.1. That resolves an asymmetry the priors alone get
backwards.

**But only partly, and this is why the ceiling must be measured rather than
derived.** `induced_fracture` is *also* in `features.class_weights`, so some
induced features are placed through the ordinary path at `features.dip_deg` of
0-85 degrees and full label-blind drawing - and those are as unidentifiable as
the bedding ones. The achievable accuracy therefore depends on the mix of the
two paths, which depends on `features.count` against
`artefacts.induced_fractures.count`. A single number cannot be reasoned out
from the weights; it has to come from the generator.

### Why it matters beyond one class

It bounds **every type accuracy this project will ever report on synthetic**.
`07-fit-and-accuracy` records 0.694 and `07-model-synthetic` 0.760, both
quoted as model performance with no ceiling beside them. If a material share
of drawn features is unidentifiable, part of that gap is the generator and not
the network, and no amount of training closes it.

### It should run before GE-0034, not after

GE-0034 re-records a real-data type accuracy and has just gained a criterion to
quote the threshold beside it (GE-0035). Re-recording a type number against an
unmeasured ceiling invites exactly the comparison error this program has spent
its time removing: a number that looks like model quality and is partly a
config file.

### The fix is half-written in the config already

`configs/synth.yaml` has `background.bed_thickness_m: [0.05, 0.4]` and
`background.bed_contrast: [0.05, 0.35]`, used for the layered background -
drawn as level changes that write the image and never write `class_mask`, so
they are unlabelled texture. Real bed boundaries are thick and low-contrast;
the generator already knows that for its background and then draws *labelled*
bed boundaries with fracture thickness and fracture contrast. Giving the
`bed_boundary` label those bed-like ranges would make the class identifiable
without touching any physics.

The alternative is defensible too: neither FORGE well holds a single bedding
pick, so a class that costs capacity and appears in no test set may not be
worth drawing. That is a decision to record, not to leave implicit.
