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

### Met here
- [x] The achievable type accuracy on the committed generator **measured**,
      not assumed: the share of drawn features whose class cannot be
      identified from pixels, taken from the generator rather than reasoned
      about
- [x] A row or note in `docs/results.md` carrying the measured ceiling, so any
      future type number can be read against it

### Moved to GE-0036, not met here (transferred by GE-0045)
Verbatim, so this is a change of owner and not of wording. ADR 0003 decision 6
voids every synthetic row on a generator change, and GE-0036 has to regenerate
those rows anyway for the texture fit; meeting these criteria here would
regenerate them twice. GE-0036 now lists them and depends on this ticket.
- [ ] `bed_boundary` given its own thickness and contrast ranges - the
      bed-like ones already in `configs/synth.yaml` under `background` - or
      removed from `features.class_weights` with the reason recorded
- [ ] Type accuracy on held-out synthetic re-measured per class, so the change
      is shown to have fixed the class it targets rather than the average
- [ ] The cost to the other three classes reported
- [ ] `libs/contract` keeps all four classes either way; this is about what the
      *generator draws*, not about the contract (a change there needs an ADR)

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


## Measured: the ceiling is 0.771

`dipnet.synth.identifiability.ceiling` integrates the generator's own densities
over the only two observables that carry any information about a label - the
polarity, and the dip - and returns the accuracy a classifier with perfect
knowledge of the generator would reach. Recorded as `10-type-identifiability`.

| class | share of drawn features | best achievable recall |
|---|---|---|
| `bed_boundary` | 0.130 | **0.000** |
| `conductive_fracture` | 0.433 | 0.965 |
| `induced_fracture` | 0.220 | 0.620 |
| `resistive_fracture` | 0.217 | 1.000 |

**So 22.9% of every synthetic type accuracy this project reports is the
generator, not the network.** `bed_boundary` is exactly as unlearnable as
predicted - zero recall, not merely low - and `induced_fracture` comes out
partial rather than complete, because only the copies placed through its
artefact path at 82-89.5 degrees are separable while those drawn through
`features.class_weights` are absorbed into `conductive_fracture` like the
bedding ones.

That last part is why the ceiling had to be computed rather than reasoned out.
A first estimate of "1 minus the bedding weight", about 0.85, is eight points
too generous: it misses that induced is drawn through *both* paths.

### What it does to the two published numbers

| row | reported | share of the ceiling |
|---|---|---|
| `07-fit-and-accuracy` | 0.694 | 90% |
| `07-model-synthetic` | 0.760 | **99%** |

The pick-level 0.760 is within one per cent of everything the generator allows.
What read as mediocre type performance is a network at the ceiling, and the
shortfall to 1.0 is almost entirely a labelling defect. Neither row should be
quoted again without this number beside it - which is why **GE-0034 now waits
on this ticket**, since it is about to re-record a type accuracy on real data.

### Why the generator is not changed here

ADR 0003 decision 6: a change to `configs/synth.yaml` voids every synthetic row
until the baseline is re-run on the new generator. `01-hough-synthetic`,
`07-fit-and-accuracy` and `07-model-synthetic` would all need regenerating, and
GE-0036 is the ticket that already has to do exactly that for the texture work.
Doing it here would mean regenerating them twice.

So the remaining criteria - giving `bed_boundary` the bed-like thickness and
contrast ranges that already exist under `background`, or dropping it, and
re-measuring - **should land with GE-0036**, which can re-run the ceiling for
free. The measurement is the part GE-0034 was blocked on and it is done.

### The fix, for whoever takes it

`configs/synth.yaml` already carries `background.bed_thickness_m: [0.05, 0.4]`
and `background.bed_contrast: [0.05, 0.35]`, used for the layered background -
drawn as level changes that write the image and never `class_mask`, so they are
unlabelled texture. Real bed boundaries are thick and low-contrast; the
generator knows that for its background and then draws *labelled* bed
boundaries with fracture thickness and fracture contrast. Giving the
`bed_boundary` label those ranges makes the class identifiable without touching
any physics, and re-running experiment 10 says by how much.

### Closed here, by GE-0045

Closed on the measurement, which is what GE-0034 was blocked on and is done and
recorded. The four generator criteria went to GE-0036 verbatim, which now
depends on this ticket and will re-run experiment 10 on the generator it
produces. Nothing was reworded and nothing was dropped.

The reason this needed a decision at all: the ticket sat in `doing/` with four
criteria its own notes deferred to a ticket in `backlog/`, so the `/work-ticket`
loop - whose rule is that a ticket in `doing/` must be resumed before a new one
is picked - would have taken it up and been unable to finish it on every
iteration. Splitting it is what gave the loop a ready set again.
