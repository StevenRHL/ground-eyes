---
id: GE-0060
title: Probe whether GE-0058's emission fix changes the network on real granite
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0058, GE-0059]
branch: ge-0060-probe-the-resistivity-fix
---
## Goal
GE-0058 fixed a defect that left 64.8% of every synthetic strip a single
constant, and claimed nothing about whether it helps a trained network. Answer
that for 17 minutes of GPU rather than GE-0034's 4.5 hours, on the rule GE-0036
wrote down: mask density on real 16A across experiment 8's grid.

## Acceptance criteria
- [x] `experiments/12_generator_probe.py` can express a comparison other than
      the one it was written for, the hardcoded pair **removed** rather than
      added beside
- [x] An arm whose generator no longer exists in the code can declare its
      stored fingerprint instead of recomputing one, and the staleness
      assertion still refuses any other checkpoint
- [x] Such a comparison refuses to **train**, because training its `before` arm
      would compare the current generator with itself and report the
      difference as a result
- [x] Each comparison writes its own row and its own measurement file, so one
      cannot overwrite the other's evidence
- [x] The probe run, recorded, read on GE-0036's own rule: a go only if the
      curves separate downward over most of the grid
- [x] The row says plainly which way it came out, including if it is a no-go or
      inconclusive - a negative result here is a result about the sim-to-real
      programme
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Why this is cheap and why it is now.** The `before` arm already exists:
`models/ge0049-probe-before.pt`, 1,500 steps at seed 0, trained during GE-0049
on the committed generator *before* GE-0058 fixed its emission - that is, on
the clipped one. It was trained before that code was deleted, which is the only
reason this comparison is possible at all. It is gitignored and exists on this
laptop only; if it is lost, the arm must be retrained from a checkout of `main`
at or before `f65bb93`.

**The attribution is exact here, better than GE-0036's.** That probe had to
check that two different generators drew the same class masks. Here both arms
carry the *same* `configs/synth.yaml`: GE-0058 changed what a pixel is worth,
not where features are, so `own_density` is identical by construction and a
density difference on real rock is attributable to the emission alone. A test
asserts the two arms share a generator config.

**GE-0059 made the probe refuse this checkpoint, correctly.** `read_member`
compares a checkpoint's stored fingerprint against the one recomputed from its
member's config, and after GE-0059 the clipped generator's `f3da5caa1ca82a98`
is a string no current generator produces - because the digest now covers the
generator's code, and that code is gone. So the arm *declares* its fingerprint
(`Member.declared_fingerprint`) rather than deriving it. The assertion is not
weakened: it still refuses any checkpoint that is not the one named.

**What the hardcoded pair cost, since this is the second time.** `members()`
returned GE-0036's two arms with fixed checkpoint names, so it could express
exactly one comparison. GE-0049 already needed a different one and worked
around it; GE-0058 needed a third. It is now a registry keyed by name
(`COMPARISONS`), with each comparison owning its run name and measurement file.

**Read the result honestly, in either direction.** GE-0036's probe came back
**no-go** and that was its most valuable output - it saved 3.5 hours and caught
a regression. This one may do the same. The hypothesis is that a network
trained against a largely flat background never had to separate a feature from
*textured* rock, which is a mechanism for GE-0031's mask being about three
times too dense on real granite. A mechanism is not a measurement.

And whatever this returns, it does not settle GE-0034: 1,500 steps produces no
absolute number, only a direction.

---

## The verdict: no-go

Recorded as `12-emission-probe` in `docs/results.md`. On the rule GE-0036 wrote
down before its own run, the emission fix does **not** make the network more
selective on real granite: 9 of 11 swept thresholds separate, and all 9 are
*upward* - the fixed-generator arm marks **more** of real 16A, not less. Over
the 3 thresholds where the gap statistic applies, the median share of the gap
closed is **-18%**: it moved away.

So the hypothesis GE-0058 wrote down - that the clipping was the mechanism
behind GE-0031's mask being about three times too dense on real granite - **is
not supported by this measurement.** Stated plainly, because it was a plausible
mechanism with a measured cause, and plausibility is not evidence.

**GE-0058 was still right, and its justification never rested on this.** It
fixed a violation of `FmiImage`'s documented contract that left 64.8% of every
training strip a single constant. That is a defect whether or not fixing it
improves a model, and this probe does not reopen it.

### What the fix demonstrably did do

The strips became learnable. Both arms, 1,500 steps, seed 0, the same
`configs/train.yaml`, each scored on its **own** generator's held-out strips -
read off the checkpoints, now carried in the row:

| arm | held-out pixel F1 | precision | recall | type accuracy |
|---|---|---|---|---|
| clipped emission | **0.433** | 0.507 | 0.378 | 0.744 |
| resistivity emission | **0.820** | 0.877 | 0.769 | 0.828 |

Nearly double, which is about what one would expect once two-thirds of every
strip stops being a constant. An independent check that the `before` arm is
what it claims: GE-0036 recorded the committed generator's 1,500-step held-out
F1 as **0.433**, and this arm reads 0.433. That matters because its fingerprint
can no longer be recomputed, so the number is the only remaining way to confirm
its identity.

What it did not do is turn that into real-data selectivity. This is the same
shape of disappointment GE-0036 found: more faithful by synthetic measures, no
better on real rock.

## A defect in the rule that decided this - GE-0061

Found while reading the verdict, and **deliberately not fixed here**, because
changing a decision rule in the ticket whose result it just decided against is
how a rule gets fitted to its data.

`Verdict.closed_share` is target-aware: it returns `None` when the before-model
is already at or below the density it was trained to produce, and its docstring
says that happens "at every tight threshold on this grid". `decide()` is not.
Its `downward` set is simply `difference > 0` - density fell - counted over all
11 points, so a mask collapsing toward **0.00% of live pixels** against a 3.79%
target counts toward a go. The two halves of one rule disagree about the same
thresholds.

Read as distance to the target the rule itself defines, the `after` arm is
closer at **9 of 11** thresholds - the same nine, sign reversed. At `0.9995`,
the value `configs/predict.yaml` actually serves on real rock, the before arm
marks **0.02%** of live pixels: not selectivity, a dead mask, which the current
rule prefers to the after arm's 0.36%.

**This does not overturn the no-go.** A target-distance reading is a different
rule, and adopting it after seeing which way it falls is the move being
avoided. Both readings are in GE-0061 with the full table; the rule has to be
settled on its merits, over **both** comparisons, before it gates GE-0034 or
GE-0049.

## Notes / handoff

**For GE-0034.** Do not treat this no-go as a reason to skip the retrain, and
do not treat the learnability doubling as a reason to expect a good one. What
this measures is 1,500 steps and a direction. The honest position is that the
sim-to-real gap survives the emission fix, and GE-0034 on the fixed generator
is the first run that could produce an absolute number worth recording - but it
should wait on GE-0061, since its own go/no-go would be read by the same rule.

**The `before` arm is still irreplaceable.** `models/ge0049-probe-before.pt`
was trained on code this repository has deleted, is gitignored, and exists on
this laptop only. It is now cited in a recorded row. If it is lost, that row
cannot be reproduced at all - only retrained from a checkout of `main` at or
before `f65bb93`, which would also need the old fingerprint scheme to score.

**One correction made in this branch.** GE-0059's handoff recorded the
committed generator's new digest as `af8fd742ab6369cf`. That was measured from
an intermediate implementation and never re-measured after `source_digest` was
rewritten; the real value is `4df458f9f4230968`, which is what the row carries.
The ticket now says so.
