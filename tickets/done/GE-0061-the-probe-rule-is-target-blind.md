---
id: GE-0061
title: The probe's go/no-go rule is target-blind where its own gap statistic is not
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0060]
branch: ge-0061-the-probe-rule-is-target-blind
---
## Goal
`decide()` counts a density *fall* as good over the whole swept grid, without
asking which side of the target it fell to - so a mask that collapses to 0.00%
of live pixels scores as maximally good. Its own `closed_share` already refuses
to score exactly those thresholds. Settle the rule before it gates another
retrain.

## Acceptance criteria
- [x] The directional condition in `decide()` is target-aware, or its
      target-blindness is argued for in writing as the right choice
- [x] Whatever rule lands is applied to **both** recorded comparisons
      (`12-generator-probe` and `12-emission-probe`) and both rows re-recorded
      from their saved measurements, so neither is privileged by being the one
      the rule was written against
- [x] The old rule's verdicts kept in the rows, so the change is auditable
      rather than silent
- [x] A test over a synthetic curve that sits entirely **below** target, which
      the current rule calls a go and should not
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Opened by GE-0060 and deliberately not fixed inside it.** Changing a decision
rule in the same ticket whose result it just decided against is how a rule gets
fitted to the data it was supposed to judge. GE-0060 records the no-go the rule
returns, records that the same numbers read against the target disagree, and
leaves the rule alone. This ticket changes it, and must re-decide **both**
comparisons so the fix cannot be tuned to flip one of them.

### The defect, precisely

`Verdict.closed_share` returns `None` when `before - target <= 0`, and its
docstring says why: the before-model "is already at or below the density it was
trained to produce, which happens at every tight threshold on this grid", and
returning 0.0 there "was wrong in a way that mattered". So the gap statistic is
target-aware and was deliberately made so.

`decide()` is not. Its `downward` set is `point.difference > 0` - density fell -
counted over **all** points, and the go condition is
`len(downward) >= SEPARATED_SHARE * len(points)`. At a threshold where the
before-model already marks 0.00% of live pixels against a 3.79% target, a
further fall is strictly worse and still counts toward a go. The two halves of
the same rule disagree about the same thresholds.

### What it did to GE-0060's verdict

Measured, from `docs/data/ge0058-probe.json` (target 3.79%):

| threshold | before | after | \|before-target\| | \|after-target\| | closer |
|---|---|---|---|---|---|
| 0.5 | 45.81% | 43.67% | 42.02 | 39.88 | after |
| 0.8 | 17.91% | 20.44% | 14.11 | 16.64 | before |
| 0.93 | 5.64% | 9.40% | 1.84 | 5.60 | before |
| 0.97 | 2.07% | 5.20% | 1.72 | 1.40 | after |
| 0.99 | 0.55% | 2.56% | 3.25 | 1.23 | after |
| 0.995 | 0.24% | 1.65% | 3.55 | 2.15 | after |
| 0.998 | 0.09% | 0.91% | 3.71 | 2.89 | after |
| 0.999 | 0.05% | 0.57% | 3.75 | 3.22 | after |
| 0.9995 | 0.02% | 0.36% | 3.77 | 3.44 | after |
| 0.9999 | 0.01% | 0.12% | 3.79 | 3.67 | after |
| 0.99995 | 0.00% | 0.07% | 3.79 | 3.72 | after |

The rule returns **no-go**: 9 of 11 thresholds separated, all of them "upward".
Read as distance to the target the rule itself defines, the `after` arm is
**closer at 9 of 11** - the same nine, with the sign reversed. Eight of those
are thresholds `closed_share` declines to score at all.

Note `0.9995` in particular: it is the value `configs/predict.yaml` serves on
real rock. The before arm marks **0.02%** of live pixels there. That is not
selectivity, it is a dead mask, and the current rule prefers it to the after
arm's 0.36%.

### What this does not establish

That GE-0058 helped the network. A target-distance reading is a *different*
rule and picking it now, after seeing which way it falls, is exactly the move
this ticket exists to avoid. Both readings are recorded; which one is right is
an argument to be had on its own merits, over both comparisons, before either
gates GE-0034 or GE-0049.

It is also worth checking whether a density target is the right yardstick this
far out on the threshold grid at all. At 0.99995 both arms are within 0.1% of
zero and the fitter returns no features from either, so "closer to 3.79%" may
be measuring nothing useful there either.

---

## What changed

`Point.improvement(target)` - `|before - target| - |after - target|` - replaced
`Point.difference` as the thing the rule reads. `Verdict.downward`/`upward`
became `improved`/`worsened`. `closed_share` was widened from
`difference / (before - target)` when `before > target` to
`improvement / |before - target|` whenever `before != target`.

**The widening changes nothing in the regime the old formula was written for.**
Where both models sit above the target, the distance closed *is*
`before - after`, so the two agree to the last decimal; a test pins that over
four after-densities. What it stops doing is returning `None` for 8 of the 11
real thresholds - including the 0.9995 `configs/predict.yaml` serves - which is
how a median taken over two thresholds came to decide a retrain.

`Verdict.thinner` is kept, and only so the write-up can say what the old rule
would have read. It is documented as never deciding anything.

## Both comparisons re-decided

| row | under the old rule | under this one |
|---|---|---|
| `12-generator-probe` (GE-0036) | no-go, 3/11 apart, 3 "upward" | **no-go**, 3/11 apart, 0 toward target, median 1% closed |
| `12-emission-probe` (GE-0058) | no-go, 9/11 apart, 9 "upward" | **inconclusive**, 9/11 apart, 8 toward target, median 9% closed |

**GE-0036's verdict does not move**, which is the check that this is a rule fix
and not an amnesty. Its three separated thresholds are away from the target on
both readings.

**GE-0058 softens from no-go to inconclusive and still declines the retrain.**
Both outcomes do - `Verdict`'s own docstring says the difference is what they
say about the generator, not what happens next. The median distance closed is
**9%** against the **25%** bar that was set before any of this ran, so the
practical answer is unchanged and only the characterisation moves: from "moved
the wrong way at 9 thresholds" to "moved toward the target at 8 of 9, by too
little to buy the GPU".

That it did **not** flip to a go is the useful part. The rule was changed after
seeing a result it had decided against, which is the thing the sequencing in
GE-0060 was meant to guard; the guard holds because the new rule still declines
the same retrain.

Each row now carries an audit paragraph naming what the superseded rule read.
For `12-emission-probe` that reads **0 thinner, 8 nearer the target** - the
clearest statement of the defect available: the old rule saw nothing in "the
right direction" where the new one sees eight.

## Three tests that pin the defect itself

- a curve entirely **below** target that thins at every threshold: the old
  directional test saw a clean sweep in the right direction, and it is a no-go
- a single point below target thinning further: `difference > 0` and
  `improvement < 0` at once, which is the contradiction in one assertion
- the agreement test above, so the fix cannot drift into the regime it was not
  about

Two existing tests had to be rewritten rather than adjusted, because they
asserted the old semantics directly: one that 8 of 11 thresholds were
inapplicable, and one that a wrong-way curve quotes its worst threshold - that
second curve is now **inconclusive**, since 9 of its 10 thresholds move *up
toward* the target from below, which the old rule could not distinguish from
moving away.

## Notes / handoff

**GE-0034 is no longer gated on this.** It was waiting for the rule to be
settled; it now is. The standing recommendation from GE-0060 is unchanged in
substance: the sim-to-real gap survives the emission fix, nothing has earned a
24,000-step retrain on probe evidence, and GE-0034's own value is in the
confidence column rather than the F1.

**One question this leaves open, and it is in the ticket above.** Whether a
density target is the right yardstick at the far end of the grid at all: at
0.99995 both arms are within 0.1% of zero, the fitter returns no features from
either, and "nearer 3.79%" may be measuring nothing there. The new rule counts
those thresholds rather than skipping them, which is an improvement over
skipping 8 of 11 but is not obviously the last word. A weighting by how much
the fitter actually does at each threshold would be the next refinement, and it
needs its own ticket and its own argument.
