---
id: GE-0058
title: The generator must emit resistivity, not the signed contrast field
module: dipnet
owner: ml-engineer
priority: high
depends_on: []
branch: ge-0058-generator-emits-resistivity
---
## Goal
`dipnet.synth.generator.generate` puts its signed contrast field straight into
`FmiImage.image`, which is documented as resistivity and is log-scaled by
`dipnet.model.data.normalise`. Most of every synthetic strip is therefore
clipped to the log floor and reaches the network as a single constant. Emit a
positive quantity, and re-measure what that moves.

## Acceptance criteria
- [ ] `generate` emits positive values into `FmiImage.image`, so
      `normalise`'s `log10(clip(values, 1e-3, None))` clips nothing on a
      default strip, and the network sees the contrast the generator drew
- [ ] A test asserting the clipped share is zero on a default strip, and that
      it stays zero across the artefact switches and a range of seeds - this is
      a contract between two modules and must not be able to regress silently
- [ ] The headroom to the log floor stated as a measured margin, not assumed:
      the most negative field value a default config reaches, against the floor
- [ ] `configs/nightly.yaml`'s `nightly-hough-synthetic` floors re-measured and
      re-recorded in the dated block style GE-0029 and GE-0036 used, naming the
      generator fingerprint. **They will go stale the moment this lands** and
      `fixture-eval` is a required check (see the notes)
- [ ] `experiments/09_domain_gap.py` re-run: the ranked sim-to-real table is
      re-measured on correctly scaled strips, because every target in it was
      measured through the clipping
- [ ] The `11-generator-fit` row marked as measured through the defect, or
      re-fitted - whichever the re-measured gap says is honest
- [ ] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Found while chasing GE-0049's `gradient p50` gap**, which is why that ticket
is parked rather than finished: it was fitting a texture spectrum on strips
that were two-thirds flat.

### The defect

`dipnet.io.dlis.FmiImage.image` is documented as *"`(depth, azimuth)`
resistivity. No-data samples are `NaN`"*, and `generator`'s module docstring
promises "the output shares `FmiImage` with the real-data reader, so anything
that consumes a real strip consumes a synthetic one unchanged". `generate`
breaks both: `_layered_background` builds bed levels in [-1, 1] and features,
breakouts and button noise are added as signed contrast on top, so the array is
centred near **zero**.

`dipnet.model.data.normalise` - the one path both real and synthetic strips
take into the network - is `log10(clip(values, 1e-3, None))`. Every
non-positive pixel therefore pins to exactly `log10(1e-3)`.

Measured over eight default strips against six real 16A blocks from the
reserved fine-tune interval:

| | share of live pixels at or below the log floor |
|---|---|
| synthetic, mean of 8 seeds | **64.8%** |
| synthetic, per strip | 18.8% to **99.1%** |
| real 16A, 6 blocks | **0.000%** |

Real values sit in [1, 255] with a median around 110-180, so `log10` is the
right transform for them and spans about 2.4 decades. On seed 1, 99.1% of the
strip reaches the network as one number.

### Why this is the generator's bug and not the normaliser's

The contract names the units. Real FMI resistivity is positive and spans
decades, which is what the log is for and why FMI is conventionally displayed
log-scaled. The generator is the side that departed from the shared type.

### What it plausibly explains, and what must be re-measured rather than assumed

A network trained on strips whose background is largely a flat constant has
never had to separate a feature from *textured* rock - so it fires on texture,
which is what GE-0031 measured as a mask about three times too dense on real
granite (11.6% of live pixels against the generator's 4%). It is also a clean
mechanism for GE-0036's negative result: no amount of texture fitting survives
a clip, and the search's only lever was coarse amplitude.

**That is a hypothesis with a mechanism, not a result.** This ticket fixes the
defect and re-measures; it must not claim the gap is closed, and the write-up
should say plainly if it is not. Pretraining (GE-0020) and the noise model
(GE-0049) stay on the table.

### The landmine, and it is the required gate

`configs/nightly.yaml`'s `nightly-hough-synthetic` block floors synthetic F1,
recall and three orientation shares. Those are synthetic numbers, so ADR 0003
decision 6 voids them on any generator change - and this is one. GE-0036 learnt
this the hard way: the bounds "went stale the moment `configs/synth.yaml` moved,
and nothing noticed until CI failed two commits later". `fixture-eval` is a
**required** status check, so re-measuring those floors is part of this ticket,
not a follow-up.

A floor never comes down to make a night pass (`configs/nightly.yaml` is
emphatic). If a re-measured floor is genuinely lower because the generator
changed, that is a dated recorded decision naming the fingerprint, in the style
GE-0029 and GE-0036 used - not a quiet edit.

Note the fixtures themselves are safe: all five in
`modules/dipnet/tests/fixtures/` are crops of **real** data, so the
`nightly-hough-fixture` floors are untouched by a generator change.

**Not in scope, and left to GE-0049:** coupling the nightly floors to
`dipnet.model.train.synth_fingerprint` so a stale floor fails mechanically
rather than by memory. GE-0049 carries it and this ticket should not grow it.

**Also noticed, not fixed here:** real values are quantised integers in
[1, 255] and synthetic values are continuous. That is a realism difference of a
different order and belongs in whatever ticket owns the gap after this one.

---

## What the fix was, and what it moved

**One line of generator, plus the reasoning around it.** `generate` now emits
`10 ** (field + 2.0)` instead of the field. Exponentiating is the inverse of
`normalise`'s `log10`, so the network finally sees the contrast the generator
actually drew. Adding texture, breakouts and button noise in field space
*before* that is also the physically right order: those are multiplicative on
resistivity, which is additive in a log.

**The offset takes no knob, deliberately**, and the code says so. `normalise`
standardises each strip by its own live pixels, so any `a * 10**(k * field)`
reaches the network identically - `a` and `k` cancel. Two things it does buy:
headroom above the `1e-3` clip, measured at **1.40 decades** worst case over 12
seeds, and synthetic values on the same order as a real deliverable (median
around 10**2, against real 16A's 110-180), so anything reading raw values -
the viewer, `synth_gallery` - is not looking at a different scale.

Clipped share after the fix: **0.0000%**, over 12 seeds, with artefacts on and
all artefacts off. A test pins it.

### Only one test failed, and it was the right one

`test_resistive_features_are_bright_and_conductive_ones_dark` asserted
`mean_on_feature("conductive_fracture") < 0.0`, which was true in contrast
space. Its *intent* is right and was kept: it now compares the on-feature mean
against the off-feature mean, which is both the real claim and independent of
the decade offset. 818 other tests passed unchanged.

### What it moved, on the generator nobody touched

The committed generator, unchanged, re-measured through `dipnet.eval.domain`:

| statistic | real 16A | was (clipped) | now |
|---|---|---|---|
| gradient p50 | 0.090 | 0.021 | **0.198** |
| gradient p90 | 0.565 | 0.339 | **0.499** |
| contrast 8px | 0.448 | 0.276 | **0.478** |
| run length | 1.898 | 2.521 | **1.135** |
| spectrum slope | -1.573 | -1.343 | **-2.002** |

`gradient p50` went from **3.3x too small to 2.2x too large**, which is the
clearest single piece of evidence that GE-0036's `fractal_amplitude` x6.4 was
compensating for this defect rather than measuring rock. `contrast 8px` -
GE-0048's largest ranked target at +2.77 - lands at 0.478 against real's 0.448
with no fitting at all.

**So `11-generator-fit`'s fitted values are suspect and the row is marked, not
silently kept.** Those four knobs were chosen to match statistics measured
through 65% clipping. Re-fitting them is a generator change and needs the probe
gate, which belongs to GE-0049; this ticket marks the row and does not re-fit.

### The nightly floors: all three down, two removed

`fixture-eval` is a required check and this change breached all five synthetic
floors, exactly as predicted. Re-measured on 2026-11-28 with the dated block
in `configs/nightly.yaml`:

- `min_f1` 0.60 -> **0.55** (measured 0.595)
- `min_recall` 0.85 -> **0.74** (measured 0.786)
- `min_orientation_within_20deg` 0.32 -> **0.09** (measured 0.121, four picks)
- `min_orientation_within_5deg` **removed**: measures 0.000, and this file's own
  rule says a floor at zero cannot fail and would only look like protection
- `min_orientation_within_10deg` **removed**: measures 0.030, which is **one
  matched pick of 33**; the file already rejects single-pick bounds as flaky

**The fixture run is the control and it is untouched** - real FMI, no generator
near it, all three floors still pass. That is what separates this from lowering
a gate to make it pass.

The honest reading of the drop is *not* "the generator got better". It is that
synthetic stopped being anomalously easy: the baseline's synthetic F1 is now
0.595 against its real F1 of 0.556, where it was 0.713 against the same 0.556.
A classical detector now finds synthetic granite about as hard as real granite.
Whether a trained network does better on real 16A is a different question and
this ticket does not answer it.

## Two further defects found and deliberately not fixed here

**1. `contrast 16px` is `nan` at the *training* strip width, though the
published row is sound.** `contrast_at` returns `nan` unless a fully-live
`window x window` box exists, and at `configs/synth.yaml`'s committed
`azimuth_samples: 180` the generator's fully-live column runs are **12-13**
columns, so a 16-wide box never exists - `nan` for six seeds, and pre-existing
on `main` rather than caused by this ticket.

**I first wrote this up as a wrong published number and that was incorrect.**
`experiments/09_domain_gap.py:331` replaces `azimuth_samples` with
`REAL_AZIMUTH_COLUMNS` so synthetic is measured at the real image's 360
columns, where the runs are wide enough and the statistic computes. The row in
`docs/results.md` (real 0.596, synthetic 0.637) is measured that way and is
legitimate, and GE-0048's +2.27 ranking of it stands.

What is left is a smaller, real trap: any measurement of domain statistics
taken at the *training* strip width silently loses this statistic to `nan`
instead of being told it is unavailable. Worth a ticket on `contrast_at`'s
contract, not on the row.

**And a question this raised that nobody has answered:** the network trains on
180 azimuth columns (2 degrees each) and is applied to a real image with 360
(1 degree each). Whether anything resamples between them, and what it costs if
not, is not addressed anywhere I could find and is not in this ticket's scope.

**2. Synthetic dynamic range is far wider than real.** Post-fix, synthetic
log-resistivity spans about 5 decades against real's 2.4, and real values are
quantised integers in [1, 255] where synthetic is continuous. Neither reaches
the network - `normalise` standardises - but both are realism differences of
the same family as the texture gap, and the second one is a plausible target in
its own right.

## Notes / handoff

The hypothesis this ticket was opened on - that the clipping is a mechanism for
GE-0031's three-times-too-dense mask on real rock - is **still only a
hypothesis**. It has a mechanism and now a measured cause, but no retrain has
been run against it. GE-0034 is the ticket that would show it, and it should be
run on this generator rather than the clipped one. GE-0020 (pretraining) and
GE-0049 (noise model) stay on the table; nothing here closes the sim-to-real
gap, and the write-ups must not say it does.
