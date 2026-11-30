---
id: GE-0062
title: Re-fit the generator's texture knobs on correctly scaled strips
module: dipnet
owner: ml-engineer
priority: low
depends_on: [GE-0058, GE-0061]
branch: ge-0062-refit-the-generator
---
## Goal
`configs/synth.yaml`'s four fitted texture values were chosen to match
statistics measured through a clip that pinned 64.8% of every synthetic strip
to one constant. With the clip gone they overshoot: `gradient p50` now sits at
**-1.93** of the within-real spread, having been **+1.28**. Re-fit them against
the same statistics, measured properly this time.

## Acceptance criteria
- [ ] `experiments/11_calibrate_generator.py` re-run against the same
      population ADR 0003 decision 3 allows - 16A's reserved 1800-1900 m
      fine-tune block and the whole of well 58-32, never a 16A test depth
- [ ] Every fitted value reported with the split-half stability ADR 0003
      decision 4 requires, and `11-generator-fit` **replaced** rather than
      marked
- [ ] `background.fractal_amplitude` in particular reported against its
      current **1.6**, which is a x6.4 correction made to beat the clip and is
      the prime suspect for the overshoot
- [ ] The re-fitted generator probed through
      `experiments/12_generator_probe.py` before any retrain, as a third
      comparison, on the rule as GE-0061 left it
- [ ] `configs/nightly.yaml`'s synthetic floors re-measured, and - now that
      GE-0059 made `synth_fingerprint` cover the generator's code as well as
      its config - **coupled** to that fingerprint so the gate fails when the
      floors are stale instead of relying on someone remembering
- [ ] `09-domain-gap` re-run, so the ranked table describes the generator that
      is committed
- [ ] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Opened by GE-0049's closure, and it is the small half of what that ticket
was.** GE-0049 argued the noise *model* had to be replaced. GE-0058 showed the
model was never the binding constraint - with the emission fixed and the model
untouched, the octave sum overshoots real granite's median depth gradient by
more than a factor of two and closes GE-0048's two largest ranked targets with
no fitting. What is left is that the knobs are still carrying the compensation
they were fitted to apply.

**Expect the amplitude to come down a long way, and do not assume where to.**
The x6.4 was the search's only route to fine-scale contrast when the clip was
suppressing it. How much of it is still wanted is a measurement, not an
inference - reverting it to GE-0015's by-eye 0.25 would be as unmeasured as
choosing it by eye was, which is GE-0049's own warning and still applies.

**The fit has a trap worth knowing before it is run.** The search is offered
`artefacts.button_noise.sigma` and refused it twice under the clip, moving it
*down* to 0.02. That refusal was measured on clipped strips, so it carries no
weight now and the knob should be back in play.

**Two statistics to watch that were not the story before.** `run length` at
**+1.75** and `gradient p99` at **+1.10** are now the second and third largest
gaps, where previously `contrast 8px` and `contrast 16px` dominated. Both are
attributed partly to `features.*` rather than to the background, so this may
turn out not to be a background-only fit.

**And one that may be unfittable for a different reason.** `spectrum slope` is
at **+0.90** (real -1.573, synthetic -2.008) - the synthetic spectrum is now
*steeper* than real. GE-0049's branch measured that real granite is not a
single power law at all: it breaks from **-1.374** in-band (wavelength 4-128 px,
what `configs/domain.yaml` fits) to **-0.793** above it. A single-exponent
background cannot match both halves, so a residual here may be structural
rather than a knob. Record it as such if the fit cannot close it, and do not
re-open a noise-model replacement on that basis alone without a probe.

**Deprioritised on 2026-11-30 (priority high to low):** generator realism is no longer the main lever: GE-0074 and GE-0075 showed real labels move 16B F1 from 0.426 to 0.563, more than any generator change has moved a real number.
