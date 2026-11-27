---
id: GE-0049
title: Replace the generator's noise model with correlated fine-scale texture
module: dipnet
owner: architect
priority: high
depends_on: [GE-0036]
branch: ge-0049-correlated-noise-model
---
## Goal
Write the ADR that GE-0036's negative result asks for, and carry the criteria
GE-0036 could not meet because of it. The generator's background is a sum of
bilinearly upsampled octaves plus white per-button noise; GE-0036 measured that
this model cannot match real granite's pixel-scale structure, and that fitting
it harder makes the network *worse* on real rock.

## Acceptance criteria
- [ ] An ADR in `docs/adr` for the noise model, which is a change to how the
      generator makes texture and therefore not a knob: what replaces
      bilinearly upsampled octaves, and what `gradient p50` is expected to do
- [ ] The replacement probed through `experiments/12_generator_probe.py`
      **before** any retrain, on the rule GE-0036 established: two matched
      1,500-step runs, mask density across experiment 8's grid, a go only if
      the curves separate downward over most of the grid
- [ ] `gradient p50` reported against its +1.34, with the same split-half
      stability every fitted value in `configs/synth.yaml` carries (ADR 0003
      decision 4)
- [ ] Moved here from GE-0036, which could not meet them once its probe came
      back no-go. They are not abandoned - they need a generator worth
      retraining on:
  - [ ] Retrained at the committed recipe, seed 0, 24,000 steps, with held-out
        synthetic pixel F1, pick F1 and orientation all reported, so a realism
        gain bought with a synthetic loss is visible instead of hidden
  - [ ] Real 16A re-scored through `experiments/05_first_real_eval.py`:
        precision, recall and F1 at the headline tolerance, **the per-block
        masked-pixel fraction**, and whether the fitter still saturates its
        40-feature ceiling
  - [ ] Each artefact group switched off in turn and scored on real 16A, so the
        row says which parts of realism close the gap rather than assuming all
        of them help - short-trained and labelled as such
  - [ ] Type accuracy on held-out synthetic re-measured per class against the
        0.884 ceiling, and the cost to the other three classes reported
  - [ ] The ablation read by `geo-advisor` for geological sense
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
**Opened by GE-0036's negative result, which is the evidence for it.**
`12-generator-probe` trained two 1,500-step runs differing in nothing but the
generator and found the *fitted* one marks **more** of real 16A at all eleven
swept thresholds - 45.81% of live pixels against 15.01% at threshold 0.5,
where both generators' own class masks sit at 3.79%. Matching the marginal
texture statistics made the network less selective on real granite.

**Why that points here and not at more fitting.** The fit closed 7 of 8
statistics and could not move `gradient p50`, which stayed at +1.34 of the
within-real spread: real granite 0.090 against the generator's 0.018. The
search was offered `button_noise.sigma` up to 0.18, where the median does
arrive, and refused it twice - at that sigma gradient p90 overshoots threefold
and the depth spectrum flattens to -0.618 against real's -1.573. So white
speckle is *measured*, twice, not to be a substitute for correlated fine-scale
texture.

That is the whole problem. A sum of bilinearly upsampled octaves has no
correlated detail at the pixel scale, so the only way the search could raise
fine-scale contrast was to raise **coarse** amplitude -
`background.fractal_amplitude` 0.25 to 1.6, x6.4 - and a network trained on
backgrounds carrying six times the variance fires on textured rock. A
convolutional first layer sees pixel scale; the statistic was matched and what
it stands for was not.

**What to keep from GE-0036.** The probe is cheap and it worked: 17 minutes of
training decided 3.5 hours of GPU and caught a regression that retrain-then-
ablate would have found only after spending all of it. Probe this change the
same way before trusting it. `--from-json` re-decides and redraws from
`docs/data/generator-probe.json` in under two seconds, so the write-up can be
corrected without the GPU.

**One thing GE-0036 did not build and this needs.**
`experiments/05_first_real_eval.py` has no `model_predictor` - its `predictors`
map holds `hough` and `edge_ransac_predictor` only, so no checkpoint has ever
been scored through it. `Predictor` is just
`Callable[[FmiImage, str], list[Pick]]`, so it is `predict` plus `fit_mask`,
mirroring `edge_ransac_predictor`. It must read `configs/predict.yaml`'s
real-domain threshold rather than the checkpoint's synthetic one (GE-0033), and
the row must say which value it used. GE-0020 and GE-0034 need it too,
whichever gets there first.

**Nothing couples the nightly gate's synthetic bounds to a generator, and
GE-0036 found out the hard way.** `configs/nightly.yaml` floors the Hough
baseline's synthetic F1 and orientation shares, and those are synthetic
numbers - so ADR 0003 decision 6 voids them on a generator change like any
other row. They went stale the moment `configs/synth.yaml` moved, and nothing
noticed until CI failed two commits later. They were re-measured on generator
`f3da5caa` (F1 0.70 to 0.60, the three orientation shares likewise, `min_recall`
untouched because recall went *up*), with the reasoning written into the file.

Whatever generator this ticket lands will void them again.
`dipnet.model.train.synth_fingerprint` already exists and already appears in
every checkpoint; recording it beside these bounds, and failing the gate when
it does not match the committed generator, would turn "are these bounds stale?"
into a question the files answer instead of one a person has to remember. Worth
doing as part of this ticket, because this ticket is the next thing that will
trip over it.

**Do not re-fit the existing model and call it progress.**
`configs/synth.yaml`'s committed values are the fitted ones and they stay -
reverting them would be as unmeasured as choosing them by eye was. What
GE-0036 established is that this *model* of texture cannot be fitted into
realism, not that these four values are wrong within it.

---

## Session notes, 2026-11-28 (in progress)

**Every number in this section is a diagnostic from a throwaway script, not a
result.** None of it may be quoted anywhere, least of all in `docs/results.md`,
until it comes out of a script in `experiments/` (MVP.md section 11). It is
written down because it changes the design, and the design is what the ADR
commits to.

### Done

- **ADR 0005** written (`docs/adr/0005-correlated-noise-model.md`, Proposed) and
  indexed. It carries the mechanism below and the prediction it is accountable
  to.
- **The octave model's defect is now pinned, not inferred.** At the committed
  512x180 / `octaves: 5` / `lacunarity: 2.0` / `gain: 0.6`, the five octave
  grids are 32x11, 64x22, 128x45, 256x90 and 512x180, carrying 64.4%, 23.2%,
  8.3%, 3.0% and **1.1%** of the variance. The finest is the strip's own shape,
  so its upsample is the identity and what it adds is **uncorrelated** noise.
  98.9% of the variance is bilinear ramps from grids as coarse as 32x11, and
  there is no knob that reaches the pixel scale alone - which is exactly why
  the GE-0036 search had to take `fractal_amplitude` to x6.4.
- **`_fractal_noise` and `_bilinear_upsample` removed**, replaced by
  `_power_law_field` (spectral synthesis, `numpy.fft`, no new dependency).
  `BackgroundConfig`'s four `fractal_*` knobs removed, replaced by
  `texture_amplitude`, `texture_beta`, `texture_anisotropy`.
  `configs/synth.yaml` updated and marked **unfitted**.
- **The "before" probe arm is trained and on disk**:
  `models/ge0049-probe-before.pt`, seed 0, 1,500 steps, trained on the
  **committed octave generator before it was removed**. This is the only way to
  probe a noise-*model* change through `12_generator_probe.py` without keeping
  two texture models alive in the generator: train the old arm first, then
  score with `--score-only`. `members()` still has to be re-pointed at it.

### The finding that changes the design

A **single** power law cannot match `gradient p50` and the depth spectrum slope
at the same time. Swept over beta at two amplitudes, both statistics move
together off one exponent:

| `texture_beta` | gradient p50 | spectrum slope |
|---|---|---|
| 1.5 | 0.0712 | -0.684 |
| 2.5 | 0.0170 | -1.288 |
| 3.0 | 0.0092 | -1.509 |
| 3.5 | 0.0072 | -1.496 |

Real granite is **p50 0.090 with slope -1.573**. Where the slope arrives the
gradient is 23x too small; where the gradient arrives the slope is a full point
too flat. This is GE-0036's trade reappearing on a new axis, and it would have
been found by the probe three hours later and more expensively.

**Why it is not fatal: the real spectrum is not one power law either.** Fitted
in two bands over 14 blocks of 16A's reserved fine-tune interval - the same
interval ADR 0003 decision 3 allows - real granite gives:

| band | real median slope | sd |
|---|---|---|
| in-band, wavelength 4-128 px (what `configs/domain.yaml` fits) | **-1.374** | 0.576 |
| above-band, 2-4 px to Nyquist | **-0.793** | 0.454 |

So real rock **breaks** about 0.58 shallower above the band that
`spectrum_band_px: [4, 128]` measures. That is a knee, and a knee is
representable. It is also why the single statistic could never catch this: the
fitted band stops at k=128 while the gradient is weighted all the way to
k=256, so the model was free in exactly the range nothing measured it.

**But a knee alone does not close the gradient**, and this is the open
question. A broken law with the knee at wavelength 4 px and a flat tail moved
p50 only 0.0092 to 0.0133 at a slope of -1.45, because one octave
(k 128 to 256) is too narrow to hold much variance. So something else is
eating the fine-scale share of the variance, and the prime suspect is named in
`configs/synth.yaml` itself: **the beds.** `normalised()` standardises each
strip by its own live pixels, so large piecewise-constant bed steps inflate the
denominator and crush the texture's relative gradient - and **neither real well
contains a single bed-boundary pick** (`docs/pick-conventions.md`), so the beds
are supplying variance that the real rock being matched does not have.

### Next, in order

1. Measure the bed contribution: `gradient p50` with `background` beds
   suppressed and the texture field held, against the same real target. Cheap,
   no training, and it decides whether the knee needs one parameter or three.
2. Fold the two-band slope into `dipnet.eval.domain` as a **statistic**, so the
   above-band region is measured rather than free, and amend ADR 0005 to a
   broken power law with the measured knee. The ADR currently says "one power
   law"; that is already known to be wrong and must not be merged as written.
3. Finish the mechanical removal, which is **not done and leaves the suite
   red**: `configs/synthfit.yaml` grids and `baseline`,
   `experiments/09_domain_gap.py`'s knob attribution map (it names
   `fractal_amplitude` for gradient p50 and `fractal_lacunarity`/`gain` for the
   slope - under this model both are `texture_beta`), the `configs/domain.yaml`
   and `dipnet.eval.domain` comments, and five test files
   (`test_synth_fit.py`, `test_model.py`, `test_generator_probe.py`,
   `test_domain_gap.py`, `test_calibrate_generator.py`).
4. Re-fit with `experiments/11_calibrate_generator.py` and record split-half
   stability per ADR 0003 decision 4.
5. Re-point `members()` at `ge0049-probe-before.pt` / a new after arm, then
   probe with `--score-only`. **Only then** is the retrain decided.

### Gotcha for whoever picks this up

`models/ge0049-probe-before.pt` cannot be regenerated once this branch merges -
it is weights trained on a generator the branch deletes. It is gitignored
(ADR 0002), so it exists on this laptop only. If it is lost, the "before" arm
has to be trained from a checkout of `main` at or before `f65bb93`.

### PARKED, 2026-11-28: a larger defect sits underneath this ticket

Chasing the `gradient p50` gap found the reason it could not be closed, and it
is not the noise model. **The generator violates `FmiImage`'s contract.** That
field is documented as *"`(depth, azimuth)` resistivity"* - positive - and the
generator's own module docstring promises "anything that consumes a real strip
consumes a synthetic one unchanged". It emits the signed contrast field
directly, centred near zero, so `dipnet.model.data.normalise` -
`log10(clip(values, 1e-3, None))` - clips most of every synthetic strip to a
single constant. Measured: **64.8%** of live synthetic pixels on average, from
18.8% to **99.1%** per strip, against **0.000%** on six real 16A blocks whose
values sit in [1, 255].

That is ticket **GE-0058**, opened on its own branch, and it has to land first.
Every statistic this ticket and GE-0036 were fitted against was measured
through that clipping, so the texture targets themselves are suspect: there is
no point fitting a spectrum on strips that are two-thirds flat.

**What survives from this branch and is still true.** The octave model's
structural diagnosis is about the field's spectrum and does not depend on the
value scale: five grids carrying 64.4/23.2/8.3/3.0/1.1% of the variance, the
only pixel-scale term being the finest grid at the strip's own shape and so
uncorrelated. ADR 0005's mechanism section stands. What does **not** stand is
its prediction, which was already wrong before GE-0058 turned up - a single
power law ties `gradient p50` to the spectrum slope, and real granite breaks
from -1.374 in-band to -0.793 above it.

**And the bed hypothesis in the notes above is refuted**, so nobody repeats it:
suppressing the beds moved `gradient p50` from 0.0092 to 0.0059 at beta 3.0 -
*down* - and switching the features off too changed little. The beds were not
eating the variance budget. The clipping was.

**State of the branch: red and not to be merged as it stands.** The mechanical
removal is unfinished (`configs/synthfit.yaml`, `09_domain_gap.py`'s attribution
map, five test files), `configs/synth.yaml` holds unfitted values, and the
probe has not run - so merging would commit a generator change without the gate
this ticket's own criteria require. Pushed as a WIP branch with no PR.

**Resume order, after GE-0058:** re-measure the domain gap on correctly scaled
strips, then re-decide whether this ticket is still needed at all. It may not
be: a texture target measured through 65% clipping is not evidence about
texture. If it is, amend ADR 0005 to a broken power law with the knee measured
rather than assumed, then finish the removal, fit, and probe.
