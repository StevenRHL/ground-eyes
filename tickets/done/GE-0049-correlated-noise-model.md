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

## CLOSED as superseded, 2026-11-28. The criteria above are NOT met.

They are left unticked deliberately: MVP.md section 2 says a missed target is
reported with its reason and never quietly changed. Nothing here was delivered.
What changed is that **the premise was measured and is false.**

### The premise, and the measurement that refutes it

This ticket's case was that the generator's background - a sum of bilinearly
upsampled octaves - *cannot* reach real granite's fine-scale texture, so the
noise model had to be replaced and that needed an ADR. The evidence was
GE-0036's fit closing 7 of 8 statistics and leaving the median depth gradient
stuck at **+1.34** of the within-real spread: real 0.090 against the
generator's 0.018.

GE-0058 found why, and it was not the noise model. The generator was emitting
its signed contrast field where `FmiImage.image` is documented as resistivity,
so `dipnet.model.data.normalise`'s `log10(clip(values, 1e-3, None))` pinned
**64.8%** of live synthetic pixels to the floor - 99.1% of one strip - against
**0.000%** on real 16A. Most of every strip was a constant, and a constant has
no gradient.

With the emission fixed and **the octave model and all four fitted knobs
untouched**, `09-domain-gap` re-measures as:

| statistic | real | synthetic | standardised | was (clipped) |
|---|---|---|---|---|
| gradient p50 | 0.090 | **0.194** | **-1.93** | +1.28 |
| contrast 8px | 0.448 | 0.458 | **-0.15** | +2.77 |
| contrast 16px | 0.596 | 0.637 | **-0.43** | +2.27 |
| spectrum slope | -1.573 | -2.008 | +0.90 | -0.47 |

The sum of bilinearly upsampled octaves does not merely reach real granite's
median depth gradient. It **overshoots it by more than a factor of two**, and
it closes GE-0048's two largest ranked targets - `contrast 8px` at +2.77 and
`contrast 16px` at +2.27 - with no fitting at all. The pixel-scale detail was
always being generated; the clip was destroying it before any statistic could
see it.

So "this model of texture cannot be fitted into realism" is refuted. It was a
careful inference from GE-0036's measurements, and those measurements were
taken through a defect nobody had found yet.

### What was built on this branch, and what became of it

`ge-0049-correlated-noise-model` (commits `c72b086`, `8ed4f3f`, pushed, never
merged) carries a working spectral-synthesis replacement for the octave sum and
**ADR 0005**, which argues the case above. That ADR was never merged and must
not be: its central prediction - that a single power law would bring
`gradient p50` inside the within-real spread - was measured as **wrong on its
own branch before GE-0058 was found**, because a single power law ties the
median gradient and the depth spectrum slope to one exponent while real granite
breaks from -1.374 in-band to -0.793 above it.

The branch stays pushed as a record and is abandoned. Nothing in it is wanted
now; if a noise-model change is ever needed again, the honest starting point is
the broken-power-law measurement in its session notes, not its ADR.

### What is actually needed instead - GE-0062

The knobs, not the model. `configs/synth.yaml`'s four fitted texture values
were chosen to match statistics measured through 65% clipping, and
`background.fractal_amplitude` in particular was driven to **1.6**, a x6.4
correction, to force fine-scale contrast past a clip that was suppressing it.
With the clip gone that compensation is still in the file, which is exactly why
`gradient p50` now overshoots. `docs/results.md` marks `11-generator-fit`
accordingly; GE-0058 deliberately did not re-fit, because a re-fit is a
generator change and needs the probe gate.

GE-0062 carries that re-fit. It is a much smaller job than this ticket and it
has a measured target.

### What stays true from this ticket, and should not be lost

- The octave model's **structure** is still as described: five grids carrying
  64.4/23.2/8.3/3.0/1.1% of the variance, with the only pixel-scale term being
  the finest grid at the strip's own shape, and therefore uncorrelated. That
  measurement stands. What is refuted is the *consequence* drawn from it.
- `configs/nightly.yaml`'s synthetic floors are still not coupled to the
  generator that produced them. GE-0059 made `synth_fingerprint` cover the
  generator's code as well as its config, which is the prerequisite; wiring it
  into the gate is still unticketed and is now named in GE-0062.
- The probe is still the right gate before any retrain, and it is cheaper and
  better than when this ticket was written: GE-0060 made its arms declarable
  and GE-0061 made its decision rule target-aware.
