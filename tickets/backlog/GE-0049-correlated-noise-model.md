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
