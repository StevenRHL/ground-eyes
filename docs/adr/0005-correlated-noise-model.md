# ADR 0005: The generator's background texture is one power-law field, not a sum of upsampled octaves

## Status

Proposed (2026-11-28)

Accepted when this ticket's PR merges on a green `checks` run (GE-0046 — no
approval stands between the two). The **retrain** that follows is gated
separately, on `experiments/12_generator_probe.py`, by the rule GE-0036 wrote
down before its own run: a go only if the two density curves separate downward
over most of experiment 8's grid. A no-go is a result and is written up as one;
it does not become "fit it harder".

## Context

ADR 0003 decided the generator is fitted to real FMI rather than merely
plausible. GE-0036 carried that out and came back with a negative result, which
is the evidence for this ADR.

The fit closed **7 of 8** domain statistics and could not move the eighth.
`gradient p50` — the median absolute depth gradient, which is what "fine-scale
contrast" means operationally — stayed at **+1.34** of the within-real spread:
real granite **0.090** against the fitted generator's **0.018**. The depth
spectrum slope also stayed short, real **-1.573** against **-1.343**.

Worse, the fit made the network *less* selective on real rock. Two matched
1,500-step runs differing in nothing but the generator put the **fitted** one
marking **45.81%** of real 16A's live pixels against **15.01%** at threshold
0.5, at all eleven swept thresholds, where both generators' own class masks sit
at **3.79%**. Matching the marginal texture statistics made the sim-to-real gap
wider.

### Why, mechanically

The background is `background.fractal_amplitude` times a sum of `octaves`
random grids, each bilinearly upsampled to the strip's shape. At the committed
settings (512x180 strip, `fractal_octaves: 5`, `fractal_lacunarity: 2.0`,
`fractal_gain: 0.6`) the octave grids and their contributions are:

| octave grid | amplitude | share of variance | what it is |
|---|---|---|---|
| 32 x 11 | 1.0000 | 64.4% | bilinear ramp |
| 64 x 22 | 0.6000 | 23.2% | bilinear ramp |
| 128 x 45 | 0.3600 | 8.3% | bilinear ramp |
| 256 x 90 | 0.2160 | 3.0% | bilinear ramp |
| 512 x 180 | 0.1296 | **1.1%** | **full resolution — white noise** |

Two things fall out of that table, and together they are the whole problem.

**There is exactly one pixel-scale term and it carries 1.1% of the variance.**
The finest octave's grid is the strip's own shape, so its "upsample" is the
identity and what it contributes is uncorrelated per-pixel noise. Everything
else — 98.9% of the variance — is a smooth ramp interpolated from a grid as
coarse as 32x11.

**So fine-scale contrast is only reachable through coarse amplitude.** There is
no knob that raises the pixel scale alone: `fractal_amplitude` scales all five
octaves together, and `lacunarity`/`gain` only redistribute *which coarse*
scales are present, because the finest is already at full resolution and
nothing exists below it. This is why the search's only route to the gradient
statistic was `background.fractal_amplitude` **0.25 to 1.6, x6.4** — the single
largest correction in `configs/synth.yaml` — and why a network trained on
backgrounds carrying six times the variance fires on textured rock. A
convolutional first layer sees the pixel scale; the statistic was matched and
what it stands for was not.

White speckle is **measured, twice, not to be a substitute.** The search was
offered `artefacts.button_noise.sigma` up to 0.18, where the gradient median
does arrive, and refused it both times: at that sigma gradient p90 overshoots
threefold and the depth spectrum flattens to **-0.618** against real's
**-1.573**. Uncorrelated noise buys the median by destroying the spectrum,
because a gradient statistic cannot distinguish texture from speckle but a
spectrum can.

## Decision

Replace the octave sum with **one Gaussian random field whose power spectrum is
a power law**, synthesised spectrally: take the 2-D FFT of white noise,
multiply by an envelope `|k|^(-beta/2)` on an anisotropically scaled wavenumber,
invert, and normalise to unit variance. Three parameters replace four:

| new | replaces | what it sets |
|---|---|---|
| `texture_amplitude` | `fractal_amplitude` | the field's standard deviation |
| `texture_beta` | `fractal_lacunarity`, `fractal_gain` | the power-law exponent, so the spectrum slope is a parameter rather than an emergent consequence |
| `texture_anisotropy` | — | how much faster the envelope falls along depth than azimuth |
| — | `fractal_octaves` | nothing: there are no octaves |

`_fractal_noise` and its `_bilinear_upsample` helper are **removed**, not left
behind a flag. Two texture models in one generator would mean two sets of knobs
that trade off against each other and a fit that has to disentangle them, and
the switchable-artefact requirement of MVP.md section 6.1 is about *artefacts* —
pad gaps, button noise, breakouts — not about which texture model is in force.

**Why this addresses the measured failure and the octave sum cannot.** The field
has correlated detail at every scale including the pixel scale, by
construction, because the envelope is continuous in `k` rather than a sum of
five discrete grids with nothing below the finest. And `beta` sets the *ratio*
of fine to coarse power while `texture_amplitude` scales both together — so
fine-scale contrast is reachable **without** inflating coarse variance, which
is the precise thing GE-0036 could not do. The azimuth axis is periodic in the
FFT by construction, which also removes the circular-interpolation special case
`_bilinear_upsample` needed to avoid a learnable seam at 0/360 degrees. No new
dependency: `numpy.fft`.

### What `gradient p50` is expected to do

The prediction this ADR is accountable to, stated before the fit:
`gradient p50` moves from **0.018** to inside the within-real spread of real's
**0.090** (|z| < 1) at a fitted `texture_beta`, **with `texture_amplitude`
near unit coarse variance rather than at 6.4x it** — and the depth spectrum
slope reaches real's **-1.573** instead of stalling at **-1.343**, because the
slope is now the parameter being set rather than a by-product of two others.

If the gradient closes only by driving `texture_amplitude` back up to GE-0036's
territory, this ADR's premise is wrong and the write-up says so.

## Consequences

- **Every synthetic row is void again** under ADR 0003 decision 6. The three
  already void (`07-model-synthetic`, `07-fit-and-accuracy`,
  `06-ensemble-test`) stay void; `11-generator-fit` and `12-generator-probe`
  need re-measuring on the new model, and `01-hough-synthetic` with them.
- **`configs/nightly.yaml`'s synthetic floors go stale**, as they did two
  commits into GE-0036 before CI noticed. This ticket records
  `dipnet.model.train.synth_fingerprint` beside those floors and fails the gate
  when it does not match the committed generator, so "are these bounds stale?"
  becomes a question the files answer.
- **`synth_fingerprint` changes for every checkpoint**, which is the intended
  effect: it is what makes a stale row detectable.
- **`configs/synthfit.yaml`'s grids are re-specified** for the new knobs. The
  fitted values of the removed knobs become history, not current settings —
  including the `fractal_amplitude: 1.6` that GE-0036's three independent fits
  agreed on. That agreement was real and is not being overturned: it was the
  right value *within a model that cannot represent the thing being fitted*.
- **`experiments/09_domain_gap.py`'s knob attribution changes.** It currently
  names `background.fractal_amplitude` for `gradient p50` and
  `fractal_lacunarity`/`fractal_gain` for the spectrum slope. Under this model
  both attribute to `texture_beta`, which is the point.
- **GE-0034 and GE-0020 must state which generator they ran on**, and whichever
  lands second re-states its baseline on this one. Otherwise experiment 4
  credits pretraining for the generator's work.
- The probe may return **no-go**, in which case nothing is retrained and the
  result is that this model of texture does not close the gap either. That is a
  finding about the sim-to-real programme, not a failed ticket.

## Alternatives considered

**Raise `button_noise.sigma` instead.** Measured and refused twice by the
GE-0036 search: at the sigma where the gradient median arrives, gradient p90
overshoots threefold and the spectrum flattens to -0.618 against real's -1.573.
Uncorrelated noise cannot stand in for correlated texture, and this is the
evidence rather than the argument.

**More octaves, or a higher lacunarity.** The finest octave is already at the
strip's full resolution, so additional octaves describe scales below a pixel
and contribute nothing; raising lacunarity only changes which *coarse* grids
appear. The pixel-scale term stays white and stays at about 1% of the variance
either way.

**Keep the octaves and add a correlated fine-scale term beside them.** Rejected
as two texture models in one generator: their knobs trade off against each
other, the fit has to disentangle them, and every future row has to say which
term did the work. One field with a power law provides correlation at all
scales at once, which is what is actually wanted.

**Revert GE-0036's fitted values.** Explicitly rejected, and GE-0049's own
note says why: reverting would be as unmeasured as choosing by eye was. What
GE-0036 established is that this *model* of texture cannot be fitted into
realism — not that those four values were wrong within it.

**Learn the texture from real FMI (GAN or diffusion).** Out of MVP scope and
out of data. `SchlumbergerData.zip` is 41.76 m of 58-32, and a learned texture
model would make the per-pixel labels approximate, which is the one thing the
synthetic route exists to guarantee (MVP.md section 6.1: "unlimited, perfectly
labelled").
