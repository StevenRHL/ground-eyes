---
id: GE-0073
title: Read real FMI as the resistivity FmiImage promises, and measure what that fixes
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0072]
branch: ge-0073-read-real-images-as-resistivity
---
## Goal
`FmiImage.image` is documented as resistivity and the generator draws
resistivity, but every processed FORGE image is conductivity and `read_fmi`
returned it as published. `normalise` removes scale and offset, not sign, so
the network has been shown every real contrast inverted. Convert at the
reader, and measure whether it mattered.

## Acceptance criteria
- [x] `read_fmi` converts a conductivity channel to resistivity - inferred from
      the channel's units, or declared where the file says nothing - with the
      0-255 dynamic scale reflected rather than reciprocated
- [x] Every labelled well's reader declares or infers its polarity, and the
      committed image fixtures load as resistivity without double-converting
      when regenerated
- [x] The alignment config, the image figures and the strip renderer follow
      the corrected polarity, so their results and the FMI display convention
      (conductive dark) are unchanged
- [x] `experiments/15_polarity.py` measures the type head on expert traces with
      the image read both ways, and its section is in `docs/results.md`
- [x] The real-data rows that depend on the network's reading are re-run, and
      the ones that are not are marked

## Notes / handoff
**It mattered, and to the head that can see sign.** Same weights, same pixels,
read two ways (`image polarity`):

| well | conductive traces called conductive, as published | as read now |
|---|---|---|
| 58-32 (388 picks) | 10% | 99% |
| 16B (400 picks) | 29% | 99% |

On the 16A test blocks `05-model-real` type accuracy went **0.167 -> 0.463**
and ECE 0.097 -> 0.077. Detection did not move: F1 0.237 -> 0.228 (42 -> 41
matched of 121). So polarity was a real defect but **not** the reason the mask
is dense on real rock; that is still the sim-to-real gap. The fine-tune-block
threshold sweep (`08-real-threshold`) still picks 0.9995, now at F1 0.218
(was 0.273 in-sample).

**The conversion is a reflection, not a reciprocal.** All three images are
0-255 dynamic-normalised display products labelled `1/OHMM` (16A) or nothing
(58-32, 16B). Equalising resistivity gives `255 - ` equalised conductivity, so
`256 - v`. 58-32 stores 255 as 255.00002 in float32; without the slack in
`to_resistivity` that one rounding sent the whole image down the reciprocal
branch and turned its zeros into gaps - caught by `test_unlabelled`, fixed,
tested.

**What was re-run and what was not.** Re-run on the corrected images:
`05-*` (baselines unchanged - Hough is gradient-magnitude, sign-blind),
`08-real-threshold`, `13-fitter-gates`, `image polarity`, and the web demo
export. **Not re-run, and marked at the top of `docs/results.md`:**
`06-ensemble-test` (void already), `09-domain-gap`'s network responses and
both `12-` probes, which train models and take hours. The alignment sections
(02, 04, 14) need no re-run: they score ranks, the reflection reverses ranks
exactly, and `image_is_conductivity` flipped to `false` to match.

**Display.** `YlOrBr` drew conductivity conductive-dark; on resistivity it
would have drawn it light. The renderer and the 02/04/05 figures now use
`YlOrBr_r`. The demo strips changed slightly in tone, not in convention:
the renderer takes `log10` before colouring, and `log(256 - v)` is not the
mirror of `log(v)`. **Worth revisiting:** the network's `normalise` applies the
same `log10` to an equalised 0-255 scale, which is a stretch chosen for
log-normal resistivity, not for a uniform display product.

**Left for others.** README and MVP.md prose updated to the re-run numbers.
GE-0074 trains on real labels with this reader; GE-0075 scores 16B.
