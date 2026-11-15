---
id: GE-0015
title: Build synthetic generator v1 with switchable artefacts
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0010, GE-0012]
branch: ge-0015-synth-generator
---
## Goal
Unlimited, perfectly labelled synthetic FMI images that look like the real thing.

## Acceptance criteria
- [x] Layered background with random bed thicknesses, resistivity contrasts and fractal texture
- [x] Sinusoids: random depth, dip 0-85 deg, azimuth 0-360, thickness, contrast, partial visibility
- [x] Artefacts: pad gaps (masked), button noise, stick-slip depth stretch, oval hole, paired breakouts, near-vertical induced fractures; each switchable in config
- [x] Outputs image, pad mask, per-pixel class mask, list of ground-truth planes
- [ ] Sample gallery figure next to real FORGE strips; reviewed by `geo-advisor` (figure built and committed, but **synthetic-only** so far, and the `geo-advisor` review has not been run - see notes)
- [x] Deterministic from seed

## Notes / handoff
Done except the two parts of the gallery criterion that are not mine to tick.

`dipnet/synth/` has two modules:

- `config.py` - every setting from `configs/synth.yaml`, with each artefact in
  its own dataclass carrying its own `enabled` flag. `SynthConfig.without_artefacts()`
  and `ArtefactConfig.all_disabled()` give experiment 3 its clean end, and a
  test asserts the ablation covers all six artefacts, so one cannot be added
  and silently never measured.
- `generator.py` - `generate(config, seed)` returning a `SyntheticStrip`:
  image, pad mask, per-pixel class mask and the ground-truth planes with their
  classes.

Design points:

- **The output is an `FmiImage`**, the same type `dipnet.io.dlis` returns for
  real data, so anything that consumes a real strip consumes a synthetic one
  unchanged.
- **Features are drawn with `dipnet.geometry`**, the same functions the fitter
  will use to recover them, so the geometry cannot drift between training and
  inference.
- **Pad gaps carry neither data nor labels.** `SyntheticStrip.__post_init__`
  rejects a class mask that labels a gap, matching the `FmiImage` invariant
  from GE-0008.
- **Deterministic from the seed alone**, including batches, so any strip in a
  training set can be reproduced from its seed.
- The fractal texture upsamples with wrap-aware bilinear interpolation. The
  first version used nearest-neighbour and produced visible rectangular
  blocks - exactly the kind of artefact a network would latch onto. Azimuth is
  interpolated circularly so there is no seam at 0/360, which no real hole has.

**Two things left open on the gallery criterion:**

1. The figure (`docs/figures/synth-gallery.png`, built by
   `experiments/synth_gallery.py`) currently shows **synthetic strips only**.
   The real 16A image archive download timed out at 4.2 of 6.34 GB and there
   is no resume in the download script yet, so there were no real strips to
   put beside them. The script already handles both cases and will include the
   real row the moment the archive is present. Re-run it after GE-0010.
2. The `geo-advisor` review has not been run. Worth doing before the generator
   is trusted: the per-button gain drift currently reads stronger than real
   FMI, and the bed contrast is probably too high for granite.

Realism known to be approximate and worth revisiting once real strips are
side by side: bed layering is a sedimentary feature and FORGE is granite, so
`background.bed_contrast` should probably come down; neither real well has a
single bed-boundary pick (`docs/pick-conventions.md`), yet the default class
weights still generate 15 per cent of them. That is deliberate for now - the
synthetic set should cover the class even though the real test set cannot
score it - but it is a choice to confirm, not an oversight.
