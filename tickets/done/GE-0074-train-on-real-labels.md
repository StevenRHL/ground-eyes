---
id: GE-0074
title: Fine-tune DipNet on real labelled FMI from wells with an established axis
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0072, GE-0073]
branch: ge-0074-train-on-real-labels
---
## Goal
Until now the network learned from synthetic strips alone. Draw 58-32's
2,312 expert picks onto its image as training labels, fine-tune the synthetic
checkpoint on a mix of real and synthetic batches, and choose the kept step on
real held-out data rather than on fake rock.

## Acceptance criteria
- [x] `dipnet.model.real_data` draws a well's picks as `StripTensors` with the
      generator's geometry and the well's established axis, and refuses a well
      without one
- [x] `dipnet.model.finetune` fine-tunes from a checkpoint on mixed batches,
      selects the kept step and threshold on a real validation block, scores
      synthetic held-out alongside, and saves in the format `load_checkpoint`
      reads
- [x] The split change is recorded: `configs/splits.yaml` (`train.labelled`,
      `validation`), ADR 0005, and tests that hold `configs/finetune.yaml` to it
      and keep 16A and 16B out of training
- [x] Tested on stand-in images in CI, including that no window is ever cut
      outside the allowed depths

## Notes / handoff
**Labels are drawn the generator's way.** Each pick is rotated into the
borehole frame by the survey (`apparent_plane`), the image columns mapped to
angles around the hole by GE-0072's axis (`radial_angles_deg`), and the band is
+/-5 mm - the generator's median trace and the alignment gate's tolerance.
Geometry is computed once per pick and found by depth search: the first version
recomputed every pick per window and took over ten minutes for 200 windows; it
now takes under a second.

**Checked by eye before training.** On 58-32 the drawn bands sit on the dark
conductive sinusoids, which exercises picks, survey rotation, axis and
GE-0073's polarity together. Labels cover 1.3% of live pixels (the generator
draws 3.8%), and 78% of 1.3 m windows hold at least one.

**Background is "not picked", not "not a fracture".** The same check shows
plenty of dark features no expert picked. Nothing is down-weighted for that
here; it is the first thing to try if precision stays low after fine-tuning.

**Where things are.** 58-32 trains on 674.9-2150.0 m and validates on
2150.0-2307.0 m. 16B stays the whole cross-well test; 16A keeps its fine-tune
and test blocks untouched (ADR 0005), so every published 16A row still
compares. The fine-tune starts from `dipnet-synthetic.pt` at a tenth of the
synthetic learning rate, half the batches real.

**Baseline measured by the smoke run.** The synthetic checkpoint scores real
held-out pixel F1 **0.063** (P 0.038, R 0.179) on 58-32's validation block -
the sim-to-real gap on real held-out data, not in-sample. Not recorded in
`docs/results.md`; GE-0075's experiment records the scored rows.

**`batches` now wraps `tensor_batches`**, so real windows tile, buffer and
shuffle through the same code as synthetic strips.
