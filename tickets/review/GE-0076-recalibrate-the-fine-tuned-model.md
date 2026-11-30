---
id: GE-0076
title: Refit the fine-tuned model's confidence calibration on 58-32's validation block
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0075]
branch: ge-0076-recalibrate-the-fine-tuned-model
---
## Goal
GE-0075 scored the real-label model on 16B with an ECE of 0.393, against 0.262
before, because nothing turned its pick scores into probabilities. Fit that
map on 58-32's validation block, store it in the checkpoint so served
confidences are calibrated, and re-measure ECE on 16B.

## Acceptance criteria
- [x] The calibrator is `dipnet.eval.calibration.Calibrator` (isotonic, the
      one experiment 06 uses), fitted on picks from 58-32's validation block
      (`configs/finetune.yaml` `validation_m`) at the pick-F1 operating point,
      with "correct" meaning matched to an expert pick at the headline
      tolerance - the same definition `dipnet.eval` scores ECE by
- [x] Nothing is fitted or chosen on 16B or on 16A, and a test asserts the
      fitting blocks lie inside the validation interval
- [x] The fitted map, the threshold it was fitted at and where it came from are
      written into the fine-tuned checkpoint; `load_checkpoint` reads them back
      and an older checkpoint without them still loads
- [x] The worker applies the stored map to the confidences it serves when the
      served threshold is the one the map was fitted at, and says so in a log
      line when it is not
- [x] An experiment script re-scores 16B raw and calibrated, records the rows
      and a reliability figure in `docs/results.md`, and is a `reproduce.py`
      step
- [x] README limitation on 16B ECE removed if ECE improves, kept and restated
      if it does not
- [x] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Phase A of the plan after GE-0075: trust the result first, then improve it,
then ship it. The raw score is the fitter's azimuth span times support
(`dipnet.fit.ransac.Candidate.confidence`) - a score, not a probability.

**Result (`17-recalibrate` in `docs/results.md`).** Fitted on 335 picks from
77 blocks of 58-32's validation block (269 expert picks) at the pick-F1
threshold 0.9 that experiment 16's sweep chose there. On 16B, never fitted on:
ECE **0.393 raw to 0.120 calibrated**, with precision/recall/F1 unchanged
(0.528 / 0.604 / 0.563) because calibration moves confidences, not picks. The
raw row reproduces `16-finetuned-16b` exactly, which checks the two
experiments score the same thing. README limitation 7 is restated rather than
removed, and the cross-well table gains the calibrated row.

**What the map does not do.** 306 of 16B's 396 picks land in the 0.3-0.4 bin,
so the confidence is now right on average but barely ranks picks. That is a
property of the raw fitter score (azimuth span times support), which carries
little information about whether a pick is real. GE-0034's ensemble
disagreement is the planned fix; experiment 7's review-queue question belongs
there.

**Built.** `dipnet.model.calibrate` (`PickCalibration`, `fit_pick_calibration`,
`write_calibration`), stored under the checkpoint's `calibration` key and read
by `load_checkpoint` (older checkpoints load with `calibration=None`). The
worker serves calibrated confidence only at the threshold the map was fitted
at, and logs why when it does not. `experiments/17_recalibrate.py` is the
`recalibrate` step in `reproduce.py`; `06`'s reliability figure is
parametrised so both use one drawing.

**Gotcha for GE-0080.** The checkpoint still carries threshold 0.74 (pixel
F1). Served at that default, the map is dropped (logged). GE-0080 must serve at
0.9 from `configs/predict.yaml` for confidences to be calibrated. Any
checkpoint that replaces `dipnet-real-5832.pt` (GE-0078, GE-0079) must re-run
`experiments/17_recalibrate.py` before it is scored or served.
