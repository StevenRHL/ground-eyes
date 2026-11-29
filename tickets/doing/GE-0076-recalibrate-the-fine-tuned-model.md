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
- [ ] The calibrator is `dipnet.eval.calibration.Calibrator` (isotonic, the
      one experiment 06 uses), fitted on picks from 58-32's validation block
      (`configs/finetune.yaml` `validation_m`) at the pick-F1 operating point,
      with "correct" meaning matched to an expert pick at the headline
      tolerance - the same definition `dipnet.eval` scores ECE by
- [ ] Nothing is fitted or chosen on 16B or on 16A, and a test asserts the
      fitting blocks lie inside the validation interval
- [ ] The fitted map, the threshold it was fitted at and where it came from are
      written into the fine-tuned checkpoint; `load_checkpoint` reads them back
      and an older checkpoint without them still loads
- [ ] The worker applies the stored map to the confidences it serves when the
      served threshold is the one the map was fitted at, and says so in a log
      line when it is not
- [ ] An experiment script re-scores 16B raw and calibrated, records the rows
      and a reliability figure in `docs/results.md`, and is a `reproduce.py`
      step
- [ ] README limitation on 16B ECE removed if ECE improves, kept and restated
      if it does not
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Phase A of the plan after GE-0075: trust the result first, then improve it,
then ship it. The raw score is the fitter's azimuth span times support
(`dipnet.fit.ransac.Candidate.confidence`) - a score, not a probability.
