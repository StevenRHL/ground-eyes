---
id: GE-0019
title: Ensemble confidence, calibration and experiment 7
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0018]
branch: ge-0019-ensemble-calibration
---
## Goal
Each pick gets a calibrated confidence from ensemble disagreement.

## Acceptance criteria
- [ ] Ensemble of 3-5 models with different seeds
- [ ] Confidence from disagreement in fitted orientation, calibrated on the 16A fine-tune block only
- [ ] Expected calibration error and reliability diagram reported
- [ ] Experiment 7: share of picks needing review at a confidence threshold, and remaining error
- [ ] Rows in `docs/results.md`

## Notes / handoff
Not started.
