---
id: GE-0013
title: Build the evaluation module
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0012]
branch: ge-0013-evaluation
---
## Goal
One scoring path for baseline and model: matching, F1, orientation error, type accuracy, calibration.

## Acceptance criteria
- [ ] Tests written first
- [ ] Match predicted to expert picks within a depth tolerance (configurable, report several, start at +/-0.3 m)
- [ ] Pick precision, recall, F1; orientation error median and P90 via `geometry`
- [ ] Type confusion matrix on matched picks; expected calibration error
- [ ] Tolerances and bins come from YAML config, not magic numbers

## Notes / handoff
Stereonet cluster comparison can come with GE-0021.
