---
id: GE-0014
title: Hough baseline and experiment 1
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0010, GE-0011, GE-0013]
branch: ge-0014-hough-baseline
---
## Goal
A classical edge + Hough-transform baseline scored on real FMI with the shared eval code.

## Acceptance criteria
- [ ] Edge detection + Hough over (z0, amplitude, phase) sinusoid space in `dipnet.baseline`
- [ ] Respects the pad mask
- [ ] `experiments/` script for experiment 1 scores the baseline on the 16A test blocks
- [ ] Writes a figure and a row to `docs/results.md`
- [ ] Reproducible from config + seed

## Notes / handoff
Not started.
