---
id: GE-0018
title: First real evaluation on 16A and experiment 2
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0014, GE-0017, GE-0026]
branch: ge-0018-first-real-eval
---
## Goal
Measure the synthetic-only model on real FMI: the sim-to-real gap. Gate for Phase 4.

## Acceptance criteria
- [ ] `experiments/` script for experiment 2 runs model + fitting on the 16A test blocks
- [ ] Scored with the shared eval code; compared with the Hough baseline
- [ ] Figure and row in `docs/results.md`
- [ ] Gate: does it beat Hough on pick F1 and orientation error? If not, report the miss and the reason (do not change targets)

## Notes / handoff
Not started.

Depends on GE-0026 as well as the baseline and the fitter: this ticket is the
first one to report an orientation number measured on the real 16A image, and
GE-0026 is what establishes that the image's azimuth reference is known. Until
it closes, every reader still passes `AzimuthReference.UNKNOWN` and an
orientation scored here could be rotated by a constant nobody has measured.
