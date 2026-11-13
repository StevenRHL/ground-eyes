---
id: GE-0010
title: Check that expert picks line up with the FMI images (week-1 gate)
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0008, GE-0009, GE-0012]
branch: ge-0010-alignment-check
---
## Goal
Prove the real data is usable before building anything else: picks drawn as sinusoids sit on the image features.

## Acceptance criteria
- [ ] Script in `experiments/` plots expert picks as sinusoids over FMI image strips for several intervals of 16A and 16B
- [ ] If picks are offset, a constant depth shift per well is fitted and applied by the loader, with its value documented
- [ ] Findings, figures and any shift written to `docs/results.md` (created by this ticket)
- [ ] Steven signs off the gate in this ticket's notes before Phase 2 starts

## Notes / handoff
Needs the sinusoid maths from GE-0012, which is pure maths with no data dependency: do GE-0012 early (in parallel with GE-0007 to GE-0009).
