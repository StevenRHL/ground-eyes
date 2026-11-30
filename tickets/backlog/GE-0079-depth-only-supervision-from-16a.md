---
id: GE-0079
title: Train on 16A's picks as depth-only targets, with an ADR for the split
module: dipnet
owner: ml-engineer
priority: medium
depends_on: [GE-0078]
branch: ge-0079-depth-only-supervision-from-16a
---
## Goal
16A's 893 picks are unused because its image azimuth axis is unknown, so they
cannot be drawn as sinusoids. They still say where a feature crosses a depth.
Use them as a per-row target that does not depend on azimuth.

## Acceptance criteria
- [ ] ADR 0006 records the depth-only label use and the 16A split it trains on
      (architect)
- [ ] A per-row target "a feature crosses this depth" built from 16A picks with
      no pixel mask (`label_use`'s `DEPTH_ONLY` category from experiment 14)
- [ ] A row-level loss: a row max-pool of the existing on-feature output, or a
      small head, chosen and justified in the ADR
- [ ] 16A's 1800-1900 m comparison block and its test blocks excluded from
      training, asserted by a test
- [ ] The factor or weight chosen on 58-32's validation block only; 16B scored
      once as a new row, recorded even if worse
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Builds on whichever of GE-0074 and GE-0078 won on validation.
