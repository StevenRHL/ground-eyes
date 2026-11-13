---
id: GE-0017
title: Fit sinusoids from predicted masks with RANSAC
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0012, GE-0016]
branch: ge-0017-ransac-fit
---
## Goal
Turn per-pixel predictions into discrete picks: depth, dip, azimuth, type.

## Acceptance criteria
- [ ] Group predicted pixels into candidate features
- [ ] RANSAC fit of the geometry equation per candidate, handling azimuth wrap and pad gaps
- [ ] Output picks as contract records (`dip_pick`)
- [ ] Tested on synthetic masks with known planes (recovered within tolerance)

## Notes / handoff
Confidence is a placeholder until GE-0019.
