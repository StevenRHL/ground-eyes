---
id: GE-0008
title: Build the DLIS reader for FMI images
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0007]
branch: ge-0008-dlis-reader
---
## Goal
Load FMI image arrays with depth, azimuth and pad mask from DLIS using `dlisio`.

## Acceptance criteria
- [ ] `dipnet.io` function returns image (depth x azimuth), depth axis (m MD), azimuth axis (0-360 deg) and pad mask
- [ ] Pad gaps are masked, never filled
- [ ] Tool orientation / azimuth reference handled and documented (relative bearing vs north)
- [ ] Clear error messages for missing channels, unexpected units or bad frames
- [ ] Tested on a small fixture (until GE-0011 lands, a synthetic DLIS or a skipped real-data test)

## Notes / handoff
Real-data tests should be marked so CI can skip them when data is absent.
