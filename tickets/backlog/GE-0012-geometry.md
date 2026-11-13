---
id: GE-0012
title: Implement sinusoid <-> plane geometry with property tests
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0001]
branch: ge-0012-geometry
---
## Goal
The core maths `z(phi) = z0 + (D/2) tan(theta) cos(phi - alpha)` that drives the generator and the fitting.

## Acceptance criteria
- [ ] Tests written first, with `hypothesis` property tests
- [ ] Plane (z0, dip, azimuth, D) -> sinusoid z(phi), and sinusoid amplitude/phase -> (dip, azimuth)
- [ ] Plane normal vector from (dip, azimuth); orientation error `arccos(|n_hat . n|)` in degrees
- [ ] Properties: round trip plane -> sinusoid -> plane; deepest point at phi = alpha; depth increases downward; azimuth wraps at 360; near-flat planes handled
- [ ] Lives in `modules/dipnet/src/dipnet/geometry.py`; `numpy` and `hypothesis` added as dependencies

## Notes / handoff
No data dependency: can start straight after GE-0001. GE-0010 needs it.
