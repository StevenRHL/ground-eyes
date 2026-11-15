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
- [x] Tests written first, with `hypothesis` property tests
- [x] Plane (z0, dip, azimuth, D) -> sinusoid z(phi), and sinusoid amplitude/phase -> (dip, azimuth)
- [x] Plane normal vector from (dip, azimuth); orientation error `arccos(|n_hat . n|)` in degrees
- [x] Properties: round trip plane -> sinusoid -> plane; deepest point at phi = alpha; depth increases downward; azimuth wraps at 360; near-flat planes handled
- [x] Lives in `modules/dipnet/src/dipnet/geometry.py`; `numpy` and `hypothesis` added as dependencies

## Notes / handoff
Done. `modules/dipnet/src/dipnet/geometry.py` holds the whole of the maths and
nothing else; `modules/dipnet/tests/test_geometry.py` was written first.

Public API: `Plane` (frozen, azimuth normalised on construction),
`amplitude_m`, `dip_from_amplitude_deg`, `sinusoid_depth_m`,
`plane_from_sinusoid`, `plane_normal`, `orientation_error_deg`,
`wrap_azimuth_deg`.

Decisions worth knowing downstream:

- Conventions: depth down, azimuth clockwise from north in `[0, 360)`, vectors
  right-handed `(north, east, down)`, dip in `[0, 90)` because `tan(90)` is
  unbounded.
- `orientation_error_deg` computes `2 * atan2(|a - b|, |a + b|)` on the unit
  normals instead of `arccos(|a . b|)` literally. The two are equal
  analytically, but `arccos` loses nearly all its precision as the dot product
  approaches 1, which is where a good prediction sits; the first version of the
  test suite caught this as a ~1e-6 degree error comparing a plane with itself.
- `wrap_azimuth_deg` clamps the float-modulo result, because `x % 360.0` rounds
  up to exactly `360.0` for tiny negative `x`.
- A negative fitted amplitude is folded into a 180 degree azimuth shift rather
  than rejected: RANSAC can legitimately describe the same plane half a turn
  out of phase.

`numpy` is now a `dipnet` dependency; `hypothesis` was already in the dev group.
GE-0010 and GE-0013 are unblocked.
