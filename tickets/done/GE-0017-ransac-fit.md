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
- [x] Group predicted pixels into candidate features
- [x] RANSAC fit of the geometry equation per candidate, handling azimuth wrap and pad gaps
- [x] Output picks as contract records (`dip_pick`)
- [x] Tested on synthetic masks with known planes (recovered within tolerance)

## Notes / handoff
Built and tested ahead of GE-0016, against the synthetic generator's class
masks rather than a model's predictions. Nothing in `dipnet.fit` knows where a
mask came from, so GE-0016 plugs in without changing it.

**Grouping is the fit, not a separate step.** Sequential RANSAC over all the
mask's pixels at once, rather than connected components. Components fail on
this data in both directions: four pads cover about half the wall, so one real
trace arrives as five or six disconnected arcs, and two features crossing in a
metre arrive as one blob. A candidate defined by the sinusoid that explains it
has neither problem - `test_two_crossing_planes_are_separated` and
`test_pad_gaps_cost_support_but_not_the_feature` are the two cases.

**The fit is linear.** Writing z(phi) = z0 + a cos(phi) + b sin(phi) makes the
three unknowns linear, so three pixels give an exact sample and the inliers
refit by least squares. Azimuth wrap never arises because no angle is ever
subtracted from another; `test_azimuth_wrap_is_not_a_special_case` guards a
refactor that reintroduces one.

Over twelve generated strips the fitter recovers 84 per cent of the planted
planes it is allowed to fit (dip <= 80 degrees, amplitude under half a metre),
median orientation error 1 degree, with one spurious candidate across the lot.
Those are test-bench numbers measured from the generator's own masks, not a
reported result: nothing here goes in `docs/results.md` until a model's
predictions go through it in GE-0018.

**Confidence is a placeholder, as the ticket says.** Azimuth coverage times
support, deliberately crude, deliberately not called a probability, and
documented as such on `Candidate.confidence`. GE-0019 replaces it with
something calibrated from ensemble disagreement.
