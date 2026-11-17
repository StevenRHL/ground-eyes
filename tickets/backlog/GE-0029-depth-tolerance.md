---
id: GE-0029
title: Floor the headline depth tolerance against the data rather than inherit it
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0028]
branch: ge-0029-depth-tolerance
---
## Goal
The headline depth tolerance is +/- 0.3 m, taken from MVP.md section 6.5 before
anyone had measured how close together the published picks actually sit. They
sit a median of **0.143 m** apart in the fixture window, with 28 of 30
consecutive pairs closer together than the tolerance. A tolerance wider than
the spacing of the things being matched is not a measurement choice, it is an
unmeasured one.

**What this does and does not break.** `dipnet.eval.matching.match_picks` is
already one-to-one and globally nearest-first, so a prediction cannot be
credited twice and the F1 *counts* are sound - this is not the double-counting
failure it first looks like. What breaks is **attribution**: which expert pick a
prediction is paired to is ambiguous when several sit inside the tolerance, so
an orientation error can be computed against a neighbouring plane rather than
the one the prediction found. That is worth testing as a partial explanation of
the sharply bimodal orientation distribution GE-0028 documented. F1 being flat
from 0.3 m to 1.0 m is the symptom that the tolerance stopped discriminating.

**Why this is not simply "set it to 0.1 m".** GE-0010 fitted the 16A depth
registration at +0.150 m with a one-standard-error band of -0.180 to +0.190 m,
and deliberately applied no shift because zero is inside that band. A 0.1 m
matching tolerance is *tighter than the uncertainty in the registration itself*,
so on real 16A it can reject true pairs for alignment reasons that have nothing
to do with pick quality. On synthetic, where registration is exact by
construction, 0.1 m is already known harmless (F1 0.672 against 0.739 at 0.3 m).
So the tolerance has to be measured against both populations, not chosen.

## Acceptance criteria
- [ ] The fixture and synthetic runs are measured at every tolerance in `depth_tolerances_m`, recording precision, recall, F1, matched/expert **and** the orientation shares at each, so the attribution claim above is tested rather than asserted
- [ ] The headline is set to 0.1 m if the real fixture survives it; otherwise to the smallest tolerance above the depth-registration uncertainty, with the reason 0.1 m was not reachable recorded
- [ ] `configs/eval.yaml` carries the chosen `headline_tolerance_m`, with the full tolerance list still reported alongside
- [ ] `configs/nightly.yaml` floors re-measured against the new headline, old and new values both recorded in its header (`min_recall: 0.85` must move: synthetic recall at 0.1 m is 0.833)
- [ ] `MVP.md` section 6.5 updated to the chosen value, citing the pick-spacing and registration measurements
- [ ] `docs/results.md` regenerated from runs, not edited
- [ ] A test pins the consecutive-pick spacing in the fixture window below the old tolerance, so the reason for the change is encoded and not just commented

## Notes / handoff
Not started. Steven's decision, 2026-11-17: tighten, but measure first and
justify the floor - do not set 0.1 m blind. The alternative considered and not
taken was leaving the tolerance at 0.3 m and making matching globally optimal
instead of greedy-nearest-first; that addresses a problem the code does not
have, since matching is already one-to-one.

Applying the fitted +0.150 m shift in the loader was also considered and not
taken here: it would move every real-data number and reopens a GE-0010 finding
that deliberately left it unapplied. If the fixture cannot survive a tolerance
near the pick spacing, that is the ticket to write next.
