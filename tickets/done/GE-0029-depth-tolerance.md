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
- [x] The fixture and synthetic runs are measured at every tolerance in `depth_tolerances_m`, recording precision, recall, F1, matched/expert **and** the orientation shares at each, so the attribution claim above is tested rather than asserted
- [x] The headline is set to 0.1 m if the real fixture survives it; otherwise to the smallest tolerance above the depth-registration uncertainty, with the reason 0.1 m was not reachable recorded
- [x] `configs/eval.yaml` carries the chosen `headline_tolerance_m`, with the full tolerance list still reported alongside
- [x] `configs/nightly.yaml` floors re-measured against the new headline, old and new values both recorded in its header (`min_recall: 0.85` must move: synthetic recall at 0.1 m is 0.833)
- [x] `MVP.md` section 6.5 updated to the chosen value, citing the pick-spacing and registration measurements
- [x] `docs/results.md` regenerated from runs, not edited
- [x] A test pins the consecutive-pick spacing in the fixture window below the old tolerance, so the reason for the change is encoded and not just commented

## Notes / handoff

**Done. The headline depth tolerance is 0.2 m, measured.** Not the 0.1 m the
ticket hoped for and not the 0.3 m it inherited.

`experiments/03_depth_tolerance.py` is the measurement and
:func:`choose` in it is the decision, so neither was eyeballed. It sweeps the
real fixture window and two synthetic populations (6 strips, which is what the
nightly gate runs, and 12, which experiment 1 runs) across every tolerance in
`configs/eval.yaml`, and picks the smallest tolerance that both keeps 90% of
the recall the inherited 0.3 m headline found and sits at or above the 0.19 m
depth-registration uncertainty GE-0010 fitted for 16A.

Why not 0.1 m: it costs 14% of the fixture's recall (0.613 against 0.710),
past the 10% allowance. Why not 0.15 m: it keeps the recall but falls below the
registration uncertainty, where a rejected pair says more about how the log is
aligned to the image than about the prediction. 0.2 m clears both.

**The attribution hypothesis did not survive, and that is the main finding.**
This ticket was raised partly on the suspicion that the sharply bimodal
orientation errors GE-0028 documented were partly a matching artefact -
predictions paired to a neighbouring plane. Swept properly, that is not what is
happening. The fixture's share within 20 degrees is 0.000 at *every* tolerance
from 0.1 m to 1.0 m; the baseline has no orientation skill on real FMI at all,
ambiguous attribution or not. On synthetic the share within 5 degrees moves
about four points as the tolerance tightens (0.425 at 0.2 m against 0.420 at
0.3 m, 0.463 at 0.1 m), under the five points the experiment set as the bar for
calling the effect real. So the ambiguity was real and is now narrowed, but it
was not the cause of the orientation problem. **That problem is still open and
needs its own ticket** - the attribution explanation is now ruled out rather
than untested, which is the useful part.

**No nightly floor moved.** The ticket predicted `min_recall: 0.85` would have
to, because synthetic recall at 0.1 m is 0.833. The headline landed at 0.2 m,
where synthetic recall is 0.976, so the floor stands. The synthetic run is in
fact *identical to the last decimal* at 0.2 m and 0.3 m - its truth is
registered by construction, so no synthetic pair was being held together by the
extra 0.1 m. Only the fixture moves (F1 0.611 -> 0.556, recall 0.710 -> 0.645,
two of 22 matched picks lost), which is the tightening working. Both
measurements are recorded in the `configs/nightly.yaml` header so the change is
auditable, including the explanation of why nothing needed re-flooring.

**Numbers that moved in `docs/results.md`.** The `01-hough-synthetic` row is
now quoted at 0.2 m (precision 0.613, recall 0.906, F1 0.731, 87/96 matched,
ECE 0.089) rather than 0.3 m. Experiment 1 was re-run to regenerate it: leaving
it would have left the file quoting two different definitions of "headline".

**Also in here, deliberately.** Two helpers had been copy-pasted into both
`experiments/01_hough_baseline.py` and `experiments/nightly_eval.py`, and the
sweep needed a third copy. They are now `Pick.shifted()` and
`SyntheticStrip.truth_picks()` on the objects they belong to, with the two
copies deleted. `Pick.shifted()` uses `dataclasses.replace`, so unlike the
hand-written version it cannot silently drop a field when `Pick` gains one.

**Watch out.** `experiments/03_depth_tolerance.py` refuses to run if 0.3 m is
removed from `depth_tolerances_m`, because the tightening is measured as a
ratio against it. The test
`test_committed_config_still_reports_the_inherited_tolerance` pins that too.
And the script deliberately does not write `configs/eval.yaml`: a measurement
that edits the setting it was measured under cannot be re-run to check itself.

Left for later: nothing in this ticket. The orientation-skill question above is
the follow-up worth writing.
