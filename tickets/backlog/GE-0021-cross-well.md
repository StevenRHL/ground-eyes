---
id: GE-0021
title: Cross-well test on 16B, experiments 3 and 6
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0015, GE-0019]
branch: ge-0021-cross-well
---
## Goal
Show the model generalises to a well it never saw - and, because 16B is the
only well whose pick convention is proved, get a real-data orientation number
that means something.

## Acceptance criteria
- [ ] An FMI image product for 16B located and registered in
      `configs/data.yaml` + `data/MANIFEST.md`, or the search written up as a
      negative result and this ticket closed on that
- [ ] Experiment 6: tune on 16A, test on all of 16B
- [ ] Orientation scored against 16B's published true orientations, which is
      the one real-well orientation number this project can honestly report
- [ ] Stereonet fracture-set comparison vs expert picks
- [ ] Rows and figures in `docs/results.md`; reviewed by `geo-advisor`

## Notes / handoff
**Experiment 3 moved out on 2026-11-24.** The realism ablation is now part of
GE-0036, where it has a measured sim-to-real gap to be ablated against instead
of being a list of knobs with no target. It also no longer has to wait behind
this ticket's data problem, which is the real reason to split them:

**Blocked on data, not on work.** The only 16B file in hand is the DIPS LAS
(`Univ of Utah Forge 16B-78-32 TBFMI T3 TOH 6252-10914 DIPS Mar25 REV.las`) -
expert picks, no image. `docs/results.md` records it plainly: "There is no
overlay for 16B". So step one is data archaeology across GDR submission 1727
and its neighbours, and it may come back empty. Nothing else in the ticket can
start until it resolves.

**Why it is worth the archaeology.** 16B publishes both an apparent and a true
orientation for every pick, which is what let `docs/pick-conventions.md` prove
its convention. 16A does not, and GE-0026 established that its image's azimuth
reference cannot be recovered from the picks - so 16A orientation is at chance
and stays there. 16B is therefore the only route in the whole MVP to a
real-data orientation claim, which is half of the definition-of-done line
"beats the Hough baseline on the held-out FORGE well (pick F1 and orientation
error)".

**Expect the detection numbers to depend on the sim-to-real program.** 16B is
granite too, and is logged with a different tool (Thrubit), so the gap GE-0035
and GE-0036 are measuring applies here at least as strongly. Run this after
them, or the cross-well row measures the gap rather than the generalisation.
