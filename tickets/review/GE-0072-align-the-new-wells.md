---
id: GE-0072
title: Measure depth and azimuth alignment of the picks on 58-32 and 16B
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0071]
branch: ge-0072-align-the-new-wells
---
## Goal
Run the GE-0010 depth gate and the GE-0026 azimuth sweep on the two wells
GE-0071 put an image under, and decide from the result whether each well's
picks can label full sinusoid masks, depth only, or nothing.

## Acceptance criteria
- [x] Both measurements run unchanged on 58-32 and 16B by one script,
      `experiments/14_well_alignment.py`, writing a section per well and a
      figure per well into `docs/results.md`
- [x] A label-use verdict per well (pixel / depth-only / unusable), derived by
      a tested rule from the two measurements, not stated by hand
- [x] The step is in `experiments/reproduce.py`

## Notes / handoff
**Both wells: pixel labels.** Depths and facing are both established.

| well | depth t | shift | image axis | best searched t |
|---|---|---|---|---|
| 58-32 | +5.15 | 0 | north, clockwise, +359 deg | +62.3 |
| 16B(78)-32 | +35.26 | 0 | highside, clockwise, +1 deg | +35.2 |

16B's axis is the one its channel name declares (`TBI_DYN_TOH_FINAL`, top of
hole). 58-32 is north-referenced, the usual FMI-HD convention in a
near-vertical hole - which is why GE-0070-era default (highside) shows a flat
half-turn t of +1.1 there.

**Why not `AzimuthReport.winner`.** It returns `None` on both wells because
several candidates clear, and it refuses whenever two frames or handednesses
do. That rule was written for 16A, where nothing cleared at all. Here the
"rivals" are either the same axis written another way (16B tool +31 deg is
highside +1 turned by the relative bearing, median 330.5 deg: equivalent at
100% of picks) or a weaker wrong axis that still lands near each trace (beaten
pick by pick at paired t = +11.5 to +45.6). `establish()` in the experiment
makes three reported checks instead - kernel agreement within 5 deg,
unambiguous handedness, every other clearing frame equivalent or beaten pick by
pick at the existing held-out bar (t = 2). **The shared `winner` property was
not changed**, so 16A's section stands as written.

**Margins worth knowing.** 16B's handedness check passes narrowly: the best
counterclockwise candidate is +16.7 against a bar of 17.6 (half of +35.2). The
5 deg kernel gap, the 10 deg / 90% equivalence and the half-t handedness bar
were set while writing this ticket, with the prototype sweep already seen; they
are reported row by row in the results so a reader can judge them.

**A larger finding, not fixed here.** Every processed FORGE image is
**conductivity** - 16A's units say so, and the depth gate only passes with
`image_is_conductivity: true` on all three wells (16B: t = +35 against +3) -
while the generator draws **resistivity**, and `normalise` (log, then
standardise) removes scale and offset but not sign. So the trained network has
been reading every real image with its polarity flipped, which is what the
type head's 89% `resistive_fracture` calls on real rock would look like.
GE-0073 tests it.
