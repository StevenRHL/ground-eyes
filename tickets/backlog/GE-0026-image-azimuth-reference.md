---
id: GE-0026
title: Confirm what the 16A image azimuth is measured from
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0010]
branch: ge-0026-image-azimuth-reference
---
## Goal
Close the half of the week-1 gate that GE-0010 could not: show that the published picks face the right way on the image, or find out why they do not.

## Acceptance criteria
- [ ] The trace-contrast measurement is extended with a full phase sweep (not just the half-turn control) and a scan over the hole's relative bearing, and the result recorded in `docs/results.md`
- [ ] The processed image's azimuth reference is established (north, highside, or tool) and passed explicitly by every reader, replacing `AzimuthReference.UNKNOWN`
- [ ] `docs/pick-conventions.md` is updated with whatever the image says, including the case where it disagrees with the 16B-derived convention (the overlay wins)
- [ ] If the measurement itself is the limit rather than the data, a sharper one (matched filter along the trace, or a local dip scan) is tried and reported either way

## Notes / handoff
From the GE-0010 gate. Depth alignment is confirmed (t = +3.8 over 286 picks,
no shift applied); azimuth is not (half-turn control t = -1.0), while the same
measurement recovers azimuth on synthetic strips with planted traces
(t = +7.0 over 46). So the null is about the real image, not the method.

Three candidates, in the order worth trying:

1. **The image may be highside-referenced.** `TBEI_RB` is already read and
   carried on `Survey` but unused. A deviated hole makes highside and north
   differ by tens of degrees, which is exactly the size of error that would
   flatten this measurement.
2. **The scored band may be wider than the trace.** At +/- 5 mm with a feature
   a few millimetres wide in rock disturbed over centimetres, a half-turn
   error can still sample the same disturbed zone. A matched filter along the
   trace would be sharper.
3. **The offset may not be half a turn.** A full phase sweep would show it;
   the half-turn control only tests one alternative.

Nothing downstream should report an orientation as validated against the image
until this is closed. The orientation numbers themselves are still reportable -
they are measured against the published picks, which is what MVP.md section 6.5
asks for - but the claim "the picks are drawn correctly on the image" is not
yet earned.
