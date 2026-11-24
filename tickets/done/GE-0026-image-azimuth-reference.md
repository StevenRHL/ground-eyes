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
- [x] The trace-contrast measurement is extended with a full phase sweep (not just the half-turn control) and a scan over the hole's relative bearing, and the result recorded in `docs/results.md`
- [ ] The processed image's azimuth reference is established (north, highside, or tool) and passed explicitly by every reader, replacing `AzimuthReference.UNKNOWN`
      - **Not met, and not achievable from this image.** Closed on 2026-11-24
        on the ticket's Goal ("...or find out why they do not"), per the
        recommendation in the handoff below. The box stays unticked rather than
        reworded, because MVP.md section 2 says a missed target is reported and
        never quietly changed. Every reader still passes
        `AzimuthReference.UNKNOWN`, which is the honest value; the consequence
        is carried in `docs/pick-conventions.md` and in every row that reports
        a real-well orientation.
- [x] `docs/pick-conventions.md` is updated with whatever the image says, including the case where it disagrees with the 16B-derived convention (the overlay wins)
- [x] If the measurement itself is the limit rather than the data, a sharper one (matched filter along the trace, or a local dip scan) is tried and reported either way

## Notes / handoff

**Three of the four criteria are met. The second is not, and it is not
something more work on this ticket would fix - the measurement came back
negative.** It is left unticked rather than reworded; what to do about it is
Steven's call (see "The open question" below).

### What was built

- `dipnet.eval.azimuth` (new): sweeps every candidate reading of an image's
  azimuth axis - three references for column zero (north, highside, tool),
  both handednesses, 360 one-degree offsets, two kernels. `configs/azimuth.yaml`
  holds every knob; the scoring itself is `configs/alignment.yaml` unchanged,
  so this and the GE-0010 null it follows up measure the same picks the same
  way (there is a test pinning the boxcar kernel to GE-0010's scorer).
- `experiments/04_azimuth_reference.py`: runs it on real 16A, writes
  `docs/figures/azimuth-sweep.png`, `docs/figures/azimuth-overlay.png` and the
  finding into `docs/results.md`. About 3 minutes; deterministic on the real
  data (the seed only drives the synthetic control).
- 44 tests in `modules/dipnet/tests/test_azimuth.py`.

### What it found

The reference cannot be established from these picks on this image. The useful
part is *why*, and three of the four loose ends GE-0010 left are now closed:

1. **GE-0010's half-turn control was not a control.** `TBEI_RB` over the picked
   interval runs 148-234 degrees, median 188 - so half a turn is, to within 8
   degrees, exactly the highside-to-tool rotation. A flat result there is what
   success looks like if the reader had the wrong one of those two, so it was
   never evidence either way.
2. **A reference is not a constant offset.** At 69 degrees of deviation the
   north and highside maps drift apart by up to 27 degrees over a turn, so
   north had to be built as a non-linear map, not a rotation. That is
   `radial_angles_deg`, and it is the one place that knows the difference.
3. **The sharper kernel removes the peaks rather than sharpening them**, which
   diagnoses what the boxcar was seeing: a depth pedestal. The depths are
   confirmed, so a trace through the right depth collects the disturbed rock
   around it at *any* phase, and every offset scores positively.
4. **The picks do not agree with each other.** Best agreement of any candidate
   is 0.11 against the 0.06 expected from no information at all; no Rayleigh p
   approaches 0.01. This is the statistic no search can inflate, and it is the
   clearest form of the answer.

The same sweep recovers a planted +73 degree rotation and the handedness on
synthetic strips, so the limit is the data, not the method.

### The open question (for Steven)

GE-0018 was made to depend on this ticket so that no orientation would be
reported before the image's reference was known. The finding changes the shape
of that dependency rather than blocking it: **the orientation numbers were
never measured against the image.** They are measured against the published
picks, which is what MVP.md section 6.5 asks for, and GE-0010 already confirmed
the depths those picks sit at. What stays unearned is only the separate claim
"the picks are drawn correctly on the image", and that claim is not an input to
GE-0018.

So the recommendation is: accept this ticket on its Goal ("...or find out why
they do not"), strike or reword criterion 2 to match what is now known to be
achievable, and let GE-0018 proceed carrying the caveat that is already written
into `docs/pick-conventions.md`. The alternative - holding GE-0018 until the
reference is established - holds it on something this evidence says will not
arrive from this image.

### If someone does want to push further

Not a sharper version of this measurement; a different population. The dips
scored here are 20-70 degrees, and this is granite whose fractures are mostly
steeper, so the test rests on the smallest and least sinusoidal part of the
log. The near-vertical features, or 16B once an image product for it is
located, would be a new experiment. Worth its own ticket, not a reopening of
this one.
