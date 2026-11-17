---
id: GE-0010
title: Check that expert picks line up with the FMI images (week-1 gate)
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0008, GE-0009, GE-0012]
branch: ge-0010-alignment-check
---
## Goal
Prove the real data is usable before building anything else: picks drawn as sinusoids sit on the image features.

## Acceptance criteria
- [x] Script in `experiments/` plots expert picks as sinusoids over FMI image strips for several intervals of 16A (16B publishes no image: see notes)
- [x] If picks are offset, a constant depth shift per well is fitted and applied by the loader, with its value documented
- [x] Findings, figures and any shift written to `docs/results.md`
- [x] Steven signs off the gate in this ticket's notes before Phase 2 starts

## Notes / handoff

**For Steven: this is the gate decision to sign off.** The data is usable on
depth and unproven on azimuth. Phase 2 is already built on the depth half;
nothing downstream should quote an orientation as validated against the image
until the azimuth question below is closed.

### What was found

1. **The archive publishes the FMI twice, and the obvious file is not an
   image.** `Forge 16A 78-32 TBEI image log with calibrated caliper
   arms_DLIS.dlis`, the one that unpacks directly and that GE-0008 was
   verified against, holds `TBEI3_IMAGE`: 156 numbers per depth in *button*
   order - twelve (pad, section) blocks of six upper-row buttons, a dead
   column and six lower-row buttons - with section gain switched
   automatically while logging. Scoring picks against it comes out at chance
   for every azimuth convention, because its columns are not an azimuth axis.
   The image the picks were made on is a zip inside that zip:
   `Processed Deliverables/...Processed_Image_Final.zip` ->
   `...TBFMI_5040-10870ft_Processed_Image.dlis` (3.2 GB), whose
   `TB_IMAGE_DYNAMIC_FINAL` is 360 columns of one degree with the survey and
   calipers in the same frame. `uv run python -m dipnet.io.forge` does the
   double extraction.

2. **Depth alignment passes; no shift is applied.** Over 286 scorable picks
   the trace contrast peaks at +0.15 m with t = +3.8, but the peak is a broad
   hump: every shift from -0.18 to +0.19 m scores within one standard error of
   it, so zero is inside the interval and the loaders are left alone. Applying
   +0.15 m would be moving every pick by noise.

3. **Azimuth is not confirmed by the image.** Turning each sinusoid half a
   turn scores the same (t = -1.0). The same measurement recovers the azimuth
   on synthetic strips with planted traces (t = +7.0 over 46 traces), so the
   null is about the real image, not the method.

### Left to do (worth its own ticket)

Why the azimuth does not register, in the order worth trying:

- the processed image may be highside-referenced, needing `TBEI_RB` applied
  before a north-referenced attitude can be drawn on it (the channel is read
  and carried on `Survey` already, unused);
- the trace may be thinner than the +/- 5 mm band scored, so a half-turn error
  still samples the same disturbed rock - a matched filter or a local dip scan
  would be sharper than a fixed band;
- the published azimuths may be offset by something other than half a turn,
  which a full phase sweep would show.

Also unresolved: **16B has no published image**, only the reinterpreted dip
log, so the cross-well half of this check cannot run until one is found. The
`...Manual_Dips.las` in the 16A archive is a second, independent 16A pick set
(SLB's own, in 16B's format) that nothing uses yet.

### Gate decision (Steven, 2026-11-17)

**Signed off on depth; the azimuth half is explicitly not signed off.**

Depth is the half Phase 2 is built on and it is confirmed: 893 of 893 published
picks fall inside the image, conductive picks land on anomalously conductive
pixels and resistive on resistive, with the contrast peaking at a shift of
+0.150 m (t = +3.8 across 286 scored picks) and falling to nothing by half a
metre either side. Zero is inside the one-standard-error interval
(-0.180 to +0.190 m), so no shift is applied - applying +0.150 m would be
moving every pick by noise. That interval is itself a measurement the depth
tolerance has to respect, and GE-0029 takes it up.

Azimuth is carried by **GE-0026**, which is the next ticket worked. Until it
closes, nothing downstream quotes an orientation as validated against the
image. The three candidates and their order are in "Left to do" above and in
GE-0026's own notes; GE-0028 has since added a fourth piece of evidence worth
reading alongside them - measured in the correct frame, the Hough baseline
recovers 0.000 of the fixture window's orientations within 20 degrees, so the
image-azimuth question and the baseline's orientation null are plausibly the
same question.
