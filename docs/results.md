# Results

<!-- Rows are written by scripts in `experiments/` through
     `dipnet.eval.results.record_result`. Do not edit the table by hand:
     MVP.md section 11 requires every number here to come from a run. -->

Every figure in this file was produced by a script in `experiments/` and can be
reproduced from its config and seed. A metric shown as `n/a` was not measurable
for that run, which is not the same as zero.

**Caveat carried through all of it:** the FORGE wells are in crystalline
granite at a geothermal site, not a sedimentary oil reservoir, and neither well
contains a single bed-boundary pick (see `docs/pick-conventions.md`).

## Summary

<!-- results-table -->
| run | well | frame | tolerance (m) | precision | recall | F1 | orientation within 10 deg | orientation median (deg) | orientation P90 (deg) | type accuracy | ECE | matched / expert |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01-hough-synthetic | synthetic | borehole | 0.2 | 0.613 | 0.906 | 0.731 | 0.552 | 6.6 | 80.4 | 0.414 | 0.089 | 87 / 96 |

<!-- results-detail -->

### 16A(78)-32 pick alignment

The week-1 gate (MVP.md section 4): can the published picks and the real image
be used together at all?

**Which image.** Well 16A(78)-32 publishes its through-bit FMI twice. The file that
unpacks straight out of the archive is the raw button log: its `TBEI3_IMAGE`
channel holds 156 numbers per depth in button order - twelve (pad, section)
blocks of six upper-row buttons, a dead column and six lower-row buttons - with
section gain switched automatically while logging. Treating those columns as an
azimuth axis finds nothing, because they are not one. The image used here is
the processed deliverable nested two zips deep inside the same archive
(`dipnet.io.forge`), whose `TB_IMAGE_DYNAMIC_FINAL` channel is 360 columns of one
degree, over 601-3320 m with 51% pad coverage.

**What was measured.** 893 of the 893 published picks fall
inside the image. Of those, 286 have a stated contrast and a dip
in the scored range; each was rotated into the borehole frame using the
deviation and azimuth logged alongside the image, drawn as a sinusoid, and
scored by the mean rank of the pixels it passes through, signed by the contrast
the pick claims (`dipnet.eval.alignment`, `configs/alignment.yaml`).

| quantity | value |
|---|---|
| picks scored | 286 |
| fitted depth shift | +0.150 m |
| shifts within one standard error of the peak | -0.180 to +0.190 m |
| mean trace contrast at that shift | +0.0217 +/- 0.0057 |
| mean trace contrast at zero shift | +0.0175 |
| t (contrast vs no alignment) | +3.79 |
| t (contrast vs half-turn control) | -0.95 |
| trace tolerance | +/- 5 mm |

**Depth: the gate passes.** Conductive picks land on anomalously conductive
pixels and resistive picks on anomalously resistive ones, with the contrast
peaking at a shift of +0.150 m (t = +3.8 across picks) and
falling to nothing by half a metre either side. The peak is a broad hump
rather than a spike: every shift from -0.180 to +0.190 m
scores within one standard error of it. So no depth shift is applied by the loader: zero is inside that interval, and moving every pick by what the curve cannot distinguish from noise would be inventing precision.

**The measurement can see azimuth when it is there.** Run unchanged over
46 planted traces on synthetic strips, where the answer is
known, it recovers both the depth (t = +5.6) and the azimuth
against the same half-turn control (t = +7.0). So a null on
the real image is a statement about the real image, not about the method.

**Azimuth: not confirmed, and that is the finding.** Turning each sinusoid half
a turn in azimuth - which keeps every depth it passes through and destroys only
which way it faces - scores the same (t = -1.0). So this image can
confirm that the picks are at the right depths, and cannot yet confirm that
they face the right way. The azimuth convention in `docs/pick-conventions.md`
therefore still rests on the 16B log's internal consistency, not on the image,
and the image's own azimuth reference stays `unknown` in the reader rather than
being assumed to be north.

**Well 16B.** There is no overlay for 16B: its published dataset is the
reinterpreted dip log only, with no image product, so the second half of this
check cannot be run until one is located.

![Picks over the image](figures/pick-alignment-overlay.png)

![Depth shift and azimuth control](figures/pick-alignment-shift.png)

_Run 2026-11-16._

### 01-hough-synthetic

Well synthetic. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.563 | 0.833 | 0.672 | 80 / 96 |
| 0.15 | 0.606 | 0.896 | 0.723 | 86 / 96 |
| 0.2 | 0.613 | 0.906 | 0.731 | 87 / 96 |
| 0.3 | 0.620 | 0.917 | 0.739 | 88 / 96 |
| 0.5 | 0.634 | 0.938 | 0.756 | 90 / 96 |
| 1 | 0.655 | 0.969 | 0.782 | 93 / 96 |

Orientation error: median 6.6 deg, P90 80.4 deg over 87 matched pick(s).

Share of matched picks by orientation tolerance: 0.425 within 5 deg, 0.552 within 10 deg, 0.586 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.089.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 11 | 0 | 0 |
| conductive_fracture | 0 | 36 | 0 | 0 |
| resistive_fracture | 0 | 18 | 0 | 0 |
| induced_fracture | 0 | 22 | 0 | 0 |

_Run 2026-11-22._

Classical edge + Hough baseline on synthetic strips, where the ground truth is
exact. This is the number the model has to beat.

Two things to read carefully. The baseline assigns every pick the same class,
because a Hough transform over sinusoid space finds *where* a planar feature is
and not *what kind* it is; its type accuracy is therefore the prevalence of
that class, not a capability. Its confidence is vote strength relative to the
strongest vote in the strip, which is a score and not a calibrated
probability, so the ECE column says what it is worth rather than how well
calibrated it is.

![Hough baseline](figures/hough-baseline.png)

### depth matching tolerance

The tolerance a predicted pick has to land inside to count as finding an expert pick, measured rather than inherited (GE-0029).

**Chosen: +/- 0.2 m.** 0.2 m is the smallest tolerance at or above the 0.19 m depth registration uncertainty GE-0010 measured that keeps 90% of the reference recall on every population; 0.1 m did not.

Matching is one-to-one and globally nearest-first, so no prediction is ever credited twice and the counts below are sound at every tolerance. What a wide tolerance costs is *attribution*: when several expert picks sit inside it, which one a prediction is paired to is decided by centimetres of depth, and the orientation and class figures are then computed against whichever neighbour won. That is why the orientation shares are swept alongside the counts.

**How close together the picks sit.** The population the tolerance has to be chosen against: a tolerance wider than the gaps between the picks being matched is ambiguous, not lenient. The last column counts pairs that both fall inside one prediction's window at the chosen tolerance, which is the ambiguous case itself.

| population | consecutive pairs | median gap (m) | smallest gap (m) | pairs closer than 0.3 m | pairs closer than 0.2 m | pairs inside one prediction's 0.2 m window |
|---|---|---|---|---|---|---|
| fixture | 30 | 0.143 | 0.020 | 28 (0.93) | 23 (0.77) | 29 |
| synthetic-6 | 41 | 0.167 | 0.000 | 32 (0.78) | 25 (0.61) | 36 |
| synthetic-12 | 95 | 0.112 | 0.000 | 75 (0.79) | 63 (0.66) | 83 |

**The sweep.** Every tolerance in `configs/eval.yaml` (0.1, 0.15, 0.2, 0.3, 0.5, 1 m), scored through `dipnet.eval`. Orientation figures are measured at the matching of that row, so each row is what the headline would have said at that tolerance.

_fixture_ - Hough baseline over the committed 3226-3231 m window of real 16A FMI, scored against the published picks inside it, rotated into the borehole frame.

| tolerance (m) | precision | recall | F1 | matched / expert | within 5 deg | within 10 deg | within 20 deg | orientation median (deg) |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.463 | 0.613 | 0.528 | 19 / 31 | 0.000 | 0.000 | 0.000 | 80.7 |
| 0.15 | 0.488 | 0.645 | 0.556 | 20 / 31 | 0.000 | 0.000 | 0.000 | 77.6 |
| 0.2 | 0.488 | 0.645 | 0.556 | 20 / 31 | 0.000 | 0.000 | 0.000 | 77.6 |
| 0.3 | 0.537 | 0.710 | 0.611 | 22 / 31 | 0.000 | 0.000 | 0.000 | 74.3 |
| 0.5 | 0.561 | 0.742 | 0.639 | 23 / 31 | 0.000 | 0.000 | 0.000 | 74.2 |
| 1 | 0.610 | 0.806 | 0.694 | 25 / 31 | 0.000 | 0.000 | 0.000 | 74.2 |

_synthetic-6_ - The same baseline over 6 synthetic strips at seed 0, where the truth is exact and registered by construction.

| tolerance (m) | precision | recall | F1 | matched / expert | within 5 deg | within 10 deg | within 20 deg | orientation median (deg) |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.521 | 0.905 | 0.661 | 38 / 42 | 0.395 | 0.579 | 0.658 | 6.1 |
| 0.15 | 0.562 | 0.976 | 0.713 | 41 / 42 | 0.366 | 0.537 | 0.610 | 6.8 |
| 0.2 | 0.562 | 0.976 | 0.713 | 41 / 42 | 0.366 | 0.537 | 0.610 | 6.8 |
| 0.3 | 0.562 | 0.976 | 0.713 | 41 / 42 | 0.366 | 0.537 | 0.610 | 6.8 |
| 0.5 | 0.562 | 0.976 | 0.713 | 41 / 42 | 0.366 | 0.537 | 0.610 | 6.8 |
| 1 | 0.575 | 1.000 | 0.730 | 42 / 42 | 0.357 | 0.524 | 0.595 | 7.6 |

_synthetic-12_ - The same baseline over 12 synthetic strips at seed 0, where the truth is exact and registered by construction.

| tolerance (m) | precision | recall | F1 | matched / expert | within 5 deg | within 10 deg | within 20 deg | orientation median (deg) |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.563 | 0.833 | 0.672 | 80 / 96 | 0.463 | 0.600 | 0.637 | 5.9 |
| 0.15 | 0.606 | 0.896 | 0.723 | 86 / 96 | 0.430 | 0.558 | 0.593 | 6.5 |
| 0.2 | 0.613 | 0.906 | 0.731 | 87 / 96 | 0.425 | 0.552 | 0.586 | 6.6 |
| 0.3 | 0.620 | 0.917 | 0.739 | 88 / 96 | 0.420 | 0.545 | 0.580 | 6.7 |
| 0.5 | 0.634 | 0.938 | 0.756 | 90 / 96 | 0.411 | 0.533 | 0.567 | 7.6 |
| 1 | 0.655 | 0.969 | 0.782 | 93 / 96 | 0.398 | 0.516 | 0.548 | 8.8 |

**What survives the tightening.** Recall at each tolerance as a share of recall at the inherited 0.3 m headline. A tolerance has to keep 90% of it on every population; on the real fixture it also has to sit at or above the 0.19 m depth registration uncertainty GE-0010 measured, because below that a rejected pair says more about the alignment of the log to the image than about the prediction.

| tolerance (m) | fixture | synthetic-6 | synthetic-12 | verdict |
|---|---|---|---|---|
| 0.1 | 0.86 x | 0.93 | 0.91 | recall lost |
| 0.15 | 0.91 | 1.00 | 0.98 | below registration floor |
| 0.2 | 0.91 | 1.00 | 0.99 | survives **<- chosen** |
| 0.3 | 1.00 | 1.00 | 1.00 | survives |
| 0.5 | 1.05 | 1.00 | 1.02 | survives |
| 1 | 1.14 | 1.02 | 1.06 | survives |

Produced by `experiments/03_depth_tolerance.py`. The chosen value is carried in `configs/eval.yaml` as `headline_tolerance_m`; this script measures it and does not write it, so the measurement can be re-run against the config it produced.

_Run 2026-11-22._

### 16A(78)-32 image azimuth reference

The half of the week-1 gate GE-0010 left open: do the published picks face the
right way on the real image, and what is the image's azimuth axis measured
from?

**Why GE-0010's control could not settle it.** Its control turned each sinusoid
half a turn. Over the picked interval of 16A(78)-32 the logged relative bearing
`TBEI_RB` runs 148 to 234 degrees, a median of 188 - so half a turn is, to
within 8 degrees, exactly the rotation between a highside-referenced axis and a
tool-referenced one. If the image is one and the reader assumes the other, that
"control" is a second near-correct hypothesis, and scoring the same as it is
what success looks like rather than what failure looks like. One alternative,
tested one way round, cannot tell those apart.

**What the file says.** Nothing. The processed deliverable carries
`BOREHOLE_AZIMUTH`, `BOREHOLE_DEVIATION` and `TBEI_RB`, so it holds everything
needed to orient an image, but no parameter declares which was applied. The
only two orientation knobs recorded are `TBEI_ROTATE = No` (no image phase
rotation) and `RB_OFFSET = 0` (no additional relative-bearing offset). So the
reference has to be measured, which is what follows.

**What was measured.** 288 picks - the same population GE-0010
scored, on the same terms from `configs/alignment.yaml` - against every
candidate reading of the axis: three references for column zero, both
handednesses, and all 360 one-degree offsets, under two
kernels (`configs/azimuth.yaml`, `dipnet.eval.azimuth`).

Two things the sweep does that the original measurement did not. A reference is
not a constant offset: an image is drawn by angle around the hole axis while a
compass bearing is a horizontal projection, and over a full turn at this well's
69 degrees of deviation the two drift apart by up to 27 degrees, so the north
hypothesis is a non-linear map rather than a rotation. And the matched kernel
scores the trace band minus two flanking bands, which answers to a local
anomaly and not to the centimetres of disturbed rock around a fracture that a
boxcar cannot tell from the fracture itself.

| frame | handedness | kernel | peak offset (deg) | t at peak | t vs half turn | t held out (each half) | pick agreement | Rayleigh p | clears |
|---|---|---|---|---|---|---|---|---|---|
| highside | clockwise | boxcar | +141 | +5.1 | +2.8 | +3.4 / +3.6 | 0.054 | 0.434 | no |
| tool | clockwise | boxcar | +287 | +4.7 | +2.3 | +2.2 / +2.4 | 0.081 | 0.148 | no |
| tool | counterclockwise | boxcar | +171 | +3.9 | +1.4 | +2.0 / +2.3 | 0.035 | 0.707 | no |
| north | counterclockwise | boxcar | +107 | +4.1 | +1.2 | +1.8 / +1.9 | 0.021 | 0.881 | no |
| highside | counterclockwise | boxcar | +354 | +4.1 | +0.8 | +1.8 / +2.2 | 0.070 | 0.245 | no |
| north | clockwise | boxcar | +206 | +4.6 | +2.6 | +1.7 / +3.0 | 0.105 | 0.040 | no |
| tool | clockwise | matched | +318 | +2.4 | +2.0 | +0.5 / +1.7 | 0.060 | 0.359 | no |
| highside | counterclockwise | matched | +63 | +2.7 | +2.5 | +0.3 / +1.7 | 0.105 | 0.041 | no |
| north | clockwise | matched | +206 | +2.0 | +1.9 | -0.8 / +0.9 | 0.025 | 0.834 | no |
| tool | counterclockwise | matched | +253 | +1.6 | +1.4 | -0.9 / -0.1 | 0.114 | 0.023 | no |
| highside | clockwise | matched | +169 | +2.1 | +2.2 | -1.7 / -1.2 | 0.020 | 0.890 | no |
| north | counterclockwise | matched | +191 | +1.6 | +3.1 | -1.9 / +0.9 | 0.061 | 0.339 | no |

Peaks are searched over 4320 trials,
so the searched t is an upper bound on the evidence and not a test. Two columns
are the tests. The held-out t fits the offset on half the picks and scores it on
the other half, where nothing is searched, in both directions of the split. The
last two go further: a boxcar score answers partly in depth, because a sinusoid
centred at the right depth crosses the disturbed rock around the pick whichever
way it faces, so every offset scores positively and a peak can sit on that
pedestal. Pick agreement is the mean resultant of the offsets the picks prefer
*individually* - taken from each one's first harmonic, which has no constant
term and so no pedestal to stand on - and the Rayleigh p is the chance of
seeing that much agreement from picks that carry no azimuthal information at
all. A candidate is called established only at a searched t of
+4, a held-out t of +2 on *both*
halves, and a Rayleigh p of 0.01 or less.

**The measurement finds a rotation when there is one.** Run unchanged over
46 planted traces on synthetic strips whose azimuths were
rotated by a known +73 degrees, it returns a peak at
+73 degrees (t = +7.1, held out
+5.2 and +4.8), and
rejects the mirrored axis. So the sweep recovers both the offset and the
handedness when they are there.

**The reference is still not established, and the sweep says why.** No
candidate clears all three thresholds. The strongest overall is highside, clockwise, +141 deg, at
a searched t of +5.1 with held-out halves of
+3.4 and +3.6.

Three things in the table matter more than that peak.

*The peaks are not frame-specific.* Every boxcar candidate peaks between
t = +3.9 and
+5.1 - all three references, both handednesses -
but at offsets scattered across the turn. A real reference would stand clearly
above its rivals; something that scores alike whichever way the trace is drawn
is not measuring which way the trace is drawn. That is the pedestal: these
picks' depths are confirmed (GE-0010), and a trace through the right depth
collects the disturbed rock around it at any phase.

*The sharper kernel removes the peaks instead of sharpening them.* The matched
filter, which beat the boxcar on the synthetic control, drops every real
candidate to a searched t of at most
+2.7 and held-out halves around zero. Taking
the pedestal away leaves nothing standing, which is what it means for the
pedestal to have been the whole signal.

*The picks do not agree with each other.* The best pick agreement of any
candidate is 0.114 (Rayleigh p =
0.02), against the 0.059
expected from picks carrying no azimuthal information at all. This is the test
no search can inflate, and it is the clearest statement available: the
individual picks have no shared opinion about which way the image faces.

So the limit is the image or the picks, not the measurement - the same sweep
recovers a planted +73 degrees on synthetic strips, and recovers
the handedness too. The reader keeps `AzimuthReference.UNKNOWN`, and no
orientation may be reported as validated against the image.

![Azimuth sweep](figures/azimuth-sweep.png)

![Picks under each reading of the axis](figures/azimuth-overlay.png)

_Run 2026-11-23._
