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

**Three model rows below are void, and the table cannot show it.** ADR 0003
decision 6 voids a synthetic row when the generator changes, and GE-0036
changed it twice. `07-model-synthetic`, `07-fit-and-accuracy` and
`06-ensemble-test` all describe a model trained on the by-eye generator -
fingerprint `a9f9c01d`, which `experiments/12_generator_probe.py` rebuilds and
a test pins (that string is the **config-only** digest the checkpoints
physically carry; GE-0059 widened the scheme to cover the generator's code too,
so the same configuration digests to `80b6fcadc779cd9a` today - the artefacts
on disk did not change, the way they are named did) - and nothing in the summary table marks them. Read them as history
until a retrain on the committed generator regenerates them. The real-data rows
beside them (`05-hough-real`, `05-edge-ransac-real`, `08-real-threshold`) are
not affected: the classical baselines never saw a generated strip, and
`08-real-threshold` reports a threshold fitted on real rock.

This notice has a lifetime. Whatever regenerates those three rows removes it,
which is why it is written here by hand rather than into
`dipnet.eval.results.results_header()` - that only ever writes a fresh
document.

**Every real image was read upside down before GE-0073, and some rows still
describe that.** The FORGE deliverables are conductivity; the generator draws
resistivity; `normalise` removes scale and offset but not sign. `read_fmi` now
converts (see `image polarity`). `05-model-real`, `08-real-threshold` and
`13-fitter-gates` were re-run on the corrected images. `06-ensemble-test` (void
anyway), `09-domain-gap`'s network responses and both `12-` probes read real
blocks the old way round and have not been: read them as describing a network
shown inverted contrast. The alignment sections are unaffected - on the 0-255
dynamic scale the conversion is a rank reversal, and they score ranks with the
polarity flipped to match.

**And `11-generator-fit`'s four fitted values were fitted through a defect
(GE-0058).** The generator was emitting its signed contrast field into
`FmiImage.image`, which is documented as resistivity and is log-scaled by
`dipnet.model.data.normalise`, so `log10(clip(values, 1e-3, None))` pinned
**64.8%** of live synthetic pixels to the floor on average - 18.8% to 99.1%
per strip - against **0.000%** on real 16A. Those knobs were chosen to match
texture statistics measured on strips that were largely flat, and the clearest
evidence that it mattered is that fixing the emission alone, on the same
committed knobs, moved `gradient p50` from 3.3x too small to 2.2x too large.

So read the fitted *values* in that row as compensation rather than as
measurements of rock, and its 7-of-8 closure as a statement about the clipped
population. The row is not deleted - the search it describes ran as reported -
and re-fitting is a generator change that needs GE-0049's probe gate, so
GE-0058 marked it rather than re-fitting it. `09-domain-gap` below is
re-measured and current.

## Summary

<!-- results-table -->
| run | well | frame | tolerance (m) | precision | recall | F1 | orientation within 10 deg | orientation median (deg) | orientation P90 (deg) | type accuracy | ECE | matched / expert |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01-hough-synthetic | synthetic | borehole | 0.2 | 0.509 | 0.885 | 0.646 | 0.376 | 29.7 | 79.8 | 0.541 | 0.258 | 85 / 96 |
| 05-edge-ransac-real | 16A(78)-32 | borehole | 0.2 | 0.110 | 0.479 | 0.179 | 0.034 | 61.4 | 85.1 | 0.000 | 0.055 | 58 / 121 |
| 05-hough-real | 16A(78)-32 | borehole | 0.2 | 0.050 | 0.843 | 0.095 | 0.029 | 60.8 | 83.1 | 0.412 | 0.699 | 102 / 121 |
| 05-model-real | 16A(78)-32 | borehole | 0.2 | 0.172 | 0.339 | 0.228 | 0.024 | 64.7 | 85.4 | 0.463 | 0.077 | 41 / 121 |
| 06-ensemble-test | 16A(78)-32 | borehole | 0.2 | 0.113 | 0.925 | 0.202 | 0.000 | 61.2 | 85.7 | 0.407 | 0.093 | 86 / 93 |
| 07-model-synthetic | synthetic | borehole | 0.2 | 1.000 | 0.599 | 0.749 | 0.900 | 1.1 | 7.1 | 0.760 | 0.710 | 100 / 167 |
| 08-real-threshold | 16A(78)-32 | borehole | 0.2 | 0.144 | 0.453 | 0.218 | 0.000 | 53.5 | 76.2 | 0.417 | 0.055 | 24 / 53 |
| 13-fitter-gates | 16A(78)-32 | borehole | 0.2 | 0.144 | 0.453 | 0.218 | 0.000 | 53.5 | 76.2 | 0.417 | 0.055 | 24 / 53 |
| 16-edge-ransac-16b | 16B(78)-32 | borehole | 0.2 | 0.342 | 0.341 | 0.342 | 0.034 | 53.1 | 84.2 | 0.000 | 0.291 | 118 / 346 |
| 16-finetuned-16a | 16A(78)-32 | borehole | 0.2 | 0.238 | 0.281 | 0.258 | 0.000 | 67.3 | 83.5 | 0.647 | 0.091 | 34 / 121 |
| 16-finetuned-16b | 16B(78)-32 | borehole | 0.2 | 0.528 | 0.604 | 0.563 | 0.234 | 25.3 | 76.6 | 0.952 | 0.393 | 209 / 346 |
| 16-finetuned-pixelcut-16a | 16A(78)-32 | borehole | 0.2 | 0.080 | 0.826 | 0.146 | 0.020 | 63.1 | 87.2 | 0.520 | 0.011 | 100 / 121 |
| 16-finetuned-pixelcut-16b | 16B(78)-32 | borehole | 0.2 | 0.152 | 0.945 | 0.262 | 0.318 | 22.4 | 74.7 | 0.914 | 0.088 | 327 / 346 |
| 16-hough-16b | 16B(78)-32 | borehole | 0.2 | 0.129 | 0.893 | 0.225 | 0.074 | 40.9 | 79.5 | 0.929 | 0.629 | 309 / 346 |
| 16-synthetic-16b | 16B(78)-32 | borehole | 0.2 | 0.342 | 0.564 | 0.426 | 0.021 | 49.2 | 82.0 | 0.913 | 0.262 | 195 / 346 |
| 17-finetuned-calibrated-16b | 16B(78)-32 | borehole | 0.2 | 0.528 | 0.604 | 0.563 | 0.234 | 25.3 | 76.6 | 0.952 | 0.120 | 209 / 346 |
| 17-finetuned-raw-16b | 16B(78)-32 | borehole | 0.2 | 0.528 | 0.604 | 0.563 | 0.234 | 25.3 | 76.6 | 0.952 | 0.393 | 209 / 346 |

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

### 06-ensemble-test

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.086 | 0.699 | 0.153 | 65 / 93 |
| 0.15 | 0.109 | 0.892 | 0.195 | 83 / 93 |
| 0.2 | 0.113 | 0.925 | 0.202 | 86 / 93 |
| 0.3 | 0.113 | 0.925 | 0.202 | 86 / 93 |
| 0.5 | 0.120 | 0.978 | 0.214 | 91 / 93 |
| 1 | 0.120 | 0.978 | 0.214 | 91 / 93 |

Orientation error: median 61.2 deg, P90 85.7 deg over 86 matched pick(s).

Share of matched picks by orientation tolerance: 0.000 within 5 deg, 0.000 within 10 deg, 0.012 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.093.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 33 | 20 | 0 |
| resistive_fracture | 0 | 13 | 2 | 0 |
| induced_fracture | 0 | 14 | 4 | 0 |

_Run 2026-11-23._

Ensemble confidence from disagreement, calibrated, and what it buys.

**The ensemble.** 5 members, seeds 0, 1, 2, 3, 4,
each trained on synthetic strips alone with its own initialisation and its own
stream of generated data. Each member segments a block, each member's mask is
fitted separately, and the picks are grouped by depth into candidates. A
candidate's raw score is how many members found it times a decaying function of
how far apart their fitted orientations are - both forms of disagreement
(`dipnet.model.ensemble`). A pick one member found very precisely scores low,
which is the point: one model's opinion with nothing to disagree with it is not
confidence.

**Calibration, on the fine-tune block only.** The map from score to probability
is isotonic regression fitted on 1800-1900 m of 16A(78)-32 and nowhere
else (`configs/splits.yaml`). "Correct" means matched to an expert pick at the
headline depth tolerance. It deliberately excludes getting the orientation
right: GE-0018 measured real-data orientation at chance for every predictor
tried, so a label requiring it would be almost all zeros and would calibrate
the confidence against noise.

Expected calibration error on the fitting block: **0.090
raw, 0.000 calibrated.** The second number
is in-sample by construction and is not evidence the confidence transfers - it
says the curve was fitted, nothing more.

| confidence | picks | mean confidence | accuracy | gap |
|---|---|---|---|---|
| 0.0-0.1 | 67 | 0.075 | 0.119 | 0.044 |
| 0.1-0.2 | 194 | 0.149 | 0.124 | 0.025 |
| 0.2-0.3 | 125 | 0.238 | 0.096 | 0.142 |
| 0.3-0.4 | 34 | 0.341 | 0.118 | 0.224 |
| 0.4-0.5 | 9 | 0.450 | 0.222 | 0.228 |
| 0.5-0.6 | 8 | 0.543 | 0.125 | 0.418 |
| 0.6-0.7 | 1 | 0.625 | 0.000 | 0.625 |

**Experiment 7: the review queue.** The calibrated confidence applied to
80 test blocks, which the calibrator never saw. Reviewing nothing
leaves an error rate of 0.887 among
758 picks. No threshold halves that error rate while still keeping picks, so on this run the confidence does not yet buy a usable review queue - which is the honest reading of a model whose picks are mostly wrong at any confidence.

| sent to review | threshold | kept | error rate among kept |
|---|---|---|---|
| 0% | 0.000 | 758 | 0.887 |
| 99% | 0.250 | 4 | 1.000 |
| 100% | 0.250 | 0 | 0.000 |

**The table is this short because the confidences are.** Thresholds are taken at quantiles of the calibrated confidence, and only 6 of the 22 asked for come out distinct: the isotonic fit collapsed almost every pick onto a single probability, because on the fitting block there was nothing to separate them by. A review queue needs the confidence to *order* the picks, and this one does not yet - which is a sharper statement than a poor error rate, and the one to carry into GE-0021.

**The ensemble fills the depth axis rather than picking out of it.** Over the
test blocks it produced 758 candidates against 93
published picks, in 80 blocks of 2 m -
9.5 per block against the
10 that a 2 m block can hold at a
0.2 m grouping tolerance, or 95% of them. Each
member is already at the fitter's 40-feature ceiling in every block
(`configs/fit.yaml`), so there is a candidate in very nearly every depth slot
and recall is high for the same reason a prediction of "fracture everywhere" has
high recall. That is why the confidence matters here and why the review curve,
not the F1, is the result: detection is not doing the discriminating, so
whatever discriminating happens has to come from the score.

**What this does not show.** The members are 2,000-step runs of a network
GE-0016 left still improving, and GE-0018 measured this family of predictors at
chance on real-data orientation. So the numbers here describe the *machinery* -
that disagreement can be turned into a score, that the score can be calibrated,
that the calibrated score can drive a review queue - rather than a model worth
deploying. The shape of the curve is the result; its height is not yet.

![Reliability](figures/ensemble-reliability.png)

![Review queue](figures/ensemble-review-queue.png)

### 07-fit-and-accuracy

Whether the trained network is over- or underfitted, measured rather than assumed, and what its mask scores once it is read at the right threshold.

**Why this was not measurable before.** The training loop reported a training loss and nothing else. Over- and underfitting are both statements about the gap between seen and unseen data, and one curve cannot show a gap, so no checkpoint this project had produced could be called either. `dipnet.model.validate` adds a held-out stream whose seeds sit 1,000,000 past the training stream's - far enough that no run can reach them, which a test asserts as arithmetic over the configured run rather than as a comment.

| checkpoint | steps | best step | held-out F1 | precision | recall | IoU | threshold | type accuracy | seen - held-out loss | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| dipnet-synthetic | 24000 | 23000 | 0.718 | 0.900 | 0.597 | 0.560 | 0.93 | 0.694 | +0.040 | neither |
| ge0019-ensemble-0 (GE-0019) | 2000 | n/a | 0.596 | 0.735 | 0.501 | 0.424 | 0.94 | 0.683 | n/a | underfitting |

**The predecessor was underfitting, not overfitting.** Read at its own swept threshold of 0.94, on these same held-out strips, the GE-0019 member scores pixel F1 0.596 at precision 0.735 - so 0.718 against 0.596 is the like-for-like comparison, both models at their best cut.

Its *gap* is what settled which way it had missed. Measured over 24 strips either side at the untuned half the pipeline then used, it scored **0.312 on strips it had trained on against 0.370 on strips it had not**. A model that generalises *better* than it fits has memorised nothing, so there was nothing to regularise - the fix was more of the training it had stopped short of, and a threshold that matched the head it had grown. Those two figures are quoted at 0.5 and the table above at each model's swept threshold; mixing the two is what makes a threshold look like an improvement in the weights.

**This run.** 24,000 steps, keeping step 23000 on held-out pixel F1. Held-out loss 1.357 against 1.397 on strips the training stream does see - the same weights, the same mode, the same threshold, the same moment - a gap of +0.040 - inside the 0.05 that separates the two losses from their own sampling noise. The verdict is **neither**.

**Why the gap is measured that way.** The obvious comparison - the running training loss against the held-out one - is not like for like. The running loss is taken in training mode, batch by batch as the data arrives, from weights the pending step has not improved yet. All three biases push it upward, and so all three flatter the gap in the direction of "not overfitting", which is the one conclusion this measurement exists to be able to refuse. So a second fixed set is drawn from the training seeds and scored exactly as the held-out set is.

**What pixel F1 can actually award.** Not one. The generator draws traces a median of four pixels thick, so an otherwise exactly correct mask sitting a single row out of place scores 0.775 - and two rows out, 0.586. Meanwhile the fitter that consumes the mask accepts an inlier within 15 mm of its candidate sinusoid, about six pixels at the FMI's sampling, so a mask a pixel out everywhere is one it is entirely happy with. The underfitting bar is therefore 85% of that ceiling, 0.667, and not a fraction of one. The first version of this bar was 0.75 picked by eye, which sits almost *at* the ceiling: it would have demanded sub-pixel placement nothing downstream needs and called a good model underfitted forever.

**The threshold is half the result.** The on-feature head is trained with the rare class weighted up by about thirty (`dipnet.model.losses`), so its sigmoid is not a calibrated probability and a half is not its break-even point. Swept on held-out strips, this run's best cut is 0.93, where the mask scores precision 0.900 at recall 0.597. The sweep is fitted on synthetic strips whose labels are exact and never on a real well, and the chosen value is written into the checkpoint beside the weights it belongs to: a threshold is a property of how skewed one particular head came out, not of the image.

**The curve.** The first check, at step 500, scored held-out F1 0.446, and it kept climbing from there - which is what a run with steps left on the table looks like. It passed the predecessor's 0.596 at step 2000 and went on improving for the rest of the run. The seen and held-out curves move together throughout (1.396 against 1.360 at the end) and never diverge, so the extra steps bought generalisation and not memorisation.

**The width the real image actually has.** The generator draws 180 azimuth columns of two degrees; the processed 16A deliverable is 360 of one, and nothing resamples between them. A sinusoid spans the full turn either way, but its slope in pixels is halved, and a convolution sees slope. Scored on the same held-out strips regenerated at 360 columns, at the same threshold, the mask scores pixel F1 0.723 against 0.718 - a change of +0.005. So the sampling mismatch is not what stands between this model and the real well.

**What this does not show.** Pixel F1 is the mask, not the picks. The fitter groups thresholded pixels and fits a sinusoid through them, and its own error is on top of this; the pick-level numbers are the rows scored by `dipnet.eval`. And none of it touches the real-data orientation problem: GE-0026 measured this image's azimuth reference as unestablished, so the azimuth half of an orientation error on 16A is not addressable from the model side at any level of fit.

![Train against held-out](figures/fit-train-vs-validation.png)

![Threshold sweep](figures/fit-threshold-sweep.png)

_Run 2026-11-24._

### 07-model-synthetic

Well synthetic. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.930 | 0.557 | 0.697 | 93 / 167 |
| 0.15 | 0.980 | 0.587 | 0.734 | 98 / 167 |
| 0.2 | 1.000 | 0.599 | 0.749 | 100 / 167 |
| 0.3 | 1.000 | 0.599 | 0.749 | 100 / 167 |
| 0.5 | 1.000 | 0.599 | 0.749 | 100 / 167 |
| 1 | 1.000 | 0.599 | 0.749 | 100 / 167 |

Orientation error: median 1.1 deg, P90 7.1 deg over 100 matched pick(s).

Share of matched picks by orientation tolerance: 0.870 within 5 deg, 0.900 within 10 deg, 0.920 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.710.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 12 | 1 | 0 |
| conductive_fracture | 0 | 41 | 1 | 0 |
| resistive_fracture | 0 | 2 | 33 | 0 |
| induced_fracture | 0 | 8 | 0 | 2 |

_Run 2026-11-24._

The trained model's picks on held-out synthetic strips, scored by the same `dipnet.eval` and the same `configs/eval.yaml` as `01-hough-synthetic` - so the two rows are a comparison.

**Why synthetic is the right place for this row.** It is the only data where a pick's orientation can be checked at all: the planes are drawn onto the image, so their azimuth is known by construction. On the real well it is not - GE-0026 swept every reading of 16A's azimuth axis and established none of them - so a real-data orientation error carries an unmeasured rotation inside it and cannot be improved from the model side. This row is the model's orientation accuracy; the real-data rows are its depth accuracy.

**The mask behind it.** Held-out pixel F1 0.718 at precision 0.900 and recall 0.597, read at the swept threshold 0.93 (07-fit-and-accuracy). The fitter's own error sits on top of that, which is why this row is below the mask it is fitted to.

**Where the error that is left actually lives.** The network and the fitter are in series, so this row mixes two error sources and improving the wrong one is wasted work. Handing the same fitter the generator's *exact* class mask over the same strips removes the network from the chain:

| mask the fitter was given | precision | recall | F1 | within 5 deg |
|---|---|---|---|---|
| the model's, at 0.93 | 1.000 | 0.599 | 0.749 | 0.870 |
| the generator's, exact | 0.980 | 0.868 | 0.921 | 0.924 |

So the fitter can reach recall 0.868 when the mask is right, and reaches 0.599 on this one. **The remaining gap is the network's recall, not the fitter's gates** - it is missing whole features rather than mis-fitting the ones it finds, which the precision of 1.000 says directly. A sweep of the fitter's gates confirmed it: loosening the azimuth-span requirement from 120 to 90 degrees buys F1 0.749 to 0.775 and gives back orientation within 5 degrees, 0.870 to 0.864, because a sinusoid fitted to a shorter arc is less constrained in amplitude - exactly what that gate is there to prevent. `configs/fit.yaml` is therefore left alone; the next gain is in the network.

**Is the pixel-optimal threshold also pick-optimal?** Not automatically, and there is a reason to expect it not to be. The threshold is swept on pixel F1, while the number anyone reads is pick F1, and the fitter is asymmetric between the two errors it can be handed: it needs enough inliers spanning 120 degrees to constrain a sinusoid, so pixels missing from the middle of a trace it has already found cost it almost nothing, while a false trace costs it a whole wrong pick. That should favour a lower threshold than pixel F1 picks. So it is measured.

| threshold | pick precision | pick recall | pick F1 | within 10 deg |
|---|---|---|---|---|
| 0.73 | 0.840 | 0.629 | 0.719 | 0.886 |
| 0.83 | 0.936 | 0.617 | 0.744 | 0.893 |
| 0.93 (pixel-optimal) | 1.000 | 0.599 | 0.749 | 0.900 |
| 0.98 | 0.978 | 0.533 | 0.690 | 0.921 |

The pixel-optimal 0.93 is also the best of these at the pick level, so the cheap pixel sweep is choosing the right point and the threshold in the checkpoint stands.

### 10-type-identifiability

The best type accuracy `configs/synth.yaml` permits, whatever the network.

**The ceiling is 0.884.** So 11.6% of every type
accuracy this project reports on synthetic is a property of the generator and
not of the model, and no amount of training closes it.

| class | share of drawn features | best achievable recall |
|---|---|---|
| `conductive_fracture` | 0.510 | 0.965 |
| `induced_fracture` | 0.235 | 0.582 |
| `resistive_fracture` | 0.255 | 1.000 |

**Why nothing it draws is unlearnable.** `synth.generator.place` draws every feature
with `features.thickness_m`, `features.contrast`, `features.visible_fraction`
and `features.dip_deg` whatever its label, and the only route from the label to
the pixels is one line of `_draw_feature`:

```python
sign = 1.0 if draw.label == "resistive_fracture" else -1.0
```

Everything else comes from one distribution per strip rather than per class,
so a label the pixels do not distinguish cannot be recovered from them by any
amount of training. GE-0041 measured that happening: `bed_boundary` and
`conductive_fracture` came out **pixel-identically** - same polarity, same
thickness and contrast distributions, same dip range, same visibility,
differing in nothing but the integer written to `class_mask` - and that class
sat at 0.000 achievable recall, holding the ceiling at 0.771.

GE-0036 removed the class from `features.class_weights` instead of drawing it
as a bed, so the defect is gone by subtraction rather than by fix: every class
this generator still draws is one a classifier could in principle predict. The
machinery that would have drawn it - `features.class_thickness_m`, and
`separable_by_thickness` above - is still live and still measured, because a
sedimentary generator would need it the moment one is built.

**Where the remaining 11.6% sits.** In the two classes
that share a polarity and a dip range. Both `conductive_fracture` and
`induced_fracture` are drawn dark, and both are drawn over the 0-85 degrees
of `features.dip_deg`, so across that range their likelihoods differ only in
their priors and the Bayes-optimal answer is always the larger one. What saves
`induced_fracture` from `bed_boundary`'s fate is a second placement path the
others do not have:

```python
place("induced_fracture", induced.dip_deg, 1.0)  # 82-89.5 degrees, full visibility
```

Above `features.dip_deg`'s ceiling that band belongs to nothing else, so a
feature dipping past 85 degrees is labelled by its dip alone. Its
0.582 recall is exactly what it draws at 82 degrees or steeper:
the artefact path, which is 56.7% of its features, plus the
1.5% of its ordinary copies that happen to land in the
82-85 overlap. Nothing it draws shallower than that is recoverable at
all, which is why a class at weight 0.1 is separable while one at 0.15 was
not - an asymmetry the priors alone get backwards.

The same crossing is what costs `conductive_fracture` its last 3.5%:
between 82 and 85 degrees both induced paths are live, so the induced
density is the larger one there and those pixels are better explained as
induced.

**What this does to the published numbers.** Both read very differently
against a ceiling than against 1.0:

| row | reported type accuracy | share of the ceiling it reaches |
|---|---|---|
| `07-fit-and-accuracy` | 0.694 | 79% |
| `07-model-synthetic` | 0.760 | 86% |

Both of those rows were measured on the generator GE-0036 replaced, so ADR
0003 decision 6 voids them until a retrain regenerates them: the shares above
say what they *would* be worth against this ceiling, not what this generator's
model scores. The point that survives the void is the one GE-0041 made - that
neither number should ever be quoted against 1.0.

**What it does not say.** Nothing about real data. This is the ceiling on
*synthetic* strips, where the labels are exact; a real-data type accuracy has
this defect underneath it plus the sim-to-real gap on top, and GE-0035 found
the real-data class also moves with the threshold and the depth interval. And
it is a statement about the committed config: change `features.class_weights`,
or give a class its own thickness and contrast, and re-running this is how you
learn what the new ceiling is.

_Run 2026-11-25._

### 11-generator-fit

> **Fitted through a defect - read the values as compensation (GE-0058).** The
> generator was emitting its signed contrast field where `FmiImage.image` is
> documented as resistivity, so `normalise`'s `log10` pinned 64.8% of live
> synthetic pixels to its floor on average, against 0.000% on real 16A. These
> four knobs were fitted to statistics measured on largely flat strips. Fixing
> the emission alone, on these same values, moved `gradient p50` from 3.3x too
> small to 2.2x too large, and closed the two largest ranked targets
> (`contrast 8px` +2.77 to -0.15, `contrast 16px` +2.27 to -0.43) with no
> fitting. Re-fitting is a generator change and needs GE-0049's probe gate.

The generator's texture knobs moved to the values GE-0048's statistics ask for.
Fitted against 67 block(s) of real-58-32 and real-fine-tune -
never a 16A test depth, which this run does not load at all
(:mod:`dipnet.eval.populations`). Objective is the sum of squared standardised
differences over the 8 statistics in
`configs/synthfit.yaml`, and a statistic counts as matched inside
1 of the spread within real blocks themselves.

Total cost **21.81 to 2.70** over
79 evaluations.

| knob | committed | fitted | change |
|---|---|---|---|
| `artefacts.button_noise.sigma` | 0.04 | **0.02** | x0.50 |
| `background.fractal_amplitude` | 0.25 | **1.6** | x6.40 |
| `background.fractal_gain` | 0.5 | **0.6** | x1.20 |
| `background.fractal_lacunarity` | 2 | **2** | unchanged |

| statistic | real | synthetic, fitted | real - synthetic, in real's own spread | matched |
|---|---|---|---|---|
| gradient p50 | 0.090 | 0.018 | **+1.34** | **no** |
| gradient p90 | 0.565 | 0.595 | **-0.10** | yes |
| gradient p99 | 1.835 | 2.115 | **-0.34** | yes |
| contrast 4px | 0.323 | 0.297 | **+0.44** | yes |
| contrast 8px | 0.448 | 0.460 | **-0.18** | yes |
| contrast 16px | 0.596 | 0.651 | **-0.58** | yes |
| run length | 1.898 | 1.701 | **+0.45** | yes |
| spectrum slope | -1.573 | -1.556 | **-0.04** | yes |

**1 of 8 statistics will not come inside tolerance**, worst first: `gradient p50` at +1.34.

**Split-half stability** (ADR 0003 decision 4). Each half is the shallow or
deep half of *each* population, not of the pooled list: pooling would put all
of 58-32 on one side, so what came back would be the difference between two
wells rather than between two depths of the same rock.

| knob | fitted on shallow | fitted on deep | agree within |
|---|---|---|---|
| `artefacts.button_noise.sigma` | 0.02 | 0.02 | 0% |
| `background.fractal_amplitude` | 1.6 | 1.6 | 0% |
| `background.fractal_gain` | 0.6 | 0.6 | 0% |
| `background.fractal_lacunarity` | 2 | 2 | 0% |

**Knobs deliberately not fitted**, so a reader can tell a decision from an
oversight (ADR 0003 decisions 1 and 2):

- `artefacts.pad_gaps.pad_coverage`: The control. GE-0035's first write-up was generated pointing here and that was the error the control exists to catch; GE-0048 then measured 51% on 16A against 66% on 58-32, so there is no single real value to match anyway.
- `features.contrast`: GE-0048 measured the generator's strongest edges as already matching real rock - gradient p99 at -0.13 of the within-real spread, the smallest difference in the table. The gap is the background between the features, not the features. Moving this would chase a difference that is not there and change what the labels mean.
- `features.thickness_m`: Same reason, and it sets the scale the contrast statistic's 4 px window was chosen to match. Fitting the knob and the window together would be fitting the measurement to itself.

**What this does not do.** It trains nothing, so nothing here says the fitted
generator produces a better model - only that it produces more realistic
texture by the statistics that were measured. ADR 0003 decision 6 voids every
synthetic row until the baseline is re-run on the new generator.

_Run 2026-11-25._

### 01-hough-synthetic

Well synthetic. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.479 | 0.833 | 0.608 | 80 / 96 |
| 0.15 | 0.503 | 0.875 | 0.639 | 84 / 96 |
| 0.2 | 0.509 | 0.885 | 0.646 | 85 / 96 |
| 0.3 | 0.521 | 0.906 | 0.662 | 87 / 96 |
| 0.5 | 0.533 | 0.927 | 0.677 | 89 / 96 |
| 1 | 0.551 | 0.958 | 0.700 | 92 / 96 |

Orientation error: median 29.7 deg, P90 79.8 deg over 85 matched pick(s).

Share of matched picks by orientation tolerance: 0.282 within 5 deg, 0.376 within 10 deg, 0.424 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.258.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 46 | 0 | 0 |
| resistive_fracture | 0 | 16 | 0 | 0 |
| induced_fracture | 0 | 23 | 0 | 0 |

_Run 2026-11-25._

Classical edge + Hough baseline on synthetic strips, where the ground truth is
exact. This is the number the model has to beat.

Two things to read carefully. The baseline assigns every pick the same class,
because a Hough transform over sinusoid space finds *where* a planar feature is
and not *what kind* it is; its type accuracy is therefore the prevalence of
that class, not a capability. Its confidence is vote strength relative to the
strongest vote in the strip, which is a score and not a calibrated
probability, so the ECE column says what it is worth rather than how well
calibrated it is.

**The type accuracy column moved on this row without the baseline changing.**
It was 0.424 before GE-0036 stopped drawing `bed_boundary` and 0.541 after.
Nothing about the Hough transform is different: it still labels everything
`conductive_fracture`, and dropping a class redistributed that class's prior
from 0.433 to 0.510 of the drawn features. A baseline whose score is a
prevalence moves whenever the prevalence does, so the only safe comparison for
a model's type accuracy is against the ceiling in `10-type-identifiability` -
0.884 on this generator - and not against this column.

![Hough baseline](figures/hough-baseline.png)

### Split-half stability

| setting | F1 shallow (< 1848 m) | F1 deep (>= 1848 m) | gap |
|---|---|---|---|
| cap 5, dip 85 | 0.203 | 0.320 | 0.117 |
| cap 10, dip 85 | 0.200 | 0.311 | 0.111 |
| cap 20, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 40, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 80, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 200, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 5, dip 88 | 0.203 | 0.320 | 0.117 |
| cap 10, dip 88 | 0.200 | 0.311 | 0.111 |
| cap 20, dip 88 | 0.200 | 0.303 | 0.103 |
| cap 40, dip 88 | 0.200 | 0.303 | 0.103 |
| cap 80, dip 88 | 0.200 | 0.303 | 0.103 |
| cap 200, dip 88 | 0.200 | 0.303 | 0.103 |

### The same gates on the generator's exact mask

| setting | precision | recall | F1 | orientation within 10 deg |
|---|---|---|---|---|
| committed (cap 40, dip 85) | 0.980 | 0.868 | 0.921 | 0.959 |
| chosen (cap 10, dip 85) | 0.980 | 0.862 | 0.917 | 0.958 |

A real-data gain can be bought by loosening a gate until the fitter reports
more of a mask that is still wrong, which is why any changed value is re-scored
here on 24 held-out synthetic strips through
`experiments/07_fit_and_accuracy.py`'s `fitter_ceiling` - the generator's exact
class mask, where a wrong pick is unambiguous. Read this as the cost side of
the choice above.

**Orientation on 16A is not a result of this run.** GE-0026 swept every
candidate reading of this image's azimuth reference and established none, so the
azimuth half of every real-16A orientation number carries an unmeasured constant
rotation. The gates chosen here are chosen on the depth columns.

![Fitter gates on a real mask](figures/fitter-gates.png)

### Split-half stability

| setting | F1 shallow (< 1848 m) | F1 deep (>= 1848 m) | gap |
|---|---|---|---|
| cap 5, dip 85 | 0.203 | 0.320 | 0.117 |
| cap 10, dip 85 | 0.200 | 0.311 | 0.111 |
| cap 20, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 40, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 80, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 200, dip 85 | 0.200 | 0.303 | 0.103 |
| cap 5, dip 88 | 0.203 | 0.320 | 0.117 |
| cap 10, dip 88 | 0.200 | 0.311 | 0.111 |
| cap 20, dip 88 | 0.200 | 0.303 | 0.103 |
| cap 40, dip 88 | 0.200 | 0.303 | 0.103 |
| cap 80, dip 88 | 0.200 | 0.303 | 0.103 |
| cap 200, dip 88 | 0.200 | 0.303 | 0.103 |

### The same gates on the generator's exact mask

| setting | precision | recall | F1 | orientation within 10 deg |
|---|---|---|---|---|
| committed (cap 40, dip 85) | 0.980 | 0.868 | 0.921 | 0.959 |
| chosen (cap 20, dip 85) | 0.980 | 0.868 | 0.921 | 0.959 |

A real-data gain can be bought by loosening a gate until the fitter reports
more of a mask that is still wrong, which is why any changed value is re-scored
here on 24 held-out synthetic strips through
`experiments/07_fit_and_accuracy.py`'s `fitter_ceiling` - the generator's exact
class mask, where a wrong pick is unambiguous. Read this as the cost side of
the choice above.

**Orientation on 16A is not a result of this run.** GE-0026 swept every
candidate reading of this image's azimuth reference and established none, so the
azimuth half of every real-16A orientation number carries an unmeasured constant
rotation. The gates chosen here are chosen on the depth columns.

![Fitter gates on a real mask](figures/fitter-gates.png)

### 09-domain-gap

What a real FMI strip has that a generated one does not, measured on what the network is given.

**Why these statistics and not others.** The network sees what
`dipnet.model.data.normalise` returns: `log10`, then standardised by each
strip's own live pixels. So the mean and the variance of any two strips are
matched **by construction** and cannot be the gap. Pad coverage cannot be
either - 51% on fine-tune, 51% on test, 66% on 58-32, against the generator's 54% - and GE-0031
measured the 180-against-360 column mismatch at +0.005 pixel F1. What is left
is higher-order texture, which is exactly the part of `configs/synth.yaml` that
GE-0015 chose by eye. Everything below reads only windows that are entirely
live, because `normalise` writes 0.0 into a pad gap and that zero is
indistinguishable from a live pixel sitting at the mean.

**Populations.** real-58-32 (20), real-fine-tune (47), real-test (60), synthetic (24).
Both real wells are present. The ranked table is computed from the
reserved fine-tune block and 58-32 only; the 16A test
blocks are described for context and are never an input to it, which a test
asserts. A generator fitted against the test well
would be a test-trained model with its leakage hidden in a YAML file.

| statistic | real | synthetic | real - synthetic, in real's own spread | knob |
|---|---|---|---|---|
| gradient p50 | 0.090 | 0.194 | **-1.93** | `background.fractal_amplitude` |
| run length | 1.898 | 1.135 | **+1.75** | `features.count, background.fractal_gain` |
| gradient p99 | 1.835 | 0.915 | **+1.10** | `features.contrast, artefacts.button_noise.sigma` |
| spectrum slope | -1.573 | -2.008 | **+0.90** | `background.fractal_lacunarity, background.fractal_gain` |
| column gain | 0.354 | 0.277 | **+0.83** | `artefacts.button_noise.column_gain_sigma` |
| contrast 16px | 0.596 | 0.637 | **-0.43** | `background.bed_thickness_m, background.fractal_lacunarity` |
| gradient p90 | 0.565 | 0.489 | **+0.26** | `background.fractal_amplitude, features.contrast` |
| contrast 4px | 0.323 | 0.310 | **+0.21** | `features.thickness_m, features.contrast` |
| contrast 8px | 0.448 | 0.458 | **-0.15** | `background.fractal_amplitude` |
| live fraction *(control)* | 0.555 | 0.545 | **+0.14** | `artefacts.pad_gaps.pad_coverage (the control)` |

**The largest difference that is a target is gradient p50**: real rock has less of it, by 1.93 of the spread *within* real blocks themselves. That is the unit that matters - a difference smaller than the variation between one real block and the next is not something a generator can be asked to match. `background.fractal_amplitude` is where GE-0036 should start.

**contrast 16px, contrast 4px, contrast 8px are one statistic at three scales, not three findings.** They are computed from the same pixels over nested boxes and move together, so a reader taking the top rows as independent evidence would count contrast three times and see a broader result than there is.

**The mechanism, which is not the largest difference but is the readable one.** Real rock's **median** gradient is 0.5 times the generator's (0.090 against 0.194), while its **99th percentile is the same to within 50%** (1.835 against 0.915). The generator draws a smooth background with sharp features on it; real rock is textured *everywhere* and its strongest edges are no stronger than the ones already being drawn. Run length agrees from the other side: real strong-gradient pixels sit in *shorter* runs than generated ones, 1.90 against 1.14, which is what speckle looks like next to traces.

That is the dense mask explained. A head trained to fire on "an edge here" finds edge-like evidence over the whole wall on real rock. And it says what to change: raise the background's texture and leave `features.contrast` alone, which is the opposite of what a table led by feature-scale contrast would suggest.

**What the network does on each population.** Every figure here is a mean over
blocks of that block's own share, not a pooled count over pixels - so a block
marking 0.4% of its live pixels counts the same as one marking 0.7%. The two
differ: pooled over marked pixels, `resistive_fracture` at the real cut comes
out around 45% rather than 42%. Per-block is the right weighting when the
question is what the network does to a *block*, which is what the fitter is
handed.

| population | cut | threshold | marked share of live px | bed_boundary | conductive_fracture | induced_fracture | resistive_fracture |
|---|---|---|---|---|---|---|---|
| real-fine-tune | synthetic | 0.93 | 11.6% | 0.000 | 0.565 | 0.153 | 0.282 |
| real-fine-tune | real | 0.9995 | 0.7% | 0.000 | 0.246 | 0.227 | 0.528 |
| real-test | synthetic | 0.93 | 10.6% | 0.000 | 0.702 | 0.118 | 0.180 |
| real-test | real | 0.9995 | 0.4% | 0.000 | 0.463 | 0.197 | 0.340 |
| synthetic | synthetic | 0.93 | 3.4% | 0.000 | 0.563 | 0.007 | 0.430 |
| synthetic | real | 0.9995 | 0.7% | 0.000 | 0.532 | 0.001 | 0.468 |

**The type head collapses, and which class it lands on is not stable even within one checkpoint.** On **real-fine-tune** it is `conductive_fracture` at 0.93 (56%) and `resistive_fracture` at 0.9995 (53%) - a different class from the same weights on the same blocks, decided by where the mask is cut. On **real-test** it is `conductive_fracture` at both cuts (70% at 0.93, 46% at 0.9995). GE-0033 reported the class as a property of the checkpoint, because the GE-0019 ensemble lands elsewhere; this says it is not reliably that either, since one checkpoint gives two answers on the same blocks. The two populations do not agree about it, which is a further reason to treat the class as an artefact of the operating point rather than a finding about rock. What follows for GE-0034 is concrete: a type accuracy quoted on real data is reporting the cut and the blocks as much as the model, and belongs with the threshold it was read at printed beside it. And the population that flips is the **fine-tune block** - the 100 m interval `configs/splits.yaml` reserves for adaptation, where GE-0033 chose the real-domain threshold and where GE-0036 and GE-0020 will fit. So on the class question it is the outlier of the two intervals measured, and anything fitted there inherits that. `bed_boundary` is never predicted on real rock, and the generator does not draw it at all - `features.class_weights` gives it no weight since GE-0036. So there is nothing here about the head: a class absent from training is one no network could predict, and `libs/contract` keeps it only so the schema still describes a sedimentary well.

**Which difference predicts the firing rate.** The table above says the images
differ; this says which difference moves the thing that has to change. Rank
correlation over real blocks, so one extreme block cannot carry it.

| statistic | rank correlation with the firing share |
|---|---|
| live fraction | +0.35 |
| run length | -0.27 |
| column gain | +0.21 |
| spectrum slope | -0.21 |
| gradient p99 | -0.15 |
| contrast 8px | +0.12 |
| gradient p90 | -0.11 |
| contrast 16px | +0.08 |
| contrast 4px | +0.03 |
| gradient p50 | -0.01 |

**The strongest link is run length at -0.27, and that is weak.** No statistic measured here explains how hard the network fires, which is a real outcome and the one that argues for GE-0020 over GE-0036: if the gap is not in these statistics, teaching the encoder real texture may beat trying to draw it.

**But the control outranks every target here, at +0.35, and that weakens the null rather than the targets.** `live fraction` is pad coverage: it is in this table to prove the method works, never to be tuned. Across two wells logged with different tools - 16A's through-bit imager and 58-32's wireline FMI-HD - it also doubles as a label for which well a block came from, so the firing rate tracking it says the per-block correlation is picking up something that is not texture. The conclusion above survives, because no texture statistic predicts the firing rate either way; what does not survive is reading the ranking below the control as meaningful. Measuring the correlation within each well separately is what would separate the two, and it is not done here.

**What this does not do.** It changes no knob and trains nothing. A correlation
across blocks names a candidate; only moving the setting and re-measuring
tests it, which is GE-0036. The ranked table is computed from
67 fittable real block(s) against
24 generated strips, so a correlation here is an
indication and not an estimate. The responses are from `ge0031-synthetic-seed0.pt` at its own stored threshold.

![The domain gap](figures/domain-gap.png)

_Run 2026-11-27._

### 12-generator-probe

Does the fitted generator change the network, or only the strips?

Two 1500-step runs differing in **nothing but the
generator** - same `configs/train.yaml`, same seed 0, same strip
stream, scored over 47 block(s) of 16A's reserved fine-tune interval
against 53 published pick(s). No test depth is read. This decides
whether the 24,000-step retrain is worth 2.5 hours of GPU; it produces no absolute number and nothing here should be
quoted as one.

| member | generator | fingerprint | own threshold | its class mask | held-out F1 | held-out type |
|---|---|---|---|---|---|---|
| `before` | by-eye generator (GE-0015) | `a9f9c01d83fa38a7` | 0.91 | 3.79% | n/a | n/a |
| `after` | fitted generator (GE-0036) | `f3da5caa1ca82a98` | 0.88 | 3.79% | n/a | n/a |

**Why density and not F1.** GE-0036's note: F1 can move for reasons that have
nothing to do with the sim-to-real gap, density cannot. And the two generators
draw the *same* class masks - both 3.79% of live pixels,
because dropping `bed_boundary` changed which label a feature carries and not
where features are. That equality is what lets a density difference here be
attributed to the texture fit rather than to the labels.

**Read as a curve.** A 1500-step run reaches three
validation checks, so the threshold it stores is noisy; reading each model at
its own would confound the comparison with threshold-selection noise. Both
models are read across experiment 8's whole grid instead, and each one's own
threshold is marked on the figure.

| threshold | before, % of live | after, % of live | difference | block spread | apart? | share of gap closed |
|---|---|---|---|---|---|---|
| 0.5 | 15.01 | 45.81 | -30.80 | 11.74 | **yes** | -275% |
| 0.8 | 6.59 | 17.91 | -11.32 | 7.17 | **yes** | -405% |
| 0.93 | 2.98 | 5.64 | -2.66 | 2.39 | **yes** | -125% |
| 0.97 | 1.49 | 2.07 | -0.58 | 0.93 | no | +25% |
| 0.99 | 0.49 | 0.55 | -0.06 | 0.44 | no | +2% |
| 0.995 | 0.20 | 0.24 | -0.04 | 0.26 | no | +1% |
| 0.998 | 0.04 | 0.09 | -0.04 | 0.12 | no | +1% |
| 0.999 | 0.01 | 0.05 | -0.03 | 0.07 | no | +1% |
| 0.9995 | 0.00 | 0.02 | -0.02 | 0.04 | no | +1% |
| 0.9999 | 0.00 | 0.01 | -0.01 | 0.02 | no | +0% |
| 0.99995 | 0.00 | 0.00 | -0.00 | 0.01 | no | +0% |

The spread column is the block-to-block standard deviation of the **paired**
difference - both models see the same blocks, so the block's own character
cancels and a difference smaller than either model's own variation is still
readable. A row counts as apart when the difference exceeds it.

**Verdict: no-go, and not the null result.** 3 of 11 swept threshold(s) separate by more than the blocks disagree about the difference, 0 of them toward the density the generator draws, and
over the 11 threshold(s) where there is a gap to close, the median one closes +1% of it. The bar, set before the run: 60% of the grid apart and toward the target, and a median 25% of the gap closed.

**The fit moved the network the wrong way.** This is the outcome no paragraph
was written for in advance, and it is a stronger finding than the one that
was. The fitted generator's model does not mark *less* of the real image than
the by-eye generator's - it marks **more**, at every threshold on the grid, and
by more than the blocks disagree at 3 of them. At
0.5 it marks 45.81% of live pixels against
15.01%, where the density it was trained to produce is
3.79% and real 16A's published mask sits near 11.6%.

So matching the generator's marginal texture statistics to real granite did not
make the network more selective on real granite. It made it less selective.
The mechanism the fit changed most is the one to suspect:
`background.fractal_amplitude` went from 0.25 to 1.6, a x6.4 correction, which
is what closed `contrast 8px` from +2.77 to -0.18 - and a network trained on
strips whose background now carries six times the variance has every reason to
fire on textured rock. The statistic was matched; what the statistic stands for
was not.

That is a result about the *approach* and not only about these knobs, so it is
worth more than the retrain it declines. ADR 0003 decision 1 fits texture on
the premise that matching measured statistics narrows the domain gap, and this
is the first direct test of that premise on the thing that matters - a network,
on real rock. It failed. `gradient p50`, left at +1.34 of the within-real
spread because no knob closes it, is the residual that points at why: the fit
could match contrast at 4, 8 and 16 px and the depth spectrum while leaving the
*pixel-scale* structure wrong, and a convolutional first layer sees pixel
scale. A sum of bilinearly upsampled octaves has no correlated fine detail to
give it, so the only way to raise fine-scale contrast was to raise coarse
amplitude - which is what the search did, and what the network then learned.

**What this does not license.** It does not say the generator is worse overall:
held-out synthetic says the fitted strips are a harder task, not a worse one,
and each model is validated on its own generator's strips so those two numbers
are not a like-for-like comparison. And it does not vindicate the by-eye
values, which were never measured against anything - it says the measured ones
are not better *by this test*, which is the only test that has been run.

The retrain and the ablation do not run, their criteria are recorded as
explicitly unmet, and the GPU goes to GE-0020's pretraining. Replacing the
noise model is an ADR, and this row is the evidence for opening one.

**Read by the superseded rule.** Until GE-0061 the directional test here was whether the mask simply got *thinner*, with no reference to the target, while `closed_share` in the same rule declined to score any threshold where the before-model was already under it. Of the 3 separated threshold(s), 0 are thinner and 0 are nearer the 3.79% the generator draws. Where those two counts disagree, the old rule was rewarding a mask for vanishing - at the tight end of this grid a thinner mask is further from the target, not closer to it.

**What the fitter was doing.** A density is only a density; below the
threshold where RANSAC stops returning its `max_features` ceiling it is also
what the fitter had to work with.

| threshold | before: features/block | after: features/block | either saturated? |
|---|---|---|---|
| 0.5 | 40.0 | 40.0 | yes |
| 0.8 | 38.1 | 40.0 | yes |
| 0.93 | 21.2 | 32.4 | no |
| 0.97 | 10.2 | 14.1 | no |
| 0.99 | 3.1 | 3.1 | no |
| 0.995 | 1.1 | 1.2 | no |
| 0.998 | 0.1 | 0.4 | no |
| 0.999 | 0.0 | 0.3 | no |
| 0.9995 | 0.0 | 0.2 | no |
| 0.9999 | 0.0 | 0.0 | no |
| 0.99995 | 0.0 | 0.0 | no |

**What this does not say.** Nothing about held-out synthetic, nothing about the
test split, and nothing about F1 at any length of training. Both members are
short runs whose purpose is a comparison, and both are labelled
`1500`-step for that reason.

![Generator probe](figures/generator-probe.png)

_Run 2026-11-27._

### 12-emission-probe

Does fixing the generator's emission change the network on real granite?

Two 1500-step runs differing in **nothing but the
generator** - same `configs/train.yaml`, same seed 0, same strip
stream, scored over 47 block(s) of 16A's reserved fine-tune interval
against 53 published pick(s). No test depth is read. This decides
whether GE-0058's emission fix is worth a 24,000-step retrain, and whether the clipping was costing real-data performance; it produces no absolute number and nothing here should be
quoted as one.

| member | generator | fingerprint | own threshold | its class mask | held-out F1 | held-out type |
|---|---|---|---|---|---|---|
| `before` | clipped emission (pre-GE-0058) | `f3da5caa1ca82a98` | 0.88 | 3.79% | 0.433 | 0.744 |
| `after` | resistivity emission (GE-0058) | `4df458f9f4230968` | 0.94 | 3.79% | 0.820 | 0.828 |

**Why density and not F1.** GE-0036's note: F1 can move for reasons that have
nothing to do with the sim-to-real gap, density cannot. And the two generators
draw the *same* class masks - both 3.79% of live pixels,
because both arms carry the *same* `configs/synth.yaml`: GE-0058 changed what a
pixel is worth, not where features are. That equality is what lets a density
difference here be attributed to the emission alone.

**Read as a curve.** A 1500-step run reaches three
validation checks, so the threshold it stores is noisy; reading each model at
its own would confound the comparison with threshold-selection noise. Both
models are read across experiment 8's whole grid instead, and each one's own
threshold is marked on the figure.

| threshold | before, % of live | after, % of live | difference | block spread | apart? | share of gap closed |
|---|---|---|---|---|---|---|
| 0.5 | 45.81 | 43.67 | +2.14 | 5.24 | no | +5% |
| 0.8 | 17.91 | 20.44 | -2.53 | 5.52 | no | -18% |
| 0.93 | 5.64 | 9.40 | -3.76 | 2.78 | **yes** | -204% |
| 0.97 | 2.07 | 5.20 | -3.13 | 1.63 | **yes** | +19% |
| 0.99 | 0.55 | 2.56 | -2.01 | 0.88 | **yes** | +62% |
| 0.995 | 0.24 | 1.65 | -1.40 | 0.60 | **yes** | +40% |
| 0.998 | 0.09 | 0.91 | -0.82 | 0.36 | **yes** | +22% |
| 0.999 | 0.05 | 0.57 | -0.53 | 0.26 | **yes** | +14% |
| 0.9995 | 0.02 | 0.36 | -0.33 | 0.18 | **yes** | +9% |
| 0.9999 | 0.01 | 0.12 | -0.11 | 0.08 | **yes** | +3% |
| 0.99995 | 0.00 | 0.07 | -0.07 | 0.06 | **yes** | +2% |

The spread column is the block-to-block standard deviation of the **paired**
difference - both models see the same blocks, so the block's own character
cancels and a difference smaller than either model's own variation is still
readable. A row counts as apart when the difference exceeds it.

**Verdict: inconclusive.** 9 of 11 swept threshold(s) separate by more than the blocks disagree about the difference, 8 of them toward the density the generator draws, and over the 11 threshold(s) where there is a gap to close, the median one closes +9% of it. The bar, set before the run: 60% of the grid apart and toward the target, and a median 25% of the gap closed. Part of it
is met and part is not.

This was named before the run as the likeliest real outcome, and it is
recorded as itself rather than argued into a go: a curve that moves at some
thresholds and not others, or moves reliably but by a share of the gap too
small to be worth 2.5 hours, is evidence of a small effect and not of the
lever this program is looking for.

It declines the retrain on the same terms as a no-go. What separates the two
is what they say about the generator - there is something here, and
`gradient p50` at +1.34 is still the residual that would explain why it is not
more - so the next move is the noise model, which is an ADR, and the GPU goes
to GE-0020 meanwhile.

**Read by the superseded rule.** Until GE-0061 the directional test here was whether the mask simply got *thinner*, with no reference to the target, while `closed_share` in the same rule declined to score any threshold where the before-model was already under it. Of the 9 separated threshold(s), 0 are thinner and 8 are nearer the 3.79% the generator draws. Where those two counts disagree, the old rule was rewarding a mask for vanishing - at the tight end of this grid a thinner mask is further from the target, not closer to it.

**What the fitter was doing.** A density is only a density; below the
threshold where RANSAC stops returning its `max_features` ceiling it is also
what the fitter had to work with.

| threshold | before: features/block | after: features/block | either saturated? |
|---|---|---|---|
| 0.5 | 40.0 | 40.0 | yes |
| 0.8 | 40.0 | 40.0 | yes |
| 0.93 | 32.4 | 38.0 | no |
| 0.97 | 14.1 | 33.1 | no |
| 0.99 | 3.1 | 20.9 | no |
| 0.995 | 1.2 | 10.1 | no |
| 0.998 | 0.4 | 2.1 | no |
| 0.999 | 0.3 | 0.3 | no |
| 0.9995 | 0.2 | 0.0 | no |
| 0.9999 | 0.0 | 0.0 | no |
| 0.99995 | 0.0 | 0.0 | no |

**What this does not say.** Nothing about held-out synthetic, nothing about the
test split, and nothing about F1 at any length of training. Both members are
short runs whose purpose is a comparison, and both are labelled
`1500`-step for that reason.

![Generator probe](figures/generator-probe.png)

_Run 2026-11-27._

### 58-32 pick alignment and azimuth reference

The GE-0010 depth gate and the GE-0026 azimuth sweep, run unchanged on a well
GE-0071 put an image under (`experiments/14_well_alignment.py`).

**What was measured.** 2312 of the 2312 published
picks fall inside the image; 1459 have a stated contrast and a dip in
the scored range and were scored for depth, and 1459 for azimuth,
on the terms of `configs/alignment.yaml` and `configs/azimuth.yaml`.

| quantity | value |
|---|---|
| picks scored | 1459 |
| fitted depth shift | +0.000 m |
| shifts within one standard error of the peak | -0.010 to +0.020 m |
| mean trace contrast at that shift | +0.0108 +/- 0.0021 |
| mean trace contrast at zero shift | +0.0108 |
| t (contrast vs no alignment) | +5.15 |
| t (contrast vs half-turn control) | +1.13 |
| trace tolerance | +/- 5 mm |

**Depth: the gate passes.** The contrast peaks at a shift of +0.000 m (t = +5.1 against no alignment, bar +3.0); every shift from -0.010 to +0.020 m scores within one standard error of the peak. Zero is inside it, so no shift is applied.

| frame | handedness | kernel | peak offset (deg) | t at peak | t vs half turn | t held out (each half) | pick agreement | Rayleigh p | clears |
|---|---|---|---|---|---|---|---|---|---|
| north | clockwise | boxcar | +359 | +62.3 | +56.4 | +41.9 / +46.3 | 0.600 | 0.000 | yes |
| north | clockwise | matched | +359 | +33.3 | +31.2 | +23.3 / +23.8 | 0.293 | 0.000 | yes |
| highside | clockwise | boxcar | +101 | +22.1 | +19.7 | +14.6 / +16.2 | 0.322 | 0.000 | yes |
| north | counterclockwise | boxcar | +192 | +15.8 | +11.7 | +10.6 / +10.8 | 0.223 | 0.000 | yes |
| highside | counterclockwise | boxcar | +257 | +11.1 | +8.1 | +7.2 / +7.4 | 0.154 | 0.000 | yes |
| highside | clockwise | matched | +103 | +9.9 | +9.0 | +6.3 / +6.9 | 0.170 | 0.000 | yes |
| tool | clockwise | boxcar | +2 | +9.5 | +5.9 | +6.0 / +6.6 | 0.087 | 0.000 | yes |
| north | counterclockwise | matched | +192 | +6.2 | +4.1 | +3.6 / +4.5 | 0.124 | 0.000 | yes |
| tool | clockwise | matched | +2 | +6.2 | +4.3 | +3.4 / +4.7 | 0.042 | 0.077 | no |
| tool | counterclockwise | boxcar | +121 | +8.2 | +2.1 | +2.7 / +6.0 | 0.039 | 0.106 | no |
| tool | counterclockwise | matched | +123 | +4.6 | +1.8 | +1.9 / +1.4 | 0.019 | 0.575 | no |
| highside | counterclockwise | matched | +326 | +4.8 | +1.7 | +0.7 / +2.1 | 0.095 | 0.000 | no |

**Azimuth: established - north, clockwise, +359 deg.** Turning every sinusoid half a turn - which keeps each depth it passes through and destroys only which way it faces - changes the score by t = +1.1 under the reader's default axis. `AzimuthReport.winner` returns nothing here, because several candidates clear; it was written for 16A, where none did. The three checks below separate an axis written two ways, or a weaker wrong one that still lands near each trace, from a real disagreement, and all three pass:

1. **Kernel agreement - yes.** The top candidate,
   north, clockwise, +359 deg (boxcar), has its matched twin at
   +359 deg, t = +33.3
   (bar: clears, within 5 deg).
2. **Handedness - unambiguous.** The best
   counterclockwise-handed candidate reaches
   t = +15.8 against the top's
   +62.3 (bar: at most half).
3. **Every other clearing frame - ruled out.**
   Equivalent at 90% of picks within 10 deg, or beaten
   pick by pick at the held-out bar of t = +2.0:

| other clearing candidate | its t at peak | top minus it, paired t | same axis at share of picks | verdict |
|---|---|---|---|---|
| highside, clockwise, +101 deg | +22.1 | +36.4 | 0.24 | beaten pick by pick |
| tool, clockwise, +2 deg | +9.5 | +45.6 | 0.10 | beaten pick by pick |

So on this well an orientation error is a measurement, which on 16A it could not be.

**What its picks may label: pixel.** Full sinusoid masks: depth and facing are both established.
This is what GE-0074 reads when it turns picks into training targets.

![58-32 alignment](figures/well-alignment-58-32.png)

_Run 2026-11-29._

### 16B(78)-32 pick alignment and azimuth reference

The GE-0010 depth gate and the GE-0026 azimuth sweep, run unchanged on a well
GE-0071 put an image under (`experiments/14_well_alignment.py`).

**What was measured.** 2087 of the 2087 published
picks fall inside the image; 437 have a stated contrast and a dip in
the scored range and were scored for depth, and 437 for azimuth,
on the terms of `configs/alignment.yaml` and `configs/azimuth.yaml`.

| quantity | value |
|---|---|
| picks scored | 437 |
| fitted depth shift | +0.000 m |
| shifts within one standard error of the peak | +0.000 to +0.010 m |
| mean trace contrast at that shift | +0.2094 +/- 0.0059 |
| mean trace contrast at zero shift | +0.2094 |
| t (contrast vs no alignment) | +35.26 |
| t (contrast vs half-turn control) | +29.49 |
| trace tolerance | +/- 5 mm |

**Depth: the gate passes.** The contrast peaks at a shift of +0.000 m (t = +35.3 against no alignment, bar +3.0); every shift from +0.000 to +0.010 m scores within one standard error of the peak. Zero is inside it, so no shift is applied.

| frame | handedness | kernel | peak offset (deg) | t at peak | t vs half turn | t held out (each half) | pick agreement | Rayleigh p | clears |
|---|---|---|---|---|---|---|---|---|---|
| highside | clockwise | boxcar | +1 | +35.2 | +29.5 | +23.6 / +26.2 | 0.675 | 0.000 | yes |
| tool | clockwise | boxcar | +31 | +34.9 | +29.4 | +23.5 / +25.9 | 0.676 | 0.000 | yes |
| north | clockwise | boxcar | +98 | +27.5 | +23.7 | +17.9 / +20.3 | 0.641 | 0.000 | yes |
| highside | clockwise | matched | +0 | +15.8 | +12.9 | +11.4 / +11.1 | 0.329 | 0.000 | yes |
| highside | counterclockwise | boxcar | +194 | +16.7 | +4.1 | +10.6 / +12.7 | 0.141 | 0.000 | yes |
| tool | counterclockwise | boxcar | +223 | +16.6 | +4.2 | +10.5 / +12.5 | 0.142 | 0.000 | yes |
| tool | clockwise | matched | +31 | +15.3 | +13.0 | +10.0 / +10.2 | 0.341 | 0.000 | yes |
| north | counterclockwise | boxcar | +287 | +15.6 | +1.2 | +8.6 / +11.9 | 0.067 | 0.140 | no |
| north | clockwise | matched | +94 | +11.2 | +9.3 | +8.3 / +7.2 | 0.313 | 0.000 | yes |
| tool | counterclockwise | matched | +235 | +6.2 | +3.8 | +3.6 / +4.2 | 0.103 | 0.010 | yes |
| highside | counterclockwise | matched | +205 | +6.3 | +4.1 | +3.3 / +3.9 | 0.117 | 0.002 | yes |
| north | counterclockwise | matched | +287 | +6.2 | +2.4 | +3.0 / +4.6 | 0.120 | 0.002 | yes |

**Azimuth: established - highside, clockwise, +1 deg.** Turning every sinusoid half a turn - which keeps each depth it passes through and destroys only which way it faces - changes the score by t = +29.5 under the reader's default axis. `AzimuthReport.winner` returns nothing here, because several candidates clear; it was written for 16A, where none did. The three checks below separate an axis written two ways, or a weaker wrong one that still lands near each trace, from a real disagreement, and all three pass:

1. **Kernel agreement - yes.** The top candidate,
   highside, clockwise, +1 deg (boxcar), has its matched twin at
   +0 deg, t = +15.8
   (bar: clears, within 5 deg).
2. **Handedness - unambiguous.** The best
   counterclockwise-handed candidate reaches
   t = +16.7 against the top's
   +35.2 (bar: at most half).
3. **Every other clearing frame - ruled out.**
   Equivalent at 90% of picks within 10 deg, or beaten
   pick by pick at the held-out bar of t = +2.0:

| other clearing candidate | its t at peak | top minus it, paired t | same axis at share of picks | verdict |
|---|---|---|---|---|
| tool, clockwise, +31 deg | +34.9 | +2.7 | 1.00 | the same axis written another way |
| north, clockwise, +98 deg | +27.5 | +11.5 | 0.38 | beaten pick by pick |

So on this well an orientation error is a measurement, which on 16A it could not be.

**What its picks may label: pixel.** Full sinusoid masks: depth and facing are both established.
This is what GE-0074 reads when it turns picks into training targets.

![16B(78)-32 alignment](figures/well-alignment-16b-78--32.png)

_Run 2026-11-29._

### image polarity

Whether the network reads real FMI with the polarity it was trained on - the
type head's call on expert traces, with the image as published and as
`read_fmi` returns it since GE-0073 (`experiments/15_polarity.py`).

**How.** `dipnet-synthetic.pt`, unchanged and trained on synthetic resistivity
only. Up to 400 picks per well, spread through the log; around
each a 1.3 m strip is predicted and the pick's own sinusoid is drawn
on it with the image axis GE-0072 established, so the pixels read are the ones
the expert says the feature passes through. "Calls" count trace pixels the
on-feature head marks at 0.9995 (`configs/predict.yaml`), split by what
the type head says they are.

| well | image read | expert class | picks | called conductive | called resistive | agreement | mean on-feature p on trace |
|---|---|---|---|---|---|---|---|
| 58-32 | as published | `conductive_fracture` | 388 | 2175 | 20337 | 0.097 | 0.655 |
| 58-32 | as published | `resistive_fracture` | 12 | 352 | 177 | 0.335 | 0.678 |
| 58-32 | as read since GE-0073 | `conductive_fracture` | 388 | 29118 | 284 | 0.990 | 0.679 |
| 58-32 | as read since GE-0073 | `resistive_fracture` | 12 | 270 | 203 | 0.429 | 0.582 |
| 16B(78)-32 | as published | `conductive_fracture` | 400 | 1852 | 4487 | 0.292 | 0.448 |
| 16B(78)-32 | as read since GE-0073 | `conductive_fracture` | 400 | 4224 | 53 | 0.988 | 0.475 |

On **58-32** the head calls the experts' conductive traces conductive 10% of the time as published and 99% as read now. On **16B(78)-32** the head calls the experts' conductive traces conductive 29% of the time as published and 99% as read now.

**What it says.** Sign is the only thing the generator gives the type head to
separate these two classes, so a head reading the image the right way up calls
conductive traces conductive. The comparison is the same weights on the same
pixels, read two ways; nothing was retrained.

_Run 2026-11-29._

### 08-real-threshold

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.108 | 0.340 | 0.164 | 18 / 53 |
| 0.15 | 0.132 | 0.415 | 0.200 | 22 / 53 |
| 0.2 | 0.144 | 0.453 | 0.218 | 24 / 53 |
| 0.3 | 0.180 | 0.566 | 0.273 | 30 / 53 |
| 0.5 | 0.216 | 0.679 | 0.327 | 36 / 53 |
| 1 | 0.251 | 0.792 | 0.382 | 42 / 53 |

Orientation error: median 53.5 deg, P90 76.2 deg over 24 matched pick(s).

Share of matched picks by orientation tolerance: 0.000 within 5 deg, 0.000 within 10 deg, 0.083 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.055.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 10 | 0 | 0 |
| resistive_fracture | 0 | 7 | 0 | 0 |
| induced_fracture | 0 | 6 | 1 | 0 |

_Run 2026-11-29._

The on-feature threshold chosen on real rock instead of on synthetic strips, and what that is worth.

**This is an in-sample fit, not a test score.** Every number here comes from the
47 blocks of 1800-1900 m that `configs/splits.yaml` reserves for
adaptation, holding 53 expert picks. The test blocks were never
read: `Split.blocks` keeps only blocks lying entirely inside the split, and a
test asserts that the sweep cannot reach a test depth. A threshold fitted here
and then quoted on the test well is a legitimate adaptation; one fitted on the
test well would not be, which is the whole reason this block is reserved.

**Before and after.** Read from `dipnet-synthetic.pt`: the 0.93 the checkpoint carries scores F1 0.055 at precision 0.028, and
the best of the swept values is **0.9995** at F1
**0.218** (precision 0.144,
recall 0.453).

| threshold | masked share of live px | features / block | precision | recall | F1 |
|---|---|---|---|---|---|
| 0.5 | 23.6% | **40.0** (ceiling) | 0.028 | 1.000 | 0.055 |
| 0.8 | 14.7% | **39.9** (ceiling) | 0.028 | 0.981 | 0.054 |
| 0.93 | 9.6% | 38.6 | 0.028 | 0.962 | 0.055 |
| 0.97 | 6.7% | 36.7 | 0.030 | 0.981 | 0.059 |
| 0.99 | 4.1% | 30.0 | 0.035 | 0.943 | 0.068 |
| 0.995 | 2.9% | 22.4 | 0.042 | 0.830 | 0.079 |
| 0.998 | 1.7% | 12.4 | 0.067 | 0.736 | 0.123 |
| 0.999 | 1.1% | 7.0 | 0.103 | 0.642 | 0.178 |
| 0.9995 | 0.6% | 3.6 | 0.144 | 0.453 | 0.218 |
| 0.9999 | 0.1% | 0.4 | 0.235 | 0.075 | 0.114 |
| 0.99995 | 0.0% | 0.1 | 0.667 | 0.038 | 0.071 |

**How dense the mask is, against what the model was trained to draw.** The
generator's own class mask marks 3.8% of live
pixels over 24 strips of the committed `configs/synth.yaml`. The
real blocks are above that for most of the swept range, which is the sim-to-real
gap showing up as a density rather than as a score.

**The fitter's ceiling is doing the deciding, not the threshold.** `configs/fit.yaml`
caps a block at 40 features, and the mask is dense enough on real
granite to hit that cap across most of the swept range - the first threshold
that comes off the cap is 0.93. While the cap binds, thinning
the mask changes *which* 40 candidates survive rather than how
many, so the pick count is a property of the fitter's configuration and not of
the model or the cut. That is the shape of the result, and it is why the
precision column moves as little as it does.

**Split-half stability.** The block is 100 m and 53 picks, which
is little to fit anything on, so every value fitted on it is reported with how
well it holds across the block (ADR 0003 decision 4). The chosen
0.9995 scores F1 0.226 on the shallow half
against 0.215 on the deep half, a gap of
0.011 - which is a large fraction of the F1 being reported, and
the largest gap of any threshold that is not past the peak.

| threshold | F1 shallow (< 1848 m) | F1 deep (>= 1848 m) | gap |
|---|---|---|---|
| 0.5 | 0.038 | 0.070 | 0.032 |
| 0.8 | 0.036 | 0.071 | 0.034 |
| 0.93 | 0.040 | 0.068 | 0.028 |
| 0.97 | 0.040 | 0.076 | 0.036 |
| 0.99 | 0.044 | 0.092 | 0.047 |
| 0.995 | 0.054 | 0.102 | 0.047 |
| 0.998 | 0.101 | 0.141 | 0.040 |
| 0.999 | 0.102 | 0.220 | 0.118 |
| 0.9995 | 0.226 | 0.215 | 0.011 |
| 0.9999 | 0.091 | 0.125 | 0.034 |
| 0.99995 | 0.000 | 0.105 | 0.105 |

**The halves effectively agree.** 0.9995 beats the runner-up 0.999 (0.226 against 0.102 shallow, 0.215 against 0.220 deep). The deep half prefers 0.999, but by 0.005 of F1 - less than the 0.013 that **one** more matched pick would be worth on that half. A preference smaller than a single pick is not a disagreement, and on the other half the margin runs the other way by far more.

**The type head has collapsed, and the accuracy above is that collapse.** Of the 24 matched picks it called 23 of them `conductive_fracture` (96%), so the type accuracy of 0.417 is close to that one class's prevalence among the matched picks rather than a four-class capability - the same caveat the Hough baseline's row carries, for the same reason. On held-out synthetic the same head reaches 0.694 (`07-fit-and-accuracy`), so this is a sim-to-real failure and not a weak head: it is what a classifier does when every input is out of its training distribution. It is also not addressable with a threshold, which only decides *where* the type head is read, never *what* it says. GE-0035 measures it.

**What this does not address.** The sim-to-real gap itself. The mask is dense on
real granite because the generator does not model the rock's texture, and a
threshold can only choose where to cut probabilities that were learned from the
wrong distribution. GE-0035 measures what differs, GE-0036 fits the generator to
it, GE-0020 pretrains on unlabelled real FMI. Orientation is absent from this row
deliberately: GE-0026 established no azimuth reference for this image, so a
real-well orientation error carries an unmeasured rotation inside it.

![Threshold on real rock](figures/real-threshold-sweep.png)

### 13-fitter-gates

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.108 | 0.340 | 0.164 | 18 / 53 |
| 0.15 | 0.132 | 0.415 | 0.200 | 22 / 53 |
| 0.2 | 0.144 | 0.453 | 0.218 | 24 / 53 |
| 0.3 | 0.180 | 0.566 | 0.273 | 30 / 53 |
| 0.5 | 0.216 | 0.679 | 0.327 | 36 / 53 |
| 1 | 0.251 | 0.792 | 0.382 | 42 / 53 |

Orientation error: median 53.5 deg, P90 76.2 deg over 24 matched pick(s).

Share of matched picks by orientation tolerance: 0.000 within 5 deg, 0.000 within 10 deg, 0.083 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.055.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 10 | 0 | 0 |
| resistive_fracture | 0 | 7 | 0 | 0 |
| induced_fracture | 0 | 6 | 1 | 0 |

_Run 2026-11-29._

The two values `configs/fit.yaml` could not choose, chosen against a real
predicted mask. GE-0033 found the first of them binding - the fitter returned
its `max_features` ceiling of 40 in every block at every threshold from 0.50 to
0.98 - which means the pick counts, and so the precision, of every real-data row
published before this one were partly a property of that file. This run is the
measurement that was missing.

**What was read.** `dipnet-synthetic.pt` at a threshold of
0.9995, from configs/predict.yaml's real-domain value, over 47
blocks of the reserved fine-tune interval holding 53 published
picks. The mask marks 0.65% of live pixels, and it is the
*same* mask for every row below: the network runs once per strip and the gates
differ only in what the fitter may do with those pixels.

**No test depth was read.** Every block comes from `Split.blocks` on the
`fine_tune` split, which keeps only blocks lying wholly inside it. The values
chosen here are therefore fitted on depths that are never scored, and each
carries the F1 of each half of the block separately below (ADR 0003 decision 4).

| max_features | max_dip_deg | features / block | precision | recall | F1 | what stopped the fitter |
|---|---|---|---|---|---|---|
| 5 | 85 | 2.3 | 0.194 | 0.396 | 0.261 | `min_azimuth_span_deg` (120) or `max_dip_deg` (85), refusing the pixels left |
| 10 | 85 | 3.0 | 0.156 | 0.415 | 0.227 | `min_azimuth_span_deg` (120) or `max_dip_deg` (85), refusing the pixels left |
| 20 | 85 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (85), refusing the pixels left |
| 40 | 85 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (85), refusing the pixels left |
| 80 | 85 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (85), refusing the pixels left |
| 200 | 85 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (85), refusing the pixels left |
| 5 | 88 | 2.3 | 0.194 | 0.396 | 0.261 | `min_azimuth_span_deg` (120) or `max_dip_deg` (88), refusing the pixels left |
| 10 | 88 | 3.0 | 0.156 | 0.415 | 0.227 | `min_azimuth_span_deg` (120) or `max_dip_deg` (88), refusing the pixels left |
| 20 | 88 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (88), refusing the pixels left |
| 40 | 88 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (88), refusing the pixels left |
| 80 | 88 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (88), refusing the pixels left |
| 200 | 88 | 3.6 | 0.144 | 0.453 | 0.218 | `min_azimuth_span_deg` (120) or `max_dip_deg` (88), refusing the pixels left |

**The cap cannot be chosen on F1, and measuring that is half the result.**
Across every cap from 5 to
200 the headline F1 moves
0.043 - against 0.009 for a single extra
matched pick, and against a 0.050 disagreement between
the two halves of the very block the value would be fitted on. The sweep is
flat to well inside its own noise, so any cap picked by score here would be
picked from nothing. ADR 0003 decision 4 asks for split-half stability so that
this is caught rather than committed.

**What the sweep does separate is where the ceiling stops costing anything.**
Binding stops at 20: below it a cap removes features the
fitter found - a cap of 5 returns
2.3 features a block for recall
0.396 against
0.453 - and at or above it every
setting returns the same candidates. So a real 2 m block of 16A holds
**3.6 fitted features** at this operating point, which is the
number `configs/fit.yaml` has never carried and the answer to the question it
left open.

**`max_features` stays at 40, and this is the first run entitled to say so.** It costs the fitter nothing: it returns the same 3.6 features a block as a cap of 200, for the same precision, recall and F1. Every non-binding cap is measurement-identical, so there is nothing to buy by moving it - and the committed value keeps headroom for the thinner masks GE-0049 and GE-0020 are meant to produce, where a tighter ceiling could start binding with nothing to notice it. What changes in `configs/fit.yaml` is the justification, from "Most features read off one strip" to this measurement.

**What that means for the precision published before this run.** GE-0033's
finding stands for the thresholds it swept - at 0.50 to 0.98 the mask is dense
and the fitter does sit on its ceiling, so the 0.113 precision on 16A was
indeed a count the cap chose. It does not stand at the threshold a real run now
uses: at 0.9995 the mask is 0.65% of live
pixels and the cap is irrelevant. The confound GE-0038 was opened to remove was
real and is now bounded to the operating points where it applies.

**The plateau is still three times the expert's count, and that is the real
gap.** An unconstrained fitter reports 3.6 features a 2 m
block against roughly 1.1 published picks
per block. No setting of these two gates closes that: the mask is several times
too dense on real granite because the generator does not model the texture the
real image has (ADR 0003), and loosening a gate only lets the fitter report
more of a mask that is still wrong. GE-0049 and GE-0020 are the two levers on
it; this run's job was to stop the fitter's configuration from standing in
front of the measurement, not to improve it.

**`max_dip_deg`: 85 against 88 on a real mask, and the answer is that it does
not matter here.** At every cap in the sweep the two ceilings return the same
features a block and the same precision, recall and F1 - at the chosen cap of
20, 3.6 features
for F1 0.218 against
3.6 for 0.218. No
candidate with a dip between 85 and 88 degrees survives the other gates on this
mask, so the ceiling is not load-bearing on real 16A at this operating point.

`configs/fit.yaml` refused 88 on a prediction: at 88 degrees the amplitude is
3.1 m, five times the height of the strip it is fitted in, against 120 degrees
of required azimuth span, which "is exactly what would misfire on a real, noisy
predicted mask - which cannot be tested until there is a model to produce one".
The prediction is neither confirmed nor refuted: the misfire it feared cannot
happen here because nothing reaches the ceiling at all. **85 stays**, which is
the conservative reading, and the file now records that the revisit happened
and what it found rather than still asking for it. On synthetic, where the mask
is exact and features really do reach 85 degrees, 88 measured better (F1 0.880
against 0.869) - so the two values remain separable there and not here, and a
future mask dense enough to reach the ceiling should re-measure this.

**This cap and that threshold were each chosen under the other, and that is a
real limit on both.** GE-0033 swept the on-feature threshold with
`max_features` pinned at 40, found the fitter at its ceiling from 0.50 to 0.98,
and chose 0.9995 - a value that far out is partly a statement
about the cap, as `configs/predict.yaml` says in writing. This run sweeps the
cap at that threshold. So where the cap no longer binds, the reason is in part
that the threshold was pushed until it stopped binding. The entanglement is not
removed by either run on its own, and neither value should be read as
independently optimal. What *is* established here is narrower and still worth
having: at the operating point a real run actually uses, these are the gates'
measured scores, and the gate that limits the picks is named rather than
assumed. GE-0038's own note asks for the cap to be re-measured after a
generator or pretraining change (GE-0049, GE-0020) rather than assumed to
survive a better mask; `configs/predict.yaml` asks for the threshold to be
re-fitted at the same time. They should be re-fitted together, and jointly,
which neither ticket currently says.

**The gate underneath.** A cap that stops binding exposes whichever gate is
next, so the chosen setting's is named in the table above: at
cap 20, dip 85 it was stopped by `min_azimuth_span_deg` (120) or `max_dip_deg` (85), refusing the pixels left, with
537 masked pixels a block left unexplained against
a `min_inliers` of 60 and a `min_azimuth_span_deg` of
120. Those two values are unchanged by this run and
are reported, not fitted.

### Split-half stability

| setting | F1 shallow (< 1848 m) | F1 deep (>= 1848 m) | gap |
|---|---|---|---|
| cap 5, dip 85 | 0.230 | 0.280 | 0.050 |
| cap 10, dip 85 | 0.226 | 0.227 | 0.001 |
| cap 20, dip 85 | 0.226 | 0.215 | 0.011 |
| cap 40, dip 85 | 0.226 | 0.215 | 0.011 |
| cap 80, dip 85 | 0.226 | 0.215 | 0.011 |
| cap 200, dip 85 | 0.226 | 0.215 | 0.011 |
| cap 5, dip 88 | 0.230 | 0.280 | 0.050 |
| cap 10, dip 88 | 0.226 | 0.227 | 0.001 |
| cap 20, dip 88 | 0.226 | 0.215 | 0.011 |
| cap 40, dip 88 | 0.226 | 0.215 | 0.011 |
| cap 80, dip 88 | 0.226 | 0.215 | 0.011 |
| cap 200, dip 88 | 0.226 | 0.215 | 0.011 |

### The same gates on the generator's exact mask

| setting | precision | recall | F1 | orientation within 10 deg |
|---|---|---|---|---|
| committed (cap 40, dip 85) | 0.980 | 0.868 | 0.921 | 0.959 |
| chosen (cap 20, dip 85) | 0.980 | 0.868 | 0.921 | 0.959 |

A real-data gain can be bought by loosening a gate until the fitter reports
more of a mask that is still wrong, which is why any changed value is re-scored
here on 24 held-out synthetic strips through
`experiments/07_fit_and_accuracy.py`'s `fitter_ceiling` - the generator's exact
class mask, where a wrong pick is unambiguous. Read this as the cost side of
the choice above.

**Orientation on 16A is not a result of this run.** GE-0026 swept every
candidate reading of this image's azimuth reference and established none, so the
azimuth half of every real-16A orientation number carries an unmeasured constant
rotation. The gates chosen here are chosen on the depth columns.

![Fitter gates on a real mask](figures/fitter-gates.png)

### 05-hough-real

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.047 | 0.785 | 0.088 | 95 / 121 |
| 0.15 | 0.048 | 0.810 | 0.091 | 98 / 121 |
| 0.2 | 0.050 | 0.843 | 0.095 | 102 / 121 |
| 0.3 | 0.052 | 0.876 | 0.098 | 106 / 121 |
| 0.5 | 0.055 | 0.926 | 0.104 | 112 / 121 |
| 1 | 0.060 | 1.000 | 0.112 | 121 / 121 |

Orientation error: median 60.8 deg, P90 83.1 deg over 102 matched pick(s).

Share of matched picks by orientation tolerance: 0.010 within 5 deg, 0.029 within 10 deg, 0.059 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.699.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 42 | 0 | 0 |
| resistive_fracture | 0 | 20 | 0 | 0 |
| induced_fracture | 0 | 40 | 0 | 0 |

_Run 2026-11-29._

The first evaluation of anything against the real expert picks, and the gate
MVP.md section 10 puts before Phase 4.

**What this is and is not.** MVP.md section 6.6 experiment 2 is the
synthetic-only *model* on real FMI - the sim-to-real gap. Since GE-0038 there is
a `model` row beside the two baselines, read from a checkpoint at the
real-domain threshold, so the gap **is** measured here - see `05-model-real`
below for the weights and the cut it was read at. What the baselines deliver is
the apparatus around it: the test-block selection, the mask-to-picks-to-score
pipeline on real data, and the line to beat.

**The baseline had never been scored on real data.** `docs/results.md` carried
only `01-hough-synthetic`. The real path in `experiments/01_hough_baseline.py`
reads the image through `ReadOptions` without a hole diameter, and neither the
baseline nor the fitter can turn a sinusoid amplitude into a dip without one,
so it raises before scoring anything. The processed file has six caliper curves
rather than a single number, which is why the reader leaves it unset; here each
block takes the median caliper across its own depths.

**What was measured.** 120 blocks of
2 m from the `test` split of 16A(78)-32 -
240 m, 16% of the split's
1526 m - holding 121 published picks. Blocks are evenly
spaced across the whole interval and chosen before anything was run, never by
what they contain. The fine-tune block (1800 to 1900 m) is
excluded by the split, and no block straddles its edge. Picks are scored only
inside the blocks that were actually run, so recall measures how well the wall
was read and not how much of it was visited.

Every predictor sees byte-identical strips and is scored by the same
`configs/eval.yaml` as every other run, with the published picks rotated into
the borehole frame first (GE-0028). One pass over the blocks, not one pass per
predictor, so a difference between the rows is a difference between the
predictors.

**What GE-0026 means for the orientation column.** The depth columns are
unaffected by it, but the orientation ones inherit an assumption it could not
confirm. A predicted azimuth is the phase of a sinusoid in image columns; an
expert azimuth is a geological attitude rotated onto borehole highside. Putting
the two side by side assumes image column zero *is* highside, and GE-0026 swept
every candidate reading of that axis and could not establish any of them. So a
constant unknown rotation between the image's columns and highside would add a
constant offset to every predicted azimuth and inflate the orientation error by
an amount nobody has measured. This is not new to this run - every orientation
number in this document rests on it - and GE-0026 did not create it; it tried
to remove it and reported that it cannot be removed from these picks on this
image. It belongs on the orientation figures until it can be.

| predictor | picks | F1 | precision | recall | orientation within 10 deg | orientation median (deg) |
|---|---|---|---|---|---|---|
| `hough` | 102 / 121 | 0.095 | 0.050 | 0.843 | 0.029 | 60.8 |
| `edge-ransac` | 58 / 121 | 0.179 | 0.110 | 0.479 | 0.034 | 61.4 |
| `model` | 41 / 121 | 0.228 | 0.172 | 0.339 | 0.024 | 64.7 |

**The baseline does not survive the trip to real rock.** Against its own
synthetic row (`01-hough-synthetic`: F1 0.646, precision
0.509, 0.376 of
orientations within 10 degrees, median error
29.7 degrees) it scores F1
0.095 here, at precision 0.050. Recall is the part
that holds up - 0.843 against 0.885 - so it
still finds roughly where the features are; what collapses is everything about
*which* feature.
2,033 predictions for 121 published picks is a
screening tool with the screen removed.

**Orientation on real data is indistinguishable from chance, for both
predictors.** The orientation error is the angle between plane normals, whose
median is 60 degrees for randomly oriented planes. Both
rows sit within a few degrees of that null (hough, edge-ransac, model), with
0.024 to 0.034 of matched picks within 10 degrees,
while the same baseline on synthetic strips reaches
0.376 and a median of
29.7.
So neither of these recovers orientation on this well at all.

That has a consequence for the gate worth stating plainly: **there is no
standing orientation number for a model to beat.** MVP.md section 10 asks the
model to beat Hough on orientation error, and Hough's real-data orientation is
chance, so clearing that half of the gate will not by itself demonstrate
anything. It is also the third independent place this has surfaced - GE-0028
found the orientation errors sharply bimodal, GE-0026 could not establish the
image's azimuth reference, and now the baseline reads orientation at chance on
the same well. Whether these are one problem or three is not settled here, but
a model that recovers depth and not orientation would be the expected outcome
rather than a surprising one.

**The gate: the pick half is met, the orientation half is not assessable.**
MVP.md section 10 gates Phase 4 on the model beating the Hough baseline on pick
F1 **and** orientation error, so the two halves are reported separately rather
than averaged into one verdict.

**On pick F1 the model beats the baseline**, 0.228 against
0.095 at the headline tolerance - precision
0.172 against 0.050, recall
0.339 against 0.843. The baseline
buys its recall with 2,033 predictions for
121 published picks; the model makes
239. Both are read at their own measured operating
point; the model's threshold and weights are named in `05-model-real`.

**The orientation half is not assessable on this well, and it is not the
model's fault.** Both rows sit at the chance null: the model's median error is
64.7 degrees and the baseline's
60.8, against 60 degrees
for randomly oriented planes, with 0.024 and
0.029 of matched picks within 10 degrees. GE-0026 swept
every candidate reading of this image's azimuth reference and established none,
so a predicted azimuth here carries an unmeasured constant rotation and there
is no standing orientation number for anything to beat. **This half of the gate
cannot be cleared on 16A at all** - GE-0021 and well 16B, which publishes both
apparent and true orientations, are the only route to it.

**What this is not.** It is not a claim that DipNet works. The precision is
0.172: roughly four in five of its picks are not
matched to a published one, and the mask behind them is several times too dense
on real granite because the generator does not model the texture the real image
has (ADR 0003). Beating a baseline that is itself poor on this well is a low
bar, cleared. `edge-ransac` is not a learned predictor and is not part of the
gate either way.

For the record, the two baselines against each other: `edge-ransac` scores
headline F1 0.179 against `hough`'s
0.095, by predicting far less for less recall. On orientation
they are 0.034 and 0.029 within 10
degrees, which is not a difference between them because both are at chance.
Neither is the gate.

**On `edge-ransac`.** This is the GE-0017 fitter on a real, noisy mask for the
first time - `configs/fit.yaml` says in as many words that its 85 degree
ceiling "would misfire on a real, noisy predicted mask, which cannot be tested
until there is a model". GE-0038 is that test: the ceiling was re-measured on a
real *predicted* mask, and `13-fitter-gates` carries the answer. Treat this row as a
measurement of the fitter, not of a predictor: the edge map it is given marks
the strongest 1 per cent of live pixels by depth gradient, which is where a
contrast is, not where a feature is. Its type accuracy is 0 by construction and
not a finding - a boolean mask carries no classes, so the fitter has nothing to
take a class vote on and calls everything the same thing.

![First real evaluation](figures/first-real-eval.png)

### 05-edge-ransac-real

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.074 | 0.322 | 0.121 | 39 / 121 |
| 0.15 | 0.101 | 0.438 | 0.164 | 53 / 121 |
| 0.2 | 0.110 | 0.479 | 0.179 | 58 / 121 |
| 0.3 | 0.139 | 0.603 | 0.226 | 73 / 121 |
| 0.5 | 0.167 | 0.727 | 0.272 | 88 / 121 |
| 1 | 0.209 | 0.909 | 0.340 | 110 / 121 |

Orientation error: median 61.4 deg, P90 85.1 deg over 58 matched pick(s).

Share of matched picks by orientation tolerance: 0.000 within 5 deg, 0.034 within 10 deg, 0.034 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.055.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 24 | 0 | 0 | 0 |
| resistive_fracture | 10 | 0 | 0 | 0 |
| induced_fracture | 24 | 0 | 0 | 0 |

_Run 2026-11-29._

### 05-model-real

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.121 | 0.240 | 0.161 | 29 / 121 |
| 0.15 | 0.138 | 0.273 | 0.183 | 33 / 121 |
| 0.2 | 0.172 | 0.339 | 0.228 | 41 / 121 |
| 0.3 | 0.192 | 0.380 | 0.256 | 46 / 121 |
| 0.5 | 0.234 | 0.463 | 0.311 | 56 / 121 |
| 1 | 0.285 | 0.562 | 0.378 | 68 / 121 |

Orientation error: median 64.7 deg, P90 85.4 deg over 41 matched pick(s).

Share of matched picks by orientation tolerance: 0.024 within 5 deg, 0.024 within 10 deg, 0.024 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.077.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 19 | 0 | 0 |
| resistive_fracture | 0 | 5 | 0 | 0 |
| induced_fracture | 0 | 17 | 0 | 0 |

_Run 2026-11-29._

The first time a trained checkpoint has been scored on the real 16A **test**
blocks against the published picks. GE-0031 trained it, `07-fit-and-accuracy`
scored it on held-out synthetic and `08-real-threshold` swept it on the reserved
fine-tune block - but this experiment's `predictors` map held only `hough` and
`edge-ransac`, so no model number on the test depths existed to compare the
baselines against. GE-0038 added the predictor.

**What it was read at.** `dipnet-synthetic.pt` at a threshold of
0.9995, taken from configs/predict.yaml's real-domain value. The checkpoint itself
carries 0.93, swept against held-out synthetic strips,
and that value is wrong on real rock by a wide margin - GE-0033 measured pick
F1 0.054 at the carried value against 0.273 at the real-domain one on the
fine-tune block. Quote this row with its threshold or not at all: GE-0035 read
one checkpoint over one set of blocks at two cuts and the type head collapsed
onto a different class at each, so a bare type accuracy here reports the
operating point as much as the model.

**The fitter's cap, which is what GE-0038 is about.** 239 picks over
120 blocks that held live samples is 2.0 features a
block, below the fitter's ceiling of 40, so the count is the model's and not the cap's.

**Orientation on this well is at chance and not a model result.** GE-0026 swept
every candidate reading of this image's azimuth reference and could not
establish any of them, so the azimuth half of every orientation number here
carries an unmeasured constant rotation. 16B is the only well in this program
whose pick convention is proved (GE-0021).

### 16-finetuned-pixelcut-16a

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.066 | 0.678 | 0.120 | 82 / 121 |
| 0.15 | 0.070 | 0.727 | 0.128 | 88 / 121 |
| 0.2 | 0.080 | 0.826 | 0.146 | 100 / 121 |
| 0.3 | 0.084 | 0.868 | 0.153 | 105 / 121 |
| 0.5 | 0.088 | 0.909 | 0.161 | 110 / 121 |
| 1 | 0.094 | 0.975 | 0.172 | 118 / 121 |

Orientation error: median 63.1 deg, P90 87.2 deg over 100 matched pick(s).

Share of matched picks by orientation tolerance: 0.010 within 5 deg, 0.020 within 10 deg, 0.070 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.011.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 49 | 0 | 0 |
| resistive_fracture | 0 | 14 | 0 | 0 |
| induced_fracture | 0 | 34 | 0 | 3 |

_Run 2026-11-29._

### 16-finetuned-16a

Well 16A(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.210 | 0.248 | 0.227 | 30 / 121 |
| 0.15 | 0.238 | 0.281 | 0.258 | 34 / 121 |
| 0.2 | 0.238 | 0.281 | 0.258 | 34 / 121 |
| 0.3 | 0.301 | 0.355 | 0.326 | 43 / 121 |
| 0.5 | 0.322 | 0.380 | 0.348 | 46 / 121 |
| 1 | 0.406 | 0.479 | 0.439 | 58 / 121 |

Orientation error: median 67.3 deg, P90 83.5 deg over 34 matched pick(s).

Share of matched picks by orientation tolerance: 0.000 within 5 deg, 0.000 within 10 deg, 0.000 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.091.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 22 | 0 | 0 |
| resistive_fracture | 0 | 3 | 0 | 0 |
| induced_fracture | 0 | 9 | 0 | 0 |

_Run 2026-11-29._

### 16-hough-16b

Well 16B(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.117 | 0.812 | 0.205 | 281 / 346 |
| 0.15 | 0.126 | 0.870 | 0.220 | 301 / 346 |
| 0.2 | 0.129 | 0.893 | 0.225 | 309 / 346 |
| 0.3 | 0.138 | 0.954 | 0.241 | 330 / 346 |
| 0.5 | 0.142 | 0.986 | 0.249 | 341 / 346 |
| 1 | 0.144 | 1.000 | 0.252 | 346 / 346 |

Orientation error: median 40.9 deg, P90 79.5 deg over 309 matched pick(s).

Share of matched picks by orientation tolerance: 0.023 within 5 deg, 0.074 within 10 deg, 0.214 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.629.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 287 | 0 | 0 |
| resistive_fracture | 0 | 0 | 0 | 0 |
| induced_fracture | 0 | 22 | 0 | 0 |

_Run 2026-11-29._

### 16-edge-ransac-16b

Well 16B(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.235 | 0.234 | 0.234 | 81 / 346 |
| 0.15 | 0.301 | 0.301 | 0.301 | 104 / 346 |
| 0.2 | 0.342 | 0.341 | 0.342 | 118 / 346 |
| 0.3 | 0.388 | 0.387 | 0.388 | 134 / 346 |
| 0.5 | 0.487 | 0.486 | 0.486 | 168 / 346 |
| 1 | 0.574 | 0.572 | 0.573 | 198 / 346 |

Orientation error: median 53.1 deg, P90 84.2 deg over 118 matched pick(s).

Share of matched picks by orientation tolerance: 0.008 within 5 deg, 0.034 within 10 deg, 0.102 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.291.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 112 | 0 | 0 | 0 |
| resistive_fracture | 0 | 0 | 0 | 0 |
| induced_fracture | 6 | 0 | 0 | 0 |

_Run 2026-11-29._

### 16-synthetic-16b

Well 16B(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.260 | 0.428 | 0.323 | 148 / 346 |
| 0.15 | 0.302 | 0.497 | 0.376 | 172 / 346 |
| 0.2 | 0.342 | 0.564 | 0.426 | 195 / 346 |
| 0.3 | 0.361 | 0.595 | 0.450 | 206 / 346 |
| 0.5 | 0.396 | 0.653 | 0.493 | 226 / 346 |
| 1 | 0.439 | 0.723 | 0.546 | 250 / 346 |

Orientation error: median 49.2 deg, P90 82.0 deg over 195 matched pick(s).

Share of matched picks by orientation tolerance: 0.000 within 5 deg, 0.021 within 10 deg, 0.133 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.262.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 178 | 0 | 0 |
| resistive_fracture | 0 | 0 | 0 | 0 |
| induced_fracture | 0 | 17 | 0 | 0 |

_Run 2026-11-29._

### 16-finetuned-pixelcut-16b

Well 16B(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.145 | 0.902 | 0.250 | 312 / 346 |
| 0.15 | 0.150 | 0.934 | 0.259 | 323 / 346 |
| 0.2 | 0.152 | 0.945 | 0.262 | 327 / 346 |
| 0.3 | 0.156 | 0.971 | 0.269 | 336 / 346 |
| 0.5 | 0.159 | 0.988 | 0.274 | 342 / 346 |
| 1 | 0.159 | 0.991 | 0.275 | 343 / 346 |

Orientation error: median 22.4 deg, P90 74.7 deg over 327 matched pick(s).

Share of matched picks by orientation tolerance: 0.119 within 5 deg, 0.318 within 10 deg, 0.477 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.088.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 299 | 1 | 7 |
| resistive_fracture | 0 | 0 | 0 | 0 |
| induced_fracture | 0 | 20 | 0 | 0 |

_Run 2026-11-29._

### 16-finetuned-16b

Well 16B(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.407 | 0.465 | 0.434 | 161 / 346 |
| 0.15 | 0.485 | 0.555 | 0.518 | 192 / 346 |
| 0.2 | 0.528 | 0.604 | 0.563 | 209 / 346 |
| 0.3 | 0.568 | 0.650 | 0.606 | 225 / 346 |
| 0.5 | 0.596 | 0.682 | 0.636 | 236 / 346 |
| 1 | 0.639 | 0.731 | 0.682 | 253 / 346 |

Orientation error: median 25.3 deg, P90 76.6 deg over 209 matched pick(s).

Share of matched picks by orientation tolerance: 0.110 within 5 deg, 0.234 within 10 deg, 0.421 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.393.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 199 | 0 | 1 |
| resistive_fracture | 0 | 0 | 0 | 0 |
| induced_fracture | 0 | 9 | 0 | 0 |

_Run 2026-11-29._

### 16-real-labels

What 58-32's expert picks, drawn onto its image as training labels, buy
(`experiments/16_real_labels.py`). The fine-tuned model is GE-0074's; every
row is scored by experiment 05's block machinery and the same `dipnet.eval`.

**The operating point.** GE-0074 kept the threshold that maximised *pixel* F1
on 58-32's validation block, 0.74 - and the first run of this experiment showed
what that costs: about ten picks per 2 m block against roughly one expert pick,
because pixel F1 against incomplete expert labels rewards a dense mask. So the
fine-tuned model is read at the threshold that maximises *pick* F1 on the same
never-trained-on block (78 blocks, 269 published picks),
with experiment 08's sweep machinery. The pixel-chosen reading is kept as
`finetuned-pixelcut` so the difference is on the record.

| threshold | precision | recall | pick F1 | features / block |
|---|---|---|---|---|
| 0.5 | 0.086 | 0.970 | 0.158 | 39.0 |
| 0.74 | 0.132 | 0.773 | 0.225 | 20.3 |
| 0.8 | 0.177 | 0.770 | 0.288 | 15.0 |
| 0.9 **<- chosen** | 0.385 | 0.480 | 0.427 | 4.3 |
| 0.95 | 0.614 | 0.100 | 0.173 | 0.6 |
| 0.97 | 0.750 | 0.011 | 0.022 | 0.1 |
| 0.99 | 0.000 | 0.000 | 0.000 | 0.0 |
| 0.995 | 0.000 | 0.000 | 0.000 | 0.0 |
| 0.998 | 0.000 | 0.000 | 0.000 | 0.0 |
| 0.999 | 0.000 | 0.000 | 0.000 | 0.0 |

**16A(78)-32** - 120 blocks of 2 m over 1681-3310 m (120 with live samples), 121 published picks. Models read at: `finetuned-pixelcut`: dipnet-real-5832.pt at 0.74, the one it carries, swept by pixel F1 on 58-32's validation block; `finetuned`: dipnet-real-5832.pt at 0.9, swept by pick F1 on 58-32's validation block.

| row | precision | recall | F1 | orientation median (deg) | within 10 deg | type accuracy | matched / expert |
|---|---|---|---|---|---|---|---|
| `16-finetuned-pixelcut-16a` | 0.080 | 0.826 | 0.146 | 63.1 | 0.020 | 0.520 | 100 / 121 |
| `16-finetuned-16a` | 0.238 | 0.281 | 0.258 | 67.3 | 0.000 | 0.647 | 34 / 121 |

**16B(78)-32** - 120 blocks of 2 m over 1906-3304 m (120 with live samples), 346 published picks. Models read at: `synthetic`: dipnet-synthetic.pt at 0.9995, configs/predict.yaml; `finetuned-pixelcut`: dipnet-real-5832.pt at 0.74, the one it carries, swept by pixel F1 on 58-32's validation block; `finetuned`: dipnet-real-5832.pt at 0.9, swept by pick F1 on 58-32's validation block.

| row | precision | recall | F1 | orientation median (deg) | within 10 deg | type accuracy | matched / expert |
|---|---|---|---|---|---|---|---|
| `16-hough-16b` | 0.129 | 0.893 | 0.225 | 40.9 | 0.074 | 0.929 | 309 / 346 |
| `16-edge-ransac-16b` | 0.342 | 0.341 | 0.342 | 53.1 | 0.034 | 0.000 | 118 / 346 |
| `16-synthetic-16b` | 0.342 | 0.564 | 0.426 | 49.2 | 0.021 | 0.913 | 195 / 346 |
| `16-finetuned-pixelcut-16b` | 0.152 | 0.945 | 0.262 | 22.4 | 0.318 | 0.914 | 327 / 346 |
| `16-finetuned-16b` | 0.528 | 0.604 | 0.563 | 25.3 | 0.234 | 0.952 | 209 / 346 |

**Orientation on 16B is a measurement.** GE-0072 established 16B's image axis
as highside, clockwise, +1 deg, so the borehole frame the predictions are made
in is the one the published true orientations rotate into. On 16A it is not,
and its orientation columns stay what `05-*` says they are.

**Nothing here was tuned on a scored well.** No 16B or 16A-test pick was
trained on; the fine-tuned threshold was swept on 58-32's validation block and
the synthetic model's on 16A's fine-tune block.

_Run 2026-11-29._

### 17-finetuned-raw-16b

Well 16B(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.407 | 0.465 | 0.434 | 161 / 346 |
| 0.15 | 0.485 | 0.555 | 0.518 | 192 / 346 |
| 0.2 | 0.528 | 0.604 | 0.563 | 209 / 346 |
| 0.3 | 0.568 | 0.650 | 0.606 | 225 / 346 |
| 0.5 | 0.596 | 0.682 | 0.636 | 236 / 346 |
| 1 | 0.639 | 0.731 | 0.682 | 253 / 346 |

Orientation error: median 25.3 deg, P90 76.6 deg over 209 matched pick(s).

Share of matched picks by orientation tolerance: 0.110 within 5 deg, 0.234 within 10 deg, 0.421 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.393.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 199 | 0 | 1 |
| resistive_fracture | 0 | 0 | 0 | 0 |
| induced_fracture | 0 | 9 | 0 | 0 |

_Run 2026-11-30._

### 17-finetuned-calibrated-16b

Well 16B(78)-32. Orientations in the borehole frame. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.407 | 0.465 | 0.434 | 161 / 346 |
| 0.15 | 0.485 | 0.555 | 0.518 | 192 / 346 |
| 0.2 | 0.528 | 0.604 | 0.563 | 209 / 346 |
| 0.3 | 0.568 | 0.650 | 0.606 | 225 / 346 |
| 0.5 | 0.596 | 0.682 | 0.636 | 236 / 346 |
| 1 | 0.639 | 0.731 | 0.682 | 253 / 346 |

Orientation error: median 25.3 deg, P90 76.6 deg over 209 matched pick(s).

Share of matched picks by orientation tolerance: 0.110 within 5 deg, 0.234 within 10 deg, 0.421 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.120.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 0 | 0 | 0 |
| conductive_fracture | 0 | 199 | 0 | 1 |
| resistive_fracture | 0 | 0 | 0 | 0 |
| induced_fracture | 0 | 9 | 0 | 0 |

_Run 2026-11-30._

### 17-recalibrate

The real-label model's pick confidence, mapped to a probability
(`experiments/17_recalibrate.py`, `dipnet.model.calibrate`).

**Fitted on 58-32's validation block only.** 58-32 validation block 2150-2307 m, 77 blocks, 335 picks against 269 expert picks, at threshold
0.9 - the pick-F1 operating point experiment 16 chose on the same
block. "Correct" means matched to an expert pick at +/-0.2 m,
with every false positive counted, which is how `dipnet.eval` scores ECE. The
map is isotonic (`dipnet.eval.calibration.Calibrator`, the one experiment 06
uses) and is stored in `dipnet-real-5832.pt` under `calibration`, so the worker
serves calibrated confidence when it reads the checkpoint at 0.9.

On the fitting picks the ECE goes from 0.279
to 0.000. The second number is
in-sample and says only that the fit converged.

**16B, never fitted on** - 120 blocks of 2 m over 1906-3304 m (120 with live samples), 346 published picks.

| row | precision | recall | F1 | ECE |
|---|---|---|---|---|
| `17-finetuned-raw-16b` | 0.528 | 0.604 | 0.563 | 0.393 |
| `17-finetuned-calibrated-16b` | 0.528 | 0.604 | 0.563 | 0.120 |

Calibration lowers 16B's ECE from 0.393 to 0.120, with nothing fitted on 16B. Precision, recall and F1 are identical between
the rows because calibration changes confidences, not picks.

Reliability of the calibrated confidence on 16B (the figure draws both):

| confidence | picks | mean confidence | accuracy | gap |
|---|---|---|---|---|
| 0.0-0.1 | 3 | 0.000 | 0.000 | 0.000 |
| 0.1-0.2 | 2 | 0.190 | 0.500 | 0.310 |
| 0.2-0.3 | 6 | 0.294 | 0.667 | 0.373 |
| 0.3-0.4 | 306 | 0.395 | 0.493 | 0.098 |
| 0.4-0.5 | 28 | 0.457 | 0.643 | 0.186 |
| 0.5-0.6 | 51 | 0.500 | 0.686 | 0.186 |

![16B reliability](figures/finetuned-reliability-16b.png)

_Run 2026-11-30._
