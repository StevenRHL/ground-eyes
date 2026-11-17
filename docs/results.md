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
| 01-hough-synthetic | synthetic | borehole | 0.3 | 0.620 | 0.917 | 0.739 | 0.545 | 6.7 | 80.3 | 0.420 | 0.096 | 88 / 96 |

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
| 0.3 | 0.620 | 0.917 | 0.739 | 88 / 96 |
| 0.5 | 0.634 | 0.938 | 0.756 | 90 / 96 |
| 1 | 0.655 | 0.969 | 0.782 | 93 / 96 |

Orientation error: median 6.7 deg, P90 80.3 deg over 88 matched pick(s).

Share of matched picks by orientation tolerance: 0.420 within 5 deg, 0.545 within 10 deg, 0.580 within 20 deg. These are the stable figures; the median above is indicative only.

Expected calibration error: 0.096.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 11 | 0 | 0 |
| conductive_fracture | 0 | 37 | 0 | 0 |
| resistive_fracture | 0 | 18 | 0 | 0 |
| induced_fracture | 0 | 22 | 0 | 0 |

_Run 2026-11-16._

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

