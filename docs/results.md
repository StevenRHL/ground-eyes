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
| run | well | tolerance (m) | precision | recall | F1 | orientation median (deg) | orientation P90 (deg) | type accuracy | ECE | matched / expert |
|---|---|---|---|---|---|---|---|---|---|---|
| 01-hough-synthetic | synthetic | 0.3 | 0.691 | 0.885 | 0.776 | 30.9 | 83.3 | 0.400 | 0.269 | 85 / 96 |

<!-- results-detail -->

### 01-hough-synthetic

Well synthetic. Scored by `dipnet.eval` with `configs/eval.yaml` (10 calibration bins).

| tolerance (m) | precision | recall | F1 | matched / expert |
|---|---|---|---|---|
| 0.1 | 0.561 | 0.719 | 0.630 | 69 / 96 |
| 0.3 | 0.691 | 0.885 | 0.776 | 85 / 96 |
| 0.5 | 0.707 | 0.906 | 0.795 | 87 / 96 |
| 1 | 0.715 | 0.917 | 0.804 | 88 / 96 |

Orientation error: median 30.9 deg, P90 83.3 deg over 85 matched pick(s).

Expected calibration error: 0.269.

Type confusion on matched picks:

| expert \ predicted | bed_boundary | conductive_fracture | resistive_fracture | induced_fracture |
|---|---|---|---|---|
| bed_boundary | 0 | 12 | 0 | 0 |
| conductive_fracture | 0 | 34 | 0 | 0 |
| resistive_fracture | 0 | 16 | 0 | 0 |
| induced_fracture | 0 | 23 | 0 | 0 |

_Run 2026-11-15._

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

