---
id: GE-0028
title: Score the fixture gate in the frame the image is drawn in, and gate on a stable statistic
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0027]
branch: ge-0028-eval-frame-and-gate-metrics
---
## Goal
Two measurement defects found while tuning the Hough baseline. Neither is a
model weakness: both make the reported orientation numbers mean something other
than what they claim, and both change a published gate, so they are their own
ticket rather than a quiet fix.

**1. `nightly-hough-fixture` compares two different frames.** The baseline
measures a plane the way the image draws it - dip from the sinusoid's
amplitude, azimuth from its phase - which is the borehole frame. The published
16A picks are geological attitudes in the earth frame. 16A is deviated 67.7
degrees over the fixture window, and rotating the picks into the borehole frame
with the existing `dipnet.eval.alignment.apparent_plane` moves each pick's
normal by a **median of 75 degrees** (max 89.8). The gate's
`orientation_median_deg` is therefore not an error measurement at all.

`apparent_plane` and `load_survey_fixture` already exist and are already used
by the alignment experiment, so the fix is to route the fixture picks through
them before scoring - not new machinery.

Fixing it makes the number look worse, which is the point: measured in the
borehole frame the committed baseline scores 79.4 degrees median against 61.2
in the earth frame, and 0.00 of matched picks land within 20 degrees either
way. The baseline has no orientation skill on real FMI; the earth-frame
comparison was flattering it to roughly chance (an isotropic null on this
window is 60.0 degrees) instead of showing it.

**2. The gate thresholds an unstable statistic.** Orientation errors are
sharply bimodal - the committed config's deciles on a 40-strip block are
`2 3 4 6 13 37 58 68 82`, a tight cluster under 6 degrees and a junk tail above
37, with nothing in between. The median sits in the empty gap, so it swings
with the mix rather than the quality: the same config measured 13, 29 and 43
degrees on three different synthetic seed blocks. `max_orientation_median_deg`
is a flaky gate, and it will fire or pass for reasons unrelated to a
regression.

The fraction of matched picks within a fixed angle does not have that failure
mode and is what the tuning in GE-0014 was ultimately selected on.

## Acceptance criteria
- [ ] `experiments/nightly_eval.py` scores the real fixture against picks rotated into the borehole frame, via `apparent_plane` and `load_survey_fixture`
- [ ] A test asserts the fixture run's expert picks are in the borehole frame, so the frames cannot drift apart again unnoticed
- [ ] `dipnet.eval` reports the fraction of matched picks within a configurable angle, alongside the existing median and P90
- [ ] `configs/nightly.yaml` gates on that fraction; any remaining median threshold is documented as indicative, not a gate
- [ ] `configs/eval.yaml` carries the angle(s), so the number is reproducible from config
- [ ] Thresholds re-floored against the corrected measurement, with the old and new values both recorded
- [ ] `docs/results.md` states which frame each orientation number is measured in

## Notes / handoff

Done. Both defects fixed, plus a third found while fixing them.

**The frame fix.** The conversion now has one name,
`dipnet.eval.alignment.to_borehole_frame`, which loops the existing
`apparent_plane` over a pick list and carries depth, class and confidence
through untouched. Two call sites were comparing across frames, not one:

* `experiments/nightly_eval.py` `run_fixture` - the gate this ticket was about.
* `experiments/01_hough_baseline.py` `run_on_real` - the same bug, found by
  grepping every `evaluate` call site. It was also loading the wrong file:
  `sorted(rglob("*.dlis"))[0]` picks up the raw button log, whose 156 columns
  are buttons and not azimuths, so the run would have measured nothing even
  with the frames right. It now asks `dipnet.io.forge` for the processed
  360-column deliverable, like experiment 2 already did.

Measured in the borehole frame the fixture reads 74.3 deg median where it read
61.2, and 0.000 of its matched picks land within 20 deg. The baseline has no
orientation skill on real FMI; the cross-frame comparison was flattering it to
near an isotropic null (60 deg) rather than showing that.

**The gate metric.** `OrientationErrors` gained `within_deg`, the share of
matched picks inside each angle in `configs/eval.yaml`
(`orientation_tolerances_deg: [5, 10, 20]`). `configs/nightly.yaml` gates on
those and no longer bounds the median or P90 at all; both stay in the report to
describe the shape. The old threshold values are recorded in that file's header
so the loosening is auditable - it is the one case where a ceiling moved
without the pipeline getting worse, because the old one was floored against a
measurement that was not one.

The fixture run deliberately carries no orientation bound: the baseline scores
0.000 within 20 deg, and a floor at zero cannot fail, so writing one would only
look like protection. Add one when a run measures something above zero.

**Third defect, fixed here.** `experiments/` was not in mypy's `files`, so the
one script nobody runs by hand - the CI gate - was also the one script the type
checker never saw. It is in now, which needed `py.typed` markers on all five
workspace packages (they are all strict-clean, they just were not advertising
it). That surfaced a real latent bug in `experiments/synth_gallery.py`, which
annotated an axis as `plt.Axes`, a name that does not exist. mypy now covers 62
files instead of 55.

`dipnet.eval.results` also grew `ResultsSchemaError`: adding the frame and
share columns changed the results table's shape, and the old failure mode was
an opaque `ValueError: '|---|...' is not in list` from `list.index`. It now
says what happened and that the fix is to delete the file and re-run the
experiments. `docs/results.md` was regenerated that way, from runs, not edited.

**Tests.** 501 passing, up from 437. New coverage, by unit:

* `to_borehole_frame` - identity in a vertical hole, moves in a deviated one,
  agrees with `apparent_plane` pick for pick, round-trips through
  `apparent_to_true`, preserves depth/class/confidence/order/count, takes an
  iterator, and the rotation is >30 deg at 16A's deviation.
* `orientation_errors_deg` shares - all-inside, all-outside, fractional,
  inclusive at the bound, monotonic in the tolerance, empty request, NaN on no
  matches, impossible angles rejected, and one case pinning down that the
  median misreads a bimodal set where the share does not.
* `EvalConfig` - the angles load from the file, are sorted, reject
  non-positive, >=180, and duplicates, and an empty tuple means none.
* `EvalReport` - the frame defaults to borehole, can be stated, rejects an
  unknown value, appears in the row and the detail, and is recorded rather than
  applied (claiming the earth frame changes no number).
* The gate - the shares are gateable, a NaN share cannot satisfy a floor of
  zero, the committed file bounds no median, and the fixture run declares the
  borehole frame, rotates before scoring, changes the orientation figure, and
  leaves detection identical.
* `run_on_real` - the path CI can never exercise, with the three loaders
  replaced: it asks forge for the processed image, skips rather than fails when
  the archive is absent, declares the borehole frame, and hands `evaluate`
  rotated picks (asserted by spying on what `evaluate` receives).

The gate also now types against a `GateReport` protocol - the four pieces of
surface it actually reads - so the test double is honest instead of a dozen
`type: ignore[arg-type]` comments.

**Still open, and still Steven's call:** the headline depth tolerance is 0.3 m
while consecutive expert picks in the fixture window sit a median of 0.143 m
apart, with 28 of 30 consecutive pairs closer together than the tolerance. A
prediction can be credited to a neighbour it never found, and F1 is flat from
0.3 m to 1.0 m as a result. MVP.md section 6.5 sets 0.3 m, so this needs its
own ticket and a decision rather than a quiet change.
