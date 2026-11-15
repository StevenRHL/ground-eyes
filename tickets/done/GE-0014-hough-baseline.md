---
id: GE-0014
title: Hough baseline and experiment 1
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0010, GE-0011, GE-0013]
branch: ge-0014-hough-baseline
---
## Goal
A classical edge + Hough-transform baseline scored on real FMI with the shared eval code.

## Acceptance criteria
- [x] Edge detection + Hough over (z0, amplitude, phase) sinusoid space in `dipnet.baseline`
- [x] Respects the pad mask
- [ ] `experiments/` script for experiment 1 scores the baseline on the 16A test blocks (script written and run on synthetic; the real-data run needs the image archive, `--well 16A(78)-32` is wired and waiting)
- [x] Writes a figure and a row to `docs/results.md`
- [x] Reproducible from config + seed

## Notes / handoff
Done on synthetic; the real-data half of experiment 1 is one command away once
the 16A image archive has finished downloading and been unpacked:

    uv run python experiments/01_hough_baseline.py --well "16A(78)-32"

**First numbers are in `docs/results.md`** (created by this ticket, via the new
`dipnet.eval.results.record_result`). On 12 synthetic strips, 96 features:

| tolerance | precision | recall | F1 |
|---|---|---|---|
| 0.1 m | 0.561 | 0.719 | 0.630 |
| **0.3 m** | **0.691** | **0.885** | **0.776** |
| 0.5 m | 0.707 | 0.906 | 0.795 |
| 1.0 m | 0.715 | 0.917 | 0.804 |

Orientation error: median 30.9 deg, P90 83.3 deg.

**The baseline is tuned, deliberately.** The first guess (threshold 3 sigma)
gave F1 0.507. Sweeping the peak threshold and separation found 0.5 sigma /
0.05 m at F1 0.776. A weak baseline would make every later claim meaningless,
so it gets its best operating point. The sweep used **synthetic** strips, never
the real test set - tuning a baseline on the data it is scored on would be
rigging the comparison the other way, and the model gets the same protocol.

Two things the write-up must say, both already in the results note:

1. **Type accuracy is not a capability here.** A Hough transform over sinusoid
   space finds where a planar feature is, not what kind it is, so every pick
   gets the same class and the type-accuracy column is just that class's
   prevalence. Inventing a classifier to flatter the number would have been
   worse than reporting it honestly.
2. **Confidence is a score, not a probability.** It is vote strength relative
   to the strongest vote in the strip, so its ECE (0.269) measures what that
   score is worth, not how well calibrated the baseline is.

The orientation error is poor (median 31 deg) and that is mostly grid
resolution: one bin is 3.7 deg of dip and 10 deg of azimuth, and only one
orientation is kept per depth. A finer grid would help but spreads votes
thinner. This is the honest ceiling of the classical method as built, and it
is where GE-0017's RANSAC fitting should show a clear gain.

New shared infrastructure: `dipnet.eval.results.record_result` writes
`docs/results.md`, keyed by run name, so re-running an experiment replaces its
row rather than appending a contradicting second one.
