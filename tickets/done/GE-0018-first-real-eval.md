---
id: GE-0018
title: First real evaluation on 16A and experiment 2
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0014, GE-0017, GE-0026]
branch: ge-0018-first-real-eval
---
## Goal
Measure the synthetic-only model on real FMI: the sim-to-real gap. Gate for Phase 4.

## Acceptance criteria
- [ ] `experiments/` script for experiment 2 runs model + fitting on the 16A test blocks
- [x] Scored with the shared eval code; compared with the Hough baseline
- [x] Figure and row in `docs/results.md`
- [ ] Gate: does it beat Hough on pick F1 and orientation error? If not, report the miss and the reason (do not change targets)

## Notes / handoff

**Two of four criteria are met. The other two need a model, and there is not
one: GE-0016 trains it and `dipnet/model/` is still an empty package.** Steven
chose to work this ticket anyway, knowing that. The criteria are left unticked
rather than reworded - the script runs *fitting* on the test blocks but no
model, and the gate is reported as not assessable rather than restated as a
comparison between two baselines.

### What was built

- `dipnet.eval.splits` (new): the first reader for `configs/splits.yaml`, which
  until now nothing in `src/` used - a test asserted its shape and that was
  all. Cuts a split into fixed-height blocks, never straddling the withheld
  fine-tune interval, and samples evenly across the well rather than from one
  end. 29 tests, mostly about leakage.
- `experiments/05_first_real_eval.py`: block selection, per-block hole diameter
  from the calipers, two predictors, shared scoring, figure, two results rows,
  gate verdict. 17 tests. About 35 minutes for the default 120 blocks.
- Rows `05-hough-real` and `05-edge-ransac-real` in `docs/results.md`, plus
  `docs/figures/first-real-eval.png`.

### What it found

**The Hough baseline had never been scored on real data at all.**
`docs/results.md` carried only `01-hough-synthetic`. Experiment 1's real path
cannot run: it reads the image through `ReadOptions` without a hole diameter,
and neither the baseline nor the fitter can turn an amplitude into a dip
without one. The processed file has six caliper curves rather than one number,
so the reader leaves it unset. Experiment 5 takes the median caliper per block.
**Experiment 1 is still broken and was deliberately not edited here** - it
belongs to GE-0014. Worth its own small ticket.

Over 120 blocks of 2 m (240 m, a sixth of the 1,526 m the test split and the
pick log share), holding 121 published picks:

| run | F1 | precision | recall | within 10 deg | median orientation |
|---|---|---|---|---|---|
| `01-hough-synthetic` | 0.731 | 0.613 | 0.906 | 0.552 | 6.6 deg |
| `05-hough-real` | 0.095 | 0.050 | 0.843 | 0.029 | 60.8 deg |
| `05-edge-ransac-real` | 0.179 | 0.110 | 0.479 | 0.034 | 61.4 deg |

1. **The baseline does not survive the trip to real rock.** Recall holds
   (0.906 -> 0.843) so it still finds roughly where features are; precision
   collapses (0.613 -> 0.050) - 2,033 predictions for 121 picks.
2. **Orientation on real data is chance, for both.** The orientation error is
   the angle between plane normals, whose median is 60 degrees for randomly
   oriented planes. Both sit at 60.8 and 61.4 with 3 per cent within 10
   degrees, while the same baseline on synthetic reaches 0.552 and 6.6 degrees.
3. **So there is no standing orientation number for a model to beat.** MVP.md
   section 10 asks the model to beat Hough on orientation error; Hough's
   real-data orientation is chance, so clearing that half of the gate will not
   by itself demonstrate anything. This is the third independent place the
   orientation problem has surfaced - GE-0028 (bimodal errors), GE-0026 (the
   image's azimuth reference could not be established), and now this. Whether
   they are one problem or three is not settled here.

### Two bugs found and fixed while building this

Both would have produced confident wrong numbers rather than errors:

- The predicted mask was thresholded twice. `detect_edges` already zeroes
  everything below its own 90th percentile, so taking the 99th percentile of
  what survives left the top 0.1 per cent of live pixels - 134 per block, and
  RANSAC fitted nothing. It is now the 90th percentile of survivors, the top
  1 per cent overall.
- Blocks were cut from the *image's* depth range. The 16A image starts at
  601 m and the pick log at 1681 m, so about 40 per cent of sampled blocks
  could hold no expert pick at all and every prediction in them scored as a
  false positive by construction. `Split.logged_md_range_m` now bounds the
  scored interval by where the expert log actually reaches.

### For whoever picks this up after GE-0016

Add a third entry to `main`'s `predictors` map - anything matching the
`Predictor` type, an image and a well name in, picks out - and the sim-to-real
number falls out of the same run, scored on the same blocks against the same
picks. Nothing else needs to change.

Two things to expect. The fitter's 85 degree ceiling has now been exercised on
a real noisy mask for the first time, which `configs/fit.yaml` says in as many
words it was waiting for; its note should be revisited with a model's mask
rather than an edge map. And `edge-ransac`'s type accuracy is 0 by construction
- a boolean mask carries no classes, so the fitter has nothing to vote on -
which a model's class mask will fix for free.
