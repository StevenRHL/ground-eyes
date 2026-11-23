---
id: GE-0019
title: Ensemble confidence, calibration and experiment 7
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0018]
branch: ge-0019-ensemble-calibration
---
## Goal
Each pick gets a calibrated confidence from ensemble disagreement.

## Acceptance criteria
- [x] Ensemble of 3-5 models with different seeds
- [x] Confidence from disagreement in fitted orientation, calibrated on the 16A fine-tune block only
- [x] Expected calibration error and reliability diagram reported
- [x] Experiment 7: share of picks needing review at a confidence threshold, and remaining error
- [x] Rows in `docs/results.md`

## Notes / handoff

All five criteria met. The machinery works; **the model underneath it does
not**, and the numbers say so rather than hiding it.

### What was built

- `dipnet.model.predict` - one function, `segment`, lifted out of
  `ge_worker.interpret` where GE-0022 first needed it. How the two heads
  combine is a statement about what the model means and belongs next to the
  network; the API and the ensemble both call it now.
- `dipnet.model.ensemble` - five members, grouped picks, confidence from
  disagreement.
- `dipnet.eval.calibration` - isotonic regression (pool-adjacent-violators, no
  new dependency), reliability curves, and the review curve.
- `dipnet.eval.splits` gained `block_strip` and `overlap`, which experiment 5
  had been carrying privately; experiment 5 now imports them.
- `experiments/06_ensemble_calibration.py`, two figures, a row in
  `docs/results.md`, and 46 tests.

### The confidence, and why it is a product of two things

A candidate's score is **how many members found it** times a decaying function
of **how far apart their fitted orientations are**. Both halves are
disagreement, and the first is not optional: a pick one member found very
precisely has an orientation spread of zero because there is a single number in
it, and without the agreement term it would score a perfect 1.0. That is the
failure the whole module exists to avoid, and there is a test pinning it.

### What the run found

- **ECE 0.090 raw** on the fine-tune block. The post-calibration figure is
  in-sample by construction and is reported as such - it says the curve was
  fitted, not that the confidence transfers.
- **Orientation remains at chance**: median 61.2 degrees against an isotropic
  null's 60, and 0.000 of matched picks within 10 degrees. The fourth
  independent sighting of this, after GE-0028, GE-0026 and GE-0018.
- **The ensemble fills the depth axis rather than picking out of it.** 758
  candidates against 93 published picks - 9.5 per 2 m block against the 10 that
  a block can hold at the 0.2 m grouping tolerance, 95 per cent saturation.
  Every member sits at the fitter's 40-feature ceiling in every block, so
  recall is high for the same reason "fracture everywhere" has high recall.
- **The review queue does not work yet, and the reason is sharper than a bad
  score.** The isotonic fit collapses almost every pick onto a single
  probability, because on the fitting block there was nothing to separate them
  by. A review queue needs the confidence to *order* the picks; this one does
  not. That is a more useful finding than a poor error rate because it points
  at where the problem is.

### Why the review curve's thresholds are quantiles

The first version used absolute thresholds every 0.05. Every point landed at a
review share of 0 or 1, because this model's calibrated confidences all sit
below 0.25 - the curve had no interior and the figure measured nothing. Taking
thresholds at quantiles of the observed confidence puts the resolution where
the data is, and is also how MVP.md section 6.6 phrases experiment 7 (the
*share* of picks needing review). The write-up now states how many thresholds
came out distinct, so a short table reads as the measurement it is rather than
as a formatting failure.

### For GE-0021 (cross-well), which this unblocks

Two things to carry over.

The members are 2,000-step runs of a network GE-0016 left still improving, and
nothing here has been tuned - not the learning rate, not the 20-degree spread
scale, not the 0.5 segmentation threshold. **Before spending a cross-well run
on this model, train it properly.** A cross-well number from these weights
would measure the same saturation on a second well.

And the saturation is the first thing to fix, not the orientation. While every
member returns 40 picks per 2 m block the fitter's output is set by
`configs/fit.yaml`'s ceiling rather than by the image, so no confidence built on
top of it can separate anything. That is probably a segmentation threshold and a
`max_features` question rather than a modelling one.
