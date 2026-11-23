---
id: GE-0031
title: Train DipNet to a measured fit and raise segmentation accuracy
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0019]
branch: ge-0031-fit-and-accuracy
---
## Goal
Give the training loop a held-out validation stream so over- and underfitting
can be measured at all, then train the network to the point where the
validation curve says it is neither, and report the pick-level accuracy that
follows from it.

## Acceptance criteria
- [ ] `dipnet.model.train` evaluates a held-out synthetic stream on a fixed
      interval: loss, on-feature pixel precision/recall/F1/IoU, type accuracy
- [ ] Validation seeds provably disjoint from the training stream's seeds, with
      a test that asserts it
- [ ] Best-on-validation checkpoint selection, and the history saved beside the
      weights so a run can be re-read without retraining
- [ ] An experiment script that writes the train-vs-validation curve as a
      figure and the fit verdict (over / under / neither) to `docs/results.md`
- [ ] Underfitting closed: held-out on-feature pixel F1 materially above the
      0.370 the GE-0019 ensemble member reaches, with train and validation
      within a stated gap of each other
- [ ] Pick-level F1 and orientation on a held-out synthetic block re-measured
      with the new checkpoint, through the existing `dipnet.eval` path
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
### What the diagnostic found

A diagnostic of the GE-0019 ensemble member `dipnet-ensemble-0.pt` showed the
fit is the problem and that it is **underfitting, not overfitting**. On 24
strips each, pixel F1 was **0.312 on strips it trained on** against **0.370 on
strips it never saw**, with precision 0.20/0.24 at recall 0.70/0.79. The
generalisation gap is negative, so there is nothing to regularise; the mask is
roughly four times too fat, which is the upstream cause of the saturated
40-candidate-per-block fitter and the 0.113 precision on 16A.

`configs/train.yaml` said 2,000 steps was "enough to see the loss settle" and
asked to be raised for a real run. That was most of it.

### The larger finding: the threshold was wrong, not untunable

`predict.py` argued a half was the right cut *because* the on-feature head is
trained with the rare class weighted up by about thirty, so its sigmoid is not
a calibrated probability, and "a threshold swept against them would be fitting
one unknown to another". The premise is true; the conclusion was backwards.
The weighting is exactly why a half is the wrong cut, and the second unknown
stops being unknown once there is a held-out synthetic set with exact labels.

Swept on held-out strips, the **same GE-0019 weights** score:

| threshold | precision | recall | F1 |
|---|---|---|---|
| 0.50 | 0.242 | 0.786 | 0.370 |
| 0.95 | 0.835 | 0.606 | **0.702** |

Nearly double the pixel F1 for no retraining. The swept value is now written
into the checkpoint beside the weights it belongs to, and
`dipnet.model.ensemble` reads each member at its own - the value moved between
0.78 and 0.93 across runs, so one number across an ensemble would put some
members at the wrong operating point and then call the difference
disagreement, which is the signal the confidence is built from.

### The gap is measured like for like

First cut compared the running training loss against the held-out loss. Those
are not the same measurement: the running loss is taken in training mode, batch
by batch, from weights the pending step has not improved yet, and all three
biases flatter the gap towards "not overfitting" - the one conclusion the
measurement exists to be able to refuse. The loop now holds a second fixed set
drawn from training seeds the run provably consumes and scores it in eval mode
at the held-out threshold at the same moment.

### Soft Dice: implemented, measured, switched off

Matched 1,500-step runs differing in nothing else put held-out pixel F1 at
**0.642 at weight 0, 0.643 at 1.0, 0.645 at 3.0** - inside the noise, for a
term that costs time on every step. Kept in the code, tested, and available for
the realism ablation; `dice_weight: 0.0` in the committed config.

### Still to do

- [ ] The 24,000-step run is in flight; read its curve for where F1 plateaus
- [ ] Run `experiments/07_fit_and_accuracy.py` for the verdict and the
      `07-model-synthetic` pick-level row
- [ ] Decide the ensemble: 3 members at the plateau length, then re-run
      `experiments/06_ensemble_calibration.py` on real 16A. The real data is
      present locally (13 GB under `data/raw`), so this is runnable.

### Out of scope, deliberately

The real-data **orientation** problem. GE-0026 swept every reading of 16A's
azimuth axis and established none of them, so the azimuth half of an
orientation error on that well carries an unmeasured rotation inside it and is
not addressable from the model side at any level of fit. Orientation accuracy
is reported on synthetic strips, where the planes are drawn onto the image and
the answer is known; the real-well rows are depth accuracy.

`services/` is untouched - the backend agent's area under MVP.md section 7 - so
the **served** path still reads checkpoints at a hard-coded half. That is
GE-0032, and it is worth doing: it is the difference between serving F1 0.370
and 0.702 from the same file. `services/worker/tests/test_worker.py` was edited
only to add the new required `TrainConfig` fields.
