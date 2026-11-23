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
Opened after a diagnostic of the GE-0019 ensemble member `dipnet-ensemble-0.pt`
showed the fit is the problem and it is underfitting, not overfitting: on
24 strips each, pixel F1 was **0.312 on strips it trained on** against
**0.370 on strips it never saw**, with precision 0.20/0.24 at recall 0.70/0.79.
Generalisation gap is negative, so there is nothing to regularise; the mask is
roughly four times too fat, which is the upstream cause of the saturated
40-candidate-per-block fitter and the 0.113 precision on 16A that GE-0019
reported.

`configs/train.yaml` says 2,000 steps is "enough to see the loss settle" and
explicitly asks to be raised for a real run. That is this ticket.

Out of scope: the real-data orientation problem. GE-0026 measured the image's
azimuth reference as unestablished, so the azimuth half of the orientation
error on 16A is not addressable from the model side and no amount of training
will move it. Dip is reference-independent and is worth reporting separately.
