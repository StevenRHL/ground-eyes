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
- [x] `dipnet.model.train` evaluates a held-out synthetic stream on a fixed
      interval: loss, on-feature pixel precision/recall/F1/IoU, type accuracy
- [x] Validation seeds provably disjoint from the training stream's seeds, with
      a test that asserts it
- [x] Best-on-validation checkpoint selection, and the history saved beside the
      weights so a run can be re-read without retraining
- [x] An experiment script that writes the train-vs-validation curve as a
      figure and the fit verdict (over / under / neither) to `docs/results.md`
- [x] Underfitting closed: held-out on-feature pixel F1 materially above the
      0.370 the GE-0019 ensemble member reaches, with train and validation
      within a stated gap of each other
- [x] Pick-level F1 and orientation on a held-out synthetic block re-measured
      with the new checkpoint, through the existing `dipnet.eval` path
- [x] `uv run pytest`, `ruff`, `mypy` green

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

### What the 24,000-step run produced

Best check at step 23,000. Held-out pixel F1 **0.718** at precision 0.900,
threshold 0.93, with a gap of **+0.040** - the held-out strips still score
*better* than seen ones, so there is no overfitting to speak of - and 93% of
the measured one-pixel ceiling of 0.775. Verdict: **neither**.

At the pick level on held-out synthetic, through the same `dipnet.eval` and
`configs/eval.yaml` as the baseline:

| | 01-hough-synthetic | 07-model-synthetic |
|---|---|---|
| pick F1 | 0.731 | **0.749** |
| precision | 0.613 | **1.000** |
| recall | 0.906 | 0.599 |
| within 10 deg | 0.552 | **0.900** |
| orientation median | 6.6 deg | **1.1 deg** |
| type accuracy | 0.414 | **0.760** |

Two open questions the run closed. The azimuth sampling mismatch is harmless:
at the real deliverable's 360 columns instead of the generator's 180 the mask
scores 0.723 against 0.718. And the pixel-optimal threshold is also
pick-optimal - 0.93 wins at both - which is the *opposite* of what the fitter's
asymmetry predicted, so the cheap pixel sweep is choosing the right point.

### Where the remaining error is, measured

Handed the generator's exact class mask, the same fitter reaches recall 0.868
at F1 0.921. Handed the model's, it reaches 0.599 at 0.749 with precision
1.000. So the network is **missing whole features rather than mis-fitting the
ones it finds**, and the gap belongs to its recall.

A sweep of the fitter's gates confirms there is little to win there: azimuth
span 120 -> 90 buys F1 0.749 -> 0.775 but gives back orientation within 5
degrees (0.870 -> 0.864), because a sinusoid fitted to a shorter arc is less
constrained in amplitude, which is what that gate exists to prevent.
`max_dip` 88 plus `min_inliers` 50 is worth 0.749 -> 0.755. `configs/fit.yaml`
is left alone.

### Real 16A, for context

Scored unrecorded (`--no-record`, one member, so its ECE is meaningless):
precision 0.136, recall 0.892, F1 **0.235** at the headline tolerance, against
the GE-0019 ensemble's 0.202 and the Hough baseline's 0.095. Orientation stays
at chance - 0.024 within 10 degrees, median 56.9 against an isotropic null of
60 - exactly as GE-0026 implies, and not addressable from the model side.

The precision is still poor because the mask is about three times too dense on
real rock: at 0.93 the real blocks hand the fitter ~16,800 masked pixels each,
11.6% of a block's live pixels against the generator's 4%, so it saturates its
40-feature ceiling in every block. A threshold swept on synthetic cannot fix
what the generator does not model. That is **GE-0033** (sweep it on the
reserved fine-tune block) and then **GE-0020** (pretraining).

### Capacity: measured, and a null

The gap is entirely in the high-bias direction, so capacity was the lever the
measurement pointed at. It was tried and it is not one. A `base_channels: 48`
run (8,076,965 parameters against 32's 3,592,133), identical in every other
respect and trained for the same 24,000 steps:

| | held-out pixel F1 | precision | recall | gap | pick F1 | within 10 deg |
|---|---|---|---|---|---|---|
| `base_channels: 32` | 0.718 | 0.900 | 0.597 | +0.040 | **0.749** | **0.900** |
| `base_channels: 48` | **0.722** | 0.904 | 0.601 | +0.033 | 0.737 | 0.878 |

2.25x the parameters and 1.7x the wall clock for +0.004 pixel F1 and **-0.012
pick F1**. The two curves tracked each other to within noise at every check
from step 500 to step 24,000, through the cosine decay, and both came out
**neither** over- nor underfitted. So the committed width is unchanged at 32,
and the next person should not re-run this.

**These six numbers are not in `docs/results.md` and should not be quoted as
results.** They were produced by the same `experiments/07_fit_and_accuracy.py`
path but recorded nowhere, the same way the real-16A figures below were. The
reason is that they change no decision - 32 was already the committed value and
stays - while recording them properly would mean keeping a second checkpoint
alive and spending another 2.3 hours to regenerate it. If that trade ever looks
wrong, the run is `uv run python -m dipnet.model.train --base-channels 48`.

### The checkpoint behind the recorded rows had to be regenerated

`models/dipnet-synthetic.pt` was destroyed during this ticket: the capacity run
above writes to the checkpoint name in `configs/train.yaml` like any other run,
and renaming its output afterwards took the 32-channel file with it.

Nothing was lost. `models/` is gitignored (MVP.md section 11: never commit
weights) and `configs/train.yaml` carries `seed: 0`, so the run is reproducible
from the config and the seed and nothing else - which is exactly the claim that
file makes about itself. It was regenerated with:

```bash
uv run python -m dipnet.model.train
```

**And the claim held exactly, which is worth recording as its own result.** The
regenerated run reproduced every figure in `docs/results.md` to the digit:
best step 23000, held-out pixel F1 0.718 at precision 0.900 and recall 0.597,
swept threshold 0.93, type accuracy 0.694, gap +0.040, verdict `neither`. Not
within a tolerance - identical, including the per-check training log from step
200 onward and both regenerated figures byte for byte. Re-running experiment 7
against the new checkpoint changed no number in `docs/results.md` either; it
only *added* the fitter-ceiling table, which the script has produced since this
branch added it but which had never been re-recorded because the intervening
runs all used `--skip-picks`.

That is a stronger statement than the config comment makes. Determinism across
a 24,000-step `mps` run was assumed, not tested, and floating-point reductions
on Metal are not generally order-stable; it is now tested, once.

A copy is parked at `models/ge0031-synthetic-seed0.pt`, because the hazard that
destroyed the original is still live: `checkpoint.name` is fixed in the config
with no CLI override, so *any* future run of any width overwrites
`models/dipnet-synthetic.pt`. GE-0034's retrain loop documents the same `mv`
-aside guard.

`models/dipnet-wide48.pt` (33 MB, the losing width) is still on disk and is
nobody's input. Delete it whenever convenient; it is left in place because
MVP.md section 11 asks before deleting files.

### The ensemble retrain is GE-0034

The `06-ensemble-test` row in `docs/results.md` (F1 0.202 on real 16A) was
produced by five members trained at the old 2,000 steps, which this ticket
measured as underfitted. Refreshing it means retraining three members on this
recipe and re-running `experiments/06_ensemble_calibration.py` - about 4.5
hours of GPU, and never part of this ticket's acceptance criteria. It is
**GE-0034** so that a finished ticket does not sit in `doing/` holding up
GE-0032 and GE-0033, both of which declare `depends_on: [GE-0031]`.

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
