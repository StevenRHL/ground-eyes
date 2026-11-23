---
id: GE-0016
title: Train the U-Net on synthetic data
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0015]
branch: ge-0016-unet-training
---
## Goal
Per-pixel on-a-sinusoid and feature-type segmentation, trained on synthetic data.

## Acceptance criteria
- [x] Small U-Net (ResNet-18 encoder is enough) outputting on-sinusoid and type maps
- [x] Training script driven by YAML config + seed; runs on `mps`, CUDA or CPU
- [x] Pad mask excluded from the loss
- [x] CPU smoke test trains a few steps on tiny synthetic data in CI
- [x] Weights saved outside git

## Notes / handoff

All five criteria met, with one honest caveat on the second: **CUDA is written
but could not be exercised** - this machine has Metal and no CUDA device. `mps`
and `cpu` are both verified by running them. The CUDA branch is three lines and
raises rather than falling back silently, which is the behaviour that matters;
it still wants one real run on Colab or Kaggle before anyone trusts it.

### What was built

- `dipnet.model.unet` - the network. 3.6M parameters at the committed config:
  a ResNet-18 block layout (`[2, 2, 2, 2]`) at half width, two heads
  (on-feature and class), full input resolution preserved through the stem.
- `dipnet.model.data` - strips to tensors: per-strip log-and-standardise, the
  pad mask as a second input channel, depth-only tiling, and a shuffle buffer.
- `dipnet.model.losses` - the two masked losses.
- `dipnet.model.train` - the loop, `python -m dipnet.model.train`, plus `load`
  to rebuild a network from a checkpoint.
- `configs/train.yaml`, and torch added to the workspace.
- 64 tests in `modules/dipnet/tests/test_model.py`, the whole file in 1.2 s.

### Three decisions worth knowing about

**The pad mask is an input channel, not a fill value.** A quarter to a half of
every strip is gap. The network is told where the gaps are and the loss skips
them, so the cheapest way to improve the loss is not "predict background
wherever the tool lost contact". Two tests pin this: moving the predictions
*inside* the gaps must not move the loss by a single float.

**Azimuth wraps, so the convolutions wrap.** Column 359 and column 0 are
neighbours on the borehole wall, and a sinusoid crossing that seam is one
feature. Every 3x3 convolution uses circular padding, and inputs are padded up
to the encoder's granularity circularly in azimuth and by replication in depth,
then cropped back - so a caller can pass the real 180-column strip without
knowing the stage count. The one wart: `padding_mode` applies to both axes, so
depth also wraps by the single pixel a 3x3 kernel reaches. That is a smaller
error than a zero border at the azimuth seam, and it is noted in the code.

**The shuffle buffer is load-bearing, and was found by the loss going the
wrong way.** A 512-row strip cut into 128-row tiles yields exactly four, so a
batch of four taken in order is *one strip* and carries only that strip's
classes. Trained that way the class head oscillated between strips and its loss
climbed from 0.58 to 1.79 over 150 steps - past the 1.39 of guessing uniformly
between four classes. Drawing each batch from a 64-tile buffer fixed it. The
other half of that fix was logging: a single batch's loss at batch size 4 swings
further than the whole run's trend, so the loop logs the mean since the last
line and `final_loss` is that mean, not the last batch.

### What has *not* been done

Nothing here is evaluated. There is no accuracy number, no F1, no row in
`docs/results.md` - a training loss is not a result (MVP.md section 11), and
the ticket does not ask for one. 800 steps brings the loss from 2.97 to about
1.7 and it was still falling; the committed `steps: 2000` is a starting point,
not a tuned schedule, and nobody has swept the learning rate.

### For GE-0018 (the next step)

`train()` returns the network as well as the checkpoint path, and `load()`
rebuilds one from disk with its architecture read off the checkpoint rather
than guessed. So a predictor for `experiments/05_first_real_eval.py` is:
threshold the on-feature logits into a mask, take the class from the type head,
hand both to `dipnet.fit.fit_mask`. That slots into `main`'s `predictors` map
and produces the sim-to-real number from the existing run.

Two things to expect when it does. The real image is in conductivity and the
generator draws resistivity - per-strip standardisation removes scale and
offset but **not that inversion**, so a model trained only on synthetic may
read real features with the wrong polarity. And `configs/fit.yaml` has been
waiting for a real predicted mask to revisit its 85 degree ceiling; GE-0018's
`edge-ransac` row was the first noisy mask it ever saw, and a model's will be
the second.
