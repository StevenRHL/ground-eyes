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
- [ ] Small U-Net (ResNet-18 encoder is enough) outputting on-sinusoid and type maps
- [ ] Training script driven by YAML config + seed; runs on `mps`, CUDA or CPU
- [ ] Pad mask excluded from the loss
- [ ] CPU smoke test trains a few steps on tiny synthetic data in CI
- [ ] Weights saved outside git

## Notes / handoff
Not started.
