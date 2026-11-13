---
id: GE-0020
title: Masked-autoencoder pretraining and experiments 4 and 5
module: dipnet
owner: ml-engineer
priority: low
depends_on: [GE-0018]
branch: ge-0020-mae-pretraining
---
## Goal
Test whether pretraining on unlabelled real FMI shrinks the sim-to-real gap and how much labelled data helps.

## Acceptance criteria
- [ ] MAE pretraining of the encoder on unlabelled FORGE 58-32 strips (optionally IODP)
- [ ] Experiment 4: with vs without pretraining
- [ ] Experiment 5: fine-tune on 0, 10, 25, 50, 100 m of real labelled depth from the fine-tune block
- [ ] Rows in `docs/results.md`

## Notes / handoff
Cut first if time runs short (MVP.md section 10).
