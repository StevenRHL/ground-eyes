---
id: GE-0020
title: Masked-autoencoder pretraining on real FMI, and experiments 4 and 5
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0035]
branch: ge-0020-mae-pretraining
---
## Goal
Teach the encoder what real FMI texture looks like before it is ever asked to
segment it, then measure what that buys and how much labelled real depth is
worth on top of it.

## Acceptance criteria
- [ ] The 58-32 required files downloaded and their checksums recorded
      (`SchlumbergerData.zip`, 268 MB, and the dip LAS - both inside the 2 GB
      guardrail; the optional 2.14 GB archive needs no go-ahead since GE-0046 -
      fetch it with `--yes` and record its size in the notes)
- [ ] An unlabelled real-strip loader: 58-32 DLIS to normalised strips plus pad
      mask, through the existing `dipnet.io.dlis` and `dipnet.model.data`
      path, so a pretraining strip and a training strip are the same object
- [ ] MAE pretraining of the encoder on unlabelled real strips (58-32, and
      16A's fine-tune block if it helps - never a 16A test depth, asserted by a
      test), with its own config and a reconstruction curve
- [ ] The committed supervised recipe re-run from the pretrained encoder,
      unchanged in every other respect, so experiment 4 is a one-variable
      comparison
- [ ] Experiment 4: with against without pretraining, on real 16A, each model
      read at **its own** swept threshold, reporting F1 **and** the per-block
      masked-pixel fraction so it is comparable with GE-0036's row
- [ ] Experiment 5: fine-tuned on 0, 10, 25, 50 and 100 m of labelled real
      depth, using the nested prefixes already in
      `configs/splits.yaml` (`label_efficiency_md_stops_m`), each stop's value
      reported with its split-half stability (ADR 0003 decision 4)
- [ ] Rows and figures in `docs/results.md`, including the fine-tune-block
      budget table ADR 0003 asks for
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
**Rescoped and promoted on 2026-11-24.** This ticket used to be the one to cut
first if time ran short (MVP.md section 10) and sat at `priority: low`. It is
now one of the two levers on the project's largest measured problem, so it is
high, and `depends_on` moved from GE-0018 to GE-0035 - the measurement that
says whether the encoder or the generator is the thing to change.

**Why it matters now.** GE-0031 measured the same checkpoint at pick F1 0.749
and precision 1.000 on held-out synthetic against 0.235 and 0.136 on real 16A,
with a mask three times too dense on real rock. The network has never seen real
granite; MAE pretraining is the only thing in the MVP that shows it any,
without labels and without touching a test depth.

**Sequencing with GE-0036.** The two levers are independent and both cheap to
state, expensive to run. Whichever lands second must re-state its baseline on
the winning generator - otherwise experiment 4 compares a pretrained model
trained on calibrated data against an unpretrained one trained on the old data,
and credits pretraining for the generator's work. `depends_on` deliberately
does **not** include GE-0036 so the two can be run in either order, but the row
must name which generator it used.

**What pretraining cannot fix.** Orientation on 16A. GE-0026 swept every
reading of that image's azimuth axis and established none of them, so the
azimuth half of a real-well orientation error carries an unmeasured rotation
and is not addressable from the model side at any level of fit or realism.

**Cheapest honest version, if the budget is tight.** Pretrain on 58-32 only,
skip IODP entirely (it is optional in MVP.md section 4 and a different tool on
different rock), and run experiment 5 at three stops rather than five. The
shape of the label-efficiency curve is the result; its resolution is not.
