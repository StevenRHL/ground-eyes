---
id: GE-0034
title: Retrain the ensemble on the real-label recipe and re-record experiment 6 on 16B
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0076, GE-0079]
branch: ge-0034-retrain-the-ensemble
---
## Goal
Replace the stale synthetic-only ensemble with three members fine-tuned on
real labels, so the uncertainty the product reports is measured across
members rather than read off one network, and re-record experiment 6 on 16B.

## Acceptance criteria
- [ ] Three members fine-tuned from seeds 0, 1 and 2 on the winning real-label
      recipe (GE-0074, plus GE-0078 and GE-0079 where they won on validation),
      each under its own checkpoint name
- [ ] Each member keeps its own best step and its own pick-F1 threshold, both
      chosen on 58-32's validation block (`Ensemble.member_thresholds`)
- [ ] The ensemble's calibration fitted on 58-32's validation block alone
      (GE-0076's step), never on 16B or 16A
- [ ] `experiments/06_ensemble_calibration.py` re-run on 16B and recorded,
      replacing the stale `06-ensemble-test` row, with the thresholds it used
      stated in the row's note
- [ ] Experiment 7 of MVP.md section 6.6 (review savings) restated against the
      new numbers, including whether the confidence now *orders* picks
- [ ] The stale-rows notice in `docs/results.md` for `06-ensemble-test` removed
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
**Rescoped on 2026-11-30.** The original ticket retrained synthetic-only
members on `configs/train.yaml` and scored them on 16A. GE-0074 and GE-0075
made that recipe the losing one: the real-label model scores F1 0.563 on 16B
against 0.426 for the synthetic model, and 16B is the only well where
orientation is a measurement. Retraining the old recipe would re-record a row
nobody would quote. The history below is kept as the record of why the old
row is stale; its numbers describe the synthetic recipe. Unblocks GE-0056.

Split out of GE-0031 rather than done inside it, so that a finished ticket did
not sit in `doing/` for 4.5 hours of GPU while GE-0032 and GE-0033 waited on
it. It was never in GE-0031's acceptance criteria.

**Why the current row is stale.** `06-ensemble-test` (precision 0.113, recall
0.925, F1 0.202 on 16A) came from five members trained for 2,000 steps and read
at a threshold of 0.5. GE-0031 measured that recipe as underfitted - held-out
pixel F1 0.370 at 0.5, 0.596 at its own swept threshold, against 0.718 for the
24,000-step model - and the fat mask it produces is why the fitter saturates
its 40-feature ceiling in every block, which is what a recall of 0.925 at a
precision of 0.113 actually means.

A single 24,000-step member read at 0.93 already scores precision 0.136 and F1
0.235 on the same blocks (measured in GE-0031 but deliberately not recorded,
because a one-member ensemble has a meaningless ECE). So this ticket should
move the row, and the point of running it as a proper ensemble is the
confidence column rather than the F1.

**Three members, not five.** MVP.md section 6.3 asks for three to five. Three
at 24,000 steps is about 4.5 hours; five would be 7.5 for a confidence estimate
that is unlikely to change shape. Raise it if the disagreement signal looks too
coarse.

**Expect the headline to stay poor, and say so.** GE-0031 found the mask is
roughly three times too dense on real rock - about 11.6% of a block's live
pixels against the generator's 4% - because the generator does not model the
texture the real image has. Better members will not fix that; GE-0033 (fit the
threshold on the reserved fine-tune block) and GE-0020 (pretraining) are what
address it. Orientation on 16A stays at chance regardless, because GE-0026
established no azimuth reference for that image.

**GE-0033 changed what a real run should be read at.** Swept on the reserved
fine-tune block, the same weights score pick F1 0.054 at the 0.93 a checkpoint
carries and 0.273 at 0.9995, because the synthetic-swept value leaves the mask
dense enough that the fitter returns its 40-feature cap in every block. The
value is in `configs/predict.yaml` with its caveats; `dipnet.model.predict`
has a `Thresholds` loader for it. Nothing reads it on a real run yet, and this
ticket is the first that should - otherwise it will re-record the stale row at
a threshold GE-0033 measured as five times worse.

**The type number needs its threshold printed beside it.** GE-0035 read the
same checkpoint over the same blocks at two cuts and the type head collapsed
onto a *different* class at each: `conductive_fracture` at the checkpoint's
stored 0.93, `resistive_fracture` at the real-domain 0.9995 that GE-0033
fitted. GE-0033 had reported the class as a property of the checkpoint, because
the GE-0019 ensemble lands elsewhere; it is not even that. So a type accuracy
quoted on real data is reporting the operating point as much as the model, and
this ticket is the one that is meant to settle that row. If it quotes a bare
number the ambiguity re-enters through the result that exists to remove it.

What *is* stable across both checkpoints and both cuts: `bed_boundary` takes
under 1% of the marked pixels everywhere, while the generator draws all four
classes and the network learned all four on synthetic. `induced_fracture` is
different and the distinction matters for this ticket - it takes 11.8-22.7% of
marked *pixels* and never appears among matched *picks*, so it survives the
segmentation and not the fitter.

Note the two rows are not comparable as they stand: GE-0033's is one member
un-grouped on 47 fine-tune blocks, this one is several members grouped into
candidates on the test blocks.

**Each member names its own checkpoint.** A training run used to write to the
checkpoint name in `configs/train.yaml` whatever it was configured as, so each
member had to be moved aside before the next run started and GE-0031 lost a
checkpoint exactly that way. GE-0047 added the flag, so the hazard is gone
rather than documented:

```bash
for s in 0 1 2; do
  uv run python -m dipnet.model.train --seed $s --checkpoint-name dipnet-ensemble-$s.pt
done
```

`experiments/06_ensemble_calibration.py` globs `dipnet-ensemble-*.pt`; the
GE-0019 members are parked under `ge0019-ensemble-*.pt` and should stay there
so the comparison remains identifiable.
