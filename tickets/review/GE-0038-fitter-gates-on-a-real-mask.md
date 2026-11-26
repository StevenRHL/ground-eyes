---
id: GE-0038
title: Revisit the fitter's gates against a real predicted mask
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0033]
branch: ge-0038-fitter-gates-real-mask
---
## Goal
Choose `configs/fit.yaml`'s `max_features` and `max_dip_deg` against a real
predicted mask, which is the condition the file itself says they must be
chosen under and which did not exist until GE-0031 trained a model.

## Acceptance criteria
- [x] `max_features` swept on the 16A fine-tune block, reporting precision,
      recall and F1 at the headline tolerance, and how many features a block
      actually wants when it is not capped
- [x] `max_dip_deg` re-measured at 85 against 88 on a real mask, answering the
      question `configs/fit.yaml` leaves open in writing
- [x] `min_inliers` and `min_azimuth_span_deg` reported at the chosen cap, since
      a cap that stops binding exposes whatever gate is next
- [x] Held-out synthetic re-scored at any changed value, so a real-data gain
      bought by loosening a gate shows its cost on the data where the answer is
      known
- [x] Fitted on the fine-tune block only, asserted by a test, with split-half
      stability for every chosen value (ADR 0003 decision 4)
- [x] A row in `docs/results.md`, and `configs/fit.yaml` updated with the
      measurement behind each value it changes

## Notes / handoff
Opened by GE-0033, which found the cap binding and the threshold not.

**What GE-0033 measured.** Sweeping the on-feature threshold over the
1800-1900 m fine-tune block, the fitter returned its `max_features` ceiling of
40 features in **every** block at **every** threshold from 0.50 to 0.98, while
the masked share of live pixels fell from about 26% to about 6%. It comes off
the cap only in the last part of the grid, and by then the mask is thin enough
that the counts fall away steeply (about 35, 29, 15 and 4 features a block
through 0.99 to 0.999). So across the whole usable range the number of picks a
block reports is a property of `configs/fit.yaml` and not of the model, the
image or the threshold - and the published precision of 0.113 is a count of
predictions the cap chose, not of features the model found.

**Two values, with different standing.**

`max_features: 40` is the one that binds, and its comment is the thinnest
justification in that file: "Most features read off one strip". It was never
measured. The sweep needs to establish what a real block wants when it is not
capped, and whether precision improves or merely trades against recall when the
cap moves.

`max_dip_deg: 85` is different: the file already contains the measurement and
the reason it was not taken. 88 scored better on synthetic (F1 0.880 against
0.869, recall 0.819 against 0.799) and was refused because at 88 degrees the
amplitude is 3.1 m, five times the strip height, so the fit extrapolates far
beyond its 120 degrees of azimuth span - "exactly what would misfire on a real,
noisy predicted mask - which cannot be tested until there is a model to produce
one (GE-0016). **Revisit this value then, with a real mask, rather than on the
simulator.**" That model now exists and this ticket is that revisit.

**Expect this to interact with the sim-to-real program, not replace it.** The
cap binds because the mask is several times too dense on real granite, which is
the generator's problem (ADR 0003). Raising the cap lets the fitter report more
of a mask that is still wrong; it may improve the numbers while making the
underlying gap less visible. So run it *after* GE-0036 or GE-0020 if either is
close, and if it is run first, re-measure afterwards rather than assuming the
chosen cap survives a better mask.

---

## Done 2026-11-26

**Both values survive the measurement, and neither changes. That is the
result, not a shortfall.** `experiments/13_fitter_gates.py` swept
`max_features` from 5 to 200 against `max_dip_deg` at 85 and 88 - twelve gate
settings - on the mask `models/dipnet-synthetic.pt` produces over the 47
reserved fine-tune blocks of 16A at `configs/predict.yaml`'s real-domain
threshold. One forward pass and one mask per block, so every row fits the same
pixels and a difference between rows is a difference between gates.
`13-fitter-gates` in `docs/results.md`.

**`max_features` cannot be chosen on score, and measuring that was half the
work.** F1 moves **0.004** across the entire sweep, against 0.010 for one more
matched pick and a **0.117** disagreement between the two halves of the very
block the value would be fitted on. The first version of this experiment chose
cap 10 over 40 on that 0.004 and it was wrong to - exactly the overfitting ADR
0003 decision 4's split-half check exists to catch. The decision rule was
rewritten around what *binds* instead, reusing `one_pick_f1` from
`experiments/08_real_threshold.py` as the unit of "is this difference real".

What the sweep does separate:

- **A real 2 m block of 16A holds 3.2 fitted features** at this operating
  point. The number `configs/fit.yaml` never had behind its cap.
- **Binding stops at 20.** Below it the ceiling discards candidates the fitter
  found (cap 5: 2.3 features a block, recall 0.415 against 0.528). At 20 and
  above every setting returns identical candidates.
- **40 stays.** It costs the fitter nothing, every non-binding cap is
  measurement-identical, and the headroom matters for the thinner masks GE-0049
  and GE-0020 should produce, where a tighter ceiling could start binding with
  nothing to notice it. `configs/fit.yaml`'s justification changed from "Most
  features read off one strip" to the measurement.

**`max_dip_deg` is not load-bearing on real 16A, which is a cleaner answer than
either side of the question.** 85 and 88 return identical features a block and
identical precision, recall and F1 at *every* cap. No candidate with a dip
between them survives `min_azimuth_span_deg` on this mask, so the misfire
`configs/fit.yaml` predicted cannot happen - nothing reaches the ceiling at
all. The prediction is neither confirmed nor refuted and the file now says so.
85 stays as the conservative reading; the two remain separable on synthetic,
where features really do reach 85 degrees, so this is not evidence for raising
it.

**The gate underneath, which this ticket asked for.** At the point where the
cap stops binding the fitter is stopped by `min_azimuth_span_deg` (120) or
`max_dip_deg`, refusing the 572 masked pixels a block it leaves unexplained
against a `min_inliers` of 60. Both are reported, not fitted - changing them was
not in scope and neither is implicated by anything measured here.

**GE-0033's published figure, scoped rather than overturned.** Its finding that
the fitter sat on its 40-feature ceiling in every block stands for the
thresholds it swept: at 0.50 to 0.98 the mask is dense and the 0.113 precision
on 16A was indeed a count the cap chose. It does not stand at the 0.9995 a real
run now reads, where the mask is 0.66% of live pixels and the cap is
irrelevant. The confound was real and is now bounded to where it applies.

**A limit on both values that neither ticket had written down.** This cap was
swept at a threshold that was itself swept with the cap pinned at 40. They were
each chosen under the other, and the reason the cap stops binding is partly
that the threshold was pushed out until it did. Neither is independently
optimal and they want re-fitting **jointly**. Recorded in both files and in the
row; GE-0049 and GE-0020 should each re-fit the pair together rather than one at
a time.

**Decision recorded under MVP.md section 11: `configs/predict.yaml`'s
real-domain threshold was not re-fitted.** That file asked for a re-fit "after
GE-0038 (uncap the fitter)", and the premise turned out false - there was
nothing to uncap at that threshold, so a re-fit would have swept the same masks
to the same answer. The instruction in the file was corrected to name GE-0049
and GE-0020 instead, with the entanglement note above.

**Scope added on purpose, also under section 11: the `model_predictor` that
GE-0049 flagged as unowned.** `experiments/05_first_real_eval.py` held only
`hough` and `edge-ransac`, so no checkpoint had ever been scored on the real
**test** blocks against the published picks - GE-0049's notes name this as
needed by GE-0020 and GE-0034 too, "whichever gets there first". This was the
defensible place for it: GE-0038 is the ticket that establishes the cap was
what the old precision measured, so it is the ticket that should restate the
row with the gates chosen on purpose. It reads `configs/predict.yaml`'s
real-domain value rather than the checkpoint's synthetic one (GE-0033 measured
that difference as pick F1 0.054 against 0.273), and the row names both the
threshold and the weights. `--checkpoint` is optional, so a fresh clone with no
`models/` still scores the two baselines.

Two write-ups in `05_first_real_eval.py` went stale the moment a model row
existed and were corrected rather than left: "There is no model: GE-0016 trains
it and `dipnet/model/` is an empty package", and `edge-ransac`'s "It still
cannot be tested *with a model*".

**And a third, which mattered much more: the Phase 4 gate was being
misreported.** `_gate_text` said "not assessable... The model does not exist" -
in a run that now scores one. Left alone it would have published a *missing*
verdict for a gate the same run had evidence on. It was rewritten to report
MVP.md section 10's two halves separately, because they fall differently:

- **Pick F1: the model beats the baseline.** `05-model-real` scores 0.237
  against `05-hough-real`'s 0.095 and `05-edge-ransac-real`'s 0.179, at the
  headline tolerance, on 120 test blocks holding 121 published picks. The
  baseline buys its recall with far more predictions.
- **Orientation: not assessable on 16A, and not the model's fault.** Both rows
  sit at the isotropic null - median 59.7 degrees for the model and 60.8 for
  the baseline, against 60 for randomly oriented planes. GE-0026 established
  that this image's azimuth reference cannot be recovered, so **this half
  cannot be cleared on 16A at any level of model quality**. GE-0021 and 16B are
  the only route to it.

The text also says plainly what the row is not: precision is 0.180, so four in
five of its picks match no published one, and beating a baseline that is itself
poor on this well is a low bar. Two new tests pin both halves so the gate
cannot silently misreport again.

**Do not read this as the Phase 4 gate passed.** Half of it is met and half is
structurally unassessable on this well. MVP.md section 10's wording asks for
both.

### What is left

- **Nothing in this ticket.** `uv run pytest`, `ruff` and `mypy` green.
- **Re-measure after GE-0049 or GE-0020**, jointly with the threshold. Both
  files now say so. A better mask may push the plateau above 3.2 features a
  block, and 40 is the first thing that would quietly bind.
- **`min_inliers` and `min_azimuth_span_deg` are now the binding gates** and
  have never been swept on real data. Worth a ticket if the plateau still sits
  three times above the expert's count after the sim-to-real work - but not
  before, since what they are gating is a mask that is wrong rather than a
  fitter that is wrong.

### Gotchas for the next person

- `Scored.saturated` is **not** the test for whether a cap binds, and using it
  as one is a trap this ticket fell into. A mean over blocks sits below a small
  cap as soon as one block holds few pixels, so cap 5 reads as unsaturated at
  2.3 features a block while costing six picks of recall. `Scored.binds`
  compares against the sweep's plateau, which is the question that matters.
- `experiments/13_fitter_gates.py` always sweeps the committed cap whatever
  `--caps` asks for: every finding is stated as a change from it.
- `experiments/07_fit_and_accuracy.py`'s `fitter_ceiling` now takes a
  `FitConfig` and a row name, defaulting to the committed ones, so a changed
  gate's synthetic cost goes through the existing path.
- The nightly gate is **not** at risk from a `configs/fit.yaml` change.
  `experiments/nightly_eval.py` runs the Hough baseline, which reads picks off
  its accumulator without touching the fitter - unlike a generator change,
  which voids those bounds (GE-0049).
