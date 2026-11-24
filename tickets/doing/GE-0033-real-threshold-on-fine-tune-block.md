---
id: GE-0033
title: Fit the on-feature threshold on the fine-tune block of 16A
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0031]
branch: ge-0033-real-threshold
---
## Goal
Choose the on-feature threshold for real FMI on the 16A fine-tune block the
splits already reserve for adaptation, instead of carrying over the value
swept on synthetic strips.

## Acceptance criteria
- [ ] Threshold swept on the 1800-1900 m fine-tune block of 16A only, scored
      against its expert picks at the headline depth tolerance
- [ ] Probabilities cached per block so the sweep is one forward pass per
      block, not one per threshold
- [ ] The chosen value stored so real runs use it and synthetic runs keep
      theirs - a checkpoint carries one threshold today and would need two,
      or an explicit per-domain override
- [ ] A row in `docs/results.md` with the real-data F1 before and after
- [ ] A test that the sweep cannot see any depth outside the fine-tune block

## Notes / handoff
GE-0031 swept the threshold on held-out synthetic strips and it was worth a
large share of the pixel F1 there. **The brief originally quoted that as "0.370
to 0.702 on the same weights", and that pair is not in `docs/results.md`** - it
came from the 24-strip diagnostic in GE-0031's notes, and the 0.93 it was
attributed to is the *other* model's threshold. The published figures are
`07-fit-and-accuracy`: the GE-0019 member at its own swept 0.94 scores held-out
pixel F1 0.596 at precision 0.735, and 0.370 at the untuned half on the
diagnostic set. Corrected in code on this branch; MVP.md section 11 allows only
numbers that a script produced and `docs/results.md` logs. On real rock the
threshold helps much less: the 24,000-step model read at its synthetic-swept 0.93
scores precision 0.136 and F1 0.235 on 16A against the GE-0019 ensemble's 0.113
and 0.202 at a half - better, and 2.5x the Hough baseline's 0.095, but nowhere
near the 1.000 precision the same weights reach on synthetic.

The reason is visible in the fitter's own logs: at 0.93 the real blocks still
hand it about 16,800 masked pixels each, roughly 11.6% of the live pixels in a
block, against the 4% feature density the generator draws. So the mask is about
three times too dense on real rock and the fitter saturates its 40-feature
ceiling in **every** block, which is the same failure GE-0019 reported and the
reason recall reads 0.892 while precision reads 0.136 - a prediction in nearly
every depth slot.

A threshold fitted on synthetic cannot fix that, because the thing that differs
is the texture the generator does not model. A threshold fitted on real rock
might. `configs/splits.yaml` reserves 1800-1900 m of 16A as the fine-tune
block, never used for testing, precisely so that this kind of adaptation is
available without touching the test set - so this is legitimate, and sweeping
on the test well would not be.

**The block has a budget now (ADR 0003 decision 4).** This threshold is the
second thing fitted against the same 54 picks - GE-0019's isotonic calibrator
was the first, and GE-0036 and GE-0020 are queued behind it. So report the
chosen value with its split-half stability, shallow 50 m against deep 50 m and
the reverse, and add the row to the fine-tune-block table in
`docs/results.md`. A threshold that moves between the halves is a threshold
fitted to 54 picks, which is worth knowing before it is served.

This is a cheap partial measure, not the fix. The fix is the sim-to-real gap
itself: GE-0020's masked-autoencoder pretraining on unlabelled real FMI, and
GE-0021's realism ablation. Expect this ticket to recover part of the precision
and to tell GE-0020 how much is left for it.
