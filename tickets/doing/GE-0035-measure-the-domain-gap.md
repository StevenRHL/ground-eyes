---
id: GE-0035
title: Measure what a real FMI strip has that a generated one does not
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0031]
branch: ge-0035-measure-the-domain-gap
---
## Goal
Say in numbers what differs between real and synthetic strips *as the network
sees them*, and link the difference to the on-feature head's firing rate, so
that the generator fix and the pretraining are aimed at a measured cause
instead of a plausible one.

## Acceptance criteria
- [ ] `dipnet.eval.domain`: per-strip statistics over live pixels only,
      computed on the tensor `dipnet.model.data.normalise` returns, with every
      knob in `configs/domain.yaml`
- [ ] Statistics cover at least: the gradient-magnitude distribution (the
      quantity a convolution responds to), the azimuthal and depth power
      spectra, local contrast at the generator's median trace thickness of 4
      pixels and at 2x and 4x it, run lengths of above-threshold gradient
      pixels, per-column gain variation, and the live fraction
- [ ] The same statistics on all four populations, matched in block count and
      depth extent: the 16A test blocks, the 16A fine-tune block, 58-32 if it
      is downloaded, and generator strips at 360 columns from the committed
      `configs/synth.yaml`
- [ ] The network's own response regressed on them: the on-feature firing rate
      per block at the checkpoint's stored threshold, so the report names
      **which** statistic predicts the fat mask rather than listing every way
      the images differ
- [ ] A ranked table of standardised differences - real minus synthetic, in
      units of the within-real spread - and for each one the
      `configs/synth.yaml` knob that would move it
- [ ] A figure and a `09-domain-gap` row in `docs/results.md` naming the
      mis-set knobs and by how much (08 is GE-0033's `08-real-threshold`)
- [ ] A test that nothing is *fitted* to a 16A test depth: the test blocks may
      be described, and the fitting path refuses any depth outside the
      fine-tune block (ADR 0003 decision 3)
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
First ticket of the sim-to-real program (ADR 0003). It trains nothing: one
forward pass per block for the firing rates, everything else is array
statistics. It exists because the next two tickets are expensive and the
cause is currently inferred from one number.

**What the measurement must not re-discover.** Three candidate explanations
are already closed, and a report that re-lists them has not done its job:

1. **Mean and variance cannot be the gap.** `normalise` takes `log10` and then
   standardises by each strip's own live pixels, so both moments are matched by
   construction. This is why the statistics above are all higher-order.
2. **Pad coverage is close.** The processed 16A deliverable's
   `TB_IMAGE_DYNAMIC_FINAL` is 360 columns of one degree at 51% pad coverage;
   the generator draws 55% over 8 pads.
3. **The column-count mismatch is small.** GE-0031 regenerated the held-out
   strips at 360 columns instead of 180 and the mask scored 0.723 against
   0.718.

**GE-0033 added a second thing to explain, and it may be the sharper one.**
On the fine-tune block the type head does not merely weaken on real rock, it
*reroutes*: 25 of 28 matched picks come back `resistive_fracture` (89%) for a
type accuracy of 0.286, against 0.694 on held-out synthetic. The GE-0019
ensemble collapses too, but onto `conductive_fracture` (60 of 86), and
**neither checkpoint ever predicts `bed_boundary` or `induced_fracture` on real
rock at all** - both columns are entirely zero in both confusion matrices,
while the generator draws all four classes and the network plainly learned
them on synthetic.

So this ticket should measure the *per-class* response as well as the
on-feature firing rate: the share of masked pixels each class head claims, per
block, against the same statistics. A statistic that predicts which class the
head reroutes to is worth considerably more than one that only confirms the
images differ, because it names what the real texture resembles to a network
that has only ever seen the generator's.

**The hypothesis, which is to be tested rather than assumed.** Fracture-free
granite carries more fine-scale gradient than a 5-octave fractal at amplitude
0.25, so the on-feature head finds "an edge here" everywhere on real rock and
the mask comes out about three times too dense - 11.6% of a block's live
pixels against the generator's 4%. If the measurement refuses this, **GE-0036
should not be run as written**: the finding, not the plan, decides which lever
is next. A result of "no statistic predicts the firing rate" is a real outcome
and points at GE-0020 instead.

**Scoring discipline.** The firing rates come from
`models/ge0031-synthetic-seed0.pt`, the parked copy of the checkpoint the
recorded rows describe, read at its own stored threshold. Reading it at a half
would make the real blocks look worse and the comparison meaningless, which is
the mistake GE-0031 spent a commit undoing.
