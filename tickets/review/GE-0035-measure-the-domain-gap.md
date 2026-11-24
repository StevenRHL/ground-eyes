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
- [x] `dipnet.eval.domain`: per-strip statistics over live pixels only,
      computed on the tensor `dipnet.model.data.normalise` returns, with every
      knob in `configs/domain.yaml`
- [~] Statistics cover at least: the gradient-magnitude distribution (the
      quantity a convolution responds to), the azimuthal and depth power
      spectra, local contrast at the generator's median trace thickness of 4
      pixels and at 2x and 4x it, run lengths of above-threshold gradient
      pixels, per-column gain variation, and the live fraction
- [~] The same statistics on all four populations, matched in block count and
      depth extent: the 16A test blocks, the 16A fine-tune block, 58-32 if it
      is downloaded, and generator strips at 360 columns from the committed
      `configs/synth.yaml`
- [x] The network's own response regressed on them: the on-feature firing rate
      per block at the checkpoint's stored threshold, so the report names
      **which** statistic predicts the fat mask rather than listing every way
      the images differ
- [x] A ranked table of standardised differences - real minus synthetic, in
      units of the within-real spread - and for each one the
      `configs/synth.yaml` knob that would move it
- [x] A figure and a `09-domain-gap` row in `docs/results.md` naming the
      mis-set knobs and by how much (08 is GE-0033's `08-real-threshold`)
- [x] A test that nothing is *fitted* to a 16A test depth: the test blocks may
      be described, and the fitting path refuses any depth outside the
      fine-tune block (ADR 0003 decision 3)
- [x] `uv run pytest`, `ruff`, `mypy` green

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


### The finding, in one pair of numbers

Real granite's **median** depth gradient is four times the generator's - 0.089
against 0.021 - while its **99th percentile is identical**, 1.929 against
1.941. The generator draws a smooth background with sharp features on it; real
rock is textured everywhere and its strongest edges are no stronger than the
ones already being drawn.

That is the fat mask explained. An on-feature head trained to fire on "an edge
here" finds edge-like evidence over the whole wall on real rock, which is why
11.6% of a block's live pixels come back marked against the 3.8% the
generator's own class mask draws (GE-0033 measured both). Local contrast agrees
at every scale tried - +2.0 to +2.6 spreads, at 4, 8 and 16 pixels - and so
does run length from the other direction: real strong-gradient pixels sit in
*shorter* runs than generated ones, 2.05 against 2.52, which is what speckle
looks like next to traces.

So GE-0036's target is not "make the features sharper". It is **raise the
background's texture and leave the feature contrast alone**, which points at
`background.fractal_amplitude` and the octave settings rather than at
`features.contrast`.

### The control did its job, by catching a wrong conclusion

`live fraction` is in the table to prove the comparison works, not to be
matched: pad coverage is 51% real against 55% generated and has been known
since GE-0008. It came out at **-5.16**, the largest standardised difference in
the whole table, from an absolute difference of 0.036.

It ranks first because the unit is the spread *within* real blocks, and every
block of one well has very nearly the same coverage, so a tiny spread turns a
tiny difference into a large score. The first run's generated headline
therefore instructed GE-0036 to go and tune `pad_gaps.pad_coverage` - the one
row in the table that must never be an instruction.

Controls are now excluded from the headline and from the figure, marked in the
table, and when one outranks every target the write-up explains why instead of
hiding it. Standardising is still the right comparison; it just promotes
anything that is uniform across blocks, and that is worth knowing before
GE-0036 reads the table.

### The honest negative: what differs is not shown to be what causes

Every rank correlation between a statistic and the on-feature firing rate is
weak - the strongest is the spectrum slope at **-0.21**. So this run names what
differs with confidence and does **not** establish which difference drives the
network.

Two readings, and the ticket should not pretend to choose between them. Either
the firing rate varies for reasons these statistics do not capture, or it
barely varies at all across blocks of one well and there is little signal to
correlate against. Either way it is an argument for running **GE-0020**
(pretraining on unlabelled real FMI) before or alongside GE-0036: if the gap is
not in the statistics a generator can be tuned towards, teaching the encoder
real texture may beat trying to draw it.

### The type collapse depends on the cut, not only on the checkpoint

GE-0033 found the type head collapsing onto `resistive_fracture` at the
real-domain threshold of 0.9995, and reported the class as a property of the
checkpoint because the GE-0019 ensemble collapses onto a different one. This
run reads the **same checkpoint on the same blocks** at its own stored 0.93 and
the head collapses onto `conductive_fracture` instead.

So the class is not a property of the checkpoint either - it changes with the
operating point alone, between two cuts that differ by a factor of sixteen in
mask density. What is stable across checkpoints and cuts is narrower: **`bed_boundary` takes
under 1% of the marked pixels in every population at every cut.**

The first write-up filed that under the collapse, which reported the model's
best real-rock behaviour as a symptom: `LABEL_MAP` maps no published label to
`bed_boundary` for either well - this is granite - so predicting none of it
agrees with the expert interpretation.

**Then the synthetic row falsified the explanation.** The head predicts
`bed_boundary` at 0.000 on *generated* strips too, where `configs/synth.yaml`
draws it at a class weight of 0.15. So it is not recognising granite; it never
predicts that class anywhere. Being right on 16A is a coincidence that would
not survive a sedimentary well, and it is a class the generator is failing to
teach despite drawing it. The run now splits the three cases apart from the
data rather than asserting one of them, and the network is run over the
generated strips for exactly this reason.

That is also a finding **no ticket currently owns**: a class drawn at 0.15
weight that the network never learns is a generator problem independent of the
sim-to-real gap. Worth a ticket once GE-0036 has the texture work in hand.

Note the level all this is true at. GE-0033 found *neither* `bed_boundary` nor
`induced_fracture` ever predicted among matched **picks**; at the **pixel**
level measured here, induced takes 11.8-22.7% of what is marked. So induced
survives segmentation and does not survive the fitter - which localises that
loss to `configs/fit.yaml`'s gates rather than to the head, and makes it
GE-0038's business as much as GE-0036's.

**But it is not purely a property of the cut either**, and the first version of
this write-up said it was. Row by row, three of the four (population, cut)
pairs are `conductive_fracture`-dominant: only the fine-tune block at 0.9995
flips. On the test blocks the cut moves the shares a long way - conductive
0.702 to 0.463 - without changing which class wins. The generated sentence had
read the pooled figure and asserted a per-row claim, in a table that showed
both; `_dominant` now takes a population and the paragraph reports each
interval separately.

So the class ordering is not a property of the checkpoint (GE-0033's reading),
not purely a property of the cut (this ticket's first reading), and not stable
across two depth intervals of the same well either.

**And the interval that flips is the one everything is fitted on.** The
fine-tune block is the 100 m, 53-pick interval `configs/splits.yaml` reserves
for adaptation - where GE-0033 chose the real-domain threshold, and where
GE-0036 and GE-0020 will fit. On the class question it is the outlier of the
two intervals measured, so anything fitted there inherits that. The experiment
emits this warning only when the flipping population is the fitted one.

The consequence is for GE-0034, which is about to re-record a type accuracy on
real data: whichever threshold it reads at, and whichever blocks, are part of
that measurement, and the number should be quoted with the cut beside it. That
is now one of its acceptance criteria.

The experiment measures both cuts from one forward pass for this reason, and
the write-up branches on whether the dominant class survives the cut rather
than assuming it does. Found in review by a second session, which noticed that
the marked share of 11.6% could only have come from 0.93 while GE-0033's
collapse was measured at 0.9995.

### The control earns its place twice

It was added to prove the comparison works, and it did catch the headline
pointing at `pad_coverage`. It also certifies the correlation machinery: the
control sits mid-table at -0.07 against the firing rate, and a control that
correlated *strongly* would mean the method was picking up block identity
rather than texture. A null that passes through the control is worth more than
one that does not.

### Two criteria not fully met, and why

**The azimuthal power spectrum is not implemented.** It cannot be, in the form
the criterion imagines: pad gaps are contiguous *columns*, so while a fully
live column exists in every strip and gives a clean depth spectrum, **no row is
ever gap-free**. An azimuthal FFT would have to transform a signal with holes
in it, and zero-filling them puts a step into the spectrum that is a property
of the pad layout rather than of the rock - the exact error this module exists
to avoid. Doing it properly needs a gap-aware spectral estimator, which is its
own piece of work and was not worth it for a statistic nothing else pointed at.

**Only three of the four populations were measured.** Well 58-32 is not
downloaded, so the gap is characterised against 16A alone. The download and the
unlabelled-strip loader are GE-0020's first two acceptance criteria, so doing
them here would have been that ticket's work in this ticket's branch. Whoever
runs GE-0020 should re-run experiment 9 afterwards: a second well is what turns
"real 16A differs from the generator" into "real rock differs from the
generator".

### Two bugs the tests caught before the run

`_ranks` ranked by position and ignored ties, so a constant series got ranks
0, 1, 2, 3 and correlated perfectly with anything. `live fraction` is nearly
constant across blocks of one well, so the table would have named the control
as the best predictor of the firing rate.

And the standardised difference guarded its denominator against zero when the
real failure is float noise: `np.nanstd` of three identical 0.8s is 1.1e-16, so
a constant statistic divided out to order 1e15 - finite, and sorted to the top.

Both lived in the step that turns "these images differ" into "this difference
predicts what the network does", which is the only step in the run that makes a
causal claim.
