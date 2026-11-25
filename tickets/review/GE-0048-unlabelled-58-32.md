---
id: GE-0048
title: Unlabelled 58-32 strips, and the domain gap on a second well
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0035]
branch: ge-0048-unlabelled-58-32
---
## Goal
Download well 58-32, read it into the same strip object training already uses,
and re-run experiment 9 with it - so the sim-to-real gap is characterised
against real *rock* rather than against one well, and so the generator fit has
somewhere to stand that is not the fine-tune block's 54 picks.

## Acceptance criteria
- [x] The 58-32 required files downloaded and their checksums recorded in
      `configs/data.yaml`, with `data/MANIFEST.md` regenerated
- [x] An unlabelled-strip loader: 58-32 DLIS to normalised strips plus pad
      mask, through the existing `dipnet.io.dlis` and `dipnet.model.data` path,
      so a pretraining strip and a training strip are the same object
- [x] A test that a 58-32 strip carries the same shape and pad-mask contract as
      a 16A strip, from a cropped CI fixture rather than the real file
- [x] `experiments/09_domain_gap.py` re-run with 58-32 in the fittable
      population, and the `09-domain-gap` row re-recorded
- [x] The write-up says, per statistic, whether the ranked difference
      **survives a second well**: one that is large on 16A and absent on 58-32
      is a property of a well and must not be fitted
- [x] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
GE-0020's first two acceptance criteria, lifted into their own ticket. They
cost no GPU, and GE-0020's remaining work (MAE pretraining, experiments 4 and
5) is hours of it - so leaving them there meant the cheap half of the program
could not run until someone committed to the expensive half. Tick them in
GE-0020 by reference to this ticket rather than doing them twice.

**Why this runs before either lever.** Two reasons, and the second is the one
that matters:

1. GE-0035 characterised the whole ranked table against 16A alone and said so
   in its own write-up: "the only real rock measured here is 16A - which means
   the gap is characterised against one well and GE-0036 should treat it as
   such". A target that does not reproduce on a second well is not a target.
2. **It takes the texture fit off the fine-tune block's budget.** ADR 0003
   decision 4 counts the fits made against that 100 m, 54-pick interval -
   GE-0019's calibrator, GE-0033's threshold, GE-0036's texture fit, GE-0020's
   fine-tuning - and says "fitted on real data" must never quietly mean
   "fitted to 54 picks". 58-32 is not a test well (decision 3 admits it
   explicitly, and `configs/splits.yaml` already lists it under
   `unlabelled_wells`), so a texture statistic fitted there spends none of that
   budget.

**What is in the data, measured rather than assumed.** 268.59 MB across the two
required files, so no 2 GB decision to record. But the coverage is far smaller
than the file names suggest, and this is the finding to carry forward:

`SchlumbergerData.zip` holds **run 3 only**, and its processed image is
`University_of_Utah_MU-ESW1_FMI-HD_7390-7527ft_Run3.dlis` - 137 ft, which reads
as **41.76 m** of hole (2252.47-2294.23 m MD), 16441 x 360 samples. The
`2226_7550ft` in the LAS file name beside it is the *first* run's dip log, not
this image's extent. Runs 1 and 2 - where the rest of the hole is - are in the
optional `58-32FMI_DLIS_XML2.zip` (2.14 GB).

So, split by what needs it:

- **This ticket is fine on run 3.** At `BLOCK_HEIGHT_M = 2.0` m, 41.76 m gives
  **20 blocks**, against 47 fine-tune, 60 test and 24 synthetic. That is a real
  second-well population, which is all the ranked table needs.
- **GE-0020 is not.** 42 m of unlabelled texture is *less* than 16A's own 100 m
  fine-tune block, and MAE pretraining is the thing that wants volume. Fetching
  the 2.14 GB archive is therefore GE-0020's decision to record under MVP.md
  section 11, not this ticket's, and its Notes should say so.

**And the pad geometry differs between the two wells**, which matters for the
table rather than being trivia. 58-32's run 3 comes back at a live fraction of
**0.662** against 16A's 0.509: FMI-HD on wireline is not 16A's through-bit
tool. Two consequences:

1. `live fraction` is a control precisely because it is tool geometry, and it
   now varies across the real population by far more than it ever differed
   from the generator. GE-0035 flagged that the control ranked first (-5.16)
   only because every block of *one* well has nearly the same coverage.
2. Every standardised difference will therefore **shrink**, because the unit is
   the within-real spread and a second tool widens it. That is the comparison
   working, not breaking: a difference smaller than the variation between two
   real wells is not something a generator should be asked to match. Expect the
   headline magnitudes to fall and say why in the row.

**The risk, and it is the whole ticket.** 58-32 is a wireline FMI, not 16A's
through-bit tool, so its DLIS channel names will differ.
`dipnet/io/dlis.py`'s `_IMAGE_CHANNELS` already carries `FMI_DYN` / `FMI_STAT`
ahead of a looks-like-an-image fallback, so a standard deliverable should read
- but `dipnet/io/forge.py` is written entirely around 16A's two nested
archives and its one hard-coded filename, so expect a 58-32 analogue of the
unpack step rather than a reuse of it.

If the file will not read into the existing path within a bounded effort, write
that up as this ticket's finding and stop: the program continues against 16A's
fine-tune block alone, which is GE-0036 exactly as currently written with its
one-well caveat intact. Nothing downstream is blocked by a negative result
here - but a lot is misled by a fit against one well that nobody checked.


### What it found

**The targets survive a second well, and they get bigger.** Every ranked
difference grew when 58-32's 20 blocks joined 16A's 47:

| statistic | 16A alone (GE-0035) | both wells | knob |
|---|---|---|---|
| contrast 8px | +2.61 | **+2.77** | `background.fractal_amplitude` |
| contrast 16px | +2.18 | +2.27 | |
| contrast 4px | +2.02 | +2.16 | |
| run length | -1.07 | **-1.43** | |
| gradient p50 | +1.08 | **+1.28** | `background.fractal_amplitude` |
| column gain | +0.75 | +0.97 | |
| gradient p90 | +0.70 | +0.76 | |
| spectrum slope | -0.48 | -0.47 | |
| `live fraction` *(control)* | **-5.16, rank 1** | **+0.14, rank 9** | - |
| gradient p99 | -0.01 | -0.13 | |

The prediction going in was the opposite - that a second tool would widen the
within-real spread and shrink every standardised difference. It did widen the
spread; the real *means* moved further. Pooling 58-32's 66% coverage with
16A's 51% lifts the real mean live fraction to 0.555, a point off the
generator's 0.545, so the control does not merely lose its rank, it collapses.

**That retires a caveat GE-0035 had to publish.** Its table was led by the one
row that must never be an instruction, and the write-up spent a paragraph
explaining why the leader was not a target. `contrast 8px` now leads with
nothing spurious above it, and `background.fractal_amplitude` is still named
by both independent routes - largest target, and the gradient p50 mechanism.
So the answer to this ticket's question is clean: the gap is a property of
real rock rather than of 16A's tool, and GE-0036's direction is reinforced
rather than qualified.

**What the second well broke, which is the more interesting half.** In the
firing-rate correlation `live fraction` went from -0.07 to **+0.35** - the top
correlate. GE-0035 had used the control's weakness to certify the method:
"a control that correlated *strongly* would mean the method was picking up
block identity rather than texture". Two wells with different pad geometry
make coverage a proxy for *which well a block came from*, so that is exactly
what happened.

The figure already excluded controls when choosing what to plot; the prose did
not. So the first run of this ticket published a write-up naming `live
fraction` as the statistic that predicts the firing rate - an instruction to
tune `pad_gaps.pad_coverage`, and a different statistic from the one the figure
beside it plotted. Both are fixed: the prose excludes controls as the figure
does, and the control's own correlation is now reported as a diagnostic that
branches - it certifies when well behaved, and when it outranks every target
the run states that the null survives (no texture statistic predicts the
firing rate either way) while the ranking below the control does not.

GE-0035's honest negative therefore stands, with a named confound instead of a
silent one. Correlating **within** each well is what would separate texture
from well identity; it is not done here and is worth a line in GE-0036.

### Handoff

**GE-0020 keeps criteria 1 and 2 ticked by reference to this ticket**, and
inherits one decision: run 3's 41.76 m is less unlabelled depth than 16A's own
fine-tune block, so pretraining volume needs the optional 2.14 GB
`58-32FMI_DLIS_XML2.zip`. That is a recorded decision under MVP.md section 11
and it is GE-0020's to make, not this ticket's - fetching 2.14 GB for a
measurement that wanted a population and got 20 blocks would have been waste.

**Two names for one well.** `dipnet.io.unlabelled.with_forge_name` translates
the DLIS's `MU-ESW1` to the `58-32` that `configs/data.yaml` and
`configs/splits.yaml` use. Untranslated, the loader's own unlabelled check
rejects the well it exists to read. Anything new that reads this file directly
rather than through `read_image` inherits that trap.

**`Splits` gained `unlabelled_wells`**, read from the frozen `train` block, so
"these pixels may be used without labels" is asserted against
`configs/splits.yaml` rather than kept as a constant elsewhere. No boundary
moved. It correctly refuses 16B, which is the cross-well test set.

**Not done, deliberately.** The azimuthal power spectrum is still unimplemented
- GE-0035 explains why, and a second well does not change it: no row of either
image is gap-free. And nothing here re-ran experiment 10 or any synthetic row,
because the generator was not touched.
