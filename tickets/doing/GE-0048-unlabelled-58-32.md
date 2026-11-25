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
- [ ] The 58-32 required files downloaded and their checksums recorded in
      `configs/data.yaml`, with `data/MANIFEST.md` regenerated
- [ ] An unlabelled-strip loader: 58-32 DLIS to normalised strips plus pad
      mask, through the existing `dipnet.io.dlis` and `dipnet.model.data` path,
      so a pretraining strip and a training strip are the same object
- [ ] A test that a 58-32 strip carries the same shape and pad-mask contract as
      a 16A strip, from a cropped CI fixture rather than the real file
- [ ] `experiments/09_domain_gap.py` re-run with 58-32 in the fittable
      population, and the `09-domain-gap` row re-recorded
- [ ] The write-up says, per statistic, whether the ranked difference
      **survives a second well**: one that is large on 16A and absent on 58-32
      is a property of a well and must not be fitted
- [ ] `uv run pytest`, `ruff`, `mypy` green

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

**What is known about the data.** 268.59 MB across the two required files, so
no 2 GB decision to record. The optional `58-32FMI_DLIS_XML2.zip` (2.14 GB,
runs 1 and 2) is **not** fetched: run 3 alone is 2226-7550 ft of hole, which is
far more unlabelled texture than the pretraining needs, and the decision to
leave it is recorded here rather than made silently. Fetch it only if coverage
turns out to be short.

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
