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
- [ ] `max_features` swept on the 16A fine-tune block, reporting precision,
      recall and F1 at the headline tolerance, and how many features a block
      actually wants when it is not capped
- [ ] `max_dip_deg` re-measured at 85 against 88 on a real mask, answering the
      question `configs/fit.yaml` leaves open in writing
- [ ] `min_inliers` and `min_azimuth_span_deg` reported at the chosen cap, since
      a cap that stops binding exposes whatever gate is next
- [ ] Held-out synthetic re-scored at any changed value, so a real-data gain
      bought by loosening a gate shows its cost on the data where the answer is
      known
- [ ] Fitted on the fine-tune block only, asserted by a test, with split-half
      stability for every chosen value (ADR 0003 decision 4)
- [ ] A row in `docs/results.md`, and `configs/fit.yaml` updated with the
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
