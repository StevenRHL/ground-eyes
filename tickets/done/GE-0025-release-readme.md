---
id: GE-0025
title: README results, limitations, citations, demo and v0.1.0
module: docs
owner: devops
priority: medium
depends_on: [GE-0023, GE-0024]
branch: ge-0025-release-readme
---
## Goal
Ship the MVP: a README a hiring manager can read in two minutes.

## Acceptance criteria
- [x] README with results table pulled from `docs/results.md`, limitations, and the granite-not-sedimentary caveat
- [x] Citations for every dataset
- [x] One command reproduces every reported number - **GE-0067**
- [x] The live demo URL at the top of the README, with one line saying it
      replays recorded runs and that live interpretation is the local stack
- [ ] 2-minute demo video link - **open, and the only item here that needs Steven**
- [x] `v0.1.0` tag created and pushed, which is what triggers `release.yml`

## Notes / handoff

**GE-0021 was removed from `depends_on` by GE-0066 - a recorded decision under
MVP.md section 11, not an approval.** The release never depended on the
cross-well experiment: the definition of done asks for a README, a results
table and a reproduction command, and lists cross-well nowhere. GE-0021 was
written in when it was assumed to be part of the results story, and it then
sat for weeks on data archaeology, so the only thing the dependency achieved
was holding the release behind it. GE-0066 found the 16B image product does
exist (GDR 1531), so GE-0021 is live work rather than a dead end - it is
scheduled after the tag, and its row lands in v0.2.0.

**What that costs this README, stated plainly so it is not discovered later.**
v0.1.0 ships with a detection result and no validated orientation result. F1
0.273 against the Hough baseline's 0.095 is real and held out. The orientation
medians (49.7 against 60.8 degrees) are *relative only*: GE-0026 could not
establish 16A's image azimuth reference, the picks carry no shared azimuthal
opinion, and `docs/results.md` ends that section "no orientation may be
reported as validated against the image". The README must say that rather than
quote the 49.7 as an orientation accuracy - it is near chance, and 16B is the
only well that can fix it.

Claim is "open benchmark on public SLB FMI data", never "beats commercial software".

**There is a public URL to link now** (ADR 0004, GE-0053, GE-0054): a free
static site on Vercel showing the four pictures over real FORGE rock, the
sim-to-real gap, and the numbers read from `docs/results.md`. Link it high -
it is the thing a reviewer will actually open - but keep the one-line caveat,
because the page replays recorded runs and cannot interpret an uploaded DLIS.

**The demo video is the one item in the whole definition of done that needs a
person.** Recording and narrating two minutes of screen is not something the
agent loop can do. Everything else in this ticket - the results table, the
citations, the reproduction command, the tag - can be done without Steven. The
live URL reduces what the video has to carry, but MVP.md section 2 asks for
both, so neither substitutes for the other.

---

## What landed (2026-11-28)

**The README is now a results document, and its two factual blocks are
generated.** `experiments/build_readme.py` renders the results table from
`docs/results.md` through `read_result`, and the dataset citations from
`configs/data.yaml` through `load_registry`. Neither is typed in, and
`test_the_committed_readme_is_not_stale` fails CI if the committed file drifts
from either source. That test needs no datasets, because both sources are
committed files. This is GE-0039's lesson applied before it could bite twice:
that ticket found the program proposal quoting five figures that had each been
true once, four of them drifted to *understate* the baseline.

**The headline row had to be changed, and this is the most important thing in
the ticket.** The backlog - and GE-0065's definition-of-done tick - had been
quoting `08-real-threshold`: F1 **0.273** against the Hough baseline's 0.095.
That is the wrong row twice over, and `docs/results.md` says the first part
itself:

> **This is an in-sample fit, not a test score.** Every number here comes from
> the 47 blocks of 1800-1900 m that `configs/splits.yaml` reserves for
> adaptation, holding 53 expert picks.

`13-fitter-gates` adds "**No test depth was read.**" So the threshold was
chosen on those blocks and then scored on them. And it scores **53** picks
where both baselines score **121**, so placing it beside them compares two
different depth intervals and credits the difference to the model.

The right row is **`05-model-real`** - "the first time a trained checkpoint has
been scored on the real 16A **test** blocks against the published picks", on
the same 121 picks and the same `dipnet.eval` code as the baselines:

| | precision | recall | F1 | orientation median |
|---|---|---|---|---|
| Hough baseline | 0.050 | 0.843 | 0.095 | 60.8 deg |
| Edge + RANSAC | 0.110 | 0.479 | 0.179 | 61.4 deg |
| DipNet | 0.180 | 0.347 | **0.237** | 59.7 deg |

So the honest headline is **2.5x the Hough baseline's F1**, not 2.9x, and
`experiments/tests/test_build_readme.py` now asserts the three headline rows
share a well, a tolerance and a pick population - because the higher number is
the tempting one and nothing else was stopping a future edit from reaching for
it.

**The orientation claim is withdrawn entirely, which it should have been
before.** On the test blocks the model's median is 59.7 degrees against the
baseline's 60.8 - a one-degree difference between two numbers that are both at
chance, in a frame GE-0026 could not establish from 4320 candidates. MVP.md's
box 5 stays unticked and the README says so in limitation 2.

**Six limitations, written to be read before the table rather than after it:**
granite rather than a sedimentary reservoir; orientation unvalidated; the
sim-to-real gap; the 0.884 type-accuracy ceiling; the three void rows; and one
well, one tool, one interval.

## What is left

**The two-minute demo video.** It is the only item in the whole definition of
done that an agent cannot produce, and MVP.md box 10 therefore stays unticked.
The live Vercel demo reduces what the video has to carry - it is linked at the
top of the README with its "replays recorded runs" caveat - but section 2 asks
for both and neither substitutes for the other. Everything else in this ticket
is done, and `v0.1.0` was tagged without waiting for it rather than holding the
release on a recording.
