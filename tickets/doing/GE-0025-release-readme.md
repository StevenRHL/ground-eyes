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
- [ ] README with results table pulled from `docs/results.md`, limitations, and the granite-not-sedimentary caveat
- [ ] Citations for every dataset
- [ ] One command reproduces every reported number
- [ ] The live demo URL at the top of the README, with one line saying it
      replays recorded runs and that live interpretation is the local stack
- [ ] 2-minute demo video link
- [ ] `v0.1.0` tag created and pushed, which is what triggers `release.yml`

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
