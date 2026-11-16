---
id: GE-0011
title: Create tiny cropped fixtures for CI
module: dipnet
owner: data-engineer
priority: medium
depends_on: [GE-0008, GE-0009]
branch: ge-0011-ci-fixtures
---
## Goal
Small real-data fixtures so CI can test loaders, eval and fitting without the full datasets.

## Acceptance criteria
- [x] A cropped FMI interval (a few MB at most) with its matching picks in `modules/dipnet/tests/fixtures/`
- [x] Licence and source recorded for the fixture in `data/MANIFEST.md`
- [x] Loader tests run in CI against the fixture
- [x] A script regenerates the fixtures from the full data

## Notes / handoff
Done. `modules/dipnet/tests/fixtures/` now holds four excerpts, all produced by
`uv run python -m dipnet.io.fixtures`:

| Fixture | What |
|---|---|
| `16a_picks_sample.xlsx` | one row per published 16A label (GE-0009) |
| `16b_picks_head.las` | the 16B log's header and first nine rows (GE-0009) |
| `16a_window_picks.xlsx` | every published 16A pick in 3226-3231 m |
| `16a_image_window.npz` | that same five metres of the processed image, 1.4 MB |

**Why the image fixture is arrays and not DLIS.** `dlisio` reads DLIS and
nothing writes it, so a cut-down DLIS would be a file this project invented
and a test against it would prove nothing about real files. The fixture
therefore carries what the reader *produces* - image, depth, azimuth, pad
mask, hole diameter, plus the survey over the same interval. The consequence
is written down rather than hidden: the `dlisio` parsing path itself is still
only covered by the real-data tests that skip unless the full archive is
present, and everything downstream of `FmiImage` is now covered in CI.

**Why that interval.** 3226-3231 m is the densest five metres of picks in the
well and sits at about 68 degrees of deviation, so a test that forgets to
rotate a pick into the borehole frame fails here instead of passing by luck.
The window is pinned in `dipnet.io.fixtures.IMAGE_WINDOW_M`, so regenerating
gives the same bytes.

`test_fixtures.py` runs the pick loaders, the Hough baseline, the evaluation
chain and the alignment scoring against it, all without downloads. Attaching
the hole diameter to the fixture was not cosmetic: the baseline refuses to run
without one, which is why `write_image_fixture` takes it from the caliper.
