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
- [ ] A cropped FMI interval (a few MB at most) with its matching picks in `modules/dipnet/tests/fixtures/`
- [ ] Licence and source recorded for the fixture in `data/MANIFEST.md`
- [ ] Loader tests run in CI against the fixture
- [ ] A script regenerates the fixtures from the full data

## Notes / handoff
Not started.
