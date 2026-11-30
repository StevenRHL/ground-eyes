---
id: GE-0077
title: Re-run experiments 09 and 12 on polarity-corrected images and narrow the stale-rows notice
module: dipnet
owner: ml-engineer
priority: medium
depends_on: [GE-0075]
branch: ge-0077-clear-the-stale-rows
---
## Goal
`docs/results.md` warns that `09-domain-gap`'s network responses and both `12-`
probes read real blocks before GE-0073's polarity fix. Re-run them so the only
stale row left is `06-ensemble-test`, which GE-0034 replaces.

## Acceptance criteria
- [ ] `09-domain-gap` and the `12-` probe rows re-run through
      `experiments/reproduce.py --only ...` on the corrected images and
      re-recorded, with any change from the old values stated in the note
- [ ] The polarity notice at the top of `docs/results.md` names only the rows
      still read the old way round (`06-ensemble-test`), or is removed if none
      remain
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Row 06 stays marked until GE-0034 re-records it on the real-label recipe.
