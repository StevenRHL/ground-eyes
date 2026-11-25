---
id: GE-0025
title: README results, limitations, citations, demo and v0.1.0
module: docs
owner: devops
priority: medium
depends_on: [GE-0021, GE-0023, GE-0024]
branch: ge-0025-release-readme
---
## Goal
Ship the MVP: a README a hiring manager can read in two minutes.

## Acceptance criteria
- [ ] README with results table pulled from `docs/results.md`, limitations, and the granite-not-sedimentary caveat
- [ ] Citations for every dataset
- [ ] One command reproduces every reported number
- [ ] 2-minute demo video link
- [ ] `v0.1.0` tag created and pushed, which is what triggers `release.yml`

## Notes / handoff
Claim is "open benchmark on public SLB FMI data", never "beats commercial software".
