---
id: GE-0006
title: Write ADR 0001 (monorepo + contract) and ADR 0002 (data out of git)
module: docs
owner: architect
priority: medium
depends_on: [GE-0001]
branch: ge-0006-adrs
---
## Goal
Record the two founding architecture decisions.

## Acceptance criteria
- [ ] `docs/adr/0001-monorepo.md`: monorepo with uv workspace; modules talk only through `libs/contract`
- [ ] `docs/adr/0002-data-out-of-git.md`: raw data and weights never in git; DVC or checksummed download script; MANIFEST with licence and citation
- [ ] Each ADR has status, context, decision, consequences, alternatives considered
- [ ] `docs/adr/README.md` indexes ADRs and explains how to add one

## Notes / handoff
Not started.
