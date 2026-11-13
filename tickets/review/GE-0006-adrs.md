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
- [x] `docs/adr/0001-monorepo.md`: monorepo with uv workspace; modules talk only through `libs/contract`
- [x] `docs/adr/0002-data-out-of-git.md`: raw data and weights never in git; DVC or checksummed download script; MANIFEST with licence and citation
- [x] Each ADR has status, context, decision, consequences, alternatives considered
- [x] `docs/adr/README.md` indexes ADRs and explains how to add one

## Notes / handoff
- Both ADRs written with status/context/decision/consequences/alternatives; dated 2026-11-13, status Accepted (they record decisions already enacted in GE-0001/GE-0005).
- ADR 0001 also records the agent-ownership-maps-to-folders point and the contract-change-needs-ADR rule.
- ADR 0002 deliberately defers the DVC-vs-script choice to GE-0007 and the weights-storage choice to a future ADR; the invariant (out of git, checksummed, manifest) is the decision.
- `docs/adr/README.md` indexes both and explains numbering, statuses and supersession.
