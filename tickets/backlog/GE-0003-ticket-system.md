---
id: GE-0003
title: Set up the ticket system and frontmatter validator
module: infra
owner: architect
priority: high
depends_on: [GE-0001]
branch: ge-0003-ticket-system
---
## Goal
Make `tickets/` self-explaining and machine-checked so CI can reject malformed tickets.

## Acceptance criteria
- [ ] `tickets/TEMPLATE.md` matches the template in MVP.md section 8
- [ ] `tickets/README.md` explains the lifecycle (backlog -> doing -> review -> done with `git mv`), filename and branch naming, and commit/PR title rules
- [ ] `tickets/validate_tickets.py` checks every ticket: required keys, `id` matches filename, allowed `module`/`priority` values, `depends_on` IDs exist, `branch` is `ge-XXXX-...`
- [ ] Validator exits non-zero with a clear message per bad file; `uv run python tickets/validate_tickets.py` passes on the current backlog
- [ ] Unit tests for the validator (good ticket, each kind of bad ticket)

## Notes / handoff
The ticket filed by this task becomes the CI check in GE-0004. Allowed `owner` values: the eight agent names plus `steven`.
