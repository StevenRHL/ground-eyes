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
- [x] `tickets/TEMPLATE.md` matches the template in MVP.md section 8
- [x] `tickets/README.md` explains the lifecycle (backlog -> doing -> review -> done with `git mv`), filename and branch naming, and commit/PR title rules
- [x] `tickets/validate_tickets.py` checks every ticket: required keys, `id` matches filename, allowed `module`/`priority` values, `depends_on` IDs exist, `branch` is `ge-XXXX-...`
- [x] Validator exits non-zero with a clear message per bad file; `uv run python tickets/validate_tickets.py` passes on the current backlog
- [x] Unit tests for the validator (good ticket, each kind of bad ticket)

## Notes / handoff
- Done: `TEMPLATE.md`, `README.md` (lifecycle, naming, validation, how to work a ticket), `validate_tickets.py`, 19 unit tests in `tickets/tests/`.
- The validator parses the frontmatter itself (scalar strings + one flat inline list) instead of adding a YAML dependency; strictness is deliberate. If tickets ever need richer frontmatter, switch to PyYAML then.
- Extra checks beyond the acceptance list: unique IDs across all folders, unknown/duplicate keys rejected, non-`.md` files rejected in status folders, `.gitkeep` ignored.
- `pyproject.toml`: added `tickets` to mypy files (+ `mypy_path`) and `tickets/tests` to pytest testpaths, so CI (GE-0004) covers the validator with the normal commands.
- Verified: ruff check, ruff format, mypy strict, 24 tests pass, validator green on the current backlog.
- Next: GE-0004 wires `uv run python tickets/validate_tickets.py` into ci.yml and pre-commit.
