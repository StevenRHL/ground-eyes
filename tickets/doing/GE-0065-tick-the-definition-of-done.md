---
id: GE-0065
title: Tick the definition of done against the evidence, and name every miss
module: docs
owner: architect
priority: high
depends_on: []
branch: ge-0065-tick-the-definition-of-done
---
## Goal
All ten boxes in MVP.md's definition of done are unticked, including five the
committed results already satisfy, so the file cannot be used to see what is
left. Tick what the evidence supports, cite the evidence, and for each box still
open write the one line saying what is missing. Advances every
definition-of-done line by making the list readable; changes no target.

## Acceptance criteria
- [ ] Every one of the ten boxes either ticked with a citation - a row in
      `docs/results.md`, a ticket in `tickets/done/`, or a named module - or
      left unticked with a one-line reason
- [ ] **No box reworded, softened or removed.** MVP.md line 41 forbids it, and
      a checklist that drifts to match what was built is worse than one that is
      never ticked
- [ ] No new number introduced: every figure quoted already exists in
      `docs/results.md` (MVP.md section 11)
- [ ] `tickets/README.md`'s "current line of work" table updated, since it
      says "the last three unchecked boxes" and there are five
- [ ] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
To be filled in before the PR.
