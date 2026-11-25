---
id: GE-0045
title: Approve the splits, split GE-0041, and track the files a clone cannot see
module: infra
owner: steven
priority: high
depends_on: [GE-0030]
branch: ge-0045-unblock-the-loop
---
## Goal
Clear the three things that stop the ticket loop from making progress: a splits
file no training run is allowed to use, a ticket in `doing/` that cannot be
finished as written, and a project instruction set that exists only on one
machine.

## Acceptance criteria
- [ ] `configs/splits.yaml` carries an approval line with a date instead of
      `STATUS: DRAFT`, and the boundaries themselves are unchanged
- [ ] The two guard tests assert the splits are approved and frozen rather than
      asserting they stay DRAFT, so the thing being protected is the boundaries
      and not the marker
- [ ] `Splits.is_draft` still reads the file rather than returning a constant,
      and reads `False` on the committed file
- [ ] GE-0041 closed on the criteria it met, with its four unmet criteria moved
      **verbatim** into GE-0036 and `GE-0041` added to GE-0036's `depends_on`
- [ ] `tickets/doing/` holds only this ticket, so the loop has a ready set again
- [ ] `CLAUDE.md`, `.claude/agents/*.md` and `.claude/commands/work-ticket.md`
      are tracked, and `git status` stays clean on a fresh clone
- [ ] The agent files no longer say Steven is the only one who merges, which
      GE-0030 superseded
- [ ] Local gate green: ruff, mypy, pytest, validate_tickets

## Notes / handoff
What was done, what is left, gotchas.
