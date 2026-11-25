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
- [x] `configs/splits.yaml` carries an approval line with a date instead of
      `STATUS: DRAFT`, and the boundaries themselves are unchanged
- [x] The two guard tests assert the splits are approved and frozen rather than
      asserting they stay DRAFT, so the thing being protected is the boundaries
      and not the marker
- [x] `Splits.is_draft` still reads the file rather than returning a constant,
      and reads `False` on the committed file
- [x] GE-0041 closed on the criteria it met, with its four unmet criteria moved
      **verbatim** into GE-0036 and `GE-0041` added to GE-0036's `depends_on`
- [x] `tickets/doing/` holds only this ticket, so the loop has a ready set again
- [x] `CLAUDE.md`, `.claude/agents/*.md` and `.claude/commands/work-ticket.md`
      are tracked, and `git status` stays clean on a fresh clone
- [x] The agent files no longer say Steven is the only one who merges, which
      GE-0030 superseded
- [x] Local gate green: ruff, mypy, pytest, validate_tickets

## Notes / handoff
Three unrelated blockers cleared together because each one stopped the ticket
loop in a different way and none was big enough to be its own ticket.

### The splits were a paper blocker, not a code one

Nothing in `modules/`, `experiments/` or `services/` reads `Splits.is_draft` -
grep returns the dataclass field, the reader and the two guard tests, and that
is all. So no run was ever actually prevented; what the DRAFT marker blocked
was the *right* to run, under MVP.md section 11, and GE-0020, GE-0034 and
GE-0036 all inherited that. Approving it changed no number, because every row
in `docs/results.md` was already fitted and scored against exactly these
boundaries.

The guard tests were inverted rather than deleted, and the thing they protect
moved: they used to assert the file still said DRAFT, which protected the
marker, and they now assert it records an approval and that the boundaries are
the approved ones. `is_draft` still reads the file - it must, because a future
edit could withdraw the approval - but it now matches `STATUS: DRAFT` instead
of the bare word `DRAFT`, so prose mentioning a draft cannot silently flip it.
Two tests cover both directions of that.

### GE-0041 was unfinishable by construction

It sat in `doing/` with four of six criteria that its own notes deferred to
GE-0036, a ticket in `backlog/`. The loop's rule is that a ticket in `doing/`
must be resumed before a new one is picked, so every iteration would have taken
it up and failed. Closed on the measurement it delivered - the 0.771
identifiability ceiling, recorded as `10-type-identifiability`, which is what
GE-0034 was waiting for - with the four generator criteria moved to GE-0036
**verbatim**. GE-0036 now lists them, depends on GE-0041, and has gained a
criterion to re-run experiment 10 on the generator it produces.

### CLAUDE.md and .claude/ had never been tracked

Found by GE-0030 and not fixed there. Steven's global ignore
(`~/.config/git/ignore` lines 2-3) excludes `CLAUDE.md` and `.claude/`, so the
project instructions and all eight agent definitions existed on exactly one
machine - no fresh clone, no cloud session and no parallel worktree could see
them. A repo `.gitignore` outranks the global one, so the fix is four negation
lines; the one subtlety is that `!.claude/` has to come first, because git will
not descend into an excluded directory to re-include a file inside it.

`settings.json` and `scheduled_tasks.lock` are deliberately still ignored:
machine-specific state and a runtime file. Verified with `git check-ignore -v`
and by cloning the branch into a temp directory and checking `git status` comes
up clean.

While there, the six writing agents still said "only Steven merges to `main`",
which GE-0030 superseded. They now describe the real rule: a green `checks` run
is the gate, the loop merges its own PR with `--admin --squash`, and work
outside the loop stops at `tickets/review/`.

### Merged under the GE-0046 rule change

This branch was PR-only and sat in `review/` waiting for Steven's merge, which
is the rule GE-0046 then removed. PR #41 was merged with
`gh pr merge --admin --squash` on its green `checks` run and the ticket moved
here in the same pass - the merge path every PR now takes.
