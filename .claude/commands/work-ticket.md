---
description: Work one Ground Eyes ticket end to end - branch, build, gate, push, PR, merge - under a usage budget
---

# Work one ticket

You are one iteration of a self-paced `/loop`. Take **one** ticket from
`backlog/` (or resume the one in `doing/`) and carry it all the way to merged,
then report and either continue or end the loop.

Read `MVP.md` and `tickets/README.md` if they are not already in context. They
are the source of truth for scope and for the ticket lifecycle; this command
only says how to drive them.

## 1. Budget gate (always first)

```bash
python3 ~/.claude/claude-usage.py --bump
```

Act on the `status=` field:

- **`STOP` and `tickets/doing/` is empty** - end the loop now:
  `ScheduleWakeup(stop: true)`. Report the budget line and that no ticket was
  started. Do not touch the repo.
- **`STOP` and a ticket is in `doing/`** - finish *that* ticket through merge,
  then end the loop. Never abandon half-done work; a ticket left mid-flight
  costs more to resume than it saved.
- **`WARN`** - work the current ticket, then end the loop. Do not start another.
- **`OK`** - proceed normally.

Carry the budget line forward; step 8 reports it.

## 2. Pick the ticket

If `tickets/doing/` holds a ticket, that is the ticket - resume it, do not pick
a new one. One ticket, one branch, at a time.

Otherwise derive the ready set fresh (do not trust any previous ordering, it
goes stale as PRs merge):

```bash
ls tickets/done/ tickets/backlog/
```

A `backlog/` ticket is **ready** when every ID in its `depends_on:` has a file
in `tickets/done/`. Among ready tickets choose by:

1. `priority:` - high before medium before low;
2. then how many other tickets name it in their `depends_on:` - unblock the most.

If nothing is ready, say so and end the loop (`ScheduleWakeup(stop: true)`).

## 3. Branch

If already on the ticket's `branch:` value, stay there. Otherwise:

```bash
git switch main && git pull --ff-only
git switch -c <branch-from-frontmatter>
git mv tickets/backlog/GE-XXXX-*.md tickets/doing/
```

The `git mv` belongs in the first commit on the branch.

## 4. Do the work

Build against the ticket's acceptance criteria, in order. Tick each `- [ ]` to
`- [x]` only when it is genuinely met by code that runs. **Never reword, soften
or delete a criterion to match what you built** - if a criterion is wrong, stop
and say so.

Reuse before writing: the existing `dipnet` modules and `experiments/` scripts
are the patterns to extend. Check for an existing helper before adding one.

**Do not stop for approval.** None of the `MVP.md` section 11 guardrails is a
gate any more - not a dependency that needs system packages, a change to
`libs/contract`, a download over 2 GB, deleting files, nor changing the splits.
Each needs a *recorded decision*: do it, and write what you did and why into
the ticket's Notes / handoff (a `libs/contract` change also needs an ADR, which
you write). Never end an iteration on a question Steven has to answer.

The one thing that still stops the iteration is an unsourced number: never
report a figure that does not come from a script in `experiments/` logged to
`docs/results.md`.

## 5. Local gate

Mirror `ci.yml` exactly, so a red CI is a surprise rather than routine:

```bash
uv run ruff check . && uv run ruff format --check . \
  && uv run mypy && uv run pytest -q \
  && uv run python tickets/validate_tickets.py
```

Run the **full** suite once, here, at the end. It is 1316 tests and about 116
seconds on 10 cores - `pytest-xdist` runs it at `-n auto` from `addopts`, so
there is no flag to remember (GE-0063 measured 222 s before that). While
iterating on code, run only the test files you are touching
(`uv run pytest tests/path -q`).

## 6. Hand off and open the PR

1. Fill in the ticket's **Notes / handoff**: what was done, what is left, and
   any gotchas the next person needs.
2. `git mv tickets/doing/GE-XXXX-*.md tickets/review/`
3. Commit: `GE-XXXX: <imperative summary>` - ticket ID first.
4. `git push -u origin <branch>`
5. `gh pr create --title "GE-XXXX: <summary>" --body "<what and why, criteria met>"`

**Authorship is strict.** Steven is the only author. Never add
`Co-Authored-By`, "Generated with Claude Code", or any Claude/AI attribution to
a commit message, PR title, PR body, or code comment.

## 7. Merge once CI is green

```bash
gh pr checks --watch --interval 30
```

One Bash call, 600 s timeout - CI runs comfortably inside that. If it exceeds
the timeout, use `ScheduleWakeup` with ~300 s rather than polling tightly.

- **Green** - `gh pr merge --squash --delete-branch`, then:
  ```bash
  git switch main && git pull --ff-only
  git mv tickets/review/GE-XXXX-*.md tickets/done/
  git commit -m "GE-XXXX: move ticket to done" && git push
  ```
  (**No `--admin`.** `main` requires the `checks` and `fixture-eval` contexts
  and nothing else, so a green run is what merges - GE-0050 removed the review
  requirement that made the flag necessary. `--admin` bypassed *every*
  requirement including those contexts, so reaching for it now waives the only
  gate this repository has. If a merge is refused, read the reason instead:
  `strict` is still on, so a branch behind `main` is the usual one - pull,
  push, and let the run go green again.)
- **Red** - read the failing job's log, fix on the branch, push again. After
  **two** failed attempts, stop and report rather than grinding.

## 8. Report

One line: ticket ID, what landed, PR number and merge state, plus the budget
line from step 1. Then either start the next iteration or end the loop per the
step 1 verdict.

## Spend discipline

These exist because the loop is meant to run unattended on a metered plan:

- **No subagents.** Each one cold-starts and re-derives context this loop
  already holds - the most expensive possible way to get an answer here.
- **Full suite once per ticket**, never per edit.
- **One ticket per branch per PR.** Batching makes diffs large, CI slow and
  failures ambiguous.
- **Do not re-read** a file already read this iteration, or re-run a gate that
  passed on unchanged inputs.
- Prefer one targeted `grep` over a broad sweep; prefer reading the one
  function over the whole module.
