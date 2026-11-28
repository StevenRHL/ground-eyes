---
id: GE-0063
title: Stop paying for CI runs nobody reads, and parallelise the suite
module: infra
owner: devops
priority: high
depends_on: []
branch: ge-0063-cut-loop-overhead
---
## Goal
Cut the fixed overhead every ticket pays: `ci` runs twice on the same sha, `cd`
rebuilds and republishes three images to rename a ticket file, and the suite
runs on one core. Advances no definition-of-done line directly - it buys back
minutes and Actions minutes on every ticket that follows.

## Acceptance criteria
- [x] `ci.yml`'s `push` trigger removed, so one branch sha produces **one**
      `ci` run rather than one per event. `pull_request` and `workflow_call`
      already cover every commit that can reach `main`
- [x] `cd.yml`'s `push` trigger carries `paths-ignore` for `tickets/**`,
      `docs/**` and `**.md`, so the `GE-XXXX: move ticket to done` commit stops
      triggering a full verify-build-publish cycle
- [x] A merge that **does** change code still publishes images - the
      `paths-ignore` must not swallow a real release
- [x] `pytest-xdist` in the dev dependency group, `-n auto` in `addopts`, and
      `uv.lock` updated so `uv sync --locked` still passes in CI
- [x] The suite passes under parallel workers with no cross-worker collision,
      and the wall-clock improvement is recorded in the handoff below
- [x] `.claude/commands/work-ticket.md` step 5 updated: it currently quotes
      "501 tests and about 204 seconds", which this ticket makes wrong
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff

**The duplicate `ci` run was real and is measurable in the history.** Shas
`0d14cdd`, `d3263fe`, `28ff4b0`, `2701c9e`, `ea7c3f5` and `d8019c4` each carry
two successful `ci` runs, one `event=push` and one `event=pull_request`. The
`concurrency` group is keyed on `github.ref`, which is `refs/heads/<branch>`
for the push and `refs/pull/<n>/merge` for the PR, so the two never saw each
other and neither was cancelled. Dropping the `push` trigger is the fix;
`pull_request` fires on every push to a branch that has a PR, so no commit
loses coverage.

**The one gap this opens, stated plainly.** A branch pushed with no PR now gets
no run at all. That is acceptable rather than ideal: `work-ticket.md` step 6
pushes and opens the PR in the same step, and a branch with no PR cannot merge,
so nothing can reach `main` unchecked. If a long-lived PR-less branch ever
becomes a habit, the answer is `workflow_dispatch`, not restoring a trigger
that doubles every run.

**`cd` on a ticket-move commit was the larger waste.** `9aa2b4f`, `7bd362b`
and `6b5ae11` are all `GE-XXXX: move ticket to done` renames, and each one ran
`cd` - a full second CI pass through `verify`, then three image builds pushed
to GHCR - for 6 to 12 minutes, publishing images byte-identical to the ones
already there. One of those runs (`9aa2b4f`) was cancelled mid-flight by the
next merge, which is the clearest sign nobody was reading it.

`paths-ignore` skips a push only when **every** changed file matches, so a
mixed commit still publishes. **This PR is itself the test of that criterion**:
it changes `.github/`, `pyproject.toml` and `uv.lock`, so its own merge to
`main` must produce a `cd` run, while the `move ticket to done` commit that
follows must not. Check both with `gh run list` at the move-to-done step; if
the squash merge produces no `cd` run, the `paths-ignore` is too broad and the
`docs/**` entry is the first suspect.

**Measured, on 10 cores, 1316 tests:**

| configuration | wall clock |
|---|---|
| serial (before) | 221.60 s |
| `-n auto --dist loadfile` | **115.95 s** |
| `-n auto --dist load` (xdist default) | 140.37 s |

All 1316 pass in every configuration, so there is no cross-worker collision to
work around - every test that writes writes under `tmp_path`, and the only
session-scoped fixture (`fixtures_dir` in `modules/dipnet/tests/conftest.py`)
is read-only.

**`--dist loadfile` beats the default, which is the opposite of the usual
advice.** Handing out single tests balances the workers better but re-imports
`dipnet`, `torch` and the experiment scripts on every hop; at this suite's
granularity that import cost is larger than the imbalance it removes. Keeping
the file as the unit also means a parallel failure reproduces by running that
one file on its own, with no `-p no:xdist` incantation.

**Two numbers in the repo's own documentation were stale, both now fixed.**
`work-ticket.md` step 5 claimed "501 tests and about 204 seconds". The suite is
1316 tests, and was 222 s. 501 is roughly where it stood around GE-0040, so the
figure had been wrong for twenty-odd tickets - worth knowing, because step 5 is
the instruction an iteration reads to decide whether running the full suite is
affordable.

**What this does not touch.** The gate itself is unchanged: `checks` and
`fixture-eval` are still the two required contexts, still run on every PR, and
`gh pr merge --squash` on green is still the only path. The saving is in not
running the same gate twice, never in running less of it. `release.yml` keeps
its own `push: tags` trigger and is unaffected by either change.
