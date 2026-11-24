# Tickets

Every piece of work in Ground Eyes is a Markdown ticket in this folder. The
backlog in MVP.md section 10 is the source of these tickets; MVP.md remains the
source of truth for scope.

## The current line of work

Backlog folders have no order in them, so this is where the order lives. As of
**2026-11-24**, after GE-0031:

| # | Ticket | Why here |
|---|---|---|
| 0 | PR #35 (GE-0031) merged, GE-0031 and GE-0026 moved to `done/` | GE-0032, GE-0033, GE-0034, GE-0035 all depend on GE-0031 |
| 1 | **GE-0032** serve the swept threshold | an hour's work, and the served path is currently several times worse than the checkpoint it reads |
| 2 | **GE-0033** fit the threshold on the fine-tune block | cheap, and it builds the per-domain threshold plumbing the next two need |
| 3 | **GE-0035** measure the domain gap | trains nothing; decides whether GE-0036 or GE-0020 is the lever |
| 4 | **GE-0036** fit the generator / **GE-0020** pretrain on real FMI | the two levers on the sim-to-real gap (ADR 0003); either order, but the second re-states the first's baseline |
| 5 | **GE-0034** retrain the ensemble | run once, on whichever recipe wins, rather than twice |
| 6 | **GE-0024** + **GE-0025** ship v0.1.0 | the last three unchecked boxes in MVP.md's definition of done |
| - | **GE-0021** cross-well on 16B | blocked on locating a 16B image product, which may not exist publicly |
| - | **GE-0037** assert the label inventory | independent of the above; protects a document rather than a number |
| - | **GE-0038** fitter gates on a real mask | opened by GE-0033; best run *after* a better mask exists, not before |
| - | **GE-0039** refresh the proposal's numbers | outward-facing and currently contradicts `docs/results.md`; needs Steven's answer first |
| - | **GE-0040** byte-reproducible fixtures | the fix is already written in `7160b67`; a cherry-pick, not a design job |
| 4b | **GE-0041** bed_boundary is unidentifiable | opened by GE-0035; bounds every type number, so it comes **before** GE-0034 |

The reason this order exists rather than "highest priority first": the project's
largest measured problem is the sim-to-real gap - pick F1 0.749 and precision
1.000 on held-out synthetic against 0.235 and 0.136 on real 16A - and items 1
and 2 are hours of work that sharpen the expensive items behind them. See
[ADR 0003](../docs/adr/0003-calibrate-the-generator.md).

## Lifecycle

A ticket is a file that moves between four folders with `git mv`:

```
backlog/  ->  doing/  ->  review/  ->  done/
```

- **backlog/** — defined but not started.
- **doing/** — someone (one agent, one ticket, one branch) is working on it.
  Move the ticket here in the first commit on the ticket's branch.
- **review/** — the branch has an open PR and CI is running on it.
- **done/** — the PR is merged. The `/work-ticket` loop merges its own PR once
  the `checks` run is green (`gh pr merge --admin --squash`) and then moves the
  ticket here. A PR opened by hand stops at **review/** for Steven. Either way
  the gate is the same green `checks` run; nothing merges without it.

## Naming

| Thing | Rule | Example |
|---|---|---|
| Filename | `GE-XXXX-short-name.md` | `GE-0007-data-download.md` |
| Branch | `ge-xxxx-short-name` (in the `branch:` key) | `ge-0007-data-download` |
| Commit message | starts with the ticket ID | `GE-0007: parse FMI image frames` |
| PR title | starts with the ticket ID | `GE-0007: download script for FORGE datasets` |

## Frontmatter

Copy `TEMPLATE.md`. Required keys:

- `id` — `GE-XXXX`, must match the filename.
- `title` — short imperative sentence.
- `module` — one of `dipnet`, `contract`, `infra`, `api`, `viewer`, `docs`.
- `owner` — one of the eight agents (`architect`, `data-engineer`,
  `ml-engineer`, `backend`, `frontend`, `devops`, `reviewer`, `geo-advisor`)
  or `steven`.
- `priority` — `high`, `medium` or `low`.
- `depends_on` — list of ticket IDs that must be done first, e.g. `[GE-0001]`
  or `[]`. Every ID must exist as a ticket file.
- `branch` — `ge-xxxx-short-name`, where `xxxx` matches the ticket number.

## Validation

`tickets/validate_tickets.py` checks every ticket and is run by CI (GE-0004)
and pre-commit:

```bash
uv run python tickets/validate_tickets.py
```

It exits non-zero with one message per problem. Keep it passing.

## Working a ticket

1. Branch from the latest state: `git switch -c ge-xxxx-short-name`
   (parallel agents use worktrees: `git worktree add ../ge-xxxx -b ge-xxxx-...`).
2. `git mv` the ticket from `backlog/` to `doing/` in your first commit.
3. Tick acceptance criteria as you meet them; never delete or reword them to fit.
4. Before opening the PR: update "Notes / handoff" (what was done, what is
   left, gotchas) and `git mv` the ticket to `review/`.
5. Once the PR is merged, the ticket moves to `done/`. The `/work-ticket` loop
   does this itself after merging on green; otherwise it happens after Steven
   merges.
