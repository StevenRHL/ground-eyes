# Tickets

Every piece of work in Ground Eyes is a Markdown ticket in this folder. The
backlog in MVP.md section 10 is the source of these tickets; MVP.md remains the
source of truth for scope.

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
