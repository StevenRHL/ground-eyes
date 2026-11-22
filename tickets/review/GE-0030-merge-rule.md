---
id: GE-0030
title: Record that a green CI run is what merges to main
module: docs
owner: steven
priority: high
depends_on: [GE-0027]
branch: ge-0030-merge-rule
---
## Goal
Three files say "only Steven merges to `main`": `CLAUDE.md`, `MVP.md` section 7
rule 4, and `tickets/README.md`. That stopped being what happens. Steven's
decision, 2026-11-23: the `/work-ticket` loop merges its own PR once the
`checks` run is green, via `gh pr merge --admin --squash`, so the gate on
`main` is the CI contract rather than a manual approval.

The mechanics already allow it - `main` requires the `checks` context and one
approval, but `enforce_admins` is false - so the rule and the behaviour have
simply drifted apart. That drift is the problem worth fixing: an agent reading
`CLAUDE.md` finds a rule saying stop, and stops, which is the one failure mode
an unattended loop cannot recover from by itself.

Nothing here changes what is *enforced*. Branch protection is untouched; this
ticket only makes the written process match it.

## Acceptance criteria
- [x] `MVP.md` section 7 rule 4 states that a green `checks` run is what merges,
      and names the loop as the thing that performs the merge
- [x] `tickets/README.md` lifecycle describes `review/` as "PR open, CI running"
      and `done/` as reached after a green merge, with the four folders unchanged
- [x] Both keep the distinction that work done outside the loop stops at
      `review/`, so a human-opened PR is still Steven's to merge
- [x] Branch protection on `main` is not modified by this ticket

## Notes / handoff

Done. `MVP.md` section 7 rule 4 and `tickets/README.md` (both the lifecycle
list and step 5 of "Working a ticket") now say that a green `checks` run is
what merges, and name the loop as the thing that performs it. Both keep the
distinction that a PR opened by hand stops at `review/`.

`CLAUDE.md` carries the same wording but is **not in this diff**: it is covered
by Steven's global gitignore (`~/.config/git/ignore`) and has never been
tracked in this repo, so the edit exists only on his machine. Worth knowing -
the file that Claude Code reads first is the one file of the three that does
not travel with a clone, so a cloud session or a fresh checkout will not see
it. Tracking it is a separate decision and not taken here.

Branch protection was not touched, as required: `main` still requires the
`checks` context and one approving review, with `enforce_admins` false, which
is what makes `--admin` the sanctioned path rather than a loophole. The written
process now matches the enforcement instead of contradicting it.

Left alone deliberately: the six `.claude/agents/*.md` files still say "open
PRs; only Steven merges to `main`". They are untracked local files, the
`/work-ticket` loop spawns no subagents, and for an agent Steven dispatches by
hand that instruction is still the conservative default. Revisit only if
agents start merging.
