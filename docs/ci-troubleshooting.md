# CI troubleshooting log

Running log for GE-0004. Purpose: record what has been tried to get GitHub
Actions running on this repository, so no attempt is repeated blindly and the
next person (or agent) starts from the current state rather than from scratch.

Append a dated entry per attempt. Keep the **Status** line at the top current.

---

## Status (2026-11-13)

**Working.** Resolved. `ci.yml` runs and passes on every branch that carries
it: `ge-0004-ci-precommit`, `ge-0005-contract`, `ge-0006-adrs` — on both
`push` and `pull_request` events, in roughly 15-20s per run.

**Root cause: GitHub Actions was never activated on this repository.** No
workflow had ever existed here (`ground-eyes` is the first private repo on the
account with one), and GitHub did not create runs or check suites for the
pushes that introduced `ci.yml`. The first workflow run that GitHub *did*
accept — a throwaway minimal workflow on a branch cut straight from `main` —
activated Actions for the repo. Every subsequent event, including on the
already-pushed `ci.yml` branches, has been picked up normally since.

Earlier pushes were **not** retroactively processed: branches pushed while
Actions was cold stayed check-less until a new event (a push, or a PR
close/reopen) arrived after activation.

Nothing in `ci.yml`, the repo settings, the account or the billing state was
ever at fault. The workflow passed first try, unmodified.

## Ruled out

Each of these was checked and is **not** the cause.

| Hypothesis | Evidence it is not the cause |
|---|---|
| Workflow file missing from the remote | `GET contents/.github/workflows/ci.yml?ref=…` returns 1155 bytes on `ge-0004-ci-precommit`, `ge-0005-contract` and `ge-0006-adrs` |
| Invalid workflow YAML | Parses cleanly; triggers resolve to `{'push': {'branches': ['**']}, 'pull_request': None}`. (`on:` becoming the YAML 1.1 boolean `True` is normal and GitHub handles it.) |
| Actions disabled on the repo | `GET actions/permissions` → `{"enabled": true, "allowed_actions": "all"}` |
| Repo archived / disabled / a fork | `{"archived": false, "disabled": false, "fork": false}` |
| GitHub outage | githubstatus.com: Actions, Webhooks, API, Git Operations all `operational`; no unresolved incidents |
| Account cannot run Actions at all | `StevenRHL/OpenCVxAWS` (public) has 11 successful runs, most recent 2026-09-16 |
| Push event never reached GitHub | Branches are on the remote at the expected SHAs; a `vercel` check suite *is* created per commit, so webhooks fire |
| Token lacked `workflow` scope | Fixed before these pushes; `gh auth refresh -s workflow` completed and pushes containing `ci.yml` succeeded |

## Also ruled out during diagnosis

| Hypothesis | Evidence it was not the cause |
|---|---|
| Actions minutes exhausted / billing block | Account is **Pro** (3,000 private-repo minutes/month). New billing API (`/users/StevenRHL/settings/billing/usage`; the old `billing/actions` endpoint is retired, HTTP 410) shows **16 minutes used ever** — September, on the public `OpenCVxAWS`, fully discounted. November usage empty. |
| New or restricted account | Account created 2023-09-08. |
| Corrupted or mis-encoded workflow file | Remote bytes are md5-identical to local; plain ASCII, no BOM. |
| Something wrong with `ci.yml` itself | It passed on first execution with zero edits. |

## Attempts

### 2026-11-13 — initial pushes
Pushed `ge-0003-ticket-system`, `ge-0004-ci-precommit`, `ge-0005-contract`,
`ge-0006-adrs` (the last three contain `ci.yml`) and opened PRs #4-#7.
**Result:** no runs after ~30s, ~75s, ~165s of polling.

### 2026-11-13 — empty commit to force a push event
`git commit --allow-empty -m "GE-0004: trigger CI"` on `ge-0006-adrs`, pushed.
**Result:** no run, no Actions check suite. Attempted to drop the commit
afterwards with `git reset --hard` + force-push; the force-push was declined by
the local permission classifier, so that empty commit is still on
`ge-0006-adrs`. It is content-free — drop it with
`git reset --hard a29c020 && git push -f origin ge-0006-adrs`, or just
squash-merge PR #7.

### 2026-11-13 — environment survey
Compared every repo on the account (run counts, visibility), checked repo
flags, validated the YAML, checked GitHub status. Produced the "Ruled out"
table above. **Result:** narrowed to the two open hypotheses.

## What to try next, in order

1. Open the Actions tab in a browser and read any banner — fastest path to the
   actual reason.
2. `gh auth refresh -h github.com -s user`, then
   `gh api /users/StevenRHL/settings/billing/actions` to see
   `included_minutes`, `total_minutes_used` and whether a spending limit is
   blocking private-repo runs.
3. If billing is the cause: either raise the spending limit, or make the repo
   public (Actions minutes are free for public repos). Both are account-level
   settings an agent cannot reach, and publishing unpublished portfolio work is
   irreversible — record the finding and carry on rather than waiting on it.
4. If billing is fine: merge the stack so `ci.yml` lands on `main`, which
   registers the workflow, then push a no-op commit to a branch and re-check.
5. Last resort: delete and re-add the workflow file under a different name
   (e.g. `.github/workflows/checks.yml`) to force re-indexing.

### 2026-11-13 — billing and account survey (after `gh auth refresh -s user`)
Read the new billing usage API and account plan. **Result:** billing and
account age ruled out; hypothesis 1 dead. Left with "something repo-specific
the API does not expose".

### 2026-11-13 — clean-room smoke test (decisive)
Cut `ci-smoke-test` straight from `origin/main`, containing one minimal
workflow (`smoke.yml`, `on: push`, a single `echo`) and nothing else. This
removed every variable: the PR stack, the non-default PR bases, and the
contents of `ci.yml`.
**Result: it ran within 20s and succeeded** — proving Actions worked on this
private repo all along, and that the blocker was activation, not configuration.
Branch and workflow deleted afterwards (local and remote).

### 2026-11-13 — re-trigger the real workflow
Pushed a commit to `ge-0004-ci-precommit` after activation.
**Result: `ci` passed on both `push` and `pull_request`, ~15s.**
Then closed and reopened PRs #6 and #7 to fire `pull_request` events on
`ge-0005-contract` and `ge-0006-adrs` without adding commit churn.
**Result: both green.**

## Lessons for this repo

1. **A repo's first-ever workflow may need an activation event.** If a new
   workflow produces no runs *and* no Actions check suite, do not debug the
   YAML — push a one-line throwaway workflow and see whether that runs.
   `total_count: 0` on `actions/runs` plus a missing Actions check suite means
   GitHub never attempted the run, which is an activation or permissions
   signal, not a syntax one.
2. **Activation is not retroactive.** Branches pushed while Actions was cold
   need a fresh event: a new commit, or a PR close/reopen (cheaper — it fires
   `pull_request` with no history pollution, since the default activity types
   include `reopened`).
3. PRs whose head *and* base both predate `ci.yml` (#1-#4) correctly show no
   checks. They will get CI once `ci.yml` is on `main`, because `pull_request`
   runs the workflow from the merge commit.
4. The old user billing endpoints are gone (HTTP 410); use
   `/users/{user}/settings/billing/usage`.

## Residual cleanup

Two content-free commits remain from the diagnosis, both harmless:

- `ge-0006-adrs`: `GE-0004: trigger CI` (empty)
- `ge-0004-ci-precommit`: `GE-0004: re-trigger CI probe` (empty)

Removing them needs a force-push, which the local permission classifier
declined, so they were left in place. Squash-merging the PRs makes them
disappear; otherwise:

```bash
git reset --hard <sha-before-the-empty-commit> && git push -f origin <branch>
```

Note this also means `ge-0005-contract` and `ge-0006-adrs` sit one empty commit
behind `ge-0004-ci-precommit`. It does not affect their diffs or their green
checks.
