# CI troubleshooting log

Running log for GE-0004. Purpose: record what has been tried to get GitHub
Actions running on this repository, so no attempt is repeated blindly and the
next person (or agent) starts from the current state rather than from scratch.

Append a dated entry per attempt. Keep the **Status** line at the top current.

---

## Status (2026-11-13)

**Not working.** GitHub Actions has never produced a single workflow run for
this repository: `GET /repos/StevenRHL/ground-eyes/actions/runs` returns
`total_count: 0`, and no Actions *check suite* is created on any pushed commit
(only a `vercel` suite appears, itself stuck `queued`).

Everything under this repo's control has been verified correct. The remaining
suspects need information only Steven can reach (account billing, or the
banner GitHub renders on the Actions tab).

**Blocked on:** Steven checking https://github.com/StevenRHL/ground-eyes/actions
for an explanatory banner, or granting the `user` token scope
(`gh auth refresh -h github.com -s user`) so the billing API can be read.

---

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

## Still open

1. **Private-repo Actions blocked by billing or spending limit.** The one repo
   that runs Actions here is *public* (minutes are free); `ground-eyes` is
   *private* and consumes the 2,000 free minutes/month. Cannot confirm:
   `GET /users/StevenRHL/settings/billing/actions` needs the `user` token
   scope. Weakened by the fact that no private repo on this account has ever
   run a workflow, so the quota should be untouched — but a $0 spending limit
   or a failed payment method would still block it.
2. **Something repo-specific the REST API does not expose.** The Actions tab
   normally renders a banner stating the reason (disabled, billing, awaiting
   approval). Needs a browser look.
3. **Workflow not yet registered because it is absent from the default
   branch.** `GET actions/workflows` → `total_count: 0`, which is *expected*
   while `main` has no `ci.yml` (that endpoint reflects the default branch).
   Push-triggered runs on feature branches normally work regardless — this is
   how CI-adding PRs show their own CI — so this is the weakest hypothesis,
   but merging the stack to `main` would settle it.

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
   public (Actions minutes are free for public repos) — Steven's call, since
   the repo contains unpublished portfolio work.
4. If billing is fine: merge the stack so `ci.yml` lands on `main`, which
   registers the workflow, then push a no-op commit to a branch and re-check.
5. Last resort: delete and re-add the workflow file under a different name
   (e.g. `.github/workflows/checks.yml`) to force re-indexing.
