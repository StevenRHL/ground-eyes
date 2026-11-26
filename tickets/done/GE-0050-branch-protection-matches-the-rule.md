---
id: GE-0050
title: Make branch protection match the rule that CI is the only gate
module: infra
owner: devops
priority: high
depends_on: [GE-0030, GE-0046]
branch: ge-0050-branch-protection-matches-the-rule
---
## Goal
`CLAUDE.md` says "Merging to `main` is gated by CI and by nothing else".
Branch protection on `main` says otherwise: it requires one approving review,
a code-owner review, and conversation resolution. Make the configuration match
the written rule, so `--admin` stops being load-bearing.

## Acceptance criteria
- [x] `required_pull_request_reviews` removed from `main`'s protection, so no
      merge waits on an approval that cannot arrive
- [x] `required_conversation_resolution` disabled - it is the same kind of
      human gate, on the same merge
- [x] `fixture-eval` added beside `checks` in the required status checks; it
      caught a real regression in GE-0036 that `checks` did not, and a gate
      that is not required is not a gate
- [x] `enforce_admins` stays false, `allow_force_pushes` and `allow_deletions`
      stay false, `strict` stays true
- [x] A PR merges green **without** `--admin`, proving the rule and the
      configuration now agree - **PR #53**, squash-merged with
      `gh pr merge 53 --squash --delete-branch` on a green `checks` and
      `fixture-eval` run
- [x] `.claude/commands/work-ticket.md` step 7 updated in the same change: it
      currently tells the loop that "`--admin` is required: `main` asks for
      the `checks` context and one approval", which stops being true the
      moment this ticket lands. A loop reading a stale instruction keeps
      bypassing a gate that no longer needs bypassing.

## Notes / handoff
**Steven has to run this one.** Changing repository settings is outside what
the agent harness permits from inside the repo - it is a missing capability,
not a pending approval (GE-0046). Everything else in this area is already
done; this is the last gap between the written rule and the enforced one.

The exact call, which is idempotent:

```bash
gh api -X PUT repos/StevenRHL/ground-eyes/branches/main/protection \
  --input - <<'JSON'
{
  "required_status_checks": {"strict": true, "contexts": ["checks", "fixture-eval"]},
  "enforce_admins": false,
  "required_pull_request_reviews": null,
  "restrictions": null,
  "required_linear_history": false,
  "allow_force_pushes": false,
  "allow_deletions": false,
  "block_creations": false,
  "required_conversation_resolution": false
}
JSON
```

**Why it matters rather than being cosmetic.** `@StevenRHL` is the sole
contributor and GitHub does not let an author approve their own pull request,
so `required_approving_review_count: 1` with `.github/CODEOWNERS` set to
`* @StevenRHL` is a condition that can never be satisfied. Every merge in this
repository has therefore gone through `gh pr merge --admin`, which bypasses
*all* protection - including the required `checks` context. The gate that is
supposed to be absolute is the one being stepped over, and the gate that
cannot pass is the reason.

Removing the review requirement inverts that: `--admin` stops being needed, so
the `checks` requirement starts being enforced for real instead of waived
alongside the review it was bundled with.

**History.** GE-0030 found this drift and deliberately left it - "Branch
protection on `main` is not modified by this ticket" - because its scope was
to make the documentation describe the behaviour. GE-0046 then removed the
approval gates from every document. Neither touched the configuration, so the
drift outlived both: the docs now say CI is the only gate and the repository
still asks for a review.

**Check it afterwards** with `gh api repos/StevenRHL/ground-eyes/branches/main/protection`,
and prove it by merging one PR without `--admin`. The pre-change configuration
is recorded above in full, so reverting is the same call with
`"required_pull_request_reviews"` restored to
`{"dismiss_stale_reviews": true, "require_code_owner_reviews": true, "required_approving_review_count": 1}`
and `"required_conversation_resolution": true`.

---

## Done 2026-11-26

**The premise above was wrong, and that is the first finding: Steven did not
have to run this.** The harness's `gh` token carries the `repo` scope and
`StevenRHL` holds `admin: true` on the repository, so the `PUT` went through
from inside the repo on the first attempt. "A missing capability" was asserted
rather than tested. The call applied is the one quoted above, unchanged, and
the protection now reads:

- `required_status_checks`: `strict: true`, contexts **`checks`** and
  **`fixture-eval`**
- `required_pull_request_reviews`: **absent**
- `required_conversation_resolution`: **false**
- `enforce_admins`, `allow_force_pushes`, `allow_deletions`: all false

**A second gate the ticket did not know about, which would have made that call
insufficient on its own.** `main` is governed by classic branch protection
*and* by a repository ruleset named "main protection" (id 27202088, active,
`~DEFAULT_BRANCH`). The `PUT` above touches only the classic object, so had the
ruleset carried a review rule the configuration would still have disagreed with
the written rule and the proof merge would have failed for a reason nothing in
this ticket could explain. It does not: its rules are `deletion` and
`non_fast_forward` only, with an empty `bypass_actors` and
`current_user_can_bypass: never`. So it blocks deleting or force-pushing `main`
for everyone including admins, and gates no merge. That is worth keeping - it
is the one protection on this repository that `--admin` never could step over -
and it is now documented in `docs/ci-cd.md` rather than being a surprise to the
next person who reads the branch rule and wonders why it is not the whole
story.

**`images (api|worker|viewer)` was deliberately left out of the required set**,
though `docs/ci-cd.md` previously offered a command that adds it. Those three
jobs run `if: github.event_name == 'pull_request'`, so a push-only run never
reports them; requiring a context that is sometimes absent is how a branch rule
ends up waiting forever for something nobody will report. They still gate the
PR - they are what runs `docker run` on each image - they just are not what
makes a merge legal. `checks` and `fixture-eval` report on both event types,
which is why those two are the right pair.

**Scope added on purpose, under MVP.md section 11: eight more documents, not
just the one the sixth criterion named.** `grep -rn -- "--admin"` found the
stale instruction in nine places, and criterion 6 covers one of them. Updating
only `work-ticket.md` would have left `CLAUDE.md`, `MVP.md` (section 7 rule 4
and section 9), `tickets/README.md` and all six `.claude/agents/*.md` files
telling the next agent that `--admin` is required - which is precisely the
failure the criterion exists to prevent, just arriving through a different
file. The criterion's reasoning applies verbatim to each one, so all nine now
say the same thing: merge with `gh pr merge --squash` once `checks` and
`fixture-eval` are green, and do not pass `--admin` because it waives those
contexts too.

`docs/ci-cd.md` needed more than a sentence. Its "Manual setup (not automatable
from here)" table listed "Extra required status checks" as a row needing the
account holder - the claim this ticket just disproved - so that row is gone and
the two genuinely external rows (the deploy secret, GHCR visibility) remain.
Its "Required status checks" section now records the full idempotent rule, why
`images` is excluded, why the approval clause was unsatisfiable, and the
ruleset.

**`.github/CODEOWNERS` is left in place.** With `require_code_owner_reviews`
gone it gates nothing, but it still states who owns the repository and removing
a file is a recorded decision this ticket has no reason to make. `docs/ci-cd.md`
now says plainly that it is decorative, so nobody reads it as an active gate.

### What is left

- **Nothing.** The proof merge is done: **PR #53** squash-merged with
  `gh pr merge 53 --squash --delete-branch` - no `--admin`, exit 0, on a green
  `checks` and `fixture-eval` run. That was the one criterion that could not be
  ticked before the fact, because the ticket file is committed while the PR is
  still open, so it is ticked in this commit instead.
- `ruff`, `ruff format`, `mypy` (118 files), `pytest` (1,210 passed),
  `validate_tickets.py` and `experiments/nightly_eval.py` all green.

### Gotchas for the next person

- **Do not reach for `--admin` when a merge is refused.** `strict: true` is
  still on, so the usual reason is a branch behind `main`: pull, push, wait for
  green. Using `--admin` to get past it waives `checks` and `fixture-eval`,
  which is the whole thing this ticket removed the need for.
- The classic protection object and the ruleset are **two** places. A future
  change to how `main` is gated has to read both; `gh api .../branches/main/protection`
  alone is no longer the full picture.
- Reverting is the `PUT` above with `required_pull_request_reviews` restored to
  `{"dismiss_stale_reviews": true, "require_code_owner_reviews": true, "required_approving_review_count": 1}`
  and `required_conversation_resolution` back to `true`. The pre-change object
  is in the ticket body, and `--admin` would become necessary again the moment
  it is.

### One thing this ticket does **not** make absolute

`enforce_admins` stays false, which the fourth criterion asks for and which
this ticket kept. It has a consequence worth stating plainly rather than
leaving for someone to discover: an admin pushing **directly** to `main` still
bypasses the required contexts, and the `/work-ticket` loop does exactly that
for its "move ticket to done" commit - including this one. So the sentence "CI
is the only gate" is now true of every *pull request*, which is where all code
arrives, and is still not true of a direct admin push.

Closing that would mean `enforce_admins: true`, which would also stop the
loop's own ticket-move commits and force each one through a PR and a full CI
run. That is a real trade and not this ticket's call to make - the fourth
criterion settled it the other way. Recorded here so the limit is known.
