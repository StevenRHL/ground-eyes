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
- [ ] `required_pull_request_reviews` removed from `main`'s protection, so no
      merge waits on an approval that cannot arrive
- [ ] `required_conversation_resolution` disabled - it is the same kind of
      human gate, on the same merge
- [ ] `fixture-eval` added beside `checks` in the required status checks; it
      caught a real regression in GE-0036 that `checks` did not, and a gate
      that is not required is not a gate
- [ ] `enforce_admins` stays false, `allow_force_pushes` and `allow_deletions`
      stay false, `strict` stays true
- [ ] A PR merges green **without** `--admin`, proving the rule and the
      configuration now agree
- [ ] `.claude/commands/work-ticket.md` step 7 updated in the same change: it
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
