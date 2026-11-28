# CI/CD

Four workflows in `.github/workflows/`, matching MVP.md section 9. `ci.yml` is
the gate; the other three call it rather than repeating its steps, so nothing
is published that has not passed exactly what a pull request passes.

```
open a PR / push to it ──► ci.yml  checks · fixture gate · image builds
merge to main ─────► cd.yml ──► ci.yml ──► push images to GHCR   (deploy hook: unused)
             │                            (skipped when the merge is docs/tickets only)
             └─────► Vercel ──► ground-eyes.vercel.app  (apps/web/, its own Git integration)
tag v* ────────────► release.yml ──► version check ──► ci.yml ──► images · wheels · release
03:00 Sydney ──────► nightly-eval.yml   score the fixtures against configs/nightly.yaml
```

## `ci.yml` — the gate

| Trigger | Runs |
|---|---|
| pull request, and every push to one | `checks`, `fixture-eval`, `images` |
| called by `cd.yml` / `release.yml` | `checks`, `fixture-eval` (the caller builds the images itself) |

**A bare branch push is deliberately not a trigger** (GE-0063). It used to be,
and a push to a branch with an open PR therefore fired *both* events on the
same sha. They land in different `concurrency` groups — `refs/heads/<branch>`
against `refs/pull/<n>/merge` — so neither cancelled the other and every commit
was checked twice. Every branch here becomes a PR, and `work-ticket.md` opens
it in the same step that pushes, so nothing reaches `main` unchecked; the only
gap is a branch deliberately kept PR-less, which by definition cannot merge.

Pushes to `main` are not a trigger either: `cd.yml` calls this workflow on the
merge commit, so the checks run once per merge instead of twice. In a reusable
run `github.workflow` is the caller's name, which is how the `images` job knows
to stand aside.

- **`checks`** — `uv sync --locked`, `ruff check`, `ruff format --check`,
  `mypy`, `pytest`, `tickets/validate_tickets.py`. `--locked` means a
  dependency change that was not locked fails here.
- **`fixture-eval`** — the nightly gate (below) on the committed fixtures.
  Proves the data path still runs end to end, and catches a bad threshold edit
  before 03:00 rather than after. Writes the metrics table to the run summary
  and uploads `nightly-metrics.json`.
- **`images`** — builds all three targets of `infra/docker/Dockerfile` and runs
  each built image. Build only, nothing is pushed. On pull requests only:
  private-repo Actions minutes are finite. Since GE-0024 the `CMD`s are real
  servers, so the smoke test passes an explicit `python -c 'import …'` command
  rather than running the image bare — which would block until the job timed
  out. The matrix carries the module name for that reason.

## `cd.yml` — merge to `main`

1. `verify` — `ci.yml` on the merge commit.
2. `images` — builds and pushes `api`, `worker` and `viewer` to GHCR as
   `ghcr.io/stevenrhl/ground-eyes/<target>` tagged `latest`, `main` and
   `sha-<full sha>`, then pulls the pushed digest and runs it, so the smoke
   test is against what was published rather than a local build. As in
   `ci.yml`, the smoke test names the module to import: the images run servers
   now.
   Authentication is the repository's own `GITHUB_TOKEN` — no secret, no
   account setup.
3. `deploy` — **unused by design, not unfinished.** The public demo is static
   files served by Vercel from `apps/web/`, deployed by Vercel's own Git
   integration rather than from CI, so there is no secret to set and nothing
   for this job to do (ADR 0004). It POSTs to `DEPLOY_HOOK_URL` if that secret
   ever exists and otherwise says in the run summary where the site comes from,
   and succeeds. The hook is kept as the route for a container host should one
   be wanted; see `infra/docker/README.md`.

`workflow_dispatch` runs the same thing by hand, with a `deploy` input to skip
the hook.

**A merge that changes only `tickets/**`, `docs/**` or any `.md` does not run
this workflow at all** (GE-0063). Every ticket ends with a
`GE-XXXX: move ticket to done` commit renaming one Markdown file, and that was
spending 6 to 12 minutes on a second full CI run plus three image builds to
republish images byte-identical to the ones already in GHCR. `paths-ignore`
skips a push only when *every* changed file matches, so a merge that touches
code still publishes normally. Nothing is left unverified: the content passed
`checks` and `fixture-eval` on the PR, and branch protection's `strict` keeps
that PR up to date with `main`. Use `workflow_dispatch` to republish by hand if
a docs-only merge ever needs it.

**Why the stack is not hosted as containers.** Three structural reasons, none
of them tunable: `apps/viewer` is Streamlit and needs a process that stays
alive; `ge_worker.jobs.JobStore` is in memory, so `POST /interpret` and
`GET /picks/{run_id}` cannot land in different processes; and `ge-api` reaches
`torch` through `ge-worker` → `dipnet`, which is about 596 MB against a
serverless bundle cap near 250 MB. ADR 0004 has the full reasoning and the
alternatives, including the one to revisit if adding a third-party account ever
becomes acceptable.

## `release.yml` — tag `v*`

```bash
git tag v0.1.0 && git push origin v0.1.0
```

1. `version` — the tag must be `vMAJOR.MINOR.PATCH[-suffix]` and its base must
   equal `project.version` in the root `pyproject.toml` *and* in all five
   workspace members. A mistyped or un-bumped tag fails in seconds, before a
   full test run. A suffix (`v0.1.0-rc.1`) makes it a prerelease: same base
   version, and neither the bare version nor `latest` moves - `0.1.0` has to
   mean the release, not a release candidate.
2. `verify` — `ci.yml`.
3. `wheels` — `uv build --all-packages`, uploaded as an artifact and attached
   to the release.
4. `images` — the same three images, tagged with the tag and the commit, plus
   the bare version and `latest` for a real release.
5. `publish` — a changelog from the commits since the previous `v*` tag, the
   image coordinates, and the model card if `docs/model-card.md` exists (it
   does not yet: there is no trained model, GE-0016 onwards).

## `nightly-eval.yml` — 16:00 UTC, 03:00 Sydney

Runs `experiments/nightly_eval.py`, which scores two runs through
`dipnet.eval` with `configs/eval.yaml` and checks them against the floors and
ceilings in `configs/nightly.yaml`:

| Run | What |
|---|---|
| `nightly-hough-synthetic` | the Hough baseline over 6 synthetic strips at seed 0, exact truth |
| `nightly-hough-fixture` | the same baseline over the committed 5 m of real 16A FMI, scored against the published expert picks in that window, rotated into the borehole frame |

CI never touches the real datasets (MVP.md section 9), so the real-data side
runs on the committed fixture window. **That makes this a regression gate, not
a result.** It answers "did anything get worse?" and nothing else; every
reported number stays in `docs/results.md`, written by the numbered
experiments. The thresholds sit just below what the classical baseline
measures today — raise them as better pipelines land, and never lower one to
make a night pass.

Two things about the orientation thresholds, both from GE-0028.

The fixture run rotates the published picks into the borehole frame before
scoring them. The baseline measures the unrolled image, the pick log publishes
geological attitudes, and 16A is deviated about 68 degrees, so over this window
the two frames differ by a median of 75 degrees. Comparing them directly is not
a strict measurement of orientation — it is not a measurement of orientation,
and it lands near chance however good the predictions are.

Neither run bounds the orientation *median*. Orientation errors are sharply
bimodal: a pick either lands on the feature within a few degrees, or is
unrelated to it and lands anywhere. A median falls in the empty gap between the
two modes and reports which side of the gap it fell on, so one unchanged
configuration measured 13, 29 and 43 degrees across three seed blocks of the
same generator. The gate uses the share of matched picks within a fixed angle
(`min_orientation_within_10deg` and friends, angles from `configs/eval.yaml`),
which moves only when something really changed. The median and P90 stay in the
report to describe the shape.

A failed scheduled night comments on the open `nightly-gate` issue, or opens
one if there is none, so a slip does not sit unread in a tab nobody opens.

Run it by hand:

```bash
uv run python experiments/nightly_eval.py          # the committed thresholds
uv run python experiments/nightly_eval.py --strips 12 --json metrics.json
```

## Manual setup (not automatable from here)

None of this is an approval gate. Each row needs a credential or a GitHub
account setting that lives outside this repository, so an agent cannot reach it
at all - which is a different thing from waiting for a sign-off (GE-0046).

| What | Why it needs the account holder |
|---|---|
| ~~The Vercel project, once~~ **done (GE-0055)** | The project is `steven-rhl/ground-eyes`, serving <https://ground-eyes.vercel.app> from **Root Directory** `apps/web` with no framework and no build command, connected to `StevenRHL/ground-eyes` with `main` as the production branch. Every push to `main` redeploys and every pull request gets a preview URL. Free Hobby tier, no payment card, and **nothing was added to this repository** but a `.gitignore` line for the CLI's `.vercel/` directory - no token, no secret, no workflow step (ADR 0004). Signing in was the one account action; it is spent. |
| GHCR package visibility | Packages inherit the repository's visibility *at the time they were first published*, so `api`, `worker` and `viewer` stayed private when the repository went public in GE-0068. Visibility has **no REST endpoint** - it is a per-package web-UI setting at <https://github.com/users/StevenRHL/packages>, and `gh` needs `read:packages` even to list them (`gh auth refresh -s read:packages,write:packages`). Nothing in this repository is blocked by it: `infra/compose.yaml` **builds locally** (`image: ground-eyes/api:dev`) and never pulls from GHCR, and `cd.yml`'s pull-back smoke test authenticates with the repository's own `GITHUB_TOKEN`. What it costs while private is that the `ghcr.io/stevenrhl/ground-eyes/<target>:v0.1.0` coordinates printed in the `v0.1.0` release notes cannot be pulled by a reader. See the GE-0068 handoff for the current state. |

`DEPLOY_HOOK_URL` used to sit in this table. It is no longer needed by anything:
the public demo is static files on Vercel, not a hosted container. The secret
still turns `cd.yml`'s deploy job on should a container host ever be wanted —
see `infra/docker/README.md` — but nothing is waiting for it.

## Required status checks

A job's check-run name is what branch protection matches, by string. `main`
requires the contexts **`checks`** and **`fixture-eval`**, which is why no job
in `ci.yml` overrides its name with `name:` — a prettier display string would
rename the check run and leave the branch rule waiting forever for a context
nobody reports.

`fixture-eval` joined the required set in GE-0050. It caught a real regression
in GE-0036 that `checks` did not, and a gate that is not required is not a
gate.

The three `images` jobs are reported but **deliberately not required**. They
run only on `pull_request` — private-repo Actions minutes are finite — so a
push-only run never reports them, and requiring a context that is sometimes
absent is how a branch rule ends up waiting forever. They are what makes
`docker run` part of the PR gate; they are not what makes a merge legal.

The full current rule, which is idempotent and is how GE-0050 set it:

```bash
gh api -X PUT repos/StevenRHL/ground-eyes/branches/main/protection --input - <<'JSON'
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

**No approval clause, on purpose.** `@StevenRHL` is the only contributor and
GitHub does not let an author approve their own pull request, so the old
`required_approving_review_count: 1` with `.github/CODEOWNERS` set to
`* @StevenRHL` could never be satisfied — and every merge therefore went
through `gh pr merge --admin`, which bypasses *all* protection including the
required contexts. Removing the review inverted that: `--admin` is no longer
needed, so the contexts are enforced instead of waived. Merge with
`gh pr merge --squash`.

`.github/CODEOWNERS` is left in place as a statement of ownership; with
`require_code_owner_reviews` gone it no longer gates anything.

**A ruleset guards the branch itself.** Separately from the above, the
"main protection" ruleset blocks `deletion` and `non_fast_forward` on the
default branch with an empty `bypass_actors` list — so `main` cannot be deleted
or force-pushed by anyone, admins included. Read it with
`gh api repos/StevenRHL/ground-eyes/rulesets`.

## Notes

- `uv` is pinned to `0.13.8` in every workflow and in the Dockerfile, so an
  image never resolves dependencies differently from a test run.
- Actions are pinned by major tag (`actions/checkout@v4`,
  `docker/build-push-action@v6`); Docker layers are cached per target through
  the GitHub Actions cache.
- Images run as the non-root `ground` user (uid 10001).
- Workflow permissions are least-privilege per job: `contents: read`
  everywhere by default, `packages: write` only where images are pushed,
  `contents: write` only to create a release, `issues: write` only on the
  nightly gate.
- The history of getting Actions to run on this repository at all is in
  `docs/ci-troubleshooting.md`. The lesson worth keeping: if a new workflow
  produces no runs *and* no check suite, the problem is activation or
  permissions, not the YAML.
