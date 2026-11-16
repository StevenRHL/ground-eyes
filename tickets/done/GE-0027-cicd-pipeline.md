---
id: GE-0027
title: Complete the CI/CD pipeline
module: infra
owner: steven
priority: high
depends_on: [GE-0004, GE-0011, GE-0024]
branch: ge-0027-cicd-pipeline
---
## Goal
Build out the four workflows MVP.md section 9 asks for — `ci`, `cd`,
`nightly-eval`, `release` — with the images they publish, so every merge is
gated, published and (once a target exists) deployed, and a regression is
caught the night it lands.

Carved out of GE-0024, which also asks for a `docker compose up` that runs the
real services. That part waits for GE-0022 and GE-0023; everything that does
not depend on them is here.

## Acceptance criteria
- [x] `ci.yml` is the single gate and is reusable: `cd.yml` and `release.yml`
      call it instead of repeating its steps, and pushes to `main` no longer
      run it twice
- [x] `ci.yml` builds all three images on pull requests and runs each built
      image, replacing the GE-0004 "no Dockerfiles yet" placeholder step
- [x] `ci.yml` runs the fixture scoring gate, so the real-pixels data path is
      exercised on every PR and a bad threshold fails before 03:00
- [x] `infra/docker/Dockerfile` with an `api`, `worker` and `viewer` target,
      `.dockerignore`, `infra/compose.yaml`, `infra/docker/README.md`
- [x] `cd.yml`: on merge to `main`, the gate, then build and push the three
      images to GHCR (`latest`, `main`, `sha-<sha>`), then smoke test the
      published digest, then deploy if `DEPLOY_HOOK_URL` is set
- [x] `nightly-eval.yml`: scheduled gate on the committed fixtures, fails past
      a threshold, opens or comments on a `nightly-gate` issue
- [x] `experiments/nightly_eval.py` + `configs/nightly.yaml`: two scored runs
      (synthetic and the real 16A fixture window) with floors and ceilings,
      exit 1 on a breach, tests for the gate logic
- [x] `release.yml`: on `v*`, tag-vs-version check, the gate, wheels,
      versioned images, changelog, GitHub release
- [x] `docs/ci-cd.md` documents every trigger, job, input and output, and what
      still needs a person
- [x] Verified by actually running: `ci` green on the PR, `release` green on a
      throwaway prerelease tag, `cd` green on the merge, `nightly-eval` green
      on a manual dispatch

## Notes / handoff
Written and checked locally (`ruff`, `mypy`, 434 tests, the gate on both its
pass and fail paths, `uv build --all-packages`). Docker is not installed on
this machine, so the images are built and smoke-tested in Actions rather than
here.

Verified by running, not by reading:

- **`ci`** — green on PR #22 (run 43830093749): `checks`, `fixture-eval`, and
  all three `images` builds with their smoke runs. The gate's numbers on
  ubuntu/x86 match the macOS/arm64 numbers in `configs/nightly.yaml` to three
  decimal places, so the thresholds are not platform-local.
- **`release`** — green on throwaway prerelease tag `v0.1.0-ci-verify` (run
  43830109238): the tag-vs-version check, the gate, 10 wheels and sdists
  attached, three images pushed to GHCR, a changelog, and the model-card
  section correctly saying why there is no model card. Release and tag deleted
  afterwards; `gh release list` and `git ls-remote --tags` are both empty.
- **`verify / image` was skipped in that run**, which is the point:
  `github.workflow` is the caller's name in a reusable run, so `cd`/`release`
  do not rebuild what they are about to build themselves.
- **`cd`** — green on the merge of #22 (run 43830858472): the gate, then all
  three images pushed to GHCR as `latest`, `main` and `sha-653d227…`, each one
  then *pulled back by digest and run* ("Unable to find image … locally"
  followed by the package's own line in the log), so the smoke test was
  against what shipped rather than a local build. The deploy job took its
  `configured=false` branch and reported "Deploy skipped" in the run summary,
  as designed while no target exists.
- **The merge produced no `ci` run of its own**, only `cd` — so the "one run
  per merge, not two" claim holds.
- **`nightly-eval`** — green by dispatch on `main` (run 43830901418): every
  threshold passed, the metrics artifact uploaded, no issue raised.
- **The nightly failure path is verified too**, which was worth doing properly
  because it is the part nobody would notice was broken. Two dispatches with
  `strips=0` (which scores nothing, so every synthetic threshold breaches and
  an unmeasurable metric is confirmed to fail rather than pass): the first
  failed the job, still wrote the report, uploaded the artifact, created the
  `nightly-gate` label and opened issue #23; the second commented on #23
  instead of opening a duplicate. Issue closed with an explanation of what it
  was.

The gate's numbers are identical on ubuntu/x86 and macOS/arm64 to three
decimal places, so `configs/nightly.yaml` is not pinned to one machine.

Gate thresholds are the Hough baseline's current numbers with a little slack
(`configs/nightly.yaml` records what was measured and when). They are
deliberately unambitious: raise them as GE-0016 onwards lands, and never lower
one to make a night pass.

One bug this found in itself: naming the `checks` job "lint, types, tests"
renamed its check run, and `main`'s branch protection requires the context
`checks` by string — so every future PR would have sat waiting for a context
nobody reported. No job in `ci.yml` overrides its name now, and
`docs/ci-cd.md` says why, with the command to require the other jobs too if
Steven wants them required.

Left on purpose:

- The three service images still run a placeholder `CMD` that imports the
  package and exits 0, because the packages are still placeholders. GE-0022 and
  GE-0023 replace the `CMD`s; no workflow has to change. MVP.md's "`docker
  compose up` runs the whole thing" stays unclaimed until then — that, plus the
  deploy-target choice, is what is left of GE-0024.
- `DEPLOY_HOOK_URL` is not set, so `cd.yml`'s deploy job is a no-op that says
  so. Adding the secret turns it on with no code change
  (`infra/docker/README.md`).
- `main`'s protection already requires `checks`, one approval and a CODEOWNERS
  review. Requiring `fixture-eval` and the three `images` jobs as well is a
  settings change for Steven; `docs/ci-cd.md` has the one-liner.
- `docs/model-card.md` does not exist, so the release notes say why instead of
  linking it. GE-0025.
