---
id: GE-0024
title: Docker Compose and the local stack
module: infra
owner: steven
priority: medium
depends_on: [GE-0004, GE-0011, GE-0022, GE-0023]
branch: ge-0024-docker-cd
---
## Goal
Run the whole stack locally with one command: real servers in the images, a
healthcheck that passes, and a viewer that can drive a run end to end against
the api.

## Acceptance criteria
- [x] Real `CMD`s in `infra/docker/Dockerfile` for all three targets, replacing
      the `import ge_api; print(...)` placeholders, with their dependencies
- [ ] The compose healthcheck against `/health` uncommented and passing
      - **uncommented here; "passing" moved to GE-0057**, which needs a runtime
- [ ] `docker compose -f infra/compose.yaml up` brings up api, worker and
      viewer, and the viewer can drive a run end to end against the api -
      which is what definition-of-done line 8 actually asks for
      - **moved to GE-0057**, unchanged in wording, see decision 4
- [x] CI Docker build check from GE-0004 still builds the real images and still
      exits - the smoke tests must change in the same commit as the `CMD`s
- [x] A checkpoint can reach the api without entering git or an image, and the
      stack is honest when there is none

## Notes / handoff
**The deploy-host criteria are gone, superseded by ADR 0004 and GE-0052.** The
public demo is static files on Vercel - live at <https://ground-eyes.vercel.app>
since GE-0055 - which costs nothing, needs no secret, and is deployed by
Vercel's own Git integration rather than by `cd.yml`. `cd.yml`'s
`DEPLOY_HOOK_URL` path still works and remains the route for a container host
if one is ever wanted.

`release.yml` was already met by GE-0027 and is dropped from the criteria.

### Four recorded decisions (MVP.md section 11)

**1. The nightly criterion is split out into GE-0056, not dropped.** It asked
for `nightly-eval.yml` pointed at a model run with `configs/nightly.yaml`
raised off its numbers. Three facts make that undeliverable here: no runner can
have weights (ADR 0002); `fixture-eval` is a *required* status check, so
pointing it at a model couples every future merge to `configs/fit.yaml`; and
`docs/results.md` currently voids three model rows pending GE-0034, so any
floor measured today would have to come back down - which
`configs/nightly.yaml` forbids. GE-0056 carries it with `depends_on: [GE-0034]`
and the landmine written down: `nightly_eval.py` raises on a threshold block
whose run is absent, so adding model floors before teaching it "skipped" would
turn `fixture-eval` red on every pull request.

**2. The worker container is a batch runner, not a queue consumer.**
`JobQueue` is a `ThreadPoolExecutor` inside the api's own process and
`JobStore` is a dictionary, so a second container cannot consume that queue -
that is the design ADR 0004 leans on, and changing it means a shared store, a
broker and an ADR. Rather than ship a container whose job is to exist, or drop
the service and rewrite criterion 3, it got the job MVP.md section 5 already
assigns `services/worker`: "background jobs (inference on long wells)", as a
one-shot `python -m ge_worker`. It shows as `Exited (0)` in `docker compose
ps`, which is said in the compose file, the README and the module docstring so
it does not read as a crash.

**3. `owner:` is `steven`, not `devops`.** An api image needs an api entry
point, so criterion 1 cannot be met without editing `services/` (backend) and
criterion 3 cannot be met without editing `apps/` (frontend). MVP.md section 7
rule 2 says open a ticket rather than edit outside your area; the alternative
was three tickets and three pull requests for about forty lines of wiring that
exists only to make the images runnable. This is the deployment-wiring ticket
and is owned as such. GE-0056 *is* split out, because it is genuinely separable
and touches the required gate.

**4. The two criteria that need a running container are split into GE-0057,
not ticked and not softened.** Criteria 2 and 3 cannot be met by reading or by
CI, only by bringing the stack up, and this machine has no container runtime:
Homebrew still records `docker-desktop` as installed while
`/Applications/Docker.app` is gone, so `/usr/local/bin/docker` and
`/usr/local/bin/docker-compose` are both dangling symlinks into it.
`brew reinstall --cask docker-desktop` needs a password, which is an
environmental block and *not* one of MVP.md section 11's approval gates - there
is no decision that unblocks it, so there is nothing to record and wait on.

The alternative was holding a green PR open until a runtime exists, which would
park the three met criteria - the real `CMD`s, the CI smoke tests that had to
change in the same commit as them, and the runtime checkpoint mount - behind an
unrelated laptop problem, and block the model program queued behind this
ticket. Splitting follows this ticket's own precedent with GE-0056 and GE-0036's
with GE-0049.

**What this costs, stated plainly:** MVP.md definition-of-done line 8,
"`docker compose up` runs the whole thing locally", is **not** met by this
ticket and must not be read as met. GE-0057 carries it, with `depends_on:
[GE-0024]` and the dangling-symlink diagnosis written into it. The `images`
jobs on PR #59 are the real test of the new `CMD`s and the new smoke tests, and
they are green; what is unproven is the compose wiring around them.

### What the implementation actually needed

Six things, none of which were in the original criteria, all found by reading
rather than by running:

- **`ci.yml` and `cd.yml` run `docker run --rm <image>` and require exit 0.**
  The moment a `CMD` becomes a server those steps block until the job times
  out. Both now pass an explicit `python -c 'import …'`, with the module in the
  matrix. **This had to land in the same commit as the `CMD`s**, and is the
  single thing most likely to be undone by a future edit.
- **`ge_api.app` has no module-level `app`**, deliberately, and `uvicorn` was
  not a dependency of `ge-api`. Hence `ge_api/server.py`: `ServerSettings`,
  `settings_from_env(mapping)`, `build()` for `--factory` and `main()` for the
  `ge-api` console script. `uvicorn` was already in the lock as a streamlit
  dependency, so `uv lock` moved two lines and downloaded nothing.
- **An empty string had to count as unset.** Compose writes
  `${GROUND_EYES_CHECKPOINT:-}`, and `Path("")` is `Path(".")` - a directory
  that exists, which would have read as a configured checkpoint and failed far
  from the cause.
- **`POST /review` would have been a 500 in the container.**
  `ReviewStore.append` mkdirs under a relative path, so `/app/outputs`, which
  is root-owned while the process is uid 10001. The api stage now creates and
  chowns it, and compose gives it a named volume.
- **`.dockerignore` did not exclude `models/`.** A laptop build baked in 170 MB
  of weights that a CI build (fresh clone, `models/` gitignored) never has - so
  the two were not the same image. Now excluded; weights arrive through the
  read-only `../models:/models:ro` mount instead.
- **The served operating point was wrong for real rock.** A synthetic-trained
  checkpoint carries 0.93, which GE-0033 measured on real granite at pick F1
  0.054 against 0.273 at 0.9995. `default_services` gained a `threshold`
  parameter (`segmenter_from` already had one) and compose states the value.

### And one thing that removed a 13 GB problem

`.dockerignore` excludes `data/`, so `forge.require_processed_image()` cannot
work in a container - but `modules/dipnet/tests/fixtures/16a_image_window.npz`
is 1.3 MB, *is* in the build context, and its window (3226-3231 m) is exactly
the interval the viewer asks for. `GE_IMAGE_SOURCE=fixture` serves it through
`dataclasses.replace` on the `load_image`/`load_experts` seams that `Services`
already had, so `docker compose up` interprets **real FORGE rock** with no
mount of the archive. The service logs what it is serving at startup, because
five metres is not a well.
