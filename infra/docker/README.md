# Images

One `Dockerfile`, one target per deployable: `api`, `worker`, `viewer`. Each
target installs only its own workspace package (`uv sync --package …`), so the
viewer does not carry torch and the worker does not carry streamlit. The **api
does** carry torch - it reaches it through `ge-worker` → `dipnet`, which is also
why ADR 0004 rules out a serverless host for it.

```bash
# one image
docker build -f infra/docker/Dockerfile --target api -t ge-api:dev .

# the stack
docker compose -f infra/compose.yaml up --build
```

The build context is the repository root, because uv installs the member
packages out of the workspace. `.dockerignore` keeps `data/`, `models/`,
`.venv`, notebooks and the caches out of it.

## What each image runs

| Image | `CMD` | Port |
|---|---|---|
| `api` | `ge-api` — the console script for `ge_api.server:main`, which is uvicorn around `create_app` | 8000 |
| `worker` | `python -m ge_worker` — **one** batch interpretation, then exit | — |
| `viewer` | `streamlit run apps/viewer/src/ge_viewer/app.py` | 8501 |

Each drops to the non-root `ground` user (uid 10001) first, and the api stage
creates `/app/outputs` owned by that user: `ge_worker.reviews` writes to a path
relative to the working directory, so without it the first `POST /review` is a
`PermissionError`.

**`docker run <image>` with no arguments now starts a server rather than
exiting.** The smoke tests in `ci.yml` and `cd.yml` therefore pass an explicit
`python -c 'import …'` command. There is no `ENTRYPOINT`, so a trailing command
replaces the `CMD` cleanly:

```bash
docker run --rm ground-eyes/api:dev python -c 'import ge_api.server; print("ok")'
```

## Configuring the stack

Everything is environment, because that is what a compose service can set.

| Variable | Read by | Means |
|---|---|---|
| `GROUND_EYES_CHECKPOINT` | api, worker | weights to serve. Unset → the service starts, `/health` says `model_available: false`, and every run fails with a reason |
| `GE_ON_FEATURE_THRESHOLD` | api, worker | the operating point. Unset → whatever the checkpoint recorded |
| `GE_IMAGE_SOURCE` | api, worker | `fixture` (the committed 5 m of real 16A, in the image) or `forge` (the archive, which is not) |
| `GE_REVIEW_PATH` | api | where reviews are appended |
| `GE_API_URL` | viewer | the sidebar's default API address |
| `GE_API_HOST`, `GE_API_PORT`, `GE_LOG_LEVEL` | api | bind address, port, verbosity |
| `GE_WORKER_WELL`, `GE_WORKER_MD_START_M`, `GE_WORKER_MD_STOP_M`, `GE_WORKER_OUT` | worker | which interval to batch, and where to write it |

Two of those deserve more than a table row.

**The threshold is stated, not inherited.** A synthetic-trained checkpoint
carries the value swept against synthetic strips - 0.93 for
`dipnet-synthetic.pt`. GE-0033 measured that value on real granite at pick F1
**0.054**, against **0.273** at the 0.9995 `configs/predict.yaml` records for
real FMI. The service cannot know which domain an image came from, so
`infra/compose.yaml` says, and a deployment reading real rock that leaves this
unset is reading it at an operating point this repository has already measured
as wrong.

**The image source exists because `data/` is not in the image.**
`.dockerignore` excludes it and ADR 0002 keeps it out of git, so
`dipnet.io.forge.require_processed_image()` cannot work in a container.
`GE_IMAGE_SOURCE=fixture` serves the GE-0011 window instead: 1.3 MB, real FORGE
pixels through the real reader's output type, five metres of 16A and no more.
The service logs that at startup rather than letting a reviewer assume the
whole well is in there. `POST /interpret/upload` is the other route — it takes
a DLIS the caller supplies.

## Weights never enter an image

`.dockerignore` excludes `models/` as well as `data/`, so a build on a laptop
and a build on a runner produce the same image. Weights arrive at runtime, from
the read-only mount in `infra/compose.yaml`:

```yaml
volumes:
  - ../models:/models:ro
```

With no `models/` directory, Docker creates an empty one and the stack lands on
the no-checkpoint path above — which is exactly what a fresh clone gets, and
what CI's `images` job exercises, since no runner has weights either.

## The worker container exits, and that is the job

`docker compose ps` shows `worker  Exited (0)`. It is **not** a queue consumer
and cannot be one: `ge_worker.jobs.JobQueue` is a `ThreadPoolExecutor` inside
the api's own process and `JobStore` is a dictionary, so a second container can
see neither. An out-of-process queue means a shared store — a broker, a
rewrite of `ge_worker.jobs`, and an ADR — and is not this ticket.

What it does instead is the thing the in-process queue is bad at: a batch run
that must not hold an HTTP worker and several gigabytes for its duration. With
no interval configured it says so and exits 0.

```bash
GE_WORKER_MD_START_M=3226.5 GE_WORKER_MD_STOP_M=3230.5 \
  docker compose -f infra/compose.yaml run --rm worker
```

## Published images

`cd.yml` pushes on every merge to `main`, `release.yml` on every `v*` tag:

```bash
# private packages: log in first with a token that has read:packages
echo "$GITHUB_TOKEN" | docker login ghcr.io -u StevenRHL --password-stdin
docker pull ghcr.io/stevenrhl/ground-eyes/api:latest
```

| Tag | Set by |
|---|---|
| `latest`, `main`, `sha-<sha>` | `cd.yml`, on merge to `main` |
| `v0.1.0`, `0.1.0`, `latest` | `release.yml`, on a release tag |
| `v0.1.0-rc.1` only | `release.yml`, on a prerelease tag: neither `0.1.0` nor `latest` moves |

## These images are for the local stack

They are what `infra/compose.yaml` **builds** (locally, from this Dockerfile -
it does not pull them), and what CI builds and smoke-tests on every pull
request. They are **not** how the public demo is served.

The public demo is static files — `apps/web/`, generated on the laptop by
`experiments/export_web_demo.py` and served by Vercel for free, deployed by
Vercel's own Git integration rather than by `cd.yml`. **ADR 0004** records why
the stack is not hosted as containers: the viewer is Streamlit and needs a
process that stays alive, `ge_worker.jobs.JobStore` is in memory, and `torch` is
about 596 MB against a serverless bundle cap near 250 MB. None of that is a
configuration problem.

The public demo is live at <https://ground-eyes.vercel.app> (GE-0055). There is
no hosting account, no credential and no secret anywhere in this repository, and
`docker compose up` remains the way to run the real thing — which is what
definition-of-done line 8 asks for, and what GE-0024 delivers.

## Turning a container deploy on, if one is ever wanted

Kept deliberately: `cd.yml`'s deploy job still works and is a no-op that
explains itself until a single secret exists. Removing a working capability to
express a preference is a worse trade than this paragraph.

1. Create the service on whichever host (Render, Railway, Fly) and get its
   deploy webhook — on Render this is **Settings → Deploy Hook**.
2. Add it as the repository secret `DEPLOY_HOOK_URL`
   (**Settings → Secrets and variables → Actions → New repository secret**).
3. The next merge to `main` POSTs to it after the images are pushed, retries
   three times, and fails the job on a non-2xx response.

Nothing else changes. If the chosen host needs a CLI rather than a webhook
(Fly's `flyctl deploy`), replace the single `curl` step — the job already runs
after the images exist and is gated on the same secret.

Note that this route needs a decision ADR 0004 did not make: model weights are
gitignored (ADR 0002) and now dockerignored too, so a hosted API would serve
`model_available: false` until there is somewhere for a checkpoint to live. The
read-only mount that solves it locally has no equivalent on a host that only
takes an image.
