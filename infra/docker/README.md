# Images

One `Dockerfile`, one target per deployable: `api`, `worker`, `viewer`. Each
target installs only its own workspace package (`uv sync --package …`), so the
api image does not carry dipnet's numpy and matplotlib stack.

```bash
# one image
docker build -f infra/docker/Dockerfile --target api -t ge-api:dev .

# the stack
docker compose -f infra/compose.yaml up --build
```

The build context is the repository root, because uv installs the member
packages out of the workspace. `.dockerignore` keeps `data/`, `.venv`,
notebooks and the caches out of it.

## State of the placeholders

`services/api`, `services/worker` and `apps/viewer` are still empty packages
(MVP.md section 10: the FastAPI service is GE-0022, the viewer GE-0023). Each
image's `CMD` therefore imports its package, prints a line and exits 0 — which
is a genuine check that the image is installed correctly, and is what CI's
smoke test and `docker compose up` run today. Every image drops to the
non-root `ground` user before its `CMD`.

When those tickets land, replace the `CMD` with the real one
(`uvicorn ge_api.app:app --host 0.0.0.0 --port 8000`,
`streamlit run …`), add the dependency to the member's `pyproject.toml`, and
uncomment the healthcheck in `infra/compose.yaml`. Nothing in the workflows has
to change. MVP.md's "`docker compose up` runs the whole thing" is GE-0024 and
is not claimed yet.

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

They are what `infra/compose.yaml` pulls, and what CI builds and smoke-tests on
every pull request. They are **not** how the public demo is served.

The public demo is static files — `apps/web/`, generated on the laptop by
`experiments/export_web_demo.py` and served by Vercel for free, deployed by
Vercel's own Git integration rather than by `cd.yml`. **ADR 0004** records why
the stack is not hosted as containers: the viewer is Streamlit and needs a
process that stays alive, `ge_worker.jobs.JobStore` is in memory, and `torch` is
about 596 MB against a serverless bundle cap near 250 MB. None of that is a
configuration problem.

So there is no hosting account, no credential and no secret anywhere in this
repository, and `docker compose up` remains the way to run the real thing —
which is what definition-of-done line 8 asks for.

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
gitignored (ADR 0002), so a hosted API would serve `model_available: false`
until there is somewhere for a checkpoint to live.
