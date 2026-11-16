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

## Turning the deploy on

`cd.yml`'s deploy job is a no-op that explains itself until a single secret
exists:

1. Create the service on whichever host (Render, Railway, Fly) and get its
   deploy webhook — on Render this is **Settings → Deploy Hook**.
2. Add it as the repository secret `DEPLOY_HOOK_URL`
   (**Settings → Secrets and variables → Actions → New repository secret**).
3. The next merge to `main` POSTs to it after the images are pushed, retries
   three times, and fails the job on a non-2xx response.

Nothing else changes. If the chosen host needs a CLI rather than a webhook
(Fly's `flyctl deploy`), replace the single `curl` step — the job already runs
after the images exist and is gated on the same secret.
