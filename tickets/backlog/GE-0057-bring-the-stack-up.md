---
id: GE-0057
title: Bring the compose stack up and prove the healthcheck passes
module: infra
owner: steven
priority: medium
depends_on: [GE-0024]
branch: ge-0057-bring-the-stack-up
---
## Goal
Actually run `docker compose up` against the images GE-0024 built, and prove the
`/health` healthcheck passes and the viewer can drive a run end to end. Split
out of GE-0024, whose second and third criteria these were.

## Acceptance criteria
- [ ] The compose healthcheck against `/health` uncommented and passing
- [ ] `docker compose -f infra/compose.yaml up` brings up api, worker and
      viewer, and the viewer can drive a run end to end against the api -
      which is what definition-of-done line 8 actually asks for
- [ ] The worker shows `Exited (0)` and that is stated where a reader will meet
      it, not explained after the fact (GE-0024 decision 2: it is a one-shot
      batch runner, not a queue consumer)
- [ ] `GROUND_EYES_CHECKPOINT` unset brings the stack up with the api honest
      about having no model, rather than failing
- [ ] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Carried out of GE-0024, not dropped.** Those two criteria were the only ones
of its five that cannot be met by reading or by CI, because they need a
container runtime to be running. The other three are met and ticked there: the
real `CMD`s, the CI/CD smoke tests that had to change in the same commit, and a
checkpoint reaching the api through a read-only mount without entering git or
an image.

**Why GE-0024 could not meet them.** This machine has no container runtime.
Homebrew still records `docker-desktop` as installed, but `/Applications/Docker.app`
is gone, so both `/usr/local/bin/docker` and `/usr/local/bin/docker-compose`
are dangling symlinks into it:

```
/usr/local/bin/docker -> /Applications/Docker.app/Contents/Resources/bin/docker
```

`brew reinstall --cask docker-desktop` installs into `/Applications` and needs a
password, which is an environmental block rather than one of MVP.md section 11's
approval gates - there is no decision to record that would unblock it. So step
one here is a working runtime; nothing else in the ticket can start until it
resolves. OrbStack or Colima with the Docker CLI would serve equally and neither
needs Docker Desktop.

**What is already known to work out of container**, from GE-0024, so this ticket
is confirming the compose wiring and not the services:

- `ge-api` serving `/health` with `model_available: true` and
  `on_feature_threshold: 0.9995`
- interpret 3226.5-3230.5 m returning 8 contract records; `/experts` 31;
  `/image` 200; `/review` stored
- `python -m ge_worker` emitting the same 8 records as contract JSON Lines, and
  exiting 0 with a logged reason when given no interval
- the Streamlit viewer, prefilled from `GE_API_URL`, queueing its own run and
  drawing strip, tadpole, stereonet and rose over 14 picks

**Four things in the compose file that are the likely first failures**, all
reasoned about but none observed running:

1. `../models:/models:ro` - Docker creates an *empty directory* here when
   `models/` does not exist, which must land on the no-checkpoint path rather
   than read as a configured checkpoint. `Path("")` is `Path(".")`, which is why
   an empty string already has to count as unset.
2. `/app/outputs` is owned by uid 10001 in the image, so the `outputs:` named
   volume is deliberate - a bind mount would inherit host ownership and break on
   Linux.
3. The healthcheck uses `urlopen` against `127.0.0.1`, not `localhost`:
   `python:3.11-slim` carries neither curl nor wget, and `localhost` can resolve
   to `::1` first while uvicorn listens on IPv4.
4. `GE_IMAGE_SOURCE=fixture` is what makes the stack work with `data/`
   dockerignored - it serves `16a_image_window.npz` (1.3 MB, in the build
   context), whose 3226-3231 m window is exactly what the viewer asks for.

**Do not reach for `--admin` if the merge is refused**, and do not loosen the CI
smoke tests: `ci.yml` and `cd.yml` run `docker run --rm <image> python -c
'import …'` precisely because the `CMD`s are now servers and a bare `docker run`
would block until the job timed out. That pairing is the single thing in
GE-0024 most likely to be undone by a future edit.
