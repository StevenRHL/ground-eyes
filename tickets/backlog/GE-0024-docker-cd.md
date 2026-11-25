---
id: GE-0024
title: Docker Compose, CD and nightly eval workflows
module: infra
owner: devops
priority: medium
depends_on: [GE-0004, GE-0011, GE-0022, GE-0023]
branch: ge-0024-docker-cd
---
## Goal
Run the whole stack locally with one command and automate deploys, nightly evals and releases.

## Acceptance criteria
- [ ] Dockerfiles in `infra/docker/` for api, worker, viewer; `infra/compose.yaml`; `docker compose up` runs everything
- [ ] `cd.yml`: on merge to `main`, build and push images to GHCR and deploy (Render, Railway or Fly.io)
- [ ] `nightly-eval.yml`: small DipNet eval on a FORGE sample; fails if scores drop past a threshold
- [ ] `release.yml`: on tag `v*`, changelog, versioned images, model card
- [ ] CI Docker build check from GE-0004 now builds the real images

## Notes / handoff
No deploy target is chosen yet. Standing one up needs a hosting account and its
credentials, which exist outside this repository - a missing capability rather
than a pending approval (GE-0046).

GE-0027 took everything here that did not depend on GE-0022 and GE-0023: the
Dockerfile and its three targets, `infra/compose.yaml`, `cd.yml`,
`nightly-eval.yml`, `release.yml`, and the real image build in CI. All four
criteria above are met *except* the parts that need the services to exist.

What is left for this ticket:

- Replace the placeholder `CMD`s in `infra/docker/Dockerfile` with the real
  server and viewer commands, add their dependencies, uncomment the compose
  healthcheck, and only then claim "`docker compose up` runs everything".
- Pick a deploy host and add the `DEPLOY_HOOK_URL` secret (or swap the single
  `curl` step in `cd.yml` for that host's CLI).
- Point `nightly-eval.yml` at a model run once there is a model to run, and
  raise `configs/nightly.yaml` off the baseline's numbers.
