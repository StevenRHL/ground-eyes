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
Deploy target choice is Steven's.
