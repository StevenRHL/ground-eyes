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
Run the whole stack locally with one command, and finish the nightly eval now
that there is a model for it to run.

## Acceptance criteria
- [ ] Real `CMD`s in `infra/docker/Dockerfile` for all three targets, replacing
      the `import ge_api; print(...)` placeholders, with their dependencies
- [ ] The compose healthcheck against `/health` uncommented and passing
- [ ] `docker compose -f infra/compose.yaml up` brings up api, worker and
      viewer, and the viewer can drive a run end to end against the api -
      which is what definition-of-done line 8 actually asks for
- [ ] `nightly-eval.yml` pointed at a model run, with `configs/nightly.yaml`
      raised off the numbers that run produces rather than the baseline's
- [ ] CI Docker build check from GE-0004 still builds the real images (it does;
      keep it green)

## Notes / handoff
**The deploy-host criteria are gone, superseded by ADR 0004 and GE-0052.** This
ticket used to carry "deploy (Render, Railway or Fly.io)" and the
`DEPLOY_HOOK_URL` secret, and was the last item in the repository blocked on
Steven's credentials rather than on a recorded decision. The public demo is now
static files on Vercel (GE-0053 exports them, GE-0054 builds the page), which
costs nothing, needs no secret in this repository, and is deployed by Vercel's
own Git integration rather than by `cd.yml`.

Nothing was deleted to achieve that: `cd.yml`'s `DEPLOY_HOOK_URL` path still
works and remains the route for a container host if one is ever wanted. It is
simply no longer this ticket's job to choose one.

So what is left here is **local only**, and none of it needs an account:

- The three placeholder `CMD`s. The packages they stand in for all exist now -
  GE-0022 landed the FastAPI app, GE-0023 the Streamlit viewer - so the comment
  "the CMDs are placeholders because the packages are still placeholders" is
  stale and the commands can be real.
- The commented-out compose healthcheck, which `infra/compose.yaml` says
  GE-0022 would enable.
- `nightly-eval.yml`, which currently runs the Hough baseline. A model run is
  now possible; note that `experiments/nightly_eval.py` deliberately uses the
  baseline because it reads picks off its accumulator without touching the
  fitter, so pointing it at a model couples the gate to `configs/fit.yaml`
  (see GE-0038's gotchas).

`release.yml` was already met by GE-0027 and is dropped from the criteria above
rather than left looking outstanding.
