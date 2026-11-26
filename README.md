# Ground Eyes

[![ci](https://github.com/StevenRHL/ground-eyes/actions/workflows/ci.yml/badge.svg)](https://github.com/StevenRHL/ground-eyes/actions/workflows/ci.yml)
[![nightly-eval](https://github.com/StevenRHL/ground-eyes/actions/workflows/nightly-eval.yml/badge.svg)](https://github.com/StevenRHL/ground-eyes/actions/workflows/nightly-eval.yml)

From borehole image pixels to a field decision, carrying uncertainty the whole way.

**Live demo: <https://ground-eyes.vercel.app>** - the fitted sinusoids, tadpole plot,
stereonet and rose over real FORGE rock, with the measured numbers beside them.
It replays runs recorded on a laptop and committed to this repository; live
interpretation of an uploaded log is the local stack (ADR 0004).

The MVP is **DipNet**: fracture and bedding picks on public SLB FMI data from the US DOE Utah FORGE wells.
Note: the FORGE wells are in crystalline granite (a geothermal site), not a sedimentary oil reservoir.

Status: repository skeleton (GE-0001). See `MVP.md` for scope and plan.

## Setup

```bash
uv sync
uv run pytest
```

## Checks

The same commands CI runs, in the same order:

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
uv run python tickets/validate_tickets.py
uv run python experiments/nightly_eval.py     # the fixture scoring gate
```

## CI/CD

| Trigger | Workflow | Does |
|---|---|---|
| push, pull request | `ci.yml` | lint, types, tests, ticket check, the fixture scoring gate, and the three image builds |
| merge to `main` | `cd.yml` | the gate again, then publish images to GHCR for the local stack. The public demo is served separately by Vercel from `apps/web/`, with no secret and no deploy step (ADR 0004) |
| 03:00 Sydney | `nightly-eval.yml` | score the committed fixtures against `configs/nightly.yaml`; fail and raise an issue on a regression |
| tag `v*` | `release.yml` | tag-vs-version check, wheels, versioned images, changelog, GitHub release |

Images build from `infra/docker/Dockerfile`; `docker compose -f infra/compose.yaml up --build`
runs the stack locally. Full detail, including what still needs a person, is in
[`docs/ci-cd.md`](docs/ci-cd.md).
