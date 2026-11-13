---
id: GE-0004
title: Add CI workflow and pre-commit hooks
module: infra
owner: devops
priority: high
depends_on: [GE-0003]
branch: ge-0004-ci-precommit
---
## Goal
CI runs lint, type check, tests and the ticket check on every push and PR, green from day one.

## Acceptance criteria
- [x] `.github/workflows/ci.yml` runs on push and PR: `uv sync`, `ruff check`, `ruff format --check`, `mypy`, `pytest`, ticket validator
- [x] Docker build check step (can be a no-op placeholder until GE-0024 adds Dockerfiles, documented as such)
- [x] `.pre-commit-config.yaml` runs ruff, ruff-format and the ticket validator locally
- [x] `.github/PULL_REQUEST_TEMPLATE.md` (ticket ID, acceptance checklist, test evidence) and `.github/CODEOWNERS` (Steven)
- [x] CI is green on the branch

## Notes / handoff
- `ci.yml` runs on every push and PR: `uv sync --locked`, ruff check, ruff format --check, mypy, pytest, ticket validator, then a documented Docker placeholder step that fails loudly if Dockerfiles appear before GE-0024 wires them in.
- Actions pinned: `actions/checkout@v4`, `astral-sh/setup-uv@v5` with uv `0.13.8` (matches local) and cache enabled.
- Pre-commit uses local hooks through `uv run` so hook versions always match `uv.lock` — no separate pinned hook repos to drift. `ruff check --fix` and `ruff format` mutate files on commit; the validator runs when `tickets/` changes.
- All commands verified locally: `uv sync --locked`, `pre-commit run --all-files`, ruff, mypy strict, pytest (24), validator all pass.
- "Tests on changed modules only" starts as all tests (fast while packages are empty); optimise later.
- **CI verified green on GitHub**: `ci` passes on `ge-0004-ci-precommit`, `ge-0005-contract` and `ge-0006-adrs`, on both `push` and `pull_request`, in ~15-20s. PRs #1-#4 show no checks because neither their head nor base carries `ci.yml` yet; they pick it up once it reaches `main`.
- Getting there needed a fight: Actions had never been activated on this repo, so the pushes that introduced `ci.yml` produced no runs *and* no check suites. A throwaway minimal workflow on a branch off `main` activated it; `ci.yml` then passed unmodified, first try. Activation is not retroactive. Full diagnosis, the ruled-out table and the reusable lessons are in `docs/ci-troubleshooting.md`.
- Left for Steven: branch protection on `main` (CI required + one approval) in GitHub settings, and enable `pre-commit install` locally.
