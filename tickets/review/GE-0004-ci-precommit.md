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
- [ ] CI is green on the branch (verify on GitHub after push; all CI commands pass locally)

## Notes / handoff
- `ci.yml` runs on every push and PR: `uv sync --locked`, ruff check, ruff format --check, mypy, pytest, ticket validator, then a documented Docker placeholder step that fails loudly if Dockerfiles appear before GE-0024 wires them in.
- Actions pinned: `actions/checkout@v4`, `astral-sh/setup-uv@v5` with uv `0.13.8` (matches local) and cache enabled.
- Pre-commit uses local hooks through `uv run` so hook versions always match `uv.lock` — no separate pinned hook repos to drift. `ruff check --fix` and `ruff format` mutate files on commit; the validator runs when `tickets/` changes.
- All commands verified locally: `uv sync --locked`, `pre-commit run --all-files`, ruff, mypy strict, pytest (24), validator all pass.
- "Tests on changed modules only" starts as all tests (fast while packages are empty); optimise later.
- Left for Steven: branch protection on `main` (CI required + one approval) in GitHub settings, and enable `pre-commit install` locally.
