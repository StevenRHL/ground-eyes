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
- [ ] `.github/workflows/ci.yml` runs on push and PR: `uv sync`, `ruff check`, `ruff format --check`, `mypy`, `pytest`, ticket validator
- [ ] Docker build check step (can be a no-op placeholder until GE-0024 adds Dockerfiles, documented as such)
- [ ] `.pre-commit-config.yaml` runs ruff, ruff-format and the ticket validator locally
- [ ] `.github/PULL_REQUEST_TEMPLATE.md` (ticket ID, acceptance checklist, test evidence) and `.github/CODEOWNERS` (Steven)
- [ ] CI is green on the branch

## Notes / handoff
Pin action versions. "Tests on changed modules only" can start as all tests; optimise later. Branch protection on `main` is set by Steven in GitHub settings.
