---
id: GE-0001
title: Create repo skeleton and workspace packages
module: infra
owner: steven
priority: high
depends_on: []
branch: ge-0001-repo-skeleton
---
## Goal
Lay down the monorepo structure from MVP.md section 5 so every later ticket has a home: folders, uv workspace, empty packages, CLAUDE.md pointer and .gitignore.

## Acceptance criteria
- [x] Folder tree matches MVP.md section 5 (empty folders kept with `.gitkeep`)
- [x] Root `pyproject.toml` is a uv workspace (Python 3.11) with ruff, mypy and pytest config
- [x] Workspace packages with src layout and `__init__.py`: `ge_contract`, `dipnet` (+ `io`, `synth`, `baseline`, `model`, `fit`, `eval`, `geometry.py` stub), `ge_api`, `ge_worker`, `ge_viewer`
- [x] `logs`, `seismic`, `floodpilot` are README-only placeholders (out of MVP scope)
- [x] `CLAUDE.md` points to MVP.md and lists key commands
- [x] `.gitignore` covers data, model weights, `.venv`, experiment outputs and secrets
- [ ] `uv sync && uv run pytest` passes (needs uv installed: `brew install uv`)

## Notes / handoff
- Done: all packages import on Python 3.11 and all TOML files parse. Each package has a one-line import smoke test so CI (GE-0004) can be green from day one.
- Not yet verified: `uv sync` and pytest, because neither uv nor pytest was installed on the machine.
- Decisions: chose uv over conda; added a `ge_` prefix to generic package names (`ge_contract`, `ge_api`, ...) so they don't clash with PyPI packages; `dipnet` keeps its own name.
- `pyproject.toml` declares no runtime dependencies yet; each later ticket adds its own (e.g. `pydantic` in GE-0005, `dlisio` in GE-0008).
- Next: GE-0002 (agent files), GE-0003 (ticket system + frontmatter validator).
