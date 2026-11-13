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
- [x] `uv sync && uv run pytest` passes (5 passed; ruff and mypy strict also clean)

## Notes / handoff
- Done: each package has a uniquely named import smoke test (`test_<pkg>_import.py`; unique names are needed for mypy) so CI (GE-0004) can be green from day one.
- Verified with uv 0.13.8: `uv sync`, pytest (5 passed), `ruff check`, `ruff format --check`, `mypy` (strict) all clean. `uv.lock` is committed.
- Decisions: chose uv over conda; added a `ge_` prefix to generic package names (`ge_contract`, `ge_api`, ...) so they don't clash with PyPI packages; `dipnet` keeps its own name.
- `pyproject.toml` declares no runtime dependencies yet; each later ticket adds its own (e.g. `pydantic` in GE-0005, `dlisio` in GE-0008).
- Next: GE-0002 (agent files), GE-0003 (ticket system + frontmatter validator).
