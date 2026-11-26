# Ground Eyes

**Read `MVP.md` first.** It is the source of truth for scope, structure, agent ownership and guardrails.
Work from tickets in `tickets/` (backlog -> doing -> review -> done).
Merging to `main` is gated by CI and by nothing else: the `/work-ticket`
loop merges its own PR with `gh pr merge --squash` once the required `checks`
and `fixture-eval` runs are green, and never before. Work outside that loop
merges the same way, on the same green run. `--admin` is **not** used - it
bypassed those contexts too, and GE-0050 removed the review requirement that
used to make it necessary.

**No rule in this repository requires Steven's approval, confirmation or
answer.** Where a gate used to stand there is now a decision to record in the
ticket's Notes / handoff - see MVP.md section 11.

## Key commands (uv workspace, Python 3.11)

```bash
uv sync                      # create .venv and install all workspace packages + dev tools
uv run pytest                # run all tests
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

## Layout
- `libs/contract` (`ge_contract`): the only interface between modules
- `modules/dipnet` (`dipnet`): MVP module
- `modules/{logs,seismic,floodpilot}`: placeholders, out of scope
- `services/{api,worker}`, `apps/viewer`: product layer

## Git authorship (strict)
- Steven is the only author and contributor. Commits use his git identity only.
- **Never** add `Co-Authored-By`, "Generated with Claude Code", or any Claude/AI attribution to commit messages, PR titles, PR bodies or code comments.
