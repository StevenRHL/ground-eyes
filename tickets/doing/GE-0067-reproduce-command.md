---
id: GE-0067
title: One command reproduces every reported number
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0066]
branch: ge-0067-reproduce-command
---
## Goal
Close definition-of-done line 9. There are 17 scripts in `experiments/` and
nothing that runs them, so "one command reproduces every reported number" is
the one open box that is pure engineering rather than a measurement. Split out
of GE-0025, whose third criterion this is.

## Acceptance criteria
- [ ] `experiments/reproduce.py` runs every experiment that writes a row or a
      section to `docs/results.md`, in an order a reader can check against the
      document
- [ ] A step whose dataset or checkpoint is absent is **skipped with the reason
      and the command that would fix it**, never failed - the same distinction
      `experiments/05_first_real_eval.py` already draws, and the one GE-0056
      insists on for the nightly gate
- [ ] The exit code is non-zero only when a step that *could* run did not
      succeed, so the command is usable in anger without a green run meaning
      "nothing ran"
- [ ] `--list` prints the plan, its requirements and what is currently
      satisfiable, without running anything; `--only` and `--skip` select steps
- [ ] Dataset availability comes from `dipnet.io.registry`, not from a second
      copy of the rule - `modules/dipnet/tests/conftest.py` already has
      `real_data_available` and must end up calling the same helper
- [ ] The three rows ADR 0003 decision 6 voids (`07-model-synthetic`,
      `07-fit-and-accuracy`, `06-ensemble-test`) are marked in `--list` as
      describing a superseded generator, so the command cannot be read as
      re-blessing them
- [ ] Tests for the planning and skipping logic, which is the part with
      branches; no test runs a real experiment
- [ ] `README.md` documents the command under a "Reproducing the results"
      heading
- [ ] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
To be filled in before the PR.
