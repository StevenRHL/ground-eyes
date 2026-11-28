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
- [x] `experiments/reproduce.py` runs every experiment that writes a row or a
      section to `docs/results.md`, in an order a reader can check against the
      document
- [x] A step whose dataset or checkpoint is absent is **skipped with the reason
      and the command that would fix it**, never failed - the same distinction
      `experiments/05_first_real_eval.py` already draws, and the one GE-0056
      insists on for the nightly gate
- [x] The exit code is non-zero only when a step that *could* run did not
      succeed, so the command is usable in anger without a green run meaning
      "nothing ran"
- [x] `--list` prints the plan, its requirements and what is currently
      satisfiable, without running anything; `--only` and `--skip` select steps
- [x] Dataset availability comes from `dipnet.io.registry`, not from a second
      copy of the rule - `modules/dipnet/tests/conftest.py` already has
      `real_data_available` and must end up calling the same helper
- [x] The three rows ADR 0003 decision 6 voids (`07-model-synthetic`,
      `07-fit-and-accuracy`, `06-ensemble-test`) are marked in `--list` as
      describing a superseded generator, so the command cannot be read as
      re-blessing them
- [x] Tests for the planning and skipping logic, which is the part with
      branches; no test runs a real experiment
- [x] `README.md` documents the command under a "Reproducing the results"
      heading
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff

**The command is a plan plus a runner and deliberately nothing else.** Each
step shells out to the script a person would run, so there is no second code
path that could reproduce something subtly different from a hand run. The plan
is a declarative tuple of `Step`s carrying what each needs, which is what makes
`--list` possible without running anything.

**13 steps, and all 13 can run on this machine** - the 16A, 16B-picks and 58-32
datasets are present and `models/dipnet-synthetic.pt` plus the five
`ge0019-ensemble-*.pt` are on disk. On CI none of them can, which is the case
the skip path exists for.

**Spot-checked against a real run, not just unit-tested.** Re-running
`10-type-identifiability` through the command regenerated its section in
`docs/results.md` **byte-for-byte apart from the run date** (`_Run 2026-11-25._`
to `_Run 2026-11-28._`). That artefact was reverted - this ticket is about the
runner, not about re-recording rows - but it is the evidence that the command
reproduces rather than merely re-runs.

**One behaviour worth knowing before a full run.** `record_result` deletes a
section and appends the regenerated one, so re-running an experiment **moves
its section to the end of `docs/results.md`**. A full `reproduce.py` run will
therefore reorder the document into execution order. The content is unchanged
and the summary table is written between its own markers, so nothing is lost -
but a reviewer seeing a 1000-line diff after a full run should know it is
mostly relocation.

**Two numbers in the repository were stale and are corrected here.**
`tickets/README.md` said the generator's type-accuracy ceiling is 0.771 and
that 22.9% of a synthetic type accuracy is the generator, and MVP.md repeated
it (written by GE-0065 from that prose). `docs/results.md` has said **0.884**
and **11.6%** since GE-0036 stopped drawing `bed_boundary` instead of fixing
it - the defect went by subtraction, so the ceiling rose. `07-model-synthetic`'s
0.760 is 86% of the ceiling, not the 99% recorded. GE-0041's paragraph is kept
as the record of what it found, with the correction beside it.

**Reuse rather than a second rule.** `dataset_available` and `dataset_dir` are
new in `dipnet.io.registry`, and `modules/dipnet/tests/conftest.py`'s
`real_data_available` is now a thin alias over the first. The runner and the
test suite therefore skip on exactly the same condition, which is the point:
two copies of "is the data here" would eventually disagree.

**What is deliberately not here.** No `--no-record` pass-through: the command
exists to regenerate `docs/results.md`, and a mode that runs everything while
writing nothing would be a way to believe the numbers were refreshed when they
were not. No parallelism either - two experiments writing `docs/results.md`
through `record_result` at once would interleave.
