---
id: GE-0056
title: Score a model in the nightly gate, and skip it honestly when there is none
module: dipnet
owner: ml-engineer
priority: low
depends_on: [GE-0034]
branch: ge-0056-nightly-model-run
---
## Goal
Let `experiments/nightly_eval.py` score a model run beside the two classical
ones when a checkpoint is present, and report it as skipped - never failed -
when there is not. Split out of GE-0024, whose fourth criterion this was.

## Acceptance criteria
- [ ] `main()` distinguishes **"a threshold names a run that was skipped"**
      (report it, do not check it, carry on) from **"a threshold names a run
      this script cannot produce"** (still a `ValueError`). Nothing else in
      this ticket is safe until that split exists - see the notes
- [ ] `--checkpoint`, defaulting to `models/dipnet-synthetic.pt`, with the
      skip-when-missing behaviour `experiments/05_first_real_eval.py` already
      uses
- [ ] `nightly-model-synthetic` and `nightly-model-fixture` runs, the fixture
      one read at `configs/predict.yaml`'s `real` threshold, not the
      checkpoint's own
- [ ] Floors in `configs/nightly.yaml` measured from a run that is **not void**
      (see below), recorded in the dated block style GE-0029 and GE-0036 used,
      naming the checkpoint, the threshold and the generator fingerprint
- [ ] `nightly-eval.yml` takes a `checkpoint` `workflow_dispatch` input, with a
      comment saying why the scheduled run never has one
- [ ] **`fixture-eval`'s output is byte-identical when no checkpoint is
      present**, which is always, in CI. If that run's summary table changes,
      this ticket has leaked into the merge gate and must be backed out
- [ ] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Why this is not in GE-0024.** That ticket asked for `nightly-eval.yml`
"pointed at a model run, with `configs/nightly.yaml` raised off the numbers
that run produces". Three facts make the literal reading undeliverable, and
MVP.md section 11 says to take the most defensible reading and write it down:

1. **No runner can ever have weights.** ADR 0002 gitignores `models/` and
   `*.pt`. A model-based nightly would fail every night, and there is no
   account-free way to put a checkpoint on a runner.
2. **`fixture-eval` is a required status check.** `experiments/nightly_eval.py`
   uses the Hough baseline deliberately - it reads picks off the accumulator
   without touching the fitter - so pointing it at a model couples the merge
   gate for every future ticket to `configs/fit.yaml` and
   `configs/predict.yaml` (GE-0038's gotchas).
3. **The model numbers are void right now.** `docs/results.md` voids
   `07-model-synthetic`, `07-fit-and-accuracy` and `06-ensemble-test` until
   GE-0034 retrains on the committed generator. Floors raised off a void run
   would have to come straight back down, and `configs/nightly.yaml` is
   emphatic that a floor never comes down to make a night pass. Hence
   `depends_on: [GE-0034]`.

**The landmine, stated once more because it is the whole risk.**
`nightly_eval.py` raises `ValueError` when a threshold block names a run that
is absent (`missing = sorted(set(thresholds) - set(by_name))`). Add model
floors to `configs/nightly.yaml` *before* teaching it what "skipped" means and
**`fixture-eval` turns red on every pull request in the repository**, because
the model run will always be missing in CI.

**What this buys, honestly.** Nearly no automatic regression protection: the
scheduled night and the required contexts keep measuring exactly what they
measure today. What it buys is a one-command local check with floors nobody can
quietly lower, and a gate that is ready the day weights have somewhere to live.

**Also unticketed and noted by `configs/nightly.yaml` itself:** nothing couples
the synthetic floors to the generator they were measured on.
`dipnet.model.train.synth_fingerprint` would make that mechanical. GE-0049
carries it; this ticket should not grow it.
