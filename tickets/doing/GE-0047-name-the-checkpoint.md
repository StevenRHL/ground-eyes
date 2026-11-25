---
id: GE-0047
title: Let a run name the checkpoint it writes
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0031]
branch: ge-0047-name-the-checkpoint
---
## Goal
Give `dipnet.model.train` a `--checkpoint-name` and `--checkpoint-dir`
override, so that running two configurations back to back stops overwriting one
checkpoint with the other.

## Acceptance criteria
- [x] `python -m dipnet.model.train --checkpoint-name X.pt` writes `models/X.pt`
      and leaves `configs/train.yaml`'s `checkpoint.name` alone
- [x] `--checkpoint-dir` accepts a path, resolved the same way the config's is,
      so a relative value cannot land wherever the shell happened to be
- [x] Tests for both, beside `TestTrainConfig` in
      `modules/dipnet/tests/test_model.py`
- [x] The `mv`-the-file-aside workaround removed from GE-0034's and GE-0036's
      Notes and replaced with the flag, so the hazard is fixed rather than
      documented
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Opened by the sim-to-real sequencing plan, which runs about a dozen training
runs across GE-0036, GE-0020 and GE-0034 and should not carry this hazard
through all of them.

**What the hazard is.** `configs/train.yaml` fixes `checkpoint.name:
dipnet-synthetic.pt` and `dipnet/model/train.py`'s CLI exposes `--seed`,
`--steps`, `--batch-size`, `--device`, `--val-every`, `--val-batches`,
`--warmup-steps`, `--dice-weight` and `--base-channels` - every knob a
comparison run needs except where its output goes. So any two runs of any two
configurations write the same file. GE-0031 lost the checkpoint behind its own
recorded rows exactly this way, and both GE-0034 and GE-0036 carry a prose
gotcha telling the next person to move the file aside by hand.

**Why it is this small.** `TrainConfig.from_yaml` already applies arbitrary
field overrides (`fields.update(... if value is not None)`), and
`checkpoint_dir` / `checkpoint_name` are already fields. So this is two
`add_argument` calls, two lines in the `from_yaml` call, and the directory
resolution.

**Leave `models/ge0031-synthetic-seed0.pt` alone.** It is the before-picture
for the whole sim-to-real program.

### What was done

Two `add_argument` calls, one keyword on `TrainConfig.from_yaml`, and four
tests. `--checkpoint-name` rides the generic override path that
`from_yaml` already applies; `--checkpoint-dir` is called out beside
`base_channels` because the config's value is resolved against the repository
root and an override that was not would put a relative path wherever the shell
happened to be.

Verified end to end rather than only in unit tests: a 2-step CPU run with
`--checkpoint-name ge0047-smoke.pt --checkpoint-dir $TMPDIR/ge0047` wrote
exactly that file and left all eight checkpoints in `models/` untouched,
`ge0031-synthetic-seed0.pt` included.

GE-0034's `mv`-in-a-loop snippet and GE-0036's "move each run's output aside"
paragraph are now the flag instead. That was the point: both tickets were
carrying a known hazard as prose for the next reader to remember.
