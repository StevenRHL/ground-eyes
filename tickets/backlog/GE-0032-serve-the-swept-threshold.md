---
id: GE-0032
title: Serve the on-feature threshold the checkpoint was measured at
module: api
owner: backend
priority: high
depends_on: [GE-0031]
branch: ge-0032-serve-swept-threshold
---
## Goal
Make the worker and API read a checkpoint at the threshold stored inside it
instead of at a hard-coded half, so the served model is the one that was
evaluated.

## Acceptance criteria
- [ ] `ge_worker.interpret.segmenter_from` takes `threshold: float | None = None`
      meaning "whatever the checkpoint recorded", via
      `dipnet.model.train.load_checkpoint`
- [ ] An explicit threshold still overrides it, and is still range-checked
- [ ] A checkpoint carrying no threshold still loads, at 0.5, with a logged
      warning that says the model is being read untuned
- [ ] `/health` (or the run record) reports which threshold served the run, so
      a client can tell two runs apart
- [ ] Worker and API tests cover both the stored and the fallback path

## Notes / handoff
Opened by GE-0031, which found the threshold is worth more than any other
single change measured so far: on identical weights, held-out pixel F1 went
from **0.370 at a threshold of 0.5 to 0.702 at 0.93**, precision 0.242 to
0.835. The on-feature head is trained with the rare class weighted up by about
thirty, so its sigmoid is not a calibrated probability and a half is nowhere
near its break-even point.

GE-0031 writes the swept value into the checkpoint and teaches
`dipnet.model.ensemble` to read it per member, but deliberately did not touch
`services/` - that is the backend agent's area under MVP.md section 7. So
**right now the served path is the untuned one**: `segmenter_from` defaults to
`DEFAULT_ON_FEATURE_THRESHOLD` (0.5) and will serve a mask several times too
fat from a checkpoint that knows better. That is the whole of this ticket.

`services/worker/tests/test_worker.py` was edited by GE-0031 only to add the
new required `TrainConfig` fields, which is a constructor change and not a
change to the service. `test_worker.py:266` asserts the default is 0.5 and is
the test this ticket should rewrite.
