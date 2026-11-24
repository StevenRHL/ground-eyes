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
- [x] `ge_worker.interpret.segmenter_from` takes `threshold: float | None = None`
      meaning "whatever the checkpoint recorded", via
      `dipnet.model.train.load_checkpoint`
- [x] An explicit threshold still overrides it, and is still range-checked
- [x] A checkpoint carrying no threshold still loads, at 0.5, with a logged
      warning that says the model is being read untuned
- [x] `/health` (or the run record) reports which threshold served the run, so
      a client can tell two runs apart
- [x] Worker and API tests cover both the stored and the fallback path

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


### A correction to this ticket's own brief

The brief above says the threshold was worth "held-out pixel F1 **0.370 at a
threshold of 0.5 to 0.702 at 0.93**, precision 0.242 to 0.835". **That pair is
not in `docs/results.md` and the threshold on it is the wrong model's.** It
comes from the 24-strip diagnostic in GE-0031's notes; 0.93 is the GE-0031
checkpoint's swept value, where the published figures are F1 0.718 at precision
0.900, while the GE-0019 member's own swept value is 0.94 at F1 0.596 and
precision 0.735.

The direction is unaffected and so is this ticket: a half is the wrong cut
either way. But the numbers had been copied into four code sites including a
live operator warning, where "on the same weights" read as the checkpoint being
loaded rather than the one measured. They are corrected on the GE-0033 branch,
quoting `07-fit-and-accuracy` only. MVP.md section 11: never report a number
that a script did not produce and `docs/results.md` does not log.

### What was built

`segmenter_from` now goes through `dipnet.model.train.load_checkpoint` instead
of `dipnet.model.load`, and returns a `ModelSegmenter` - a frozen dataclass
holding the network, the threshold it is being read at, and whether the
checkpoint recorded one. `threshold=None` is the default and means "whatever
the file says".

**Why a dataclass rather than a closure.** The old code returned a closure, so
the threshold existed only inside it and nothing downstream could report what
had been served. `/health` needs exactly that, and the alternative was for the
API to call `load_checkpoint` a second time purely to re-read a float - a
second `torch.load` of the whole blob on every start-up, for information the
worker already had. `Segmenter` stays the plain `Callable` alias it was, so the
test fakes are still two-line functions and only the real one carries the extra
facts.

**Deleted rather than worked around.** `DEFAULT_ON_FEATURE_THRESHOLD` is gone.
It was a re-export of `dipnet.model.predict.DEFAULT_THRESHOLD` whose only
purpose was to be the default this ticket removes, and keeping it would have
left two names for a value the service no longer chooses. The 0.5 fallback was
not reimplemented either: `load_checkpoint` already returns 0.5 with
`tuned=False` for a checkpoint that carries no threshold, so this module reads
that and warns rather than deciding it again.

`tuned` is a fact about the *file*, not about what is being served, so an
explicit override does not set it true. A deployment can therefore be seen to
be serving an untuned checkpoint at a deliberate value, which is a different
situation from serving one at an accidental half.

### Left for someone who owns `modules/dipnet`

**`dipnet.model.load` now has no callers.** This module was the only one, and
`dipnet/model/__init__.py` already says to prefer `load_checkpoint` "for
anything that *runs* the network". Removing it is a one-function deletion in
the ml-engineer's area (MVP.md section 7), so it was not done here; the next
dipnet ticket should take it out along with its `__all__` entry.

### Incidental

`services/worker/tests/test_worker.py`'s class-scoped `checkpoint` fixture was
an instance method, which pytest 10 removes. It is a `classmethod` now. One
warning left in the service suite and it is third-party (starlette's
`httpx`/`httpx2` deprecation).
