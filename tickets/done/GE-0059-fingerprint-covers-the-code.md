---
id: GE-0059
title: synth_fingerprint must cover the generator's code, not only its config
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0058]
branch: ge-0059-fingerprint-covers-the-code
---
## Goal
`dipnet.model.train.synth_fingerprint` hashes `repr(synth)` - the config alone -
so a change to the generator's *code* produces an identical fingerprint. GE-0058
proved it: it changed what every synthetic pixel is worth and the fingerprint
did not move. Make the fingerprint answer the question its docstring claims it
answers.

## Acceptance criteria
- [x] The fingerprint changes when `dipnet.synth.generator`'s behaviour changes,
      and does **not** change when only its comments or docstrings change -
      a repo written in this comment style cannot afford a digest that voids
      every synthetic row on a reworded sentence
- [x] A test that pins both halves of that: same code plus different config
      differs, different code plus same config differs, comment-only edit does
      not
- [x] `synth_fingerprint`'s docstring corrected - it currently says two
      checkpoints trained on "different `configs/synth.yaml` values are models
      of different data", which is true but is not the whole claim it is relied
      on for
- [x] The old config-only digest **removed**, not kept beside the new one: two
      fingerprints would reintroduce exactly the ambiguity this fixes
- [x] `docs/adr/0003-calibrate-the-generator.md` decision 6 notes that
      staleness is now detected mechanically for both halves, or says plainly
      what is still uncovered
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Found while setting up GE-0058's probe**, which is the practical cost. The
"before" arm of that comparison is `models/ge0049-probe-before.pt`, trained on
the generator *before* GE-0058 fixed its emission. Read back:

```
stored in clipped-generator checkpoint: f3da5caa1ca82a98
committed config fingerprint now      : f3da5caa1ca82a98
```

Identical. So the one artefact in this repository that is genuinely a model of
different data is indistinguishable, by its own metadata, from a model trained
on the current generator. What that checkpoint is lives in a ticket note and
nowhere else.

**Why the config-only digest was a reasonable thing to write and is still
wrong.** When GE-0047 added it, the generator's behaviour was a pure function
of `configs/synth.yaml` in practice, because nobody was editing the generator's
internals - GE-0036 moved four knobs. The docstring's reasoning is sound: "the
generator **is** the training set". But the training set is a function of the
config *and the code that reads it*, and only one of those was hashed.

ADR 0003 decision 6 voids a synthetic row when the generator changes. GE-0058
is exactly such a change - 64.8% of live synthetic pixels stopped being a
constant - and nothing mechanical noticed. The nightly gate caught it only
because the *scores* moved, which is the slow and expensive way round and is
what GE-0036 already complained about.

**It also means GE-0049's planned wiring would not have worked.** That ticket
carries "recording `synth_fingerprint` beside these bounds, and failing the
gate when it does not match the committed generator". Against a config-only
digest that check passes happily through a GE-0058-shaped change. Fixing the
fingerprint is a prerequisite for that idea being worth implementing, which is
why this is `high` and sits in front of it.

### The approach that meets both criteria at once

Hash the generator module's **compiled** code with docstrings stripped:
`compile(source, path, "exec", optimize=2)` discards comments by virtue of
being a compile and discards docstrings by virtue of `optimize=2`, so the
digest moves on behaviour and sits still on prose. `marshal` the resulting code
object and hash that alongside `repr(config)`.

Two things to be careful of, both worth a comment in the code:

- `optimize=2` also strips `assert` statements, so an assert-only change will
  not move the digest. Acceptable: an assert does not change behaviour for
  valid input, and the alternative - hashing raw source - voids every synthetic
  row whenever someone fixes a typo in a comment.
- `marshal` output is not guaranteed stable across Python versions. The repo
  pins 3.11 (`.python-version`), and a version bump moving every fingerprint is
  *false staleness*, which is the safe direction: it asks for a re-measurement
  that was not needed, rather than hiding one that was.

`dipnet/synth/config.py` should be in the digest too - it holds the validation
and the defaults, so a changed default is a changed training set - and
`generator.py` imports geometry, whose maths the generator draws with. Decide
how far to follow the import graph and write down where the line was drawn and
why; "everything reachable" is not obviously right and is not obviously wrong.

**Not in scope.** Re-fingerprinting existing checkpoints. They were written by
the old scheme and cannot be retrofitted; what matters is that the two schemes
produce different strings, so an old-scheme fingerprint is visibly not a
new-scheme one. `models/ge0049-probe-before.pt` keeps `f3da5caa1ca82a98` and
the GE-0058 probe's write-up must name it explicitly as the clipped-generator
arm rather than relying on the digest.

---

## What it took, and the two things that were not obvious

`synth_fingerprint` now hashes `generator_code_digest()` alongside
`repr(synth)`. The committed generator went `f3da5caa1ca82a98` ->
`4df458f9f4230968`, and the by-eye baseline `a9f9c01d83fa38a7` ->
`80b6fcadc779cd9a`.

> **Corrected on 2026-11-28 (GE-0060).** This originally recorded the committed
> generator's new digest as `af8fd742ab6369cf`. That was wrong: it was measured
> from an intermediate implementation, before `source_digest` was rewritten to
> exclude the line tables and to strip docstrings through the AST, and it was
> never re-measured after that rewrite. The value above is what
> `synth_fingerprint(SynthConfig.from_yaml())` actually returns, and it is the
> one `docs/results.md`'s `12-emission-probe` row carries for its `after` arm.
> The by-eye figure was measured after the rewrite and was already right, which
> is why only one of the two moved. PR #61's description carries the same stale
> string and cannot be edited retrospectively; this note is the correction of
> record.

**The obvious implementation does not work, and the reason is invisible from
outside.** Marshalling the compiled module - which is what I wrote first -
includes `co_firstlineno` and the line table, so adding a single comment line
above a function moved the digest. In a repository written in this comment
style that digest would have been switched off within a week. The fix is to
hash the code objects field by field, recursing into nested ones, and leave the
line information out (`_CODE_FIELDS` names exactly what is included and why).

**`optimize=2` is not enough to make docstrings invisible either.** It removes
the docstring from `co_consts` but **leaves a `NOP` behind in `co_code`** on
Python 3.11, so a documented function and an undocumented one still differed.
Docstrings are therefore stripped from the AST before the compiler sees them,
which leaves nothing to strip and no `NOP` to leave. This was found by diffing
the code fields, not by reasoning, and it is the sort of thing that would have
quietly half-worked.

### Known, accepted false positive

Renaming a local variable moves the digest, because `co_varnames` is in it.
That asks for a re-measurement that was not needed, which is the safe
direction; the opposite - hiding one that was - is the entire defect this
ticket exists to fix.

### What the old strings mean now, because two tables disagree on purpose

`docs/results.md`'s `12-generator-probe` table and the checkpoints in `models/`
carry **config-only** digests (`a9f9c01d83fa38a7`, `f3da5caa1ca82a98`). Those
are facts about artefacts on disk and remain correct - the artefacts did not
change, the way they are named did. The void notice in `docs/results.md` now
says so, and `LEGACY_BEFORE_FINGERPRINT` in
`experiments/tests/test_generator_probe.py` keeps the old string beside the new
one with a test asserting the two schemes cannot collide. Pre-GE-0059
checkpoints cannot be retrofitted and were not.

## Notes / handoff

**This unblocks the idea GE-0049 carries** - record the fingerprint beside
`configs/nightly.yaml`'s synthetic floors and fail the gate when it does not
match the committed generator. Against the config-only digest that check would
have passed straight through a GE-0058-shaped change, so it was not worth
implementing until now. It still belongs to GE-0049.

**And it changes what GE-0058's probe has to do, which is the next ticket.**
`experiments/12_generator_probe.py:275` raises when a checkpoint's stored
fingerprint disagrees with its member's computed one. That is now *correct*
behaviour for `models/ge0049-probe-before.pt`: it genuinely is a different
generator, and it will be refused. So the probe needs a way to declare an arm
as deliberately-another-generator, carrying its own label and its stored
digest, rather than recomputing one. Its hardcoded `members()` - two GE-0036
arms with fixed checkpoint names - cannot express any comparison but the one it
was written for, and that is the thing to replace.

**That checkpoint still cannot be regenerated.** It was trained on code this
repository has deleted, it is gitignored, and it exists on this laptop only. It
is the `before` arm for the only cheap test of whether GE-0058 helped the
network, and its stored digest `f3da5caa1ca82a98` is now - correctly - a string
no current generator produces.
