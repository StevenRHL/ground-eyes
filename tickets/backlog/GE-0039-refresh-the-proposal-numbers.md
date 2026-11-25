---
id: GE-0039
title: Refresh the proposal document's numbers, or mark them as of a date
module: docs
owner: architect
priority: medium
depends_on: [GE-0029]
branch: ge-0039-refresh-proposal-numbers
---
## Goal
Bring `outputs/proposal/build_proposal.py` back into agreement with
`docs/results.md`, or state the date its figures were taken, so an
outward-facing document does not contradict the repository it describes.

## Acceptance criteria
- [ ] Every score the proposal quotes either matches a current row in
      `docs/results.md` or is labelled with the run date it came from
- [ ] The headline depth tolerance reads +/-0.2 m, not +/-0.3 m (GE-0029)
- [ ] `outputs/proposal/build_proposal.py` is under version control **first**
      - see below; the criterion after this one cannot be met until it is
- [ ] Ideally the figures are read from `docs/results.md` at build time rather
      than hard-coded, so the document cannot drift again
- [ ] Whether the document has already been sent is recorded in the notes. It
      is not recoverable from the repository, so the default is "unknown":
      refresh the numbers and add a dated "figures as of" line, so a copy
      already in somebody's inbox can be reconciled against this one instead of
      silently contradicted (GE-0046 removed the sign-off this used to wait on)

## Notes / handoff
Found by the GE-0033 sourcing audit. It was parked on a question for Steven -
whether the document had already been submitted - and **GE-0046 removed that
gate**: the send status is treated as unknown, which is exactly what the dated
"figures as of" line is for. A copy already sent stays reconcilable against
this one without anybody having to remember.

The figures are hard-coded in `BASELINE` and in the prose, and they no longer
agree with the published rows:

| the proposal says | `docs/results.md` now says |
|---|---|
| Pick F1 at +/-0.3 m **0.776**, precision 0.691, recall 0.885, 85/96 | `01-hough-synthetic` at 0.3 m: **0.739**, precision 0.620, recall 0.917, 88/96 |
| Pick F1 at +/-0.1 m **0.630** | 0.672 |
| Orientation error median **30.9 deg** | median 6.6 deg |
| Expected calibration error **0.269** | 0.089 |
| real 16A "committed window" F1 **0.551** | `05-hough-real` F1 0.095 at the headline tolerance |

Two separate problems. The baseline numbers look like they predate changes to
the generator or the scorer, so they are a snapshot that was true once. And the
tolerance is wrong in a way that matters more than the drift: the document
quotes a headline at +/-0.3 m, which **GE-0029 replaced with +/-0.2 m** after
measuring that the old value was wider than the spacing of the picks it was
matching. A proposal quoting the superseded tolerance invites exactly the
question the project has already answered well.

The last row needs checking rather than fixing: "the committed window" may mean
the CI fixture window rather than the test blocks, in which case 0.551 is a
different measurement and not a stale one - but nothing in the document says
which, which is its own problem.

### The script is not in git

`.gitignore:30` ignores `outputs/`, under the heading "# Experiment outputs"
and next to `multirun/`, `mlruns/` and `wandb/`. `git ls-files outputs/`
returns nothing, so **`build_proposal.py` is 818 lines of untracked source**,
and `git check-ignore` confirms it is that line doing it.

That pattern is right for generated run artefacts and wrong for this file,
which is hand-written source that happens to live in an output directory. It
also means the durability fix cannot work where the file currently sits: a
build-time reader of `docs/results.md` would itself be untracked, so no PR
would show it, CI would never run it, and nothing would stop the next drift.
Fix order is therefore: move the script somewhere tracked (or un-ignore it),
then make it read from the results document.

Worth saying plainly: the generator of the project's most outward-facing
document has never been through review and has no test over it.

### The drift goes both ways, which is the fair reading

Four of the five stale figures make the project's own baseline look **worse**
than it measured, and only one flatters it:

| | proposal | published | direction |
|---|---|---|---|
| F1 at +/-0.3 m | 0.776 | 0.739 | flatters |
| F1 at +/-0.1 m | 0.630 | 0.672 | understates |
| Orientation median | 30.9 deg | 6.6 deg | understates badly |
| Type accuracy | 0.400 | 0.414 | understates |
| Expected calibration error | 0.269 | 0.089 | understates |

Both directions at once is the signature of a stale snapshot rather than of
anything flattering, and that should be recorded so a later reader does not
infer spin. The orientation row is the one to lead with: 30.9 degrees against a
published 6.6 sells the baseline short by a factor of five. If that document
went anywhere, it **undersold** the work.

For dating: `Ground Eyes - Program Proposal.docx` is stamped 16 Nov 19:36 and
**21** commits have landed on `origin/main` since, including GE-0019, GE-0023,
GE-0031 and GE-0032. "Label them with the run date" means about nine days and
four tickets ago. (Counted against `origin/main`, not a local `main` that was
two merges behind - which is how this first went in as 19.)

The durable fix is the last criterion. `dipnet.eval.results` already owns the
results document and `record_result` writes it, so a reader could parse the row
it needs at build time; a number that is copied cannot be kept in step, and
this is the second document found drifting from those rows today.
