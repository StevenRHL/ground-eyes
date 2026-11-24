---
id: GE-0039
title: Refresh the proposal document's numbers, or mark them as of a date
module: docs
owner: steven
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
- [ ] Ideally the figures are read from `docs/results.md` at build time rather
      than hard-coded, so the document cannot drift again
- [ ] Steven confirms whether the current version has already been sent
      anywhere, because a sent document should be corrected by a note rather
      than silently rewritten

## Notes / handoff
Found by the GE-0033 sourcing audit. **Not edited, because this is Steven's
document and it may already have been submitted** - that is the first question
above, and the answer changes what the fix should be.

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

The durable fix is the third criterion. `dipnet.eval.results` already owns the
results document and `record_result` writes it, so a reader could parse the row
it needs at build time; a number that is copied cannot be kept in step, and
this is the second document found drifting from those rows today.
