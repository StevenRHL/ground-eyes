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
- [x] Every score the proposal quotes either matches a current row in
      `docs/results.md` or is labelled with the run date it came from
- [x] The headline depth tolerance reads +/-0.2 m, not +/-0.3 m (GE-0029)
- [x] `outputs/proposal/build_proposal.py` is under version control **first**
      - see below; the criterion after this one cannot be met until it is
- [x] Ideally the figures are read from `docs/results.md` at build time rather
      than hard-coded, so the document cannot drift again
- [x] Whether the document has already been sent is recorded in the notes. It
      is not recoverable from the repository, so the default is "unknown":
      refresh the numbers and add a dated "figures as of" line, so a copy
      already in somebody's inbox can be reconciled against this one instead of
      silently contradicted (GE-0046 removed the sign-off this used to wait on)

## Notes / handoff
Found by the GE-0033 sourcing audit. It was parked on a question for Steven -
whether the document had already been submitted - and **GE-0046 removed that
gate**: the send status is treated as unknown, which is exactly what the dated
"figures as of" line is for.

## What was done

**The figures are no longer copied.** `dipnet.eval.results` gained a reader,
`read_result(name)`, which is the inverse of `EvalReport.as_markdown_row` and
parses one row of the summary table back into a typed `RecordedRow`. The
proposal builds its baseline table from that row, so there is nothing left to
drift. An unmeasured metric reads back as `None` and prints as "not measurable"
rather than as `0.000`, because `n/a` in the document means it could not be
measured and zero is a measurement.

A run the document quotes but no experiment recorded raises `KeyError` naming
what the document *does* hold, so the proposal fails to build rather than
inventing a figure (MVP.md section 11).

**Every stale number is gone**, asserted by a test over the rendered .docx:

| the proposal said | it now reads | source |
|---|---|---|
| Pick F1 at +/-0.3 m 0.776 | F1 at +/-0.2 m **0.731** | `01-hough-synthetic` |
| precision 0.691, recall 0.885, 85/96 | precision 0.613, recall 0.906, **87/96** | same row |
| Orientation median 30.9 deg | median **6.6 deg**, P90 80.4 | same row |
| Type accuracy 0.400 | **0.414** | same row |
| Expected calibration error 0.269 | **0.089** | same row |
| real 16A F1 0.551, median 61.2 deg | F1 **0.095**, median **60.8 deg** | `05-hough-real` |

The `+/-0.1 m` row was dropped rather than re-sourced. Its point - that depth
precision is the baseline's weak axis - came from the tolerance sweep, which
lives in a `record_note` detail section rather than in the schema-controlled
summary table. Parsing free-form prose to quote a number is how this drift
started, so the proposal points at that section instead of copying from it.

## The open question in this ticket, answered

The ticket flagged the last row as "needs checking rather than fixing": whether
`0.551` was stale or a different measurement. **It was a different
measurement, and the more interesting answer.**

`configs/nightly.yaml` records the committed window as the CI fixture - the
3226-3231 m, 31-pick window of 16A. At the headline tolerance it scores F1
0.556, against `05-hough-real`'s 0.095 over the whole published interval. So
`0.551` was never stale; it was the fixture window, quoted in a sentence that
reads as the real-data result. **Six times flattering, by scale rather than by
drift** - the one figure in the document pointing the wrong way, and the only
one the ticket's "drift goes both ways" table could not explain.

The document now quotes the full interval and says in an italic note that the
5 m window scores several times higher and why. No figure for the window is
copied into the proposal: it is not in the summary table, so it is cited by
section rather than by number.

The median of 61.2 degrees had a second defect worth recording. GE-0028 found
that number came from comparing predictions in the borehole frame against
published attitudes in the earth frame - "not a loose measurement of
orientation, it was not one at all" - and it survived into the proposal after
being retired from the gate.

## The script is now under version control

`.gitignore:30` ignored all of `outputs/`, so `build_proposal.py` was 818 lines
of untracked source that no PR showed, no reviewer read and no test covered.
Rather than un-ignoring a path inside `outputs/`, the script moved to
`experiments/build_proposal.py`, beside `synth_gallery.py` and
`nightly_eval.py` - the other scripts whose job is to render an artefact. It
writes its .docx to `outputs/proposal/` as before.

That ordering matters and the ticket called it: the durability fix could not
work where the file sat, because a build-time reader of `docs/results.md`
would itself have been untracked. `outputs/` goes back to holding only
generated output, so the "# Experiment outputs" heading is true again.

First contact with the tooling cost something, recorded rather than hidden:
- **mypy strict** found 55 errors. `docx.Document` is a factory returning
  `docx.document.Document`, so all eleven `doc: Document` annotations named a
  function where a type belongs. Fixed by importing the class for annotations;
  four helpers had no annotations at all; `doc.save` takes a `str`.
- **ruff** found 165 long lines, all prose inside string literals. Listed as a
  per-file ignore in `pyproject.toml` with the reason, alongside the two
  complexity rules that fire on the shape every document builder has. Silencing
  them for this one file is visible; rewrapping 165 prose lines would be churn.
- `python-docx` is now a dev dependency, so the script runs with plain
  `uv run python experiments/build_proposal.py` and CI can import it.

## Dating

The title page carries **"Figures as of <date>, read from docs/results.md at
build time."** The build date is the honest stamp: it is when the numbers were
read. That covers the figures elsewhere in the document which are not scores in
the summary table - pad coverage, row counts, the 1e-4 degree geometry
agreement - under the criterion's "labelled with the run date" branch.

The send status stays unknown, and that is now safe rather than blocking. Two
copies quoting different numbers can be told apart by a reader, which is what
the question was protecting against.

## Left for the next ticket

Nothing blocking. Two observations:

- The proposal still quotes prose figures sourced from detail sections rather
  than summary rows. A `read_note`-style reader over those tables would let the
  tolerance-sensitivity row come back, but it means parsing free-form markdown
  and should be its own decision.
- `docs/results.md` is now read by two documents. If a third appears, the
  reader belongs in a small module of its own rather than growing
  `dipnet.eval.results`.
