---
id: GE-0040
title: Make the spreadsheet fixtures byte-reproducible, as GE-0011 claims
module: dipnet
owner: data-engineer
priority: medium
depends_on: [GE-0011]
branch: ge-0040-byte-reproducible-fixtures
---
## Goal
Land the half of the fix that never reached `main`, so that regenerating the
committed fixtures gives the same bytes - which is what GE-0011's handoff
already says it does.

## Acceptance criteria
- [x] `dipnet.io.fixtures` writes both `.xlsx` fixtures deterministically
- [x] A test that regenerating a spreadsheet fixture twice gives identical
      bytes, so the claim stops being a comment
- [x] `uv run python -m dipnet.io.fixtures` on a clean tree leaves it clean
- [x] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff

## It was a cherry-pick plus a defect

The inherited work in `7160b67` was taken as the ticket said - the hunk, not
the branch, which is about a hundred commits behind `main`. `fixtures.py` was
byte-identical on `main` to that commit's parent, so the hunk applied exactly.
`test_fixtures.py` had moved on by 60 lines, so its two tests were spliced in
by hand rather than taken wholesale.

**But the inherited fix only worked by accident, and this is the finding.**
`_save_workbook` pins three things: `created` on the workbook, `modified` by
substituting it in `docProps/core.xml` after openpyxl overwrites it, and the
zip entry mtimes. The first and third worked. The second never ran:

```python
_MODIFIED_PATTERN = re.compile(rb'(?<=<dcterms:modified xsi:type="dcterms:W3CDTF">)[^<]*')
```

openpyxl writes the namespace declarations *between* the tag name and
`xsi:type`:

```xml
<dcterms:modified xmlns:dcterms="http://purl.org/dc/terms/"
                  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
                  xsi:type="dcterms:W3CDTF">2026-11-25T09:53:33Z</dcterms:modified>
```

so the lookbehind never matched and `re.sub` returned the data unchanged - a
silent no-op, because a substitution that matches nothing is not an error. The
clock stayed in every file written.

The pattern now matches the open tag with whatever attributes are on it
(`rb"(<dcterms:modified\b[^>]*>)[^<]*"`) and keeps it through a backreference.

**Why the inherited test did not catch it.** It saved twice and compared bytes.
Two saves inside the same second produce the same clock string, so the
comparison passed while the file still carried `2026-11-25T09:53:33Z`. One
second later it would have failed, which makes it a test that fails by
timing rather than by defect.

So this ticket's test does not ask "are two saves equal", it asks **"is the
clock in the file at all"**: both places `Workbook.save` stamps are checked by
name, and the current year is asserted absent. That test fails on the
inherited code and passes on the fix.

## The four tests

| test | what it would catch |
|---|---|
| `test_saving_the_same_rows_twice_gives_the_same_bytes` | the original claim, kept |
| `test_the_saved_workbook_is_still_readable` | a deterministic writer that produced a corrupt package |
| `test_no_timestamp_from_this_run_reaches_the_file` | the regex no-op above - the defect the first test missed |
| `test_the_committed_fixture_was_written_by_this_writer` | correct code with stale committed bytes, where the next regeneration dirties the tree and nothing notices |

That last one is the half of the fix that is data rather than code, and it is
the half most likely to rot: the code can be right while the committed `.xlsx`
still carries somebody's clock.

## Regeneration, measured rather than asserted

`uv run python -m dipnet.io.fixtures` twice, hashing all four fixtures between
runs:

```
16a_image_window.npz    2f22485...  unchanged
16a_picks_sample.xlsx   6866a6a...  unchanged
16a_window_picks.xlsx   5af1947...  unchanged
16b_picks_head.las      e57ecfa...  unchanged
```

Identical across both runs, so a clean tree stays clean. The first run against
`main`'s committed bytes moved only the two spreadsheets - confirming the
ticket's claim that `.npz` and `.las` were already stable - and both now carry
`2020` in every zip entry and the pinned stamp twice in `core.xml`.

GE-0011's handoff said "regenerating gives the same bytes". That is now true,
and a test fails if it stops being true.

## Also in this commit

`tickets/README.md`'s "current line of work" was four tickets stale: it still
listed GE-0041 as next, GE-0039 as parked on a question, and had GE-0041 twice
in the same table. Refreshed to the state after GE-0046, with GE-0041's
measured result (the 0.771 ceiling, 22.9% of every synthetic type accuracy)
written into the rationale that used to predict it. That table is the ordering
document every merge makes stale, so updating it belongs with any ticket that
closes.
