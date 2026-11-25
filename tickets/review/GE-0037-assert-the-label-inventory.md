---
id: GE-0037
title: Make the published label counts an assertion rather than a claim
module: dipnet
owner: data-engineer
priority: low
depends_on: [GE-0009]
branch: ge-0037-assert-the-label-inventory
---
## Goal
Put a failing test behind `docs/pick-conventions.md`'s class-mapping table, so
that a label count drifting in the published logs is caught instead of quietly
making a committed document wrong.

## Acceptance criteria
- [x] A test asserting the per-label counts the class-mapping table publishes
      for 16A and 16B, read through `dipnet.io.picks`
- [x] The excluded categories asserted by name and count (`True Vertical
      Feature` 89 and `Fault` 3 on 16A), since the claim being protected is
      that exclusions are counted and reported rather than silently dropped
- [x] Skipped with a clear reason when the published logs are not downloaded,
      so CI stays green without the data
- [x] `configs/splits.yaml`'s `observed` block covered the same way if it is
      not already

## Notes / handoff
Found during the GE-0033 audit, by a second session reading `main`.

The counts in the class-mapping table (48 / 352 / 160 / 333 / 89 / 3 for 16A,
1,682 / 231 / 174 for 16B) appear in no row of `docs/results.md` and nothing in
`experiments/` emits them. That is **not** an MVP.md section 11 breach: they
describe the inventory of the input, not a measured result. It was a
test-coverage gap, and `modules/dipnet/tests/test_label_inventory.py` closes it.

## The counts are parsed out of the document, not restated in the test

This is the decision worth recording. A test that hard-coded `48` would pass
while `docs/pick-conventions.md` said `49` - which is the exact failure it
exists to prevent. What is under test is the *agreement* between the document
and the data, so the document has to be one of the two inputs.

`published_rows()` parses the `| Published label | Well | Count | DipNet class |`
table and yields a `Published` row per line: the label verbatim, the well, the
count (thousands separators stripped), and the DipNet class or `None` where the
document says `excluded`. Labels are normalised the way
`dipnet.io.picks._map_label` normalises them - `" ".join(label.split()).lower()`
- so a whitespace or case edit in the document does not read as a missing label.

Twelve tests in four groups:

| group | protects |
|---|---|
| `TestTheDocumentParses` | that the table is still findable and still holds both mapped and excluded labels - without this, every test below passes vacuously |
| `TestWell16A` | each published count, each label's class, the exclusions by name, and that included plus excluded is the whole log |
| `TestWell16B` | the same, plus that nothing is excluded on 16B |
| `TestNeitherWellHasBedding` | no published label maps to `bed_boundary`, which is the caveat `docs/results.md` carries on every row |

Verified non-vacuous by mutation: changing `Resistive fracture` from 160 to 161
in the document fails two tests (the per-label count and the total), and
reverting passes all twelve.

The `TestTheDocumentParses` group is there because the parse is the weak point.
If someone reformats the table and the regex stops matching, `ROWS` becomes
empty and every per-label loop iterates zero times - green, and checking
nothing. Those three tests fail instead.

## Criterion 4 was already met

`configs/splits.yaml`'s `observed` block is covered by
`modules/dipnet/tests/test_picks.py`: `usable_picks`, `md_range_m` and the
`excluded` dict for 16A at lines 335-339, and 16B's at 365-368. The criterion
said "if it is not already", and it is, so nothing was added. Recorded here
rather than left as a tick nobody can trace.

The 16A exclusions are now asserted from two directions - against
`configs/splits.yaml` in `test_picks.py` and against
`docs/pick-conventions.md` here. That is not duplication: they protect two
different documents, either of which could drift alone.

## Skipping

Both classes carry the existing `requires_16a` / `requires_16b` markers from
`conftest.py`, so the suite stays green without the published logs and says
which download is missing. `TestTheDocumentParses` and
`TestNeitherWellHasBedding` need no data and always run, so a reformatted table
is caught in CI rather than only on a machine with the logs.
