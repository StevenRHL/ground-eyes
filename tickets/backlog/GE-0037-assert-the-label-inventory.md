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
- [ ] A test asserting the per-label counts the class-mapping table publishes
      for 16A and 16B, read through `dipnet.io.picks`
- [ ] The excluded categories asserted by name and count (`True Vertical
      Feature` 89 and `Fault` 3 on 16A), since the claim being protected is
      that exclusions are counted and reported rather than silently dropped
- [ ] Skipped with a clear reason when the published logs are not downloaded,
      so CI stays green without the data
- [ ] `configs/splits.yaml`'s `observed` block covered the same way if it is
      not already

## Notes / handoff
Found during the GE-0033 audit, by a second session reading `main`.

The counts in the class-mapping table (48 / 352 / 160 / 333 / 89 / 3 for 16A,
1,682 / 231 / 174 for 16B) appear in no row of `docs/results.md` and nothing in
`experiments/` emits them. That is **not** an MVP.md section 11 breach: they
describe the inventory of the input, not a measured result, and the same is
true of the dip gate in `configs/alignment.yaml`. Section 11 is about numbers
presented as findings.

It is a test-coverage gap, though. `docs/pick-conventions.md` says exclusions
are "counted and reported, never silently dropped", and `configs/splits.yaml`
already carries an `observed` block that a test does check. The label counts
have no such guard, so a publisher revising the log would leave a committed
document stating counts the loader no longer produces, with nothing failing.

Low priority deliberately: it protects a document, not a number anyone is
deciding on.
