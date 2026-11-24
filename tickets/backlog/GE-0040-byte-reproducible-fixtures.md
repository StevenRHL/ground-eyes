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
- [ ] `dipnet.io.fixtures` writes both `.xlsx` fixtures deterministically
- [ ] A test that regenerating a spreadsheet fixture twice gives identical
      bytes, so the claim stops being a comment
- [ ] `uv run python -m dipnet.io.fixtures` on a clean tree leaves it clean
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
**The work is already written.** Commit `7160b67` on branch
`fix-fixture-reproducibility` carries it: a `_save_workbook` helper that pins
`created`, substitutes `modified` in `docProps/core.xml` after openpyxl
overwrites it, and rewrites the zip with a fixed mtime per entry while
preserving entry order. That commit held two fixes and **only one of them
landed**: `raw_button_image_path` is on `main`, the deterministic writer is
not. `io/fixtures.py:101` and `:183` still call `out.save(target)`.

So this is a cherry-pick, not a design job. The branch is about a hundred
commits behind `main`, so take the hunk rather than merging the branch.

**What is actually wrong today.** `tickets/done/GE-0011-ci-fixtures.md` says
"The window is pinned in `dipnet.io.fixtures.IMAGE_WINDOW_M`, so regenerating
gives the same bytes." The `.npz` and `.las` fixtures are stable; both `.xlsx`
fixtures are not, because an xlsx is a zip of XML and `Workbook.save` stamps
the clock into the zip entry mtimes and into `created` and `modified`. Anyone
regenerating the fixtures gets a diff that carries no change in the data, which
is the thing that makes a regeneration script untrustworthy: a real change and
a clock change look identical in `git status`.

Found by a second session reading `main`; the branch is now pushed to
`origin/fix-fixture-reproducibility`, so the commit is no longer local-only.
