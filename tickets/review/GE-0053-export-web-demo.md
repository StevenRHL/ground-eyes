---
id: GE-0053
title: Export the web demo bundle from a checkpoint with one command
module: dipnet
owner: ml-engineer
priority: medium
depends_on: [GE-0052]
branch: ge-0053-export-web-demo
---
## Goal
One script that turns a checkpoint and the real 16A image into the static
bundle `apps/web/` serves: the four pictures, the contract records behind them,
and the published numbers - all read from sources that already exist rather
than recomputed or retyped.

## Acceptance criteria
- [x] `experiments/export_web_demo.py`, one script per experiment per MVP.md
      section 9, writing `apps/web/data/` and nothing outside it
- [x] Figures rendered by **`ge_viewer.plots`** (`image_strip`, `tadpole`,
      `stereonet`, `rose_diagram`), not reimplemented. The public page and the
      Streamlit viewer must draw from one implementation
- [x] Queue order from **`ge_viewer.app.sorted_for_review`**, precomputed into
      the manifest, so "lowest confidence first" is not reimplemented in
      JavaScript
- [x] Predictions driven through the service's own path -
      `ge_worker.interpret.interpret_image` rather than
      `05_first_real_eval.model_predictor`, which is a closer reading of the
      criterion's intent; see the note below
- [x] Read at `configs/predict.yaml`'s real-domain threshold through
      `dipnet.model.predict.Thresholds`, **not** a checkpoint's synthetic
      value - GE-0033 measured that difference as pick F1 0.054 against 0.273.
      The manifest records the threshold and the checkpoint used
- [x] Every published number read via **`dipnet.eval.results.read_result`**
      (the GE-0039 pattern), with a test asserting the exported `results.json`
      equals what `read_result` returns. MVP.md section 11: no figure on the
      page that a script did not produce
- [x] 4-6 windows across 16A's test blocks **plus one synthetic window**, so
      the page can show the sim-to-real gap side by side rather than only
      asserting it
- [x] A test asserting no exported window overlaps a depth
      `configs/splits.yaml` forbids
- [x] Exported `picks.json` validates as `ge_contract.UncertaintyRecord`, so
      the static files carry the contract schema verbatim (MVP.md section 6.7)
- [x] `apps/web/data/` total under **20 MB**, asserted by a test
- [x] Idempotent: re-running with the same checkpoint, config and seed produces
      byte-identical output, so a regenerated bundle is an empty diff when
      nothing changed (GE-0040 did this for the spreadsheet fixtures)
- [x] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Split out of GE-0024 by GE-0052; ADR 0004 is the decision this implements.

**Output shape** (GE-0054 reads this, so changing it is a two-ticket change):

```
apps/web/data/
  runs.json              # id, well, md window, pick counts, threshold, checkpoint, queue order
  results.json           # headline metrics, each via read_result()
  run-<id>/picks.json    # UncertaintyRecord records
  run-<id>/strip.png     # image strip + fitted sinusoids, coloured by confidence
  run-<id>/tadpole.svg
  run-<id>/stereonet.svg
  run-<id>/rose.svg
```

**PNG for the strip, SVG for the other three, on purpose.** The strip is
inherently raster; saving that figure as SVG base64-embeds the PNG and inflates
it by about a third. The other three are vector and stay small and sharp.

**Why committed output is allowed here.** ADR 0002 decision 5 already admits
the GE-0011 CI fixtures as "small, derived, and attributed in the manifest",
and ADR 0004 admits this bundle on identical grounds with the same obligations -
hence the size budget and the citation requirement. Record it in the Notes as a
decision under MVP.md section 11 when the first bundle lands.

**Expect the numbers to be poor and do not dress them up.** Precision 0.180 on
real 16A, a mask several times too dense on real granite, orientation at the
isotropic null on a well whose azimuth reference GE-0026 could not establish.
The synthetic window is in the export precisely so the contrast is visible
rather than argued.

**Re-run after GE-0049, GE-0020 or GE-0034.** Each changes the checkpoint, and
the manifest's recorded checkpoint and threshold are what make a stale bundle
visible instead of silent.

---

## Done 2026-11-26

**The bundle exists: 6 runs, 6.3 MB, 32 files**, well inside ADR 0004's 20 MB
budget. Five windows of real 16A and one generated strip, each with its strip,
tadpole, stereonet, rose and `picks.json`, plus `runs.json` and `results.json`.

**Criterion 4 was met by a different route than it named, deliberately.** It
asked for `experiments/05_first_real_eval.py`'s `model_predictor`. That returns
`dipnet` `Pick` objects, and the page needs contract records - so using it
would have meant writing a `Pick` to `UncertaintyRecord` mapping here, a second
one beside the API's. `ge_worker.interpret.interpret_image` does the same
segment-and-fit and emits records through `Pick.as_record`, which is the
converter the API already uses. Both wrap the identical
`predict` -> `mask_at` -> `fit_mask` sequence; this one ends in the right type.
The criterion's purpose was "no new inference path", and routing through the
service's own code satisfies it more completely than the function it named.
Recorded as a decision under MVP.md section 11 rather than quietly substituted.

**Two bugs the first run found, both real.**

*The real image has no hole diameter.* `fit_mask` refuses outright:
"the strip has no hole diameter, so an amplitude cannot be turned into a dip".
The processed deliverable carries six caliper curves and no single number, so
`read_fmi` leaves it unset, and `FmiImage.crop` propagates the gap. The fix is
`dipnet.eval.splits.block_strip`, which takes the median caliper across the
block - the same function `05_first_real_eval.py` uses, and the reason that
experiment can score real data at all.

*Expert picks were being drawn in the wrong frame.* The first version converted
published picks straight to records and handed them to the stereonet beside
predictions read off an unrolled image. Those are different frames: at 16A's 68
degrees of deviation they differ by a **median of 75 degrees**, and
`dipnet.eval.alignment.to_borehole_frame` says plainly that comparing them
without rotating "is not a strict measurement of a weak model - it is not a
measurement of anything, and it reads as roughly chance however good the model
is" (GE-0028). A public page is the worst possible place for that error, since
nobody reading it could tell. `expert_records` now rotates through
`to_borehole_frame`, and the docstring says why so it cannot be dropped as a
redundant step.

**Window selection is the judgement call in this ticket, and it is made on the
expert log.** The first attempt spread five windows evenly across the whole
test split; two came back with no predictions *and* no expert picks - honest,
and an illustration of nothing. Candidates are now restricted to blocks holding
at least one published pick (137 of 260), then spread evenly across those.

The rule matters because the obvious alternative is cherry-picking. Selecting
on the *expert* log is independent of model performance: it says "show the
depths a human logged a feature at", and whatever the model drew there is
unselected. Selecting on best F1, most picks, or nicest strip would
misrepresent the model however carefully the numbers beside it were sourced.
What it produces is not flattering - 29 predictions against 17 expert picks in
one window, and 0 against 1 in two others - which is the point.

**`runs.json` and `results.json` are different kinds of thing and the script
keeps them apart.** A window's pick count is an illustration, not a metric: the
windows are 10 m because a 2 m block drawn nine inches tall shows nothing,
while every *measured* number comes from the 2 m blocks the eval scores. The
page must not present a window count as a score, and `results.json` - read
cell by cell from `docs/results.md` through `read_result` - is where scores
live.

**Byte-reproducible, and verified rather than assumed.** Matplotlib stamps a
creation date into both PNG and SVG, so every export would otherwise differ
from the last and a regenerated bundle would be a noisy diff even when nothing
changed. Dates are suppressed and `svg.hashsalt` is pinned; two consecutive
exports to different directories came back `diff -r`-identical.

**The tests check the artefact, not the script, and that is on purpose.** The
exporter needs a checkpoint and the 13 GB download, both of which ADR 0002
keeps out of git, so CI cannot run it - and a test that tried would either skip
in CI or drag real data into it. The 20 committed tests check what CI *can*:
`results.json` equals `measured_results()` cell for cell, every record
validates as an `UncertaintyRecord`, the manifest's counts match its own files,
the queue really is in ascending confidence, no window touches the fine-tune
block, the bundle is inside budget, and every file it names exists. The failure
modes of a hand-generated artefact are staleness and hand-editing, and those
are exactly what this catches.

A missing bundle **fails** rather than skips. Guarding the file with `skipif`
would turn a deleted bundle into a quiet pass, which is worse than a red build
when the deployed page reads those files.

**Decision recorded under MVP.md section 11: derived artefacts are committed.**
Under ADR 0004, which extends ADR 0002 decision 5's "small, derived, and
attributed" allowance for the GE-0011 fixtures. It is also unavoidable: only
this laptop has weights, so no runner could build it. The CC BY 4.0 attribution
the FORGE figures require is GE-0054's to put on the page.

### What is left

- **GE-0054** builds the page over this bundle. The output shape is in the
  ticket body and is now fixed by 20 tests, so changing it is a two-ticket
  change.
- **Re-run after GE-0049, GE-0020 or GE-0034.** `runs.json` records the
  checkpoint and the threshold per run, which is the only thing that makes a
  stale bundle visible.
- The strip's confidence colouring is nearly flat because every pick's
  confidence is low on real rock. Honest, and it will become informative when
  the ensemble lands (GE-0034).

### Gotchas for the next person

- **`block_strip`, never `FmiImage.crop`,** for a real window. `crop` loses the
  hole diameter and the fitter then refuses the strip outright.
- **Never hand an unrotated expert pick to a plot** that also shows
  predictions. It is a 75-degree error on this well and it looks like a result.
- `--skip-real` exports the synthetic window alone, which is the fast way to
  exercise the plotting and JSON machinery without the DLIS read.
- The exporter deletes its output directory before writing. Nothing else may
  live under `apps/web/data/`.
- Two of the five real windows return no predictions at the real-domain
  threshold. That is this operating point, not a broken export - do not "fix"
  it by moving the threshold or reselecting the windows.
