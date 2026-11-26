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
- [ ] `experiments/export_web_demo.py`, one script per experiment per MVP.md
      section 9, writing `apps/web/data/` and nothing outside it
- [ ] Figures rendered by **`ge_viewer.plots`** (`image_strip`, `tadpole`,
      `stereonet`, `rose_diagram`), not reimplemented. The public page and the
      Streamlit viewer must draw from one implementation
- [ ] Queue order from **`ge_viewer.app.sorted_for_review`**, precomputed into
      the manifest, so "lowest confidence first" is not reimplemented in
      JavaScript
- [ ] Predictions driven through **`experiments/05_first_real_eval.py`'s
      `model_predictor`** (added in GE-0038) rather than a new inference path
- [ ] Read at `configs/predict.yaml`'s real-domain threshold through
      `dipnet.model.predict.Thresholds`, **not** a checkpoint's synthetic
      value - GE-0033 measured that difference as pick F1 0.054 against 0.273.
      The manifest records the threshold and the checkpoint used
- [ ] Every published number read via **`dipnet.eval.results.read_result`**
      (the GE-0039 pattern), with a test asserting the exported `results.json`
      equals what `read_result` returns. MVP.md section 11: no figure on the
      page that a script did not produce
- [ ] 4-6 windows across 16A's test blocks **plus one synthetic window**, so
      the page can show the sim-to-real gap side by side rather than only
      asserting it
- [ ] A test asserting no exported window overlaps a depth
      `configs/splits.yaml` forbids
- [ ] Exported `picks.json` validates as `ge_contract.UncertaintyRecord`, so
      the static files carry the contract schema verbatim (MVP.md section 6.7)
- [ ] `apps/web/data/` total under **20 MB**, asserted by a test
- [ ] Idempotent: re-running with the same checkpoint, config and seed produces
      byte-identical output, so a regenerated bundle is an empty diff when
      nothing changed (GE-0040 did this for the spreadsheet fixtures)
- [ ] `uv run pytest`, `ruff`, `mypy` green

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
