---
id: GE-0013
title: Build the evaluation module
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0012]
branch: ge-0013-evaluation
---
## Goal
One scoring path for baseline and model: matching, F1, orientation error, type accuracy, calibration.

## Acceptance criteria
- [x] Tests written first
- [x] Match predicted to expert picks within a depth tolerance (configurable, report several, start at +/-0.3 m)
- [x] Pick precision, recall, F1; orientation error median and P90 via `geometry`
- [x] Type confusion matrix on matched picks; expected calibration error
- [x] Tolerances and bins come from YAML config, not magic numbers

## Notes / handoff
Done. `dipnet.eval` is a package of four focused modules:

- `config.py` - `EvalConfig`, read from `configs/eval.yaml`. No tolerance or
  bin count is defaulted in code.
- `matching.py` - `match_picks`, one to one and globally nearest first.
- `metrics.py` - `pick_f1`, `orientation_errors_deg`, `confusion_matrix`,
  `calibration_error`.
- `report.py` - `evaluate` and `EvalReport`, which renders both a one-line
  `docs/results.md` row and a full section.

Definitions chosen so a flattering reading is not available:

- **Matching is one to one and nearest-first globally.** Candidate pairs are
  sorted by depth error before any are taken, so an easy pairing cannot strand
  a pick whose only partner has been claimed. Naive first-come matching fails
  a test that is in the suite for exactly that reason.
- **An empty set gives NaN, never 0.0.** A model that predicted nothing has an
  undefined orientation error, not a perfect one. `_format` renders NaN as
  `n/a` so it cannot be read as a score.
- **Calibration covers every predicted pick, counting a false positive as
  incorrect.** Scoring matched picks only would let a model be loudly
  confident about picks that are not there and pay nothing for it - which is
  the exact failure experiment 7's review queue depends on catching. This is
  stricter than the obvious reading of the acceptance criterion, so flag it if
  it is not what you want.
- **Orientation error is the normal angle only.** `orientation_errors_deg`
  calls `dipnet.geometry.orientation_error_deg`, so the generator, the fitter
  and the scorer cannot drift apart. Dip and azimuth error are not reported
  separately (MVP.md section 3).
- **Matching refuses picks from different wells.** Depths in different wells
  are unrelated, so matching across them would be meaningless.
- The confusion matrix always carries all sixteen class pairs, so the printed
  table has a fixed shape even though real data has no `bed_boundary` picks
  (see `docs/pick-conventions.md`).

`Pick` gained a `confidence` field: `None` for expert picks, since the
published logs state none and inventing one would be dishonest. `as_record`
still emits 1.0 for an expert pick.

`RESULTS_PATH` points at `docs/results.md`, which does not exist yet. The first
experiment to run creates it - GE-0010 or GE-0014, whichever lands first.

Stereonet cluster comparison is still GE-0021, as planned.
