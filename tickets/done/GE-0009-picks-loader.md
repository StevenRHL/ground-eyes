---
id: GE-0009
title: Load expert picks for 16A and 16B with a class mapping table
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0007]
branch: ge-0009-picks-loader
---
## Goal
Read the expert fracture logs into one typed table and map their labels to DipNet's four classes.

## Acceptance criteria
- [x] Loader returns depth (m MD), dip deg, dip azimuth deg, expert label, mapped class for 16A(78)-32 and 16B(78)-32
- [x] One explicit mapping table in code from FORGE labels to `bed_boundary`, `conductive_fracture`, `resistive_fracture`, `induced_fracture`; unmapped labels raise or are reported, never silently dropped
- [x] Mapping table documented (in code docstring and `data/MANIFEST.md` or a docs page)
- [x] `configs/splits.yaml` drafted: fine-tune depth block of 16A, test = rest of 16A + all of 16B; **Steven approves before merge**
- [x] Unit tests on a tiny picks fixture

## Notes / handoff
Done, but **`configs/splits.yaml` is still marked DRAFT and needs Steven's
approval** before any training run uses it. A test asserts the DRAFT marker is
still there, so it cannot be forgotten.

Three new modules:

- `dipnet/io/las.py` - a focused LAS 3.0 reader. `lasio` was not used: these
  files are LAS 3.0 with a quoted string column (`Type`), which is outside what
  LAS 2.0 readers expect. Wrapped data is rejected rather than mis-parsed.
- `dipnet/io/picks.py` - both loaders, the `LABEL_MAP` table, `Pick`,
  `PickTable`. A pick converts to a `ge_contract.UncertaintyRecord` and to a
  `dipnet.geometry.Plane`, so expert and predicted picks compare directly.
- `docs/pick-conventions.md` - the evidence for every convention decision.

Loaded: 893 usable picks for 16A (1681.5-3310.2 m MD), 2087 for 16B
(1906.3-3303.7 m). Depths converted from feet; nothing downstream sees feet.

**The orientation conventions are settled, not assumed.** 16B publishes both an
apparent and a true orientation plus hole deviation, so the convention is
provable: rotating the apparent pole (azimuth measured clockwise from highside)
into the earth frame reproduces the published `Azimuth` for all 2087 rows and
`Dip_TRU` for all 1913 natural fractures, to within 1e-4 degrees. 16A publishes
no such pair, but its raw `Azimuth` column reproduces 16B's induced-fracture
azimuth distribution, so the two wells share one convention. 16A's
`Dip Direction` column is ignored: it exists on only 48 of 985 rows and is
exactly `Azimuth + 90` on all of them. Full reasoning in
`docs/pick-conventions.md`.

Three findings that constrain what can be reported:

1. **Neither well has a single bed-boundary pick.** Both are in crystalline
   granite. `bed_boundary` is measurable on synthetic data only, and type
   accuracy on real data covers three of the four classes.
2. **16B has no resistive fractures** (1913 conductive, 174 induced), so that
   class is testable on 16A only.
3. **Induced picks carry a different quantity in 16B's apparent-dip column**
   (residuals 1-67 degrees, median 45; their `DipHeight` is null too, which
   fits - a vertical fracture has no finite sinusoid height). GE-0010 must not
   draw induced picks from the apparent pair. A test asserts the residuals stay
   large so a future revision of the log would be noticed.

Excluded labels: `True Vertical Feature` (89, dips 88-90 with no stated origin)
and `Fault` (3). Both are counted and logged, never silently dropped; an
unrecognised label raises.

Fine-tune block choice: 1800-1900 m of 16A. It is the only 100 m block where
all three observed classes are well represented (17 conductive, 23 resistive,
14 induced), and it is away from both ends of the log. Nested prefixes
(1810/1825/1850/1900) give the label-efficiency curve of experiment 5, and each
one is non-empty. That block is excluded from the test set.

Fixtures for CI: `16a_picks_sample.xlsx` (6 rows, one per label) and
`16b_picks_head.las` (9 rows, full header). Real-data tests are marked and skip
when the datasets are absent. Note this covers part of GE-0011 for picks; the
image fixtures still need the gated DLIS download.
