# Expert pick conventions in the FORGE logs

Written for GE-0009. The two published pick logs DipNet is scored against use
different formats, different column names and, as it turns out, the same
orientation convention — but neither file says so. Getting this wrong by 90 or
180 degrees would silently invalidate every orientation number the project
reports, so the reasoning is recorded here rather than left in a commit message.

The conclusions are implemented in `modules/dipnet/src/dipnet/io/picks.py` and
exercised by `modules/dipnet/tests/test_picks.py`.

## What the files contain

**Well 16A(78)-32** — `16A(78)-32 FMI_Handwerger reinterpretation_GDR upload.xlsx`,
985 rows, columns `MD`, `TVD` (feet), `Azimuth`, `Dip Direction`, `Dip`
(degrees), `Type`.

**Well 16B(78)-32** — `Univ of Utah Forge 16B-78-32 TBFMI T3 TOH 6252-10914 DIPS Mar25 REV.las`,
2,087 rows, LAS 3.0. Relevant curves: `MD` (ft), `Azimuth` (dega), `Dip_TRU`
(dega), `HAzi`/`HDev` (deg, hole azimuth and deviation), `AvgCali` (in),
`TBI_DYN_TOH_Final_Azimuth` and `TBI_DYN_TOH_Final_Dip_APP` (dega), `Type`.

## 16B: the convention is provable

The 16B log publishes both an apparent and a true orientation for every pick,
plus the hole deviation. That is enough to solve it outright.

Taking `TBI_DYN_TOH_Final_Dip_APP` as a dip relative to the borehole axis and
`TBI_DYN_TOH_Final_Azimuth` as its azimuth **measured clockwise from borehole
highside**, rotating the pole into the earth frame using `HDev` and `HAzi`
reproduces the published values to within **1e-4 degrees**:

* `Azimuth` is reproduced for **all 2,087 rows** (worst residual 0.000 degrees).
* `Dip_TRU` is reproduced for all **1,913 natural fractures** (worst 1e-4
  degrees).

The alternative reading — apparent azimuth already geographic — gives a median
dip residual of 14 degrees, which is not a convention mismatch so much as a
different quantity. One detail matters when checking this: the rotated pole has
to be folded into one hemisphere (take the upward one) before its azimuth is
read, or roughly a third of the rows come out 180 degrees off for no physical
reason.

### The induced picks are the exception

The 174 `Tensile Drilling Induced Fracture` rows do **not** satisfy the dip
relation: residuals run from 1 to 67 degrees, median 45. Their
`TBI_DYN_TOH_Final_DipHeight` is null as well, which is consistent — a vertical
fracture has no finite sinusoid height on an unrolled image — and the log
carries `Induced_Fracture_Omega_Angle_TOH` for them instead. So for induced
picks the apparent-dip column holds a different quantity, and only their true
dip and azimuth are usable. GE-0010 must not try to draw them from the
apparent pair. A test asserts these residuals stay large, so that if a future
revision of the log fixes the column, it is noticed rather than assumed.

So for 16B:

| Curve | Is |
|---|---|
| `Dip_TRU` | true dip from horizontal |
| `Azimuth` | true dip azimuth, clockwise from north |
| `TBI_DYN_TOH_Final_Dip_APP` | apparent dip, relative to the borehole axis |
| `TBI_DYN_TOH_Final_Azimuth` | apparent azimuth, clockwise from highside |

The apparent pair is what a feature's trace on the unrolled image actually
shows, so it is kept alongside the true pair rather than discarded.

## 16A: `Azimuth`, not `Dip Direction`

The 16A spreadsheet has two orientation columns, and they disagree:

* `Dip Direction` is populated on only **48 of 985** rows — all of them
  labelled `Conductive fracture`.
* On every one of those 48 rows, `Dip Direction` is **exactly `Azimuth + 90`**.
* `Azimuth` is populated on 982 rows (the 3 missing are the `Fault` picks).

A column present on 5 per cent of rows and mechanically derived from another
is not an independent measurement, so the question is only what `Azimuth`
itself means.

The drilling-induced fractures settle it. Tensile drilling-induced fractures
align with the present-day maximum horizontal stress, so they form one tight
near-vertical set, which appears as two opposite azimuth peaks. Binned at 30
degrees:

| | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16A induced, `Azimuth` | **144** | 20 | 3 | 0 | 4 | 39 | **120** | 2 | 1 | 0 | 0 | 0 |
| 16B induced, `Azimuth` | **103** | 3 | 0 | 0 | 0 | 17 | **51** | 0 | 0 | 0 | 0 | 0 |
| 16A induced, `Azimuth + 90` | 0 | 0 | 0 | **144** | 20 | 3 | 0 | 4 | 39 | **120** | 2 | 1 |

16A's raw `Azimuth` matches 16B's dip azimuth, where the convention is proved
above. Adding 90 moves it a quarter turn away from a well 500 m along the same
pad in the same stress field. So:

**16A `Azimuth` is the true dip azimuth. `Dip Direction` is ignored.**

The two wells are therefore loaded into one consistent frame, which is what
makes a cross-well test meaningful at all.

## Still to confirm at the GE-0010 gate

This is derived from the pick logs alone. The alignment check draws these picks
as sinusoids over the real FMI images, which tests the conclusion directly: a
90-degree azimuth error puts the deepest point of every sinusoid a quarter turn
from the feature it should sit on, and a 180-degree error puts it half a turn
away. If the overlay disagrees with what is written here, **the overlay wins**
and this document gets corrected.

The apparent/true distinction matters there too: the image shows apparent dip,
so drawing a true dip straight onto an image from a hole deviated 30 degrees
will not fit. 16B publishes both; 16A publishes only the true pair, so its
apparent values have to be computed from `HDev`/`HAzi`, which are in the well's
log set rather than the pick spreadsheet.

## Class mapping

`dipnet.io.picks.LABEL_MAP` is the single table. Published label to DipNet
class:

| Published label | Well | Count | DipNet class |
|---|---|---|---|
| `Conductive fracture` | 16A | 48 | `conductive_fracture` |
| `Partially Conductive Fracture` | 16A | 352 | `conductive_fracture` |
| `Resistive fracture` | 16A | 160 | `resistive_fracture` |
| `Induced fracture` | 16A | 333 | `induced_fracture` |
| `True Vertical Feature` | 16A | 89 | excluded |
| `Fault` | 16A | 3 | excluded |
| `Conductive Continuous Fracture` | 16B | 1,682 | `conductive_fracture` |
| `Conductive Non-Continuous Fracture` | 16B | 231 | `conductive_fracture` |
| `Tensile Drilling Induced Fracture` | 16B | 174 | `induced_fracture` |

Exclusions are counted and reported, never silently dropped, and a label not in
the table raises rather than defaulting to anything.

* `True Vertical Feature` — dips of 88 to 90 degrees with no stated origin.
  Natural, drilling-induced and tool artefact are all plausible, and the log
  does not say. Calling them `induced_fracture` would be inventing a label.
* `Fault` — not one of the four classes.

Two things follow for reporting:

1. **Neither well contains a single bed-boundary pick.** Both are in
   crystalline granite, so there is no bedding to pick. MVP.md section 3's
   caveat is not a hedge, it is the data: type accuracy on real data can only
   be reported over three of the four classes, and `bed_boundary` performance
   is measurable on synthetic data only.
2. **16B contains no resistive fractures either** — 1,913 conductive and 174
   induced. The resistive class is testable on 16A only.
