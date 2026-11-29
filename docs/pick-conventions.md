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

**Well 58-32 (MU-ESW1)** — `University_of_Utah_MU_ESW1_FMI_HD_2226_7550ft_Dip_1stRun_Final.las`,
2,353 rows over 2229-7544 ft, LAS. Loaded since GE-0070; until then it sat in
`configs/data.yaml` as a required file nobody read. Relevant curves: `TDEP`
(ft), `Azimuth` and `Dip_TRU` (dega), `FMI_STAT_Azimuth` and
`FMI_STAT_Dip_APP` (dega), `HAzi`/`HDev` (deg), `AvgCali` (in), `Type`.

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

## 58-32: the same proof, a different azimuth reference

58-32 publishes the same four quantities as 16B under other names, so the same
test applies - and the 16B reading fails it. Taking `FMI_STAT_Azimuth` as
clockwise from highside misses the published `Azimuth` by a median of 51 to
115 degrees depending on class (95 for the commonest): no better than a random
angle, whose expected miss is 90.

Taking it as clockwise from **geographic north** instead, and moving it to
highside by subtracting `HAzi`, the standard rotation reproduces the published
true pair:

* Median residual under 0.003 degrees, in dip and in azimuth, for every
  natural class.
* 2,071 of the 2,074 natural picks within half a degree. The three outside it
  are steep, 75 to 81 degrees, with dip residuals of 0.5 to 5 degrees.
* Reversing the subtraction (`HAzi` minus the apparent azimuth) keeps the dips
  and loses the azimuths again, which rules out a handedness flip.

The reproduction is looser than 16B's 1e-4 degrees. The hole is nearly vertical
(0 to 9 degrees of deviation) and steep planes in a near-vertical hole are
where a small survey difference moves the answer most, but that is a
likelihood, not something this log lets us check. The fixture test holds the
committed rows to 0.01 degrees and the real-data test holds 99.8% of the log to
half a degree.

The loader stores the apparent azimuth **already converted to highside**, so
`Pick.apparent_azimuth_deg` means the same thing on every well. The 279
`Tensile_Induced_Fracture` picks repeat 16B's exception: their apparent dip
misses by a median of 13 degrees, so only their true pair is usable.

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

**That frame is the earth frame, and nothing a model predicts is in it.** Both
loaders hand back geological attitudes. A model reading an unrolled image
measures dip from a sinusoid's amplitude and azimuth from its phase, which is
the borehole frame, and 16A is deviated about 68 degrees: over the fixture
window the two differ by a median of 75 degrees. So a predicted pick and a
loaded pick are not comparable as they stand, and anything that scores one
against the other has to rotate the published side first with
`dipnet.eval.alignment.to_borehole_frame`. Skipping that step reads as roughly
chance however good the predictions are, which is how it survived unnoticed
into a nightly gate (GE-0028). A run records which frame it measured in, and
`docs/results.md` prints it in a column.

## What the image gate settled, and what it did not

The alignment check (experiment 2, `docs/results.md`) drew these picks as
sinusoids over the real processed 16A image, and the azimuth sweep that
followed it (experiment 4) asked what that image's azimuth axis is measured
from. Two things came out of the pair.

**Depths line up; no shift is applied.** Conductive picks land on anomalously
conductive pixels and resistive picks on anomalously resistive ones, at a
depth shift indistinguishable from zero (t = +3.8 over 286 picks). The pick
log and the image share a depth reference, so neither loader applies a
correction.

**The azimuth convention is still unconfirmed by the image, and GE-0026
established why.** Turning each sinusoid half a turn - which keeps every depth
the trace passes through and changes only which way it faces - scores the same.
GE-0026 swept the whole turn instead (experiment 4, `docs/results.md`), for
every candidate reading of the image's azimuth axis, and the answer is still
no. The detail is worth carrying, because three of the four things that looked
like loose ends are now closed and the one that is left is a different problem.

*The original control was not a control.* It rotates by exactly 180 degrees,
and over the picked interval of 16A the logged relative bearing `TBEI_RB` runs
148 to 234 degrees, a median of 188. So "half a turn" is, to within 8 degrees,
the rotation between a highside-referenced axis and a tool-referenced one: if
the image is one and the reader assumes the other, a flat result is what
*success* looks like. That ambiguity is resolved - neither reading is
supported - but it was never evidence either way.

*The file does not say.* The processed deliverable carries `BOREHOLE_AZIMUTH`,
`BOREHOLE_DEVIATION` and `TBEI_RB`, so it holds everything needed to orient an
image, but no parameter records which was applied. The only orientation knobs
in it are `TBEI_ROTATE = No` and `RB_OFFSET = 0`.

*A reference is not a constant offset.* An image is drawn by angle around the
hole axis; a compass bearing is a horizontal projection. At 69 degrees of
deviation the two drift apart by up to 27 degrees over a turn, so "north" is a
non-linear map from column to angle rather than a rotation of "highside".
`dipnet.eval.azimuth.radial_angles_deg` is the one place that knows the
difference, and any overlay or reader that needs it should go through there.

*A sharper measurement does not rescue it, and says what the signal was.* A
matched filter - the trace band minus two flanking bands - beats the boxcar on
synthetic strips and removes every apparent peak on the real image. That is
diagnostic rather than disappointing: the boxcar's contrast was a depth
pedestal. These picks' depths are confirmed, and a trace through the right
depth collects the disturbed rock around it whichever way it faces, so every
offset scores positively and a peak can sit on that pedestal without meaning
anything about azimuth.

*The picks do not agree with each other.* The statistic that settles it is
search-free: take the offset each pick prefers on its own, from its first
harmonic, which has no constant term and so no pedestal to stand on, and ask
whether they concentrate. The best agreement of any candidate is 0.11 against
the 0.06 expected from picks carrying no azimuthal information at all, and no
Rayleigh p clears the 0.01 threshold - the best is 0.02, which is a factor of
two away rather than orders. What fails decisively is the t bar: the best
candidate reaches a searched t of +2.7 against the +4 required, with its
held-out halves around zero. The same sweep recovers a planted
rotation and the handedness on synthetic strips, so this is the image or the
picks, not the measurement.

So everything above still rests on the 16B log's internal consistency, which
is strong evidence but is not the image. The reader's `azimuth_reference` for
the 16A image stays `unknown` - now as a measured conclusion rather than an
open question - and no orientation number may be reported as validated against
the image. **Nothing downstream should change on account of this**: the
orientation numbers themselves remain reportable, because they are measured
against the published picks, which is what MVP.md section 6.5 asks for. It is
only the claim "the picks are drawn correctly on the image" that is still
unearned, and GE-0026 has established that it cannot be earned from these
picks on this image by this family of measurements.

What would move it, for whoever picks this up: the scored dips are 20 to 70
degrees, which is the gate `configs/alignment.yaml` sets (`min_dip_deg`,
`max_dip_deg`) and not a property of the well - a third of 16A's usable picks
are steeper than 70 degrees and excluded by it (from the published log, via
`dipnet.io.picks`, so it is one command to check). That gate is two-sided for
two different reasons, and both of them cut away the traces that carry azimuth
best: a trace flatter than 20 degrees is nearly a straight line and has almost
no phase to measure, while one steeper than 70 has an amplitude taller than the
scoring window, so only a fragment of the sinusoid is visible and a fragment
constrains phase poorly. What is left is the middle of the log, and the
excluded picks are systematically steeper than it, so the test ran on an
unrepresentative and middling slice. A measurement built on the near-vertical
features instead - or on
16B, once an image product for it is located - is a different experiment rather
than a sharper version of this one.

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
| `Conductive_Part_Resistive_Fracture` | 58-32 | 1,878 | `conductive_fracture` |
| `Conductive_Continuous_Fracture` | 58-32 | 35 | `conductive_fracture` |
| `Resistive_Continuous_Fracture` | 58-32 | 49 | `resistive_fracture` |
| `Tensile_Induced_Fracture` | 58-32 | 279 | `induced_fracture` |
| `Bed_Boundary` | 58-32 | 71 | `bed_boundary` |
| `MicroFault` | 58-32 | 23 | excluded |
| `Fault` | 58-32 | 18 | excluded |

Exclusions are counted and reported, never silently dropped, and a label not in
the table raises rather than defaulting to anything.

* `True Vertical Feature` — dips of 88 to 90 degrees with no stated origin.
  Natural, drilling-induced and tool artefact are all plausible, and the log
  does not say. Calling them `induced_fracture` would be inventing a label.
* `Fault` — not one of the four classes. `MicroFault` likewise: a fault at
  any size is still a fault.
* `Conductive_Part_Resistive_Fracture` — the one judgement in the table, and
  the one that moves the most picks (1,878, 80% of 58-32). It describes a
  fracture conductive along part of its trace and resistive along the rest,
  which is what a partly healed or partly mineralised fracture looks like. It
  maps to `conductive_fracture` because the label names conductive first, as
  16A's `Partially Conductive Fracture` does and is mapped the same way. The
  alternative, `resistive_fracture`, would make 58-32 the project's main source
  of resistive labels on the strength of a qualifier. Underscores in published
  labels are read as spaces, so `Conductive_Continuous_Fracture` shares 16B's
  entry.

Two things follow for reporting:

1. **Neither 16A nor 16B contains a single bed-boundary pick.** Both are in
   crystalline granite, so there is no bedding to pick. MVP.md section 3's
   caveat is not a hedge, it is the data. **58-32 is the exception:** it
   publishes 71 `Bed_Boundary` picks, the project's only real bed-boundary
   labels, so `bed_boundary` becomes measurable on real data once a 58-32 image
   covers them (GE-0071).
2. **16B contains no resistive fractures either** — 1,913 conductive and 174
   induced. The resistive class is testable on 16A only.
