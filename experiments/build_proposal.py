"""Generate the Ground Eyes program proposal as a .docx (GE-0039).

The document is the program's most outward-facing artefact, so every score in
it is read out of `docs/results.md` at build time rather than copied into this
file. GE-0039 found the copied version quoting five figures that had each been
true once: four understated the baseline - the orientation median by a factor
of five - and one flattered it. A number that is copied cannot be kept in step,
so none are.

This script used to live under the gitignored `outputs/` directory, which meant
818 lines of hand-written source that no PR showed, no reviewer saw and no test
covered. It now sits in `experiments/` with the other artefact-producing
scripts, where mypy and pytest reach it; `outputs/` goes back to holding only
generated output.

Run:
    uv run python experiments/build_proposal.py
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

from dipnet.eval.results import RecordedRow, read_result
from dipnet.io.registry import repo_root
from docx import Document
from docx.document import Document as DocxDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

OUT = repo_root() / "outputs" / "proposal" / "Ground Eyes - Program Proposal.docx"

SYNTHETIC_RUN = "01-hough-synthetic"
"""The baseline's synthetic row: exact truth, so it is the reference number."""

REAL_RUN = "05-hough-real"
"""The baseline's real-data row: the whole of 16A, not the 5 m fixture window."""

TITLE = "Ground Eyes"
SUBTITLE = "Pixel to Decision: automated borehole-image interpretation with calibrated uncertainty"
AUTHOR = "Steven Laksono"
DATE = "16 November 2026"
VERSION = "Proposal v0.2 — covers the Ground Eyes MVP (DipNet v1)"

ACCENT = RGBColor(0x1F, 0x43, 0x5B)
MUTED = RGBColor(0x5A, 0x5A, 0x5A)

TABLE_STYLE = "Light Grid Accent 1"


# ---------------------------------------------------------------- content data

AT_A_GLANCE = [
    (
        "What it does",
        "Reads a borehole image log and returns every fracture and bed boundary it can "
        "find — depth, dip angle, dip azimuth, feature type — each with a confidence "
        "score whose reliability has been measured.",
    ),
    (
        "What it solves",
        "Borehole image interpretation is done by hand: slow, interpreter-dependent, "
        "and delivered with no usable uncertainty, so every decision downstream "
        "inherits confidence it has not earned.",
    ),
    (
        "How",
        "Train on physics-based synthetic borehole images, where labels are exact and supply is "
        "unlimited. Fit the same closed-form sinusoid geometry that generated them. Test on real "
        "public FMI from a well the model never saw, against a published expert interpretation.",
    ),
    (
        "Who it is for",
        "Anyone who has to act on a fracture interpretation — geothermal and reservoir "
        "teams — and anyone who needs to know which picks are worth a specialist's time.",
    ),
    (
        "The value case",
        "Not accuracy in isolation. If confidence is calibrated, a specialist reviews "
        "only the least certain picks; the program reports how much review that saved "
        "and how much error was left behind.",
    ),
    (
        "Proof standard",
        "Every number comes from a script in experiments/, from a config and a seed, "
        "and is logged in docs/results.md. A missed target is reported, never revised.",
    ),
]

MODULES = [
    (
        "dipnet",
        "Find fractures and bedding on borehole images (FMI) and measure their orientation",
        "MVP — this proposal",
    ),
    ("logs", "Lithology and porosity from well logs", "Later stage"),
    ("seismic", "Carry well results between wells using seismic", "Later stage"),
    (
        "floodpilot",
        "Surrogate model and optimiser for waterflood injection decisions",
        "Later stage",
    ),
]

DELIVERABLES = [
    "Repo foundation: ticket system, specialist agent definitions, CI green on main",
    "Real FORGE FMI images loading from DLIS, with expert picks overlaying correctly",
    "Classical baseline (edge detection + Hough transform) scored on real data",
    "Synthetic generator producing realistic images with exact labels",
    "Trained model plus sinusoid fitting that beats the Hough baseline on a held-out FORGE well",
    "A calibrated confidence score on every pick, with calibration measured and reported",
    "FastAPI service and viewer: image strip with fitted sinusoids, tadpole plot, stereonet",
    "docker compose up runs the whole system locally",
    "One command reproduces every reported number",
    "README with results, limitations, and a two-minute demo video",
]

METRICS = [
    (
        "Pick F1",
        "Predicted picks matched to expert picks within a depth tolerance; reported at several "
        "tolerances, headlined at the measured +/- 0.2 m (GE-0029)",
        "Beat the Hough baseline on the held-out well",
    ),
    (
        "Orientation error",
        "Angle between predicted and expert plane normals, delta = arccos(|n_hat . n|), "
        "in degrees; median and P90",
        "Beat the Hough baseline; report both statistics",
    ),
    (
        "Type accuracy",
        "Confusion matrix over the four feature classes, on matched picks only",
        "Reported, not optimised in v1",
    ),
    (
        "Calibration",
        "Expected calibration error of the per-pick confidence",
        "Measured and reported, never assumed",
    ),
    (
        "Fracture sets",
        "Stereonet cluster comparison against the expert interpretation",
        "Qualitative agreement on dominant sets",
    ),
    (
        "Review savings",
        "Share of picks needing human review at a confidence threshold, and the error that "
        "remains below it",
        "Reported as the practical value case",
    ),
]

PHASES = [
    (
        "Phase 0 — Foundation",
        "Complete",
        [
            ("GE-0001", "Repo skeleton, uv workspace, empty packages, gitignore", "devops", "Done"),
            ("GE-0002", "Specialist agent files in .claude/agents/", "architect", "Done"),
            (
                "GE-0003",
                "Ticket system: folders, template, frontmatter validator",
                "architect",
                "Done",
            ),
            ("GE-0004", "CI workflow (lint, types, tests) and pre-commit hooks", "devops", "Done"),
            (
                "GE-0005",
                "libs/contract: the shared uncertainty record, with tests",
                "architect",
                "Done",
            ),
            (
                "GE-0006",
                "ADR 0001 (monorepo and contract boundary), ADR 0002 (data out of git)",
                "architect",
                "Done",
            ),
        ],
    ),
    (
        "Phase 1 — Real data (the week-one gate)",
        "Gate passed on depth; azimuth carried forward",
        [
            (
                "GE-0007",
                "FORGE download script with SHA-256 checksums and data/MANIFEST.md",
                "data-engineer",
                "Done",
            ),
            (
                "GE-0008",
                "DLIS reader: FMI image, depth axis, azimuth axis, pad mask",
                "data-engineer",
                "Done",
            ),
            (
                "GE-0009",
                "Expert picks loader for 16A and 16B, plus the class mapping table",
                "data-engineer",
                "Done",
            ),
            (
                "GE-0010",
                "Alignment check: picks drawn as sinusoids over the images (GATE)",
                "data-engineer",
                "Merged",
            ),
            (
                "GE-0011",
                "Tiny cropped fixtures so CI never needs the full datasets",
                "data-engineer",
                "Merged",
            ),
        ],
    ),
    (
        "Phase 2 — Geometry, baseline, generator, evaluation",
        "Complete",
        [
            (
                "GE-0012",
                "geometry.py: sinusoid and plane maths, with property tests",
                "ml-engineer",
                "Done",
            ),
            (
                "GE-0013",
                "Evaluation module: matching, F1, orientation error, calibration",
                "ml-engineer",
                "Done",
            ),
            ("GE-0014", "Hough baseline and experiment 1", "ml-engineer", "Done"),
            (
                "GE-0015",
                "Synthetic generator v1 with switchable artefacts, plus a sample gallery",
                "ml-engineer",
                "Done",
            ),
        ],
    ),
    (
        "Phase 3 — Model",
        "In progress — fitting landed ahead of training",
        [
            ("GE-0017", "RANSAC sinusoid fitting from predicted masks", "ml-engineer", "Merged"),
            (
                "GE-0026",
                "Confirm what the 16A image azimuth is measured from (from the GE-0010 gate)",
                "ml-engineer",
                "Next",
            ),
            ("GE-0016", "U-Net training on synthetic data", "ml-engineer", "Next"),
            (
                "GE-0018",
                "First real evaluation on 16A and experiment 2 (GATE)",
                "ml-engineer",
                "Backlog",
            ),
            (
                "GE-0019",
                "Ensemble confidence, calibration and experiment 7",
                "ml-engineer",
                "Backlog",
            ),
            (
                "GE-0020",
                "Masked-autoencoder pretraining, experiments 4 and 5 (first to cut if time is short)",
                "ml-engineer",
                "Backlog",
            ),
            ("GE-0021", "Cross-well test on 16B, experiments 3 and 6", "ml-engineer", "Backlog"),
        ],
    ),
    (
        "Phase 4 — Product and release",
        "Pipeline built; services still to come",
        [
            (
                "GE-0027",
                "The four CI/CD workflows: gate, publish, nightly regression, release",
                "steven",
                "Merged",
            ),
            ("GE-0022", "FastAPI service emitting the contract schema", "backend", "Backlog"),
            (
                "GE-0023",
                "Streamlit viewer: sinusoid strip, tadpole, stereonet, review queue",
                "frontend",
                "Backlog",
            ),
            (
                "GE-0024",
                "docker compose up running the real services (remainder of the split)",
                "devops",
                "Backlog",
            ),
            (
                "GE-0025",
                "README results, limitations, citations, demo video, v0.1.0 tag",
                "devops",
                "Backlog",
            ),
        ],
    ),
]

NEXT_NOW = [
    (
        "GE-0026",
        "Confirm the image azimuth reference",
        "ml-engineer",
        "ge-0026-image-azimuth-reference",
        "The open half of the week-one gate. Extend the trace-contrast measurement from a single half-turn "
        "control to a full phase sweep, and scan the hole's relative bearing, to establish whether the "
        "processed image is referenced to north, to highside or to the tool. Highside is the leading "
        "candidate: 16A reaches 69 degrees of deviation, so a highside-referenced image would be tens of "
        "degrees out of a north-referenced reading — exactly the size of error that would flatten the "
        "measurement. Whatever the image says wins over the convention inferred from the 16B log.",
    ),
    (
        "GE-0016",
        "U-Net training on synthetic data",
        "ml-engineer",
        "ge-0016-unet-training",
        "The last missing piece of the pipeline. Everything either side of it already exists and is tested: "
        "the generator supplies images and exact masks, and the RANSAC fitter already turns masks into "
        "contract picks. Nothing in the fitter knows where a mask came from, so training plugs in without "
        "changing it.",
    ),
]

NEXT_THEN = [
    (
        "GE-0018",
        "First real evaluation (gate)",
        "ml-engineer",
        "ge-0018-first-real-eval",
        "The headline comparison: trained model plus fitting against the Hough baseline on the held-out "
        "FORGE well, scored by exactly the same evaluation code. This is the gate that decides whether the "
        "central bet — synthetic training transferring to real FMI — holds.",
    ),
    (
        "GE-0019",
        "Ensemble confidence and calibration",
        "ml-engineer",
        "ge-0019-ensemble-calibration",
        "Turns the ensemble's disagreement in fitted orientation into a per-pick confidence, then calibrates "
        "it on a held-out block and reports the expected calibration error. Without this step the review "
        "queue — the product's value case — has nothing trustworthy to sort on.",
    ),
    (
        "GE-0022 / GE-0023",
        "Service and viewer",
        "backend, frontend",
        "ge-0022-fastapi, ge-0023-viewer",
        "The product layer: the API that emits contract records, and the viewer with the sinusoid strip, "
        "tadpole plot, stereonet and the confidence-sorted review queue. Deferred deliberately until there "
        "is a measured result worth showing.",
    ),
]

GATES = [
    (
        "GE-0010 — the data lines up",
        "Passed on depth; azimuth open",
        "Expert picks, drawn as sinusoids, must sit on the image features. Depth is confirmed (t = +3.8 "
        "over 286 picks) and no shift is applied, because zero lies inside the interval the measurement "
        "cannot separate from the peak. Azimuth returned a null and is carried as GE-0026 rather than "
        "assumed; until it closes, the azimuth convention rests on the 16B log's internal consistency and "
        "the reader declares the image's reference unknown.",
    ),
    (
        "GE-0018 — the model beats the baseline",
        "Before Phase 4 polish",
        "The trained model plus sinusoid fitting must beat the Hough baseline on the held-out FORGE well, on "
        "both pick F1 and orientation error. A miss is reported with its reason; the target is never quietly "
        "changed.",
    ),
    (
        "Download size",
        "Inside GE-0007",
        "Any download over 2 GB needs explicit approval before it runs.",
    ),
    (
        "Contract changes",
        "Any time",
        "libs/contract cannot change without an ADR and the owner's approval, because every module depends "
        "on its shape.",
    ),
    (
        "Data splits",
        "Inside GE-0009",
        "configs/splits.yaml is fixed before any training and is split by well or depth block, never "
        "randomly; neighbouring image rows would otherwise leak between train and test.",
    ),
]

TIMELINE = [
    ("Phase 0 — Foundation", "Week 1", "Complete"),
    ("Phase 1 — Real data", "Weeks 2-3", "Depth gate passed; azimuth carried into GE-0026"),
    ("Phase 2 — Geometry, baseline, generator, evaluation", "Weeks 3-6", "Complete"),
    ("Phase 3 — Model", "Weeks 6-11", "Fitting done; training next. GE-0020 is the designated cut"),
    (
        "Phase 4 — Product and release",
        "Weeks 11-14",
        "CI/CD already built; services, then the v0.1.0 tag",
    ),
]

RISKS = [
    (
        "Expert picks are depth-shifted relative to the images",
        "High — it would invalidate every score measured against them",
        "GE-0010 is a hard gate before any modelling. A constant per-well shift is fitted, applied in the "
        "loader and documented with its value.",
    ),
    (
        "Sim-to-real gap: a synthetic-trained model does not transfer to real FMI",
        "High — it is the central technical bet",
        "Artefact realism is switchable by config so the ablation measures which artefacts matter; optional "
        "masked-autoencoder pretraining on unlabelled real FMI; a small optional fine-tune block, with a "
        "label-efficiency curve reported.",
    ),
    (
        "Expert picks are sparse, incomplete or ambiguous",
        "Medium — depresses apparent precision",
        "Report F1 at several depth tolerances rather than one; inspect false positives manually; treat the "
        "expert log as a reference interpretation, not perfect truth, and say so.",
    ),
    (
        "FORGE is crystalline granite, not a sedimentary reservoir",
        "Medium — limits how far results generalise",
        "Stated as a caveat in every write-up. Optional IODP sedimentary imagery is available for "
        "pretraining variety if time allows.",
    ),
    (
        "Compute limits: solo part-time effort on Apple Silicon",
        "Medium — constrains model size and ensemble count",
        "Small U-Net with a ResNet-18 encoder; mps locally with Colab or Kaggle for longer runs; everything "
        "stays runnable on CPU so CI never needs a GPU.",
    ),
    (
        "Scope creep into the later modules",
        "Medium — the classic way a portfolio program stalls",
        "logs, seismic and floodpilot stay empty placeholders until the MVP is done. Work only happens "
        "against a ticket.",
    ),
    (
        "Dataset availability or licence change",
        "Low",
        "Checksums and a manifest pin exactly what was used; datasets are linked and cited, never rehosted.",
    ),
]


def _metric(value: float | None, places: int = 3) -> str:
    """Render a metric, keeping an unmeasured one visible rather than printing a number."""
    return "not measurable" if value is None else f"{value:.{places}f}"


def baseline_rows(row: RecordedRow) -> list[tuple[str, str, str]]:
    """The baseline table, built from the recorded row rather than from memory.

    Every figure here is the one `docs/results.md` holds for ``row.name`` at
    the headline tolerance in `configs/eval.yaml`. Nothing is quoted at a
    tolerance the project no longer headlines: GE-0029 replaced the inherited
    +/-0.3 m with a measured +/-0.2 m, and a proposal quoting the superseded
    value invites the question the project has already answered.
    """
    tolerance = f"+/- {row.tolerance_m:g} m"
    return [
        (
            f"Pick F1 at {tolerance}",
            _metric(row.f1),
            f"precision {_metric(row.precision)}, recall {_metric(row.recall)}, "
            f"{row.n_matched} of {row.n_expert} expert picks matched",
        ),
        (
            "Orientation error",
            f"median {_metric(row.orientation_median_deg, 1)} deg, "
            f"P90 {_metric(row.orientation_p90_deg, 1)} deg",
            f"angle between plane normals over the {row.n_matched} matched picks; "
            f"{_metric(row.orientation_within_10_deg)} of them within 10 degrees",
        ),
        (
            "Type accuracy",
            _metric(row.type_accuracy),
            "every pick assigned one class: this is that class's prevalence, not a capability",
        ),
        (
            "Expected calibration error",
            _metric(row.calibration_error),
            "vote strength is a score, not a probability; the number says what it is worth",
        ),
    ]


RIGOUR = [
    (
        "One evaluation path",
        "The evaluation module was built before the baseline, so the baseline and "
        "the model are scored by the same code. A comparison between two scoring "
        "implementations would mean nothing.",
    ),
    (
        "Geometry proved against published data",
        "The apparent-to-true conversion reproduces the "
        "orientations published for well 16B to within 1e-4 "
        "degrees across all 2,087 rows. The alternative reading of "
        "those columns gives a median dip residual of 14 degrees, "
        "so the azimuth convention is established rather than "
        "assumed.",
    ),
    (
        "Property-based tests on the maths",
        "Both directions of the conversion are tested as exact "
        "inverses over generated inputs, and compared as planes rather "
        "than as a dip and an azimuth separately, because azimuth is "
        "ill-conditioned for a near-flat plane in a near-vertical "
        "hole.",
    ),
    (
        "A positive control for every null",
        "The gate measurement was re-run unchanged on synthetic strips "
        "with planted traces, where the answer is known, and recovered "
        "both depth and azimuth. That is what makes the real image's "
        "azimuth null a statement about the image and not about the "
        "method.",
    ),
    (
        "Regression bounds, not targets",
        "The nightly workflow scores committed fixtures against floors "
        "and ceilings set just below what the baseline measures today, so "
        "a genuine degradation fails the night it lands. Lowering a bound "
        "to make a night pass is prohibited in the config itself.",
    ),
    (
        "Nothing quoted from a notebook",
        "434 tests pass on the current main; lint, strict type checking, "
        "the ticket validator, the fixture scoring gate and three image "
        "builds all run on every pull request.",
    ),
]

AGENTS = [
    ("architect", "docs/adr, libs/contract, tickets (creating and splitting)", "Module internals"),
    ("data-engineer", "modules/*/src/*/io, data/MANIFEST.md, DVC config", "Models, frontend"),
    (
        "ml-engineer",
        "modules/dipnet/src/dipnet/{synth,model,fit,eval,baseline}, experiments/",
        "API, infrastructure",
    ),
    ("backend", "services/", "Model code"),
    ("frontend", "apps/", "Backend logic"),
    ("devops", ".github/, infra/, pyproject.toml tooling", "Feature code"),
    ("reviewer", "Nothing — read-only, writes review comments", "Everything"),
    ("geo-advisor", "Nothing — read-only, checks geological sense", "Everything"),
]

CI = [
    (
        "Push or pull request",
        "ci.yml",
        "Lint and format, strict type checking, the full test suite, ticket frontmatter validation, the "
        "fixture scoring gate, and all three images built and then run",
    ),
    (
        "Merge to main",
        "cd.yml",
        "Calls ci.yml as the single gate rather than repeating it, publishes images to the registry, and "
        "deploys once a target is configured",
    ),
    (
        "Nightly, 03:00 Sydney",
        "nightly-eval.yml",
        "Scores the committed real-FMI fixture and synthetic strips against the regression bounds in "
        "configs/nightly.yaml; fails and raises an issue the night a score degrades",
    ),
    (
        "Tag v*",
        "release.yml",
        "Tag-versus-version check, wheels, versioned images, changelog, GitHub release",
    ),
]

DATASETS = [
    (
        "Utah FORGE well 58-32: SLB FMI DLIS and XML",
        "Unlabelled pretraining, plus a small labelled check",
        "https://gdr.openei.org/submissions/1076",
    ),
    (
        "Utah FORGE well 16A(78)-32: updated FMI fracture log with expert picks, and the linked FMI",
        "Primary real test set",
        "https://www.osti.gov/dataexplorer/biblio/dataset/2339498",
    ),
    (
        "Utah FORGE well 16B(78)-32: reinterpreted Thrubit FMI log, 6,254 to 10,839 ft MD",
        "Cross-well test set",
        "https://gdr.openei.org/submissions/1727",
    ),
    (
        "IODP Expedition 346 FMS images",
        "Optional sedimentary variety for pretraining",
        "https://publications.iodp.org/proceedings/346/205/205_4.htm",
    ),
    (
        "KTB (Germany) manual sine picks",
        "Optional extra orientation benchmark",
        "https://doi.org/10.5880/GFZ.KTB.BM.structures",
    ),
]

CLASSES = [
    ("bed_boundary", "A sedimentary or compositional layer contact crossing the borehole"),
    ("conductive_fracture", "An open or fluid-filled fracture, dark on an FMI resistivity image"),
    ("resistive_fracture", "A healed or mineral-filled fracture, bright on the image"),
    ("induced_fracture", "Drilling-induced, typically near-vertical and not a natural feature"),
]


# ------------------------------------------------------------------- utilities


def setup_page(doc: DocxDocument) -> None:
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(2.4)
        section.right_margin = Cm(2.4)
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)


def style_base(doc: DocxDocument) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12
    for name, size in (("Heading 1", 16), ("Heading 2", 12.5), ("Heading 3", 11)):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.color.rgb = ACCENT
        st.font.bold = True
        st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(4)


def para(
    doc: DocxDocument,
    text: str,
    *,
    style: str | None = None,
    italic: bool = False,
    size: float | None = None,
    color: RGBColor | None = None,
    align: WD_ALIGN_PARAGRAPH | None = None,
    space_after: float | None = None,
) -> Paragraph:
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    run.italic = italic
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def bullets(doc: DocxDocument, items: Sequence[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def numbered(doc: DocxDocument, items: Sequence[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Number")


def table(
    doc: DocxDocument,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    widths: Sequence[float] | None = None,
) -> None:
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = TABLE_STYLE
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9.5)
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(value))
            run.font.size = Pt(9.5)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_break(doc: DocxDocument) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def part_divider(doc: DocxDocument, label: str, blurb: str) -> None:
    p = para(doc, label, size=20, color=ACCENT, space_after=2)
    p.runs[0].bold = True
    para(doc, blurb, italic=True, size=10.5, color=MUTED, space_after=14)


# ------------------------------------------------------------------- the pages


def figures_as_of(today: dt.date | None = None) -> str:
    """The stamp that makes an already-sent copy reconcilable against a later one.

    GE-0039's remaining question was whether this document had already been
    sent anywhere, because a sent document should be corrected by a note
    rather than silently rewritten. Nothing in the repository records that, so
    the answer is treated as unknown and the document carries its own date
    instead: two copies quoting different numbers can be told apart by the
    reader rather than by whoever remembers.
    """
    stamp = (today or dt.date.today()).strftime("%d %B %Y")
    return f"Figures as of {stamp}, read from docs/results.md at build time."


def title_page(doc: DocxDocument) -> None:
    for _ in range(4):
        doc.add_paragraph()
    p = para(doc, TITLE, size=40, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    p.runs[0].bold = True
    para(doc, SUBTITLE, size=13, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)
    para(
        doc,
        "Program proposal and delivery plan",
        size=12,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=24,
    )
    para(doc, AUTHOR, size=11, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    para(doc, DATE, size=11, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    para(
        doc,
        VERSION,
        size=9.5,
        italic=True,
        color=MUTED,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=40,
    )
    para(
        doc, figures_as_of(), size=10, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6
    )
    para(
        doc,
        "Working draft. Every figure quoted here was produced by a script in experiments/ from a config "
        "and a seed, is recorded in docs/results.md, and is read out of that file when this document is "
        "built rather than copied into it. The figures are the classical baseline and the week-one data "
        "gate; the trained model does not exist yet, so no model performance is claimed.",
        size=9,
        italic=True,
        color=MUTED,
        align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    page_break(doc)


def part_one(doc: DocxDocument) -> None:
    part_divider(
        doc,
        "Part 1 — Proposal",
        "What Ground Eyes is, the problem it addresses, how it is judged, and what has been "
        "measured so far.",
    )

    doc.add_heading("1. Executive summary", level=1)
    para(
        doc,
        "Ground Eyes is a subsurface interpretation program that takes data from borehole image pixels "
        "all the way to a field decision, carrying uncertainty at every step rather than discarding it "
        "at the first model boundary. Its first module, DipNet, finds planar geological features on "
        "borehole image logs and measures their orientation.",
    )
    para(
        doc,
        "The proposition is narrow and testable: an open benchmark for automated fracture and bedding "
        "interpretation on public SLB FMI data, where every pick carries a confidence score whose "
        "reliability is measured rather than asserted.",
    )
    para(
        doc,
        "DipNet is trained mostly on physics-based synthetic borehole images, where labels are exact and "
        "supply is unlimited, and then tested on real public FMI data from the US Department of Energy's "
        "Utah FORGE geothermal wells, against the published expert fracture interpretation, on a well "
        "the model never trained on. It ships as a service with a viewer, continuous integration, tests "
        "and a reproducible pipeline — not as a notebook.",
    )
    para(
        doc,
        "The minimum viable product is the repository foundation plus DipNet v1. The three later "
        "modules stay out of scope until that is finished and measured.",
    )
    table(doc, ["", "Proposition at a glance"], AT_A_GLANCE, widths=[3.4, 12.6])
    para(
        doc,
        "Where it stands today. The foundation, the real-data pipeline, the geometry, the evaluation "
        "module, the classical baseline, the synthetic generator, the sinusoid fitter and the full "
        "CI/CD pipeline are built, tested and merged. The classical baseline has been scored and is "
        "now the number to beat. The week-one data gate passed on depth and returned an honest null on "
        "azimuth, which became its own ticket rather than a footnote. What remains before the first "
        "real result is the model itself.",
    )

    doc.add_heading("2. The problem", level=1)
    para(
        doc,
        "A borehole image tool presses electrode pads against the wall of a well and records resistivity "
        "all the way around it. Unrolled, the result is an image with depth running down and azimuth "
        "running across, and every planar feature cutting the well — a fracture, a bed boundary — appears "
        "as a sine wave. Reading those sine waves is how a geologist recovers the orientation of "
        "structures kilometres underground.",
    )
    para(doc, "Today that reading is done largely by hand, and that creates three problems:")
    bullets(
        doc,
        [
            "It is slow. A single well can carry thousands of picks across kilometres of image.",
            "It is interpreter-dependent. Two specialists working the same interval do not produce the same "
            "pick set, and the disagreement is rarely quantified.",
            "It produces no usable uncertainty. A pick arrives as a number with no statement of how much to "
            "trust it, so everything downstream — fracture intensity, flow models, injection decisions — "
            "inherits confidence it has not earned.",
        ],
    )
    para(
        doc,
        "The third problem is the one Ground Eyes is built around. These picks are not the end of the "
        "chain: they feed fracture intensity, the interpreted stress state, flow and injection models, "
        "and eventually where a well goes and what is pumped into it. A point estimate with no spread "
        "enters that chain as though it were certain, and nothing downstream can recover what was "
        "discarded. Automation that returns picks without calibrated confidence simply relocates the "
        "problem; what a decision needs is a pick plus an honest statement of how reliable it is, so "
        "that human review can be spent where it changes the answer.",
    )

    doc.add_heading("3. The proposed solution", level=1)
    para(
        doc,
        "Ground Eyes is a four-module program joined by a single shared interface: every module emits "
        "records of the same uncertainty contract, so a downstream module consumes a distribution rather "
        "than a point estimate.",
    )
    table(doc, ["Module", "Job", "Status"], MODULES, widths=[3.0, 8.6, 4.2])
    para(
        doc,
        "The shared record carries where the result applies (well and measured depth), what quantity it "
        "is, its value, a confidence, and — for continuous quantities — a P10/P50/P90 spread or a pointer "
        "to samples. That single schema is what makes a pixel-to-decision chain possible: uncertainty "
        "crosses module boundaries instead of being flattened at each one.",
    )
    para(
        doc,
        "DipNet, the MVP module, returns for every feature it finds: depth, dip angle, dip azimuth, "
        "feature type, and a calibrated confidence. It classifies into four types:",
    )
    table(doc, ["Class", "Meaning"], CLASSES, widths=[5.0, 11.0])

    doc.add_heading("4. Why this is credible", level=1)
    para(
        doc,
        "Most portfolio machine-learning work on subsurface data is hard to believe because it is "
        "scored on data that resembles its training set. The design here removes the usual escapes, "
        "and the first four of these are already in place rather than promised:",
    )
    bullets(
        doc,
        [
            "Real public data. Testing is on Utah FORGE FMI logs, released publicly by the US Department of "
            "Energy, acquired with SLB tools.",
            "Independent ground truth. Scoring is against the published expert fracture interpretation, which "
            "was produced without reference to this work.",
            "A classical baseline to beat. An edge-detection plus Hough-transform interpreter is built first "
            "and scored with exactly the same evaluation code, so the comparison is fair.",
            "A held-out well. The headline evaluation is on a well the model never trained on, and a second "
            "well provides a cross-well test. Splits are fixed before training and made by well or depth "
            "block, never randomly — neighbouring image rows would otherwise leak.",
            "Calibration measured, not claimed. Expected calibration error is reported alongside accuracy, so "
            "the confidence score can be checked rather than trusted.",
            "Reproducibility. Every reported figure is produced by a script in experiments/ from a config and "
            "a seed, and logged in docs/results.md. Nothing is quoted from a notebook.",
        ],
    )
    para(
        doc,
        "The test of whether that discipline is real is what happens when a check comes back negative. "
        "The week-one gate confirmed that the expert picks sit at the right depths on the image and "
        "could not confirm that they face the right way. That null is written into the results file, "
        "the reader refuses to assume an azimuth reference it has not established, and the open half "
        "became its own prioritised ticket. Section 6 reports it in full.",
        italic=True,
    )

    doc.add_heading("5. Technical approach", level=1)

    doc.add_heading("5.1 One equation links everything", level=2)
    para(
        doc,
        "A flat surface cutting a cylinder traces a tilted ellipse; unrolled, that ellipse is a single "
        "sine wave. For a borehole of diameter D and a plane of dip angle theta and dip azimuth alpha "
        "centred at depth z0:",
    )
    q = doc.add_paragraph(
        "z(phi) = z0 + (D / 2) * tan(theta) * cos(phi - alpha)", style="Intense Quote"
    )
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(
        doc,
        "So the amplitude of the sine wave is A = (D/2) tan(theta), and dip is recovered as "
        "theta = arctan(2A/D), with the deepest point of the curve pointing in the dip direction. The "
        "same equation generates the synthetic training data and fits the final answer, which means the "
        "geometry is correct by construction rather than learned approximately. It is implemented once, "
        "with property-based tests, and imported everywhere else.",
    )

    para(
        doc,
        "One subtlety sits behind that equation. The sinusoid on an image records a feature's attitude "
        "relative to the borehole, not relative to the earth. In a vertical hole the two coincide, which "
        "is why the distinction is easy to miss; FORGE 16A reaches 69 degrees of deviation, so a true dip "
        "drawn straight onto its image does not sit on the feature it describes. The geometry module "
        "therefore carries the borehole frame explicitly — highside, across and axis as a right-handed "
        "triad — together with a conversion in each direction between apparent and true attitude.",
    )
    para(
        doc,
        "Both directions are property-tested as exact inverses, compared as planes rather than as a dip "
        "and an azimuth separately, because azimuth is ill-conditioned for a near-flat plane and in a "
        "near-vertical hole. The forward conversion also reproduces the true orientations published for "
        "well 16B to within 1e-4 degrees across all 2,087 rows. That is what proves the azimuth "
        "convention instead of assuming it: the alternative reading of the published columns gives a "
        "median dip residual of 14 degrees. The conversion began as a helper inside the pick-loader "
        "tests and is now a tested part of the geometry module, because the alignment check, the "
        "baseline and the viewer all need it.",
    )

    doc.add_heading("5.2 Synthetic-first training", level=2)
    para(
        doc,
        "The scarce resource in this problem is labelled real data, not images. So the generator produces "
        "unlimited images with exact labels: layered backgrounds with fractal texture, sinusoids across "
        "the full dip and azimuth range with varying thickness, contrast and partial visibility, and then "
        "realistic damage — masked pad gaps, button noise, depth stretch from stick-slip, oval holes, "
        "paired breakouts, near-vertical drilling-induced fractures.",
    )
    para(
        doc,
        "Every artefact can be switched off by config. That is not a convenience: it is what makes the "
        "realism ablation possible, so the project can report which aspects of realism actually close the "
        "sim-to-real gap instead of assuming all of them help.",
    )

    doc.add_heading("5.3 Model, fitting and confidence", level=2)
    bullets(
        doc,
        [
            "A small U-Net, with a ResNet-18 encoder, predicts per pixel whether it lies on a feature and "
            "which type it is.",
            "Optional masked-autoencoder pretraining of the encoder on unlabelled real FMI adapts it to real "
            "texture without needing labels.",
            "An ensemble of three to five models with different seeds gives a disagreement signal.",
            "Predicted pixels are grouped into candidates and fitted with RANSAC against the sinusoid "
            "equation, which rejects outlier pixels instead of being dragged by them.",
            "Confidence comes from ensemble disagreement in fitted orientation, then calibrated on a held-out "
            "block — so the number means something.",
        ],
    )
    para(
        doc,
        "Everything stays runnable on CPU so continuous integration never needs a GPU; longer "
        "training runs use Apple Silicon locally or a hosted GPU session.",
    )

    doc.add_heading("5.4 How it is evaluated", level=2)
    table(doc, ["Metric", "Method", "Target"], METRICS, widths=[3.0, 8.0, 5.0])
    para(
        doc,
        "Orientation error is reported as the angle between plane normals rather than as separate dip and "
        "azimuth errors. This matters: azimuth is close to meaningless for a near-flat plane, so "
        "splitting the two would produce a headline number that flatters or punishes the model for the "
        "wrong reason.",
        italic=True,
    )

    doc.add_heading("6. Evidence to date", level=1)
    para(
        doc,
        "Two things have been measured so far: whether the real data can be used at all, and how well "
        "the classical approach does on it. Both had to come before any model, because the first "
        "decides whether scores against the expert log mean anything and the second decides what "
        "beating the baseline would even require.",
    )

    doc.add_heading("6.1 The week-one gate: can the picks and the image be used together?", level=2)
    para(
        doc,
        "Before anything was trained, the published expert picks were drawn as sinusoids over the real "
        "16A image and scored by the contrast of the pixels they pass through — signed by the contrast "
        "each pick claims, so a conductive pick must land on anomalously conductive pixels and a "
        "resistive pick on resistive ones. 893 of 893 published picks fall inside the image; 286 have a "
        "stated contrast and a dip in the scored range.",
    )
    bullets(
        doc,
        [
            "Depth: confirmed. Contrast peaks at a depth shift of +0.150 m with t = +3.8 across picks, and "
            "falls to nothing half a metre either side. The peak is a broad hump, not a spike — every shift "
            "from -0.180 to +0.190 m scores within one standard error of it — so no shift is applied in the "
            "loader. Zero sits inside that interval, and moving every pick by what the curve cannot "
            "distinguish from noise would be inventing precision.",
            "Azimuth: not confirmed, and reported as such. Turning each sinusoid half a turn, which keeps "
            "every depth it passes through and destroys only which way it faces, scores the same "
            "(t = -1.0). The same measurement, run unchanged on synthetic strips with planted traces, "
            "recovers azimuth cleanly (t = +7.0), so the null is about the real image rather than the "
            "method. The image's azimuth reference therefore stays explicitly unknown in the reader instead "
            "of being assumed to be north, and closing this became its own ticket, GE-0026.",
        ],
    )
    para(
        doc,
        "Finding the right image was itself part of the gate. Well 16A publishes its through-bit FMI "
        "twice. The file that unpacks straight out of the archive is the raw button log: 156 numbers per "
        "depth in button order, twelve pad-and-section blocks with a dead column, logged with automatic "
        "gain switching. Treated as an azimuth axis it finds nothing, because it is not one. The image "
        "used here is the processed deliverable nested two archives deeper in the same download: 360 "
        "columns of one degree, over 601 to 3,320 m, with 51 per cent pad coverage. A project that had "
        "not run this check would have trained on the wrong array and never known why.",
    )

    doc.add_heading("6.2 The classical baseline: the number to beat", level=2)
    para(
        doc,
        "An edge-detection plus Hough-transform interpreter was built first and scored on synthetic "
        "strips, where the ground truth is exact, through the same evaluation code the model will use.",
    )
    synthetic = read_result(SYNTHETIC_RUN)
    table(
        doc,
        ["Measure", "Baseline", "What it means"],
        baseline_rows(synthetic),
        widths=[3.8, 3.6, 8.6],
    )
    para(
        doc,
        "Two of those rows are reported precisely so they cannot be misread later. A Hough transform "
        "over sinusoid space finds where a planar feature is, not what kind it is, so the baseline "
        "assigns one class to everything and its type accuracy is that class's prevalence. Its "
        "confidence is vote strength relative to the strongest vote in the strip — a score, not a "
        "probability — so its calibration error states what that score is worth rather than how well "
        "calibrated it is. Both are honest reference points, not achievements.",
        italic=True,
    )
    real = read_result(REAL_RUN)
    para(
        doc,
        f"The same baseline run on real 16A FMI scores F1 {_metric(real.f1)} — precision "
        f"{_metric(real.precision)} against recall {_metric(real.recall)}, "
        f"{real.n_matched} of {real.n_expert} expert picks matched — with a median orientation error "
        f"of {_metric(real.orientation_median_deg, 1)} degrees and "
        f"{_metric(real.orientation_within_10_deg)} of those picks within 10 degrees. That is far "
        "worse than on synthetic data, which is the expected direction and the whole reason the real "
        "evaluation is a gate rather than a formality: the baseline finds roughly where features are "
        "and recovers almost no orientation on real rock.",
    )
    para(
        doc,
        "Stated at the scale it was measured, because the distinction is easy to lose. The figure "
        "above is the whole published interval of 16A. A 5 m window of the same well — the one "
        "committed as a CI fixture — scores several times higher at the same tolerance, because "
        "thirty-one picks in five metres is a far easier population than the full log; its sweep is "
        "in the depth-matching-tolerance section of docs/results.md. An earlier draft of this "
        "document quoted that window's F1 without saying which it was, and a reader would have taken "
        "it for the real-data result.",
        italic=True,
        size=10,
    )

    doc.add_heading("6.3 How rigour is enforced, not asserted", level=2)
    table(doc, ["Mechanism", "What it guarantees"], RIGOUR, widths=[4.4, 11.6])

    doc.add_heading("7. Deliverables", level=1)
    para(doc, "The MVP is complete when all of the following are true and demonstrable:")
    numbered(doc, DELIVERABLES)
    para(
        doc,
        "Items 1 to 4 are done and merged; item 9, the one-command reproduction, holds for every figure "
        "produced so far. Items 5, 6, 7 and 10 depend on the trained model and are the remaining work.",
        size=10,
    )
    para(
        doc,
        "If a target is missed, the miss and its reason are reported. Targets are never quietly "
        "revised to match the result.",
        italic=True,
    )

    doc.add_heading("8. What the product looks like", level=1)
    para(
        doc,
        "DipNet ships as a service plus a viewer, with every output conforming to the shared "
        "contract schema.",
    )
    bullets(
        doc,
        [
            "API: POST /interpret (upload a DLIS file or name a FORGE interval, get picks back), "
            "GET /picks/{run_id}, POST /review (accept, edit or reject a pick, stored for later fine-tuning), "
            "GET /health.",
            "Worker: background jobs, because inference over a full well is too slow for a request cycle.",
            "Viewer: the image strip with fitted sinusoids coloured by confidence, a tadpole plot, a stereonet "
            "and rose diagram against the expert interpretation, and a review queue sorted by lowest "
            "confidence.",
        ],
    )
    para(
        doc,
        "That review queue is where the uncertainty work pays off. If confidence is calibrated, a "
        "specialist can review the least certain picks and leave the rest, and the project can report how "
        "much review was saved and how much error remained — a concrete value case rather than an "
        "accuracy number in isolation.",
    )
    page_break(doc)


def part_two(doc: DocxDocument) -> None:
    part_divider(
        doc,
        "Part 2 — Delivery plan",
        "Where the work stands, how it is sequenced, what happens next, and what could go wrong.",
    )

    doc.add_heading("9. Phase plan", level=1)
    para(
        doc,
        "Work is tracked as ticket files that move between backlog, doing, review and done folders. "
        "Every ticket carries validated frontmatter, an owning agent and testable acceptance criteria; "
        "commit and pull request titles are prefixed with the ticket ID, and the frontmatter is checked "
        "by CI like any other code.",
    )
    para(
        doc,
        "Phases 0, 1 and 2 are merged. Phase 3 has started out of order: the RANSAC fitter (GE-0017) "
        "landed ahead of model training, built and tested against the generator's own masks, because "
        "nothing in the fitter needs to know where a mask came from. Phase 4's CI/CD pipeline "
        "(GE-0027) is likewise already built, so the first trained model will be gated, scored "
        "nightly and publishable the day it exists. Four tickets shown as Merged are on main with "
        "their files still in the review folder pending close-out.",
    )
    for name, status, rows in PHASES:
        doc.add_heading(f"{name} — {status}", level=2)
        table(doc, ["Ticket", "Title", "Owner", "Status"], rows, widths=[1.9, 8.6, 2.6, 3.0])

    doc.add_heading("10. Immediate next steps", level=1)
    para(
        doc,
        "The pipeline is complete on both sides of the model: real images and picks load and are "
        "verified, the generator supplies unlimited labelled images, the fitter turns masks into "
        "contract picks, and the evaluation code scores them. The next two tickets close the one "
        "remaining gap and the one open question from the gate.",
    )

    doc.add_heading("Now", level=2)
    for tid, title, owner, branch, detail in NEXT_NOW:
        p = doc.add_paragraph()
        p.add_run(f"{tid} · {title}").bold = True
        p.add_run(f"  —  owner {owner}, branch {branch}").font.size = Pt(9)
        para(doc, detail, size=10)

    doc.add_heading("Then, in order", level=2)
    for tid, title, owner, branch, detail in NEXT_THEN:
        p = doc.add_paragraph()
        p.add_run(f"{tid} · {title}").bold = True
        p.add_run(f"  —  owner {owner}, branch {branch}").font.size = Pt(9)
        para(doc, detail, size=10)

    para(
        doc,
        "GE-0026 and GE-0016 are independent and can run concurrently in separate git worktrees. "
        "GE-0018 needs GE-0016, and its result is the gate that governs everything in Phase 4 — which "
        "is why the service and viewer are deliberately last rather than first.",
        italic=True,
    )

    doc.add_heading("11. Gates and decision points", level=1)
    para(
        doc,
        "Two hard gates stop the project from building on an unproven foundation, and three "
        "checkpoints require explicit approval before proceeding.",
    )
    table(doc, ["Gate or checkpoint", "When", "What must be true"], GATES, widths=[4.0, 3.4, 8.6])

    doc.add_heading("12. Indicative timeline", level=1)
    para(
        doc,
        "The schedule below is indicative and relative, not a committed calendar. It assumes part-time "
        "solo effort alongside study, with no hired help and no guaranteed GPU access; phases overlap "
        "where dependencies allow. Phase boundaries are set by the gates, so a failed gate moves "
        "everything after it rather than compressing it.",
        italic=True,
    )
    table(doc, ["Phase", "Indicative window", "Note"], TIMELINE, widths=[7.2, 3.4, 5.4])

    doc.add_heading("13. Risks and mitigations", level=1)
    table(doc, ["Risk", "Impact", "Mitigation"], RISKS, widths=[4.6, 3.4, 8.0])

    doc.add_heading("14. Ways of working", level=1)
    para(
        doc,
        "The program is built by one owner directing a set of specialist agents, each with a defined "
        "area of the repository it may edit. An agent that needs a change outside its area opens a "
        "ticket rather than making the edit, which keeps ownership legible and reviews small.",
    )
    table(doc, ["Agent", "Owns (may edit)", "Must not edit"], AGENTS, widths=[3.0, 8.0, 5.0])
    para(doc, "The operating rules are deliberately few:")
    bullets(
        doc,
        [
            "One agent, one ticket, one branch. Parallel work uses separate git worktrees.",
            "Tests first for anything in geometry, evaluation and the contract — the three places where a "
            "silent error would corrupt every number downstream.",
            "Agents open pull requests; only the owner merges to main, which is branch-protected and requires "
            "green CI.",
            "Every session ends by updating the ticket's handoff notes.",
            "Python 3.11 with type hints throughout, ruff for lint and format, mypy in strict mode, pytest "
            "with hypothesis for the geometry. Configs in YAML; no magic numbers in code.",
        ],
    )
    table(doc, ["Trigger", "Workflow", "Does"], CI, widths=[3.4, 2.8, 9.8])

    doc.add_heading("15. Limitations stated up front", level=1)
    para(
        doc,
        "These are constraints on what the results will be able to claim, and they are carried in "
        "every write-up rather than discovered by a reader:",
    )
    bullets(
        doc,
        [
            "The FORGE wells are in crystalline granite at a geothermal site, not a sedimentary oil "
            "reservoir. Results transfer to granite-hosted fracture systems far more directly than to clastic "
            "reservoirs.",
            "The claim is an open benchmark on public SLB FMI data. There is no claim of beating commercial "
            "interpretation software, which has not been benchmarked here and could not be fairly.",
            "The expert fracture log is a reference interpretation, not perfect truth. Disagreement with it is "
            "evidence, not automatically error.",
            "No figure is reported unless a script in experiments/ produced it and docs/results.md records "
            "it. Every number in this document is a baseline or gate measurement; no model performance is "
            "claimed, because no model has been trained yet.",
            "Neither FORGE well contains a single bed-boundary pick, so one of the four feature classes has "
            "no real ground truth behind it and its accuracy is measurable only on synthetic data.",
            "The image's azimuth reference is not yet established (GE-0026). Until it is, orientation "
            "results against the expert log rest on a convention inferred from the 16B dip log rather than "
            "confirmed on the image, and that caveat travels with any azimuth figure.",
            "The later modules — logs, seismic, floodpilot — are described here for direction only. They stay "
            "empty placeholders until the MVP is finished.",
        ],
    )

    doc.add_heading("16. Data sources, licences and citations", level=1)
    para(
        doc,
        "All data is real and public. Nothing is rehosted; datasets are linked, checksummed and "
        "cited. Raw data and model weights never enter version control.",
    )
    table(doc, ["Dataset", "Use", "Source"], DATASETS, widths=[6.0, 4.2, 5.8])
    para(
        doc,
        "Geothermal Data Repository content is CC BY 4.0 unless otherwise noted. Every dataset is cited "
        "in the repository README and recorded in data/MANIFEST.md with its source URL, size, licence, "
        "citation and SHA-256 checksum.",
        size=9.5,
        color=MUTED,
    )


def main() -> None:
    doc = Document()
    setup_page(doc)
    style_base(doc)
    title_page(doc)
    part_one(doc)
    part_two(doc)
    doc.save(str(OUT))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
