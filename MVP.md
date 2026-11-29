# Ground Eyes: MVP Brief

> **For Claude Code:** read this whole file before doing anything. It is the source of truth for scope, structure and rules. If something here conflicts with a request, follow the request, record the conflict in the ticket's Notes / handoff, and carry on - nothing waits on a sign-off. Start with the first ticket in `tickets/backlog/` (or, if the repo is empty, ticket `GE-0001` in section 10).

---

## 1. What Ground Eyes is

Ground Eyes is a long-running portfolio program that takes subsurface data from **borehole image pixels to a field decision**, carrying uncertainty the whole way. It has four modules:

| Module | Job | Status |
|---|---|---|
| `dipnet` | Find fractures and bedding on borehole images (FMI) and measure their orientation | **MVP (this brief)** |
| `logs` | Lithology and porosity from well logs | Later |
| `seismic` | Carry well results between wells using seismic | Later |
| `floodpilot` | Surrogate model + optimiser for waterflood injection decisions | Later |

**The MVP is: the repo foundation + DipNet v1.** Everything for the other modules stays out of scope until the MVP is done. Do not create code for them beyond empty package folders.

Owner: Steven (UTS Bachelor of AI). Target audience for the finished work: SLB data science, plus other energy and geoscience employers.

---

## 2. The MVP in one paragraph

DipNet finds planar features (fractures, bed boundaries) on SLB FMI borehole images and returns each one's depth, dip angle, dip azimuth, type and a calibrated confidence. It is trained mostly on physics-based synthetic images (unlimited, perfectly labelled), optionally pretrained on unlabelled real FMI, and **tested on real public SLB FMI data from the US DOE Utah FORGE geothermal wells, against expert fracture picks, on a well it never trained on**. It ships as a FastAPI service plus a simple viewer, with CI/CD, tests and a reproducible pipeline.

### Definition of done (MVP)

**Seven of ten.** Audited on 2026-11-28 by GE-0065, corrected by GE-0066 (which
unticked the orientation half of line 5), line 9 then closed by GE-0067, and
line 5 by GE-0075 on 16B(78)-32.
The box text below is verbatim and must stay that way; what follows each box is
the evidence for a tick or the reason for a miss. Every figure quoted is
already in `docs/results.md` - this list introduces no number of its own.

- [x] Repo skeleton, tickets system, agent files, CI green on `main`
  - GE-0001, GE-0002, GE-0003, GE-0004. `main` requires `checks` and
    `fixture-eval` and both are green on it.
- [x] Real FORGE FMI images load from DLIS, and expert picks overlay correctly on them
  - The week-1 gate of section 4, passed in GE-0010: 893 of 893 published picks
    fall inside the image, and of the 286 scorable ones the trace contrast
    peaks at a depth shift of +0.150 m with t = +3.79, falling to nothing half
    a metre either side. **Depth only.** The half-turn azimuth control scores
    the same (t = -0.95) while the identical measurement recovers azimuth on
    planted synthetic traces at t = +7.0, so this image confirms that the picks
    are at the right depths and cannot yet confirm which way they face. See
    `16A(78)-32 pick alignment` and `docs/pick-conventions.md`.
- [x] Classical baseline (edge detection + Hough transform) scored on real data
  - `05-hough-real` (F1 0.095) and `05-edge-ransac-real` (F1 0.179) on
    16A(78)-32 at the +/-0.2 m headline tolerance, scored by the same
    `dipnet.eval` code as the model.
- [ ] Synthetic generator produces realistic images with exact labels
  - **Both halves are open, and each is a measurement rather than an opinion.**
    The labels are not exact: `10-type-identifiability` puts the best type
    accuracy this generator permits at **0.884**, whatever the network, so
    11.6% of every synthetic type accuracy is a property of the generator
    rather than of the model. (GE-0041 first measured this at 0.771, when
    `bed_boundary` and `conductive_fracture` were drawn pixel-identically and
    that class sat at 0.000 achievable recall. GE-0036 stopped drawing the
    class instead of fixing it, so the defect is gone by subtraction and the
    ceiling rose - 0.771 is history, 0.884 is current.) And "realistic" failed
    its first direct test: GE-0036 fitted the texture statistics to real granite and the
    resulting network became *less* selective on real granite, marking 45.81%
    of live pixels against 15.01% at threshold 0.5 (`12-generator-probe`).
    GE-0058 then found that fit ran through an emission defect that clipped
    64.8% of live synthetic pixels to one constant. GE-0062 re-fits on
    correctly scaled strips.
- [x] Trained model + sinusoid fitting beats the Hough baseline on the held-out FORGE well (pick F1 and orientation error)
  - **Met on 16B(78)-32, the well held out entirely** (GE-0075). Nothing from
    16B was trained or tuned on: the model is fine-tuned on 58-32's picks
    (ADR 0005) and read at a threshold chosen on 58-32's validation block. On
    120 blocks and 346 published picks, `16-finetuned-16b` against
    `16-hough-16b`: pick F1 **0.563 against 0.225**, orientation median
    **25.3 against 40.9 degrees**, within 10 degrees **0.234 against 0.074**.
    Orientation is a measurement on this well because GE-0072 established its
    image axis. The 16A notes below are kept as the record of why the box
    stayed open on 16A.
  - **Pick F1: met.** `05-model-real` against `05-hough-real` and
    `05-edge-ransac-real` on 16A(78)-32 at +/-0.2 m: F1 **0.228 against 0.095
    and 0.179** (0.237 before GE-0073 corrected the image polarity), all three on the same 121 published picks and the same
    `dipnet.eval` code. Held out as section 4 requires - `05-model-real` is
    "the first time a trained checkpoint has been scored on the real 16A
    **test** blocks".
  - **Do not cite `08-real-threshold` here, which GE-0065 did.** Its F1 is
    higher (0.218; 0.273 before GE-0073) and it is the wrong row twice: `docs/results.md` says of it
    "This is an in-sample fit, not a test score" - it chose its threshold on
    the 47 reserved fine-tune blocks and scored those same blocks, and
    `13-fitter-gates` adds "No test depth was read" - and it scores 53 picks
    where the baselines score 121, so placing it beside them would compare
    different depth intervals. Corrected by GE-0025.
  - **Orientation error: not met, and not measurable on this well.** On the
    test blocks both medians sit at chance - 64.7 against the baseline's
    60.8 degrees - and GE-0026 swept
    every candidate reading of 16A's image azimuth axis - three references,
    both handednesses, all 360 offsets, two kernels - and none clears the
    thresholds. The picks have no shared opinion about which way the image
    faces (best mean resultant 0.114, Rayleigh p = 0.02, against 0.059 expected
    from no information at all), while the same sweep recovers a planted +73
    degrees on synthetic strips. So `16A(78)-32 image azimuth reference` ends:
    *"no orientation may be reported as validated against the image."* Both
    numbers sit in an unestablished frame and both are near chance; the share
    of picks within 10 degrees is 0.024 against the baseline's 0.029. A gap
    between two chance-level medians in a frame nobody could establish is not
    a result, and this box cannot be ticked on it. **16B now can establish
    one** (GE-0072: highside, clockwise, +1 deg), so the orientation half is
    measurable there; GE-0075 measures it.
  - **The route to it exists and is now registered.** 16B(78)-32 is the only
    FORGE well publishing both apparent and true orientations, so it is the one
    real-data orientation number this project can honestly report, and GE-0066
    located its image product - GDR submission 1531, not the 1727 the picks
    come from. GE-0021 carries the experiment, scheduled after v0.1.0.
- [x] Each pick has a confidence score; calibration is measured and reported
  - GE-0019. Every row in `docs/results.md` carries an ECE column;
    `08-real-threshold` reads 0.093. Confidence comes from ensemble
    disagreement in fitted orientation (`dipnet.model.ensemble`).
- [x] FastAPI service + viewer (image strip with fitted sinusoids, tadpole plot, stereonet)
  - GE-0022 and GE-0023. `ge_api` serves `/health`, `/interpret`,
    `/picks/{run_id}`, `/review`, `/image/{run_id}` and `/experts/{well}`;
    `ge_viewer.plots` draws the image strip, tadpole, stereonet and rose
    diagram.
- [ ] `docker compose up` runs the whole thing locally
  - GE-0057. The image and compose definitions are verified - statically by
    `infra/tests`, and built and smoke-tested by `ci.yml`'s `images` job - but
    the stack has never been brought up, because this machine has no container
    runtime: `/Applications/Docker.app` is gone and `/usr/local/bin/docker` is
    a dangling symlink into it. Reinstalling needs a password, which is an
    environmental block rather than one of section 11's recorded decisions.
- [x] One command reproduces every reported number
  - `uv run python experiments/reproduce.py` (GE-0067), which runs all 13
    experiments that write to `docs/results.md`, in the order the document
    lists them. `--list` prints the plan and what is satisfiable here; all 13
    steps can run on Steven's machine. A step whose dataset or checkpoint is
    absent is skipped with the command that would fix it, never failed, because
    the data and the weights are gitignored (ADR 0002) - so the exit code is
    non-zero only when something that could run did not.
  - **Spot-checked rather than asserted:** re-running
    `10-type-identifiability` through the command reproduced its section
    byte-for-byte apart from the run date. Two caveats the command surfaces
    itself: three rows (`07-model-synthetic`, `07-fit-and-accuracy`,
    `06-ensemble-test`) are marked VOID in `--list` under ADR 0003 decision 6,
    and re-running them regenerates them against today's generator rather than
    re-blessing the committed numbers.
- [ ] README with results, limitations, and a 2-minute demo video link
  - GE-0025. The results table, the citations and the live demo URL can all be
    written without Steven; the two-minute video is the one item in this whole
    list that needs a person.
  - **The repository itself is now public** (GE-0068), Apache-2.0 for the code
    with the FORGE data's CC BY 4.0 attribution in `NOTICE`. Until then the
    README was a document only its author could read: the repository URL and
    both CI badges returned 404 to anyone else, which made "an open benchmark on
    public SLB FMI data" a claim nobody could check. The video is now the single
    remaining piece of this box.

If a target is missed, report the miss and the reason. Never quietly change a target.

**Keep this list ticked as work lands.** It went ten-for-ten unticked for
sixty-odd tickets while five of the boxes were in fact met, which made the one
document that is supposed to show remaining scope useless for exactly that -
and sent the backlog chasing the sim-to-real gap while the release sat behind a
README nobody had noticed was the last thing standing.

---

## 3. Domain primer (read before touching the model code)

**Borehole image (FMI):** a tool presses electrode pads against the borehole wall and records resistivity all the way around. Unrolled, the image has **depth going down** and **azimuth (0 to 360 degrees) going across**. Pads do not cover the whole wall, so there are vertical gaps with no data (mask them, never fill them silently).

**Why sinusoids:** a flat surface cutting a cylinder traces a tilted ellipse. Unrolled, that ellipse is one sine wave. For borehole diameter `D`, a plane with dip angle `theta` and dip azimuth `alpha`, centred at depth `z0`:

```
z(phi) = z0 + (D / 2) * tan(theta) * cos(phi - alpha)
```

- Amplitude `A = (D/2) * tan(theta)`, so `theta = arctan(2A / D)`
- The deepest point of the curve is at `phi = alpha` (dip direction)
- Depth increases downward

This one equation drives both the synthetic generator and the final fitting step. Put it in `modules/dipnet/src/dipnet/geometry.py` with property-based tests.

**Feature types (classes):** `bed_boundary`, `conductive_fracture`, `resistive_fracture`, `induced_fracture`. Map the FORGE expert labels to these explicitly in one table in code and document it.

**Orientation error metric:** angle between predicted and expert plane normals, `delta = arccos(|n_hat . n|)`, in degrees. Do not report dip error and azimuth error separately as the headline: azimuth is meaningless for near-flat planes.

**Important caveat to keep in all write-ups:** the FORGE wells are in crystalline granite (a geothermal site), not a sedimentary oil reservoir.

---

## 4. Data

All data is **real and public**. Never commit raw data to git. Use DVC (or a download script with checksums) and keep a `data/MANIFEST.md` with source, licence and citation for every file.

| Dataset | Use | Link |
|---|---|---|
| Utah FORGE well 58-32: SLB FMI DLIS + XML | Unlabelled pretraining, plus a small labelled check | https://gdr.openei.org/submissions/1076 |
| Utah FORGE well 16A(78)-32: updated FMI fracture log (expert picks: depth, geometry, type) + link to raw/processed FMI | **Primary real test set** | https://www.osti.gov/dataexplorer/biblio/dataset/2339498 |
| Utah FORGE well 16B(78)-32: reinterpreted Thrubit FMI log (6,254 to 10,839 ft MD) | **Cross-well test set** | https://gdr.openei.org/submissions/1727 |
| IODP Expedition 346 FMS images | Optional sedimentary variety for pretraining | https://publications.iodp.org/proceedings/346/205/205_4.htm |
| KTB (Germany) manual sine picks | Optional extra orientation benchmark | https://doi.org/10.5880/GFZ.KTB.BM.structures |

Licence: Geothermal Data Repository content is CC BY 4.0 unless noted. Cite every dataset in the README.

**Splits (fixed before any training, recorded in `configs/splits.yaml`):**
- Train: synthetic only (+ unlabelled real for pretraining)
- Fine-tune (optional, small): a fixed depth block of 16A, never used for testing
- Test: the rest of 16A, plus all of 16B (cross-well)
- Split by well or by depth block, **never randomly** (neighbouring rows leak)

**Week-1 gate:** before building anything else, prove that FORGE images load with `dlisio` and that expert picks visibly line up with sinusoids on the image. If they do not, fit a constant depth shift per well and document it.

---

## 5. Architecture and folder structure

Monorepo. Modules talk to each other **only through `libs/contract`**.

```text
ground-eyes/
  CLAUDE.md                     # short pointer: "Read MVP.md first" + key commands
  MVP.md                        # this file
  README.md
  pyproject.toml                # uv workspace (or conda env, Steven's choice)
  .claude/
    agents/                     # specialist agents (section 7)
    commands/                   # /ticket-new, /ticket-start, /handoff
  .github/
    workflows/ci.yml  cd.yml  nightly-eval.yml
    PULL_REQUEST_TEMPLATE.md
    CODEOWNERS
  tickets/
    README.md  TEMPLATE.md
    backlog/  doing/  review/  done/
  docs/
    adr/                        # architecture decision records (0001-monorepo.md, ...)
    contract.md
    results.md                  # all reported numbers, generated by experiments/
  libs/
    contract/                   # Pydantic models for the shared uncertainty record
  modules/
    dipnet/
      src/dipnet/
        io/          # DLIS + picks loaders, depth alignment
        geometry.py  # sinusoid <-> plane maths
        synth/       # synthetic generator
        baseline/    # edge + Hough baseline
        model/       # U-Net, pretraining, ensemble
        fit/         # RANSAC sinusoid fitting
        eval/        # matching, F1, orientation error, calibration
      tests/
    logs/  seismic/  floodpilot/   # empty placeholders only, out of MVP scope
  services/
    api/                        # FastAPI
    worker/                     # background jobs (inference on long wells)
  apps/
    viewer/                     # Streamlit for MVP; React later
    web/                        # static public demo, served by Vercel (ADR 0004)
  configs/                      # Hydra or plain YAML: data, splits, train, eval
  experiments/                  # one script per experiment, writes figures + docs/results.md
  notebooks/                    # exploration only; nothing imports from here
  data/                         # DVC-tracked, gitignored
  infra/
    docker/  compose.yaml
```

### The uncertainty contract (`libs/contract`)

Every module emits records of this shape. Do not change it without an ADR recording the reason. The ADR *is* the gate - writing it is the whole requirement, and no approval follows it.

```json
{
  "source": "dipnet",
  "version": "0.1.0",
  "where": {"well": "16A(78)-32", "md_m": 2410.5},
  "quantity": "dip_pick",
  "value": {"dip_deg": 62.0, "azimuth_deg": 118.0, "type": "conductive_fracture"},
  "confidence": 0.81,
  "p10": null, "p50": null, "p90": null,
  "samples_uri": null
}
```

For continuous quantities (for example `fracture_intensity_per_m`), fill `p10/p50/p90` and leave `value` as the P50.

---

## 6. DipNet technical spec

### 6.1 Synthetic generator (`synth/`)
- Layered background: random bed thicknesses and resistivity contrasts, plus fractal texture
- Sinusoids with random depth, dip 0 to 85 deg, azimuth 0 to 360, thickness, contrast, and partial visibility
- Realistic damage: pad gaps (masked), button noise, depth stretch (stick-slip), oval hole, paired breakouts, near-vertical drilling-induced fractures
- Every artefact can be switched on or off by config (needed for the ablation)
- Output: image, pad mask, per-pixel class mask, and a list of ground-truth planes

### 6.2 Baseline (`baseline/`)
Edge detection + Hough transform over the sinusoid parameter space. Must be scored with the same evaluation code as the model.

### 6.3 Model (`model/`)
- U-Net (start small; a ResNet-18 encoder is enough) outputting per-pixel: on-a-sinusoid and feature type
- Optional masked-autoencoder pretraining of the encoder on unlabelled FORGE (+ IODP) strips
- Ensemble of 3 to 5 models with different seeds for confidence
- Train on Apple Silicon (`mps`) locally, or Colab/Kaggle GPUs; keep everything runnable on CPU for tests

### 6.4 Fitting (`fit/`)
Group predicted pixels into candidates, then fit the sinusoid equation with RANSAC. Output: depth, dip, azimuth, type, confidence. Confidence comes from ensemble disagreement in fitted orientation, calibrated on the fine-tune block.

### 6.5 Evaluation (`eval/`)
| Metric | How |
|---|---|
| Pick F1 | Match predicted to expert picks within a depth tolerance; report at several tolerances, headline at **+/-0.2 m** (measured, see below) |
| Orientation error | `arccos(|n_hat . n|)` in degrees: median and P90 |
| Type accuracy | Confusion matrix on matched picks |
| Calibration | Expected calibration error |
| Fracture sets | Stereonet clusters vs expert |

**The headline depth tolerance is +/-0.2 m, and it was measured (GE-0029).**
This section used to say +/-0.3 m, chosen before anyone had measured how close
together the picks being matched sit. In the committed 16A window they sit a
median of 0.143 m apart, with 28 of 30 consecutive pairs closer together than
0.3 m, so the old tolerance was wider than the spacing of the things it was
pairing: several expert picks fall inside one prediction's window and which one
it is attributed to is decided by centimetres.

0.1 m was the target and is not reachable on real data - it costs 14% of the
fixture's recall - and 0.15 m, while it keeps the recall, sits below the 0.19 m
depth-registration uncertainty GE-0010 fitted for this well. 0.2 m is the
smallest tolerance that clears both. Every tolerance in `configs/eval.yaml` is
still reported alongside the headline, 0.3 m included, so the change stays
auditable. Re-measure with `experiments/03_depth_tolerance.py`.

One thing this did *not* explain: the sharply bimodal orientation errors
GE-0028 documented are not mainly a matching artefact. Tightening the tolerance
leaves the fixture's share within 20 degrees at 0.000 and moves synthetic's
share within 5 degrees by about four points, under the five the experiment set
as the bar. Attribution ambiguity was real and is now fixed; it was not the
cause of the orientation problem, which remains open.

### 6.6 Experiments (each writes a figure + a row in `docs/results.md`)
1. Hough baseline on real FMI
2. Synthetic-only model on real FMI (the sim-to-real gap)
3. Realism ablation (artefacts on/off)
4. With vs without pretraining
5. Label efficiency: fine-tune on 0, 10, 25, 50, 100 m of real labelled depth
6. Cross-well: tune on 16A, test on 16B
7. Review savings: share of picks needing human review at a confidence threshold, and remaining error

### 6.7 Product
- FastAPI: `POST /interpret` (DLIS upload or FORGE interval -> picks), `GET /picks/{run_id}`, `POST /review` (accept / edit / reject, saved for later fine-tuning), `GET /health`
- Viewer: image strip with sinusoids coloured by confidence, tadpole plot, stereonet + rose diagram vs expert, "review queue" sorted by lowest confidence
- All API outputs use the contract schema
- Public demo (`apps/web/`): the same four pictures and the same contract records, pre-rendered by `experiments/export_web_demo.py` and served as static files by Vercel for free (ADR 0004). It replays **recorded** runs and says so; live interpretation needs the local stack, because `torch` is far too large for a serverless function and the Streamlit viewer needs a process that stays alive

---

## 7. Working with multiple agents

Agent definitions live in `.claude/agents/*.md` (YAML frontmatter: `name`, `description`, `tools`, optional `model`).

| Agent | Owns (may edit) | Must not edit |
|---|---|---|
| `architect` | `docs/adr`, `libs/contract`, `tickets/` (creating and splitting) | Module internals |
| `data-engineer` | `modules/*/src/*/io`, `data/MANIFEST.md`, DVC config | Models, frontend |
| `ml-engineer` | `modules/dipnet/src/dipnet/{synth,model,fit,eval,baseline}`, `experiments/` | API, infra |
| `backend` | `services/` | Model code |
| `frontend` | `apps/` | Backend logic |
| `devops` | `.github/`, `infra/`, `pyproject.toml` tooling | Feature code |
| `reviewer` | Nothing (read-only; writes review comments only) | Everything |
| `geo-advisor` | Nothing (read-only; checks geological sense) | Everything |

**Rules**
1. One agent, one ticket, one branch. Parallel agents use separate git worktrees: `git worktree add ../ge-0007 -b ge-0007-dlis-reader`.
2. Need a change outside your area? Open a new ticket; do not edit.
3. Write tests first for anything in `geometry`, `eval` and `contract`.
4. **A green CI run is what merges to `main`**, and it is the only gate:
   the `/work-ticket` loop merges its own PR with `gh pr merge --squash` once
   CI is green, and never before. Work done outside that loop merges exactly
   the same way, on the same green run - no PR waits for a human review.
   Branch protection now *matches* that rule rather than contradicting it:
   `main` requires the `checks` and `fixture-eval` contexts and nothing else,
   so `--admin` is no longer used (GE-0030, GE-0046, GE-0050).
5. At the end of every session, update the ticket's "Notes / handoff" section (use the `session-commander` skill if available).
6. Steven's own skills to use when available: `puzzle-splitter` (plan -> tickets), `code-council` (reviews), `session-commander` (handoffs), `prd-progress-report` (status vs this file), `p10-coding-rules` (code style).

---

## 8. Tickets

Tickets are Markdown files that move between `tickets/backlog/`, `doing/`, `review/`, `done/` with `git mv`.

Filename: `GE-0007-dlis-reader.md`. Template (`tickets/TEMPLATE.md`):

```markdown
---
id: GE-0000
title: Short imperative title
module: dipnet | contract | infra | api | viewer | docs
owner: agent-name or steven
priority: high | medium | low
depends_on: []
branch: ge-0000-short-name
---
## Goal
One or two sentences.

## Acceptance criteria
- [ ] Testable statement
- [ ] Testable statement

## Notes / handoff
What was done, what is left, gotchas.
```

Commit messages and PR titles start with the ticket ID: `GE-0007: parse FMI image frames`. CI validates ticket frontmatter.

---

## 9. Engineering standards

- Python 3.11, type hints everywhere, `ruff` (lint + format), `pyright` or `mypy` for type checks, `pytest` (+ `hypothesis` for geometry)
- Small fixture files in `tests/fixtures/` (cropped, a few MB at most) so CI never needs the real datasets
- Configs in YAML; no magic numbers in code
- Every experiment is a script, not a notebook, and is reproducible from a config + seed
- Logging, not prints; clear error messages for bad DLIS input

### CI/CD
| Trigger | Workflow | Does |
|---|---|---|
| PR, and every push to one | `ci.yml` | ruff, type check, pytest (changed modules), ticket frontmatter check, Docker build check. A bare branch push is not a trigger: with both events on, every sha was checked twice (GE-0063) |
| Merge to `main` | `cd.yml` | Build and push images to GitHub Container Registry, which `infra/compose.yaml` and CI pull. Skipped when the merge changes only `tickets/`, `docs/` or Markdown, which would otherwise republish identical images (GE-0063). The public demo is **not** deployed from here: Vercel serves `apps/web/` through its own Git integration, with no secret and no deploy step (ADR 0004) |
| Nightly | `nightly-eval.yml` | Run a small DipNet eval on a FORGE sample; post scores; fail if they drop past a threshold |
| Tag `v*` | `release.yml` | Changelog, versioned images, model card |

Branch protection on `main`: the `checks` and `fixture-eval` contexts must pass and `strict` is on. Nothing else is required - no approval, no code-owner review, no conversation resolution. GE-0050 removed those: `@StevenRHL` is the sole contributor and GitHub does not let an author approve their own PR, so `required_approving_review_count: 1` was a condition that could never be met, and every merge went through `gh pr merge --admin`, which bypassed the required contexts along with the review. So the sanctioned path is now `gh pr merge --squash` on a green run, `--admin` is not used, and the contexts are enforced for real instead of waived alongside the review they were bundled with. A separate ruleset ("main protection") blocks deletion and force-pushes of `main` and **nobody can bypass it**, admins included. Pre-commit hooks locally.

---

## 10. Initial backlog (create these as ticket files in order)

### Phase 0: Foundation
- **GE-0001** Repo skeleton per section 5, `pyproject.toml`, empty packages, `CLAUDE.md` pointer, `.gitignore` (data, models, `.venv`)
- **GE-0002** Agent files in `.claude/agents/` per section 7
- **GE-0003** Tickets system: folders, `TEMPLATE.md`, `README.md`, and a script that validates frontmatter
- **GE-0004** `ci.yml`: lint, type check, tests on the empty packages (green from day one) + pre-commit
- **GE-0005** `libs/contract`: Pydantic models for section 5 schema + tests + `docs/contract.md`
- **GE-0006** ADR 0001 (monorepo + contract boundary) and ADR 0002 (data stays out of git)

### Phase 1: Real data (week-1 gate)
- **GE-0007** Download script for FORGE datasets with checksums + `data/MANIFEST.md` (record the size when a download goes over 2 GB)
- **GE-0008** DLIS reader: FMI image array, depth, azimuth, pad mask (`dlisio`)
- **GE-0009** Expert picks loader for 16A and 16B + class mapping table
- **GE-0010** Alignment check: plot picks over images; fit depth shift if needed; write findings to `docs/results.md`
- **GE-0011** Tiny cropped fixtures for CI

### Phase 2: Geometry, baseline, generator, evaluation
- **GE-0012** `geometry.py`: sinusoid <-> plane maths with property tests
- **GE-0013** Evaluation module (matching, F1, orientation error, calibration)
- **GE-0014** Hough baseline + experiment 1
- **GE-0015** Synthetic generator v1 with switchable artefacts + sample gallery next to real FMI

### Phase 3: Model
- **GE-0016** U-Net training on synthetic data
- **GE-0017** RANSAC fitting from predicted masks
- **GE-0018** First real evaluation on 16A + experiment 2
- **GE-0019** Ensemble confidence + calibration + experiment 7
- **GE-0020** Masked-autoencoder pretraining + experiments 4 and 5 (cut first if time runs short)
- **GE-0021** Cross-well test on 16B + experiment 3 and 6

### Phase 4: Product and release
- **GE-0022** FastAPI service (section 6.7) using the contract schema
- **GE-0023** Streamlit viewer
- **GE-0024** Docker Compose + `cd.yml` + `nightly-eval.yml`
- **GE-0025** README results, limitations, citations, demo video, v0.1.0 tag

**Gates:** GE-0010 (data lines up) before Phase 2; GE-0018 (beats Hough baseline) before Phase 4 polish.

---

## 11. Guardrails for Claude Code

- **No approval gates.** These five used to need Steven's sign-off and now need a *recorded decision* instead - do the thing, and write what you did and why into the ticket's Notes / handoff: downloading more than 2 GB, changing `libs/contract` (which also needs an ADR, written by whoever makes the change), adding a new dependency that needs system packages, deleting files, or changing the splits. The audit trail is the point; waiting for a human is not. Nothing in this repository requires Steven's confirmation or answer before work proceeds (GE-0046).
- Never commit data, model weights or secrets. Never rehost datasets; link and cite them.
- Never report a number that is not produced by a script in `experiments/` and logged in `docs/results.md`.
- Never claim DipNet beats commercial software. The claim is: "open benchmark on public SLB FMI data".
- When acceptance criteria are unclear, take the most defensible reading, write that reading into the ticket, and proceed.
- Keep the out-of-scope modules (`logs`, `seismic`, `floodpilot`) as empty placeholders until a ticket brings them into scope.

---

## 12. Later stages (context only, do not build yet)

1. **Uncertainty contract hardening** shared across modules
2. **Seismic scale-up on FORGE:** DipNet fracture-intensity logs as labels, seismic attributes along well paths, leave-one-well-out model, fracture-direction cross-check (FORGE 3D seismic: https://www.osti.gov/biblio/1542059 ; velocity model: https://www.osti.gov/dataexplorer/biblio/dataset/1989942)
3. **FloodPilot MVP** on the Egg Model with OPM Flow (surrogate + CMA-ES/PPO + simulator verification)
4. **Capstone:** value-of-information experiment (which data is worth buying)

Plan documents (Steven's): DipNet plan, FloodPilot MVP plan, and the "Pixel to Decision" program plan in Claude.
