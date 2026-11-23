---
id: GE-0023
title: Build the Streamlit viewer
module: viewer
owner: frontend
priority: medium
depends_on: [GE-0022]
branch: ge-0023-viewer
---
## Goal
A viewer for picks and the review queue.

## Acceptance criteria
- [x] Image strip with fitted sinusoids coloured by confidence (with legend)
- [x] Tadpole plot; stereonet + rose diagram vs expert
- [x] Review queue sorted by lowest confidence, wired to `POST /review`
- [x] Reads data from the API only

## Notes / handoff

All four met, but **two of them needed the API extended first**, and Steven
approved doing that inside this ticket rather than opening a backend one.

### The gap this ticket started with

Criteria 1 and 2 ask for an image strip and a stereonet "vs expert". Criterion 4
says the viewer reads data from the API only. The API as GE-0022 shipped it
served neither pixels nor expert picks, and MVP.md section 6.7 does not list
them, so two criteria were unbuildable as written. Two endpoints were added:

- `GET /image/{run_id}` - the strip the run read, rendered to a PNG, **with the
  extent it covers**. The extent is the load-bearing part: the viewer overlays
  sinusoids on this picture and they only land correctly if the picture says
  which depths and azimuths its edges are. It carries the hole diameter too,
  because a dip becomes a trace only through the borehole's width.
- `GET /experts/{well}` - published picks as contract records, marked
  `source="expert"` so a client can never mistake one for a prediction.

`Job` now remembers the well and depth range it read, since the records alone
cannot say which strip they came off.

### The deliberate duplication, and the test that makes it defensible

`ge_viewer.plots.trace_depths` repeats MVP.md section 3's sinusoid equation
instead of importing `dipnet.geometry`. The alternative was for `apps/viewer` to
depend on `dipnet`, which pulls torch and dlisio into a presentation layer and
crosses the module boundary MVP.md section 5 draws.

A copy of a formula is only safe if something checks it against the original, so
`TestTraceAgreesWithDipnet` parametrises five attitudes and asserts the viewer's
cosine matches `dipnet.geometry.sinusoid_depth_m` to 1e-9. **If that test is
ever deleted, the duplication stops being defensible.**

### What was built

- `ge_viewer.client` - the only thing in the viewer that fetches anything.
  Nothing else opens a file or imports `dipnet`, which is what makes criterion 4
  true rather than merely intended.
- `ge_viewer.plots` - four pure functions, from records to figures: strip with
  confidence-coloured sinusoids and a colourbar, tadpole, equal-area stereonet
  of poles, rose. No Streamlit anywhere in them.
- `ge_viewer.app` - the Streamlit glue and the review queue.
- `ge_worker.imagery` - strip rendering, pad gaps transparent.
- 32 tests, including three that run the viewer against the **real API in
  process** through FastAPI's `TestClient`, so a field renamed on either side
  of the wire fails in CI rather than in a browser.

### A thing the contract settled for me

`UncertaintyRecord.confidence` is a required `float`, not optional. The first
version of the queue and the plots carefully handled a missing confidence; that
was dead code that could never run, and the tests that covered it were
constructing records the contract rejects. Removed rather than tested.

### What is not here

- **No deployment.** `docker compose up` still will not bring the viewer up -
  GE-0024 owns replacing the placeholder `CMD`s, and this is the second ticket
  to say so.
- **The review queue shows 25 picks at a time and does not paginate.** With the
  current model returning 758 candidates over 80 blocks (GE-0019), a reviewer
  sees the 25 least confident and no way to reach the rest. That is the right
  order to work in, but it is not a complete queue.
- **The confidence colouring spans 0 to 1 regardless of the data.** Every
  calibrated confidence this model produces sits below 0.25 (GE-0019), so in
  practice the whole strip draws in the bottom fifth of the colour scale. Worth
  revisiting once the model's confidences spread out; rescaling to the data now
  would make a broken model look discriminating.
