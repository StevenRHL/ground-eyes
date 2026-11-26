---
id: GE-0054
title: Build the static public demo that Vercel serves
module: viewer
owner: frontend
priority: medium
depends_on: [GE-0053]
branch: ge-0054-static-web-viewer
---
## Goal
A single static page a reviewer can read in two minutes: the four pictures over
real FORGE rock, the numbers behind them, the sim-to-real gap, and a review
queue that works - no framework, no build step, no backend.

## Acceptance criteria
- [ ] `apps/web/` with `index.html`, `app.js`, `style.css`, `vercel.json` and
      no `package.json` or `requirements.txt`, so Vercel detects a static
      project and builds nothing
- [ ] **What this is**, stated up front: recorded runs, the command that
      reproduces them, the granite-not-sedimentary caveat (MVP.md section 3),
      and "open benchmark on public SLB FMI data" - never "beats commercial
      software" (section 11)
- [ ] Run viewer: choose a run, see strip, tadpole, stereonet and rose, with
      the picks table beside them
- [ ] The sim-to-real gap section: synthetic beside real, with the
      `09-domain-gap` figures
- [ ] Results table built from `data/results.json`, every figure traceable to
      `docs/results.md`. **No number typed into the HTML**
- [ ] Review queue in `runs.json`'s precomputed order, with accept / edit /
      reject held in browser state and a download button emitting the same
      JSONL shape `ge_worker.reviews.ReviewStore` writes - this is how MVP.md
      section 6.7's "saved for later fine-tuning" is honoured with no backend
- [ ] Citations for every dataset, per `data/MANIFEST.md` and MVP.md section 4,
      including the CC BY 4.0 attribution the committed figures require
- [ ] Readable on a phone and legible in both colour schemes; no horizontal
      page scroll
- [ ] Works from `file://` and from `python3 -m http.server`, so it can be
      checked without deploying
- [ ] `uv run pytest`, `ruff`, `mypy` green (the Python gate is unaffected -
      this ticket adds no Python)

## Notes / handoff
Split out of GE-0024 by GE-0052; ADR 0004 is the decision this implements, and
GE-0053 produces everything under `apps/web/data/`.

**No JavaScript plotting, deliberately.** The figures arrive pre-rendered from
`ge_viewer.plots`. MVP.md section 3's sinusoid equation stays in Python only:
`ge_viewer.plots.trace_depths` is already checked against `dipnet` by
`TestTraceAgreesWithDipnet`, and a JavaScript copy of that formula would have no
equivalent guard. This page lays out images and tables; it does not do geometry.

**The one human step, once, no payment card:** vercel.com, Continue with
GitHub, Add New Project, import `StevenRHL/ground-eyes`, set **Root Directory**
to `apps/web`, framework preset **Other**, deploy. Every later push to `main`
redeploys and every PR gets a preview URL. Nothing is added to this repository -
no token, no secret.

Hobby is free and fits a portfolio (non-commercial), and it deploys from a
private repository, so the code stays private while the site is public.

**Keep it honest about what it cannot do.** There is no upload, no
`POST /interpret`, no live inference - ADR 0004 explains why, and the page
should link the local stack (`docker compose up`) as where those live rather
than pretending the buttons are missing by oversight.
