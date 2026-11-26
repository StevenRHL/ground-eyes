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
- [x] `apps/web/` with `index.html`, `app.js`, `style.css`, `vercel.json` and
      no `package.json` or `requirements.txt`, so Vercel detects a static
      project and builds nothing
- [x] **What this is**, stated up front: recorded runs, the command that
      reproduces them, the granite-not-sedimentary caveat (MVP.md section 3),
      and "open benchmark on public SLB FMI data" - never "beats commercial
      software" (section 11)
- [x] Run viewer: choose a run, see strip, tadpole, stereonet and rose, with
      the picks table beside them
- [x] The sim-to-real gap section: synthetic beside real, with the
      `09-domain-gap` figures
- [x] Results table built from `data/results.json`, every figure traceable to
      `docs/results.md`. **No number typed into the HTML**
- [x] Review queue in `runs.json`'s precomputed order, with accept / edit /
      reject held in browser state and a download button emitting the same
      JSONL shape `ge_worker.reviews.ReviewStore` writes - this is how MVP.md
      section 6.7's "saved for later fine-tuning" is honoured with no backend
- [x] Citations for every dataset, per `data/MANIFEST.md` and MVP.md section 4,
      including the CC BY 4.0 attribution the committed figures require
- [x] Readable on a phone and legible in both colour schemes; no horizontal
      page scroll
- [~] Works from `python3 -m http.server`, so it can be checked without
      deploying. **`file://` is not achievable** and the criterion was wrong
      to ask for it - see the note below
- [x] `uv run pytest`, `ruff`, `mypy` green (the Python gate is unaffected -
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

---

## Done 2026-11-26

**The page is built and was driven in a real browser, not just written.** Six
run tabs, the four figures per run, the results table, the gap cards, a working
review queue and the citations. Verified at `127.0.0.1:8099`: 6 result rows, 4
gap cards, 6 tabs, 29 queue rows on the first window, every image loaded, and
no console errors.

**One criterion is not met, and it was mine and wrong.** It asked the page to
work from `file://` as well as over HTTP. It cannot: a page on a `file://`
origin is opaque, so the browser forbids it from `fetch`ing its own sibling
files, and this page reads `data/runs.json`. The options were to inline the
whole bundle into the HTML - which would break GE-0053's committed output shape,
now fixed by 20 tests - or to accept it.

The criterion's *purpose* - "so it can be checked without deploying" - is fully
met by `python3 -m http.server`, which is how the whole page was reviewed
before any deploy. So the wording over-specified the need. Rather than soften
it, it is marked `[~]` with this explanation, and the page now detects the
failure and prints the exact command to fix it instead of showing empty panels
that look like a broken deploy.

**I had to correct the page against this project's own rule.** The first draft
typed four measured figures into the prose - "about four times" the gradient,
"about 60 degrees" median, "four in five" picks, and a tolerance of
"plus or minus 0.2 m". Every one was true, and every one was exactly the
hard-coded-figure drift GE-0039 had to remove from the proposal ("five
hard-coded figures that had each been true once"). MVP.md section 11 allows
only figures a script produced and `docs/results.md` records.

They are gone. The qualitative claims are now qualitative ("several times",
"the score randomly oriented planes get", "most of its picks"), and the
tolerance is *read from `results.json`* into a `<span>` at load time, because
every row carries the tolerance it was scored at. A test asserts
`index.html` contains no three-decimal number at all - which is the shape every
metric in this project takes, since `dipnet.eval.report` writes them to three
places.

**A specificity bug that made a command unreadable.** `.panel.note code` (two
classes) beat `pre.cmd code` (one class), so the command block rendered dark
text on a dark background in dark mode - invisible, and only visible as a bug
in a screenshot. Narrowed to `.panel.note :not(pre) > code`, which cannot match
code inside a `pre` at all, so the two rules no longer compete. Checked in both
colour schemes afterwards.

**What the tests pin, in `apps/viewer/tests/test_web_demo_page.py`.** The page
is static, so there is nothing to import - what can drift is its agreement with
the Python it depends on:

- **The review download is the service's own format.** The keys `asJsonl`
  writes are read out of the JavaScript and compared with
  `ge_worker.reviews.Review.as_json`, and a line the page would write is parsed
  by `Review.from_json`. Both were also checked by hand: a real download from
  the browser round-tripped through the service's parser. Without this, a
  renamed field would silently make the downloaded file unloadable.
- **No metric is typed into the markup**, and the results table body is empty
  in the HTML.
- **No geometry in JavaScript.** `Math.tan`/`cos`/`sin`/`atan` appearing in
  `app.js` fails the suite. MVP.md section 3's equation is safe in
  `ge_viewer.plots.trace_depths` only because `TestTraceAgreesWithDipnet`
  checks it against `dipnet`; a JavaScript copy would have no such guard
  (ADR 0004).
- The granite caveat and the "open benchmark" framing are present, and
  "beats commercial" and friends are absent.

It lives under `apps/viewer/tests/` because that is a collected `testpath` and
`apps/` is one owner's area. Giving `apps/web/` its own test directory needs a
root `pyproject.toml` change, which is a different owner and a different
ticket.

**Responsive behaviour: verified in part, and stated honestly.** No
page-level horizontal scroll at any point, and squeezing the content column to
320 px confirmed the wide tables scroll *inside* their own `.scroll` box rather
than pushing the page. The CSS is mobile-first - single column by default,
multi-column only above `52rem` - so narrow viewports get the stacked layout by
construction. What I could **not** do is resize the viewport in this browser;
the resize tool reported success and the viewport stayed at 1800 px. So the
phone layout is verified by construction and by the containment test, not by a
screenshot at phone width. Worth a look on a real phone once it is deployed.

Both colour schemes were checked by rendering the light palette over the dark
one and screenshotting each.

### What is left

- **The Vercel import, which is Steven's and takes about five minutes:**
  vercel.com -> Continue with GitHub -> Add New Project -> import
  `StevenRHL/ground-eyes` -> **Root Directory `apps/web`**, framework preset
  **Other** -> Deploy. Free Hobby, no payment card, deploys from a private
  repository. Nothing is added to this repository afterwards.
- **GE-0025** links the URL in the README once it exists.
- A look at the deployed page on a real phone, per the note above.

### Gotchas for the next person

- **`apps/web/` must stay free of `package.json` and `requirements.txt`.**
  Either one makes Vercel try to build the directory instead of serving it.
- **Do not add a number to `index.html`.** The three-decimal test will fail,
  and it is right to: read it from `results.json` as the tolerance now is.
- The review queue's `edit` means "needs correcting", not a substituted
  orientation - the page offers no way to enter one, so `corrected` is always
  `null`. The service only requires `corrected` for an edit *it* stores, so the
  file still loads; `asJsonl`'s comment says so.
- `vercel.json` caches `data/` for only five minutes. A long cache would leave
  a regenerated bundle invisible to anyone who had already visited.
- The strip is drawn on white deliberately (`figure img { background: #fff }`):
  the matplotlib figures have transparent pad gaps, and on a dark page those
  would otherwise fill with the page background and read as rock.
