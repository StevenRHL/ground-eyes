# ADR 0004: The public demo is static files on Vercel, not a hosted service

## Status

Accepted (2026-11-26)

## Context

MVP.md section 2's definition of done needs no public URL at all: line 8 asks
only that `docker compose up` runs the stack **locally**. But section 1's
audience is SLB data science and other energy employers, and a reviewer opens a
link. They do not clone a private monorepo, install `uv`, and bring up three
containers.

GE-0024 carried a deploy target for that purpose, and MVP.md section 9 named a
shortlist — Render, Railway or Fly.io. Each needs an account, and in practice a
payment method. The constraint on this program is that the end product costs
nothing and adds no third-party accounts: **Vercel, GitHub and the laptop.**

Vercel cannot run this stack. That is three independent structural facts, not a
configuration problem:

1. **The viewer is Streamlit.** `apps/viewer` is a long-lived Tornado server
   holding a WebSocket open per browser session. Vercel runs functions that
   wake, answer one request and exit. No Vercel product keeps such a process
   alive.
2. **Run state is in memory.** `ge_worker.jobs.JobStore` describes itself as
   *"Runs by run number. In memory, and safe to touch from the queue's
   threads."* `POST /interpret` creates a run and `GET /picks/{run_id}` reads it
   back; on serverless those calls can land in different processes, and the run
   is simply gone. Fixing that means an external database — a new account, which
   is the thing being avoided.
3. **Torch does not fit.** `ge-api` depends on `ge-worker`, which depends on
   `dipnet`, which depends on `torch`. The installed `torch` is **596 MB**
   against a serverless bundle cap around 250 MB. The CPU-only wheel does not
   fit either. Nothing in this repository's code is over the limit; the
   dependency is, before any of it is added.

So the question is not *how* to host this on Vercel. It is what a free static
file host can honestly serve.

## Decision

**The laptop computes, git carries the result, Vercel serves it as static
files.**

1. **No code runs in the cloud.** `apps/web/` is plain HTML, CSS and JavaScript
   with no framework and no build step, so Vercel compiles nothing. No
   containers, no serverless functions, no secrets, no tokens.
2. **The bundle is generated locally and committed.** One script,
   `experiments/export_web_demo.py` (GE-0053), renders the figures and writes
   the records to `apps/web/data/`. It is committed rather than built in CI
   **because it cannot be built in CI**: `models/` and `*.pt` are gitignored
   under ADR 0002, so no runner has weights. Only the laptop can produce this.
3. **Figures come from the existing plotting code.** The exporter drives
   `ge_viewer.plots` — `image_strip`, `tadpole`, `stereonet`, `rose_diagram` —
   so the public page and the Streamlit viewer draw the same pictures from one
   implementation. Nothing is re-plotted in JavaScript. In particular MVP.md
   section 3's sinusoid equation stays in Python only; `trace_depths` is already
   tested against `dipnet` (`TestTraceAgreesWithDipnet`) and a JavaScript copy
   would have no such guard.
4. **Every number is read from `docs/results.md` at build time**, through
   `dipnet.eval.results.read_result`. This is the same pattern GE-0039
   established for the program proposal. MVP.md section 11 forbids reporting a
   figure no script produced, and a hand-typed number on a web page is exactly
   that failure.
5. **The page says what it is.** It replays *recorded* runs and names the
   command that reproduces them. It does not imply live inference, and it keeps
   the granite-not-sedimentary caveat and the "open benchmark on public SLB FMI
   data" framing from MVP.md sections 3 and 11.
6. **Streamlit stays.** "Vercel only" means Vercel is the only *deployment
   target*. The interactive viewer, the FastAPI service and the worker remain
   the local stack under `docker compose up`, which is what definition-of-done
   line 8 actually asks for and what GE-0023 delivered.
7. **Deployment needs nothing in this repository.** Vercel's own Git
   integration redeploys on push to `main` and gives every pull request a
   preview URL. There is no `DEPLOY_HOOK_URL`, no CI deploy step and no
   credential. The single human action is a one-time, no-payment-card project
   import.

### On committing derived artefacts

ADR 0002 decision 1 says nothing heavy enters git. This does not reopen it.
Decision 5 of that same ADR already admits a class of file — the GE-0011 CI
fixtures — on the grounds that they are *"small, derived, and attributed in the
manifest"*. The web bundle is admitted on identical grounds and inherits the
same obligations:

- **Small**, with a hard budget: `apps/web/data/` stays under 20 MB, asserted
  by a test rather than trusted. Expect roughly 400 KB per run.
- **Derived**, never raw: rendered figures and model output records. No DLIS, no
  weights.
- **Attributed**: FORGE is CC BY 4.0, so redistribution is permitted *with
  attribution*, and the page carries the citations from `data/MANIFEST.md`.

`docs/figures/*.png` are already committed on the same reasoning, including
`pick-alignment-overlay.png`, which renders expert picks over the real 16A
image.

## Consequences

- There is a free, public, zero-maintenance URL, and no bill can arrive.
- **No live interpretation in public.** No DLIS upload, no `POST /interpret`
  from the internet. This is the real cost of the decision and the page states
  it rather than hiding it.
- The site is only as current as the last export. Regeneration is one command,
  so GE-0049, GE-0020 and GE-0034 each refresh it; but a stale bundle is now a
  thing that can happen, and the exported manifest records the checkpoint and
  threshold each run was produced with so staleness is visible.
- The repository grows slowly with each export. The budget test is what keeps
  that honest.
- The site will publish the current numbers — precision 0.180 on real 16A, a
  mask several times too dense on real granite, orientation at chance on a well
  whose azimuth reference GE-0026 could not establish. That is the point of an
  open benchmark, and the caveats are part of the page, not a footnote.
- Deploying from a private repository to a public site means code stays private
  while results are public. That is intended.

## Alternatives considered

**A container host (Render, Railway, Fly.io) — the original section 9 plan.**
Would have supported live inference and needed no architectural change. Rejected
on cost and accounts: all three want billing details for anything always-on,
free tiers cold-start or sleep, and the 596 MB torch image plus a 16 MB
checkpoint is not a comfortable fit for a free tier. It also would not have
worked without first solving where weights live, since they are not in git.

**Hugging Face Spaces.** Technically the best fit of any option: Docker Spaces
run a real long-lived container, the free CPU tier expects large ML
dependencies, and ML reviewers already look there. Rejected only because it is
another third-party account, which the constraint excludes. If that constraint
is ever relaxed, this is the option to revisit first, and it would restore live
inference.

**Vercel Python serverless functions for the read-only endpoints**
(`/picks`, `/experts`, `/health`). Would make the contract API genuinely live
rather than a set of JSON files. Rejected as a second API implementation to keep
in step with `services/api` for no new capability — it still could not
interpret anything, because of torch — and the static files already carry the
contract schema verbatim.

**A React or Next.js front end**, as MVP.md section 5 anticipates
("Streamlit for MVP; React later"). Rejected *for now*: it adds a Node
toolchain to a `uv`/Python monorepo and, worse, re-implements the strip,
tadpole, stereonet and rose in JavaScript — a second plotting implementation,
and a second copy of the sinusoid equation, with no equivalent of
`TestTraceAgreesWithDipnet` to keep it honest. When a React viewer is genuinely
wanted, Vercel is the right host for it and this ADR does not stand in the way.

**Keeping no public URL at all.** Entirely defensible: the definition of done
does not ask for one, and GE-0025's demo video covers the audience need. This
ADR exists because a link is cheap once the figures are already being rendered
by a script, not because the MVP requires it.
