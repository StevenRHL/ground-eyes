---
id: GE-0052
title: Record the static Vercel demo decision and split the work out of GE-0024
module: docs
owner: architect
priority: medium
depends_on: [GE-0046]
branch: ge-0052-static-vercel-demo
---
## Goal
Write the ADR for serving the public demo as static files on Vercel instead of
standing up a container host, and reshape the tickets and documents that
assumed the latter.

## Acceptance criteria
- [x] `docs/adr/0004-static-vercel-demo.md`: why a container host is out (the
      three structural blockers, with the measured numbers), why the bundle is
      committed, what the page may claim, and the alternatives - including the
      one that would be better if the no-new-accounts constraint ever lifts
- [x] Indexed in `docs/adr/README.md`
- [x] MVP.md updated where it assumed a hosted deploy: section 5's layout tree
      gains `apps/web/`, section 6.7 describes the public demo and what it
      cannot do, section 9's CD row drops the Render/Railway/Fly shortlist
- [x] **No definition-of-done target reworded.** Section 2 is untouched: this
      ticket changes how the product is served, not what the MVP owes
- [x] `cd.yml`'s deploy job reframed: the public site is not deployed from CI,
      and the step summary says where it does come from
- [x] `docs/ci-cd.md` and `infra/docker/README.md` agree with that, and the
      manual-setup table names the one-time Vercel import instead of a secret
      that is no longer the plan
- [x] GE-0053 and GE-0054 created with criteria specific enough to work from
- [x] GE-0024 rescoped: the deploy-host criteria removed as superseded, the
      local-stack criteria kept and sharpened
- [x] GE-0025 gains the live URL, and still says the demo video needs a person
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Why this exists.** GE-0024 was blocked on a hosting account - the only
remaining item in the repository that needed Steven's credentials rather than a
recorded decision. The constraint set on 2026-11-26 was that the end product
cost nothing and add no third-party accounts: Vercel, GitHub and the laptop.

**Vercel cannot run this stack**, and the ADR records why in full. In short:
the viewer is Streamlit (a process that must stay alive), `JobStore` is in
memory (so `POST /interpret` and `GET /picks` cannot land in different
processes), and `torch` is 596 MB against a serverless cap near 250 MB. None of
that is tunable.

What it *can* do is serve files. So the laptop computes, git carries a small
derived bundle, and Vercel hosts it. The bundle has to be committed because it
cannot be built in CI - ADR 0002 keeps weights out of git, so no runner has
any.

**The honesty constraint is the part to not lose.** The page replays recorded
runs. MVP.md section 11 forbids reporting a number no script produced, so every
figure on the site is read from `docs/results.md` through
`dipnet.eval.results.read_result` at export time, and the page states what it
is rather than implying live inference. GE-0053 and GE-0054 both carry that as
a criterion.

**Deliberately not done here:** nothing is deleted. `cd.yml`'s
`DEPLOY_HOOK_URL` path still works and is kept as the route for a container
host, should one ever be wanted; it is demoted in the documentation rather than
removed, because removing a working capability to express a preference is a
worse trade than a paragraph saying it is not the current plan.

---

## Done 2026-11-26

**ADR 0004 is written and accepted**, and it is the artefact this ticket
exists for. The three blockers are recorded with the evidence rather than
asserted: `apps/viewer` is Streamlit (a process that must stay alive),
`ge_worker.jobs.JobStore`'s own docstring says it is *"In memory, and safe to
touch from the queue's threads"*, and `ge-api` reaches `torch` through
`ge-worker` to `dipnet` where the installed library measures **596 MB** against
a serverless bundle cap near 250 MB. Each was checked in the repository, not
recalled.

**The decision in one line:** the laptop computes, git carries a small derived
bundle, Vercel serves it as static files. Free, no container, no secret, and
one human action ever - a project import with no payment card.

**The committed bundle is the only part that needed justifying**, and it is
justified by extension rather than exception. ADR 0002 decision 1 keeps heavy
things out of git, and decision 5 of the same ADR already admits the GE-0011 CI
fixtures as "small, derived, and attributed in the manifest". ADR 0004 admits
`apps/web/data/` on identical grounds and inherits the obligations: a 20 MB
budget asserted by a test (GE-0053), derived figures only, and the CC BY 4.0
citations on the page (GE-0054). `docs/figures/pick-alignment-overlay.png`
already commits expert picks drawn over the real 16A image, so this is the
established line and not a new one.

**It also has to be committed, which settles it.** The bundle cannot be built
in CI: ADR 0002 gitignores `models/` and `*.pt`, so no runner has weights.
Only the laptop can produce it. That turns "should we commit derived output"
into "commit it or have no demo".

**Nothing was deleted.** `cd.yml`'s `DEPLOY_HOOK_URL` path still works and is
documented as the route for a container host if one is ever wanted - demoted in
`infra/docker/README.md` and `docs/ci-cd.md` rather than removed. Deleting a
working capability to express a preference is the worse trade, and deletion is
a recorded decision under MVP.md section 11 that this ticket had no reason to
make. `infra/docker/README.md` additionally notes the thing that route would
still need and ADR 0004 did not decide: somewhere for a checkpoint to live, or
a hosted API serves `model_available: false`.

**Definition of done untouched, deliberately.** MVP.md section 2 is not edited
by this ticket. Line 8 asks that `docker compose up` runs the stack locally,
which this does not change and GE-0024's rescoped half still delivers; line 10
asks for a demo video, which a URL does not replace. Section 2 says "Never
quietly change a target", and a ticket that makes serving cheaper is exactly
the kind that would be tempted to.

**Scope note on GE-0024.** Its `release.yml` criterion was already met by
GE-0027 and was sitting unticked, so it is dropped from the criteria rather
than left looking outstanding. Its deploy-host criteria are removed as
superseded. What remains is local-only and needs no account: the three
placeholder `CMD`s (whose comment "the CMDs are placeholders because the
packages are still placeholders" is now stale - GE-0022 and GE-0023 landed the
real packages), the commented-out compose healthcheck, and pointing the nightly
at a model.

### What is left

- **GE-0053** exports the bundle, **GE-0054** builds the page, then **GE-0025**
  links the URL. GE-0024 is independent and can run in parallel.
- **The Vercel import is Steven's**, once, and it is the only account action in
  the program now that GE-0050 removed the branch-protection one. Instructions
  are in `docs/ci-cd.md`'s manual-setup table and in GE-0054's notes.
- Nothing is blocked on it: GE-0053 and GE-0054 are both verifiable locally
  with `python3 -m http.server`, so the site can be finished and reviewed
  before the project is ever connected.

### Gotchas for the next person

- **Do not let a number be typed into the HTML.** Every figure on the page must
  come from `docs/results.md` through `dipnet.eval.results.read_result`, which
  is why GE-0053 carries a test asserting `results.json` equals what
  `read_result` returns. MVP.md section 11 is the rule; `experiments/build_proposal.py`
  is the precedent to copy.
- **Do not re-plot in JavaScript.** `ge_viewer.plots.trace_depths` repeats
  MVP.md section 3's sinusoid equation and is only safe because
  `TestTraceAgreesWithDipnet` checks it against `dipnet`. A JavaScript copy
  would have no such guard, which is why ADR 0004 rules it out and GE-0054 adds
  no geometry.
- `apps/web/` is intentionally **not** a `uv` workspace member and has no
  `package.json`. Adding either would make Vercel try to build it and would
  pull the static site into the Python gate for no benefit.
- The exported manifest records the checkpoint and threshold per run. That is
  what makes a stale bundle visible after GE-0049, GE-0020 or GE-0034 changes
  the model - the site does not otherwise know it is out of date.
