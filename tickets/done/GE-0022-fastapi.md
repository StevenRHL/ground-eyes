---
id: GE-0022
title: Build the FastAPI service
module: api
owner: backend
priority: medium
depends_on: [GE-0005, GE-0017]
branch: ge-0022-fastapi
---
## Goal
Serve DipNet interpretations through an API that speaks the contract schema.

## Acceptance criteria
- [x] `POST /interpret` (DLIS upload or FORGE interval -> picks), `GET /picks/{run_id}`, `POST /review` (accept / edit / reject, stored for fine-tuning), `GET /health`
- [x] All outputs use `ge_contract` models
- [x] Long inference runs in `services/worker`
- [x] Endpoint tests with the FastAPI test client and fixtures

## Notes / handoff

All four met. **One deviation to object to if you want it back:** the DLIS
upload is `POST /interpret/upload` rather than a second shape of
`POST /interpret`. FastAPI cannot describe a JSON body and a multipart form on
one operation without the schema marking both optional, which would let a
client send neither and still get a 202 for a run that cannot start. Both
halves of the criterion work; they are two paths.

### What was built

- `ge_worker.jobs` - run numbers, an in-memory store and a one-worker thread
  pool. One worker on purpose: an interpretation holds a whole borehole image,
  three gigabytes for 16A, so two at once is how the service gets killed rather
  than how it goes faster.
- `ge_worker.interpret` - mask from the model, sinusoids from RANSAC, records
  from `Pick.as_record`. Nothing reimplemented; it holds the three together.
- `ge_worker.reviews` - append-only JSON Lines under `outputs/` (gitignored).
- `ge_api.schemas` / `ge_api.app` - the envelopes and the four endpoints.
- 64 tests across the two services; the whole lot in 2.5 s.

### Three decisions worth knowing about

**Nothing heavy happens in a handler.** `POST /interpret` returns 202 with a run
number and the client comes back to `GET /picks/{run_id}`, which answers 202
while the run is going and 200 when it is done - so "not yet" is
distinguishable from "here they are", which 200-with-an-empty-list is not.

**The service refuses to interpret without a model.** With no checkpoint a run
fails carrying that sentence, rather than falling back to the edge detector and
serving the result as if a model had produced it. GE-0018 measured how
differently those two read on real rock and nothing in a record would tell a
client which it got. `GET /health` reports `model_available` so this is visible
before anyone tries - a deployment with no weights is otherwise up, healthy and
unable to answer the only question it exists for.

**The contract is nested, not restated.** `PicksResponse` carries
`list[UncertaintyRecord]` exactly as the worker produced them, so the JSON a
client sees is the contract's JSON and `UncertaintyRecord` is the name in the
published OpenAPI schema. A test asserts that last part, because an API that
defined its own pick shape would be a second interface drifting from the first.

### A bug worth recording

The handlers first took their collaborators through FastAPI's `Depends` with an
alias declared inside `create_app`. FastAPI resolves annotations against
*module* globals, so the alias was invisible to it and `wired` silently became
a **query parameter** - every endpoint answered 422 for a missing query field.
The dependency layer was adding nothing (`create_app(services)` is already the
seam), so it was removed rather than fixed. Worth remembering before anyone
reintroduces `Depends` in a closure.

### What is not here

- **No deployment.** No Dockerfile command, no uvicorn entry point wired up,
  nothing served. That is GE-0024, which already lists replacing the
  placeholder `CMD`s as its remaining work.
- **No authentication, no rate limiting, no persistence.** The job store is a
  dict and dies with the process. The seam is the type: swapping in Redis is a
  change in `ge_worker.jobs` and nowhere else.
- **`GROUND_EYES_CHECKPOINT` is named in the error message but nothing reads
  it.** `default_services(checkpoint=...)` takes the path as an argument;
  whoever wires the deployment should read the environment there.
- The confidences served are the fitter's azimuth-coverage-times-support score,
  not probabilities. GE-0019 calibrates them; until then the field is filled
  because the contract requires it and means what `dipnet.fit` means by it.
