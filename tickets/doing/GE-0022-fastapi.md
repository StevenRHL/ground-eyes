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
- [ ] `POST /interpret` (DLIS upload or FORGE interval -> picks), `GET /picks/{run_id}`, `POST /review` (accept / edit / reject, stored for fine-tuning), `GET /health`
- [ ] All outputs use `ge_contract` models
- [ ] Long inference runs in `services/worker`
- [ ] Endpoint tests with the FastAPI test client and fixtures

## Notes / handoff
Not started.
