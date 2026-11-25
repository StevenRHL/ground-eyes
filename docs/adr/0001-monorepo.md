# ADR 0001: Monorepo with a single contract boundary

## Status

Accepted (2026-11-13)

## Context

Ground Eyes is a four-module program (`dipnet`, `logs`, `seismic`,
`floodpilot`) plus a product layer (API, worker, viewer), built by one owner
with multiple specialist agents working in parallel. The MVP is only `dipnet`,
but later modules must consume each other's outputs — e.g. `seismic` will use
DipNet fracture-intensity logs as labels. Decisions made now determine whether
that composition is cheap or painful.

Risks to manage:

- Agents working in parallel can create conflicting interfaces if modules
  import each other's internals.
- Multi-repo setups make cross-cutting changes (contract, CI, tooling) slow
  for a single owner.
- A growing program can rot into a tangle where everything imports everything.

## Decision

1. **One repository** holds all modules, services, apps, infra and docs,
   managed as a uv workspace (Python 3.11) with shared tooling (ruff, mypy
   strict, pytest) configured once at the root.
2. **Modules communicate only through `libs/contract`** (`ge_contract`): every
   module emits `UncertaintyRecord` objects (see `docs/contract.md`). No
   module imports another module's internals — ever. The API, worker and
   viewer also speak only the contract shape.
3. The contract is frozen behind process: changing `libs/contract` requires an
   ADR, which is the entire gate - no approval follows it (MVP.md section 11).
4. Agent ownership boundaries (MVP.md section 7) map onto folders, so parallel
   work happens in disjoint subtrees with the contract as the only shared
   surface.

## Consequences

- Cross-cutting changes (tooling, CI, contract) are single PRs, not
  coordinated releases across repos.
- Any module can be rewritten or deleted without touching the others, as long
  as it keeps emitting contract records.
- CI must stay fast as modules grow: start by running everything; move to
  changed-module filtering when it hurts (noted in GE-0004).
- The contract becomes a bottleneck by design: it changes rarely and
  deliberately, which is the point, but means schema evolution needs ADRs and
  versioned records (`version` field).
- One repo means one git history; data and weights must be kept out of it
  rigorously (ADR 0002) or the repo becomes unusable.

## Alternatives considered

- **Repo per module.** Maximum isolation, but cross-cutting changes need
  coordinated PRs and releases; overkill for a single owner, and the MVP is
  one module anyway.
- **Monorepo with free imports between modules.** Fastest at first; rots into
  a tangle where `floodpilot` silently depends on `dipnet` internals and
  nothing can be changed independently. Rejected outright.
- **Shared database or message bus as the boundary.** More machinery than a
  portfolio program needs; the contract-as-Pydantic-models approach gives the
  same decoupling in-process, and can be serialised over any transport later.
