---
id: GE-0005
title: Implement the uncertainty contract in libs/contract
module: contract
owner: architect
priority: high
depends_on: [GE-0001]
branch: ge-0005-contract
---
## Goal
Pydantic models for the shared uncertainty record in MVP.md section 5, so every module emits the same shape.

## Acceptance criteria
- [ ] Tests written first, covering the example record in MVP.md section 5 and the p10/p50/p90 continuous case
- [ ] `UncertaintyRecord` with `source`, `version`, `where`, `quantity`, `value`, `confidence`, `p10`, `p50`, `p90`, `samples_uri`
- [ ] Validation: `confidence` in [0, 1]; `p10 <= p50 <= p90` when set; for continuous quantities `value` equals `p50`
- [ ] Typed `value` for `dip_pick` (`dip_deg` 0-90, `azimuth_deg` 0-360, `type` one of the four feature classes)
- [ ] JSON round-trip test; JSON Schema exported to `docs/contract.md` along with field descriptions
- [ ] `pydantic` added as a dependency of `ge-contract`

## Notes / handoff
Schema changes after this ticket need an ADR and Steven's approval (MVP.md section 11).
