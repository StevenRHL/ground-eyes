---
id: GE-0009
title: Load expert picks for 16A and 16B with a class mapping table
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0007]
branch: ge-0009-picks-loader
---
## Goal
Read the expert fracture logs into one typed table and map their labels to DipNet's four classes.

## Acceptance criteria
- [ ] Loader returns depth (m MD), dip deg, dip azimuth deg, expert label, mapped class for 16A(78)-32 and 16B(78)-32
- [ ] One explicit mapping table in code from FORGE labels to `bed_boundary`, `conductive_fracture`, `resistive_fracture`, `induced_fracture`; unmapped labels raise or are reported, never silently dropped
- [ ] Mapping table documented (in code docstring and `data/MANIFEST.md` or a docs page)
- [ ] `configs/splits.yaml` drafted: fine-tune depth block of 16A, test = rest of 16A + all of 16B; **Steven approves before merge**
- [ ] Unit tests on a tiny picks fixture

## Notes / handoff
Splits are by well or depth block, never random.
