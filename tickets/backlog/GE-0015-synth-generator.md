---
id: GE-0015
title: Build synthetic generator v1 with switchable artefacts
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0010, GE-0012]
branch: ge-0015-synth-generator
---
## Goal
Unlimited, perfectly labelled synthetic FMI images that look like the real thing.

## Acceptance criteria
- [ ] Layered background with random bed thicknesses, resistivity contrasts and fractal texture
- [ ] Sinusoids: random depth, dip 0-85 deg, azimuth 0-360, thickness, contrast, partial visibility
- [ ] Artefacts: pad gaps (masked), button noise, stick-slip depth stretch, oval hole, paired breakouts, near-vertical induced fractures; each switchable in config
- [ ] Outputs image, pad mask, per-pixel class mask, list of ground-truth planes
- [ ] Sample gallery figure next to real FORGE strips; reviewed by `geo-advisor`
- [ ] Deterministic from seed

## Notes / handoff
Not started.
