---
id: GE-0078
title: Down-weight unpicked background far from any pick in the real-strip loss
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0076]
branch: ge-0078-down-weight-unpicked-background
---
## Goal
The real-strip loss counts every unpicked pixel as true background, but
experts leave fractures unpicked. Weight background pixels far from any pick
by a config factor and measure whether the fine-tuned model improves.

## Acceptance criteria
- [ ] A background weight factor and its distance in `configs/finetune.yaml`,
      applied in `dipnet/model/real_data.py` and `finetune.py` to real strips
      only; a factor of 1 reproduces GE-0074's loss exactly (tested)
- [ ] A one-variable comparison: steps, seed and validation windows unchanged
      from GE-0074
- [ ] The factor chosen on 58-32's validation block only, by pick F1; 16B
      scored once, at the chosen factor, as a new row beside
      `16-finetuned-16b`, recorded even if worse
- [ ] The checkpoint written under its own name so `dipnet-real-5832.pt` is not
      overwritten unless the new recipe wins on validation
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Recalibrate any checkpoint that replaces `dipnet-real-5832.pt` with GE-0076's
step before it is scored.
