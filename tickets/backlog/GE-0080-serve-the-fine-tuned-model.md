---
id: GE-0080
title: Serve the fine-tuned model in the API, worker and web demo
module: api
owner: backend
priority: high
depends_on: [GE-0034]
branch: ge-0080-serve-the-fine-tuned-model
---
## Goal
The API, viewer and web demo still read the synthetic checkpoint. Serve the
real-label model at its validation-chosen threshold, with calibrated
confidences, and show it on 16B in the public demo.

## Acceptance criteria
- [ ] `configs/predict.yaml` names the real-label checkpoint and its
      validation-chosen pick threshold; `/interpret` and the worker read both
- [ ] An `/interpret` test on the 16B fixture returns calibrated confidences
- [ ] `experiments/export_web_demo.py` re-run so the demo shows fine-tuned picks
      on 16B with expert picks overlaid (frontend)
- [ ] README demo section regenerated through `experiments/build_readme.py`
- [ ] `uv run python experiments/reproduce.py --list` shows every step
      satisfiable
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
After this, tag v0.1.0 (MVP 9/10 once GE-0025's video lands; line 4,
generator realism, stays open by measurement).
