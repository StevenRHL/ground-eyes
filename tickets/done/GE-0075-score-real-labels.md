---
id: GE-0075
title: Score the real-label model on 16A's test blocks and on 16B cross-well
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0074]
branch: ge-0075-score-real-labels
---
## Goal
Score GE-0074's fine-tuned model beside the synthetic model and both classical
baselines, on 16A's test blocks and on all of 16B - the well nothing was
trained or tuned on, and the one where orientation is a measurement.

## Acceptance criteria
- [x] `experiments/16_real_labels.py` scores every predictor through experiment
      05's block machinery and `dipnet.eval`, records rows and a section in
      `docs/results.md`, and is a `reproduce.py` step
- [x] No threshold is chosen on a scored well: the fine-tuned model's
      operating point is swept by pick F1 on 58-32's validation block
- [x] The README leads with the cross-well table, generated from
      `docs/results.md`; its limitations and MVP.md's definition of done say
      what changed

## Notes / handoff
**16B, held out entirely** (120 blocks, 346 picks):

| row | P | R | F1 | orientation median | within 10 deg |
|---|---|---|---|---|---|
| Hough | 0.129 | 0.893 | 0.225 | 40.9 | 0.074 |
| edge + RANSAC | 0.342 | 0.341 | 0.342 | 53.1 | 0.034 |
| synthetic only | 0.342 | 0.564 | 0.426 | 49.2 | 0.021 |
| **+ 58-32 labels** | 0.528 | 0.604 | **0.563** | **25.3** | **0.234** |

On 16A's test blocks the fine-tuned model reaches F1 0.258 against 0.228
(synthetic) and 0.179 (edge + RANSAC). **MVP.md line 5 is ticked on 16B.**

**The operating point was the first thing wrong.** GE-0074's checkpoint carries
0.74, chosen by *pixel* F1 on 58-32's validation block. Read there it made ~10
picks per 2 m block (16B F1 0.262), because pixel F1 against incomplete expert
labels rewards a dense mask. The pick-F1 sweep on the same block chose 0.9
(4.3 features / block there). Both readings are recorded
(`16-finetuned-pixelcut-*`), and the section says why. A pixel-chosen
threshold should not be the default for a real-label model again.

**Caveats carried into the README.** ECE on 16B rose to 0.393 (calibration not
refitted for the new network). 16B has only conductive and induced picks, so
its type accuracy (0.952) is over two classes. Orientation on 16A stays a
non-result.

**Left.** Refit the confidence calibration on 58-32's validation block;
retrain the ensemble on real labels (GE-0034); stereonet comparison (GE-0021);
depth-only supervision from 16A's 893 picks; down-weighting unpicked
background.
