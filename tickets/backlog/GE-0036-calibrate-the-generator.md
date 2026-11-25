---
id: GE-0036
title: Fit the generator's texture to the measurement and ablate its realism
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0035, GE-0041]
branch: ge-0036-calibrate-the-generator
---
## Goal
Move the generator's texture and noise knobs to the values GE-0035's
statistics ask for, retrain on the result, and report what it buys on real
16A - together with experiment 3, which artefacts actually matter.

## Acceptance criteria
- [ ] Each statistic GE-0035 ranked lands within a stated tolerance of real,
      with the fitted knobs and the statistic each answers to documented in
      `configs/synth.yaml` (ADR 0003 decisions 1 and 2: texture is fitted,
      physics is not)
- [ ] The fit reads 58-32 and the 1800-1900 m fine-tune block only, asserted
      by a test, and every fitted value is reported with its split-half
      stability - shallow 50 m against deep 50 m, both directions (ADR 0003
      decisions 3 and 4)
- [ ] Retrained at the committed recipe, seed 0, 24,000 steps, with held-out
      synthetic pixel F1, pick F1 and orientation all reported, so a realism
      gain bought with a synthetic loss is visible instead of hidden
- [ ] Real 16A re-scored through `experiments/05_first_real_eval.py`:
      precision, recall and F1 at the headline tolerance, **the per-block
      masked-pixel fraction**, and whether the fitter still saturates its
      40-feature ceiling
- [ ] `01-hough-synthetic` re-run on the new generator, or the synthetic
      comparison declared void in `docs/results.md` (ADR 0003 decision 6)
- [ ] Experiment 3: each artefact group switched off in turn and scored on real
      16A, so the row says which parts of realism close the gap rather than
      assuming all of them help
- [ ] Moved here verbatim from GE-0041, which measured the ceiling but left
      the generator alone so these rows are regenerated once rather than twice
      (ADR 0003 decision 6):
  - [ ] `bed_boundary` given its own thickness and contrast ranges - the
        bed-like ones already in `configs/synth.yaml` under `background` - or
        removed from `features.class_weights` with the reason recorded
  - [ ] Type accuracy on held-out synthetic re-measured per class, so the change
        is shown to have fixed the class it targets rather than the average
  - [ ] The cost to the other three classes reported
  - [ ] `libs/contract` keeps all four classes either way; this is about what the
        *generator draws*, not about the contract (a change there needs an ADR)
- [ ] Experiment 10 re-run on the new generator, so the 0.771 identifiability
      ceiling GE-0041 recorded is restated for the generator that now exists
- [ ] Rows and figures in `docs/results.md`; the ablation read by
      `geo-advisor` for geological sense
- [ ] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
Second ticket of the sim-to-real program (ADR 0003), and the one that needs a
decision about GPU time rather than just a run.

**The numbers it has to move.** Precision 0.136 and F1 0.235 on real 16A, from
a mask that hands the fitter ~16,800 pixels a block, 11.6% of the live pixels
against the generator's 4%. Mask density is the leading indicator here: F1 can
move for reasons that have nothing to do with the gap, density cannot.

**Budget.** A full 24,000-step run is about 2.3 hours on `mps`, so an ablation
at full length would be one of those per artefact group. Train the ablation
members short and say so in the row: GE-0031 established that 1,500-step
matched runs are enough to *compare* two recipes - that is how the soft-Dice
tie was called - while 24,000 is what an absolute number needs. The ablation is
a comparison; the headline retrain is not.

**Name every run's checkpoint, and there are many here.**
`configs/train.yaml` fixes `checkpoint.name`, so until GE-0047 any run of any
configuration overwrote `models/dipnet-synthetic.pt` - GE-0031 lost the file
behind its recorded rows exactly this way. Pass `--checkpoint-name` on each of
the headline retrain, the probe pair and every ablation member, so the rows
stay traceable to weights that still exist. Leave
`models/ge0031-synthetic-seed0.pt` alone - it is the before-picture for this
whole program.

**Expect partial.** Pretraining (GE-0020) is the other lever and nothing here
makes it unnecessary. Whichever of the two runs second must re-state its
baseline on the winning generator, or experiment 4 compares a pretrained model
on new data against an unpretrained one on old data and credits the wrong
cause.

**Carrying GE-0041.** GE-0041 measured that `bed_boundary` and
`conductive_fracture` are drawn pixel-identically, so the generator caps every
synthetic type accuracy at **0.771** - `bed_boundary` at 0.000 achievable
recall, and 22.9% of every type number the project reports is the config file.
It deliberately did not touch `configs/synth.yaml`, because ADR 0003 decision 6
voids every synthetic row on a generator change and this ticket has to
regenerate them anyway. Its four unmet criteria are above, verbatim. The fix is
already half-written in the config: `background.bed_thickness_m: [0.05, 0.4]`
and `background.bed_contrast: [0.05, 0.35]` are the bed-like ranges, used today
only for unlabelled background texture. Giving the `bed_boundary` label those
ranges makes the class identifiable without touching any physics. Dropping the
class is equally defensible - neither FORGE well holds a single bedding pick -
but it is a decision to record, not to leave implicit.

**GE-0034 waits on this now.** It waited on GE-0041 for the ceiling, which it
has; it waits here for the generator its type numbers will be read against.

**Out of scope.** Real-data orientation. GE-0026 established no azimuth
reference for the 16A image, so orientation on that well is unmeasurable at
any level of realism; orientation is reported on synthetic, where the planes
are drawn and the answer is known.


**GE-0048 re-measured the gap on two wells, and the table got stronger.**
Every target grew: `contrast 8px` +2.61 to **+2.77**, `gradient p50` +1.08 to
**+1.28**, `run length` -1.07 to **-1.43**. The control collapsed from -5.16
and first place to **+0.14** and ninth, because 58-32's 66% pad coverage pulls
the real mean live fraction to 0.555 against the generator's 0.545.

Two consequences for this ticket:

1. **The caveat is gone.** GE-0035 had to publish a table led by the one row
   that must never be an instruction. `contrast 8px` now leads with nothing
   spurious above it, and `background.fractal_amplitude` is still named by both
   routes independently. Start there, as before, with more confidence and no
   paragraph of explanation attached.
2. **The gap is real rock, not 16A's tool.** Which also means the fit may now
   read 58-32's 20 blocks alongside the fine-tune block - ADR 0003 decision 3
   admits the well, and `dipnet.io.unlabelled` already returns its strips.
   Prefer it where a statistic allows: it spends none of decision 4's 54-pick
   budget.

**One thing to carry into the ablation.** GE-0048 found the firing-rate
correlation confounded: across two wells `live fraction` is the top correlate
at +0.35, which over different tools doubles as a label for which well a block
came from. So the per-block ranking below the control should not be read as
evidence, and correlating **within** each well is the cheap fix nobody has run
yet. It does not change what to tune - that comes from the standardised
differences, not the correlations - but it is the reason not to lean on a
correlation to justify an ablation row.