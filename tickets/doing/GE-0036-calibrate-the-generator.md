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

## Decisions recorded (GE-0036, stage 1)

MVP.md section 11: where a gate used to stand there is a decision to record.
Five were taken before the probe ran, and each is a number rather than a
preference.

**1. `bed_boundary` is dropped from what the generator draws, not drawn as a
bed.** GE-0041 left both fixes open and both were measured. Drawing beds
properly reaches a **0.901** ceiling against **0.884** for dropping the class,
so on the ceiling alone the rejected option wins. It was rejected on a number
neither option's advocates had looked at: a bed is 10-20x thicker than a
fracture, so drawing 15% of features as beds takes the generator's own
class-mask density from **3.79% to 12.98%** of live pixels. That is the
diagnostic ADR 0003's whole program turns on - real 16A is 11.6% against this
generator's 4% - so a generator marking 12.98% would make the two coincide
while the training distribution became *less* like the rock. FORGE is granite
and `docs/pick-conventions.md` records that neither real well holds a single
bedding pick. `libs/contract` keeps all four classes, so no interface moved and
no ADR was needed; the per-class range machinery stays live because
`identifiability.ceiling` must be correct for a generator that uses it.

**2. `artefacts.button_noise.sigma` is accepted at 0.02.** It was 50% unstable
between split halves on both earlier generators - shallow 0.02, deep 0.04 - and
was left at its by-eye 0.04 both times under ADR 0003 decision 4. On the
beds-dropped generator both halves return 0.02, 0% disagreement, and so does
the pooled fit. The rule was written down before the run - move it only if the
fit both changes it and agrees across halves - and it does both. What changed
in between is the generator, not the statistics and not the blocks, so the
instability travelled with the beds. That is **one observation of a
correlation**, not an isolated mechanism: if a later generator change
destabilises the knob again, 0.04 is where it returns to.

`background.fractal_amplitude` 1.6 and `background.fractal_gain` 0.6 have now
come back identical on three different feature mixes - by-eye, beds-drawn,
beds-dropped. Two agreements could be one coincidence repeated; three across
three feature mixes is a property of the rock.

**3. `gradient p50` is left unclosed, and it is the one criterion above that is
not met.** 7 of 8 statistics land inside tolerance; the median depth gradient
stays at **+1.34** of the within-real spread, real granite 0.090 against this
generator's 0.018. The search was offered `sigma` up to 0.18, where the median
does arrive, and refused it twice: p90 overshoots threefold and the spectrum
flattens to -0.618 against real's -1.573. So speckle is now *measured* not to
be a substitute for correlated fine-scale texture. Closing it means replacing
bilinearly upsampled octaves with correlated texture - a change to the noise
*model*, so an ADR and not this ticket.

**4. Experiment 10's write-up needed rewriting, not just re-running.** GE-0041
wrote it around a class that cannot be learned, and formatting an empty list
into that template published "Why none cannot be learned" and "the generator
draws ." - a paragraph with no subject, in the one document whose point is that
numbers come from scripts. `note()` branches now and both branches are tested.
The re-recorded section also accounts for where the remaining 11.6% actually
sits, which is a different place: with no unlearnable class it is the crossing
between `conductive_fracture` and `induced_fracture`, the two drawn dark over
the same dip range. `induced_fracture`'s 0.582 recall is exactly what it draws
at 82 degrees or steeper - the artefact path at 56.7% of its features plus the
1.5% of ordinary copies landing in the 82-85 overlap - and the two shares are
computed from the generator and asserted to sum to the recall.

**5. The Hough baseline's type accuracy moved without the baseline changing,
and the row now says so.** 0.424 to 0.541, because it labels every pick
`conductive_fracture` and dropping `bed_boundary` moved that class's prevalence
from 0.433 to 0.510. A baseline whose score is a prior moves whenever the prior
does. The retrained model's type accuracy is to be read against the **0.884**
ceiling, not against this column.

### Two gaps found in stage 1 and deliberately not closed here

**`03-depth-tolerance`'s synthetic populations are void under decision 6 and
have not been re-run.** The row chose `configs/eval.yaml`'s
`headline_tolerance_m` of 0.2 m from recall ratios on the by-eye generator, so
strictly decision 6 voids its two synthetic columns. It is not re-run here
because the binding population at 0.2 m was the **real fixture** at 0.91
against synthetic's 1.00 and 0.99, and the real fixture is unaffected by any
generator change - so the choice is robust for a reason that can be checked
rather than assumed. Re-running it would also re-open the tolerance every
recorded row in the document is quoted at, which is a ticket of its own and not
a side effect of this one.

**The summary table does not mark its void rows.** `07-model-synthetic`,
`07-fit-and-accuracy` and `06-ensemble-test` all describe a model trained on
generator `a9f9c01d`, which no longer exists, and a reader scanning the table
cannot tell. Experiment 10's section says so for the two `07-*` rows;
`06-ensemble-test` is stated nowhere. The notice belongs in the document's
prose head, which is hand-written, and it has a lifetime - the retrain removes
it - so it must not go into `results_header()`, which only ever writes a fresh
document.
