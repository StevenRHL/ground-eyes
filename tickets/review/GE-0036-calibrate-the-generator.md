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
      **7 of 8. `gradient p50` stays at +1.34 of the within-real spread and no
      knob closes it - see decision 3 below. The documentation half is done.**
- [x] The fit reads 58-32 and the 1800-1900 m fine-tune block only, asserted
      by a test, and every fitted value is reported with its split-half
      stability - shallow 50 m against deep 50 m, both directions (ADR 0003
      decisions 3 and 4)
- [ ] Retrained at the committed recipe, seed 0, 24,000 steps, with held-out
      synthetic pixel F1, pick F1 and orientation all reported, so a realism
      gain bought with a synthetic loss is visible instead of hidden
      **NOT MET, and deliberately so: `12-generator-probe` came back no-go.
      See decision 6.**
- [ ] Real 16A re-scored through `experiments/05_first_real_eval.py`:
      precision, recall and F1 at the headline tolerance, **the per-block
      masked-pixel fraction**, and whether the fitter still saturates its
      40-feature ceiling
      **NOT MET: there is no retrained model to score, and experiment 5 still
      has no `model_predictor`. The probe measured the per-block masked
      fraction on both 1,500-step members instead, which is what decided the
      retrain.**
- [x] `01-hough-synthetic` re-run on the new generator, or the synthetic
      comparison declared void in `docs/results.md` (ADR 0003 decision 6)
- [ ] Experiment 3: each artefact group switched off in turn and scored on real
      16A, so the row says which parts of realism close the gap rather than
      assuming all of them help
      **NOT MET: gated on the probe, which declined it. An ablation of which
      artefacts close the gap is not worth an hour of GPU when the fit it would
      ablate is measured to widen the gap. See decision 6.**
- [ ] Moved here verbatim from GE-0041, which measured the ceiling but left
      the generator alone so these rows are regenerated once rather than twice
      (ADR 0003 decision 6):
  - [x] `bed_boundary` given its own thickness and contrast ranges - the
        bed-like ones already in `configs/synth.yaml` under `background` - or
        removed from `features.class_weights` with the reason recorded
  - [ ] Type accuracy on held-out synthetic re-measured per class, so the change
        is shown to have fixed the class it targets rather than the average
        **NOT MET: needs a trained model. The *ceiling* per class is
        re-measured in `10-type-identifiability` (0.884, no unlearnable
        class); what is missing is a model measured against it.**
  - [ ] The cost to the other three classes reported
        **Partially: the ceiling's per-class recall is reported for all three
        drawn classes. The cost to a trained model's per-class accuracy needs
        the retrain.**
  - [x] `libs/contract` keeps all four classes either way; this is about what the
        *generator draws*, not about the contract (a change there needs an ADR)
- [x] Experiment 10 re-run on the new generator, so the 0.771 identifiability
      ceiling GE-0041 recorded is restated for the generator that now exists
- [ ] Rows and figures in `docs/results.md`; the ablation read by
      `geo-advisor` for geological sense
      **Rows and figures done: `11-generator-fit`, `10-type-identifiability`,
      `01-hough-synthetic`, `05-*-real`, `12-generator-probe` and
      `figures/generator-probe.png`. The `geo-advisor` read is not done,
      because there is no ablation to read.**
- [x] `uv run pytest`, `ruff`, `mypy` green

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

**6. The retrain and the ablation do not run, because the probe says the fit
made the network worse on real rock.** `12-generator-probe` trained two
1,500-step runs differing in nothing but the generator - fingerprints
`a9f9c01d` and `f3da5caa`, both verified off the checkpoints they wrote - and
scored both across experiment 8's whole threshold grid on the 47 fine-tune
blocks.

The primary metric was fixed in advance as the per-block masked-pixel fraction,
on this ticket's own note that "F1 can move for reasons that have nothing to do
with the gap, density cannot". Both generators draw class masks at **exactly
3.79%** of live pixels - asserted by a test, and true because dropping
`bed_boundary` changed which label a feature carries and not where features
are - so a density difference is attributable to the texture fit rather than to
the labels.

| threshold | by-eye model | fitted model | trained to produce |
|---|---|---|---|
| 0.5 | 15.01% | **45.81%** | 3.79% |
| 0.8 | 6.59% | **17.91%** | 3.79% |
| 0.93 | 2.98% | **5.64%** | 3.79% |

The fitted generator's model marks **more** of the real image at all eleven
swept thresholds, and by more than the paired block-to-block spread at three.
Both models' own operating points - 0.91 and 0.88, swept on their own held-out
synthetic - fall inside that separated region, so this is not an artefact of
reading the curve somewhere irrelevant. Density is taken from
`prediction.mask_at`, before the fitter runs, so the 40-feature saturation at
loose thresholds does not contaminate it.

**This is a result about the approach, not just about four knobs.** ADR 0003
decision 1 fits texture on the premise that matching measured statistics
narrows the sim-to-real gap. This is the first direct test of that premise on a
network on real rock rather than on an image, and the premise failed: matching
the statistics made the network *less* selective on real granite, not more.

The mechanism to suspect is the largest correction the fit made.
`background.fractal_amplitude` went 0.25 to 1.6, x6.4, which is what closed
`contrast 8px` from +2.77 to -0.18 - and a network trained on backgrounds
carrying six times the variance has every reason to fire on textured rock,
which is what real granite is. `gradient p50`, stuck at +1.34 because no knob
closes it, is why the search had to do it that way: a sum of bilinearly
upsampled octaves has no correlated fine detail, so the only route to
fine-scale contrast was raising coarse amplitude. The statistic was matched;
what the statistic stands for was not.

**What this does not license.** It does not say the fitted generator is worse
overall. Held-out synthetic pixel F1 was 0.617 for the by-eye member and 0.433
for the fitted one, but each member validates on *its own* generator's strips,
so those are not a like-for-like comparison - the fitted strips are a harder
task, which is also what `01-hough-synthetic` showed when the classical
baseline fell from 0.731 to 0.646 on them. And it does not vindicate the by-eye
values, which were never measured against anything. It says the measured ones
are not better *by this test*, which is the only test that has been run.

**So.** No 24,000-step retrain, no seven-member ablation, and the three
criteria they would have satisfied are marked NOT MET above rather than
quietly dropped. The GPU goes to GE-0020's pretraining. Replacing the noise
model - correlated fine-scale texture instead of bilinearly upsampled octaves -
is the change this points at, and it is an ADR rather than another knob; this
row is the evidence for opening one.

**One methodological note for whoever opens that ADR.** The probe is cheap and
it worked: 17 minutes of training decided 3.5 hours of GPU, and it caught a
regression that the planned sequence - retrain, then ablate, then report -
would have discovered only after spending all of it. Whatever replaces the
noise model should be probed the same way before it is trusted, and
`experiments/12_generator_probe.py` is reusable for exactly that: two
generators in, a density curve and a verdict out.

## Handoff

**What this ticket achieved, and it is not what it set out to.** The goal was
to fit the generator, retrain on it, and report what that buys on real 16A.
The fit is done and committed; the retrain did not run; and what the fit buys
on real 16A is **measured and negative**. That is a complete answer to the
ticket's question rather than an abandoned attempt, which is why it closes.

**Done.**
- `11-generator-fit`: 7 of 8 statistics inside tolerance, cost 21.81 to 2.70.
  `background.fractal_amplitude` 1.6 and `fractal_gain` 0.6 for the third time
  across three feature mixes; `button_noise.sigma` accepted at 0.02 on the
  first split-half agreement it has ever produced.
- `bed_boundary` dropped from what the generator draws, on mask density rather
  than on the ceiling, with GE-0041's remaining ceiling criteria met.
- `10-type-identifiability` re-recorded at 0.884, with a write-up that no
  longer has a paragraph about a class that no longer exists.
- `01-hough-synthetic` and `05-*-real` re-run; the hard-coded F1 0.731 is gone
  from experiment 5's published prose.
- `12-generator-probe`, new, and the thing worth keeping: two matched
  1,500-step runs, a density curve, and a decision rule written before the run.
- The three void model rows are marked void in `docs/results.md`.

**Not done, carried to GE-0049 rather than dropped.** The retrain, the
ablation, the per-class type accuracy on a trained model, the real-16A rescore
and the `geo-advisor` read. Every one needs a generator worth spending 2.5
hours on, and the probe measured that this is not one. They are copied verbatim
into GE-0049 the way GE-0041's were copied into this ticket.

**Gotchas for whoever picks this up.**
- `experiments/05_first_real_eval.py` still has no `model_predictor`. No
  checkpoint has ever been scored through experiment 5. GE-0049 carries it.
- `03-depth-tolerance`'s synthetic columns are void under decision 6 and were
  not re-run. The 0.2 m headline tolerance it chose was bound by the *real*
  fixture at 0.91 against synthetic's 1.00, so the choice survives a generator
  change for a reason that can be checked - but re-running it re-opens the
  tolerance every row in `docs/results.md` is quoted at, so it needs its own
  ticket if anyone wants it regenerated.
- The two probe checkpoints are `models/ge0036-probe-{before,after}.pt` and
  both record their generator. `--score-only` re-scores them without training;
  `--from-json` re-decides and redraws from `docs/data/generator-probe.json`
  in under two seconds. A killed run cost nothing because of this.
- `models/ge0031-synthetic-seed0.pt` was not touched. It is still the
  before-picture for the whole sim-to-real program.

**Sequencing.** GE-0020's pretraining is now the only live lever on the
sim-to-real gap and should run next; GE-0049 is the generator's own next move
and is an ADR before it is a run. GE-0034 still waits for a model worth
retraining an ensemble of.
