---
id: GE-0033
title: Fit the on-feature threshold on the fine-tune block of 16A
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0031]
branch: ge-0033-real-threshold
---
## Goal
Choose the on-feature threshold for real FMI on the 16A fine-tune block the
splits already reserve for adaptation, instead of carrying over the value
swept on synthetic strips.

## Acceptance criteria
- [x] Threshold swept on the 1800-1900 m fine-tune block of 16A only, scored
      against its expert picks at the headline depth tolerance
- [x] Probabilities cached per block so the sweep is one forward pass per
      block, not one per threshold
- [x] The chosen value stored so real runs use it and synthetic runs keep
      theirs - a checkpoint carries one threshold today and would need two,
      or an explicit per-domain override
- [x] A row in `docs/results.md` with the real-data F1 before and after
- [x] A test that the sweep cannot see any depth outside the fine-tune block
- [x] Split-half stability for the chosen value (ADR 0003 decision 4, added
      after this ticket was written)
- [x] `uv run pytest`, `ruff`, `mypy` green

## Notes / handoff
GE-0031 swept the threshold on held-out synthetic strips and it was worth a
large share of the pixel F1 there. **The brief originally quoted that as "0.370
to 0.702 on the same weights", and that pair is not in `docs/results.md`** - it
came from the 24-strip diagnostic in GE-0031's notes, and the 0.93 it was
attributed to is the *other* model's threshold. The published figures are
`07-fit-and-accuracy`: the GE-0019 member at its own swept 0.94 scores held-out
pixel F1 0.596 at precision 0.735, and 0.370 at the untuned half on the
diagnostic set. Corrected in code on this branch; MVP.md section 11 allows only
numbers that a script produced and `docs/results.md` logs. On real rock the
threshold helps much less: the 24,000-step model read at its synthetic-swept 0.93
scores precision 0.136 and F1 0.235 on 16A against the GE-0019 ensemble's 0.113
and 0.202 at a half - better, and 2.5x the Hough baseline's 0.095, but nowhere
near the 1.000 precision the same weights reach on synthetic.

The reason is visible in the fitter's own logs: at 0.93 the real blocks still
hand it about 16,800 masked pixels each, roughly 11.6% of the live pixels in a
block, against the 4% feature density the generator draws. So the mask is about
three times too dense on real rock and the fitter saturates its 40-feature
ceiling in **every** block, which is the same failure GE-0019 reported and the
reason recall reads 0.892 while precision reads 0.136 - a prediction in nearly
every depth slot.

A threshold fitted on synthetic cannot fix that, because the thing that differs
is the texture the generator does not model. A threshold fitted on real rock
might. `configs/splits.yaml` reserves 1800-1900 m of 16A as the fine-tune
block, never used for testing, precisely so that this kind of adaptation is
available without touching the test set - so this is legitimate, and sweeping
on the test well would not be.

**The block has a budget now (ADR 0003 decision 4).** This threshold is the
second thing fitted against the same 54 picks - GE-0019's isotonic calibrator
was the first, and GE-0036 and GE-0020 are queued behind it. So report the
chosen value with its split-half stability, shallow 50 m against deep 50 m and
the reverse, and add the row to the fine-tune-block table in
`docs/results.md`. A threshold that moves between the halves is a threshold
fitted to 54 picks, which is worth knowing before it is served.

This is a cheap partial measure, not the fix. The fix is the sim-to-real gap
itself: GE-0020's masked-autoencoder pretraining on unlabelled real FMI, and
GE-0021's realism ablation. Expect this ticket to recover part of the precision
and to tell GE-0020 how much is left for it.


### The answer: yes, and by a factor of five - but not for the reason the ticket assumed

Swept on the reserved block, the same weights score **pick F1 0.054 at the
0.93 the checkpoint carries, and 0.273 at 0.9995**. `configs/predict.yaml`
stores the second value, with `synthetic: null` meaning "whatever the
checkpoint recorded", because the synthetic sweep is still right for synthetic
data.

So a per-domain threshold is worth having. What makes that number almost
uninterpretable on its own is what the sweep found on the way to it.

**What reads it today, honestly: only experiment 8**, which compares the stored
value against its own sweep and warns if they have drifted apart - a
regression guard on a fitted constant, which is worth having but is not a
consumer. The two real adopters are **GE-0034**, which re-runs the ensemble on
real 16A and should read this rather than each member's synthetic value, and
the served path, which GE-0032 left reading the checkpoint's own threshold and
which would need a notion of which domain a run is on. Both are noted in their
tickets. The value is stored, versioned and auditable now; wiring it into a
run that is about to be re-measured would have meant changing a recorded row
without re-running it.

### The fitter's cap, not the threshold, decides across the whole usable range

F1 sits at **0.054, flat to three decimal places, from 0.50 to 0.98** - nine
thresholds over which the masked share of a block's live pixels falls from
28.4% to 6.5%, a factor of four. The reason is in the features-per-block
column: `configs/fit.yaml` caps a block at 40 features and the fitter returns
exactly that at every one of those thresholds. While the cap binds, thinning
the mask changes *which* 40 candidates survive and not how many, so the pick
count is a property of a config file rather than of the model, the image or the
cut.

The cut only does anything once the mask is thin enough to stop the cap
binding, which is past 0.98. That makes **GE-0038** - choose the fitter's gates
against a real predicted mask - the ticket that matters more than this one, and
`configs/fit.yaml` already asked for it in writing: `max_dip_deg` records that
88 degrees measured better than 85 on synthetic and says to revisit it "with a
real mask, rather than on the simulator". There is one now.

### The grid was nearly a wrong answer, which is worth recording

The first grid ran 0.50 to 0.999 and found F1 flat and *still climbing at its
top value*. Reported there, the finding would have been "the threshold does
nothing on real rock, and whatever it does at the extreme is monotone, so the
optimum is outside the range we can search" - which is a null with an excuse
attached.

Extending past it found an interior maximum:

| threshold | F1 |
|---|---|
| 0.999 | 0.199 |
| **0.9995** | **0.273** |
| 0.9999 | 0.244 |
| 0.99995 | 0.179 |

The curve turns over, so the chosen value is a maximum and not a boundary. The
lesson generalises: a threshold grid for a head trained with the rare class
weighted up by about thirty belongs on a log scale in `1 - p`, not a linear one
in `p`. A reasonable person stops at 0.99 and measures a flat line.

(Finding that cost one extra run because the log line formatted thresholds at
`%.3f`, so 0.9995, 0.9999 and 0.99995 all printed as "1.000" and the best-value
line said `best threshold 1.000`. Fixed to six significant figures.)

### What it is still worth being pessimistic about

- **Precision is 0.184 at the chosen value.** Better than the 0.028 at 0.93,
  and the recall it pays with is real: 0.981 down to 0.528. Half the expert
  picks in the block are no longer found.
- **The value is confounded with the cap** and will have to be re-fitted after
  GE-0038, GE-0036 or GE-0020. `configs/predict.yaml` says so where someone
  changing it will read it.
- **53 picks in 100 m.** 0.9995 is the best value on the shallow half (F1
  0.200) and within 0.002 of the best on the deep half (0.303 against 0.9999's
  0.305), while 0.9999 - the deep half's nominal winner - collapses to 0.087 on
  the shallow one. So the chosen value is the one that is good on *both* halves
  rather than the one that won on either, which is the useful form of
  stability. The absolute F1 still differs across the halves by 0.103, so it is
  the right order of magnitude and not four significant figures.
- **The type head collapses on real rock.** Of the 28 matched picks at the
  chosen threshold, **25 were called `resistive_fracture`** - all 12 matched
  conductive fractures, and 5 of the 6 matched induced ones. Type accuracy is
  0.286, which is close to that one class's prevalence among the matched picks
  rather than a four-class capability. On held-out synthetic the same head
  reaches 0.694 (`07-fit-and-accuracy`), so this is a distribution failure and
  not a weak head. `bed_boundary` and `induced_fracture` are never predicted on
  real rock by this checkpoint *or* by the GE-0019 ensemble, which leans the
  other way, onto `conductive_fracture` (60 of 86 in `06-ensemble-test`) - so
  the collapse is stable across checkpoints and the class it lands on is not.
  Not addressable with a threshold, which only decides *where* the type head is
  read and never *what* it says. It belongs in GE-0035's measurement.

  (The first version of this bullet said "33 of 34, including all 14 conductive
  and all 6 induced". Those are the **0.999 run's** counts, from a grid this
  ticket superseded - the headline moved to 0.9995 and the confusion table with
  it. Caught in review. It is the same stale-snapshot defect this branch spent
  half its commits fixing in other people's documents, which is the argument
  for the write-up generating its own figures: `collapse_note` now counts the
  predicted column and names the class, so this sentence cannot go stale
  again.)

### Why this row must not be compared with `06-ensemble-test`

Both are "the model on real 16A" and they are not the same measurement. This
row is **one member, un-grouped, on the 47 fine-tune blocks**; that row is five
members whose picks are grouped into candidates, on 80 test blocks. Grouping
collapses several members' picks into one candidate, so the two have different
denominators by construction. The honest comparison here is internal: 0.054
against 0.273 on identical blocks with identical picks.

### A small readability defect in `docs/results.md`, found by causing an error

Reviewing this row, a careful reader attributed `05-edge-ransac-real`'s
confusion table to `06-ensemble-test` and reported a collapse onto the wrong
class. The numbers were read correctly; the heading they were read under was
not. A recorded section ends with its confusion table, then `_Run <date>._`,
then the next `###` with no rule between them, so a trailing table and the
following section's opening are hard to tell apart when scrolling.

Not filed as a ticket because the fix is awkward for the benefit: formatting
lives in `dipnet.eval.results`, and changing it would restyle only the sections
that happen to be re-recorded next, leaving the document in two styles until
every experiment has run again. Worth doing when something re-records all of
them anyway - GE-0036 will, if the generator changes and every synthetic row
has to be regenerated (ADR 0003 decision 6).

### One thing ADR 0003 asks for and this ticket does not deliver

Decision 4 of that ADR says "every fit made against that block is recorded in
one table in `docs/results.md` saying what it consumed". There is no such
table. What exists instead is per-row reporting: this run's section carries the
split-half stability of every swept value, and GE-0019's carries its
calibrator's fitting-block ECE.

The reason is that no single script can produce the table. `docs/results.md` is
generated - `record_result` and `record_note` own every section in it - and the
budget spans tickets: GE-0019's isotonic calibrator, this threshold, and
GE-0036's and GE-0020's fits when they land. A hand-written table inside a
generated document would be the first thing to drift, which is the defect this
branch spent half its commits fixing elsewhere.

So the honest position is that the *rule* is being followed - nothing is
fitted on that block without its stability reported - and the *table* should be
created by whichever ticket makes the fourth entry, when there is enough to
tabulate and a script that can own it. Worth amending the ADR to say that
rather than leaving a decision nobody has implemented.

### Deletions

`dipnet.model.load` is gone. GE-0032 removed its last caller, `dipnet/model/`'s
own docstring already said to prefer `load_checkpoint` for anything that runs
the network, and a loader handing back weights without the threshold they were
measured at exists only to make that mistake available.

`picks_inside` moved out of experiment 6's privates into `dipnet.eval.splits`
rather than being copied into experiment 8.

### Sourcing defects found and fixed along the way

A second session reading `main` found the "0.370 to 0.702" pair that this
ticket's own brief quoted is in no results row - it is GE-0031's 24-strip
diagnostic - and that the 0.93 attached to it is the *other* model's threshold.
That led to a mechanical audit of every three-decimal figure in the repository
against the 208 such numbers `docs/results.md` publishes. Three sites were
measurements rather than config values and all three are fixed; see the commits.
Two documents were found drifting from the results they cite, and are filed as
**GE-0039** (the proposal document, which also still quotes the pre-GE-0029
+/-0.3 m headline) and **GE-0040** (the fixture writer, whose byte-reproducibility
GE-0011 claims and does not have). **GE-0037** covers the label-inventory
assertion.

Left alone deliberately: `configs/fit.yaml`'s and `configs/train.yaml`'s
rationale numbers. Those justify a committed config value and are recorded in
the tickets that measured them, which is a different category from a number
presented as a result. The audit is also not worth automating - it cannot tell
a score from a tolerance mechanically - and does not need to be, because
`record_result` generates every row and only hand-written prose can drift.
