# Tickets

Every piece of work in Ground Eyes is a Markdown ticket in this folder. The
backlog in MVP.md section 10 is the source of these tickets; MVP.md remains the
source of truth for scope.

## The current line of work

**After real-label training (2026-11-30).** GE-0069 to GE-0075 put a model
fine-tuned on 58-32's expert picks at F1 0.563 and orientation median 25.3 deg
cross-well on 16B, against Hough's 0.225 and 40.9 deg. The order now is: make
that number trustworthy, then improve it, then ship it.

| # | Ticket | Why here |
|---|---|---|
| A1 | **GE-0076** recalibrate the fine-tuned model | 16B ECE rose to 0.393; served confidences must be probabilities |
| A2 | **GE-0021** stereonet comparison and geo-advisor review | closes the cross-well ticket |
| A3 | **GE-0077** re-run 09 and 12 under the polarity fix | leaves only `06-ensemble-test` stale |
| B1 | **GE-0078** down-weight unpicked background | experts miss fractures; one-variable comparison |
| B2 | **GE-0079** depth-only supervision from 16A | uses 893 picks the unknown axis kept out; ADR 0006 |
| B3 | **GE-0034** real-label ensemble (rescoped) | measured uncertainty; replaces row 06; unblocks GE-0056 |
| C1 | **GE-0080** serve the fine-tuned model | API, worker and demo still read the synthetic checkpoint |
| - | GE-0057, GE-0025 video | Steven only (Docker reinstall, screen recording); not blocking |
| - | GE-0062, GE-0020 | deprioritised: real labels now carry more signal than synthetic realism |

Tag v0.1.0 after GE-0080. Everything below this table is the earlier history.

**The definition of done was audited on 2026-11-28 (GE-0065, corrected by
GE-0066) and stands at six of ten.** Met: the skeleton and CI, the week-1 data
gate (on depth, not azimuth), the classical baseline on real data, calibrated
confidence, the service plus viewer, and - since GE-0067 -
`experiments/reproduce.py`. Open: beating the baseline (**F1 yes, orientation
not measurable on 16A** - see below), the generator's "realistic images with
exact labels" (both halves measured and failing - GE-0062), `docker compose up`
(GE-0057, no container runtime here), and the README and tag (GE-0025). Read
MVP.md section 2 for the citation under each box, and **keep it ticked as work
lands** - it sat ten-for-ten unticked while five were in fact met, which is how
the release ended up queued behind a sim-to-real gap it never depended on.

**Two findings from 2026-11-28 reshaped the top of the order.**

*The orientation half of the headline cannot be ticked on 16A, and GE-0065
briefly did.* The medians favour the model (49.7 against 60.8 degrees) but
GE-0026 could not establish the image's azimuth reference against any of 4320
candidates, and the picks carry no shared azimuthal opinion, so both numbers
sit in an unestablished frame near chance. `docs/results.md` already said it -
"no orientation may be reported as validated against the image" - and GE-0066
corrected the tick. The README must report F1 as a result and orientation as a
limitation.

*The 16B image exists, and the search had been looking in the wrong
submission.* It is not in 1727 (dip log only) but in **GDR 1531**, now
registered as `forge-16b-logs`. So GE-0021 is live work, not a dead end - and
because 16B is the only FORGE well publishing true orientations, it is the only
route to the number the box above wants. It is scheduled **after** the tag, and
GE-0066 removed it from GE-0025's `depends_on` so that shipping no longer waits
on a 1.8 GB download and a training run.

The science order below is unchanged; what changed is that shipping no longer
waits on any of it.

Backlog folders have no order in them, so this is where the order lives. As of
**2026-11-25**, after GE-0036:

| # | Ticket | Why here |
|---|---|---|
| ~~0~~ | ~~GE-0031, GE-0026~~ | done (#35, #36) |
| ~~1~~ | ~~**GE-0032** serve the swept threshold~~ | done (#37) |
| ~~2~~ | ~~**GE-0033** fit the threshold on the fine-tune block~~ | done (#38): 0.054 to 0.273, and the fitter's cap is the real constraint |
| ~~3~~ | ~~**GE-0035** measure the domain gap~~ | done (#39): the gap is background texture, and the type head is unidentifiable |
| ~~4a~~ | ~~**GE-0041** bed_boundary is unidentifiable~~ | done (#40): the ceiling is 0.771, so 22.9% of every synthetic type accuracy is the generator. Its generator work moved to GE-0036 (#41) |
| ~~-~~ | ~~**GE-0045** unblock the loop~~ | done (#41): splits approved, GE-0041 split, `CLAUDE.md` and the agent files tracked |
| ~~-~~ | ~~**GE-0046** remove the approval gates~~ | done (#42): no rule needs Steven's confirmation; every gate is a recorded decision |
| ~~-~~ | ~~**GE-0039** refresh the proposal's numbers~~ | done (#43): figures read from `docs/results.md` at build time, and the one flattering figure was a 5 m window read as the whole well |
| ~~-~~ | ~~**GE-0047** name the checkpoint a run writes~~ | done (#46): `--checkpoint-name`, so a dozen comparison runs stop overwriting one file |
| ~~-~~ | ~~**GE-0048** unlabelled 58-32, domain gap on two wells~~ | the targets survived a second well and grew; the control collapsed from first place to ninth |
| ~~-~~ | ~~**GE-0036** fit the generator~~ | done (#48): the fit landed and **the probe says it made the network worse on real rock**. No retrain, no ablation - see below |
| 1 | **GE-0020** pretrain on real FMI | now the only live lever on the sim-to-real gap, and it was always the other half of the pair |
| 2 | **GE-0049** correlated noise model | the generator's own next move, opened by GE-0036's negative. An ADR before it is a run, and it carries GE-0036's five unmet criteria |
| 3 | **GE-0034** retrain the ensemble | run once, on whichever recipe wins, rather than twice. Still waiting for a recipe worth it |
| 4 | **GE-0025** ship v0.1.0 | GE-0024 is done (#59). GE-0025 is now blocked only by GE-0021, and that ticket's own first criterion allows closing it on a negative |
| - | **GE-0040** byte-reproducible fixtures | **in flight**: the inherited fix in `7160b67` turned out to be half-broken, so it is a cherry-pick plus a defect |
| 5 | **GE-0021** cross-well on 16B | **unblocked** (GE-0066): the image is in GDR 1531, not 1727. The only route to a validated real-data orientation number. After the tag |
| - | **GE-0037** assert the label inventory | independent of the above; protects a document rather than a number |
| - | **GE-0038** fitter gates on a real mask | opened by GE-0033; best run *after* a better mask exists, not before |

**GE-0035 changed the order it was filed under, which is what it was for.**
The ranked gap names `background.fractal_amplitude` by two independent routes,
so GE-0036 has a target. But every rank correlation between a statistic and
the network's firing rate is weak - the strongest is -0.21 - so the run says
*what* differs without establishing *what causes* the model's behaviour. If the
gap is not in statistics a generator can be tuned towards, GE-0020's
pretraining on real FMI may beat GE-0036's knob-tuning, and it is no longer
obvious which should run first.

**GE-0048 settled that, by doing the free half of both tickets first.** The two
levers were never really a choice between tickets: each had a stage that cost
no GPU and made the other's expensive stage better. GE-0020's first two
criteria - download 58-32, read it as unlabelled strips - were the cheaper of
those, so they were lifted out and run.

The result favours GE-0036. On two wells every ranked target *grew*
(`contrast 8px` +2.61 to +2.77, `gradient p50` +1.08 to +1.28) and the control
collapsed from -5.16 and first place to +0.14 and ninth, because 58-32's 66%
pad coverage pulls the real mean to within a point of the generator's. So the
table GE-0036 tunes against is no longer led by the one row that must never be
an instruction, and the gap is a property of real rock rather than of 16A's
tool.

GE-0035's honest negative survives - no texture statistic predicts the firing
rate - but GE-0048 found that negative is confounded: across two tools the
control is the *top* correlate at +0.35, which is partly a label for which well
a block came from. That is an argument for correlating within each well, not an
argument for pretraining.

**GE-0036 then ran, and the order changed again - this time on a result that
was not in anyone's plan.** The fit worked as an image-matching exercise: 7 of
8 statistics inside tolerance, `contrast 8px` from +2.77 to -0.18, and the two
background knobs reproducing across three different feature mixes. Then the
probe trained two 1,500-step networks differing in nothing but the generator
and scored them on real 16A, and the **fitted** generator's model marked *more*
of the real image at all eleven swept thresholds - 45.81% of live pixels
against 15.01% at threshold 0.5, where both generators' own class masks sit at
3.79%.

So matching the generator's marginal texture statistics to real granite made
the network **less** selective on real granite. That is the first direct test
of ADR 0003 decision 1's premise against a network rather than against an
image, and the premise failed. The retrain and the ablation were declined on
it, which is what the probe was built to be able to do.

Two consequences for the order above. **GE-0020 is now the only live lever**,
and it no longer has a competitor whose stage 2 might have beaten it. And
**GE-0049** exists: `gradient p50` stuck at +1.34 is the residual that explains
the failure - a sum of bilinearly upsampled octaves has no correlated detail at
the pixel scale, so the only route the search had to fine-scale contrast was
raising coarse amplitude, which is exactly what the network then learned to
fire on. Replacing the noise model is a change to how the generator makes
texture, so it is an ADR and not another knob.

Whichever of GE-0020 and GE-0049 runs second must still re-state its baseline
on the winning generator, as GE-0035 warned - that has not changed.

**So the order is GE-0036 first, then GE-0020**, and the 24,000-step retrain is
still gated on a 1,500-step probe reading per-block mask density rather than
F1 - GE-0031 established matched short runs as enough to compare two recipes,
and density is the number that cannot move for unrelated reasons. GE-0020 also
inherits a decision GE-0048 deliberately left it: run 3 is only 41.76 m, less
unlabelled depth than 16A's own fine-tune block, so pretraining volume needs
the optional 2.14 GB archive.

**GE-0041 answered the part of that which was measurable**, and it ran first
for exactly that reason. `bed_boundary` and `conductive_fracture` are drawn
pixel-identically by the generator, so a share of every type accuracy the
project reports is a labelling defect rather than model quality - and the share
is now measured rather than guessed at: the ceiling is 0.771, so **22.9% of
every synthetic type accuracy is the generator**. `07-model-synthetic` reads
0.760, which is 99% of everything the generator allows.

**Those two figures are superseded, and the paragraph above is kept as the
record of what GE-0041 found rather than as current numbers (GE-0067).**
GE-0036 stopped drawing `bed_boundary` instead of fixing it, so the defect went
by subtraction: `10-type-identifiability` now reads a ceiling of **0.884**, and
11.6% rather than 22.9% of a synthetic type accuracy is the generator. The
0.760 is therefore 86% of the ceiling, not 99%. Quote 0.884 and check
`docs/results.md` before quoting either.

Changing the generator was deferred to GE-0036 rather than done there, under
ADR 0003 decision 6: a change to `configs/synth.yaml` voids every synthetic row
until the baseline is re-run, and GE-0036 has to regenerate those rows anyway.
Doing it twice was the only thing on offer. GE-0034 waits on whichever of the
two levers wins, and neither number should be quoted again without the ceiling
beside it.

See [ADR 0003](../docs/adr/0003-calibrate-the-generator.md).

## Lifecycle

A ticket is a file that moves between four folders with `git mv`:

```
backlog/  ->  doing/  ->  review/  ->  done/
```

- **backlog/** — defined but not started.
- **doing/** — someone (one agent, one ticket, one branch) is working on it.
  Move the ticket here in the first commit on the ticket's branch.
- **review/** — the branch has an open PR and CI is running on it.
- **done/** — the PR is merged. The `/work-ticket` loop merges its own PR once
  the required `checks` and `fixture-eval` runs are green
  (`gh pr merge --squash`, no `--admin`) and then moves the ticket here. A PR
  opened by hand merges the same way, on the same green run. The gate is CI,
  not a person: nothing merges without a green run, and nothing waits on an
  approval (GE-0046, GE-0050).

## Naming

| Thing | Rule | Example |
|---|---|---|
| Filename | `GE-XXXX-short-name.md` | `GE-0007-data-download.md` |
| Branch | `ge-xxxx-short-name` (in the `branch:` key) | `ge-0007-data-download` |
| Commit message | starts with the ticket ID | `GE-0007: parse FMI image frames` |
| PR title | starts with the ticket ID | `GE-0007: download script for FORGE datasets` |

## Frontmatter

Copy `TEMPLATE.md`. Required keys:

- `id` — `GE-XXXX`, must match the filename.
- `title` — short imperative sentence.
- `module` — one of `dipnet`, `contract`, `infra`, `api`, `viewer`, `docs`.
- `owner` — one of the eight agents (`architect`, `data-engineer`,
  `ml-engineer`, `backend`, `frontend`, `devops`, `reviewer`, `geo-advisor`)
  or `steven`.
- `priority` — `high`, `medium` or `low`.
- `depends_on` — list of ticket IDs that must be done first, e.g. `[GE-0001]`
  or `[]`. Every ID must exist as a ticket file.
- `branch` — `ge-xxxx-short-name`, where `xxxx` matches the ticket number.

## Validation

`tickets/validate_tickets.py` checks every ticket and is run by CI (GE-0004)
and pre-commit:

```bash
uv run python tickets/validate_tickets.py
```

It exits non-zero with one message per problem. Keep it passing.

## Working a ticket

1. Branch from the latest state: `git switch -c ge-xxxx-short-name`
   (parallel agents use worktrees: `git worktree add ../ge-xxxx -b ge-xxxx-...`).
2. `git mv` the ticket from `backlog/` to `doing/` in your first commit.
3. Tick acceptance criteria as you meet them; never delete or reword them to fit.
4. Before opening the PR: update "Notes / handoff" (what was done, what is
   left, gotchas) and `git mv` the ticket to `review/`.
5. Once the PR is merged, the ticket moves to `done/`. Whoever merges on green
   does this in the same pass - the `/work-ticket` loop and a hand-opened PR
   alike.
