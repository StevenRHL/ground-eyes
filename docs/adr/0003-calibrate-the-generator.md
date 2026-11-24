# ADR 0003: The generator is fitted to real FMI, not just physically plausible

## Status

Proposed (2026-11-24)

## Context

`modules/dipnet/src/dipnet/synth` is not a helper. The generator **is** the
training set: `configs/train.yaml` says a run is reproducible from that file
plus a seed "and nothing else: the generator is the data set, so there is no
corpus to version alongside it". Every number in `configs/synth.yaml` was
therefore a decision about what the network would be trained on, and in
GE-0015 every one of them was chosen by eye for plausibility — 5 fractal
octaves at amplitude 0.25, lacunarity 2.0, gain 0.5, button noise sigma 0.04.

GE-0031 measured what that cost. The same checkpoint, read at its own swept
threshold:

| | held-out synthetic | real 16A |
|---|---|---|
| pick F1 | 0.749 | 0.202 |
| pick precision | 1.000 | 0.113 |

Both columns are published rows: `07-model-synthetic` and `06-ensemble-test`.
The real column is the GE-0019 ensemble at an untuned threshold, because that
is the recorded real-data number - GE-0031 measured a single 24,000-step member
at 0.235 and 0.136 on the same blocks but deliberately did not record it, since
a one-member ensemble has a meaningless calibration error. GE-0034 is what
moves that row. The direction of the gap is the same either way, and larger on
the recorded pair.

The mask is also several times too dense on real granite - GE-0031 logged the
real blocks handing the fitter about 11.6% of their live pixels against the
generator's 4%, in its ticket rather than in a row - so the fitter saturates
its feature ceiling in **every** block and a recall above 0.9 means "a
prediction in nearly every depth slot" rather than detection. GE-0033 measured
that saturation directly and recorded it. A model that
is excellent on its own training distribution and poor on the one it is
deployed on is a statement about the distribution, not only about the weights,
and the distribution here is a config file.

Two levers exist. Make the network robust to real texture (GE-0020's
masked-autoencoder pretraining on unlabelled real FMI), or make the training
distribution resemble the real one. This ADR is about the second, because it
is the one that requires a decision: fitting the generator to real data moves
it from a fixed physical prior to a model with fitted parameters, and that
raises a leakage question that pretraining does not.

One constraint narrows the whole problem. The network is handed what
`dipnet.model.data.normalise` returns: `log10`, then standardised by each
strip's own live pixels. The first and second moments are therefore matched by
construction and **cannot** be the gap. Pad coverage is already close (the real
16A deliverable is 51%, the generator 55%) and the 180-against-360 column
mismatch was measured at +0.005 pixel F1. What is left is higher-order
texture — exactly the part chosen by eye.

## Decision

1. **Texture, noise and artefact strengths become fitted parameters.** Each
   such knob in `configs/synth.yaml` carries the statistic it was fitted to and
   the value that statistic asked for, in the same comment style as the rest of
   the file.
2. **Physics is not fitted.** `geometry.py`'s sinusoid equation, the dip and
   azimuth conventions, the FMI sample spacing and the hole diameter stay as
   measured or published constants. Only the appearance of the rock between the
   features is fitted.
3. **The fit sees only non-test depth.** Well 58-32, which is not a test well,
   and the 1800-1900 m fine-tune block of 16A that `configs/splits.yaml`
   reserves for adaptation. Never the 16A test blocks and never 16B. A
   generator fitted on the test well is a test-trained model with extra steps,
   and it is *more* dangerous than training on the test set directly because
   the leakage is invisible in the training command. Each ticket that fits
   anything asserts this with a test rather than a comment.
4. **The fine-tune block has a budget, and the budget is published.** It is
   100 m and 54 picks, and it already carries GE-0019's isotonic calibrator.
   Adding GE-0033's threshold, this ADR's texture fit and GE-0020's
   fine-tuning makes four fits against the same 54 picks. So: every fit made
   against that block is recorded in one table in `docs/results.md` saying what
   it consumed, and any value fitted on it is reported with its split-half
   stability (fit on the shallow 50 m, check on the deep 50 m, and the
   reverse). "Fitted on real data" must never quietly mean "fitted to 54
   picks".
5. **Statistics are computed on what the network is handed**, through
   `dipnet.model.data.normalise`, not on raw arrays. A gap that normalisation
   removes is not a gap the model can see.
6. **A generator change invalidates every synthetic row.** When the committed
   `configs/synth.yaml` changes, `01-hough-synthetic` is re-run on the new
   generator or the synthetic model-vs-baseline comparison is declared void in
   `docs/results.md`. Two rows scored on different data are not a comparison,
   and this is the easiest way in the project to accidentally publish one.

## Consequences

- The synthetic numbers stop being a fixed yardstick. Every re-recorded
  synthetic row names the generator it was scored on, and the baseline moves
  with it (decision 6). This is the main cost of the decision.
- A realism ablation finally has a target. `configs/synth.yaml` already says
  switchable artefacts exist so that "the project can report which parts of
  realism actually close the sim-to-real gap instead of assuming all of them
  help" — until now there was no measured gap to close them against.
- The generator can be made *worse* in a way that only shows up on real data:
  a knob fitted to one statistic can degrade another. Hence the requirement
  that held-out synthetic accuracy is reported alongside real accuracy on every
  retrain, so a realism gain bought with a synthetic loss is visible.
- The claim in `configs/train.yaml` — reproducible from the config and the seed
  alone — survives, because the fitted values live in the committed config.
- The MVP's week-1 discipline is unchanged: this touches no split, and the
  splits file is still the only thing that decides what is test.

## Alternatives considered

- **Pretraining alone (GE-0020), generator left fixed.** Rejected as the
  *only* lever, not rejected as a lever: pretraining changes the encoder's
  starting point, while 11.6%-against-4% is a property of the distribution the
  network is then fitted to. Both are planned, and experiment 4 exists
  precisely to say which one paid.
- **Histogram or statistic matching at inference, mapping real strips towards
  the synthetic distribution.** Rejected for now. It discards real texture
  rather than learning it, it must be fitted on real data anyway so it carries
  the same leakage question with less upside, and `normalise` already does the
  first-order version of it. Keep as a fallback only if GE-0035 finds the gap
  is first-order after all.
- **Train on real labels directly.** The premise of the whole MVP is that
  labelled real data is scarce: 893 usable picks on one well, which is also the
  test well. The only legitimate real labels are the fine-tune block's 54, and
  using them is experiment 5, not a substitute for the generator.
- **Leave it and ship the honest number.** Defensible, and it is what
  `docs/results.md` does today. Rejected as the *next* step because the gap is
  now measured, triangulated to one cause, and cheap to attack from the config
  side; shipping it unexamined would leave the project's headline claim weaker
  than its evidence allows.
