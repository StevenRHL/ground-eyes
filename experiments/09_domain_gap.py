"""Experiment 9: what a real FMI strip has that a generated one does not (GE-0035).

GE-0031 and GE-0033 both ended at the same wall. The model scores pick F1 0.749
at precision 1.000 on held-out synthetic and a fraction of that on real
granite; its mask is several times too dense there; and its type head, which is
right about three quarters of the time on synthetic, calls 25 of 28 matched
picks `resistive_fracture` on real rock. Every one of those is a statement
about the distribution the network was fitted to, which is a config file.

So this run measures the distributions rather than the model: the same
statistics over real strips and generated ones, as
:func:`dipnet.model.data.normalise` hands them to the network, plus what the
network does on each block. It trains nothing and fits nothing.

**What it may fit on, and what it may only describe.** The ranked differences
that GE-0036 will tune the generator against come from the 1800-1900 m
fine-tune block that `configs/splits.yaml` reserves for adaptation, and from
well 58-32, which is not a test well. The 16A test blocks are measured and
reported for context and are **never** an input to a target
(:func:`targets`, and a test asserts it). A generator fitted against the test
well would be a test-trained model with the leakage hidden in a YAML file.

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes
    uv run python -m dipnet.io.forge
    uv run python experiments/09_domain_gap.py

Deterministic: the generator is seeded and nothing here samples.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval.domain import (  # noqa: E402
    DomainConfig,
    StripStats,
    flatten,
    measure,
)
from dipnet.eval.results import record_note  # noqa: E402
from dipnet.eval.splits import (  # noqa: E402
    DepthBlock,
    Split,
    block_strip,
    load_splits,
    overlap,
)
from dipnet.io import forge, unlabelled  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.forge import ForgeDataError  # noqa: E402
from dipnet.io.picks import LABEL_MAP, WELL_16A, WELL_16B, WELL_LABELS, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.model.predict import Thresholds, predict  # noqa: E402
from dipnet.model.train import load_checkpoint  # noqa: E402
from dipnet.model.unet import DipNet  # noqa: E402
from dipnet.synth import CLASS_INDEX, SynthConfig, generate  # noqa: E402

log = logging.getLogger("experiment-09")

RUN_NAME: Final = "09-domain-gap"
FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "domain-gap.png"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
DEFAULT_CHECKPOINT: Final = repo_root() / "models" / "ge0031-synthetic-seed0.pt"

BLOCK_HEIGHT_M: Final = 2.0
"""Matched to every other real-data run, so a block here is a block there."""

DEFAULT_TEST_BLOCKS: Final = 60
"""Test blocks described for context. Spread across the interval, not taken from one end."""

SYNTHETIC_STRIPS: Final = 24
"""Generated strips, at the real deliverable's width. GE-0031's sample size for the same job."""

REAL_AZIMUTH_COLUMNS: Final = 360
"""The processed 16A deliverable is 360 columns of one degree; the generator
defaults to 180 of two. Statistics are compared at the real width so that a
difference in sampling is not read as a difference in rock."""

SPREAD_FLOOR: Final = 1e-9
"""Smallest within-real spread, relative to the values themselves, that counts.

Below this the spread is floating-point noise rather than variation between
blocks, and standardising by it reports a difference of order 1e15.
"""

STORED: Final = "synthetic"
REAL: Final = "real"
"""The two cuts. `synthetic` is the threshold the checkpoint carries, swept on
generated strips; `real` is the one GE-0033 fitted on the reserved block of
16A. They differ by a factor of sixteen in mask density, so a statement about
one is not a statement about the other."""

REAL_POPULATIONS: Final = ("real-fine-tune", "real-test", "real-58-32")
"""Populations made of real rock.

Named because the network is now run over the generated strips too, so every
claim of the form "on real rock the head does X" has to say which samples it
means or it silently averages the thing being compared into the comparison.
"""

CONTROLS: Final = frozenset({"live fraction"})
"""Statistics that are *known* to differ and are not targets.

Pad coverage is 51% real against 55% generated and has been since GE-0008; it
is measured to prove the comparison is working, not to be matched. It must be
kept out of any "start here" conclusion, because the standardised unit can and
does promote it to the top of the table (see the write-up).
"""

FITTABLE: Final = ("real-fine-tune", "real-58-32")
"""Populations GE-0036 may tune the generator against. 16A test blocks are not one."""


@dataclass(frozen=True, slots=True)
class Response:
    """What the network did on one strip at one cut, before anything is fitted."""

    threshold: float
    on_feature_share: float
    """Share of live pixels the on-feature head marks."""

    class_shares: dict[str, float]
    """Share of the *marked* pixels each type the head assigned, so a collapse is visible."""

    @property
    def dominant(self) -> tuple[str, float]:
        """The class taking the largest share, and that share."""
        return max(self.class_shares.items(), key=lambda pair: pair[1])


@dataclass(frozen=True, slots=True)
class Sample:
    """One strip: where it came from, what it looks like, what the network said."""

    population: str
    stats: StripStats
    responses: dict[str, Response]
    """Keyed by cut - `synthetic` for the checkpoint's own threshold, `real` for
    the one GE-0033 fitted on real rock. Empty when no checkpoint was given,
    which is a legitimate run: measuring the images needs no network."""

    @property
    def response(self) -> Response | None:
        """The reading at the checkpoint's own threshold, which is the default cut."""
        return self.responses.get(STORED)


@dataclass(frozen=True, slots=True)
class Difference:
    """One statistic, and how far real sits from synthetic in real's own spread."""

    name: str
    real: float
    synthetic: float
    spread: float
    """Standard deviation within the real population, the unit of the comparison."""

    knob: str
    """The `configs/synth.yaml` setting that moves this, for GE-0036."""

    @property
    def is_control(self) -> bool:
        """Known to differ, and not something to tune the generator towards."""
        return self.name in CONTROLS

    @property
    def standardised(self) -> float:
        """Real minus synthetic, in units of the within-real spread.

        The floor is relative rather than zero on purpose. A statistic that is
        constant across blocks - `live fraction` very nearly is, over one well -
        has a sample standard deviation of float noise rather than of 0.0:
        ``np.nanstd`` of three identical 0.8s is 1.1e-16. Dividing by that
        gives a difference of order 1e15, which is finite, sorts to the top of
        the ranked table, and would send GE-0036 to chase a knob against
        rounding error.
        """
        scale = max(abs(self.real), abs(self.synthetic))
        if not math.isfinite(self.spread) or self.spread <= scale * SPREAD_FLOOR:
            return math.nan
        return (self.real - self.synthetic) / self.spread


KNOBS: Final = {
    "gradient p50": "background.fractal_amplitude",
    "gradient p90": "background.fractal_amplitude, features.contrast",
    "gradient p99": "features.contrast, artefacts.button_noise.sigma",
    "contrast 4px": "features.thickness_m, features.contrast",
    "contrast 8px": "background.fractal_amplitude",
    "contrast 16px": "background.bed_thickness_m, background.fractal_lacunarity",
    "run length": "features.count, background.fractal_gain",
    "column gain": "artefacts.button_noise.column_gain_sigma",
    "spectrum slope": "background.fractal_lacunarity, background.fractal_gain",
    "live fraction": "artefacts.pad_gaps.pad_coverage (the control)",
}
"""Which generator setting each statistic points at.

Named here rather than inferred, because the point of the ranked table is to
hand GE-0036 somewhere to start; a difference with no knob behind it is an
observation and not an instruction.
"""


def real_only(samples: Sequence[Sample]) -> list[Sample]:
    """The samples made of real rock, for any claim that is about real rock."""
    return [sample for sample in samples if sample.population in REAL_POPULATIONS]


def respond(
    network: DipNet, image: FmiImage, *, thresholds: Mapping[str, float]
) -> dict[str, Response]:
    """The network's reading of one strip at each cut, as shares rather than counts.

    Both cuts come out of **one** forward pass. They are measured together
    because GE-0033 found the pick-level type collapse at the real-domain
    threshold while the natural cut to describe a mask with is the checkpoint's
    own, and reporting one as though it were the other joins two measurements
    that differ by a factor of sixteen in mask density.
    """
    prediction = predict(network, image)
    live = int(np.count_nonzero(prediction.live)) or 1
    readings: dict[str, Response] = {}
    for label, threshold in thresholds.items():
        mask = prediction.mask_at(threshold)
        marked = int(np.count_nonzero(mask)) or 1
        readings[label] = Response(
            threshold=threshold,
            on_feature_share=int(np.count_nonzero(mask)) / live,
            class_shares={
                name: float(np.count_nonzero(mask == index)) / marked
                for name, index in CLASS_INDEX.items()
            },
        )
    return readings


def load_image_and_survey() -> tuple[FmiImage, Survey] | None:
    """The processed deliverable and the survey recorded alongside it."""
    try:
        path = forge.require_processed_image()
    except ForgeDataError as error:
        log.warning(
            "%s; cannot run. Fetch and unpack it with: "
            "uv run python -m dipnet.io.download --dataset forge-16a-logs --yes "
            "&& uv run python -m dipnet.io.forge",
            error,
        )
        return None
    log.info("reading %s", path.name)
    image = read_fmi(path, ReadOptions(image_channel=IMAGE_CHANNEL, no_data=ABSENT_VALUES))
    return image, read_survey(path)


def real_blocks(image: FmiImage, split: Split, *, count: int | None) -> tuple[DepthBlock, ...]:
    """Blocks of one split that the image and the published pick log share."""
    picks = list(load_picks(split.well))
    md_range = overlap(image.md_range_m, split.logged_md_range_m(picks))
    return split.blocks(md_range, BLOCK_HEIGHT_M, count=count)


def unlabelled_samples(
    config: DomainConfig,
    *,
    network: DipNet | None = None,
    thresholds: Mapping[str, float] | None = None,
    count: int | None = None,
) -> list[Sample]:
    """Well 58-32's blocks, measured and read exactly as 16A's are.

    Empty if the well is not downloaded, which is a legitimate run rather than
    a failure: this is what GE-0035 had, and the write-up says so in that case
    instead of quietly describing one well as though it were rock in general.

    No survey and no picks are involved. 58-32 publishes a dip log but no
    image-registered pick table, and nothing measured here needs either: the
    statistics read what `normalise` returns.
    """
    try:
        image = unlabelled.read_image()
    except ForgeDataError as error:
        log.warning("%s; measuring 16A alone", error)
        return []
    blocks = unlabelled.strips(image, BLOCK_HEIGHT_M, count=count)
    log.info("measuring %d real-%s block(s)", len(blocks), unlabelled.WELL)
    return [
        Sample(
            population=f"real-{unlabelled.WELL}",
            stats=measure(strip, config),
            responses=(
                respond(network, strip, thresholds=thresholds)
                if network is not None and thresholds
                else {}
            ),
        )
        for strip in blocks
    ]


def synthetic_samples(
    config: DomainConfig,
    *,
    strips: int,
    network: DipNet | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> list[Sample]:
    """Generated strips at the real image's width, measured and read the same way.

    The network is run over them too, which is what makes the response table a
    comparison rather than a description. Any claim about what the type head
    does on real rock needs the synthetic row beside it: "the network never
    predicts this class on real rock" means one thing if it predicts it on
    synthetic and nothing at all if it never predicts it anywhere.
    """
    synth = SynthConfig.from_yaml()
    synth = dataclasses.replace(
        synth,
        strip=dataclasses.replace(synth.strip, azimuth_samples=REAL_AZIMUTH_COLUMNS),
    )
    samples = []
    for seed in range(strips):
        image = generate(synth, seed=seed).image
        samples.append(
            Sample(
                population="synthetic",
                stats=measure(image, config),
                responses=(
                    respond(network, image, thresholds=thresholds)
                    if network is not None and thresholds
                    else {}
                ),
            )
        )
    return samples


def spearman(first: Sequence[float], second: Sequence[float]) -> float:
    """Rank correlation, so one extreme block cannot carry the relationship.

    Spearman rather than Pearson because these statistics are not expected to
    be linearly related to a firing rate - only monotonically, if at all.
    """
    usable = [
        (a, b) for a, b in zip(first, second, strict=True) if math.isfinite(a) and math.isfinite(b)
    ]
    if len(usable) < 3:  # noqa: PLR2004 - a correlation needs more than a pair
        return math.nan
    left = _ranks([a for a, _ in usable])
    right = _ranks([b for _, b in usable])
    if left.std() == 0.0 or right.std() == 0.0:
        return math.nan
    return float(np.corrcoef(left, right)[0, 1])


def _ranks(values: Sequence[float]) -> np.ndarray:
    """Ranks with ties averaged, which is what makes this Spearman and not noise.

    Ranking by position alone would give a constant series the ranks 0, 1, 2, 3
    and report a perfect correlation with anything - and `live fraction` is very
    nearly constant across blocks of one well, so that is not a corner case
    here, it is one of the rows in the table.
    """
    held = np.asarray(values, dtype=np.float64)
    order = np.argsort(held, kind="stable")
    ranks = np.empty(held.size, dtype=np.float64)
    start = 0
    for index in range(1, held.size + 1):
        if index == held.size or held[order[index]] != held[order[start]]:
            ranks[order[start:index]] = (start + index - 1) / 2.0
            start = index
    return ranks


def targets(samples: Sequence[Sample]) -> list[Difference]:
    """The ranked differences GE-0036 may tune the generator against.

    Reads the fine-tune block and 58-32 only. The 16A test blocks are described
    by this run and must never reach a target: a generator fitted against the
    test well is a test-trained model whose leakage lives in a YAML file rather
    than in a training command.
    """
    fittable = [sample for sample in samples if sample.population in FITTABLE]
    synthetic = [sample for sample in samples if sample.population == "synthetic"]
    if not fittable or not synthetic:
        return []
    names = list(flatten(fittable[0].stats))
    differences: list[Difference] = []
    for name in names:
        real_values = np.asarray(
            [flatten(sample.stats)[name] for sample in fittable], dtype=np.float64
        )
        synthetic_values = np.asarray(
            [flatten(sample.stats)[name] for sample in synthetic], dtype=np.float64
        )
        differences.append(
            Difference(
                name=name,
                real=float(np.nanmean(real_values)),
                synthetic=float(np.nanmean(synthetic_values)),
                spread=float(np.nanstd(real_values)),
                knob=KNOBS.get(name, "unknown"),
            )
        )
    return sorted(
        differences,
        key=lambda difference: (
            abs(difference.standardised) if math.isfinite(difference.standardised) else -1.0
        ),
        reverse=True,
    )


def difference_table(ranked: Sequence[Difference]) -> str:
    rows = [
        "| statistic | real | synthetic | real - synthetic, in real's own spread | knob |",
        "|---|---|---|---|---|",
    ]
    for difference in ranked:
        standardised = (
            f"**{difference.standardised:+.2f}**"
            if math.isfinite(difference.standardised)
            else "n/a"
        )
        name = f"{difference.name} *(control)*" if difference.is_control else difference.name
        rows.append(
            f"| {name} | {difference.real:.3f} | {difference.synthetic:.3f} "
            f"| {standardised} | `{difference.knob}` |"
        )
    return "\n".join(rows)


def response_table(samples: Sequence[Sample]) -> str:
    """What the network does on each population, at each cut, as shares of what it marked."""
    classes = sorted(CLASS_INDEX)
    rows = [
        "| population | cut | threshold | marked share of live px | " + " | ".join(classes) + " |",
        "|" + "---|" * (len(classes) + 4),
    ]
    found = False
    for population in ("real-fine-tune", "real-test", "synthetic"):
        for label in (STORED, REAL):
            responses = _with_response(samples, population, label)
            if not responses:
                continue
            found = True
            marked = float(np.mean([response.on_feature_share for response in responses]))
            shares = [
                float(np.mean([response.class_shares[name] for response in responses]))
                for name in classes
            ]
            rows.append(
                f"| {population} | {label} | {responses[0].threshold:g} "
                f"| {100 * marked:.1f}% | " + " | ".join(f"{share:.3f}" for share in shares) + " |"
            )
    return "\n".join(rows) if found else ""


def _with_response(samples: Sequence[Sample], population: str, label: str) -> list[Response]:
    return [
        sample.responses[label]
        for sample in samples
        if sample.population == population and label in sample.responses
    ]


def correlations(samples: Sequence[Sample]) -> dict[str, float]:
    """Each statistic's rank correlation with the on-feature firing share.

    Over real blocks only. The question is not whether real and synthetic
    differ - the table above answers that - but which difference *predicts* how
    hard the network fires, which is the thing that has to change.
    """
    scored = [sample for sample in real_only(samples) if sample.response is not None]
    if len(scored) < 3:  # noqa: PLR2004
        return {}
    firing = [sample.response.on_feature_share for sample in scored if sample.response]
    names = list(flatten(scored[0].stats))
    return {
        name: spearman([flatten(sample.stats)[name] for sample in scored], firing) for name in names
    }


def correlation_table(ranked: dict[str, float]) -> str:
    ordered = sorted(
        ranked.items(),
        key=lambda pair: abs(pair[1]) if math.isfinite(pair[1]) else -1.0,
        reverse=True,
    )
    rows = ["| statistic | rank correlation with the firing share |", "|---|---|"]
    rows += [
        f"| {name} | {value:+.2f} |" if math.isfinite(value) else f"| {name} | n/a |"
        for name, value in ordered
    ]
    return "\n".join(rows)


def figure(samples: Sequence[Sample], ranked: Sequence[Difference]) -> Path:
    """The ranked gap, and the firing rate against the statistic that best predicts it."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 5.0))

    usable = [d for d in ranked if math.isfinite(d.standardised)]
    # The control is drawn grey and labelled, because it is the largest bar and
    # a reader who takes the longest bar as the finding would take away the
    # opposite of what this run concluded.
    names = [f"{d.name} (control)" if d.is_control else d.name for d in usable][::-1]
    values = [d.standardised for d in usable][::-1]
    colours = [
        "tab:grey" if d.is_control else ("tab:red" if d.standardised > 0 else "tab:blue")
        for d in usable
    ][::-1]
    left.barh(names, values, color=colours)
    left.axvline(0.0, color="black", linewidth=0.8)
    left.set_xlabel("real - synthetic, in units of the within-real spread")
    left.set_title("What differs, ranked (grey is the control, not a target)", fontsize=9)
    left.grid(alpha=0.3, axis="x")

    scored = [sample for sample in real_only(samples) if sample.response is not None]
    if scored:
        linked = {
            name: value for name, value in correlations(samples).items() if name not in CONTROLS
        }
        best = max(
            linked.items(),
            key=lambda pair: abs(pair[1]) if math.isfinite(pair[1]) else -1.0,
        )[0]
        right.scatter(
            [flatten(sample.stats)[best] for sample in scored],
            [sample.response.on_feature_share * 100 for sample in scored if sample.response],
            s=12,
            alpha=0.7,
            color="tab:purple",
        )
        right.set_xlabel(best)
        right.set_ylabel("% of live pixels the on-feature head marks")
        right.set_title(f"The firing rate against {best}", fontsize=10)
        right.grid(alpha=0.3)

    fig.suptitle("Experiment 9: the sim-to-real gap, measured on the network's own input")
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)
    return FIGURE_PATH


def counts(samples: Sequence[Sample]) -> dict[str, int]:
    tally: dict[str, int] = {}
    for sample in samples:
        tally[sample.population] = tally.get(sample.population, 0) + 1
    return tally


def note(
    samples: Sequence[Sample], ranked: Sequence[Difference], *, checkpoint: Path | None
) -> str:
    """The write-up: what differs, what predicts the firing rate, and what is next."""
    tally = counts(samples)
    linked = correlations(samples)
    # Controls are excluded here for the same reason they are excluded from the
    # figure's scatter: `live fraction` is pad geometry, so naming it as the
    # statistic that predicts the firing rate would be an instruction to tune
    # the one row that must never be one. Before GE-0048 this filter did not
    # exist and did not bite, because with a single well the control sat
    # mid-table; with two wells of different pad coverage it is the **top**
    # correlate, and the prose would have named it while the figure plotted
    # something else.
    targeted = {name: value for name, value in linked.items() if name not in CONTROLS}
    strongest = (
        max(targeted.items(), key=lambda pair: abs(pair[1]) if math.isfinite(pair[1]) else -1.0)
        if targeted
        else None
    )
    missing_58 = "real-58-32" not in tally
    return f"""
What a real FMI strip has that a generated one does not, measured on what the network is given.

**Why these statistics and not others.** The network sees what
`dipnet.model.data.normalise` returns: `log10`, then standardised by each
strip's own live pixels. So the mean and the variance of any two strips are
matched **by construction** and cannot be the gap. Pad coverage cannot be
either - {_coverage_clause(samples)} - and GE-0031
measured the 180-against-360 column mismatch at +0.005 pixel F1. What is left
is higher-order texture, which is exactly the part of `configs/synth.yaml` that
GE-0015 chose by eye. Everything below reads only windows that are entirely
live, because `normalise` writes 0.0 into a pad gap and that zero is
indistinguishable from a live pixel sitting at the mean.

**Populations.** {_tally_sentence(tally)}
{_coverage_sentence(missing_58)} The ranked table is computed from the
reserved fine-tune block{"" if missing_58 else " and 58-32"} only; the 16A test
blocks are described for context and are never an input to it, which a test
asserts. A generator fitted against the test well
would be a test-trained model with its leakage hidden in a YAML file.

{difference_table(ranked)}

{_headline(ranked)}

{_correlated_rows(ranked)}

{_mechanism(ranked)}

{_convergence(ranked)}

**What the network does on each population.** Every figure here is a mean over
blocks of that block's own share, not a pooled count over pixels - so a block
marking 0.4% of its live pixels counts the same as one marking 0.7%. The two
differ: pooled over marked pixels, `resistive_fracture` at the real cut comes
out around 45% rather than 42%. Per-block is the right weighting when the
question is what the network does to a *block*, which is what the fitter is
handed.

{response_table(samples)}

{_collapse_sentence(samples)}

**Which difference predicts the firing rate.** The table above says the images
differ; this says which difference moves the thing that has to change. Rank
correlation over real blocks, so one extreme block cannot carry it.

{correlation_table(linked)}

{_link_sentence(strongest)}

{_control_link_sentence(linked, strongest)}

**What this does not do.** It changes no knob and trains nothing. A correlation
across blocks names a candidate; only moving the setting and re-measuring
tests it, which is GE-0036. The ranked table is computed from
{sum(tally.get(name, 0) for name in FITTABLE)} fittable real block(s) against
{tally.get("synthetic", 0)} generated strips, so a correlation here is an
indication and not an estimate.{_source_sentence(checkpoint)}

![The domain gap](figures/{FIGURE_PATH.name})
"""


def _tally_sentence(tally: dict[str, int]) -> str:
    return ", ".join(f"{name} ({n})" for name, n in sorted(tally.items())) + "."


def _coverage_sentence(missing_58: bool) -> str:
    if not missing_58:
        return "Both real wells are present."
    return (
        "Well 58-32 is not downloaded, so the only real rock measured here is "
        "16A - which means the gap is characterised against one well and GE-0036 "
        "should treat it as such."
    )


def _source_sentence(checkpoint: Path | None) -> str:
    if checkpoint is None:
        return ""
    return f" The responses are from `{checkpoint.name}` at its own stored threshold."


def _mechanism(ranked: Sequence[Difference]) -> str:
    """The interpretable finding, which is not the same as the largest one.

    Generated rather than written, because it is a claim about a ratio between
    two rows and would go stale the moment either moved.
    """
    by_name = {difference.name: difference for difference in ranked}
    typical, extreme = by_name.get("gradient p50"), by_name.get("gradient p99")
    if typical is None or extreme is None or typical.synthetic <= 0.0:
        return ""
    ratio = typical.real / typical.synthetic
    extreme_gap = abs(extreme.real - extreme.synthetic) / max(abs(extreme.real), 1e-12)
    runs = by_name.get("run length")
    run_clause = (
        f" Run length agrees from the other side: real strong-gradient pixels sit in "
        f"*shorter* runs than generated ones, {runs.real:.2f} against {runs.synthetic:.2f}, "
        f"which is what speckle looks like next to traces."
        if runs is not None
        else ""
    )
    return (
        f"**The mechanism, which is not the largest difference but is the readable one.** "
        f"Real rock's **median** gradient is {ratio:.1f} times the generator's "
        f"({typical.real:.3f} against {typical.synthetic:.3f}), while its **99th percentile "
        f"is the same to within {100 * extreme_gap:.0f}%** ({extreme.real:.3f} against "
        f"{extreme.synthetic:.3f}). The generator draws a smooth background with sharp "
        f"features on it; real rock is textured *everywhere* and its strongest edges are no "
        f"stronger than the ones already being drawn.{run_clause}\n\n"
        f'That is the dense mask explained. A head trained to fire on "an edge here" finds '
        f"edge-like evidence over the whole wall on real rock. And it says what to change: "
        f"raise the background's texture and leave `features.contrast` alone, which is the "
        f"opposite of what a table led by feature-scale contrast would suggest."
    )


def _knobs_of(difference: Difference | None) -> set[str]:
    """The settings a row attributes to, split out of its comma-separated list."""
    if difference is None:
        return set()
    return {part.strip() for part in difference.knob.split(",") if part.strip()}


def _convergence(ranked: Sequence[Difference]) -> str:
    """Whether the largest target and the readable mechanism agree on a setting.

    They are independent routes to a recommendation - one picks the biggest
    standardised difference, the other reads the physics - so agreeing on a
    parameter is worth considerably more than either alone, and a reader who
    notices the write-up leading with a middling row will be looking for it.
    """
    by_name = {difference.name: difference for difference in ranked}
    usable = [d for d in ranked if math.isfinite(d.standardised) and not d.is_control]
    biggest = usable[0] if usable else None
    mechanism = by_name.get("gradient p50")
    if biggest is None or mechanism is None or biggest.name == mechanism.name:
        return ""
    shared = _knobs_of(biggest) & _knobs_of(mechanism)
    if not shared:
        return (
            f"**The two routes disagree about the setting.** The largest target "
            f"({biggest.name}) attributes to `{biggest.knob}` and the mechanism "
            f"({mechanism.name}) to `{mechanism.knob}`. GE-0036 should treat neither as "
            "settled and change one at a time."
        )
    names = ", ".join(f"`{knob}`" for knob in sorted(shared))
    return (
        f"**Both routes name the same setting, which is the strongest thing in this run.** "
        f"The largest target, {biggest.name} at {biggest.standardised:+.2f}, and the readable "
        f"mechanism, {mechanism.name} at {mechanism.standardised:+.2f}, attribute to "
        f"{names} independently - one chosen by size, the other by physics. A recommendation "
        "two different arguments arrive at separately is worth more than either, and it is "
        "what earns leading on the smaller row."
    )


def _correlated_rows(ranked: Sequence[Difference]) -> str:
    """Warn that the contrast rows are one statistic at three scales."""
    family = [d.name for d in ranked if d.name.startswith("contrast ")]
    if len(family) < 2:  # noqa: PLR2004
        return ""
    return (
        f"**{', '.join(family)} are one statistic at three scales, not three findings.** They "
        "are computed from the same pixels over nested boxes and move together, so a reader "
        "taking the top rows as independent evidence would count contrast three times and see "
        "a broader result than there is."
    )


def _headline(ranked: Sequence[Difference]) -> str:
    """The biggest difference that is actually a target, and what the control did."""
    usable = [d for d in ranked if math.isfinite(d.standardised)]
    if not usable:
        return "**No statistic could be compared**, which means the populations did not both load."
    biggest = next((d for d in usable if not d.is_control), None)
    control = next((d for d in usable if d.is_control), None)
    if biggest is None:
        return (
            "**Every statistic that could be compared is a control**, so this run names no "
            "target. That is a failure of the measurement rather than a finding about the rock."
        )
    direction = "more" if biggest.standardised > 0 else "less"
    headline = (
        f"**The largest difference that is a target is {biggest.name}**: real rock has "
        f"{direction} of it, by {abs(biggest.standardised):.2f} of the spread *within* real "
        f"blocks themselves. That is the unit that matters - a difference smaller than the "
        f"variation between one real block and the next is not something a generator can be "
        f"asked to match. `{biggest.knob}` is where GE-0036 should start."
    )
    if control is None or abs(control.standardised) <= abs(biggest.standardised):
        return headline
    return (
        f"{headline}\n\n**The control outranks it, and that is the caveat to carry.** "
        f"`{control.name}` comes out at {control.standardised:+.2f}, above every real target, "
        f"from an absolute difference of {abs(control.real - control.synthetic):.3f} - the "
        f"51%-against-55% pad coverage that has been known since GE-0008 and is deliberately "
        f"not something to tune. It ranks first because the unit is the spread *within* real "
        f"blocks, and every block of one well has very nearly the same coverage, so a tiny "
        f"spread turns a tiny difference into a large score. Standardising is still the right "
        f"comparison - it is what stops a statistic with large units dominating one with small "
        f"ones - but it promotes anything that is uniform across blocks, and the control is "
        f"here to make that visible rather than to be fixed."
    )


def _dominant(
    samples: Sequence[Sample], label: str, *, population: str | None = None
) -> tuple[str, float, float] | None:
    """The class taking the largest mean share at one cut, optionally in one population.

    Population matters. Pooling the fine-tune and test blocks averages two
    answers that need not agree, and on the first run they did not: pooled, the
    class looked as though it flipped with the cut; per population it flips on
    one and holds on the other. A sentence built on the pooled number would
    have been true and misleading at once.
    """
    chosen = [
        sample
        for sample in real_only(samples)
        if label in sample.responses and (population is None or sample.population == population)
    ]
    if not chosen:
        return None
    responses = [sample.responses[label] for sample in chosen]
    means = {
        name: float(np.mean([response.class_shares[name] for response in responses]))
        for name in sorted(CLASS_INDEX)
    }
    top, share = max(means.items(), key=lambda pair: pair[1])
    return top, share, responses[0].threshold


def _flip(samples: Sequence[Sample], population: str) -> str:
    """Whether one population's dominant class survives the change of cut."""
    at_stored = _dominant(samples, STORED, population=population)
    at_real = _dominant(samples, REAL, population=population)
    if at_stored is None or at_real is None:
        return ""
    top, share, cut = at_stored
    real_top, real_share, real_cut = at_real
    if top == real_top:
        return (
            f"On **{population}** it is `{top}` at both cuts "
            f"({share:.0%} at {cut:g}, {real_share:.0%} at {real_cut:g})."
        )
    return (
        f"On **{population}** it is `{top}` at {cut:g} ({share:.0%}) and `{real_top}` at "
        f"{real_cut:g} ({real_share:.0%}) - a different class from the same weights on the "
        f"same blocks, decided by where the mask is cut."
    )


def _collapse_sentence(samples: Sequence[Sample]) -> str:
    """What the type head does, at both cuts and in each population separately.

    GE-0033 measured the pick-level collapse at the real-domain threshold and
    this run describes masks at the checkpoint's own. Those differ by a factor
    of sixteen in density, so reporting one as "the same collapse" the other
    found would join two different measurements - and pooling the populations
    would join two more.
    """
    at_stored = _dominant(samples, STORED)
    if at_stored is None:
        return "No checkpoint was given, so there is no response to read."
    silent = _never_predicted(samples)
    never = f" {_silence_sentence(samples)}" if silent else ""
    flips = [
        line
        for line in (_flip(samples, population) for population in ("real-fine-tune", "real-test"))
        if line
    ]
    if not flips:
        return f"The type head collapses onto `{at_stored[0]}`.{never}"
    unstable = any("decided by where the mask is cut" in line for line in flips)
    if not unstable:
        return (
            "**The type head collapses, and the class survives the cut.** "
            + " ".join(flips)
            + never
        )
    return (
        "**The type head collapses, and which class it lands on is not stable even within one "
        "checkpoint.** "
        + " ".join(flips)
        + " GE-0033 reported the class as a property of the checkpoint, because the GE-0019 "
        "ensemble lands elsewhere; this says it is not reliably that either, since one "
        "checkpoint gives two answers on the same blocks. The two populations do not agree "
        "about it, which is a further reason to treat the class as an artefact of the "
        "operating point rather than a finding about rock. What follows for GE-0034 is "
        "concrete: a type accuracy quoted on real data is reporting the cut and the blocks "
        "as much as the model, and belongs with the threshold it was read at printed beside "
        "it." + _outlier_warning(samples) + never
    )


def _outlier_warning(samples: Sequence[Sample]) -> str:
    """Flag it when the population that flips is the one being fitted on.

    `configs/splits.yaml` reserves the fine-tune block for adaptation, so it is
    where GE-0033 chose the real threshold and where GE-0036 and GE-0020 will
    fit. If its class behaviour is the one that differs from the rest of the
    well, every value fitted there inherits that.
    """
    flipped = [
        population
        for population in ("real-fine-tune", "real-test")
        if "decided by where the mask is cut" in _flip(samples, population)
    ]
    if flipped != ["real-fine-tune"]:
        return ""
    return (
        " And the population that flips is the **fine-tune block** - the 100 m interval "
        "`configs/splits.yaml` reserves for adaptation, where GE-0033 chose the real-domain "
        "threshold and where GE-0036 and GE-0020 will fit. So on the class question it is the "
        "outlier of the two intervals measured, and anything fitted there inherits that."
    )


GRANITE_WELLS: Final = (WELL_16A, WELL_16B)
"""The wells whose published labels describe the rock measured here.

58-32's run 3 is measured too, but its dip log also covers the sediment cover
far above that image, and that is where its 71 bed boundaries are (680-939 m
against run 3's 2252-2294 m; `docs/pick-conventions.md`). Counting its whole
log would say this granite has bedding because a different interval of the
same hole does.
"""


def published_classes() -> set[str]:
    """The classes the granite wells' pick logs contain, from `LABEL_MAP`.

    Derived rather than stated. Whether the network *should* predict a class on
    real rock depends on whether the rock has any, and that is a property of
    the committed label mapping - not something a write-up should assert and
    then go stale about.
    """
    labels = set().union(*(WELL_LABELS[well] for well in GRANITE_WELLS))
    return {str(LABEL_MAP[label]) for label in labels if LABEL_MAP[label] is not None}


def _never_predicted(samples: Sequence[Sample]) -> list[str]:
    """Classes taking under one per cent of what is marked, at every cut."""
    silent: list[str] = []
    for name in sorted(CLASS_INDEX):
        shares = [
            response.class_shares[name]
            for sample in real_only(samples)
            for response in sample.responses.values()
        ]
        if shares and float(np.mean(shares)) < 0.01:  # noqa: PLR2004
            silent.append(name)
    return silent


def _silent_in(samples: Sequence[Sample], population: str) -> set[str]:
    """Classes taking under one per cent of what is marked in one population."""
    silent: set[str] = set()
    for name in sorted(CLASS_INDEX):
        shares = [
            response.class_shares[name]
            for sample in samples
            if sample.population == population
            for response in sample.responses.values()
        ]
        if shares and float(np.mean(shares)) < 0.01:  # noqa: PLR2004
            silent.add(name)
    return silent


def _silence_sentence(samples: Sequence[Sample], *, synth: SynthConfig | None = None) -> str:
    """What the classes the network declines to predict actually mean.

    Four different things, and only the data can say which. A class the real
    rock does not have is one the head is *right* to refuse - `LABEL_MAP` maps
    no label either granite well publishes to `bed_boundary`, because this is
    granite. But refusing it everywhere, synthetic included, is not the same
    achievement: then the head is not recognising the domain, it simply never
    predicts that class, and being right on granite is a coincidence that would
    not survive a sedimentary well.

    And since GE-0036 there is a fourth case that reads like the others and is
    not a finding at all: a class the generator **does not draw**. No network
    predicts a class absent from its training data, so silence there says
    nothing about the head. That case is checked before the synthetic one,
    because a class with no class weight is also trivially silent on synthetic
    and would otherwise be reported as the generator failing to teach what it
    was never asked to.

    The synthetic row is what separates the rest, which is why the network is
    run over generated strips too.
    """
    silent = _never_predicted(samples)
    if not silent:
        return ""
    published = published_classes()
    on_synthetic = _silent_in(samples, "synthetic")
    # Taken as an argument so the branches below can be exercised against a
    # generator other than the committed one. Since GE-0036 dropped
    # `bed_boundary`, every class this generator draws is also a published
    # label, so two of the four cases are unreachable from the committed file
    # alone - and an unreachable branch that nothing can test is one that
    # quietly rots.
    drawing = synth if synth is not None else SynthConfig.from_yaml()
    weights = {str(name): float(weight) for name, weight in drawing.features.class_weights.items()}
    parts = []
    for name in silent:
        drawn = float(weights.get(name, 0.0))
        if name in published:
            parts.append(
                f"`{name}` is never predicted on real rock and the published logs **do** "
                f"contain such picks, so that one is a failure."
            )
        elif drawn <= 0.0:
            parts.append(
                f"`{name}` is never predicted on real rock, and the generator does not draw "
                f"it at all - `features.class_weights` gives it no weight since GE-0036. So "
                f"there is nothing here about the head: a class absent from training is one no "
                f"network could predict, and `libs/contract` keeps it only so the schema still "
                f"describes a sedimentary well."
            )
        elif name in on_synthetic:
            parts.append(
                f"`{name}` is never predicted on real rock - and it is never predicted on "
                f"**synthetic** either, where the generator draws it at a class weight of "
                f"{drawn:g}. So this is not the head recognising granite. `LABEL_MAP` maps no "
                f"published label to `{name}` for either granite well, so refusing it happens "
                f"to be correct here, but the head refuses it everywhere: it would be equally "
                f"silent on a sedimentary well where bedding is most of the log. A right answer "
                f"for no reason, and a thing the generator is failing to teach."
            )
        else:
            parts.append(
                f"`{name}` is never predicted on real rock, and the published logs contain no "
                f"such picks either - this is granite - while the head **does** predict it on "
                f"synthetic. That is the head responding to the domain, and the one thing it "
                f"gets right on real rock for a reason."
            )
    return " ".join(parts)


def _coverage_clause(samples: Sequence[Sample]) -> str:
    """Pad coverage, per real well, against the generator's.

    Written from the data rather than quoted, because the two real wells do not
    agree: 16A's processed deliverable is a through-bit tool at about 51% and
    58-32's run 3 is wireline FMI-HD at about 66%. A sentence naming one of
    them as "the real deliverable" reads as a fact about real FMI and is a fact
    about one tool.
    """
    synthetic = [sample for sample in samples if sample.population == "synthetic"]
    by_well = {
        population: [
            sample.stats.live_fraction for sample in samples if sample.population == population
        ]
        for population in REAL_POPULATIONS
    }
    parts = [
        f"{np.nanmean(values):.0%} on {population.removeprefix('real-')}"
        for population, values in by_well.items()
        if values
    ]
    if not parts or not synthetic:
        return "it is matched by construction"
    generated = np.nanmean([sample.stats.live_fraction for sample in synthetic])
    return f"{', '.join(parts)}, against the generator's {generated:.0%}"


def _control_link_sentence(linked: Mapping[str, float], strongest: tuple[str, float] | None) -> str:
    """What the control's own correlation says about the correlation itself.

    The control is in this table to certify the method, not to be fitted. Two
    readings, and which one holds is a property of the run:

    * The control correlates **weakly**. Then the per-block relationships are
      not just block identity in disguise, and a null result is a null about
      texture. That is what GE-0035 found over one well, at -0.07.
    * The control correlates **more strongly than any target**. Then the thing
      the firing rate tracks best is pad geometry, which over two wells of
      different pad coverage is mostly a label saying which well a block came
      from. The null survives - no texture statistic predicts the firing rate -
      but it stops being clean evidence about texture, because the method is
      demonstrably picking up something that is not texture at all.
    """
    control = max(
        ((name, value) for name, value in linked.items() if name in CONTROLS),
        key=lambda pair: abs(pair[1]) if math.isfinite(pair[1]) else -1.0,
        default=None,
    )
    if control is None or not math.isfinite(control[1]):
        return ""
    name, value = control
    if strongest is None or abs(value) <= abs(strongest[1]):
        return (
            f"**The control certifies the comparison**: `{name}` correlates with the firing "
            f"rate at {value:+.2f}, below every target. A statistic that is pad geometry "
            "rather than rock does not predict what the network does, so the weak links "
            "above are a statement about texture and not about which block is which."
        )
    return (
        f"**But the control outranks every target here, at {value:+.2f}, and that weakens the "
        f"null rather than the targets.** `{name}` is pad coverage: it is in this table to "
        "prove the method works, never to be tuned. Across two wells logged with different "
        "tools - 16A's through-bit imager and 58-32's wireline FMI-HD - it also doubles as a "
        "label for which well a block came from, so the firing rate tracking it says the "
        "per-block correlation is picking up something that is not texture. The conclusion "
        "above survives, because no texture statistic predicts the firing rate either way; "
        "what does not survive is reading the ranking below the control as meaningful. "
        "Measuring the correlation within each well separately is what would separate the "
        "two, and it is not done here."
    )


def _link_sentence(strongest: tuple[str, float] | None) -> str:
    if strongest is None or not math.isfinite(strongest[1]):
        return (
            "**No statistic could be correlated with the firing rate**, so this run names "
            "differences without naming a cause. GE-0036 should treat the ranked table as "
            "candidates rather than as instructions."
        )
    name, value = strongest
    weak = abs(value) < 0.4  # noqa: PLR2004
    if weak:
        return (
            f"**The strongest link is {name} at {value:+.2f}, and that is weak.** No statistic "
            "measured here explains how hard the network fires, which is a real outcome and the "
            "one that argues for GE-0020 over GE-0036: if the gap is not in these statistics, "
            "teaching the encoder real texture may beat trying to draw it."
        )
    return (
        f"**{name} predicts the firing rate at {value:+.2f}.** That is the statistic to move "
        "first, and the one whose knob GE-0036 should change before any other."
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--test-blocks", type=int, default=DEFAULT_TEST_BLOCKS)
    parser.add_argument("--synthetic-strips", type=int, default=SYNTHETIC_STRIPS)
    parser.add_argument(
        "--unlabelled-blocks",
        type=int,
        default=None,
        help="cap 58-32's blocks; the default takes all 20 that run 3 holds",
    )
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    loaded = load_image_and_survey()
    if loaded is None:
        return 1
    image, survey = loaded
    config = DomainConfig.from_yaml()
    splits = load_splits()

    checkpoint = None
    cuts: dict[str, float] = {}
    if args.checkpoint.exists():
        checkpoint = load_checkpoint(args.checkpoint)
        cuts = {STORED: checkpoint.threshold}
        # The real-domain threshold GE-0033 fitted, if one is stored. Both cuts
        # come out of one forward pass, and reporting only the checkpoint's own
        # would describe a mask sixteen times denser than the one a real run
        # actually uses.
        real = Thresholds.from_yaml().for_domain("real")
        if real is not None:
            cuts[REAL] = real
        log.info(
            "responses from %s at %s",
            args.checkpoint.name,
            ", ".join(f"{label} {value:g}" for label, value in cuts.items()),
        )
    else:
        log.warning("%s does not exist; measuring the images without the network", args.checkpoint)

    samples: list[Sample] = []
    for population, split, count in (
        ("real-fine-tune", splits.fine_tune, None),
        ("real-test", splits.test_primary, args.test_blocks),
    ):
        blocks = real_blocks(image, split, count=count)
        log.info("measuring %d %s block(s)", len(blocks), population)
        for index, block in enumerate(blocks, start=1):
            strip = block_strip(image, survey, block)
            samples.append(
                Sample(
                    population=population,
                    stats=measure(strip, config),
                    responses=(
                        respond(checkpoint.network, strip, thresholds=cuts)
                        if checkpoint is not None
                        else {}
                    ),
                )
            )
            if index % 20 == 0 or index == len(blocks):
                log.info("  %d/%d", index, len(blocks))

    samples.extend(
        unlabelled_samples(
            config,
            network=checkpoint.network if checkpoint is not None else None,
            thresholds=cuts,
            count=args.unlabelled_blocks,
        )
    )

    log.info("generating %d synthetic strip(s)", args.synthetic_strips)
    samples.extend(
        synthetic_samples(
            config,
            strips=args.synthetic_strips,
            network=checkpoint.network if checkpoint is not None else None,
            thresholds=cuts,
        )
    )

    ranked = targets(samples)
    for difference in ranked:
        log.info(
            "  %-16s real %8.3f  synthetic %8.3f  standardised %+6.2f",
            difference.name,
            difference.real,
            difference.synthetic,
            difference.standardised,
        )
    log.info("wrote %s", figure(samples, ranked))

    if args.no_record:
        log.info("not recorded (--no-record)")
        return 0
    written = record_note(
        RUN_NAME, note(samples, ranked, checkpoint=args.checkpoint if checkpoint else None)
    )
    log.info("recorded in %s", written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
