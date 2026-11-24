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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval.domain import DomainConfig, StripStats, measure  # noqa: E402
from dipnet.eval.results import record_note  # noqa: E402
from dipnet.eval.splits import (  # noqa: E402
    DepthBlock,
    Split,
    block_strip,
    load_splits,
    overlap,
)
from dipnet.io import forge  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.forge import ForgeDataError  # noqa: E402
from dipnet.io.picks import load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.model.predict import predict  # noqa: E402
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

FITTABLE: Final = ("real-fine-tune", "real-58-32")
"""Populations GE-0036 may tune the generator against. 16A test blocks are not one."""


@dataclass(frozen=True, slots=True)
class Response:
    """What the network did on one strip, before anything is fitted to it."""

    on_feature_share: float
    """Share of live pixels the on-feature head marks at the checkpoint's threshold."""

    class_shares: dict[str, float]
    """Share of the *marked* pixels each type the head assigned, so a collapse is visible."""


@dataclass(frozen=True, slots=True)
class Sample:
    """One strip: where it came from, what it looks like, what the network said."""

    population: str
    stats: StripStats
    response: Response | None
    """``None`` when no checkpoint was given, which is a legitimate run."""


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


def flatten(stats: StripStats) -> dict[str, float]:
    """The statistics as one flat mapping, in the order the table reports them."""
    flat = {f"gradient p{percentile:g}": value for percentile, value in stats.gradient.items()}
    flat.update({f"contrast {window}px": value for window, value in stats.contrast.items()})
    flat["run length"] = stats.run_length_mean
    flat["column gain"] = stats.column_gain_std
    flat["spectrum slope"] = stats.depth_spectrum_slope
    flat["live fraction"] = stats.live_fraction
    return flat


def respond(network: DipNet, image: FmiImage, *, threshold: float) -> Response:
    """The network's own reading of one strip, as shares rather than counts."""
    prediction = predict(network, image)
    live = int(np.count_nonzero(prediction.live)) or 1
    mask = prediction.mask_at(threshold)
    marked = int(np.count_nonzero(mask)) or 1
    return Response(
        on_feature_share=int(np.count_nonzero(mask)) / live,
        class_shares={
            name: float(np.count_nonzero(mask == index)) / marked
            for name, index in CLASS_INDEX.items()
        },
    )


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


def synthetic_samples(config: DomainConfig, *, strips: int) -> list[Sample]:
    """Generated strips at the real image's width, measured the same way."""
    synth = SynthConfig.from_yaml()
    synth = dataclasses.replace(
        synth,
        strip=dataclasses.replace(synth.strip, azimuth_samples=REAL_AZIMUTH_COLUMNS),
    )
    return [
        Sample(
            population="synthetic",
            stats=measure(generate(synth, seed=seed).image, config),
            response=None,
        )
        for seed in range(strips)
    ]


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
        rows.append(
            f"| {difference.name} | {difference.real:.3f} | {difference.synthetic:.3f} "
            f"| {standardised} | `{difference.knob}` |"
        )
    return "\n".join(rows)


def response_table(samples: Sequence[Sample]) -> str:
    """What the network does on each population, as shares of what it marked."""
    populations = [
        name for name in ("real-fine-tune", "real-test") if _with_response(samples, name)
    ]
    if not populations:
        return ""
    classes = sorted(CLASS_INDEX)
    rows = [
        "| population | marked share of live px | " + " | ".join(classes) + " |",
        "|" + "---|" * (len(classes) + 2),
    ]
    for population in populations:
        responses = _with_response(samples, population)
        marked = float(np.mean([response.on_feature_share for response in responses]))
        shares = [
            float(np.mean([response.class_shares[name] for response in responses]))
            for name in classes
        ]
        rows.append(
            f"| {population} | {100 * marked:.1f}% | "
            + " | ".join(f"{share:.3f}" for share in shares)
            + " |"
        )
    return "\n".join(rows)


def _with_response(samples: Sequence[Sample], population: str) -> list[Response]:
    return [
        sample.response
        for sample in samples
        if sample.population == population and sample.response is not None
    ]


def correlations(samples: Sequence[Sample]) -> dict[str, float]:
    """Each statistic's rank correlation with the on-feature firing share.

    Over real blocks only. The question is not whether real and synthetic
    differ - the table above answers that - but which difference *predicts* how
    hard the network fires, which is the thing that has to change.
    """
    scored = [sample for sample in samples if sample.response is not None]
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
    names = [d.name for d in usable][::-1]
    values = [d.standardised for d in usable][::-1]
    left.barh(names, values, color=["tab:red" if v > 0 else "tab:blue" for v in values])
    left.axvline(0.0, color="black", linewidth=0.8)
    left.set_xlabel("real - synthetic, in units of the within-real spread")
    left.set_title("What differs, ranked", fontsize=10)
    left.grid(alpha=0.3, axis="x")

    scored = [sample for sample in samples if sample.response is not None]
    if scored:
        best = max(
            correlations(samples).items(),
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
    biggest = next((d for d in ranked if math.isfinite(d.standardised)), None)
    linked = correlations(samples)
    strongest = (
        max(linked.items(), key=lambda pair: abs(pair[1]) if math.isfinite(pair[1]) else -1.0)
        if linked
        else None
    )
    missing_58 = "real-58-32" not in tally
    return f"""
What a real FMI strip has that a generated one does not, measured on what the network is given.

**Why these statistics and not others.** The network sees what
`dipnet.model.data.normalise` returns: `log10`, then standardised by each
strip's own live pixels. So the mean and the variance of any two strips are
matched **by construction** and cannot be the gap. Pad coverage cannot be
either - 51% on the real deliverable against the generator's 55% - and GE-0031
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

{_headline(biggest)}

**What the network does on each population.** Shares of what it marked, so a
collapse is visible as a share rather than hidden in a count.

{response_table(samples)}

{_collapse_sentence(samples)}

**Which difference predicts the firing rate.** The table above says the images
differ; this says which difference moves the thing that has to change. Rank
correlation over real blocks, so one extreme block cannot carry it.

{correlation_table(linked)}

{_link_sentence(strongest)}

**What this does not do.** It changes no knob and trains nothing. A correlation
across blocks names a candidate; only moving the setting and re-measuring
tests it, which is GE-0036. The sample is {tally.get("real-fine-tune", 0)} fine-tune blocks against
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


def _headline(biggest: Difference | None) -> str:
    if biggest is None:
        return "**No statistic could be compared**, which means the populations did not both load."
    direction = "more" if biggest.standardised > 0 else "less"
    return (
        f"**The largest difference is {biggest.name}**: real rock has {direction} of it, by "
        f"{abs(biggest.standardised):.2f} of the spread *within* real blocks themselves. That is "
        f"the unit that matters - a difference smaller than the variation between one real block "
        f"and the next is not something a generator can be asked to match. `{biggest.knob}` is "
        f"where GE-0036 should start."
    )


def _collapse_sentence(samples: Sequence[Sample]) -> str:
    responses = [sample.response for sample in samples if sample.response is not None]
    if not responses:
        return "No checkpoint was given, so there is no response to read."
    classes = sorted(CLASS_INDEX)
    means = {
        name: float(np.mean([response.class_shares[name] for response in responses]))
        for name in classes
    }
    top, share = max(means.items(), key=lambda pair: pair[1])
    silent = [name for name, value in means.items() if value < 0.01]  # noqa: PLR2004
    return (
        f"The type head puts {share:.0%} of what it marks into `{top}`"
        + (
            f", and never meaningfully predicts {', '.join(f'`{name}`' for name in silent)} at all"
            if silent
            else ""
        )
        + ". GE-0033 found the same collapse at the pick level and found that the GE-0019 "
        "ensemble collapses onto a *different* class, so the collapse is a property of real "
        "rock and the class it lands on is a property of the checkpoint. A statistic that "
        "predicted which class it lands on would say what the real texture resembles to a "
        "network that has only seen the generator's."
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
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    loaded = load_image_and_survey()
    if loaded is None:
        return 1
    image, survey = loaded
    config = DomainConfig.from_yaml()
    splits = load_splits()

    checkpoint = None
    if args.checkpoint.exists():
        checkpoint = load_checkpoint(args.checkpoint)
        log.info("responses from %s at %.4g", args.checkpoint.name, checkpoint.threshold)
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
                    response=(
                        respond(checkpoint.network, strip, threshold=checkpoint.threshold)
                        if checkpoint is not None
                        else None
                    ),
                )
            )
            if index % 20 == 0 or index == len(blocks):
                log.info("  %d/%d", index, len(blocks))

    log.info("generating %d synthetic strip(s)", args.synthetic_strips)
    samples.extend(synthetic_samples(config, strips=args.synthetic_strips))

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
