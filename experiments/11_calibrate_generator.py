"""Experiment 11: fit the generator's texture to real FMI (GE-0036, ADR 0003).

GE-0015 chose every number in `configs/synth.yaml` by eye. GE-0035 and GE-0048
measured what that cost, over two real wells, on the tensor the network is
actually handed. This run closes the loop: it moves the texture knobs to the
values those statistics ask for and reports, per statistic, how far each one
still sits from real.

It trains nothing. The expensive half of GE-0036 - a 24,000-step retrain and
the realism ablation - is gated on what this run finds, because a knob search
costs minutes and a retrain costs hours.

**What it may read.** The fittable populations only: 16A's reserved 1800-1900 m
fine-tune block and the whole of well 58-32. The 16A test blocks are never
loaded here at all, which is a stronger guarantee than filtering them later -
see :mod:`dipnet.eval.populations`.

    uv run python -m dipnet.io.download --dataset forge-58-32-fmi
    uv run python -m dipnet.io.unlabelled
    uv run python experiments/11_calibrate_generator.py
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

from dipnet.eval.domain import DomainConfig, StripStats, measure
from dipnet.eval.populations import (
    FINE_TUNE,
    UNLABELLED_58_32,
    RealBlock,
    fittable_blocks,
)
from dipnet.eval.results import record_note
from dipnet.io import forge
from dipnet.io.dlis import ABSENT_VALUES, ReadOptions, read_fmi
from dipnet.io.forge import ForgeDataError
from dipnet.io.survey import read_survey
from dipnet.synth import SynthConfig
from dipnet.synth.fit import FitConfig, FitResult, Residual, Targets, fit, targets_from

log = logging.getLogger("experiment-11")

RUN_NAME: Final = "11-generator-fit"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
REAL_AZIMUTH_COLUMNS: Final = 360
"""Generated strips are measured at the real image's width, as in experiment 9."""


def load_16a() -> tuple[object, object] | None:
    try:
        path = forge.require_processed_image()
    except ForgeDataError as error:
        log.warning("%s; cannot run", error)
        return None
    log.info("reading %s", Path(str(path)).name)
    image = read_fmi(path, ReadOptions(image_channel=IMAGE_CHANNEL, no_data=ABSENT_VALUES))
    return image, read_survey(path)


def at_real_width(synth: SynthConfig) -> SynthConfig:
    """The committed generator, widened to the real image's column count.

    The committed file draws 180 columns and the real deliverable is 360. The
    mismatch is small for accuracy - GE-0031 measured +0.005 pixel F1 - but it
    is not small for a *texture statistic* measured per pixel across azimuth,
    so the fit compares like with like.
    """
    return dataclasses.replace(
        synth, strip=dataclasses.replace(synth.strip, azimuth_samples=REAL_AZIMUTH_COLUMNS)
    )


@dataclass(frozen=True, slots=True)
class Measured:
    """One real block's statistics, with enough to split it by depth later."""

    population: str
    md_start_m: float
    stats: StripStats

    @property
    def row(self) -> tuple[str, StripStats]:
        """As :func:`dipnet.synth.fit.targets_from` takes it."""
        return self.population, self.stats


def measured(blocks: Sequence[RealBlock], domain: DomainConfig) -> list[Measured]:
    """Every block measured once.

    Once, not once per fit. The split-half check needs the same strips in two
    more groupings, and a 2 m block of 360-column FMI is not free to
    re-measure - doing it per fit tripled the run for no new information.
    """
    return [
        Measured(block.population, block.block.md_start_m, measure(block.strip, domain))
        for block in blocks
    ]


def halves(rows: Sequence[Measured]) -> tuple[list[Measured], list[Measured]]:
    """The shallow and deep halves of each population, by depth.

    Split within a population rather than across the pooled list: pooling
    first would put all of 58-32 in one half, so the "stability" measured
    would be the difference between two wells rather than between two depths
    of the same rock (ADR 0003 decision 4).
    """
    shallow: list[Measured] = []
    deep: list[Measured] = []
    for population in sorted({row.population for row in rows}):
        ordered = sorted(
            (row for row in rows if row.population == population),
            key=lambda row: row.md_start_m,
        )
        middle = len(ordered) // 2
        shallow.extend(ordered[:middle])
        deep.extend(ordered[middle:])
    return shallow, deep


def residual_table(residuals: Sequence[Residual]) -> str:
    rows = [
        "| statistic | real | synthetic, fitted | "
        "real - synthetic, in real's own spread | matched |",
        "|---|---|---|---|---|",
    ]
    for residual in residuals:
        standardised = (
            f"**{residual.standardised:+.2f}**" if math.isfinite(residual.standardised) else "n/a"
        )
        rows.append(
            f"| {residual.name} | {residual.real:.3f} | {residual.synthetic:.3f} | "
            f"{standardised} | {'yes' if residual.matched else '**no**'} |"
        )
    return "\n".join(rows)


def knob_table(result: FitResult) -> str:
    rows = ["| knob | committed | fitted | change |", "|---|---|---|---|"]
    for path, value in sorted(result.knobs.items()):
        before = result.started_from[path]
        factor = value / before if before else math.inf
        moved = "unchanged" if value == before else f"x{factor:.2f}"
        rows.append(f"| `{path}` | {before:g} | **{value:g}** | {moved} |")
    return "\n".join(rows)


def stability_table(shallow: FitResult, deep: FitResult, paths: Sequence[str]) -> str:
    """Each knob fitted on one half and checked on the other, both directions."""
    rows = ["| knob | fitted on shallow | fitted on deep | agree within |", "|---|---|---|---|"]
    for path in paths:
        a, b = shallow.knobs[path], deep.knobs[path]
        scale = max(abs(a), abs(b)) or 1.0
        rows.append(f"| `{path}` | {a:g} | {b:g} | {abs(a - b) / scale:.0%} |")
    return "\n".join(rows)


def note(
    result: FitResult,
    targets: Targets,
    config: FitConfig,
    *,
    shallow: FitResult,
    deep: FitResult,
) -> str:
    unmatched = result.unmatched
    verdict = (
        "**Every fitted statistic lands inside tolerance.**"
        if not unmatched
        else f"**{len(unmatched)} of {len(result.residuals)} statistics will not come inside "
        f"tolerance**, worst first: "
        + ", ".join(f"`{r.name}` at {r.standardised:+.2f}" for r in unmatched)
        + "."
    )
    return f"""
The generator's texture knobs moved to the values GE-0048's statistics ask for.
Fitted against {targets.blocks} block(s) of {" and ".join(targets.populations)} -
never a 16A test depth, which this run does not load at all
(:mod:`dipnet.eval.populations`). Objective is the sum of squared standardised
differences over the {len(config.statistics)} statistics in
`configs/synthfit.yaml`, and a statistic counts as matched inside
{config.tolerance_spreads:g} of the spread within real blocks themselves.

Total cost **{result.cost_before:.2f} to {result.cost_after:.2f}** over
{result.evaluations} evaluations.

{knob_table(result)}

{residual_table(result.residuals)}

{verdict}

**Split-half stability** (ADR 0003 decision 4). Each half is the shallow or
deep half of *each* population, not of the pooled list: pooling would put all
of 58-32 on one side, so what came back would be the difference between two
wells rather than between two depths of the same rock.

{stability_table(shallow, deep, sorted(result.knobs))}

**Knobs deliberately not fitted**, so a reader can tell a decision from an
oversight (ADR 0003 decisions 1 and 2):

{chr(10).join(f"- `{path}`: {reason}" for path, reason in sorted(config.held_fixed.items()))}

**What this does not do.** It trains nothing, so nothing here says the fitted
generator produces a better model - only that it produces more realistic
texture by the statistics that were measured. ADR 0003 decision 6 voids every
synthetic row until the baseline is re-run on the new generator.
""".strip()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--blocks", type=int, default=None, help="cap blocks per population")
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)

    loaded = load_16a()
    if loaded is None:
        return 1
    image, survey = loaded
    domain = DomainConfig.from_yaml()
    config = FitConfig.from_yaml(args.config) if args.config is not None else FitConfig.from_yaml()
    synth = at_real_width(SynthConfig.from_yaml())

    blocks = list(fittable_blocks(image, survey, count=args.blocks))  # type: ignore[arg-type]
    tally = {
        name: sum(1 for b in blocks if b.population == name)
        for name in (FINE_TUNE, UNLABELLED_58_32)
    }
    log.info("fitting against %s", ", ".join(f"{n} {k}" for k, n in tally.items()))
    if not tally[UNLABELLED_58_32]:
        log.warning("58-32 contributed no blocks; the fit sees one well only")

    rows = measured(blocks, domain)
    targets = targets_from((row.row for row in rows), statistics=config.statistics)
    log.info("searching %d knob(s) over %d pass(es)", len(config.knobs), config.passes)
    result = fit(synth, targets, config=config, domain=domain)

    log.info("split-half stability")
    shallow_rows, deep_rows = halves(rows)
    shallow, deep = (
        fit(
            synth,
            targets_from((row.row for row in half), statistics=config.statistics),
            config=config,
            domain=domain,
        )
        for half in (shallow_rows, deep_rows)
    )

    for residual in result.residuals:
        log.info(
            "  %-16s real %8.3f  fitted %8.3f  standardised %+6.2f  %s",
            residual.name,
            residual.real,
            residual.synthetic,
            residual.standardised,
            "ok" if residual.matched else "OUTSIDE",
        )
    log.info("cost %.2f -> %.2f", result.cost_before, result.cost_after)
    for line in result.config_lines:
        log.info("  %s", line)

    if not args.no_record:
        path = record_note(RUN_NAME, note(result, targets, config, shallow=shallow, deep=deep))
        log.info("recorded in %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
