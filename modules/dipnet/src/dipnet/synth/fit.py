"""Fitting the generator's texture to real FMI (GE-0036, ADR 0003).

`configs/synth.yaml` **is** the training set: `configs/train.yaml` says a run
is reproducible from that file plus a seed "and nothing else: the generator is
the data set". Every number in it was therefore a decision about what the
network would be trained on, and in GE-0015 every one was chosen by eye.

GE-0035 and GE-0048 measured what that cost, over two real wells, on the
tensor :func:`dipnet.model.data.normalise` hands the network. This module is
the other half: it moves the texture knobs to the values those statistics ask
for, and reports how far each one still sits from real afterwards.

**What it may read.** The fittable real populations only - 16A's reserved
1800-1900 m fine-tune block, and the whole of well 58-32, which is not a test
well. Never a 16A test depth and never 16B. :func:`targets_from` refuses
anything else, and a test asserts it, because ADR 0003 decision 3 is explicit
that a generator fitted on the test well is a test-trained model whose leakage
hides in a YAML file rather than in a training command.

**What it may move.** Texture, noise and artefact strengths (decision 1).
Never the sinusoid equation, the dip and azimuth conventions, the sample
spacing or the hole diameter (decision 2). The knobs are named in
`configs/synthfit.yaml` with the ones deliberately held fixed beside them.

**What the objective is.** The sum of squared standardised differences - real
minus synthetic, in units of the spread *within* real blocks - over the
statistics that file lists. The spread is the unit because a difference
smaller than the variation between one real block and the next is not
something a generator can be asked to match, and over two wells logged with
different tools that variation is most of what the spread is.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml

from dipnet.eval.domain import DomainConfig, StripStats, flatten, measure
from dipnet.io.registry import repo_root
from dipnet.synth.config import SynthConfig
from dipnet.synth.generator import generate

__all__ = [
    "DEFAULT_FIT_CONFIG_PATH",
    "FITTABLE_POPULATIONS",
    "FitConfig",
    "FitResult",
    "Residual",
    "Targets",
    "apply_knobs",
    "cost",
    "fit",
    "knob_value",
    "synthetic_statistics",
    "targets_from",
]

log = logging.getLogger(__name__)

DEFAULT_FIT_CONFIG_PATH: Final = repo_root() / "configs" / "synthfit.yaml"

FITTABLE_POPULATIONS: Final = frozenset({"real-fine-tune", "real-58-32"})
"""Populations a target may be computed from (ADR 0003 decision 3).

`real-test` is deliberately absent, and its absence is the whole of the
leakage guard: those blocks are measured and described by
`experiments/09_domain_gap.py` and may never reach a fitted value.
"""


@dataclass(frozen=True, slots=True)
class FitConfig:
    """The search procedure, from `configs/synthfit.yaml`."""

    knobs: Mapping[str, tuple[float, ...]]
    statistics: tuple[str, ...]
    strips: int
    seed: int
    passes: int
    tolerance_spreads: float
    held_fixed: Mapping[str, str] = field(default_factory=dict)
    baseline: Mapping[str, float] = field(default_factory=dict)
    """The by-eye values the fit is reported against, from the config file.

    Not read from `configs/synth.yaml`, because the fitted values are written
    into that file: once the fit has run, a re-run would report its own
    previous answer as "before" and the correction would disappear from the
    row. Stating the baseline keeps the recorded comparison stable across
    re-runs, which ADR 0003 decision 6 guarantees there will be.
    """

    def __post_init__(self) -> None:
        if not self.knobs:
            raise ValueError("no knobs to fit")
        if not self.statistics:
            raise ValueError("no statistics to fit against")
        if self.strips < 2:  # noqa: PLR2004
            raise ValueError(f"need at least two strips to average, got {self.strips}")
        if self.passes < 1:
            raise ValueError(f"need at least one pass, got {self.passes}")
        if self.tolerance_spreads <= 0.0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance_spreads}")
        for name, grid in self.knobs.items():
            if not grid:
                raise ValueError(f"{name} has an empty grid")

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_FIT_CONFIG_PATH) -> FitConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or "knobs" not in raw:
            raise ValueError(f"{path}: needs a top-level 'knobs' section")
        return cls(
            knobs={
                str(name): tuple(float(value) for value in grid)
                for name, grid in raw["knobs"].items()
            },
            statistics=tuple(str(name) for name in raw["statistics"]),
            strips=int(raw["strips"]),
            seed=int(raw["seed"]),
            passes=int(raw["passes"]),
            tolerance_spreads=float(raw["tolerance_spreads"]),
            held_fixed={str(k): str(v) for k, v in (raw.get("held_fixed") or {}).items()},
            baseline={str(k): float(v) for k, v in (raw.get("baseline") or {}).items()},
        )


@dataclass(frozen=True, slots=True)
class Targets:
    """What real rock measures, and the spread that is the unit of comparison."""

    real: Mapping[str, float]
    spread: Mapping[str, float]
    blocks: int
    populations: tuple[str, ...]

    def standardised(self, synthetic: Mapping[str, float], name: str) -> float:
        """Real minus synthetic for one statistic, in units of the within-real spread.

        ``nan`` when the spread is float noise rather than spread. A statistic
        that is constant across real blocks has a sample deviation of order
        1e-16, and dividing by that produces a number of order 1e15 - finite,
        enormous, and entirely an artefact. GE-0035 shipped that bug and
        caught it in review.
        """
        spread = self.spread.get(name, math.nan)
        real = self.real.get(name, math.nan)
        value = synthetic.get(name, math.nan)
        scale = max(abs(real), abs(value))
        if not math.isfinite(spread) or spread <= scale * 1e-9:
            return math.nan
        return (real - value) / spread


def targets_from(
    samples: Iterable[tuple[str, StripStats]], *, statistics: Sequence[str]
) -> Targets:
    """Real means and spreads, from the fittable populations only.

    ``samples`` is ``(population, stats)`` pairs, which is how
    `experiments/09_domain_gap.py` already carries them. Anything outside
    :data:`FITTABLE_POPULATIONS` is refused rather than filtered: a caller
    handing over test blocks has misunderstood what this function is for, and
    silently dropping them would let that misunderstanding survive.
    """
    rows = list(samples)
    offending = sorted({population for population, _ in rows} - FITTABLE_POPULATIONS)
    if offending:
        raise ValueError(
            f"{', '.join(offending)} may not be fitted against (ADR 0003 decision 3); "
            f"fittable populations are {', '.join(sorted(FITTABLE_POPULATIONS))}"
        )
    if not rows:
        raise ValueError("no real blocks to fit against")
    flat = [flatten(stats) for _, stats in rows]
    real, spread = {}, {}
    for name in statistics:
        values = np.asarray([row.get(name, math.nan) for row in flat], dtype=np.float64)
        real[name] = float(np.nanmean(values))
        spread[name] = float(np.nanstd(values))
    return Targets(
        real=real,
        spread=spread,
        blocks=len(rows),
        populations=tuple(sorted({population for population, _ in rows})),
    )


def knob_value(config: SynthConfig, path: str) -> float:
    """One knob's current value, by dotted path."""
    node: Any = config
    for part in path.split("."):
        node = getattr(node, part)
    return float(node)


def apply_knobs(config: SynthConfig, values: Mapping[str, float]) -> SynthConfig:
    """``config`` with each dotted path set, validation and all.

    Every level is rebuilt with :func:`dataclasses.replace`, so each nested
    config's ``__post_init__`` runs: a grid point that would make a nonsense
    generator raises here rather than quietly producing strips nobody would
    recognise. An ``int`` in the config, such as
    ``strip.depth_samples``, arrives as a float from the grid, so it is cast
    back on the way in.
    """
    updated = config
    for path, value in values.items():
        parts = path.split(".")
        updated = _replace_deep(updated, parts, value)
    return updated


def _replace_deep(node: Any, parts: Sequence[str], value: float) -> Any:  # noqa: ANN401
    head, rest = parts[0], parts[1:]
    if not rest:
        current = getattr(node, head)
        cast = (
            int(round(value))
            if isinstance(current, int) and not isinstance(current, bool)
            else value
        )
        return dataclasses.replace(node, **{head: cast})
    return dataclasses.replace(node, **{head: _replace_deep(getattr(node, head), rest, value)})


def synthetic_statistics(
    synth: SynthConfig, domain: DomainConfig, *, strips: int, seed: int
) -> dict[str, float]:
    """Each statistic's mean over ``strips`` generated strips from fixed seeds.

    The seeds are fixed and the same for every evaluation on purpose: two
    candidate settings are then compared on the same strips, so the sampling
    noise is common to both and cancels in the difference instead of being
    read as a difference.
    """
    rows = [
        flatten(measure(generate(synth, seed=seed + index).image, domain))
        for index in range(strips)
    ]
    return {name: _mean(row) for name, row in _by_statistic(rows).items()}


def _by_statistic(rows: Sequence[Mapping[str, float]]) -> dict[str, list[float]]:
    return {name: [row[name] for row in rows] for name in rows[0]}


def _mean(values: Sequence[float]) -> float:
    """The mean of what was measurable, or ``nan`` if nothing was.

    ``np.nanmean`` of an all-``nan`` slice is ``nan`` with a RuntimeWarning,
    and a statistic can legitimately be unmeasurable: the contrast windows
    need a box that is entirely live, so a 16 px window has nothing to average
    on a strip whose pad gaps are closer together than that. That is a real
    answer rather than a numerical problem, so it is returned rather than
    warned about.
    """
    usable = [value for value in values if math.isfinite(value)]
    return float(np.mean(usable)) if usable else math.nan


def cost(synthetic: Mapping[str, float], targets: Targets, statistics: Sequence[str]) -> float:
    """Sum of squared standardised differences over ``statistics``.

    Squared rather than absolute so the search prefers closing a large gap to
    shaving several small ones, which is what "the generator is several spreads
    away on some statistics" asks for. A statistic whose standardised
    difference is ``nan`` contributes nothing rather than poisoning the total.
    """
    total = 0.0
    for name in statistics:
        value = targets.standardised(synthetic, name)
        if math.isfinite(value):
            total += value * value
    return total


@dataclass(frozen=True, slots=True)
class Residual:
    """One statistic after the fit: where it landed and whether that is close."""

    name: str
    real: float
    synthetic: float
    spread: float
    standardised: float
    tolerance_spreads: float

    @property
    def matched(self) -> bool:
        """Within tolerance of real, in units of the within-real spread."""
        return math.isfinite(self.standardised) and abs(self.standardised) <= self.tolerance_spreads


@dataclass(frozen=True, slots=True)
class FitResult:
    """What the search chose, and how well it did."""

    knobs: Mapping[str, float]
    started_from: Mapping[str, float]
    cost_before: float
    cost_after: float
    residuals: tuple[Residual, ...]
    evaluations: int

    @property
    def matched(self) -> tuple[Residual, ...]:
        return tuple(residual for residual in self.residuals if residual.matched)

    @property
    def unmatched(self) -> tuple[Residual, ...]:
        """Statistics still outside tolerance, worst first.

        The interesting half of the result. A knob search that closes six
        statistics and cannot move the seventh has located a limit of the
        generator's *model* rather than of its settings, and that is a finding
        about what to change next rather than a number to publish quietly.
        """
        return tuple(
            sorted(
                (r for r in self.residuals if not r.matched),
                key=lambda r: abs(r.standardised) if math.isfinite(r.standardised) else -1.0,
                reverse=True,
            )
        )

    @property
    def config_lines(self) -> tuple[str, ...]:
        """The fitted values, as `path: value` for the write-up."""
        return tuple(f"{path}: {value:g}" for path, value in sorted(self.knobs.items()))


def fit(
    synth: SynthConfig,
    targets: Targets,
    *,
    config: FitConfig,
    domain: DomainConfig | None = None,
) -> FitResult:
    """Coordinate descent over the configured grids.

    One knob at a time, best grid point kept, repeated for ``config.passes``.
    Not a gradient method and not a global one: the objective is a handful of
    noisy statistics over four knobs, so a coarse exhaustive sweep per knob is
    both cheaper to reason about and immune to the local minimum a step-size
    schedule would have to be tuned around.
    """
    domain = domain if domain is not None else DomainConfig.from_yaml()
    # The stated baseline where there is one, so "before" is what choosing by
    # eye cost rather than whatever the last fit happened to write.
    started_from = {
        path: config.baseline.get(path, knob_value(synth, path)) for path in config.knobs
    }
    point = dict(started_from)
    evaluations = 0

    def score(candidate: Mapping[str, float]) -> float:
        nonlocal evaluations
        evaluations += 1
        trial = apply_knobs(synth, candidate)
        return cost(
            synthetic_statistics(trial, domain, strips=config.strips, seed=config.seed),
            targets,
            config.statistics,
        )

    cost_before = score(started_from)
    log.info("baseline cost %.3f", cost_before)
    best = cost_before
    for sweep in range(config.passes):
        for path, grid in config.knobs.items():
            scored = []
            for value in grid:
                try:
                    scored.append((score({**point, path: value}), value))
                except ValueError as error:
                    log.debug("%s=%g refused: %s", path, value, error)
            if not scored:
                raise ValueError(f"every grid point for {path} was refused")
            candidate_cost, candidate = min(scored)
            if candidate_cost < best:
                best, point[path] = candidate_cost, candidate
        log.info("pass %d/%d: cost %.3f", sweep + 1, config.passes, best)

    final = synthetic_statistics(
        apply_knobs(synth, point), domain, strips=config.strips, seed=config.seed
    )
    residuals = tuple(
        Residual(
            name=name,
            real=targets.real[name],
            synthetic=final.get(name, math.nan),
            spread=targets.spread[name],
            standardised=targets.standardised(final, name),
            tolerance_spreads=config.tolerance_spreads,
        )
        for name in config.statistics
    )
    return FitResult(
        knobs=point,
        started_from=started_from,
        cost_before=cost_before,
        cost_after=best,
        residuals=residuals,
        evaluations=evaluations,
    )
