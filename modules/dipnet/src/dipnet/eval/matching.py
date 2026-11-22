"""Pairing predicted picks with expert picks.

Matching is the step that decides what counts as a hit, so it is where a
generous rule would quietly inflate every metric downstream. Two rules keep it
honest:

* **One to one.** A predicted pick can claim at most one expert pick and vice
  versa. Without that, a model could fire ten times near one real fracture and
  score ten true positives.
* **Globally nearest first.** Candidate pairs are considered in order of depth
  error, not in the order the picks arrive, so an easy pairing cannot strand a
  pick whose only partner has already been taken.

Those two rules keep the *counts* honest whatever the tolerance is. What they
cannot keep honest is **attribution**: which expert pick a prediction is paired
to. When several expert picks sit inside the tolerance of one prediction, the
pairing is decided by centimetres of depth, and every orientation and class
figure downstream is then computed against whichever neighbour won. So the
tolerance has to be chosen against the spacing of the picks being matched,
which is what :func:`pick_spacing` measures (GE-0029).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from dipnet.io.picks import Pick

__all__ = ["Match", "MatchResult", "PickSpacing", "match_picks", "pick_spacing"]


@dataclass(frozen=True, slots=True)
class Match:
    """One predicted pick paired with one expert pick."""

    predicted: Pick
    expert: Pick

    @property
    def depth_error_m(self) -> float:
        return abs(self.predicted.md_m - self.expert.md_m)


@dataclass(frozen=True, slots=True)
class MatchResult:
    """The outcome of matching: hits, false positives and misses."""

    matches: tuple[Match, ...]
    unmatched_predicted: tuple[Pick, ...]
    """False positives: predicted picks with no expert pick near them."""

    unmatched_expert: tuple[Pick, ...]
    """Misses: expert picks the prediction did not find."""

    @property
    def n_predicted(self) -> int:
        return len(self.matches) + len(self.unmatched_predicted)

    @property
    def n_expert(self) -> int:
        return len(self.matches) + len(self.unmatched_expert)


@dataclass(frozen=True, slots=True)
class PickSpacing:
    """How far apart consecutive picks sit in measured depth.

    The population a matching tolerance has to be chosen against. A tolerance
    wider than the gaps between the picks being matched is not a loose
    measurement, it is an ambiguous one: a prediction then has several expert
    picks to be paired with and the winner is decided by centimetres.
    """

    gaps_m: tuple[float, ...]
    """Depth gap between each consecutive pair, sorted picks, in metres."""

    @property
    def n_pairs(self) -> int:
        return len(self.gaps_m)

    @property
    def median_m(self) -> float:
        """``NaN`` with fewer than two picks: one pick has no spacing."""
        return float(np.median(self.gaps_m)) if self.gaps_m else math.nan

    @property
    def smallest_m(self) -> float:
        return min(self.gaps_m) if self.gaps_m else math.nan

    @property
    def largest_m(self) -> float:
        return max(self.gaps_m) if self.gaps_m else math.nan

    def count_below(self, tolerance_m: float) -> int:
        """Consecutive pairs strictly closer together than ``tolerance_m``."""
        return sum(1 for gap in self.gaps_m if gap < tolerance_m)

    def share_below(self, tolerance_m: float) -> float:
        """Share of consecutive pairs closer together than ``tolerance_m``."""
        return self.count_below(tolerance_m) / self.n_pairs if self.gaps_m else math.nan


def pick_spacing(picks: Iterable[Pick]) -> PickSpacing:
    """Depth gaps between consecutive picks, however they arrive ordered.

    Depths are sorted first, because a pick log is published in whatever order
    the interpreter worked in and a gap between two rows of a file is not a
    gap in the well.
    """
    depths = sorted(pick.md_m for pick in picks)
    return PickSpacing(gaps_m=tuple(float(b - a) for a, b in zip(depths, depths[1:], strict=False)))


def _check_one_well(picks: Iterable[Pick]) -> None:
    wells = {pick.well for pick in picks}
    if len(wells) > 1:
        raise ValueError(
            f"all picks must come from the same well before matching, got {sorted(wells)}. "
            "Depths in different wells are unrelated, so matching across them is meaningless."
        )


def match_picks(
    predicted: Sequence[Pick],
    expert: Sequence[Pick],
    *,
    tolerance_m: float,
) -> MatchResult:
    """Pair picks within ``tolerance_m`` of each other in measured depth.

    The tolerance is inclusive. Pairs are taken nearest-first, one to one.
    """
    if tolerance_m <= 0.0:
        raise ValueError(f"tolerance must be positive, got {tolerance_m}")
    _check_one_well([*predicted, *expert])

    candidates = sorted(
        (
            (abs(p.md_m - e.md_m), i, j)
            for i, p in enumerate(predicted)
            for j, e in enumerate(expert)
            if abs(p.md_m - e.md_m) <= tolerance_m
        ),
    )
    taken_predicted: set[int] = set()
    taken_expert: set[int] = set()
    matches: list[Match] = []
    for _error, i, j in candidates:
        if i in taken_predicted or j in taken_expert:
            continue
        taken_predicted.add(i)
        taken_expert.add(j)
        matches.append(Match(predicted=predicted[i], expert=expert[j]))

    return MatchResult(
        matches=tuple(matches),
        unmatched_predicted=tuple(
            pick for i, pick in enumerate(predicted) if i not in taken_predicted
        ),
        unmatched_expert=tuple(pick for j, pick in enumerate(expert) if j not in taken_expert),
    )
