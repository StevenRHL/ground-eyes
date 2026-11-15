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
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from dipnet.io.picks import Pick

__all__ = ["Match", "MatchResult", "match_picks"]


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
