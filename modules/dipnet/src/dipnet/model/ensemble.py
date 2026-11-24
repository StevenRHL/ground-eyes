"""Several models, and the confidence their disagreement buys (GE-0019).

MVP.md section 6.4: "Confidence comes from ensemble disagreement in fitted
orientation." The idea is that a feature several independently seeded models
read the same way is one the data supports, and a feature they each read
differently is one the model is guessing at - which a single network's softmax
cannot tell you, because a confidently wrong network looks exactly like a
confidently right one.

So each member segments the strip, each member's mask is fitted separately, and
the resulting picks are **grouped by depth** into candidates. A candidate's
confidence then has two parts, and both are forms of disagreement:

* how many members found it at all, and
* how far apart their fitted orientations are.

Multiplying them matters. A pick one member found, very precisely, is not
confident - it is one model's opinion with nothing to disagree with it, and its
orientation spread is zero only because there is a single number in it. Without
the agreement fraction that pick would score 1.0, which is the failure mode
this whole module exists to avoid.

What comes out is a *raw* score, monotone in disagreement and nothing more.
Turning it into a probability is :mod:`dipnet.eval.calibration`'s job, fitted
on the fine-tune block and nowhere else.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from dipnet.geometry import orientation_error_deg, plane_normal
from dipnet.io.picks import Pick

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.io.dlis import FmiImage
    from dipnet.model.unet import DipNet

__all__ = [
    "DEFAULT_SPREAD_SCALE_DEG",
    "Candidate",
    "Ensemble",
    "group_picks",
    "raw_confidence",
]

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

DEFAULT_SPREAD_SCALE_DEG: Final = 20.0
"""Orientation spread at which the disagreement term falls to ``1/e``.

Twenty degrees because that is the loosest band GE-0028 reports a share
within, and because an isotropic null's median error is 60: a spread of 20 is
already most of the way from "the members agree" to "they are unrelated".
It is a scale, not a threshold, and the calibrator is what turns it into a
probability.
"""

_MIN_FOR_SPREAD: Final = 2
"""Members needed before a spread means anything."""


@dataclass(frozen=True, slots=True)
class Candidate:
    """One feature as the ensemble sees it: a consensus pick and its disagreement."""

    pick: Pick
    """The consensus: the member pick closest to the ensemble's mean normal."""

    n_members: int
    """How many members found this feature."""

    n_total: int
    """How many members were asked."""

    spread_deg: float
    """Mean angle between each member's plane normal and the consensus. 0 for a single member."""

    scale_deg: float = DEFAULT_SPREAD_SCALE_DEG
    """Spread at which the disagreement term falls to ``1/e``. Carried so a candidate's
    confidence is reproducible from the candidate alone."""

    def __post_init__(self) -> None:
        if not 1 <= self.n_members <= self.n_total:
            raise ValueError(
                f"{self.n_members} member(s) of {self.n_total} is not a possible agreement"
            )
        if self.spread_deg < 0.0:
            raise ValueError(f"a spread cannot be negative, got {self.spread_deg}")

    @property
    def agreement(self) -> float:
        """Share of members that found this feature, in ``(0, 1]``."""
        return self.n_members / self.n_total

    @property
    def confidence(self) -> float:
        """The raw score, before calibration."""
        return raw_confidence(self.agreement, self.spread_deg, scale_deg=self.scale_deg)

    def as_pick(self) -> Pick:
        """The consensus pick carrying the ensemble's confidence rather than the fitter's."""
        return dataclasses.replace(self.pick, confidence=self.confidence)


def raw_confidence(
    agreement: float,
    spread_deg: float,
    *,
    scale_deg: float = DEFAULT_SPREAD_SCALE_DEG,
) -> float:
    """Agreement times a decaying function of orientation spread.

    One when every member found the feature and read it identically; small when
    few found it, or when those that did point in different directions. Always
    in ``(0, 1]``, which is what the contract's ``confidence`` field needs.
    """
    if not 0.0 < agreement <= 1.0:
        raise ValueError(f"agreement must be in (0, 1], got {agreement}")
    if spread_deg < 0.0 or not math.isfinite(spread_deg):
        raise ValueError(f"spread must be finite and non-negative, got {spread_deg}")
    if scale_deg <= 0.0:
        raise ValueError(f"the spread scale must be positive, got {scale_deg}")
    return float(agreement * math.exp(-spread_deg / scale_deg))


def _consensus(picks: Sequence[Pick]) -> tuple[Pick, float]:
    """The most central pick of a group, and the mean angle to it.

    The consensus is an actual member pick rather than an averaged one. Averaging
    orientations would produce a plane no member proposed, with a depth and a
    class that belong to nobody; picking the most central keeps every reported
    number something a model actually said.
    """
    if len(picks) < _MIN_FOR_SPREAD:
        return picks[0], 0.0
    normals = [plane_normal(pick.as_plane()) for pick in picks]
    # Fold onto a common hemisphere before averaging: a plane's normal is a
    # direction without a sign, so two identical planes can average to nothing.
    reference = normals[0]
    folded = [normal if float(np.dot(normal, reference)) >= 0.0 else -normal for normal in normals]
    mean = np.mean(folded, axis=0)
    norm = float(np.linalg.norm(mean))
    if norm == 0.0:  # pragma: no cover - only if the members are exactly opposed
        return picks[0], 90.0
    mean = mean / norm
    offsets = [
        math.degrees(math.acos(min(1.0, abs(float(np.dot(normal, mean)))))) for normal in folded
    ]
    centre = int(np.argmin(offsets))
    spread = float(
        np.mean(
            [orientation_error_deg(picks[centre].as_plane(), pick.as_plane()) for pick in picks]
        )
    )
    return picks[centre], spread


def group_picks(
    per_member: Sequence[Sequence[Pick]],
    *,
    tolerance_m: float,
    scale_deg: float = DEFAULT_SPREAD_SCALE_DEG,
) -> list[Candidate]:
    """Group each member's picks into candidates by depth.

    Picks within ``tolerance_m`` of a growing group's first member join it. The
    tolerance is the evaluation's depth tolerance, so "the members found the
    same feature" means the same thing here as "the prediction matched the
    expert pick" does in `dipnet.eval` - otherwise the ensemble would be
    agreeing on a different question from the one it is scored on.

    One pick per member per group: a member that fitted two sinusoids half a
    centimetre apart contributes its nearest, not both, so agreement can never
    exceed the number of members.
    """
    if tolerance_m <= 0.0:
        raise ValueError(f"tolerance must be positive, got {tolerance_m}")
    total = len(per_member)
    if total == 0:
        raise ValueError("an ensemble needs at least one member")

    flat = sorted(
        ((index, pick) for index, picks in enumerate(per_member) for pick in picks),
        key=lambda pair: pair[1].md_m,
    )
    candidates: list[Candidate] = []
    group: list[tuple[int, Pick]] = []

    def close() -> None:
        if not group:
            return
        best: dict[int, Pick] = {}
        centre = float(np.median([pick.md_m for _, pick in group]))
        for member, pick in group:
            held = best.get(member)
            if held is None or abs(pick.md_m - centre) < abs(held.md_m - centre):
                best[member] = pick
        chosen = list(best.values())
        consensus, spread = _consensus(chosen)
        candidates.append(
            Candidate(
                pick=consensus,
                n_members=len(chosen),
                n_total=total,
                spread_deg=spread,
                scale_deg=scale_deg,
            )
        )

    for member, pick in flat:
        if group and pick.md_m - group[0][1].md_m > tolerance_m:
            close()
            group = []
        group.append((member, pick))
    close()
    return candidates


@dataclass(frozen=True, slots=True)
class Ensemble:
    """Several trained networks, read together."""

    members: tuple[DipNet, ...]
    seeds: tuple[int, ...]
    thresholds: tuple[float, ...] = ()
    """Each member's own on-feature threshold, swept on held-out strips (GE-0031).

    Per member, not one for the ensemble: the threshold is a property of how
    skewed that member's head came out, and members trained differently come out
    differently - `07-fit-and-accuracy` in `docs/results.md` records 0.93 for
    one checkpoint and 0.94 for another. Reading them all at one number would
    put some members at the wrong operating point and call the difference
    disagreement, which is exactly the signal the confidence is built from.

    Empty when the checkpoints predate the sweep, in which case every member is
    read at a half.
    """

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("an ensemble needs at least one member")
        if len(self.members) != len(self.seeds):
            raise ValueError(
                f"{len(self.members)} member(s) but {len(self.seeds)} seed(s); "
                "every member must say which seed produced it"
            )
        if self.thresholds and len(self.thresholds) != len(self.members):
            raise ValueError(
                f"{len(self.members)} member(s) but {len(self.thresholds)} threshold(s); "
                "a threshold belongs to one member's weights or to none of them"
            )

    @property
    def size(self) -> int:
        return len(self.members)

    @classmethod
    def from_checkpoints(cls, paths: Sequence[Path | str]) -> Ensemble:
        """Load every checkpoint, keeping the seed each one recorded.

        Different seeds are the whole point: members that differ only in
        initialisation and data order are what makes their disagreement
        informative, and an ensemble of the same checkpoint five times would
        report perfect confidence everywhere.
        """
        from dipnet.model.train import load_checkpoint  # noqa: PLC0415

        if not paths:
            raise ValueError("an ensemble needs at least one checkpoint")
        members = []
        seeds = []
        thresholds = []
        for path in paths:
            read = load_checkpoint(Path(path))
            seeds.append(read.seed)
            members.append(read.network)
            thresholds.append(read.threshold)
        if len(set(seeds)) < len(seeds):
            raise ValueError(
                f"the checkpoints were trained from seeds {seeds}, which repeat: members that "
                "saw the same initialisation and the same data cannot disagree informatively"
            )
        log.info(
            "loaded %d ensemble member(s) from seeds %s at thresholds %s",
            len(members),
            seeds,
            [f"{value:.2f}" for value in thresholds],
        )
        return cls(members=tuple(members), seeds=tuple(seeds), thresholds=tuple(thresholds))

    def member_thresholds(self, override: float | None = None) -> tuple[float, ...]:
        """The threshold to read each member at.

        ``override`` forces one value across the ensemble, which is what an
        ablation wants and what a caller comparing against the pre-GE-0031
        numbers needs. Otherwise each member is read at its own swept value, or
        at a half if its checkpoint carries none.
        """
        if override is not None:
            return (override,) * len(self.members)
        if self.thresholds:
            return self.thresholds
        return (0.5,) * len(self.members)

    def candidates(
        self,
        image: FmiImage,
        *,
        well: str,
        tolerance_m: float,
        threshold: float | None = None,
        scale_deg: float = DEFAULT_SPREAD_SCALE_DEG,
    ) -> list[Candidate]:
        """Every member's picks for one strip, grouped into candidates."""
        per_member = [
            self._picks(member, image, well=well, threshold=at)
            for member, at in zip(self.members, self.member_thresholds(threshold), strict=True)
        ]
        return group_picks(per_member, tolerance_m=tolerance_m, scale_deg=scale_deg)

    def _picks(self, member: DipNet, image: FmiImage, *, well: str, threshold: float) -> list[Pick]:
        from dipnet.fit.ransac import FitConfig, fit_mask  # noqa: PLC0415
        from dipnet.model.predict import segment  # noqa: PLC0415

        mask = segment(member, image, threshold=threshold)
        return list(fit_mask(image, mask, FitConfig.from_yaml(), well=well).picks)
