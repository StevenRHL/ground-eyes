"""Which depths a run is allowed to score, from ``configs/splits.yaml`` (GE-0018).

MVP.md section 4 fixes the splits before any training and requires them to be
cut by well and by depth block, never at random, because neighbouring image
rows overlap and a random split leaks the test set into training. Until now
that file was a document: a test asserted its shape, and nothing read it. The
first real evaluation is the first run that has to honour it, so this is the
reader.

The split file was marked DRAFT until Steven approved it on 2026-11-25
(GE-0045); :attr:`Splits.is_draft` still reads the marker out of the file
rather than assuming, because the approval is what lets a *training* run use
these boundaries and a future edit could withdraw it. Reading the file to
decide what to evaluate on was always the other direction and is what it is
for: an evaluation that quietly scored the fine-tune block along with
everything else would be reporting a number from data a later model will have
seen.

One deliberate limitation. A split here is a depth interval, not a sampling
plan: :meth:`Split.blocks` cuts it into fixed-height pieces and will hand back
an evenly spaced subset if asked, but it never picks blocks by what is in them.
Choosing blocks by their pick count, or by how well a predictor did on them,
is how a test set stops being one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import yaml

from dipnet.io.dlis import FmiImage
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root
from dipnet.io.survey import Survey

__all__ = [
    "DEFAULT_SPLITS_PATH",
    "DepthBlock",
    "Split",
    "Splits",
    "block_strip",
    "load_splits",
    "overlap",
    "picks_inside",
]

DEFAULT_SPLITS_PATH: Final = repo_root() / "configs" / "splits.yaml"

_DRAFT_MARKER: Final = "STATUS: DRAFT"
"""The exact marker an unapproved split file carries.

Matched on the status line rather than on the bare word, so that prose
mentioning a draft elsewhere in the file cannot silently withdraw the
approval the line records.
"""

_CALIPER_SAMPLES: Final = 9
"""Depths sampled across a block when taking its median hole diameter."""


@dataclass(frozen=True, slots=True)
class DepthBlock:
    """A half-open depth interval ``[start, stop)`` in metres MD."""

    md_start_m: float
    md_stop_m: float

    def __post_init__(self) -> None:
        if not self.md_stop_m > self.md_start_m:
            raise ValueError(
                f"a block must have positive height, got {self.md_start_m} to {self.md_stop_m}"
            )

    @property
    def height_m(self) -> float:
        return self.md_stop_m - self.md_start_m

    @property
    def centre_m(self) -> float:
        return 0.5 * (self.md_start_m + self.md_stop_m)

    def holds(self, md_m: float) -> bool:
        return self.md_start_m <= md_m < self.md_stop_m


@dataclass(frozen=True, slots=True)
class Split:
    """One named split: a well, and the depths of it that belong to the split."""

    name: str
    well: str
    exclude_md_range_m: tuple[float, float] | None = None
    """A depth range withheld from this split, or ``None`` if it takes the whole well."""

    include_md_range_m: tuple[float, float] | None = None
    """The only depth range in this split, or ``None`` if it is defined by exclusion."""

    def holds(self, md_m: float) -> bool:
        """Whether one depth belongs to this split."""
        if self.include_md_range_m is not None:
            low, high = self.include_md_range_m
            return low <= md_m < high
        if self.exclude_md_range_m is not None:
            low, high = self.exclude_md_range_m
            return not low <= md_m < high
        return True

    def picks(self, picks: Iterable[Pick]) -> list[Pick]:
        """The picks of this split's well that fall inside it."""
        return [pick for pick in picks if pick.well == self.well and self.holds(pick.md_m)]

    def logged_md_range_m(self, picks: Iterable[Pick]) -> tuple[float, float]:
        """The shallowest and deepest depth the expert log covers in this split.

        A split is a rule about depths, not a statement that anyone picked
        them. The 16A image runs from 601 m and the published pick log starts
        at 1681 m, so more than a kilometre of it sits inside the test split
        with no expert coverage at all. Scoring there is not a hard test, it is
        a meaningless one: nothing can be matched, so every prediction is a
        false positive by construction and precision measures how much
        unlogged hole the run happened to visit.

        Callers intersect this with the image's own range before cutting
        blocks.
        """
        depths = [pick.md_m for pick in self.picks(picks)]
        if not depths:
            raise ValueError(f"the {self.name} split of {self.well} holds no picks at all")
        return min(depths), max(depths)

    def blocks(
        self,
        md_range_m: tuple[float, float],
        height_m: float,
        *,
        count: int | None = None,
    ) -> tuple[DepthBlock, ...]:
        """Cut the split's share of ``md_range_m`` into blocks of ``height_m``.

        A block is kept only if it lies entirely inside the split, so no
        scored block straddles the fine-tune boundary and no pick is counted
        on the strength of data the split withholds.

        ``count`` takes an evenly spaced subset - every ``n``th block across
        the whole interval, not the first ``count`` of them - so a shortened
        run still samples the well end to end rather than its shallowest part.
        The subset is deterministic: the same arguments always give the same
        blocks.
        """
        if height_m <= 0.0:
            raise ValueError(f"block height must be positive, got {height_m}")
        low, high = md_range_m
        if not high > low:
            raise ValueError(f"depth range is reversed or empty: {md_range_m}")
        edges = np.arange(low, high - height_m + 1e-9, height_m)
        blocks = [
            DepthBlock(float(start), float(start + height_m))
            for start in edges
            if self.holds(float(start)) and self.holds(float(start + height_m) - 1e-9)
        ]
        if count is None or count >= len(blocks) or not blocks:
            return tuple(blocks)
        if count < 1:
            raise ValueError(f"asked for {count} block(s)")
        chosen = np.linspace(0, len(blocks) - 1, count).round().astype(int)
        return tuple(blocks[index] for index in dict.fromkeys(chosen.tolist()))


@dataclass(frozen=True, slots=True)
class Splits:
    """The whole split file."""

    test_primary: Split
    test_cross_well: Split
    fine_tune: Split
    is_draft: bool

    unlabelled_wells: tuple[str, ...] = ()
    """Wells whose pixels may be used without labels, from ``train``.

    Read so that "this well is legitimate unlabelled data" can be asserted
    against the frozen split file rather than written as a constant somewhere
    else and trusted (GE-0048). It says nothing about *labels*: 16A appears
    here and is also the primary test well, so a caller that wants depth as
    well as pixels still has to go through :attr:`test_primary` and
    :attr:`fine_tune`.
    """

    def is_unlabelled(self, well: str) -> bool:
        """Whether this well's pixels may be read without labels."""
        return well in self.unlabelled_wells

    def named(self, name: str) -> Split:
        by_name = {
            "test": self.test_primary,
            "cross_well": self.test_cross_well,
            "fine_tune": self.fine_tune,
        }
        if name not in by_name:
            raise KeyError(f"no split called {name!r}; have {', '.join(sorted(by_name))}")
        return by_name[name]


def _range(raw: object) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or len(raw) != 2:  # noqa: PLR2004 - a range is two numbers
        raise ValueError(f"a depth range must be two numbers, got {raw!r}")
    return float(raw[0]), float(raw[1])


def load_splits(path: Path | str = DEFAULT_SPLITS_PATH) -> Splits:
    """Read the split definitions. Raises if the file is not the shape expected."""
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    try:
        test = raw["test"]
        fine_tune = raw["fine_tune"]
        primary, cross = test["primary"], test["cross_well"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} is not a split file: {error}") from error
    return Splits(
        test_primary=Split(
            name="test",
            well=str(primary["well"]),
            exclude_md_range_m=_range(primary.get("exclude_md_range_m")),
        ),
        test_cross_well=Split(
            name="cross_well",
            well=str(cross["well"]),
            exclude_md_range_m=_range(cross.get("exclude_md_range_m")),
        ),
        fine_tune=Split(
            name="fine_tune",
            well=str(fine_tune["well"]),
            include_md_range_m=(
                float(fine_tune["md_start_m"]),
                float(fine_tune["md_stop_m"]),
            ),
        ),
        is_draft=_DRAFT_MARKER in text,
        unlabelled_wells=tuple(
            str(well) for well in (raw.get("train") or {}).get("unlabelled_wells") or ()
        ),
    )


def picks_inside(picks: Iterable[Pick], blocks: Iterable[DepthBlock]) -> list[Pick]:
    """The picks that fall inside one of ``blocks``.

    A split says which depths *may* be scored; the blocks say which were. An
    expert pick in the gap between two scored blocks is not a miss, because
    nothing looked there - counting it as one measures the block spacing.
    """
    kept = tuple(blocks)
    return [pick for pick in picks if any(block.holds(pick.md_m) for block in kept)]


def block_strip(image: FmiImage, survey: Survey, block: DepthBlock) -> FmiImage:
    """One block of the image, carrying the hole diameter measured across it.

    The reader cannot supply a diameter - the processed file has six caliper
    curves and no single number - so it leaves ``hole_diameter_m`` unset, and
    without it neither the baseline nor the fitter can turn a sinusoid's
    amplitude into a dip. This is the step that stops
    `experiments/01_hough_baseline.py` running on real data at all. The survey
    has the calipers; a block is short enough that their median across it is
    the hole, not an average of two different holes.
    """
    strip = image.crop(block.md_start_m, block.md_stop_m)
    depths = np.linspace(block.md_start_m, block.md_stop_m, _CALIPER_SAMPLES)
    diameter = float(np.median([survey.at(depth).hole_diameter_m for depth in depths]))
    return dataclasses.replace(strip, hole_diameter_m=diameter)


def overlap(first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]:
    """The depths both ranges cover.

    Used to intersect an image's extent with the expert log's: the 16A image
    starts at 601 m and the pick log at 1681 m, so blocks cut from the image
    alone spend a kilometre where nothing can be matched and every prediction
    scores as a false positive by construction.
    """
    low, high = max(first[0], second[0]), min(first[1], second[1])
    if not high > low:
        raise ValueError(f"{first} and {second} do not overlap, so there is nothing to score")
    return low, high
