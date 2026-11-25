"""The real strip populations, and which of them may be fitted (ADR 0003).

Three experiments now need the same thing - "give me the real blocks, labelled
by which population they came from": `09_domain_gap` describes them,
`11_calibrate_generator` fits against the fittable ones, and GE-0038's gate
sweep will read the fine-tune block the same way.

The cutting lives here rather than in any one of them because it is the step
the leakage rule attaches to. A block comes from a :class:`Split`, the split
comes from the frozen `configs/splits.yaml`, and the population name a block
carries is what :func:`dipnet.synth.fit.targets_from` checks before it will
fit anything. Duplicating that in three scripts would mean three places for it
to drift.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from dipnet.eval.splits import DepthBlock, Split, block_strip, load_splits, overlap
from dipnet.io import unlabelled
from dipnet.io.dlis import FmiImage
from dipnet.io.forge import ForgeDataError
from dipnet.io.picks import load_picks
from dipnet.io.survey import Survey

__all__ = [
    "BLOCK_HEIGHT_M",
    "FINE_TUNE",
    "TEST",
    "UNLABELLED_58_32",
    "RealBlock",
    "fine_tune_blocks",
    "fittable_blocks",
    "real_blocks",
    "unlabelled_58_32_blocks",
]

log = logging.getLogger(__name__)

BLOCK_HEIGHT_M: Final = 2.0
"""Block height the domain statistics are measured over.

Two metres is about 790 rows at the FMI sample rate, so a block is six times
the 128-row tile the network sees and short enough that the hole diameter
across it is one hole rather than an average of two.
"""

FINE_TUNE: Final = "real-fine-tune"
TEST: Final = "real-test"
UNLABELLED_58_32: Final = f"real-{unlabelled.WELL}"


@dataclass(frozen=True, slots=True)
class RealBlock:
    """One real strip, and the population it belongs to."""

    population: str
    block: DepthBlock
    strip: FmiImage


def real_blocks(image: FmiImage, split: Split, *, count: int | None) -> tuple[DepthBlock, ...]:
    """Blocks of one split that the image and the published pick log share.

    Intersected with the pick log on purpose. The 16A image starts at 601 m
    and the expert log at 1681 m, so blocks cut from the image alone spend a
    kilometre where nothing can be matched and every prediction scores as a
    false positive by construction.
    """
    picks = list(load_picks(split.well))
    md_range = overlap(image.md_range_m, split.logged_md_range_m(picks))
    return split.blocks(md_range, BLOCK_HEIGHT_M, count=count)


def fine_tune_blocks(
    image: FmiImage, survey: Survey, *, count: int | None = None
) -> Iterator[RealBlock]:
    """16A's reserved 1800-1900 m adaptation interval, block by block."""
    split = load_splits().fine_tune
    for block in real_blocks(image, split, count=count):
        yield RealBlock(FINE_TUNE, block, block_strip(image, survey, block))


def unlabelled_58_32_blocks(*, count: int | None = None) -> Iterator[RealBlock]:
    """Well 58-32's blocks, or nothing at all if it is not downloaded.

    Silent rather than fatal when the well is absent: that is the state
    GE-0035 ran in, and a caller that cannot proceed without it should say so
    itself rather than have this function decide. No survey is read, because
    nothing unlabelled needs a hole diameter (:mod:`dipnet.io.unlabelled`).
    """
    try:
        image = unlabelled.read_image()
    except ForgeDataError as error:
        log.warning("%s; 58-32 contributes no blocks", error)
        return
    for block, strip in zip(
        unlabelled.blocks(image, BLOCK_HEIGHT_M, count=count),
        unlabelled.strips(image, BLOCK_HEIGHT_M, count=count),
        strict=True,
    ):
        yield RealBlock(UNLABELLED_58_32, block, strip)


def fittable_blocks(
    image: FmiImage, survey: Survey, *, count: int | None = None
) -> Iterator[RealBlock]:
    """Every block a fitted value may be computed from, and no other.

    The fine-tune interval and 58-32 - exactly what ADR 0003 decision 3
    admits. The 16A test blocks are reachable through :func:`real_blocks` with
    the test split, which is how `09_domain_gap` describes them, and they are
    deliberately not reachable from here.
    """
    yield from fine_tune_blocks(image, survey, count=count)
    yield from unlabelled_58_32_blocks(count=count)
