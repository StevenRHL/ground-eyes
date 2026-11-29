"""Unlabelled real FMI: well 58-32's processed image, and an image cut into strips.

Two things the project needed and did not have (GE-0048).

**A second real well.** GE-0035 measured the sim-to-real gap against 16A
alone, because this well was not downloaded, and said so in its own write-up:
the ranked table is "characterised against one well and GE-0036 should treat
it as such". A texture target that is large on 16A and absent here is a
property of a tool or a hole, not of rock, and must not be fitted.

**Somewhere to stand that is not the fine-tune block.** ADR 0003 decision 4
counts every fit made against 16A's reserved 100 m, 54-pick interval and warns
that "fitted on real data" must never quietly mean "fitted to 54 picks". This
well is not a test well - decision 3 admits it by name, and
``configs/splits.yaml`` lists it under ``train.unlabelled_wells`` - so a
statistic fitted here spends none of that budget.

**What the required archive actually holds, which is less than it looks.**
``SchlumbergerData.zip`` is run 3 only: 7390-7527 ft, which reads as 41.76 m
of hole at 16441 x 360 samples. The ``2226_7550ft`` in the dip-log file name
beside it belongs to the *first* run, not to this image. 41.76 m is 20 blocks
at the 2 m the domain statistics use - a real population - but it is less
unlabelled depth than 16A's own fine-tune block, so pretraining that wants
volume needs the optional 2.14 GB archive holding runs 1 and 2.

    uv run python -m dipnet.io.download --dataset forge-58-32-fmi
    uv run python -m dipnet.io.unlabelled
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Final

from dipnet.eval.splits import DepthBlock, Split, load_splits
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ImagePolarity, ReadOptions, read_fmi
from dipnet.io.forge import ForgeDataError, find_member
from dipnet.io.registry import Registry, load_registry, repo_root

__all__ = [
    "DATASET",
    "IMAGE_CHANNEL",
    "IMAGE_NAME",
    "WELL",
    "WELL_IN_FILE",
    "blocks",
    "image_path",
    "read_image",
    "require_image",
    "strips",
    "unpack_image",
    "with_forge_name",
]

log = logging.getLogger(__name__)

DATASET: Final = "forge-58-32-fmi"
"""Registry key of the 58-32 archive."""

WELL: Final = "58-32"
"""The well as FORGE names it, and as `configs/splits.yaml` lists it."""

WELL_IN_FILE: Final = "MU-ESW1"
"""The well as its own DLIS names it, which is not the same string.

58-32 is the Milford Utah ESW-1 borehole, and Schlumberger's deliverable
carries that name in its origin record and its file names while every FORGE
landing page, `configs/data.yaml` and `configs/splits.yaml` call it 58-32. So
``read_fmi`` returns ``well='MU-ESW1'`` here, and a caller checking that
against the split file's ``unlabelled_wells`` would conclude this well is not
allowed. :func:`read_image` substitutes the FORGE name and
:data:`WELL_IN_FILE` records why, so the rename is visible rather than
hard-coded in passing.
"""

IMAGE_CHANNEL: Final = "FMI_DYN"
"""The dynamically normalised image.

Named rather than left to the reader's search order. ``_IMAGE_CHANNELS`` in
:mod:`dipnet.io.dlis` would find it - it is third in that list - but it would
find ``FMI_STAT`` on a file that happened to lack the dynamic one, and the two
are not interchangeable: the statically normalised image is scaled across the
whole run, so its texture at a given depth depends on the rest of the log.
"""

IMAGE_NAME: Final = "University_of_Utah_MU-ESW1_FMI-HD_7390-7527ft_Run3.dlis"

PROCESSED_SUBDIR: Final = "processed"
"""Where the image is unpacked, under the dataset directory. Matches 16A's layout."""

_ARCHIVE_SUFFIX: Final = "SchlumbergerData.zip"
_IMAGE_MEMBER_SUFFIX: Final = "Run3.dlis"
_UNPACK_HINT: Final = "uv run python -m dipnet.io.unlabelled"


def dataset_dir(*, registry: Registry | None = None) -> Path:
    """Where the 58-32 files live on disk."""
    registry = registry if registry is not None else load_registry()
    return repo_root() / registry.root / DATASET


def image_path(*, registry: Registry | None = None) -> Path | None:
    """The processed image, if it has been unpacked. ``None`` if not."""
    path = dataset_dir(registry=registry) / PROCESSED_SUBDIR / IMAGE_NAME
    return path if path.is_file() else None


def unpack_image(*, registry: Registry | None = None, force: bool = False) -> Path:
    """Extract run 3's processed image out of the downloaded archive.

    One level of nesting rather than 16A's two, and about 73 MB written out.
    Idempotent: returns the existing file unless ``force``.
    """
    destination = dataset_dir(registry=registry) / PROCESSED_SUBDIR / IMAGE_NAME
    if destination.is_file() and not force:
        log.info("%s is already unpacked", destination.name)
        return destination

    directory = dataset_dir(registry=registry)
    archives = [
        path for path in sorted(directory.glob("*.zip")) if path.name.endswith(_ARCHIVE_SUFFIX)
    ]
    if not archives:
        raise ForgeDataError(
            f"no archive ending in {_ARCHIVE_SUFFIX!r} under {directory}. Fetch it with: "
            f"uv run python -m dipnet.io.download --dataset {DATASET}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archives[0]) as archive:
        member = find_member(archive, _IMAGE_MEMBER_SUFFIX)
        log.info("extracting %s", Path(member).name)
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
            staged = Path(scratch) / "image.dlis"
            with archive.open(member) as source, staged.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=16 * 1024 * 1024)
            staged.replace(destination)
    log.info("unpacked %s", destination)
    return destination


def require_image(*, registry: Registry | None = None) -> Path:
    """The processed image, or an error saying exactly how to produce it."""
    path = image_path(registry=registry)
    if path is None:
        raise ForgeDataError(f"{IMAGE_NAME} is not unpacked. Produce it with: {_UNPACK_HINT}")
    return path


def read_image(path: Path | str | None = None, *, registry: Registry | None = None) -> FmiImage:
    """The 58-32 image, under the name the rest of the project calls the well.

    Refuses to return it unless the frozen split file lists the well as
    unlabelled. That check is the point of going through this function: the
    file itself cannot say whether its pixels are allowed to be fitted, and
    ADR 0003 decision 3 asks each ticket that fits anything to assert the rule
    rather than comment it.
    """
    splits = load_splits()
    if not splits.is_unlabelled(WELL):
        raise ValueError(
            f"configs/splits.yaml does not list {WELL!r} under train.unlabelled_wells "
            f"(it lists {', '.join(splits.unlabelled_wells) or 'nothing'}), so its pixels "
            "are not available as unlabelled data"
        )
    source = Path(path) if path is not None else require_image(registry=registry)
    # Run 3's `FMI_DYN` declares no units. It is the same deliverable family as
    # run 1, which GE-0072 measured as conductivity, so it is read as such and
    # converted to the resistivity the network expects (GE-0073).
    image = read_fmi(
        source,
        ReadOptions(
            image_channel=IMAGE_CHANNEL,
            no_data=ABSENT_VALUES,
            polarity=ImagePolarity.CONDUCTIVITY,
        ),
    )
    return image if image.well == WELL else with_forge_name(image)


def with_forge_name(image: FmiImage) -> FmiImage:
    """The image under :data:`WELL`, whatever its own origin record called it.

    Separated from :func:`read_image` so the translation is testable without a
    73 MB DLIS, and public because it is the step that decides whether the
    split file recognises this well at all.
    """
    if image.well not in (WELL, WELL_IN_FILE):
        log.warning(
            "%s names its well %r, which is neither %r nor %r",
            IMAGE_NAME,
            image.well,
            WELL,
            WELL_IN_FILE,
        )
    return dataclasses.replace(image, well=WELL)


def blocks(image: FmiImage, height_m: float, *, count: int | None = None) -> tuple[DepthBlock, ...]:
    """Cut the image's whole extent into blocks of ``height_m``.

    Every depth of this well is unlabelled training data, so unlike 16A there
    is no split to withhold any of it and no pick log to intersect with - the
    extent is the image's own. ``Split`` is still what does the cutting, with
    no exclusion, so blocks here and blocks on 16A come off the same code and
    the same rounding.
    """
    whole = Split(name=f"unlabelled-{WELL}", well=WELL)
    return whole.blocks(image.md_range_m, height_m, count=count)


def strips(image: FmiImage, height_m: float, *, count: int | None = None) -> tuple[FmiImage, ...]:
    """The image as a tuple of equal-height crops.

    No hole diameter is attached. 16A's blocks go through
    :func:`dipnet.eval.splits.block_strip`, which reads the caliper curves so
    the fitter can turn a sinusoid's amplitude into a dip - but nothing
    unlabelled needs a dip. Pretraining has no geometry to predict, and the
    domain statistics read what :func:`dipnet.model.data.normalise` returns,
    which is the image and its pad mask and nothing else.
    """
    return tuple(
        image.crop(block.md_start_m, block.md_stop_m)
        for block in blocks(image, height_m, count=count)
    )


def main(argv: list[str] | None = None) -> int:
    """``python -m dipnet.io.unlabelled``: unpack 58-32's processed image."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="unpack again over an existing file")
    args = parser.parse_args(argv)
    try:
        path = unpack_image(force=args.force)
    except ForgeDataError as error:
        log.error("%s", error)
        return 1
    image = read_image(path)
    log.info(
        "%s: %s x %s, %.2f m of hole (%.2f-%.2f m MD), live fraction %.3f",
        image.well,
        *image.image.shape,
        image.md_range_m[1] - image.md_range_m[0],
        *image.md_range_m,
        float(image.pad_mask.mean()),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
