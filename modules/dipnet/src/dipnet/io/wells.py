"""The processed image under each labelled well's picks, found the same way (GE-0071).

Three wells publish expert picks - 16A(78)-32, 16B(78)-32 and 58-32 - and each
ships its processed 360-column FMI somewhere different: 16A two zips deep
(:mod:`dipnet.io.forge`), 58-32 as run 1 of an optional archive whose other
runs are short, 16B in a separate submission from its picks. Training and
alignment want one question answered for all of them - *which image lies under
this well's picks?* - so this module is a table of where each one is, plus the
one function that unpacks and reads it.

    uv run python -m dipnet.io.wells            # unpack every image downloaded
    uv run python -m dipnet.io.wells --list     # what is where, and what is missing

The image is returned under the FORGE well name the pick loader uses, whatever
its own origin record says (58-32 calls itself ``MU-ESW1``), so a caller can
join images to :func:`dipnet.io.picks.load_picks` by well.

Nothing here decides what an image may be *used* for. That is
``configs/splits.yaml``'s job, and the readers that fit or score against an
image check it there.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from dipnet.io import forge
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ImagePolarity, ReadOptions, read_fmi
from dipnet.io.forge import ForgeDataError, find_member
from dipnet.io.picks import WELL_16A, WELL_16B, WELL_5832
from dipnet.io.registry import Registry, load_registry, repo_root

__all__ = [
    "WELL_IMAGES",
    "WellImage",
    "image_path",
    "main",
    "read_well_image",
    "unpack",
]

log = logging.getLogger(__name__)

PROCESSED_SUBDIR: Final = "processed"
"""Where images are unpacked under each dataset directory, as 16A and 58-32 already do."""


@dataclass(frozen=True, slots=True)
class WellImage:
    """Where one well's processed image is, and how to read it."""

    well: str
    """The FORGE well name, as :mod:`dipnet.io.picks` uses it."""

    dataset: str
    """Registry key of the dataset holding the archive."""

    archive: str
    """File name of the downloaded archive, under the dataset directory."""

    member_suffix: str
    """The image's member name ends with this; :func:`forge.find_member` finds it."""

    image_name: str
    """The unpacked file's name under ``processed/``."""

    channel: str
    """The image channel. Named, so a file holding two images cannot be read as the other."""

    covers: str
    """Plain words for the interval, for ``--list`` and the error messages."""

    axis: tuple[str, str, float] | None = None
    """``(frame, handedness, offset_deg)`` of the image's azimuth axis, when measured.

    Plain values rather than a :class:`dipnet.eval.azimuth.ImageAxis`, so the
    reader does not import the evaluation package; build one with
    ``ImageAxis(ColumnFrame(f), Handedness(h), o)``. Each is the verdict of
    `experiments/14_well_alignment.py` as recorded in `docs/results.md`, and a
    test holds the two together.
    """

    polarity: ImagePolarity = ImagePolarity.CONDUCTIVITY
    """How the channel's values run. Declared, because neither file's units say.

    Measured rather than assumed: GE-0072's depth gate passes on both wells only
    with high values read as conductive (16B t = +35.3 that way against +3.1
    the other), and `read_fmi` converts to the resistivity the network was
    trained on (GE-0073).
    """


WELL_IMAGES: Final[dict[str, WellImage]] = {
    WELL_5832: WellImage(
        well=WELL_5832,
        dataset="forge-58-32-fmi",
        archive="58-32FMI_DLIS_XML2.zip",
        member_suffix="2226_7550ft_Run1.dlis",
        image_name="University_of_Utah_MU_ESW1_FMI_HD_2226_7550ft_Run1.dlis",
        channel="FMI_DYN",
        covers=(
            "run 1, 2226-7550 ft (674.9-2306.9 m): the whole first-run dip log "
            "lies inside it, every one of its 2,312 usable picks"
        ),
        axis=("north", "clockwise", 359.0),
    ),
    WELL_16B: WellImage(
        well=WELL_16B,
        dataset="forge-16b-logs",
        archive="16B TBFMI Processed Images T3 TOH 6252-10914.zip",
        member_suffix="TBFMI Processed Images T3 TOH 6252-10914.dlis",
        image_name="Univ of Utah Forge 16B-78-32 TBFMI Processed Images T3 TOH 6252-10914.dlis",
        channel="TBI_DYN_TOH_FINAL",
        covers=(
            "Thrubit FMI, trip 3, 6252-10914 ft: the tool, trip and interval of the 1727 "
            "picks. `TOH` is top of hole - the image is drawn from highside"
        ),
        axis=("highside", "clockwise", 1.0),
    ),
}
"""Every labelled well whose image this module can find.

16A is not an entry: :mod:`dipnet.io.forge` already unpacks it, through two
levels of zip, and :func:`unpack` delegates rather than duplicating that.
"""


def _dataset_dir(key: str, registry: Registry) -> Path:
    return repo_root() / registry.root / key


def image_path(well: str, *, registry: Registry | None = None) -> Path | None:
    """The unpacked image for ``well``, or ``None`` if it is not on disk."""
    registry = registry if registry is not None else load_registry()
    if well == WELL_16A:
        return forge.processed_image_path(registry=registry)
    spec = _spec(well)
    path = _dataset_dir(spec.dataset, registry) / PROCESSED_SUBDIR / spec.image_name
    return path if path.is_file() else None


def unpack(well: str, *, registry: Registry | None = None, force: bool = False) -> Path:
    """Extract ``well``'s processed image from its archive. Idempotent unless ``force``."""
    registry = registry if registry is not None else load_registry()
    if well == WELL_16A:
        return forge.unpack_processed_image(registry=registry, force=force)
    spec = _spec(well)
    directory = _dataset_dir(spec.dataset, registry)
    destination = directory / PROCESSED_SUBDIR / spec.image_name
    if destination.is_file() and not force:
        log.info("%s is already unpacked", destination.name)
        return destination
    archive_path = directory / spec.archive
    if not archive_path.is_file():
        raise ForgeDataError(
            f"{spec.archive} is not under {directory}. Fetch it with: "
            f"uv run python -m dipnet.io.download --dataset {spec.dataset} --include-optional"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        member = find_member(archive, spec.member_suffix)
        log.info("extracting %s", Path(member).name)
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
            staged = Path(scratch) / "image.dlis"
            with archive.open(member) as source, staged.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=16 * 1024 * 1024)
            staged.replace(destination)
    log.info("unpacked %s", destination)
    return destination


def read_well_image(well: str, *, registry: Registry | None = None) -> FmiImage:
    """``well``'s processed image, under the FORGE name the picks use.

    Raises :class:`ForgeDataError` naming the command that produces the file
    when it is not unpacked, rather than unpacking gigabytes as a side effect.
    """
    path = image_path(well, registry=registry)
    if path is None:
        raise ForgeDataError(
            f"no unpacked image for {well!r}. Produce it with: uv run python -m dipnet.io.wells"
        )
    # 16A's channel is labelled 1/OHMM, so the reader infers its polarity; the
    # other two declare it through their table entry.
    channel = None if well == WELL_16A else _spec(well).channel
    polarity = None if well == WELL_16A else _spec(well).polarity
    image = read_fmi(
        path, ReadOptions(image_channel=channel, no_data=ABSENT_VALUES, polarity=polarity)
    )
    return image if image.well == well else dataclasses.replace(image, well=well)


def _spec(well: str) -> WellImage:
    if well not in WELL_IMAGES:
        known = ", ".join([WELL_16A, *WELL_IMAGES])
        raise ValueError(f"no image source for well {well!r}; have {known}")
    return WELL_IMAGES[well]


def _wells() -> tuple[str, ...]:
    return (WELL_16A, *WELL_IMAGES)


def main(argv: list[str] | None = None) -> int:
    """``python -m dipnet.io.wells``: unpack (or list) every labelled well's image."""
    parser = argparse.ArgumentParser(prog="python -m dipnet.io.wells", description=__doc__)
    parser.add_argument("--list", action="store_true", help="show what is where and exit")
    parser.add_argument("--well", action="append", help="only this well (repeatable)")
    parser.add_argument("--force", action="store_true", help="re-extract even if present")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    wells = tuple(args.well) if args.well else _wells()
    registry = load_registry()
    missing = 0
    for well in wells:
        if args.list:
            path = image_path(well, registry=registry)
            where = _spec(well).covers if well in WELL_IMAGES else "processed 360-column image"
            print(f"{well}: {path if path else 'not unpacked'}  ({where})")
            continue
        try:
            print(f"{well}: {unpack(well, registry=registry, force=args.force)}")
        except ForgeDataError as error:
            missing += 1
            print(f"{well}: {error}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
