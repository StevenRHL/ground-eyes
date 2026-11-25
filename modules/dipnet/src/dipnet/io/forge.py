"""Finding the FORGE 16A image products inside what the download script fetched.

Well 16A(78)-32 publishes its through-bit FMI twice, and the two are not
interchangeable (GE-0010):

* **The raw button log**, ``Forge 16A 78-32 TBEI image log with calibrated
  caliper arms_DLIS.dlis``, which unpacks straight out of the archive. Its
  ``TBEI3_IMAGE`` channel is 156 numbers per depth in *button order*, not
  azimuth order: twelve (pad, section) blocks of six upper-row buttons, a dead
  column, and six lower-row buttons. Section gain is switched automatically
  during logging, so the raw values carry metre-scale gain steps as well. It is
  a tool record, not an image, and nothing should treat its columns as an
  azimuth axis.
* **The processed image**, ``...TBFMI_5040-10870ft_Processed_Image.dlis``,
  which is a zip inside the 6.34 GB archive and has to be unpacked twice. Its
  ``TB_IMAGE_DYNAMIC_FINAL`` channel is 360 columns of one degree each, with
  the borehole survey and the calipers in the same frame. This is the image
  the published picks were made on, and the only one DipNet should read.

:func:`unpack_processed_image` does the double extraction so that going from a
downloaded archive to a usable image is one command rather than a note in a
ticket.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Final

from dipnet.io.registry import Registry, load_registry, repo_root

__all__ = [
    "LOGS_DATASET",
    "PROCESSED_IMAGE_NAME",
    "PROCESSED_SUBDIR",
    "ForgeDataError",
    "dataset_dir",
    "find_member",
    "processed_image_path",
    "raw_button_image_path",
    "unpack_processed_image",
]

log = logging.getLogger(__name__)

LOGS_DATASET: Final = "forge-16a-logs"
"""Registry key of the 16A log archive."""

PROCESSED_SUBDIR: Final = "processed"
"""Where the nested deliverables are unpacked, under the dataset directory."""

PROCESSED_IMAGE_NAME: Final = (
    "University_of_Utah_Forge_16A-78-32_TBFMI_5040-10870ft_Processed_Image.dlis"
)

_OUTER_ARCHIVE_SUFFIX: Final = "Schlumberger.zip"
_INNER_ARCHIVE_SUFFIX: Final = "Processed_Image_Final.zip"
_RAW_IMAGE_SUFFIX: Final = "calibrated caliper arms_DLIS.dlis"
_DLIS_SUFFIX: Final = ".dlis"

_UNPACK_HINT: Final = "uv run python -m dipnet.io.forge"


class ForgeDataError(FileNotFoundError):
    """A FORGE file is missing, with the command that would fetch or unpack it."""


def dataset_dir(key: str = LOGS_DATASET, *, registry: Registry | None = None) -> Path:
    """Where a registered dataset's files live on disk."""
    registry = registry if registry is not None else load_registry()
    return repo_root() / registry.root / key


def raw_button_image_path(*, registry: Registry | None = None) -> Path | None:
    """The raw TBEI button log, if the archive has been unpacked.

    Returned for completeness: it is the file GE-0008 was verified against, and
    it is the right source for the tool's own records. It is **not** an image.
    """
    directory = dataset_dir(registry=registry)
    if not directory.is_dir():
        return None
    candidates = [
        path
        for path in sorted(directory.glob(f"*{_DLIS_SUFFIX}"))
        if path.name.endswith(_RAW_IMAGE_SUFFIX)
    ]
    return candidates[0] if candidates else None


def processed_image_path(*, registry: Registry | None = None) -> Path | None:
    """The processed 360-column image, if it has been unpacked. ``None`` if not."""
    path = dataset_dir(registry=registry) / PROCESSED_SUBDIR / PROCESSED_IMAGE_NAME
    return path if path.is_file() else None


def find_member(archive: zipfile.ZipFile, suffix: str) -> str:
    """The one member of ``archive`` whose name ends in ``suffix``.

    Public because :mod:`dipnet.io.unlabelled` unpacks 58-32 the same way, and
    the useful part is the error: a publisher who reorganises an archive should
    get a message naming the archive and the suffix, not an IndexError.
    """
    names = [name for name in archive.namelist() if name.endswith(suffix)]
    if not names:
        raise ForgeDataError(
            f"{Path(archive.filename or '?').name} holds no member ending in {suffix!r}. "
            "The publisher may have reorganised the archive; list it with "
            "`unzip -l` and update dipnet.io.forge."
        )
    if len(names) > 1:
        raise ForgeDataError(f"several members end in {suffix!r}: {', '.join(sorted(names))}")
    return names[0]


def unpack_processed_image(*, registry: Registry | None = None, force: bool = False) -> Path:
    """Extract the processed image DLIS out of the two nested archives.

    Idempotent: returns the existing file unless ``force``. Needs about 4.8 GB
    free, since the inner zip is written out before it is opened.
    """
    destination = dataset_dir(registry=registry) / PROCESSED_SUBDIR / PROCESSED_IMAGE_NAME
    if destination.is_file() and not force:
        log.info("%s is already unpacked", destination.name)
        return destination

    directory = dataset_dir(registry=registry)
    outer = [
        path
        for path in sorted(directory.glob("*.zip"))
        if path.name.endswith(_OUTER_ARCHIVE_SUFFIX)
    ]
    if not outer:
        raise ForgeDataError(
            f"no archive ending in {_OUTER_ARCHIVE_SUFFIX!r} under {directory}. Fetch it with: "
            f"uv run python -m dipnet.io.download --dataset {LOGS_DATASET} --yes"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(outer[0]) as archive:
        inner_name = find_member(archive, _INNER_ARCHIVE_SUFFIX)
        log.info("extracting %s", Path(inner_name).name)
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
            inner_path = Path(scratch) / Path(inner_name).name
            with archive.open(inner_name) as source, inner_path.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=16 * 1024 * 1024)
            with zipfile.ZipFile(inner_path) as inner:
                image_name = find_member(inner, _DLIS_SUFFIX)
                log.info("extracting %s", Path(image_name).name)
                staged = Path(scratch) / "image.dlis"
                with inner.open(image_name) as source, staged.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=16 * 1024 * 1024)
                staged.replace(destination)
    log.info("unpacked %s", destination)
    return destination


def require_processed_image(*, registry: Registry | None = None) -> Path:
    """The processed image, or an error saying exactly how to produce it."""
    path = processed_image_path(registry=registry)
    if path is None:
        raise ForgeDataError(
            f"{PROCESSED_IMAGE_NAME} is not unpacked. Produce it with: {_UNPACK_HINT}"
        )
    return path


def main(argv: list[str] | None = None) -> int:
    """``python -m dipnet.io.forge``: unpack the processed 16A image."""
    import argparse  # noqa: PLC0415  (only needed when run as a script)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=unpack_processed_image.__doc__)
    parser.add_argument("--force", action="store_true", help="re-extract even if present")
    args = parser.parse_args(argv)
    print(unpack_processed_image(force=args.force))
    return 0


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    raise SystemExit(main())
