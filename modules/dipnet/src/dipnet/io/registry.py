"""The dataset registry: what Ground Eyes downloads, and under what licence.

Everything is read from ``configs/data.yaml`` so that the download script
(:mod:`dipnet.io.download`) and ``data/MANIFEST.md``
(:mod:`dipnet.io.manifest`) are driven by one source of truth and cannot drift
apart (MVP.md section 4).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "SHA256_PATTERN",
    "DataFile",
    "Dataset",
    "Registry",
    "RegistryError",
    "dataset_available",
    "dataset_dir",
    "human_bytes",
    "load_registry",
    "repo_root",
]

SHA256_PATTERN: Final = re.compile(r"\A[0-9a-f]{64}\Z")

_UNITS: Final = (("GB", 1000**3), ("MB", 1000**2), ("kB", 1000))

_FILE_KEYS: Final = ("name", "description", "url", "size_bytes", "sha256", "required")
_DATASET_KEYS: Final = (
    "title",
    "well",
    "use",
    "licence",
    "doi",
    "landing_page",
    "citation",
    "files",
)


def human_bytes(size: int) -> str:
    """Format a byte count the way the landing pages do (decimal units)."""
    for suffix, scale in _UNITS:
        if size >= scale:
            return f"{size / scale:.2f} {suffix}"
    return f"{size} B"


class RegistryError(ValueError):
    """The registry file is malformed, or asks for something that is not in it."""


def repo_root() -> Path:
    """Repository root, resolved from this file's location in the workspace."""
    return Path(__file__).resolve().parents[5]


DEFAULT_REGISTRY_PATH: Final = repo_root() / "configs" / "data.yaml"


@dataclass(frozen=True, slots=True)
class DataFile:
    """One downloadable file."""

    name: str
    """Filename to save as, relative to the dataset's directory."""

    description: str
    url: str
    size_bytes: int
    """Size published on the landing page, used only to total up a download."""

    sha256: str | None
    """Recorded digest, or ``None`` if nothing has been verified yet."""

    required: bool
    """Whether the MVP needs this file, or it is extra."""

    byte_range: tuple[int, int] | None = None
    """``(start, length)`` when the file is a slice of ``url`` rather than all of it.

    For one member *stored* (uncompressed) inside a much larger published zip:
    16B's processed image is a 740 MB zip stored inside a 9.07 GB archive of
    PDFs and recordings, and fetching just its bytes is what makes it fit on a
    laptop (GE-0071). The slice is itself a complete file, so its digest is
    recorded and checked like any other.
    """


@dataclass(frozen=True, slots=True)
class Dataset:
    """One published dataset, with the citation and licence it must carry."""

    key: str
    title: str
    well: str
    use: str
    licence: str
    doi: str | None
    landing_page: str
    citation: str
    files: tuple[DataFile, ...]


@dataclass(frozen=True, slots=True)
class Registry:
    """The whole registry: every dataset, in the order the config lists them."""

    root: Path
    """Default destination directory, relative to the repo root."""

    datasets: Mapping[str, Dataset]

    def iter_files(self) -> Iterator[tuple[Dataset, DataFile]]:
        """Every (dataset, file) pair, including optional ones."""
        for dataset in self.datasets.values():
            for file in dataset.files:
                yield dataset, file

    def select(
        self,
        keys: list[str] | None = None,
        *,
        include_optional: bool = False,
    ) -> list[tuple[Dataset, DataFile]]:
        """The (dataset, file) pairs a run should consider.

        ``keys=None`` means every dataset. Optional files are left out unless
        asked for, so a default run fetches only what the MVP needs.
        """
        if keys is None:
            chosen = list(self.datasets.values())
        else:
            unknown = [key for key in keys if key not in self.datasets]
            if unknown:
                raise RegistryError(
                    f"unknown dataset(s): {', '.join(unknown)}. "
                    f"Available: {', '.join(self.datasets)}"
                )
            chosen = [self.datasets[key] for key in keys]
        return [
            (dataset, file)
            for dataset in chosen
            for file in dataset.files
            if file.required or include_optional
        ]


def _require(mapping: Mapping[str, Any], keys: tuple[str, ...], where: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise RegistryError(f"{where} is missing required key(s): {', '.join(missing)}")


def _parse_file(raw: Any, where: str) -> DataFile:
    if not isinstance(raw, Mapping):
        raise RegistryError(f"{where} must be a mapping, got {type(raw).__name__}")
    _require(raw, _FILE_KEYS, where)
    digest = raw["sha256"]
    if digest is not None and not SHA256_PATTERN.match(str(digest)):
        raise RegistryError(
            f"{where}: sha256 must be 64 lowercase hex characters or null, got {digest!r}"
        )
    size = raw["size_bytes"]
    if not isinstance(size, int) or size <= 0:
        raise RegistryError(f"{where}: size_bytes must be a positive integer, got {size!r}")
    byte_range = _parse_byte_range(raw.get("byte_range"), where)
    if byte_range is not None and byte_range[1] != size:
        raise RegistryError(
            f"{where}: byte_range length {byte_range[1]} must equal size_bytes {size}"
        )
    return DataFile(
        name=str(raw["name"]),
        description=" ".join(str(raw["description"]).split()),
        url=str(raw["url"]),
        size_bytes=size,
        sha256=None if digest is None else str(digest),
        required=bool(raw["required"]),
        byte_range=byte_range,
    )


def _parse_byte_range(raw: Any, where: str) -> tuple[int, int] | None:
    if raw is None:
        return None
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, str)
        or len(raw) != 2  # noqa: PLR2004
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in raw)
        or raw[0] < 0
        or raw[1] <= 0
    ):
        raise RegistryError(
            f"{where}: byte_range must be [start, length] with start >= 0 and length > 0, "
            f"got {raw!r}"
        )
    return int(raw[0]), int(raw[1])


def _parse_dataset(key: str, raw: Any) -> Dataset:
    where = f"dataset '{key}'"
    if not isinstance(raw, Mapping):
        raise RegistryError(f"{where} must be a mapping, got {type(raw).__name__}")
    _require(raw, _DATASET_KEYS, where)
    files = tuple(
        _parse_file(entry, f"{where} file {index}") for index, entry in enumerate(raw["files"])
    )
    if not files:
        raise RegistryError(f"{where} lists no files")
    names = [file.name for file in files]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise RegistryError(f"{where} has duplicate file name(s): {', '.join(sorted(duplicates))}")
    doi = raw["doi"]
    return Dataset(
        key=key,
        title=str(raw["title"]),
        well=str(raw["well"]),
        use=str(raw["use"]),
        licence=str(raw["licence"]),
        doi=None if doi is None else str(doi),
        landing_page=str(raw["landing_page"]),
        citation=" ".join(str(raw["citation"]).split()),
        files=files,
    )


def load_registry(path: Path | str = DEFAULT_REGISTRY_PATH) -> Registry:
    """Parse and validate the registry at ``path``."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RegistryError(f"no dataset registry at {path}") from error
    except yaml.YAMLError as error:
        raise RegistryError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(raw, Mapping):
        raise RegistryError(f"{path} must contain a mapping at the top level")
    _require(raw, ("root", "datasets"), str(path))
    datasets = raw["datasets"]
    if not isinstance(datasets, Mapping) or not datasets:
        raise RegistryError(f"{path}: 'datasets' must be a non-empty mapping")
    return Registry(
        root=Path(str(raw["root"])),
        datasets={key: _parse_dataset(key, value) for key, value in datasets.items()},
    )


def dataset_dir(key: str, *, registry: Registry | None = None) -> Path:
    """Where a dataset's files are unpacked, as an absolute path.

    Derived from the registry rather than hard-coded, so moving ``root`` in
    ``configs/data.yaml`` moves every caller with it.
    """
    registry = registry if registry is not None else load_registry()
    return repo_root() / registry.root / key


def dataset_available(key: str, *, registry: Registry | None = None) -> bool:
    """Whether a registered dataset has actually been downloaded here.

    "Available" is deliberately a weak claim - a non-empty directory - because
    the strong claim already belongs to the download script, which verifies
    sha256. The question this answers is the cheap one a test or a run asks
    before deciding to skip: is there anything to read at all? Datasets are
    gitignored (ADR 0002), so on CI the answer is always no and the caller's
    job is to skip honestly rather than to fail.
    """
    directory = dataset_dir(key, registry=registry)
    return directory.is_dir() and any(directory.iterdir())
