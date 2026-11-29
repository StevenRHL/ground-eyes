"""Shared fixtures and markers for the dipnet tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from dipnet.io.dlis import DLIS_ABSENT_VALUE, FmiImage, ReadOptions, read_fmi
from dipnet.io.registry import dataset_available, load_registry, repo_root

FIXTURES = Path(__file__).parent / "fixtures"

_DOWNLOAD_HINT = "uv run python -m dipnet.io.download --dataset"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Where the small committed test fixtures live."""
    return FIXTURES


def real_data_available(dataset_key: str) -> bool:
    """Whether a registered dataset has actually been downloaded.

    Thin alias kept for the existing call sites; the rule itself lives in
    `dipnet.io.registry` so that `experiments/reproduce.py` skips on exactly
    the same condition these tests do (GE-0067).
    """
    return dataset_available(dataset_key)


def real_16a_image_path() -> Path | None:
    """The unpacked 16A FMI DLIS, if the gated archive has been fetched."""
    directory = repo_root() / load_registry().root / "forge-16a-logs"
    if not directory.is_dir():
        return None
    candidates = sorted(directory.rglob("*.dlis")) + sorted(directory.rglob("*.DLIS"))
    return candidates[0] if candidates else None


@pytest.fixture(scope="session")
def real_16a_image() -> FmiImage:
    """The real 16A strip, loaded once: it is a 2 GB channel to read."""
    path = real_16a_image_path()
    if path is None:
        pytest.skip(f"16A image not unpacked: {_DOWNLOAD_HINT} forge-16a-logs --yes")
    return read_fmi(path, ReadOptions(no_data=DLIS_ABSENT_VALUE))


requires_16a = pytest.mark.skipif(
    not real_data_available("forge-16a-picks"),
    reason=f"16A picks not downloaded: {_DOWNLOAD_HINT} forge-16a-picks",
)
requires_16b = pytest.mark.skipif(
    not real_data_available("forge-16b-picks"),
    reason=f"16B picks not downloaded: {_DOWNLOAD_HINT} forge-16b-picks",
)
requires_5832 = pytest.mark.skipif(
    not real_data_available("forge-58-32-fmi"),
    reason=f"58-32 dip log not downloaded: {_DOWNLOAD_HINT} forge-58-32-fmi",
)
