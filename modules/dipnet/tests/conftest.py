"""Shared fixtures and markers for the dipnet tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from dipnet.io.dlis import DLIS_ABSENT_VALUE, FmiImage, ReadOptions, read_fmi
from dipnet.io.forge import raw_button_image_path
from dipnet.io.registry import load_registry, repo_root

FIXTURES = Path(__file__).parent / "fixtures"

_DOWNLOAD_HINT = "uv run python -m dipnet.io.download --dataset"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Where the small committed test fixtures live."""
    return FIXTURES


def real_data_available(dataset_key: str) -> bool:
    """Whether a registered dataset has actually been downloaded."""
    directory = repo_root() / load_registry().root / dataset_key
    return directory.is_dir() and any(directory.iterdir())


def real_16a_image_path() -> Path | None:
    """The unpacked raw 16A button log, if the gated archive has been fetched.

    Deliberately the raw TBEI log and not the processed image. The archive
    holds both (:mod:`dipnet.io.forge`), and these are the tests that pin what
    `read_fmi` does with the *file* - bottom-up depth, the undeclared absent
    value, tenth-of-an-inch sampling - all of which are properties of this one.
    Asking the module for it by name rather than globbing for ``*.dlis``
    matters: the two files sort by accident of case, so a glob silently
    decides which of them the suite is pinning.
    """
    return raw_button_image_path()


@pytest.fixture(scope="session")
def real_16a_image() -> FmiImage:
    """The real 16A button log, loaded once: it is a 2 GB channel to read."""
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
