"""Shared fixtures and markers for the dipnet tests."""

from __future__ import annotations

from pathlib import Path

import pytest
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


requires_16a = pytest.mark.skipif(
    not real_data_available("forge-16a-picks"),
    reason=f"16A picks not downloaded: {_DOWNLOAD_HINT} forge-16a-picks",
)
requires_16b = pytest.mark.skipif(
    not real_data_available("forge-16b-picks"),
    reason=f"16B picks not downloaded: {_DOWNLOAD_HINT} forge-16b-picks",
)
