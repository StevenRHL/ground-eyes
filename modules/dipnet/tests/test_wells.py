"""Tests for finding each labelled well's processed image (GE-0071).

The archives are gigabytes, so these build small stand-ins in a temporary
registry root; the real files are read by the tests marked for them.
"""

from __future__ import annotations

import dataclasses
import re
import zipfile
from pathlib import Path

import pytest
from dipnet.io import wells
from dipnet.io.dlis import FmiImage
from dipnet.io.forge import ForgeDataError
from dipnet.io.picks import WELL_16A, load_picks
from dipnet.io.registry import Registry, load_registry

from .conftest import real_data_available

PAYLOAD = b"not really a DLIS"


@pytest.fixture
def registry(tmp_path: Path) -> Registry:
    """A registry rooted in a temporary directory, so nothing touches real data."""
    real = load_registry()
    for spec in wells.WELL_IMAGES.values():
        (tmp_path / real.root / spec.dataset).mkdir(parents=True, exist_ok=True)
    return dataclasses.replace(real, root=tmp_path / real.root)


def _archive_for(spec: wells.WellImage, registry: Registry, members: dict[str, bytes]) -> Path:
    path = Path(registry.root) / spec.dataset / spec.archive
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


@pytest.mark.parametrize("well", list(wells.WELL_IMAGES))
class TestUnpack:
    def test_it_extracts_the_image_member(self, registry: Registry, well: str) -> None:
        spec = wells.WELL_IMAGES[well]
        _archive_for(spec, registry, {f"dir/{spec.image_name}": PAYLOAD, "dir/other.pdf": b""})
        path = wells.unpack(well, registry=registry)
        assert path.name == spec.image_name
        assert path.read_bytes() == PAYLOAD
        assert wells.image_path(well, registry=registry) == path

    def test_it_does_not_extract_twice(self, registry: Registry, well: str) -> None:
        spec = wells.WELL_IMAGES[well]
        archive = _archive_for(spec, registry, {spec.image_name: PAYLOAD})
        first = wells.unpack(well, registry=registry)
        archive.unlink()
        assert wells.unpack(well, registry=registry) == first

    def test_a_missing_archive_says_how_to_fetch_it(self, registry: Registry, well: str) -> None:
        with pytest.raises(ForgeDataError, match="--include-optional"):
            wells.unpack(well, registry=registry)

    def test_an_archive_without_the_image_says_so(self, registry: Registry, well: str) -> None:
        _archive_for(wells.WELL_IMAGES[well], registry, {"readme.txt": b""})
        with pytest.raises(ForgeDataError, match="no member ending in"):
            wells.unpack(well, registry=registry)

    def test_reading_before_unpacking_names_the_command(
        self, registry: Registry, well: str
    ) -> None:
        with pytest.raises(ForgeDataError, match="python -m dipnet.io.wells"):
            wells.read_well_image(well, registry=registry)


class TestTable:
    def test_every_entry_is_keyed_by_its_own_well(self) -> None:
        assert all(key == spec.well for key, spec in wells.WELL_IMAGES.items())

    def test_every_entry_names_a_registered_dataset_and_file(self) -> None:
        registry = load_registry()
        for spec in wells.WELL_IMAGES.values():
            files = {file.name for file in registry.datasets[spec.dataset].files}
            assert spec.archive in files, spec.well

    def test_16a_is_delegated_rather_than_duplicated(self) -> None:
        assert WELL_16A not in wells.WELL_IMAGES

    def test_an_unknown_well_lists_the_known_ones(self) -> None:
        with pytest.raises(ValueError, match=re.escape(WELL_16A)):
            wells.image_path("nowhere")


@pytest.fixture(scope="module")
def image_5832() -> FmiImage:
    return wells.read_well_image("58-32")


@pytest.mark.skipif(
    wells.image_path("58-32") is None, reason="58-32 run 1 not unpacked: python -m dipnet.io.wells"
)
@pytest.mark.skipif(not real_data_available("forge-58-32-fmi"), reason="58-32 not downloaded")
class TestReal5832:
    def test_the_image_lies_under_every_pick(self, image_5832: FmiImage) -> None:
        assert image_5832.well == "58-32"
        low, high = image_5832.md_range_m
        assert all(low <= pick.md_m <= high for pick in load_picks("58-32"))

    def test_it_is_the_360_column_processed_image(self, image_5832: FmiImage) -> None:
        assert image_5832.image.shape[1] == 360  # noqa: PLR2004


@pytest.fixture(scope="module")
def image_16b() -> FmiImage:
    return wells.read_well_image("16B(78)-32")


@pytest.mark.skipif(
    wells.image_path("16B(78)-32") is None,
    reason="16B image not unpacked: python -m dipnet.io.wells",
)
class TestReal16B:
    def test_the_image_lies_under_every_pick(self, image_16b: FmiImage) -> None:
        assert image_16b.well == "16B(78)-32"
        low, high = image_16b.md_range_m
        assert all(low <= pick.md_m <= high for pick in load_picks("16B(78)-32"))

    def test_it_is_the_360_column_top_of_hole_image(self, image_16b: FmiImage) -> None:
        assert image_16b.image.shape[1] == 360  # noqa: PLR2004
        assert wells.WELL_IMAGES["16B(78)-32"].channel.endswith("_TOH_FINAL")


class TestMeasuredAxes:
    """Each recorded axis is the one experiment 14 wrote into the results."""

    @pytest.mark.parametrize("well", list(wells.WELL_IMAGES))
    def test_the_axis_matches_the_recorded_verdict(self, well: str) -> None:
        axis = wells.WELL_IMAGES[well].axis
        assert axis is not None, f"{well} has a measured axis in docs/results.md"
        frame, hand, offset = axis
        text = (Path(__file__).resolve().parents[3] / "docs" / "results.md").read_text()
        section = text.split(f"### {well} pick alignment and azimuth reference", 1)[1]
        assert f"**Azimuth: established - {frame}, {hand}, {offset:+.0f} deg.**" in section
