"""Tests for locating and unpacking the FORGE 16A image products (GE-0010).

The real archive is 6.34 GB, so the extraction is tested against a miniature
of the same shape: a zip holding a zip holding a file.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from dipnet.io import forge
from dipnet.io.forge import ForgeDataError
from dipnet.io.registry import Registry, load_registry

PAYLOAD = b"not really DLIS, but it is the file that gets extracted"


def make_archive(directory: Path, *, inner_name: str | None = None) -> Path:
    """A miniature of the published archive: zip inside zip inside directory."""
    inner_buffer = io.BytesIO()
    with zipfile.ZipFile(inner_buffer, "w") as inner:
        inner.writestr(f"{forge.PROCESSED_IMAGE_NAME}", PAYLOAD)
    name = inner_name or "Processed Deliverables/something_Processed_Image_Final.zip"
    outer = directory / "16A(78)-32 Schlumberger.zip"
    with zipfile.ZipFile(outer, "w") as archive:
        archive.writestr("readme.txt", "unrelated member")
        archive.writestr(name, inner_buffer.getvalue())
    return outer


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Registry:
    """A registry rooted in a temporary directory, so nothing touches real data."""
    real = load_registry()
    monkeypatch.setattr(forge, "repo_root", lambda: tmp_path)
    (tmp_path / real.root / forge.LOGS_DATASET).mkdir(parents=True)
    return real


class TestUnpack:
    def test_it_extracts_the_image_from_two_nested_archives(self, registry: Registry) -> None:
        directory = forge.dataset_dir(registry=registry)
        make_archive(directory)
        path = forge.unpack_processed_image(registry=registry)
        assert path.read_bytes() == PAYLOAD
        assert path.parent.name == forge.PROCESSED_SUBDIR

    def test_it_does_not_extract_twice(self, registry: Registry) -> None:
        directory = forge.dataset_dir(registry=registry)
        make_archive(directory)
        first = forge.unpack_processed_image(registry=registry)
        first.write_bytes(b"edited by hand")
        again = forge.unpack_processed_image(registry=registry)
        assert again.read_bytes() == b"edited by hand", "an existing file must not be re-extracted"

    def test_force_re_extracts(self, registry: Registry) -> None:
        directory = forge.dataset_dir(registry=registry)
        make_archive(directory)
        path = forge.unpack_processed_image(registry=registry)
        path.write_bytes(b"edited by hand")
        assert forge.unpack_processed_image(registry=registry, force=True).read_bytes() == PAYLOAD

    def test_a_missing_archive_says_how_to_fetch_it(self, registry: Registry) -> None:
        with pytest.raises(ForgeDataError, match="dipnet.io.download"):
            forge.unpack_processed_image(registry=registry)

    def test_an_archive_without_the_deliverable_says_so(self, registry: Registry) -> None:
        directory = forge.dataset_dir(registry=registry)
        with zipfile.ZipFile(directory / "16A(78)-32 Schlumberger.zip", "w") as archive:
            archive.writestr("readme.txt", "no image in here")
        with pytest.raises(ForgeDataError, match="no member ending"):
            forge.unpack_processed_image(registry=registry)

    def test_an_ambiguous_archive_refuses_to_guess(self, registry: Registry) -> None:
        directory = forge.dataset_dir(registry=registry)
        make_archive(directory)
        with zipfile.ZipFile(directory / "16A(78)-32 Schlumberger.zip", "a") as archive:
            archive.writestr("other_Processed_Image_Final.zip", b"a second candidate")
        with pytest.raises(ForgeDataError, match="several members"):
            forge.unpack_processed_image(registry=registry)


class TestPaths:
    def test_the_processed_image_is_absent_until_it_is_unpacked(self, registry: Registry) -> None:
        assert forge.processed_image_path(registry=registry) is None
        with pytest.raises(ForgeDataError, match="dipnet.io.forge"):
            forge.require_processed_image(registry=registry)

    def test_the_raw_button_log_is_found_by_its_published_name(self, registry: Registry) -> None:
        directory = forge.dataset_dir(registry=registry)
        (directory / "unrelated.dlis").write_bytes(b"")
        wanted = directory / "Forge 16A 78-32 TBEI image log with calibrated caliper arms_DLIS.dlis"
        wanted.write_bytes(b"")
        assert forge.raw_button_image_path(registry=registry) == wanted

    def test_no_raw_log_is_not_an_error(self, registry: Registry) -> None:
        assert forge.raw_button_image_path(registry=registry) is None
