"""Tests for the dataset registry, the download script and the manifest (GE-0007).

Downloads are exercised against ``file://`` URLs in a temp directory, so the
suite never touches the network and CI never needs the real datasets.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

import dipnet.io.download as download_module
import pytest
import yaml
from dipnet.io.download import (
    CONFIRM_THRESHOLD_BYTES,
    ChecksumMismatchError,
    FileState,
    download,
    main,
    plan_downloads,
    requote,
    sha256_of,
)
from dipnet.io.manifest import MANIFEST_PATH, manifest_markdown
from dipnet.io.registry import (
    DEFAULT_REGISTRY_PATH,
    SHA256_PATTERN,
    RegistryError,
    load_registry,
)

CONTENT = b"synthetic stand-in for a DLIS file\n" * 10
MIN_DIGEST_VARIETY = 4  # a real sha256 uses far more than four distinct characters
EXIT_BAD_USAGE = 2  # argparse-style: the request itself was wrong
DIGEST = hashlib.sha256(CONTENT).hexdigest()


def write_source(tmp_path: Path, name: str = "well.dlis", data: bytes = CONTENT) -> Path:
    source = tmp_path / "remote" / name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(data)
    return source


def registry_file(tmp_path: Path, **file_overrides: object) -> Path:
    source = write_source(tmp_path)
    entry: dict[str, object] = {
        "name": "well.dlis",
        "description": "a stand-in file",
        "url": source.as_uri(),
        "size_bytes": len(CONTENT),
        "sha256": None,
        "required": True,
    }
    entry.update(file_overrides)
    config = {
        "root": "data/raw",
        "datasets": {
            "demo": {
                "title": "Demo dataset",
                "well": "16A(78)-32",
                "use": "testing",
                "licence": "CC BY 4.0",
                "doi": "10.0000/demo",
                "landing_page": "https://example.org/demo",
                "citation": "Someone. (2024). Demo dataset.",
                "files": [entry],
            }
        },
    }
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


class TestRealRegistry:
    """The committed registry must stay loadable and internally consistent."""

    def test_default_registry_loads(self) -> None:
        registry = load_registry(DEFAULT_REGISTRY_PATH)
        assert "forge-16a-picks" in registry.datasets
        assert "forge-16b-picks" in registry.datasets

    def test_every_dataset_is_cited_and_licensed(self) -> None:
        for dataset in load_registry(DEFAULT_REGISTRY_PATH).datasets.values():
            assert dataset.licence
            assert dataset.citation
            assert dataset.landing_page.startswith("https://")
            assert dataset.files

    def test_recorded_checksums_look_like_real_digests(self) -> None:
        # Guards against a placeholder being typed in to make a run pass.
        # A digest belongs here only if `--record-checksums` put it here after
        # an actual download; `null` is the honest value for everything else.
        for dataset, file in load_registry(DEFAULT_REGISTRY_PATH).iter_files():
            if file.sha256 is None:
                continue
            where = f"{dataset.key}/{file.name}"
            assert SHA256_PATTERN.match(file.sha256), where
            assert len(set(file.sha256)) > MIN_DIGEST_VARIETY, (
                f"{where}: that is a placeholder, not a digest"
            )

    def test_the_big_well_log_trips_the_gate(self) -> None:
        registry = load_registry(DEFAULT_REGISTRY_PATH)
        plan = plan_downloads(registry, keys=["forge-16a-logs"], dest_root=Path("/nonexistent"))
        assert plan.needs_confirmation


class TestRegistryValidation:
    def test_unknown_dataset_key_is_rejected(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path))
        with pytest.raises(RegistryError, match="unknown dataset"):
            registry.select(["nope"])

    def test_bad_checksum_format_is_rejected(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path, sha256="not-a-digest")
        with pytest.raises(RegistryError, match="sha256"):
            load_registry(path)

    def test_duplicate_file_names_are_rejected(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path)
        config = yaml.safe_load(path.read_text())
        files = config["datasets"]["demo"]["files"]
        files.append(dict(files[0]))
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with pytest.raises(RegistryError, match="duplicate"):
            load_registry(path)

    def test_missing_required_key_is_rejected(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path)
        config = yaml.safe_load(path.read_text())
        del config["datasets"]["demo"]["citation"]
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with pytest.raises(RegistryError, match="citation"):
            load_registry(path)

    def test_optional_files_are_excluded_by_default(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path, required=False)
        registry = load_registry(path)
        assert registry.select(None) == []
        assert len(registry.select(None, include_optional=True)) == 1


class TestChecksums:
    def test_sha256_of_matches_hashlib(self, tmp_path: Path) -> None:
        source = write_source(tmp_path)
        assert sha256_of(source) == DIGEST

    def test_sha256_of_handles_a_file_larger_than_one_chunk(self, tmp_path: Path) -> None:
        data = b"x" * (1024 * 1024 + 7)
        source = write_source(tmp_path, name="big.bin", data=data)
        assert sha256_of(source) == hashlib.sha256(data).hexdigest()


class TestDownload:
    def test_downloads_and_reports_the_digest(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path))
        dest = tmp_path / "data"
        results = download(plan_downloads(registry, dest_root=dest))
        assert [r.state for r in results] == [FileState.DOWNLOADED]
        assert results[0].sha256 == DIGEST
        assert (dest / "demo" / "well.dlis").read_bytes() == CONTENT

    def test_rerunning_skips_a_verified_file(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path, sha256=DIGEST))
        dest = tmp_path / "data"
        assert [r.state for r in download(plan_downloads(registry, dest_root=dest))] == [
            FileState.DOWNLOADED
        ]
        again = download(plan_downloads(registry, dest_root=dest))
        assert [r.state for r in again] == [FileState.ALREADY_VERIFIED]

    def test_rerunning_without_a_recorded_checksum_rechecks_rather_than_trusting(
        self, tmp_path: Path
    ) -> None:
        registry = load_registry(registry_file(tmp_path))
        dest = tmp_path / "data"
        download(plan_downloads(registry, dest_root=dest))
        again = download(plan_downloads(registry, dest_root=dest))
        assert [r.state for r in again] == [FileState.UNVERIFIED]
        assert again[0].sha256 == DIGEST

    def test_checksum_mismatch_raises_and_removes_the_file(self, tmp_path: Path) -> None:
        wrong = "0" * 64
        registry = load_registry(registry_file(tmp_path, sha256=wrong))
        dest = tmp_path / "data"
        with pytest.raises(ChecksumMismatchError, match="well.dlis"):
            download(plan_downloads(registry, dest_root=dest))
        assert not (dest / "demo" / "well.dlis").exists()

    def test_a_corrupted_existing_file_is_re_downloaded(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path, sha256=DIGEST))
        dest = tmp_path / "data"
        target = dest / "demo" / "well.dlis"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"truncated")
        results = download(plan_downloads(registry, dest_root=dest))
        assert [r.state for r in results] == [FileState.DOWNLOADED]
        assert target.read_bytes() == CONTENT

    def test_no_partial_file_is_left_behind(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path))
        dest = tmp_path / "data"
        download(plan_downloads(registry, dest_root=dest))
        assert list((dest / "demo").glob("*.part")) == []

    def test_dry_run_writes_nothing(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path))
        dest = tmp_path / "data"
        results = download(plan_downloads(registry, dest_root=dest), dry_run=True)
        assert [r.state for r in results] == [FileState.PLANNED]
        assert not dest.exists()


class TestConfirmationGate:
    def test_small_download_needs_no_confirmation(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path))
        assert not plan_downloads(registry, dest_root=tmp_path / "d").needs_confirmation

    def test_large_download_needs_confirmation(self, tmp_path: Path) -> None:
        big = CONFIRM_THRESHOLD_BYTES + 1
        registry = load_registry(registry_file(tmp_path, size_bytes=big))
        plan = plan_downloads(registry, dest_root=tmp_path / "d")
        assert plan.needs_confirmation
        assert plan.total_bytes == big

    def test_already_verified_bytes_do_not_count_towards_the_gate(self, tmp_path: Path) -> None:
        registry = load_registry(registry_file(tmp_path, sha256=DIGEST))
        dest = tmp_path / "data"
        download(plan_downloads(registry, dest_root=dest))
        plan = plan_downloads(registry, dest_root=dest)
        assert plan.total_bytes == 0

    def test_a_large_download_proceeds_by_default_and_records_its_size(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """GE-0046: the threshold records the transfer, it does not gate it.

        No `input()` patch, so reaching the old prompt would error the test -
        which is the point: nothing blocks waiting for a human to answer.
        """
        path = registry_file(tmp_path, size_bytes=CONFIRM_THRESHOLD_BYTES + 1)
        with caplog.at_level(logging.WARNING):
            assert main(["--config", str(path), "--dest", str(tmp_path / "data")]) == 0
        assert (tmp_path / "data" / "demo" / "well.dlis").exists()
        assert "does not gate the run" in caplog.text

    def test_confirm_flag_asks_and_a_refusal_cancels(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = registry_file(tmp_path, size_bytes=CONFIRM_THRESHOLD_BYTES + 1)
        monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
        code = main(["--config", str(path), "--dest", str(tmp_path / "data"), "--confirm"])
        assert code == 1
        assert "cancelled" in capsys.readouterr().out.lower()
        assert not (tmp_path / "data").exists()

    def test_confirm_flag_proceeds_when_consent_is_given(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = registry_file(tmp_path, size_bytes=CONFIRM_THRESHOLD_BYTES + 1)
        monkeypatch.setattr("builtins.input", lambda _prompt="": "yes")
        assert main(["--config", str(path), "--dest", str(tmp_path / "data"), "--confirm"]) == 0
        assert (tmp_path / "data" / "demo" / "well.dlis").exists()

    def test_yes_flag_is_still_accepted(self, tmp_path: Path) -> None:
        """Kept so documented commands and scripts carrying `--yes` keep working."""
        path = registry_file(tmp_path, size_bytes=CONFIRM_THRESHOLD_BYTES + 1)
        assert main(["--config", str(path), "--dest", str(tmp_path / "data"), "--yes"]) == 0


class TestCli:
    def test_list_prints_the_datasets_and_downloads_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = registry_file(tmp_path)
        assert main(["--config", str(path), "--list"]) == 0
        assert "demo" in capsys.readouterr().out
        assert not (tmp_path / "data").exists()

    def test_record_checksums_writes_the_digest_back(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path)
        code = main(["--config", str(path), "--dest", str(tmp_path / "data"), "--record-checksums"])
        assert code == 0
        config = yaml.safe_load(path.read_text())
        assert config["datasets"]["demo"]["files"][0]["sha256"] == DIGEST
        # Recording it makes the next run a verified skip.
        registry = load_registry(path)
        plan = plan_downloads(registry, dest_root=tmp_path / "data")
        assert [r.state for r in download(plan)] == [FileState.ALREADY_VERIFIED]

    def test_unknown_dataset_exits_non_zero(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path)
        assert main(["--config", str(path), "--dataset", "nope"]) == EXIT_BAD_USAGE


class TestManifest:
    def test_committed_manifest_matches_the_registry(self) -> None:
        expected = manifest_markdown(load_registry(DEFAULT_REGISTRY_PATH))
        assert MANIFEST_PATH.read_text(encoding="utf-8") == expected, (
            "data/MANIFEST.md is stale; regenerate with `uv run python -m dipnet.io.manifest`"
        )

    def test_manifest_lists_every_file_with_its_licence_and_source(self) -> None:
        registry = load_registry(DEFAULT_REGISTRY_PATH)
        text = manifest_markdown(registry)
        for dataset, file in registry.iter_files():
            assert file.name in text
            assert dataset.licence in text
            assert dataset.landing_page in text

    def test_manifest_is_marked_generated(self) -> None:
        assert "GENERATED FILE" in manifest_markdown(load_registry(DEFAULT_REGISTRY_PATH))


class TestChecksumRecording:
    """Recording a digest must not damage the file it is written into."""

    def test_comments_and_layout_survive(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path)
        annotated = "# a comment that must survive\n" + path.read_text(encoding="utf-8")
        path.write_text(annotated, encoding="utf-8")
        assert (
            main(["--config", str(path), "--dest", str(tmp_path / "d"), "--record-checksums"]) == 0
        )
        text = path.read_text(encoding="utf-8")
        assert "# a comment that must survive" in text
        assert DIGEST in text

    def test_an_existing_digest_is_never_overwritten(self, tmp_path: Path) -> None:
        # A recorded digest that does not match makes the download fail; the
        # recorder must not then "fix" the registry to match the bad file.
        stale = "1" * 64
        path = registry_file(tmp_path, sha256=stale)
        with pytest.raises(ChecksumMismatchError):
            download(plan_downloads(load_registry(path), dest_root=tmp_path / "d"))
        assert stale in path.read_text(encoding="utf-8")

    def test_recording_is_idempotent(self, tmp_path: Path) -> None:
        path = registry_file(tmp_path)
        args = ["--config", str(path), "--dest", str(tmp_path / "d"), "--record-checksums"]
        assert main(args) == 0
        first = path.read_text(encoding="utf-8")
        assert main(args) == 0
        assert path.read_text(encoding="utf-8") == first


class TestUrlRequoting:
    """The publishers' URLs contain literal spaces; http.client rejects those."""

    def test_a_space_is_encoded(self) -> None:
        assert requote("https://h/files/16A(78)-32 Schlumberger.zip").endswith(
            "16A(78)-32%20Schlumberger.zip"
        )

    def test_requoting_an_encoded_url_changes_nothing(self) -> None:
        url = "https://h/files/Univ%20of%20Utah%20Forge.las"
        assert requote(url) == url

    def test_requoting_is_idempotent(self) -> None:
        url = "https://h/files/a b(c)/d e.zip"
        assert requote(requote(url)) == requote(url)

    def test_parentheses_and_query_characters_survive(self) -> None:
        url = "https://h/files/1292/16A(78)-32.zip?x=1&y=2#frag"
        assert requote(url) == url

    def test_every_registered_url_is_fetchable_as_written(self) -> None:
        # Guards the whole registry against the failure that stopped the 16A
        # image download: a literal space in a published filename. http.client
        # rejects any of \x00-\x20 or \x7f in the request path.
        forbidden = re.compile(r"[\x00-\x20\x7f]")
        for dataset, file in load_registry(DEFAULT_REGISTRY_PATH).iter_files():
            path = urlsplit(requote(file.url)).path
            assert not forbidden.search(path), f"{dataset.key}/{file.name}: {path!r}"

    def test_an_unreachable_url_fails_loudly_with_a_non_zero_exit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(download_module, "DOWNLOAD_ATTEMPTS", 1)
        monkeypatch.setattr(download_module, "RETRY_BACKOFF_S", 0.0)
        path = registry_file(tmp_path, url="https://example.invalid/a b.zip")
        assert main(["--config", str(path), "--dest", str(tmp_path / "data")]) == 1


class RangeHandler(BaseHTTPRequestHandler):
    """A server that honours ``Range``, so resuming can actually be tested.

    ``SimpleHTTPRequestHandler`` ignores Range, which would make a resume test
    pass for the wrong reason.
    """

    body: ClassVar[bytes] = b""
    stall_after: ClassVar[int | None] = None
    """Bytes to send before hanging up, simulating a stalled transfer."""

    def log_message(self, *_args: object) -> None:  # keep the test output clean
        return

    def do_GET(self) -> None:  # noqa: N802  (BaseHTTPRequestHandler's interface)
        start = 0
        header = self.headers.get("Range")
        if header and header.startswith("bytes="):
            start = int(header.removeprefix("bytes=").split("-")[0])
        chunk = type(self).body[start:]
        partial = start > 0
        self.send_response(206 if partial else 200)
        self.send_header("Content-Length", str(len(chunk)))
        if partial:
            total = len(type(self).body)
            self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
        self.end_headers()
        limit = type(self).stall_after
        if limit is not None:
            self.wfile.write(chunk[:limit])
            self.close_connection = True  # hang up mid-stream
            return
        self.wfile.write(chunk)


@pytest.fixture
def ranged_server() -> Iterator[tuple[str, type[RangeHandler]]]:
    RangeHandler.body = CONTENT
    RangeHandler.stall_after = None
    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/well.dlis", RangeHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestResume:
    """A 6 GB file over public HTTP will stall; starting from zero never finishes."""

    def test_a_clean_download_over_http_works(
        self, tmp_path: Path, ranged_server: tuple[str, type[RangeHandler]]
    ) -> None:
        url, _handler = ranged_server
        registry = load_registry(registry_file(tmp_path, url=url))
        dest = tmp_path / "data"
        results = download(plan_downloads(registry, dest_root=dest))
        assert results[0].sha256 == DIGEST
        assert (dest / "demo" / "well.dlis").read_bytes() == CONTENT

    def test_an_interrupted_transfer_resumes_instead_of_restarting(
        self,
        tmp_path: Path,
        ranged_server: tuple[str, type[RangeHandler]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        url, handler = ranged_server
        monkeypatch.setattr(download_module, "RETRY_BACKOFF_S", 0.0)
        handler.stall_after = 100  # hang up after 100 bytes on every attempt
        registry = load_registry(registry_file(tmp_path, url=url))
        dest = tmp_path / "data"

        # Each attempt adds 100 more bytes, so the file completes across several.
        results = download(plan_downloads(registry, dest_root=dest))
        assert results[0].sha256 == DIGEST
        assert (dest / "demo" / "well.dlis").read_bytes() == CONTENT

    def test_a_partial_file_survives_a_failed_run_so_the_next_one_resumes(
        self,
        tmp_path: Path,
        ranged_server: tuple[str, type[RangeHandler]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        url, handler = ranged_server
        monkeypatch.setattr(download_module, "RETRY_BACKOFF_S", 0.0)
        monkeypatch.setattr(download_module, "DOWNLOAD_ATTEMPTS", 2)
        handler.stall_after = 10  # too slow to finish within two attempts
        registry = load_registry(registry_file(tmp_path, url=url))
        dest = tmp_path / "data"
        with pytest.raises(RuntimeError, match="re-run to carry on"):
            download(plan_downloads(registry, dest_root=dest))

        partial = dest / "demo" / "well.dlis.part"
        assert partial.exists(), "the partial file must survive, or resuming is impossible"
        assert 0 < partial.stat().st_size < len(CONTENT)
        assert not (dest / "demo" / "well.dlis").exists()

        # Letting it run to completion picks up from the bytes already there.
        handler.stall_after = None
        monkeypatch.setattr(download_module, "DOWNLOAD_ATTEMPTS", 6)
        download(plan_downloads(registry, dest_root=dest))
        assert (dest / "demo" / "well.dlis").read_bytes() == CONTENT
        assert not partial.exists()


class TestByteRange:
    """A file that is one stored member of a much larger published archive (GE-0071)."""

    PREFIX = b"P" * 37
    SUFFIX = b"S" * 53

    @pytest.fixture
    def sliced(
        self, ranged_server: tuple[str, type[RangeHandler]]
    ) -> tuple[str, type[RangeHandler]]:
        url, handler = ranged_server
        handler.body = self.PREFIX + CONTENT + self.SUFFIX
        return url, handler

    def _registry(self, tmp_path: Path, url: str) -> Path:
        return registry_file(tmp_path, url=url, byte_range=[len(self.PREFIX), len(CONTENT)])

    def test_only_the_slice_is_saved_even_when_the_server_sends_more(
        self, tmp_path: Path, sliced: tuple[str, type[RangeHandler]]
    ) -> None:
        url, _ = sliced
        registry = load_registry(self._registry(tmp_path, url))
        dest = tmp_path / "data"
        results = download(plan_downloads(registry, dest_root=dest))
        assert results[0].sha256 == DIGEST
        assert (dest / "demo" / "well.dlis").read_bytes() == CONTENT

    def test_an_interrupted_slice_resumes_inside_the_slice(
        self,
        tmp_path: Path,
        sliced: tuple[str, type[RangeHandler]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        url, handler = sliced
        monkeypatch.setattr(download_module, "RETRY_BACKOFF_S", 0.0)
        handler.stall_after = 60
        registry = load_registry(self._registry(tmp_path, url))
        dest = tmp_path / "data"
        download(plan_downloads(registry, dest_root=dest))
        assert (dest / "demo" / "well.dlis").read_bytes() == CONTENT

    def test_a_server_that_ignores_range_is_refused_rather_than_saved_whole(
        self, tmp_path: Path
    ) -> None:
        # file:// URLs have no Range support at all, which is the case to refuse.
        source = write_source(tmp_path, data=self.PREFIX + CONTENT + self.SUFFIX)
        config = registry_file(
            tmp_path, url=source.as_uri(), byte_range=[len(self.PREFIX), len(CONTENT)]
        )
        dest = tmp_path / "data"
        with pytest.raises(RuntimeError, match="Range"):
            download(plan_downloads(load_registry(config), dest_root=dest))
        assert not (dest / "demo" / "well.dlis").exists()

    @pytest.mark.parametrize(
        "bad", [[-1, len(CONTENT)], [0, 0], [0], "0-10", [0, len(CONTENT) + 1], [True, 3]]
    )
    def test_a_malformed_range_is_rejected(self, tmp_path: Path, bad: object) -> None:
        with pytest.raises(RegistryError, match="byte_range"):
            load_registry(registry_file(tmp_path, byte_range=bad))

    def test_the_registered_16b_slice_is_the_size_it_claims(self) -> None:
        sliced = [file for _, file in load_registry().iter_files() if file.byte_range is not None]
        assert sliced, "16B's processed image should be registered as a byte range"
        assert all(
            file.byte_range is not None and file.byte_range[1] == file.size_bytes for file in sliced
        )
