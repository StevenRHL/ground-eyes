"""Fetch the public FORGE datasets, verify them, and never re-fetch what is good.

Driven entirely by ``configs/data.yaml`` (see :mod:`dipnet.io.registry`).

    uv run python -m dipnet.io.download --list
    uv run python -m dipnet.io.download --dataset forge-16a-picks
    uv run python -m dipnet.io.download --dataset forge-16a-logs

Guardrails this implements (MVP.md section 11):

* A transfer over 2 GB logs its size before it starts, and proceeds. The
  threshold records the decision rather than gating it (GE-0046); ``--confirm``
  asks first for a human at a terminal.
* A file whose recorded digest does not match is deleted, not kept.
* A file with no recorded digest is re-hashed on every run rather than assumed
  good, and the digest is printed so it can be recorded.
"""

from __future__ import annotations

import argparse
import enum
import hashlib
import http.client
import logging
import re
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import certifi
import yaml

from dipnet.io.registry import (
    DEFAULT_REGISTRY_PATH,
    DataFile,
    Dataset,
    Registry,
    RegistryError,
    human_bytes,
    load_registry,
    repo_root,
)

__all__ = [
    "CONFIRM_THRESHOLD_BYTES",
    "ChecksumMismatchError",
    "DownloadPlan",
    "FileState",
    "Result",
    "download",
    "main",
    "plan_downloads",
    "sha256_of",
]

log = logging.getLogger(__name__)

CONFIRM_THRESHOLD_BYTES: Final = 2 * 1000**3
"""Log the size before downloading more than this in one run (MVP.md section 11: 2 GB).

Not a gate. It was an ``input()`` prompt until GE-0046 removed every rule that
needed a human to answer before work proceeded; crossing it now warns, records
the size and carries on. ``--confirm`` puts the prompt back for an interactive
run.
"""

CHUNK_BYTES: Final = 1024 * 1024
"""Read size for hashing and streaming: big enough to be fast, small enough to stream."""

_URL_SAFE: Final = "/%:@&=+$,~!*'()[]#?"
"""Characters left alone when requoting a URL.

``%`` is in the list so that requoting an already-encoded URL is a no-op: the
registry holds publisher URLs verbatim, and some arrive encoded while others
contain literal spaces.
"""

DOWNLOAD_TIMEOUT_S: Final = 120.0
"""Per-read socket timeout: a stalled transfer should fail, not hang a session."""

DOWNLOAD_ATTEMPTS: Final = 6
"""How many times to resume a transfer before giving up.

A multi-gigabyte file over a public HTTP endpoint will hit a stall sooner or
later. Starting again from zero each time is how a 6 GB download never
finishes, so a stalled read resumes from what is already on disk instead.
"""

RETRY_BACKOFF_S: Final = 3.0
"""Pause before resuming, so a server having a bad moment gets one."""

_HTTP_PARTIAL_CONTENT: Final = 206

# Line shapes `record_checksums` edits in place, so the registry keeps its comments.
_DATASET_LINE: Final = re.compile(r"^  ([\w.-]+):\s*$")
_ITEM_LINE: Final = re.compile(r"^\s*-\s")
_NAME_LINE: Final = re.compile(r"^\s*(?:-\s*)?name:\s*(.+?)\s*$")
_NULL_SHA_LINE: Final = re.compile(r"^\s*sha256:\s*null\s*$")


class ChecksumMismatchError(RuntimeError):
    """A downloaded file does not match the digest recorded in the registry."""


class FileState(enum.StrEnum):
    """What happened to one file in a run."""

    ALREADY_VERIFIED = "already verified, skipped"
    DOWNLOADED = "downloaded"
    UNVERIFIED = "already present, digest not recorded"
    PLANNED = "planned"


@dataclass(frozen=True, slots=True)
class Item:
    """One file to consider, resolved to where it will live on disk."""

    dataset: Dataset
    file: DataFile
    target: Path

    @property
    def label(self) -> str:
        return f"{self.dataset.key}/{self.file.name}"


@dataclass(frozen=True, slots=True)
class DownloadPlan:
    """What a run intends to do, before it does any of it."""

    items: tuple[Item, ...]
    to_fetch: tuple[Item, ...]

    @property
    def total_bytes(self) -> int:
        """Bytes still to transfer. Files already verified do not count."""
        return sum(item.file.size_bytes for item in self.to_fetch)

    @property
    def needs_confirmation(self) -> bool:
        return self.total_bytes > CONFIRM_THRESHOLD_BYTES


@dataclass(frozen=True, slots=True)
class Result:
    """The outcome for one file."""

    item: Item
    state: FileState
    sha256: str | None = None
    recorded: bool = False
    """Whether the registry already held this digest."""


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, streamed so size does not matter."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _needs_fetch(item: Item) -> bool:
    """Whether this file has to come over the wire.

    Absent files do. A file whose recorded digest does not match is corrupt, so
    it does too. A file with no recorded digest is left alone and re-hashed
    instead: we cannot prove it is intact, but re-pulling several GB on every
    run to learn nothing new is worse.
    """
    if not item.target.exists():
        return True
    expected = item.file.sha256
    return expected is not None and sha256_of(item.target) != expected


def plan_downloads(
    registry: Registry,
    keys: list[str] | None = None,
    *,
    include_optional: bool = False,
    dest_root: Path | None = None,
) -> DownloadPlan:
    """Resolve what to fetch. Hashes files already on disk; transfers nothing."""
    root = dest_root if dest_root is not None else repo_root() / registry.root
    items = tuple(
        Item(dataset=dataset, file=file, target=root / dataset.key / file.name)
        for dataset, file in registry.select(keys, include_optional=include_optional)
    )
    return DownloadPlan(items=items, to_fetch=tuple(i for i in items if _needs_fetch(i)))


def requote(url: str) -> str:
    """Percent-encode the unsafe characters in a URL, leaving existing escapes alone.

    The publishers' file URLs contain literal spaces (for example
    ``.../16A(78)-32 Schlumberger.zip``). ``http.client`` rejects those outright
    with "URL can't contain control characters", so they have to be encoded
    before the request is made rather than stored pre-encoded: the registry is
    also the human-readable record of where a file came from.
    """
    return urllib.parse.quote(url, safe=_URL_SAFE)


def _tls_context() -> ssl.SSLContext:
    """TLS context using certifi's root bundle.

    A stock macOS Python has no system root store that ``ssl`` can see, so
    ``urlopen`` fails on the publishers' HTTPS with CERTIFICATE_VERIFY_FAILED.
    Pointing at certifi fixes that without ever disabling verification.
    """
    return ssl.create_default_context(cafile=certifi.where())


class _TruncatedError(OSError):
    """The server sent fewer bytes than it said it would."""


def _expected_total(response: Any, offset: int) -> int | None:
    """Total size of the file, from the response headers, if it declares one."""
    content_range = response.headers.get("Content-Range")
    if content_range and "/" in content_range:
        total = content_range.rsplit("/", 1)[1].strip()
        if total.isdigit():
            return int(total)
    length = response.headers.get("Content-Length")
    if length and length.strip().isdigit():
        return offset + int(length)
    return None


def _open_stream(
    url: str, *, offset: int, byte_range: tuple[int, int] | None = None
) -> tuple[Any, bool]:
    """Open ``url``, asking to resume from ``offset``. Returns (response, resuming).

    With ``byte_range`` the request is always a Range request for the rest of
    that slice, and ``resuming`` says whether the server honoured it.
    """
    request = urllib.request.Request(requote(url))  # noqa: S310
    if byte_range is not None:
        start, length = byte_range
        request.add_header("Range", f"bytes={start + offset}-{start + length - 1}")
    elif offset:
        request.add_header("Range", f"bytes={offset}-")
    context = _tls_context() if url.startswith("https:") else None
    response = urllib.request.urlopen(  # noqa: S310
        request, timeout=DOWNLOAD_TIMEOUT_S, context=context
    )
    status = getattr(response, "status", None)
    if byte_range is not None:
        if status != _HTTP_PARTIAL_CONTENT:
            response.close()
            raise RuntimeError(
                f"{url} ignored a Range request, so the slice it holds cannot be fetched "
                "without downloading the whole file"
            )
        return response, True
    # A server that ignores Range replies 200 with the whole file; honouring
    # that as a resume would corrupt the output, so start the file again.
    return response, bool(offset) and status == _HTTP_PARTIAL_CONTENT


def _copy_at_most(source: Any, sink: Any, limit: int) -> None:
    """Copy up to ``limit`` bytes from ``source`` to ``sink``, stopping early only at EOF."""
    remaining = limit
    while remaining > 0:
        block = source.read(min(CHUNK_BYTES, remaining))
        if not block:
            return
        sink.write(block)
        remaining -= len(block)


def _fetch(url: str, target: Path, *, byte_range: tuple[int, int] | None = None) -> None:
    """Stream a URL to ``target``, resuming a part-finished transfer if there is one.

    Bytes land in a ``.part`` file and are only moved into place once the whole
    transfer completes, so an interrupted run never leaves something that looks
    like a finished file. The ``.part`` is kept between attempts: that is what
    makes resuming possible.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    last_error: Exception | None = None

    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            response, resuming = _open_stream(url, offset=offset, byte_range=byte_range)
            if offset and not resuming:
                log.info("%s: server ignored Range, restarting from zero", target.name)
                offset = 0
            if offset:
                log.info("%s: resuming at %s", target.name, human_bytes(offset))
            with response as stream, partial.open("ab" if offset else "wb") as handle:
                if byte_range is None:
                    expected = _expected_total(stream, offset)
                    shutil.copyfileobj(stream, handle, CHUNK_BYTES)
                else:
                    # Copy exactly the rest of the slice. A server is allowed to
                    # send past the end of a range it was asked for, and bytes
                    # beyond the slice would silently become part of the file.
                    expected = byte_range[1]
                    _copy_at_most(stream, handle, expected - offset)
            got = partial.stat().st_size
            if expected is not None and got < expected:
                # A server that hangs up mid-stream just looks like EOF to
                # copyfileobj. Without this check a truncated file would be
                # renamed into place and treated as complete - and for a file
                # with no recorded digest, nothing downstream would catch it.
                raise _TruncatedError(f"got {human_bytes(got)} of {human_bytes(expected)}")
        except (urllib.error.HTTPError, http.client.InvalidURL) as error:
            # A bad URL or a 4xx will not come good by trying again.
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"could not download {url}: {error}") from error
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
            # Transient: a stalled read, a reset connection, a truncated
            # stream. Keep the .part file and pick up where it stopped.
            last_error = error
            got = partial.stat().st_size if partial.exists() else 0
            log.warning(
                "%s: attempt %d/%d stopped at %s (%s); retrying",
                target.name,
                attempt,
                DOWNLOAD_ATTEMPTS,
                human_bytes(got),
                error,
            )
            if got <= offset:
                # No progress at all this time round: give the server a moment.
                time.sleep(RETRY_BACKOFF_S)
            continue
        partial.replace(target)
        return

    raise RuntimeError(
        f"could not download {url} after {DOWNLOAD_ATTEMPTS} attempts: {last_error}. "
        f"The partial file is kept at {partial.name}; re-run to carry on from there."
    )


def download(plan: DownloadPlan, *, dry_run: bool = False) -> list[Result]:
    """Carry out a plan. Returns one :class:`Result` per file considered.

    Raises :class:`ChecksumMismatchError` as soon as a file fails verification, and
    deletes that file: a corrupt download must never look like a usable one.
    """
    results: list[Result] = []
    fetching = frozenset(plan.to_fetch)
    for item in plan.items:
        expected = item.file.sha256
        if item not in fetching:
            if expected is None:  # present, but nothing to check it against
                results.append(Result(item, FileState.UNVERIFIED, sha256_of(item.target)))
                log.info("%s: already present, digest not recorded", item.label)
            else:
                results.append(Result(item, FileState.ALREADY_VERIFIED, expected, recorded=True))
                log.info("%s: already verified", item.label)
            continue
        if dry_run:
            results.append(Result(item, FileState.PLANNED))
            continue

        log.info("%s: downloading %s", item.label, human_bytes(item.file.size_bytes))
        _fetch(item.file.url, item.target, byte_range=item.file.byte_range)
        digest = sha256_of(item.target)
        if expected is not None and digest != expected:
            item.target.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"{item.label}: expected sha256 {expected}, got {digest}. "
                "The file has been removed; re-run to try again."
            )
        results.append(Result(item, FileState.DOWNLOADED, digest, recorded=expected is not None))
    return results


def _iter_file_blocks(lines: Sequence[str]) -> Iterator[tuple[str, str, range]]:
    """Walk the registry text, yielding ``(dataset key, file name, line range)``.

    Block-based rather than line-based so the edit does not depend on the order
    of keys inside a file entry.
    """
    dataset_key = ""
    starts: list[int] = []
    owners: list[str] = []
    for index, line in enumerate(lines):
        if match := _DATASET_LINE.match(line):
            dataset_key = match.group(1)
        elif _ITEM_LINE.match(line):
            starts.append(index)
            owners.append(dataset_key)
    bounds = [*starts[1:], len(lines)]
    for begin, stop, owner in zip(starts, bounds, owners, strict=True):
        block = range(begin, stop)
        names = [_NAME_LINE.match(lines[i]) for i in block]
        found = next((m for m in names if m is not None), None)
        if found is not None:
            yield owner, str(yaml.safe_load(found.group(1))), block


def record_checksums(config_path: Path, results: Sequence[Result]) -> int:
    """Write freshly computed digests back into the registry YAML.

    Edits the text line by line rather than round-tripping through
    ``yaml.safe_dump``: the registry carries explanatory comments and a
    deliberate key order that a dump would silently destroy.

    Only fills in entries that are currently ``null``. An existing digest is
    never overwritten, because that is exactly how a corrupted source would be
    laundered into the repo. Returns the number of digests written.
    """
    digests = {
        (r.item.dataset.key, r.item.file.name): r.sha256
        for r in results
        if r.sha256 is not None and not r.recorded
    }
    if not digests:
        return 0

    lines = config_path.read_text(encoding="utf-8").splitlines(keepends=True)
    written = 0
    for key, name, block in _iter_file_blocks(lines):
        digest = digests.get((key, name))
        if digest is None:
            continue
        for index in block:
            if _NULL_SHA_LINE.match(lines[index]):
                indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
                lines[index] = f'{indent}sha256: "{digest}"\n'
                written += 1
    if written:
        config_path.write_text("".join(lines), encoding="utf-8")
    return written


def _print_listing(registry: Registry) -> None:
    for dataset in registry.datasets.values():
        print(f"\n{dataset.key}  [{dataset.licence}]  {dataset.title}")
        print(f"  well {dataset.well} | {dataset.use}")
        print(f"  source: {dataset.landing_page}")
        for file in dataset.files:
            flag = "required" if file.required else "optional"
            digest = "verified" if file.sha256 else "no digest recorded"
            print(f"    - {file.name}  {human_bytes(file.size_bytes)}  ({flag}, {digest})")


def _print_plan(plan: DownloadPlan) -> None:
    fetching = frozenset(plan.to_fetch)
    print("\nPlanned download:")
    for item in plan.items:
        mark = " " if item in fetching else "*"
        print(f"  {mark} {item.label}  {human_bytes(item.file.size_bytes)}")
    print("  (* = already verified, will be skipped)")
    print(f"\nTo transfer: {human_bytes(plan.total_bytes)} across {len(plan.to_fetch)} file(s)")


def _announce_large_transfer(plan: DownloadPlan) -> None:
    """Record an over-threshold transfer and proceed (MVP.md section 11, GE-0046)."""
    log.warning(
        "This run transfers %s, over the %s threshold in MVP.md section 11. "
        "Proceeding: the threshold records the size, it does not gate the run. "
        "Pass --confirm to be asked first.",
        human_bytes(plan.total_bytes),
        human_bytes(CONFIRM_THRESHOLD_BYTES),
    )


def _confirm(plan: DownloadPlan) -> bool:
    print(
        f"\nThis run would transfer {human_bytes(plan.total_bytes)}, over the "
        f"{human_bytes(CONFIRM_THRESHOLD_BYTES)} threshold in MVP.md section 11."
    )
    return input("Proceed? [y/N] ").strip().lower() in {"y", "yes"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dipnet.io.download",
        description="Download the public FORGE datasets listed in configs/data.yaml.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument(
        "--dest", type=Path, default=None, help="destination root (default: the registry's own)"
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        metavar="KEY",
        help="dataset key, repeatable (default: all)",
    )
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--list", action="store_true", help="show the registry and exit")
    parser.add_argument("--dry-run", action="store_true", help="show the plan and exit")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="accepted and ignored: over-2 GB transfers proceed by default (GE-0046)",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="ask before transferring more than 2 GB (for an interactive run)",
    )
    parser.add_argument(
        "--record-checksums",
        action="store_true",
        help="write newly computed digests back into the config",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)

    try:
        registry = load_registry(args.config)
        if args.list:
            _print_listing(registry)
            return 0
        plan = plan_downloads(
            registry,
            args.datasets,
            include_optional=args.include_optional,
            dest_root=args.dest,
        )
    except RegistryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    _print_plan(plan)
    if args.dry_run:
        return 0
    if plan.needs_confirmation:
        if args.confirm:
            if not _confirm(plan):
                print("Cancelled: nothing downloaded.")
                return 1
        else:
            _announce_large_transfer(plan)

    try:
        results = download(plan)
    except (ChecksumMismatchError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print()
    for result in results:
        digest = f"  sha256 {result.sha256}" if result.sha256 else ""
        print(f"  {result.item.label}: {result.state}{digest}")

    unrecorded = [r for r in results if r.sha256 and not r.recorded]
    if unrecorded and args.record_checksums:
        written = record_checksums(args.config, unrecorded)
        print(f"\nRecorded {written} checksum(s) in {args.config}.")
    elif unrecorded:
        print(
            f"\n{len(unrecorded)} file(s) have no digest in the registry. Re-run with "
            "--record-checksums to store the ones printed above, then commit the config."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
