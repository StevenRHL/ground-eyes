"""Run numbers, and the work queued against them (GE-0022).

Interpreting a well is not a request-shaped piece of work. The processed 16A
image is 1.07 million rows and takes half a minute just to read, and the fitter
runs block by block after that, so an HTTP handler that did it inline would
hold a connection open for minutes and time out behind any proxy. The API
therefore takes the request, hands it here, and answers with a run number
(MVP.md section 6.7: ``POST /interpret`` then ``GET /picks/{run_id}``).

The store is in memory and the queue is a thread pool. Both are deliberate for
the MVP and both are wrong for production, which is why the seam exists: the
API depends on :class:`JobStore` and :class:`JobQueue` as types, so swapping in
Redis and a real worker process is a change here and nowhere else. What would
*not* be acceptable is pretending the limitation is not there, so
:meth:`JobStore.snapshot` exists and the service reports its own queue depth.

Jobs never raise into the queue. A failed interpretation is a ``failed`` job
carrying its error, because a client that asked for a run number is going to
come back for it and deserves to be told what happened rather than finding the
run missing.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Final

from ge_contract import UncertaintyRecord

__all__ = [
    "Job",
    "JobQueue",
    "JobStatus",
    "JobStore",
    "new_run_id",
]

log = logging.getLogger(__name__)

RUN_ID_LENGTH: Final = 12
"""Characters of a UUID's hex kept as a run number. Short enough to paste."""


class JobStatus(StrEnum):
    """Where a job has got to."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

    @property
    def finished(self) -> bool:
        return self in {JobStatus.DONE, JobStatus.FAILED}


def new_run_id() -> str:
    return uuid.uuid4().hex[:RUN_ID_LENGTH]


@dataclass(frozen=True, slots=True)
class Job:
    """One interpretation run and whatever it has produced so far."""

    run_id: str
    source: str
    """What was interpreted, in words, so a run can be identified without the request."""

    well: str = ""
    md_start_m: float | None = None
    md_stop_m: float | None = None
    """What the run read, so the image behind its picks can be fetched again.

    The records alone cannot say where they came from: a pick carries its own
    depth but not the extent of the strip it was read off, and the viewer needs
    that extent to draw the two together (GE-0023).
    """

    status: JobStatus = JobStatus.QUEUED
    created_at: dt.datetime = field(default_factory=lambda: dt.datetime.now(tz=dt.UTC))
    finished_at: dt.datetime | None = None
    records: tuple[UncertaintyRecord, ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        if self.status is JobStatus.FAILED and not self.error:
            raise ValueError("a failed job must carry the reason it failed")
        if self.records and self.status is not JobStatus.DONE:
            raise ValueError(f"a {self.status} job cannot already have records")

    @property
    def n_records(self) -> int:
        return len(self.records)


class JobStore:
    """Runs by run number. In memory, and safe to touch from the queue's threads."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(
        self,
        source: str,
        *,
        well: str = "",
        md_start_m: float | None = None,
        md_stop_m: float | None = None,
    ) -> Job:
        job = Job(
            run_id=new_run_id(),
            source=source,
            well=well,
            md_start_m=md_start_m,
            md_stop_m=md_stop_m,
        )
        with self._lock:
            self._jobs[job.run_id] = job
        return job

    def get(self, run_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(run_id)

    def update(self, run_id: str, **changes: object) -> Job:
        """Replace fields on a stored job, atomically.

        Raises if the run is unknown: a worker updating a job nobody created is
        a bug in the service, not a client error to be swallowed.
        """
        with self._lock:
            current = self._jobs.get(run_id)
            if current is None:
                raise KeyError(f"no run called {run_id!r}")
            updated = replace(current, **changes)  # type: ignore[arg-type]
            self._jobs[run_id] = updated
            return updated

    def snapshot(self) -> tuple[Job, ...]:
        """Every run, newest first. The store is small by construction."""
        with self._lock:
            return tuple(sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True))

    def count(self, status: JobStatus | None = None) -> int:
        with self._lock:
            if status is None:
                return len(self._jobs)
            return sum(1 for job in self._jobs.values() if job.status is status)


class JobQueue:
    """Runs interpretations off the request thread.

    ``workers=1`` on purpose. An interpretation holds a whole borehole image in
    memory - three gigabytes for 16A - so two at once is how the service gets
    killed by the kernel rather than how it goes faster.
    """

    def __init__(self, store: JobStore, *, workers: int = 1, inline: bool = False) -> None:
        if workers < 1:
            raise ValueError(f"a queue needs at least one worker, got {workers}")
        self.store = store
        self.inline = inline
        self._pool = None if inline else ThreadPoolExecutor(max_workers=workers)

    def submit(self, job: Job, work: Callable[[], tuple[UncertaintyRecord, ...]]) -> Job:
        """Queue ``work`` for ``job``; return the job as the client should see it now.

        With ``inline=True`` the work runs before this returns, which is what
        the tests use: a queue that finishes immediately makes the endpoint
        behaviour testable without sleeping on a thread.
        """
        if self.inline:
            self._run(job.run_id, work)
            found = self.store.get(job.run_id)
            if found is None:  # pragma: no cover - the store cannot lose a job it has
                raise KeyError(f"no run called {job.run_id!r}")
            return found
        if self._pool is None:  # pragma: no cover - set whenever inline is False
            raise RuntimeError("a non-inline queue must have a pool")
        # The future is deliberately dropped. Every outcome a caller could want
        # is already in the store under this run number, and that is what the
        # API serves; keeping futures too would give the service two places to
        # ask and two chances to disagree.
        self._pool.submit(self._run, job.run_id, work)
        return job

    def _run(self, run_id: str, work: Callable[[], tuple[UncertaintyRecord, ...]]) -> None:
        self.store.update(run_id, status=JobStatus.RUNNING)
        try:
            records = work()
        except Exception as error:  # noqa: BLE001 - a failed run is a result, not a crash
            log.exception("run %s failed", run_id)
            self.store.update(
                run_id,
                status=JobStatus.FAILED,
                error=f"{type(error).__name__}: {error}",
                finished_at=dt.datetime.now(tz=dt.UTC),
            )
            return
        self.store.update(
            run_id,
            status=JobStatus.DONE,
            records=tuple(records),
            finished_at=dt.datetime.now(tz=dt.UTC),
        )

    def shutdown(self, *, wait: bool = True) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=wait)

    def __enter__(self) -> JobQueue:
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()
