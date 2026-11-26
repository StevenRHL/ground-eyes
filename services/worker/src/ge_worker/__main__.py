"""Interpret one interval and write the records to a file (GE-0024).

    python -m ge_worker

MVP.md section 5 gives ``services/worker`` "background jobs (inference on long
wells)", and this is that job in its smallest honest form: read an interval,
segment it, fit it, write contract records as JSON Lines, exit.

**It is not a queue consumer, and the compose file says so too.**
:class:`ge_worker.jobs.JobQueue` holds a ``ThreadPoolExecutor`` inside the API's
own process and :class:`~ge_worker.jobs.JobStore` is a dictionary, so a second
container cannot see either - that is the design ADR 0004 leans on, and an
out-of-process queue means a shared store, which is a change to
:mod:`ge_worker.jobs` and a ticket of its own. What a separate container *can*
do is the thing the in-process queue is bad at: a long run that must not hold an
HTTP worker and several gigabytes for its duration.

So in ``docker compose ps`` this container reports ``Exited (0)``. That is the
job finishing, not the job crashing.

Configured entirely by environment, because that is what a compose service can
set::

    GROUND_EYES_CHECKPOINT   weights to serve; without it this exits non-zero
    GE_ON_FEATURE_THRESHOLD  the operating point (configs/predict.yaml)
    GE_IMAGE_SOURCE          `forge` (the archive) or `fixture` (the committed 5 m)
    GE_WORKER_WELL           which well, default 16A(78)-32
    GE_WORKER_MD_START_M     interval start; unset means "do nothing and say so"
    GE_WORKER_MD_STOP_M      interval stop
    GE_WORKER_OUT            where to write, default outputs/worker/records.jsonl
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from ge_worker.interpret import InterpretRequest, interpret_image, segmenter_from

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.io.dlis import FmiImage

__all__ = ["BatchSettings", "main", "settings_from_env"]

log = logging.getLogger(__name__)

CHECKPOINT_ENV: Final = "GROUND_EYES_CHECKPOINT"
THRESHOLD_ENV: Final = "GE_ON_FEATURE_THRESHOLD"
IMAGE_SOURCE_ENV: Final = "GE_IMAGE_SOURCE"
WELL_ENV: Final = "GE_WORKER_WELL"
MD_START_ENV: Final = "GE_WORKER_MD_START_M"
MD_STOP_ENV: Final = "GE_WORKER_MD_STOP_M"
OUT_ENV: Final = "GE_WORKER_OUT"
LOG_LEVEL_ENV: Final = "GE_LOG_LEVEL"

DEFAULT_WELL: Final = "16A(78)-32"
DEFAULT_OUT: Final = Path("outputs") / "worker" / "records.jsonl"


@dataclass(frozen=True, slots=True)
class BatchSettings:
    """One batch run's configuration."""

    checkpoint: Path | None = None
    threshold: float | None = None
    image_source: str = "forge"
    well: str = DEFAULT_WELL
    md_start_m: float | None = None
    md_stop_m: float | None = None
    out: Path = DEFAULT_OUT

    @property
    def has_interval(self) -> bool:
        return self.md_start_m is not None and self.md_stop_m is not None


def settings_from_env(environ: Mapping[str, str]) -> BatchSettings:
    """Read the settings off a mapping. An empty string is unset, as in ``ge_api``."""
    checkpoint = environ.get(CHECKPOINT_ENV, "").strip()
    out = environ.get(OUT_ENV, "").strip()
    return BatchSettings(
        checkpoint=Path(checkpoint) if checkpoint else None,
        threshold=_float_or_none(environ.get(THRESHOLD_ENV, "")),
        image_source=environ.get(IMAGE_SOURCE_ENV, "").strip().lower() or "forge",
        well=environ.get(WELL_ENV, "").strip() or DEFAULT_WELL,
        md_start_m=_float_or_none(environ.get(MD_START_ENV, "")),
        md_stop_m=_float_or_none(environ.get(MD_STOP_ENV, "")),
        out=Path(out) if out else DEFAULT_OUT,
    )


def _float_or_none(raw: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        log.warning("%r is not a number; ignoring it", text)
        return None


def load_image(settings: BatchSettings, md_start_m: float, md_stop_m: float) -> FmiImage:
    """The image this run reads, from whichever source the deployment chose.

    Imports are lazy for the reason the API's are: dlisio and torch are slow to
    load and a container that has no work to do should not pay for them.
    """
    if settings.image_source == "fixture":
        from dipnet.io.fixtures import load_image_fixture  # noqa: PLC0415

        return load_image_fixture().crop(md_start_m, md_stop_m)

    from dipnet.io import forge  # noqa: PLC0415
    from dipnet.io.dlis import ABSENT_VALUES, ReadOptions, read_fmi  # noqa: PLC0415

    image = read_fmi(
        forge.require_processed_image(),
        ReadOptions(image_channel="TB_IMAGE_DYNAMIC_FINAL", no_data=ABSENT_VALUES),
    )
    return image.crop(md_start_m, md_stop_m)


def main() -> int:
    """Run one interval, or explain why there is nothing to run."""
    logging.basicConfig(
        level=os.environ.get(LOG_LEVEL_ENV, "info").strip().upper() or "INFO",
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = settings_from_env(os.environ)

    if not settings.has_interval:
        log.info(
            "no interval configured, so there is nothing to interpret. Set %s and %s "
            "to run one; this container exits 0 because having no work is not a failure.",
            MD_START_ENV,
            MD_STOP_ENV,
        )
        return 0

    try:
        segmenter = segmenter_from(settings.checkpoint, threshold=settings.threshold)
    except (FileNotFoundError, ValueError) as error:
        log.error("%s", error)  # noqa: TRY400
        return 1

    # Built for its validation: an empty or reversed interval is refused here
    # rather than part-way through a read.
    request = InterpretRequest(
        well=settings.well,
        md_start_m=settings.md_start_m,
        md_stop_m=settings.md_stop_m,
    )
    assert request.md_start_m is not None  # noqa: S101 - has_interval checked it
    assert request.md_stop_m is not None  # noqa: S101
    image = load_image(settings, request.md_start_m, request.md_stop_m)
    records = interpret_image(image, segmenter, well=settings.well)

    settings.out.parent.mkdir(parents=True, exist_ok=True)
    with settings.out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")
    log.info("%d record(s) written to %s", len(records), settings.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
