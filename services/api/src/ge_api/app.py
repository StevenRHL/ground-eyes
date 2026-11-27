"""The Ground Eyes FastAPI service (GE-0022, MVP.md section 6.7).

Four endpoints: ``POST /interpret``, ``GET /picks/{run_id}``, ``POST /review``
and ``GET /health``. Everything about the subsurface crosses the wire as
``ge_contract`` records.

The app is built by :func:`create_app` rather than defined at import time, and
takes its collaborators as arguments. That is what makes the endpoints testable
without a borehole: a test passes an inline queue and a segmenter that returns
a planted mask, and exercises the real routes. It also keeps the import cheap -
nothing here imports torch or dlisio until a run actually needs them.

**Interpretation is never done in the handler.** ``POST /interpret`` returns
202 with a run number and the client comes back to ``GET /picks/{run_id}``;
reading the 16A image alone takes half a minute (:mod:`ge_worker.jobs`).

**The service refuses to interpret without a model.** With no checkpoint
configured a run fails with a message saying exactly that, rather than falling
back to something that is not the model. ``GET /health`` reports
``model_available`` so this is visible before a client tries, and
``on_feature_threshold`` so a client can tell a tuned deployment from one
reading the same weights at an untuned half.
"""

from __future__ import annotations

import base64
import logging
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final

from dipnet.io.picks import Pick
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, status
from ge_contract import UncertaintyRecord
from ge_worker.imagery import render_strip
from ge_worker.interpret import (
    InterpretRequest,
    ModelSegmenter,
    Segmenter,
    discard_upload,
    interpret_image,
    segmenter_from,
)
from ge_worker.jobs import Job, JobQueue, JobStatus, JobStore
from ge_worker.reviews import DEFAULT_REVIEW_PATH, Decision, Review, ReviewStore

from ge_api.schemas import (
    ExpertsResponse,
    HealthResponse,
    ImageResponse,
    InterpretBody,
    PicksResponse,
    ReviewBody,
    ReviewResponse,
    RunResponse,
)

__all__ = ["Services", "create_app", "default_services"]

log = logging.getLogger(__name__)

VERSION: Final = "0.1.0"
TITLE: Final = "Ground Eyes"
UPLOAD_SUFFIX: Final = ".dlis"

UNPROCESSABLE: Final = 422
"""Starlette renamed its 422 constant and deprecated the old spelling.

Written as the number so this file does not have to care which release is
installed; 422 is the status code either way.
"""


@dataclass(frozen=True, slots=True)
class Services:
    """Everything the endpoints need, passed in rather than reached for.

    ``load_image`` is a seam as much as a setting: in production it reads a
    DLIS off disk, and in a test it returns a cropped fixture, so the routes
    can be exercised without the 4.8 GB archive they are built for.
    """

    store: JobStore
    queue: JobQueue
    reviews: ReviewStore
    segmenter: Segmenter | None
    load_image: Callable[[InterpretRequest], object]
    load_experts: Callable[[str], list[Pick]]
    """Published picks for a well. A seam for the same reason `load_image` is one."""

    @property
    def model_available(self) -> bool:
        return self.segmenter is not None

    @property
    def on_feature_threshold(self) -> float | None:
        """The threshold the served checkpoint reads its mask at, if a model is loaded.

        ``None`` covers both "no model" and a substituted segmenter, neither of
        which has an operating point to report.
        """
        return self.segmenter.threshold if isinstance(self.segmenter, ModelSegmenter) else None


def _load_experts_from_disk(well: str) -> list[Pick]:
    """The published pick log for a well. Imported lazily like everything dipnet."""
    from dipnet.io.picks import load_picks  # noqa: PLC0415

    return list(load_picks(well))


def _load_from_disk(request: InterpretRequest) -> object:
    """Read the image a request names. Imported lazily; dlisio is slow to load."""
    from dipnet.io import forge  # noqa: PLC0415
    from dipnet.io.dlis import ABSENT_VALUES, ReadOptions, read_fmi  # noqa: PLC0415

    path = request.dlis_path if request.dlis_path is not None else forge.require_processed_image()
    image = read_fmi(
        path,
        ReadOptions(image_channel="TB_IMAGE_DYNAMIC_FINAL", no_data=ABSENT_VALUES),
    )
    if request.md_start_m is not None and request.md_stop_m is not None:
        return image.crop(request.md_start_m, request.md_stop_m)
    return image


def default_services(
    *,
    checkpoint: Path | None = None,
    review_path: Path = DEFAULT_REVIEW_PATH,
    inline: bool = False,
    threshold: float | None = None,
) -> Services:
    """The wiring a deployed service uses.

    A missing or unreadable checkpoint leaves ``segmenter`` as ``None`` rather
    than raising: the service should start, report itself honestly through
    ``/health``, and refuse individual runs with a reason.

    ``threshold`` of ``None`` serves the checkpoint at whatever value it
    recorded, which for a synthetic-trained checkpoint is a value swept against
    synthetic strips. `configs/predict.yaml` records what that costs on real
    granite, so a deployment reading real FMI should say which operating point
    it means rather than inherit one measured somewhere else (GE-0033).
    """
    store = JobStore()
    segmenter: Segmenter | None = None
    if checkpoint is not None:
        try:
            segmenter = segmenter_from(checkpoint, threshold=threshold)
        except (FileNotFoundError, ValueError) as error:
            log.warning("no model loaded: %s", error)
    return Services(
        store=store,
        queue=JobQueue(store, inline=inline),
        reviews=ReviewStore(review_path),
        segmenter=segmenter,
        load_image=_load_from_disk,
        load_experts=_load_experts_from_disk,
    )


def create_app(services: Services) -> FastAPI:
    """Build the app around one set of collaborators."""
    app = FastAPI(
        title=TITLE,
        version=VERSION,
        summary="Fracture and bedding picks on borehole images, with uncertainty.",
    )

    # The handlers close over `services` rather than taking it through
    # `Depends`. FastAPI resolves annotations against module globals, so a
    # dependency alias declared in here is invisible to it and the parameter
    # silently becomes a query field - which is exactly what happened. The
    # seam this file needs is `create_app(services)`, and that is already it.

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=VERSION,
            model_available=services.model_available,
            on_feature_threshold=services.on_feature_threshold,
            runs=services.store.count(),
            queued=services.store.count(JobStatus.QUEUED) + services.store.count(JobStatus.RUNNING),
        )

    @app.post(
        "/interpret",
        response_model=RunResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["picks"],
    )
    def interpret(body: InterpretBody) -> RunResponse:
        """Queue an interval of a known well. Returns a run number immediately."""
        request = InterpretRequest(
            well=body.well, md_start_m=body.md_start_m, md_stop_m=body.md_stop_m
        )
        return _queue(services, request)

    @app.post(
        "/interpret/upload",
        response_model=RunResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["picks"],
    )
    async def interpret_upload(
        well: Annotated[str, Form(description="Well name the file belongs to.")],
        file: Annotated[UploadFile, File(description="A DLIS image log.")],
    ) -> RunResponse:
        """The upload half of ``POST /interpret``: a DLIS file in, a run number out.

        Kept on its own path rather than overloaded onto ``/interpret``.
        FastAPI cannot accept a JSON body and a multipart form on one operation
        without the schema claiming both are optional, which would let a client
        send neither and get a 202 for a run that cannot start.
        """
        payload = await file.read()
        if not payload:
            raise HTTPException(
                status_code=UNPROCESSABLE,
                detail="the uploaded file is empty",
            )
        # Written to a real file because `dlisio` opens paths, not streams, and
        # kept past this block on purpose: the run reads it on another thread
        # and deletes it when it finishes, either way (`discard_upload`).
        descriptor, name = tempfile.mkstemp(suffix=UPLOAD_SUFFIX)
        with os.fdopen(descriptor, "wb") as sink:
            sink.write(payload)
        return _queue(services, InterpretRequest(well=well, dlis_path=Path(name), temporary=True))

    @app.get(
        "/picks/{run_id}",
        response_model=PicksResponse,
        tags=["picks"],
    )
    def picks(run_id: str, response: Response) -> PicksResponse:
        """A run's picks. 404 if the run is unknown; 202 while it is still going."""
        job = services.store.get(run_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"no run called {run_id!r}"
            )
        if not job.status.finished:
            response.status_code = status.HTTP_202_ACCEPTED
        return PicksResponse(
            run_id=job.run_id,
            status=job.status.value,
            source=job.source,
            n_records=job.n_records,
            error=job.error,
            records=list(job.records),
        )

    @app.get("/image/{run_id}", response_model=ImageResponse, tags=["picks"])
    def image(run_id: str) -> ImageResponse:
        """The strip a run read, rendered, with the extent needed to draw on it."""
        job = services.store.get(run_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"no run called {run_id!r}"
            )
        request = InterpretRequest(
            well=job.well or "unknown",
            md_start_m=job.md_start_m,
            md_stop_m=job.md_stop_m,
        )
        strip = render_strip(services.load_image(request))  # type: ignore[arg-type]
        return ImageResponse(
            run_id=job.run_id,
            well=job.well,
            md_start_m=strip.md_start_m,
            md_stop_m=strip.md_stop_m,
            azimuth_start_deg=strip.azimuth_start_deg,
            azimuth_stop_deg=strip.azimuth_stop_deg,
            n_rows=strip.n_rows,
            n_columns=strip.n_columns,
            hole_diameter_m=strip.hole_diameter_m,
            png_base64=base64.b64encode(strip.png).decode("ascii"),
        )

    @app.get("/experts/{well}", response_model=ExpertsResponse, tags=["picks"])
    def experts(
        well: str,
        md_start_m: float | None = None,
        md_stop_m: float | None = None,
    ) -> ExpertsResponse:
        """Published picks for a well, so a client can compare without the log."""
        try:
            picks = services.load_experts(well)
        except (FileNotFoundError, KeyError, ValueError) as error:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"no published picks for {well!r}: {error}",
            ) from error
        inside = [
            pick
            for pick in picks
            if (md_start_m is None or pick.md_m >= md_start_m)
            and (md_stop_m is None or pick.md_m <= md_stop_m)
        ]
        return ExpertsResponse(
            well=well,
            md_start_m=md_start_m,
            md_stop_m=md_stop_m,
            records=[pick.as_record(source="expert", version=VERSION) for pick in inside],
        )

    @app.post(
        "/review",
        response_model=ReviewResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["review"],
    )
    def review(body: ReviewBody) -> ReviewResponse:
        """Record a verdict on a pick, to be used as training data later."""
        if services.store.get(body.run_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"no run called {body.run_id!r} to review",
            )
        stored = services.reviews.append(
            Review(
                run_id=body.run_id,
                md_m=body.md_m,
                decision=Decision(body.decision),
                corrected=body.corrected,
                note=body.note,
                reviewer=body.reviewer,
            )
        )
        at = stored.at
        return ReviewResponse(
            run_id=stored.run_id,
            md_m=stored.md_m,
            decision=body.decision,
            stored_at=at.isoformat() if at is not None else "",
            n_reviews_for_run=len(services.reviews.for_run(stored.run_id)),
        )

    return app


def _queue(services: Services, request: InterpretRequest) -> RunResponse:
    """Create the run and hand the work to the queue."""
    job = services.store.create(
        request.description,
        well=request.well,
        md_start_m=request.md_start_m,
        md_stop_m=request.md_stop_m,
    )
    queued = services.queue.submit(job, lambda: _work(services, request))
    return _as_run(queued)


def _work(services: Services, request: InterpretRequest) -> tuple[UncertaintyRecord, ...]:
    """The run itself, on the queue's thread rather than the request's."""
    try:
        if services.segmenter is None:
            raise FileNotFoundError(
                "no model checkpoint is configured, so this service cannot interpret "
                "anything. Train one with `uv run python -m dipnet.model.train` and "
                "point GROUND_EYES_CHECKPOINT at it."
            )
        image = services.load_image(request)
        return interpret_image(image, services.segmenter, well=request.well)  # type: ignore[arg-type]
    finally:
        discard_upload(request)


def _as_run(job: Job) -> RunResponse:
    return RunResponse(
        run_id=job.run_id,
        status=job.status.value,
        source=job.source,
        n_records=job.n_records,
        error=job.error,
    )
