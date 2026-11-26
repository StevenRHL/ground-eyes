"""Serving the Ground Eyes API (GE-0024).

    ge-api                                                   # what the image runs
    uvicorn --factory ge_api.server:build --host 0.0.0.0     # the same app, by hand

:mod:`ge_api.app` deliberately has no module-level ``app``: ``create_app(services)``
is the seam its endpoint tests drive, and an app built at import time would read a
checkpoint before anything had asked it to, so every test collection would pay for
torch. A server still needs one import-time name, so this module is it, and the
environment is read here rather than reached for inside an endpoint.

``GROUND_EYES_CHECKPOINT`` keeps its older spelling while everything new takes the
``GE_`` prefix. That is not a slip: :mod:`ge_api.app` and :mod:`ge_worker.interpret`
already tell the operator to set that exact name, and renaming it would make both
messages lie. GE-0022 named it and left it for "whoever wires the deployment"; this
is that.

**An empty string counts as unset.** ``GROUND_EYES_CHECKPOINT: ${GROUND_EYES_CHECKPOINT:-}``
in a compose file hands the container ``""``, and ``Path("")`` is ``Path(".")`` -
a directory that exists, which would be reported as a configured checkpoint and
then fail far from here.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import uvicorn
from dipnet.io.picks import Pick
from fastapi import FastAPI
from ge_worker.interpret import InterpretRequest
from ge_worker.reviews import DEFAULT_REVIEW_PATH

from ge_api.app import Services, create_app, default_services

__all__ = ["ServerSettings", "build", "main", "settings_from_env"]

log = logging.getLogger(__name__)

CHECKPOINT_ENV: Final = "GROUND_EYES_CHECKPOINT"
REVIEW_PATH_ENV: Final = "GE_REVIEW_PATH"
THRESHOLD_ENV: Final = "GE_ON_FEATURE_THRESHOLD"
IMAGE_SOURCE_ENV: Final = "GE_IMAGE_SOURCE"
HOST_ENV: Final = "GE_API_HOST"
PORT_ENV: Final = "GE_API_PORT"
LOG_LEVEL_ENV: Final = "GE_LOG_LEVEL"

FORGE_SOURCE: Final = "forge"
FIXTURE_SOURCE: Final = "fixture"
IMAGE_SOURCES: Final = frozenset({FORGE_SOURCE, FIXTURE_SOURCE})

DEFAULT_HOST: Final = "0.0.0.0"  # noqa: S104
"""Every interface, because a container publishes a port rather than exposing one."""

DEFAULT_PORT: Final = 8000
DEFAULT_LOG_LEVEL: Final = "info"
LOG_LEVELS: Final = frozenset({"critical", "error", "warning", "info", "debug", "trace"})


@dataclass(frozen=True, slots=True)
class ServerSettings:
    """Everything a deployment may vary, and nothing else."""

    checkpoint: Path | None = None
    threshold: float | None = None
    """``None`` means "whatever the checkpoint recorded" (:mod:`ge_worker.interpret`)."""

    review_path: Path = DEFAULT_REVIEW_PATH
    image_source: str = FORGE_SOURCE
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    log_level: str = DEFAULT_LOG_LEVEL


def settings_from_env(environ: Mapping[str, str]) -> ServerSettings:
    """Read the settings off a mapping, so a test never has to touch ``os.environ``.

    Bad values warn and fall back rather than raising. A container that will not
    start because of a typo in a log level is a worse outcome than one that starts
    at ``info`` and says why in its first line.
    """
    checkpoint = environ.get(CHECKPOINT_ENV, "").strip()
    reviews = environ.get(REVIEW_PATH_ENV, "").strip()
    source = environ.get(IMAGE_SOURCE_ENV, "").strip().lower()
    if source and source not in IMAGE_SOURCES:
        log.warning(
            "%s=%r is not one of %s; using %s",
            IMAGE_SOURCE_ENV,
            source,
            sorted(IMAGE_SOURCES),
            FORGE_SOURCE,
        )
        source = ""
    level = environ.get(LOG_LEVEL_ENV, "").strip().lower()
    if level and level not in LOG_LEVELS:
        log.warning("%s=%r is not a log level; using %s", LOG_LEVEL_ENV, level, DEFAULT_LOG_LEVEL)
        level = ""
    return ServerSettings(
        checkpoint=Path(checkpoint) if checkpoint else None,
        threshold=_float_or_none(environ.get(THRESHOLD_ENV, ""), THRESHOLD_ENV),
        review_path=Path(reviews) if reviews else DEFAULT_REVIEW_PATH,
        image_source=source or FORGE_SOURCE,
        host=environ.get(HOST_ENV, "").strip() or DEFAULT_HOST,
        port=_int_or_default(environ.get(PORT_ENV, ""), PORT_ENV, DEFAULT_PORT),
        log_level=level or DEFAULT_LOG_LEVEL,
    )


def _float_or_none(raw: str, name: str) -> float | None:
    """A float, or ``None`` for unset. An unreadable value warns and is unset."""
    text = raw.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        log.warning("%s=%r is not a number; ignoring it", name, text)
        return None


def _int_or_default(raw: str, name: str, fallback: int) -> int:
    text = raw.strip()
    if not text:
        return fallback
    try:
        return int(text)
    except ValueError:
        log.warning("%s=%r is not a whole number; using %d", name, text, fallback)
        return fallback


def _fixture_image(request: InterpretRequest) -> object:
    """The committed five metres of real 16A, so the stack runs without the archive.

    ``.dockerignore`` keeps ``data/`` out of the build context, so a container has
    no FORGE download and :func:`dipnet.io.forge.require_processed_image` cannot
    work in one. The GE-0011 fixture can: it is 1.3 MB, it is in the image, and it
    is real FORGE pixels through the real reader's output type rather than an
    invented image. Five metres is all it is, and the service says so at startup.
    """
    from dipnet.io.fixtures import load_image_fixture  # noqa: PLC0415

    image = load_image_fixture()
    if request.md_start_m is not None and request.md_stop_m is not None:
        return image.crop(request.md_start_m, request.md_stop_m)
    return image


def _fixture_experts(well: str) -> list[Pick]:
    """The committed picks for that window, through the real loader."""
    from dipnet.io.fixtures import load_window_picks  # noqa: PLC0415

    picks = load_window_picks()
    if well != picks.well:
        raise KeyError(f"the committed window holds picks for {picks.well!r}, not {well!r}")
    return list(picks)


def services_for(settings: ServerSettings) -> Services:
    """Wire the service, including whichever image seam the deployment chose."""
    services = default_services(
        checkpoint=settings.checkpoint,
        review_path=settings.review_path,
        threshold=settings.threshold,
    )
    if settings.image_source == FIXTURE_SOURCE:
        return replace(services, load_image=_fixture_image, load_experts=_fixture_experts)
    return services


def build() -> FastAPI:
    """The ASGI app, wired from the environment. What ``--factory`` calls."""
    settings = settings_from_env(os.environ)
    logging.basicConfig(
        level=settings.log_level.upper() if settings.log_level != "trace" else "DEBUG",
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    if settings.checkpoint is None:
        log.warning(
            "%s is not set, so this service will start and refuse every run. Train a "
            "checkpoint with `uv run python -m dipnet.model.train` and point %s at it.",
            CHECKPOINT_ENV,
            CHECKPOINT_ENV,
        )
    if settings.image_source == FIXTURE_SOURCE:
        from dipnet.io.fixtures import IMAGE_WINDOW_M  # noqa: PLC0415

        log.warning(
            "serving the committed %.0f-%.0f m CI fixture rather than the FORGE archive: "
            "this demonstrates the whole path on five metres of real 16A, and a run here "
            "says nothing about the rest of the well",
            *IMAGE_WINDOW_M,
        )
    return create_app(services_for(settings))


def main() -> int:
    """The ``ge-api`` console script."""
    settings = settings_from_env(os.environ)
    uvicorn.run(
        build(),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
