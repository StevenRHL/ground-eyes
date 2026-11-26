"""The serving entry point (GE-0024).

:mod:`ge_api.server` is the one place that turns an environment into a running
service, so these tests are about the conversion rather than the endpoints -
those are `test_api.py`'s job.

The value worth protecting is that a misconfiguration is *visible*. A blank
``GROUND_EYES_CHECKPOINT`` must read as "no model" and not as ``Path(".")``, a
nonsense log level must not stop a container from starting, and a service with
no weights must come up and say so through ``/health`` instead of crash-looping
where only the orchestrator can see it.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from dipnet.io.dlis import DlisError, FmiImage
from dipnet.io.fixtures import IMAGE_WINDOW_M
from fastapi.testclient import TestClient
from ge_api.server import (
    CHECKPOINT_ENV,
    DEFAULT_HOST,
    DEFAULT_LOG_LEVEL,
    DEFAULT_PORT,
    FIXTURE_SOURCE,
    FORGE_SOURCE,
    IMAGE_SOURCE_ENV,
    LOG_LEVEL_ENV,
    PORT_ENV,
    REVIEW_PATH_ENV,
    THRESHOLD_ENV,
    ServerSettings,
    _fixture_experts,
    _fixture_image,
    build,
    settings_from_env,
)
from ge_worker.interpret import InterpretRequest
from ge_worker.reviews import DEFAULT_REVIEW_PATH

OK = 200
WELL = "16A(78)-32"


class TestSettingsFromEnv:
    def test_an_empty_environment_is_all_defaults(self) -> None:
        assert settings_from_env({}) == ServerSettings(
            checkpoint=None,
            threshold=None,
            review_path=DEFAULT_REVIEW_PATH,
            image_source=FORGE_SOURCE,
            host=DEFAULT_HOST,
            port=DEFAULT_PORT,
            log_level=DEFAULT_LOG_LEVEL,
        )

    def test_a_blank_checkpoint_is_no_checkpoint(self) -> None:
        # compose writes `GROUND_EYES_CHECKPOINT: ${GROUND_EYES_CHECKPOINT:-}`,
        # which hands the container "". Path("") is Path("."), a directory that
        # exists - so a blank would otherwise read as a configured checkpoint
        # and fail much further from here.
        assert settings_from_env({CHECKPOINT_ENV: ""}).checkpoint is None
        assert settings_from_env({CHECKPOINT_ENV: "   "}).checkpoint is None

    def test_a_checkpoint_is_read_as_a_path(self) -> None:
        settings = settings_from_env({CHECKPOINT_ENV: "/models/dipnet-synthetic.pt"})
        assert settings.checkpoint == Path("/models/dipnet-synthetic.pt")

    def test_the_threshold_is_read_as_a_number(self) -> None:
        assert settings_from_env({THRESHOLD_ENV: "0.9995"}).threshold == pytest.approx(0.9995)

    def test_an_unreadable_threshold_is_ignored_rather_than_fatal(self) -> None:
        assert settings_from_env({THRESHOLD_ENV: "nine"}).threshold is None

    def test_the_port_is_read_as_a_whole_number(self) -> None:
        assert settings_from_env({PORT_ENV: "9000"}).port == 9000  # noqa: PLR2004

    def test_an_unreadable_port_falls_back(self) -> None:
        assert settings_from_env({PORT_ENV: "eighty"}).port == DEFAULT_PORT

    def test_an_unknown_log_level_falls_back_instead_of_raising(self) -> None:
        # A container that will not start because of a typo in a log level is a
        # worse outcome than one that starts at info and says why.
        assert settings_from_env({LOG_LEVEL_ENV: "chatty"}).log_level == DEFAULT_LOG_LEVEL

    def test_an_unknown_image_source_falls_back_to_the_archive(self) -> None:
        assert settings_from_env({IMAGE_SOURCE_ENV: "elsewhere"}).image_source == FORGE_SOURCE

    def test_the_fixture_source_is_recognised_case_insensitively(self) -> None:
        assert settings_from_env({IMAGE_SOURCE_ENV: "Fixture"}).image_source == FIXTURE_SOURCE

    def test_the_review_path_is_read(self, tmp_path: Path) -> None:
        target = tmp_path / "reviews.jsonl"
        assert settings_from_env({REVIEW_PATH_ENV: str(target)}).review_path == target


class TestBuild:
    def test_an_unconfigured_service_starts_and_says_it_has_no_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        for name in (CHECKPOINT_ENV, THRESHOLD_ENV, IMAGE_SOURCE_ENV, LOG_LEVEL_ENV):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv(REVIEW_PATH_ENV, str(tmp_path / "reviews.jsonl"))

        client = TestClient(build())
        response = client.get("/health")

        assert response.status_code == OK
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_available"] is False
        assert body["on_feature_threshold"] is None

    def test_a_checkpoint_that_is_not_there_does_not_stop_the_service(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The orchestrator restarting a container forever is the failure mode
        # this avoids: the service is up, and /health is where the bad news is.
        monkeypatch.setenv(CHECKPOINT_ENV, str(tmp_path / "nothing.pt"))
        monkeypatch.setenv(REVIEW_PATH_ENV, str(tmp_path / "reviews.jsonl"))

        client = TestClient(build())

        assert client.get("/health").json()["model_available"] is False


class TestTheFixtureImageSource:
    """What `GE_IMAGE_SOURCE=fixture` serves, and what it refuses."""

    def test_it_returns_the_committed_window(self) -> None:
        start, stop = IMAGE_WINDOW_M
        image = cast(
            "FmiImage",
            _fixture_image(
                InterpretRequest(well=WELL, md_start_m=start + 1.0, md_stop_m=stop - 1.0)
            ),
        )

        assert image.image.shape[1] == 360  # noqa: PLR2004
        assert image.depth_m.min() >= start

    def test_a_request_outside_the_window_is_refused_with_a_reason(self) -> None:
        # Honest failure: the container holds five metres and says so, rather
        # than returning the wrong five metres.
        with pytest.raises(DlisError):
            _fixture_image(InterpretRequest(well=WELL, md_start_m=1000.0, md_stop_m=1005.0))

    def test_the_experts_are_the_committed_picks(self) -> None:
        assert len(_fixture_experts(WELL)) > 0

    def test_an_unknown_well_is_a_key_error_the_route_turns_into_404(self) -> None:
        with pytest.raises(KeyError):
            _fixture_experts("16B(78)-32")
