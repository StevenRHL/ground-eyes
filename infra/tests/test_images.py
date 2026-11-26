"""GE-0024's criteria, as tests over the image and compose files.

These read the files; they never start a container. A Docker daemon exists in
exactly one CI job (`images`, pull requests only), so anything asserted by
running an image is asserted nowhere most of the time. What can be held here is
the shape of the thing that gets run - which is what actually regressed before:
three `CMD`s that printed a sentence and exited sat in a published image for
two tickets after the packages they stood in for had landed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DOCKERFILE: Final = REPO_ROOT / "infra" / "docker" / "Dockerfile"
COMPOSE: Final = REPO_ROOT / "infra" / "compose.yaml"
DOCKERIGNORE: Final = REPO_ROOT / ".dockerignore"
TARGETS: Final = ("api", "worker", "viewer")


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    return loaded


def stage_body(dockerfile: str, target: str) -> str:
    """Everything from `FROM base AS <target>` to the next `FROM`, or the end."""
    start = dockerfile.index(f"FROM base AS {target}")
    rest = dockerfile[start + 1 :]
    end = rest.find("\nFROM ")
    return rest if end == -1 else rest[:end]


class TestTheImagesRunSomething:
    """Criterion 1: real CMDs, replacing the `import …; print(…)` placeholders."""

    @pytest.mark.parametrize("target", TARGETS)
    def test_no_stage_still_prints_and_exits(self, dockerfile: str, target: str) -> None:
        body = stage_body(dockerfile, target)
        command = body[body.index("CMD") :]
        assert "print(" not in command, f"{target} still runs the GE-0004 placeholder"
        assert "placeholder" not in command.lower()

    def test_the_api_runs_its_console_script(self, dockerfile: str) -> None:
        # `ge-api` is `ge_api.server:main`; the alternative spelling a reader
        # might reach for is uvicorn with --factory, which must stay a factory
        # because ge_api.app has no module-level app to point at.
        command = stage_body(dockerfile, "api")
        assert 'CMD ["ge-api"]' in command or "--factory" in command

    def test_the_viewer_runs_streamlit_against_a_file_that_exists(self, dockerfile: str) -> None:
        command = stage_body(dockerfile, "viewer")
        assert "streamlit" in command and "run" in command
        match = re.search(r"\"(/app/[^\"]+\.py)\"", command)
        assert match is not None, "the viewer CMD names no application file"
        inside_image = match.group(1).removeprefix("/app/")
        assert (REPO_ROOT / inside_image).is_file(), f"{inside_image} is not in the repository"

    @pytest.mark.parametrize("target", TARGETS)
    def test_every_stage_drops_to_the_unprivileged_user(self, dockerfile: str, target: str) -> None:
        body = stage_body(dockerfile, target)
        assert "USER ground" in body
        assert body.index("USER ground") < body.index("CMD")

    def test_the_api_can_write_its_reviews(self, dockerfile: str) -> None:
        # ReviewStore.append mkdirs under a relative path, so /app/outputs - and
        # /app belongs to root while the process is uid 10001. Without the chown
        # the first POST /review is a 500.
        body = stage_body(dockerfile, "api")
        assert "chown" in body and "/app/outputs" in body


class TestTheBuildContext:
    """Criterion 5: CI's build and a laptop's build are the same image."""

    def test_weights_are_not_baked_in(self) -> None:
        lines = {
            line.strip()
            for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }
        assert "models" in lines, (
            "models/ is gitignored, so a CI build has no weights and a laptop build has "
            "170 MB of them - the two would not be the same image"
        )

    def test_the_committed_window_is_still_in_the_context(self) -> None:
        # GE_IMAGE_SOURCE=fixture serves this file, which is how `docker compose
        # up` interprets real rock without the 13 GB archive.
        fixture = REPO_ROOT / "modules" / "dipnet" / "tests" / "fixtures" / "16a_image_window.npz"
        assert fixture.is_file()
        ignored = DOCKERIGNORE.read_text(encoding="utf-8")
        assert "tests/fixtures" not in ignored
        assert "\nmodules" not in ignored


class TestTheStack:
    """Criteria 2 and 3: the healthcheck is on and the services wait for it."""

    def test_every_service_builds_a_target_the_dockerfile_defines(
        self, compose: dict[str, Any], dockerfile: str
    ) -> None:
        for name, service in compose["services"].items():
            target = service["build"]["target"]
            assert f"FROM base AS {target}" in dockerfile, f"{name} builds a stage that is gone"

    def test_the_api_healthcheck_is_enabled_and_asks_the_service(
        self, compose: dict[str, Any]
    ) -> None:
        check = compose["services"]["api"]["healthcheck"]
        command = " ".join(check["test"])
        assert "python" in command, "the slim image has no curl"
        assert "/health" in command
        assert "127.0.0.1" in command, "localhost can resolve to ::1 before IPv4"
        assert check["start_period"], "loading torch takes longer than one interval"

    @pytest.mark.parametrize("name", ["worker", "viewer"])
    def test_dependents_wait_for_the_api_to_be_healthy(
        self, compose: dict[str, Any], name: str
    ) -> None:
        # The viewer calls /health as its first act and will not retry until
        # someone reloads the page, so "started" is not good enough.
        assert compose["services"][name]["depends_on"]["api"]["condition"] == "service_healthy"

    def test_the_published_ports_match_what_the_image_exposes(
        self, compose: dict[str, Any], dockerfile: str
    ) -> None:
        for name, port in (("api", 8000), ("viewer", 8501)):
            assert f"{port}:{port}" in compose["services"][name]["ports"]
            assert f"EXPOSE {port}" in stage_body(dockerfile, name)

    def test_weights_arrive_at_runtime_and_read_only(self, compose: dict[str, Any]) -> None:
        assert "../models:/models:ro" in compose["services"]["api"]["volumes"]

    def test_the_viewer_is_told_where_the_api_is(self, compose: dict[str, Any]) -> None:
        # ge_viewer.app.api_base_url reads this; inside the network the api is a
        # hostname and the viewer's localhost default would reach only itself.
        assert compose["services"]["viewer"]["environment"]["GE_API_URL"] == "http://api:8000"

    def test_the_operating_point_is_stated_rather_than_inherited(
        self, compose: dict[str, Any]
    ) -> None:
        # A synthetic-trained checkpoint carries 0.93, which GE-0033 measured on
        # real granite at F1 0.054 against 0.273 at the value configs/predict.yaml
        # records. A demo must not quietly ship at the wrong one.
        for name in ("api", "worker"):
            assert "GE_ON_FEATURE_THRESHOLD" in compose["services"][name]["environment"]

    def test_the_worker_does_not_restart_its_one_shot(self, compose: dict[str, Any]) -> None:
        assert compose["services"]["worker"]["restart"] == "no"
