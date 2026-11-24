"""Endpoint tests for the Ground Eyes API (GE-0022).

Every test drives the real routes through FastAPI's test client. What is
substituted is only the two things a borehole would otherwise be needed for: the
queue runs inline, so a run finishes before the response does and the endpoint
behaviour is testable without sleeping on a thread, and the segmenter returns a
planted mask instead of consulting a network.

The image is the committed 5 m crop of the real 16A log
(:func:`dipnet.io.fixtures.load_image_fixture`), so what the fitter and the
contract see here is shaped like the real thing - 360 one-degree columns, half
of them pad gap - rather than something invented to make a test pass.

Two behaviours here are the ones worth protecting:

* a run with no model **fails with a reason** and does not quietly fall back to
  something that is not the model;
* a review is refused for a run that does not exist, so the store cannot fill
  with judgements about nothing.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from dipnet.io.dlis import FmiImage
from dipnet.io.fixtures import load_image_fixture
from dipnet.io.picks import Pick
from fastapi.testclient import TestClient
from ge_api import Services, create_app
from ge_contract import UncertaintyRecord
from ge_worker.interpret import ModelSegmenter, Segmenter
from ge_worker.jobs import JobQueue, JobStatus, JobStore
from ge_worker.reviews import ReviewStore

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.model.unet import DipNet

WELL = "16A(78)-32"
OK = 200
ACCEPTED = 202
CREATED = 201
NOT_FOUND = 404
UNPROCESSABLE = 422
BAND_ROWS = 6
FULL_TURN_COLUMNS = 360
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
N_EXPERT_PICKS = 2
"""How many picks `expert_picks` plants inside the fixture's depth range."""
"""Rows of the planted band. Thick enough that the fitter has inliers to work with."""


def planted_segmenter(image: FmiImage) -> np.ndarray:
    """Mark a horizontal band across the measured part of the strip.

    A flat plane is the one shape a sinusoid fitter must find exactly, so a
    test that gets picks back has exercised the whole path rather than got
    lucky.
    """
    mask = np.zeros(image.image.shape, dtype=np.int16)
    middle = image.image.shape[0] // 2
    mask[middle : middle + BAND_ROWS, :] = 2  # conductive_fracture
    mask[~image.pad_mask] = 0
    return mask


def empty_segmenter(image: FmiImage) -> np.ndarray:
    return np.zeros(image.image.shape, dtype=np.int16)


def expert_picks(well: str) -> list[Pick]:
    """A couple of published picks inside the fixture's depth range."""
    if well != WELL:
        raise KeyError(well)
    return [
        Pick(
            well=WELL,
            md_m=depth,
            dip_deg=50.0,
            azimuth_deg=120.0,
            label="Conductive fracture",
            feature_type="conductive_fracture",
        )
        for depth in (3227.0, 3229.5)
    ]


def build(
    tmp_path: Path,
    *,
    segmenter: Segmenter | None = planted_segmenter,
    image: FmiImage | None = None,
) -> Services:
    store = JobStore()
    held = image if image is not None else load_image_fixture()
    return Services(
        store=store,
        queue=JobQueue(store, inline=True),
        reviews=ReviewStore(tmp_path / "reviews.jsonl"),
        segmenter=segmenter,
        load_image=lambda request: held,
        load_experts=expert_picks,
    )


@pytest.fixture
def services(tmp_path: Path) -> Services:
    return build(tmp_path)


@pytest.fixture
def client(services: Services) -> Iterator[TestClient]:
    with TestClient(create_app(services)) as made:
        yield made


def interpret(client: TestClient, **body: Any) -> dict[str, Any]:
    payload = {"well": WELL, **body}
    response = client.post("/interpret", json=payload)
    assert response.status_code == ACCEPTED, response.text
    result: dict[str, Any] = response.json()
    return result


class TestHealth:
    def test_it_reports_ok_and_a_version(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["version"]

    def test_it_says_whether_a_model_is_loaded(self, tmp_path: Path) -> None:
        # The field that matters: a deployment with no weights is up, healthy
        # and unable to answer the only question it exists for.
        with TestClient(create_app(build(tmp_path))) as with_model:
            assert with_model.get("/health").json()["model_available"] is True
        with TestClient(create_app(build(tmp_path, segmenter=None))) as without:
            assert without.get("/health").json()["model_available"] is False

    def test_it_reports_the_threshold_the_model_is_read_at(self, tmp_path: Path) -> None:
        # Two deployments of the same weights at different thresholds are two
        # different models, and this field is what tells them apart. The
        # network is never called, so it does not need to be real - which also
        # keeps torch out of this test.
        served = ModelSegmenter(network=cast("DipNet", object()), threshold=0.93, tuned=True)
        with TestClient(create_app(build(tmp_path, segmenter=served))) as tuned:
            assert tuned.get("/health").json()["on_feature_threshold"] == pytest.approx(0.93)
        # A substituted segmenter has no operating point to report, and neither
        # does a service with no model at all.
        with TestClient(create_app(build(tmp_path))) as substituted:
            assert substituted.get("/health").json()["on_feature_threshold"] is None
        with TestClient(create_app(build(tmp_path, segmenter=None))) as without:
            assert without.get("/health").json()["on_feature_threshold"] is None

    def test_it_counts_runs(self, client: TestClient) -> None:
        assert client.get("/health").json()["runs"] == 0
        interpret(client)
        assert client.get("/health").json()["runs"] == 1


class TestInterpret:
    def test_it_returns_a_run_number_immediately(self, client: TestClient) -> None:
        body = interpret(client)
        assert body["run_id"]
        assert body["source"].startswith(WELL)

    def test_the_run_finishes_and_produces_contract_records(self, client: TestClient) -> None:
        run_id = interpret(client)["run_id"]
        response = client.get(f"/picks/{run_id}")
        assert response.status_code == OK, response.text
        body = response.json()
        assert body["status"] == "done"
        assert body["n_records"] >= 1
        assert len(body["records"]) == body["n_records"]

        # The thing the contract exists for: what the API serves parses back
        # into the shared model without a translation step.
        for raw in body["records"]:
            record = UncertaintyRecord(**raw)
            assert record.source == "dipnet"
            assert record.where.well == WELL
            assert record.quantity == "dip_pick"

    def test_an_interval_is_named_in_the_run(self, client: TestClient) -> None:
        body = interpret(client, md_start_m=3226.0, md_stop_m=3230.0)
        assert "3226.0-3230.0 m" in body["source"]

    def test_a_reversed_interval_is_refused(self, client: TestClient) -> None:
        response = client.post(
            "/interpret", json={"well": WELL, "md_start_m": 3230.0, "md_stop_m": 3226.0}
        )
        assert response.status_code == UNPROCESSABLE

    def test_an_unknown_field_is_refused(self, client: TestClient) -> None:
        response = client.post("/interpret", json={"well": WELL, "depth": 10.0})
        assert response.status_code == UNPROCESSABLE

    def test_a_run_with_no_model_fails_with_the_reason(self, tmp_path: Path) -> None:
        # The behaviour GE-0018 earned: no silent substitute for the model.
        with TestClient(create_app(build(tmp_path, segmenter=None))) as client:
            run_id = interpret(client)["run_id"]
            body = client.get(f"/picks/{run_id}").json()
            assert body["status"] == "failed"
            assert "no model checkpoint is configured" in body["error"]
            assert body["records"] == []

    def test_a_run_that_finds_nothing_is_done_and_empty_not_failed(self, tmp_path: Path) -> None:
        with TestClient(create_app(build(tmp_path, segmenter=empty_segmenter))) as client:
            run_id = interpret(client)["run_id"]
            body = client.get(f"/picks/{run_id}").json()
            assert body["status"] == "done"
            assert body["records"] == []


class TestUpload:
    def test_an_empty_file_is_refused(self, client: TestClient) -> None:
        response = client.post(
            "/interpret/upload",
            data={"well": WELL},
            files={"file": ("empty.dlis", b"", "application/octet-stream")},
        )
        assert response.status_code == UNPROCESSABLE

    def test_an_uploaded_file_is_queued_and_cleaned_up(self, client: TestClient) -> None:
        response = client.post(
            "/interpret/upload",
            data={"well": WELL},
            files={"file": ("log.dlis", b"not really a dlis", "application/octet-stream")},
        )
        assert response.status_code == ACCEPTED, response.text
        body = response.json()
        assert body["run_id"]
        assert body["source"].endswith(".dlis")

        # The run read the planted image rather than the bytes, so it succeeds;
        # what is being checked is that the scratch copy did not survive it.
        leftovers = list(Path(body["source"].split()[-1]).parent.glob("*.dlis"))
        assert all("log.dlis" not in str(path) for path in leftovers)


class TestPicks:
    def test_an_unknown_run_is_a_404(self, client: TestClient) -> None:
        response = client.get("/picks/nosuchrun")
        assert response.status_code == NOT_FOUND
        assert "nosuchrun" in response.json()["detail"]

    def test_an_unfinished_run_answers_202(self, tmp_path: Path) -> None:
        # A client polling for picks needs "not yet" to be distinguishable from
        # "here they are", and 200 with an empty list is not that.
        store = JobStore()
        job = store.create("a run nobody has started")
        services = Services(
            store=store,
            queue=JobQueue(store, inline=True),
            reviews=ReviewStore(tmp_path / "reviews.jsonl"),
            segmenter=planted_segmenter,
            load_image=lambda request: load_image_fixture(),
            load_experts=expert_picks,
        )
        with TestClient(create_app(services)) as client:
            response = client.get(f"/picks/{job.run_id}")
            assert response.status_code == ACCEPTED
            assert response.json()["status"] == JobStatus.QUEUED.value


class TestReview:
    def run_id(self, client: TestClient) -> str:
        return str(interpret(client)["run_id"])

    def test_an_acceptance_is_stored(self, client: TestClient, services: Services) -> None:
        run_id = self.run_id(client)
        response = client.post(
            "/review", json={"run_id": run_id, "md_m": 3228.5, "decision": "accept"}
        )
        assert response.status_code == CREATED, response.text
        body = response.json()
        assert body["n_reviews_for_run"] == 1
        assert body["stored_at"]
        assert len(services.reviews.for_run(run_id)) == 1

    def test_an_edit_carries_the_correction_through_to_the_store(
        self, client: TestClient, services: Services
    ) -> None:
        run_id = self.run_id(client)
        corrected = {"dip_deg": 55.0, "azimuth_deg": 120.0, "type": "resistive_fracture"}
        response = client.post(
            "/review",
            json={
                "run_id": run_id,
                "md_m": 3228.5,
                "decision": "edit",
                "corrected": corrected,
                "reviewer": "steven",
            },
        )
        assert response.status_code == CREATED, response.text
        stored = services.reviews.for_run(run_id)
        assert len(stored) == 1
        assert stored[0].corrected is not None
        assert stored[0].corrected.dip_deg == pytest.approx(55.0)
        assert stored[0].reviewer == "steven"

    def test_an_edit_without_a_correction_is_refused(self, client: TestClient) -> None:
        run_id = self.run_id(client)
        response = client.post(
            "/review", json={"run_id": run_id, "md_m": 3228.5, "decision": "edit"}
        )
        assert response.status_code == UNPROCESSABLE

    def test_a_rejection_carrying_a_correction_is_refused(self, client: TestClient) -> None:
        run_id = self.run_id(client)
        response = client.post(
            "/review",
            json={
                "run_id": run_id,
                "md_m": 3228.5,
                "decision": "reject",
                "corrected": {"dip_deg": 1.0, "azimuth_deg": 2.0, "type": "bed_boundary"},
            },
        )
        assert response.status_code == UNPROCESSABLE

    def test_a_review_of_a_run_that_does_not_exist_is_refused(self, client: TestClient) -> None:
        # Otherwise the training data fills with judgements about nothing.
        response = client.post(
            "/review", json={"run_id": "nosuchrun", "md_m": 1.0, "decision": "accept"}
        )
        assert response.status_code == NOT_FOUND

    def test_decisions_accumulate_rather_than_replace(
        self, client: TestClient, services: Services
    ) -> None:
        # A reviewer who changes their mind appends; both are training data.
        run_id = self.run_id(client)
        for decision in ("accept", "reject"):
            client.post("/review", json={"run_id": run_id, "md_m": 3228.5, "decision": decision})
        stored = services.reviews.for_run(run_id)
        assert [str(review.decision) for review in stored] == ["accept", "reject"]


class TestOpenApi:
    def test_the_schema_describes_all_four_endpoints(self, client: TestClient) -> None:
        paths = client.get("/openapi.json").json()["paths"]
        assert {"/health", "/interpret", "/picks/{run_id}", "/review"} <= set(paths)

    def test_picks_are_documented_as_contract_records(self, client: TestClient) -> None:
        # The contract is the interface (MVP.md section 5), so it has to be
        # the thing the published schema names.
        schema = client.get("/openapi.json").json()
        assert "UncertaintyRecord" in schema["components"]["schemas"]


class TestImage:
    def test_a_run_serves_the_strip_it_read_with_its_extent(self, client: TestClient) -> None:
        # The extent is the point: without it the viewer cannot draw a sinusoid
        # against the picture in the right place.
        run_id = interpret(client, md_start_m=3226.0, md_stop_m=3231.0)["run_id"]
        response = client.get(f"/image/{run_id}")
        assert response.status_code == OK, response.text
        body = response.json()
        assert body["well"] == WELL
        assert body["md_stop_m"] > body["md_start_m"]
        assert body["azimuth_stop_deg"] > body["azimuth_start_deg"]
        assert body["n_rows"] > 0
        assert body["n_columns"] == FULL_TURN_COLUMNS

    def test_the_payload_is_a_real_png(self, client: TestClient) -> None:
        run_id = interpret(client)["run_id"]
        body = client.get(f"/image/{run_id}").json()
        assert base64.b64decode(body["png_base64"])[:8] == PNG_MAGIC

    def test_an_unknown_run_has_no_image(self, client: TestClient) -> None:
        assert client.get("/image/nosuchrun").status_code == NOT_FOUND


class TestExperts:
    def test_published_picks_come_back_as_contract_records(self, client: TestClient) -> None:
        response = client.get(f"/experts/{WELL}")
        assert response.status_code == OK, response.text
        body = response.json()
        assert body["well"] == WELL
        assert len(body["records"]) == N_EXPERT_PICKS
        for raw in body["records"]:
            record = UncertaintyRecord(**raw)
            # Marked as the expert's, so a client can never mistake a published
            # pick for something the model produced.
            assert record.source == "expert"
            assert record.where.well == WELL

    def test_the_interval_filters_them(self, client: TestClient) -> None:
        body = client.get(f"/experts/{WELL}", params={"md_start_m": 3229.0}).json()
        assert [record["where"]["md_m"] for record in body["records"]] == [3229.5]

    def test_a_well_with_no_log_is_a_404(self, client: TestClient) -> None:
        response = client.get("/experts/16Z(99)-99")
        assert response.status_code == NOT_FOUND
        assert "16Z(99)-99" in response.json()["detail"]
