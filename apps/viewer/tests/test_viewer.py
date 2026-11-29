"""Tests for the viewer's client and its plots (GE-0023).

Two things are worth protecting here.

**The review queue's ordering is the feature.** Experiment 7's whole claim is
that a reviewer can spend their attention where the model is least sure, so
"lowest confidence first" is not a display preference and is tested as
behaviour.

**The sinusoid the viewer draws must be the one `dipnet` would.**
`ge_viewer.plots.trace_depths` deliberately repeats MVP.md section 3's equation
rather than importing `dipnet` into a presentation layer, and a copy of a
formula is only safe if something checks it against the original. That is what
`TestTraceAgreesWithDipnet` does - it is the test that makes the duplication
defensible.

The client is driven against a stub transport rather than a live service, so
these run in CI with no API and no borehole.
"""

from __future__ import annotations

import ast
import base64
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
from ge_contract import DipPickValue, UncertaintyRecord, Where
from ge_viewer import app, plots
from ge_viewer.app import Clock, api_base_url, await_run, sorted_for_review
from ge_viewer.client import (
    DEFAULT_BASE_URL,
    TRANSPORT_ERROR,
    ApiError,
    GroundEyesClient,
    Strip,
    Verdict,
)
from matplotlib import image as mpimage
from matplotlib.patches import Rectangle

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
TOLERANCE_M = 1e-9
FULL_TURN = 360.0
BOTH_SETS = 2
"""Scatter collections on a stereonet showing predictions and expert picks."""


def record(
    md_m: float,
    *,
    dip_deg: float = 45.0,
    azimuth_deg: float = 100.0,
    confidence: float = 0.5,
    source: str = "dipnet",
) -> UncertaintyRecord:
    return UncertaintyRecord(
        source=source,
        version="0.1.0",
        where=Where(well=WELL, md_m=md_m),
        quantity="dip_pick",
        value=DipPickValue(dip_deg=dip_deg, azimuth_deg=azimuth_deg, type="conductive_fracture"),
        confidence=confidence,
    )


def tiny_png() -> bytes:
    """A 2x2 PNG, so the strip plot has something real to draw."""
    sink = io.BytesIO()
    mpimage.imsave(sink, np.zeros((2, 2, 4)), format="png")
    return sink.getvalue()


def stub(routes: dict[str, Any], *, status: int = 200) -> httpx2.Client:
    """A client answering from a path-to-body map."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        body = routes.get(request.url.path)
        if body is None:
            return httpx2.Response(404, json={"detail": f"no route {request.url.path}"})
        return httpx2.Response(status, json=body)

    return httpx2.Client(transport=httpx2.MockTransport(handle), base_url="http://testserver")


class TestReviewOrdering:
    def test_the_least_confident_pick_comes_first(self) -> None:
        picks = [record(100.0, confidence=0.9), record(101.0, confidence=0.1)]
        assert [r.where.md_m for r in sorted_for_review(picks)] == [101.0, 100.0]

    def test_ties_fall_back_to_depth(self) -> None:
        picks = [record(102.0, confidence=0.5), record(100.0, confidence=0.5)]
        assert [r.where.md_m for r in sorted_for_review(picks)] == [100.0, 102.0]

    def test_it_does_not_mutate_what_it_was_given(self) -> None:
        picks = [record(100.0, confidence=0.9), record(101.0, confidence=0.1)]
        sorted_for_review(picks)
        assert [r.where.md_m for r in picks] == [100.0, 101.0]


class TestTheEntrypointPrintsNothingByAccident:
    """`st.magic` renders a bare module-level string as page content.

    An attribute docstring - the repository's usual way of documenting a
    constant - is one of those, so in this one file it draws itself above
    `st.title`. `QUEUE_SIZE`'s did, until it was seen on the running page.
    """

    def test_no_module_level_string_sits_below_the_docstring(self) -> None:
        module = ast.parse(Path(app.__file__).read_text(encoding="utf-8"))
        stray = [
            node.lineno
            for index, node in enumerate(module.body)
            if index > 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ]
        assert stray == [], f"these would render on the page: lines {stray}"


class TestAwaitRun:
    """`POST /interpret` answers 202, so the first `GET /picks` reads `queued`.

    Rendering that first answer drew "0 pick(s)" and an empty tadpole for a run
    that was seconds from producing forty, which is why this waits.
    """

    class _Client:
        """Just enough of :class:`GroundEyesClient` for the polling loop."""

        def __init__(self, answers: list[tuple[str, list[UncertaintyRecord]]]) -> None:
            self.answers = answers
            self.calls = 0

        def picks(self, run_id: str) -> tuple[str, list[UncertaintyRecord]]:
            self.calls += 1
            return self.answers[min(self.calls - 1, len(self.answers) - 1)]

    @staticmethod
    def _clock(slept: list[float], ticks: Iterator[float]) -> Clock:
        return Clock(sleep=slept.append, now=lambda: next(ticks))

    def test_a_finished_run_is_not_polled_twice(self) -> None:
        client = self._Client([("done", [record(100.0)])])
        slept: list[float] = []
        status, picks = await_run(
            client,  # type: ignore[arg-type]
            "r",
            clock=self._clock(slept, iter([0.0] * 10)),
        )
        assert (status, len(picks), client.calls, slept) == ("done", 1, 1, [])

    def test_it_waits_for_a_queued_run_to_finish(self) -> None:
        client = self._Client(
            [("queued", []), ("running", []), ("done", [record(100.0), record(101.0)])]
        )
        slept: list[float] = []
        status, picks = await_run(
            client,  # type: ignore[arg-type]
            "r",
            interval_s=0.25,
            clock=self._clock(slept, iter([0.0, 0.0, 0.0, 0.0, 0.0])),
        )
        assert (status, len(picks), client.calls) == ("done", 2, 3)
        assert slept == [0.25, 0.25]

    def test_a_failed_run_ends_the_wait(self) -> None:
        client = self._Client([("queued", []), ("failed", [])])
        status, _ = await_run(
            client,  # type: ignore[arg-type]
            "r",
            clock=self._clock([], iter([0.0] * 10)),
        )
        assert (status, client.calls) == ("failed", 2)

    def test_the_timeout_hands_back_the_last_answer_rather_than_hanging(self) -> None:
        client = self._Client([("running", [])])
        # now(): deadline is read at 0, then 0 (in), then 99 (past the deadline).
        status, picks = await_run(
            client,  # type: ignore[arg-type]
            "r",
            timeout_s=1.0,
            clock=self._clock([], iter([0.0, 0.0, 99.0])),
        )
        assert (status, picks, client.calls) == ("running", [], 2)


class TestTraceAgreesWithDipnet:
    """The duplication guard: the viewer's cosine against the canonical one."""

    @pytest.mark.parametrize(
        ("dip_deg", "azimuth_deg"),
        [(0.0, 0.0), (15.0, 45.0), (45.0, 100.0), (70.0, 300.0), (85.0, 359.0)],
    )
    def test_the_two_formulas_agree(self, dip_deg: float, azimuth_deg: float) -> None:
        from dipnet.geometry import Plane, sinusoid_depth_m  # noqa: PLC0415

        azimuth = np.linspace(0.0, FULL_TURN, 361)
        pick = record(2410.5, dip_deg=dip_deg, azimuth_deg=azimuth_deg)
        mine = plots.trace_depths(pick, azimuth, HOLE_D_M)
        theirs = sinusoid_depth_m(
            Plane(z0_m=2410.5, dip_deg=dip_deg, azimuth_deg=azimuth_deg), azimuth, HOLE_D_M
        )
        assert np.allclose(mine, theirs, atol=TOLERANCE_M)

    def test_a_flat_pick_is_a_flat_line(self) -> None:
        azimuth = np.linspace(0.0, FULL_TURN, 73)
        depths = plots.trace_depths(record(100.0, dip_deg=0.0), azimuth, HOLE_D_M)
        assert np.allclose(depths, 100.0)

    def test_the_deepest_point_is_the_dip_direction(self) -> None:
        # MVP.md section 3: the trace's deepest point sits at phi = alpha.
        azimuth = np.linspace(0.0, FULL_TURN, 3601)
        depths = plots.trace_depths(
            record(100.0, dip_deg=60.0, azimuth_deg=210.0), azimuth, HOLE_D_M
        )
        assert azimuth[int(np.argmax(depths))] == pytest.approx(210.0, abs=0.2)

    def test_a_hole_with_no_width_is_refused(self) -> None:
        with pytest.raises(ValueError, match="diameter must be positive"):
            plots.trace_depths(record(100.0), np.array([0.0]), 0.0)

    def test_a_record_that_is_not_a_pick_is_refused(self) -> None:
        intensity = UncertaintyRecord(
            source="dipnet",
            version="0.1.0",
            where=Where(well=WELL, md_m=100.0),
            quantity="fracture_intensity_per_m",
            value=2.5,
            confidence=0.6,
            p10=1.0,
            p50=2.5,
            p90=4.0,
        )
        with pytest.raises(TypeError, match="not a dip pick"):
            plots.dip_value(intensity)


class TestPlots:
    def picks(self) -> list[UncertaintyRecord]:
        return [
            record(100.0, dip_deg=30.0, azimuth_deg=20.0, confidence=0.2),
            record(100.5, dip_deg=60.0, azimuth_deg=200.0, confidence=0.9),
        ]

    def test_the_strip_draws_with_a_diameter(self) -> None:
        figure = plots.image_strip(tiny_png(), (0.0, 360.0, 101.0, 99.0), self.picks(), HOLE_D_M)
        axis = figure.axes[0]
        # One line per pick, plus the image itself.
        assert len(axis.lines) == len(self.picks())
        assert axis.images

    def test_without_a_diameter_it_says_so_rather_than_drawing_flat_lines(self) -> None:
        figure = plots.image_strip(tiny_png(), (0.0, 360.0, 101.0, 99.0), self.picks(), None)
        axis = figure.axes[0]
        assert not axis.lines
        assert "no hole diameter" in axis.get_title()

    def test_the_tadpole_draws_a_dot_and_a_tail_per_pick(self) -> None:
        figure = plots.tadpole(self.picks())
        assert len(figure.axes[0].lines) == 2 * len(self.picks())

    def test_the_tadpole_depth_axis_runs_downward(self) -> None:
        bottom, top = plots.tadpole(self.picks()).axes[0].get_ylim()
        assert bottom > top

    def test_the_stereonet_plots_both_sets(self) -> None:
        figure = plots.stereonet(self.picks(), [record(100.2, dip_deg=40.0)])
        assert len(figure.axes[0].collections) == BOTH_SETS

    def test_the_stereonet_survives_having_no_expert_picks(self) -> None:
        figure = plots.stereonet(self.picks(), [])
        assert len(figure.axes[0].collections) == 1

    def test_the_rose_normalises_each_set_to_its_own_peak(self) -> None:
        # The sets are rarely the same size, and without normalising the
        # smaller one is invisible.
        many = [record(100.0 + index, azimuth_deg=100.0) for index in range(50)]
        figure = plots.rose_diagram(many, [record(100.0, azimuth_deg=300.0)])
        heights = [
            patch.get_height() for patch in figure.axes[0].patches if isinstance(patch, Rectangle)
        ]
        assert max(heights) == pytest.approx(1.0)

    def test_every_plot_copes_with_nothing_to_draw(self) -> None:
        assert plots.tadpole([]).axes
        assert plots.stereonet([], []).axes
        assert plots.rose_diagram([], []).axes


class TestClient:
    def test_health_comes_back_parsed(self) -> None:
        with GroundEyesClient(
            http=stub({"/health": {"status": "ok", "version": "0.1.0"}})
        ) as client:
            assert client.health()["status"] == "ok"

    def test_model_available_reads_the_flag(self) -> None:
        with GroundEyesClient(http=stub({"/health": {"model_available": True}})) as client:
            assert client.model_available() is True
        with GroundEyesClient(http=stub({"/health": {}})) as client:
            assert client.model_available() is False

    def test_picks_come_back_as_contract_models(self) -> None:
        body = {"status": "done", "records": [json.loads(record(100.0).model_dump_json())]}
        with GroundEyesClient(http=stub({"/picks/abc": body})) as client:
            status, records = client.picks("abc")
        assert status == "done"
        assert isinstance(records[0], UncertaintyRecord)
        assert records[0].where.md_m == pytest.approx(100.0)

    def test_the_strip_decodes_its_png_and_extent(self) -> None:
        body = {
            "png_base64": base64.b64encode(PNG_MAGIC).decode("ascii"),
            "md_start_m": 100.0,
            "md_stop_m": 105.0,
            "azimuth_start_deg": 0.0,
            "azimuth_stop_deg": 359.0,
            "hole_diameter_m": HOLE_D_M,
        }
        with GroundEyesClient(http=stub({"/image/abc": body})) as client:
            strip = client.strip("abc")
        assert strip.png == PNG_MAGIC
        assert strip.hole_diameter_m == pytest.approx(HOLE_D_M)

    def test_the_extent_is_in_imshow_order(self) -> None:
        # (left, right, bottom, top) with depth increasing downward, or every
        # overlay is drawn upside down.
        strip = Strip(
            png=PNG_MAGIC,
            md_start_m=100.0,
            md_stop_m=105.0,
            azimuth_start_deg=0.0,
            azimuth_stop_deg=359.0,
            hole_diameter_m=HOLE_D_M,
        )
        assert strip.extent == (0.0, 359.0, 105.0, 100.0)

    def test_an_error_response_becomes_an_api_error_with_the_detail(self) -> None:
        with (
            GroundEyesClient(http=stub({})) as client,
            pytest.raises(ApiError, match="no route"),
        ):
            client.picks("missing")

    def test_a_service_that_is_not_there_is_an_api_error(self) -> None:
        def refuse(request: httpx2.Request) -> httpx2.Response:
            raise httpx2.ConnectError("nothing listening")

        with (
            GroundEyesClient(
                http=httpx2.Client(
                    transport=httpx2.MockTransport(refuse), base_url="http://testserver"
                )
            ) as client,
            pytest.raises(ApiError, match="could not reach"),
        ):
            client.health()

    def test_a_verdict_sends_only_the_fields_it_has(self) -> None:
        plain = Verdict(run_id="abc", md_m=100.0, decision="accept").as_payload()
        assert "corrected" not in plain
        edited = Verdict(
            run_id="abc",
            md_m=100.0,
            decision="edit",
            corrected={"dip_deg": 1.0, "azimuth_deg": 2.0, "type": "bed_boundary"},
        ).as_payload()
        assert edited["corrected"]["dip_deg"] == pytest.approx(1.0)

    def test_experts_are_filtered_by_the_interval_it_asks_for(self) -> None:
        seen: dict[str, str] = {}

        def handle(request: httpx2.Request) -> httpx2.Response:
            seen.update(dict(request.url.params))
            return httpx2.Response(200, json={"records": []})

        probe = httpx2.Client(transport=httpx2.MockTransport(handle), base_url="http://testserver")
        with GroundEyesClient(http=probe) as client:
            client.experts(WELL, md_start_m=100.0)
        # Only what was given: a None bound must not become "None" in the query.
        assert seen == {"md_start_m": "100.0"}


class TestTheHttpStackIsOneLibrary:
    """The viewer and Starlette's ``TestClient`` must be the same library (GE-0051).

    ``starlette.testclient`` imports ``httpx2`` when it can and falls back to
    ``httpx`` with a deprecation warning, and under ``TYPE_CHECKING`` it
    imports ``httpx2`` unconditionally. So merely *installing* ``httpx2``
    anywhere in the environment turns every ``TestClient`` into an
    ``httpx2.Client``. Had ``ge_viewer.client`` stayed on ``httpx``, it would
    then catch ``httpx.HTTPError`` while the client injected into it raised
    ``httpx2.HTTPError`` - unrelated classes, so an unreachable service would
    raise straight past ``ApiError`` and out of the viewer.

    The reason that needs its own test is that nothing else can see it. The
    mismatch appears only when the transport fails, and every other client
    test here uses a stub that answers; the one test that does make the
    transport refuse
    (``TestClient.test_a_service_that_is_not_there_is_an_api_error``) builds
    its own client rather than taking Starlette's. So the happy path stays
    green either way, and the first thing to notice would have been a viewer
    in front of a dead API.
    """

    def test_the_test_client_is_an_instance_of_the_library_the_viewer_catches(self) -> None:
        """Both ends of the invariant, so neither can move alone.

        Checking only that the ``TestClient`` is an ``httpx2.Client`` would
        pass even if ``ge_viewer.client`` went back to ``httpx``, because this
        file's own import would still be ``httpx2``. So the viewer's end is
        asserted too, through ``TRANSPORT_ERROR`` - the name its ``except``
        clauses are actually bound to. Move either side to a different library
        and one of these two lines fails, immediately and on an import rather
        than on some later timeout against a dead service.
        """
        from fastapi import FastAPI  # noqa: PLC0415
        from fastapi.testclient import TestClient  # noqa: PLC0415

        # Starlette's end of the deal: the client it hands over.
        assert isinstance(TestClient(FastAPI()), httpx2.Client)
        # The viewer's end: the error class its `except` clauses are bound to.
        assert TRANSPORT_ERROR is httpx2.HTTPError

    def test_the_caught_base_class_covers_a_refusal(self) -> None:
        """A refused connection, not just a bad status, has to reach ``ApiError``.

        ``ge_viewer.client`` catches ``HTTPError``; what a dead service
        actually raises is ``ConnectError``. This pins the relationship
        between the two, so an upstream reshuffle of that hierarchy cannot
        quietly stop the viewer from turning an unreachable API into an
        ``ApiError``.
        """
        assert issubclass(httpx2.ConnectError, httpx2.HTTPError)


class TestAgainstTheRealApi:
    """The client against the actual service, in process.

    Every other client test uses a stub, which checks the client and not the
    agreement between the two sides. This one runs the real routes over an ASGI
    transport, so a field renamed on either side fails here rather than in a
    browser.
    """

    @pytest.fixture
    def client(self, tmp_path: Path) -> Iterator[GroundEyesClient]:
        from dipnet.io.dlis import FmiImage  # noqa: PLC0415
        from dipnet.io.fixtures import load_image_fixture  # noqa: PLC0415
        from dipnet.io.picks import Pick as DipPick  # noqa: PLC0415
        from ge_api import Services, create_app  # noqa: PLC0415
        from ge_worker.jobs import JobQueue, JobStore  # noqa: PLC0415
        from ge_worker.reviews import ReviewStore  # noqa: PLC0415

        def band(image: FmiImage) -> np.ndarray:
            mask = np.zeros(image.image.shape, dtype=np.int16)
            middle = image.image.shape[0] // 2
            mask[middle : middle + 6, :] = 2
            mask[~image.pad_mask] = 0
            return mask

        held = load_image_fixture()
        store = JobStore()
        app = create_app(
            Services(
                store=store,
                queue=JobQueue(store, inline=True),
                reviews=ReviewStore(tmp_path / "reviews.jsonl"),
                segmenter=band,
                load_image=lambda request: held,
                load_experts=lambda well: [
                    DipPick(
                        well=well,
                        md_m=3228.0,
                        dip_deg=50.0,
                        azimuth_deg=120.0,
                        label="Conductive fracture",
                        feature_type="conductive_fracture",
                    )
                ],
            )
        )
        from fastapi.testclient import TestClient  # noqa: PLC0415

        made = GroundEyesClient(http=TestClient(app))
        yield made
        made.close()

    def test_a_run_goes_all_the_way_to_plots(self, client: GroundEyesClient) -> None:
        run_id = client.interpret(WELL, md_start_m=3226.0, md_stop_m=3231.0)
        status, picks = client.picks(run_id)
        assert status == "done"
        assert picks

        strip = client.strip(run_id)
        assert strip.png[:8] == PNG_MAGIC
        assert strip.hole_diameter_m is not None

        experts = client.experts(WELL)
        assert experts

        # The whole point: real records, real strip, real extent, drawn.
        figure = plots.image_strip(strip.png, strip.extent, picks, strip.hole_diameter_m)
        assert len(figure.axes[0].lines) == len(picks)
        assert plots.stereonet(picks, experts).axes
        assert plots.rose_diagram(picks, experts).axes
        assert plots.tadpole(picks).axes

    def test_a_verdict_round_trips_through_the_service(self, client: GroundEyesClient) -> None:
        run_id = client.interpret(WELL)
        _, picks = client.picks(run_id)
        queued = sorted_for_review(picks)
        answer = client.review(
            Verdict(
                run_id=run_id,
                md_m=queued[0].where.md_m,
                decision="accept",
                reviewer="steven",
            )
        )
        assert answer["n_reviews_for_run"] == 1

    def test_the_viewer_never_asks_for_a_route_the_api_does_not_have(
        self, client: GroundEyesClient
    ) -> None:
        # Catches a client method pointed at a path that was renamed server-side.
        run_id = client.interpret(WELL)
        assert client.health()["status"] == "ok"
        assert client.model_available() is True
        assert client.picks(run_id)[0] == "done"
        assert client.strip(run_id).png
        assert client.experts(WELL) is not None


class TestApiUrlDefault:
    """Where the sidebar's API box starts (GE-0024).

    `infra/compose.yaml` sets `GE_API_URL`, and before this the viewer ignored
    it and defaulted to localhost - which inside the compose network is the
    viewer's own container. The variable supplies the *default* only; a
    reviewer can still type somewhere else and Streamlit keeps what they typed.
    """

    def test_an_unset_variable_falls_back_to_the_local_default(self) -> None:
        assert api_base_url({}) == DEFAULT_BASE_URL

    def test_a_blank_variable_falls_back_too(self) -> None:
        assert api_base_url({"GE_API_URL": "   "}) == DEFAULT_BASE_URL

    def test_the_variable_is_used_when_set(self) -> None:
        assert api_base_url({"GE_API_URL": "http://api:8000"}) == "http://api:8000"

    def test_surrounding_whitespace_is_stripped(self) -> None:
        assert api_base_url({"GE_API_URL": " http://api:8000 "}) == "http://api:8000"

    def test_it_reads_the_mapping_it_is_given_and_not_the_process(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GE_API_URL", "http://wrong:1")

        assert api_base_url({}) == DEFAULT_BASE_URL
