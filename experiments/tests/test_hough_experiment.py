"""Experiment 1's real-data path, which CI can never run (GE-0028).

The real run needs a 4.8 GB archive that is deliberately not in the repository,
so the only way this code gets exercised at all is here, with the loaders
replaced by something small. Two things are worth pinning down:

* it reads the processed 360-column deliverable, not whichever DLIS happens to
  sort first - the raw button log's 156 columns are buttons, not azimuths;
* it rotates the published picks into the borehole frame before scoring, which
  is the bug GE-0028 was raised for.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dipnet.baseline import BaselineConfig
from dipnet.eval import BOREHOLE_FRAME
from dipnet.geometry import Plane, orientation_error_deg, sinusoid_depth_m
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.forge import ForgeDataError
from dipnet.io.picks import Pick
from dipnet.io.survey import Survey

experiment = importlib.import_module("01_hough_baseline")

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
SPACING_M = 0.00254
ROWS = 1200
COLUMNS = 180
TRACE_HALF_WIDTH_M = 0.004
DEVIATION_DEG = 67.7
HOLE_AZIMUTH_DEG = 103.7
PLANTED = Plane(z0_m=1000.0, dip_deg=40.0, azimuth_deg=90.0)
LARGE_ROTATION_DEG = 30.0


def planted_image() -> FmiImage:
    """A flat image with one conductive trace, in the shape the reader returns."""
    depth_m = np.asarray(
        PLANTED.z0_m - 0.5 * ROWS * SPACING_M + np.arange(ROWS) * SPACING_M, dtype=np.float64
    )
    azimuth_deg = np.linspace(0.0, 360.0, COLUMNS, endpoint=False)
    image = np.ones((ROWS, COLUMNS))
    predicted = sinusoid_depth_m(PLANTED, azimuth_deg, HOLE_D_M)
    image[np.abs(depth_m[:, None] - predicted[None, :]) <= TRACE_HALF_WIDTH_M] += 1.0
    return FmiImage(
        image=image,
        depth_m=depth_m,
        azimuth_deg=azimuth_deg,
        pad_mask=np.ones_like(image, dtype=bool),
        azimuth_reference=AzimuthReference.UNKNOWN,
        well=WELL,
        hole_diameter_m=HOLE_D_M,
    )


def deviated_survey(image: FmiImage) -> Survey:
    return Survey(
        depth_m=np.array(image.md_range_m),
        deviation_deg=np.full(2, DEVIATION_DEG),
        azimuth_deg=np.full(2, HOLE_AZIMUTH_DEG),
        hole_diameter_m=np.full(2, HOLE_D_M),
    )


def published_pick(md_m: float) -> Pick:
    """A pick as the log publishes it: a geological attitude in the earth frame."""
    return Pick(
        well=WELL,
        md_m=md_m,
        dip_deg=PLANTED.dip_deg,
        azimuth_deg=PLANTED.azimuth_deg,
        label="Conductive fracture",
        feature_type="conductive_fracture",
    )


@pytest.fixture
def stub_real_data(monkeypatch: pytest.MonkeyPatch) -> list[Pick]:
    """Replace the three loaders with something small, and keep the picks."""
    image = planted_image()
    picks = [published_pick(PLANTED.z0_m)]
    monkeypatch.setattr(experiment, "real_image_path", lambda: Path("stub.dlis"))
    monkeypatch.setattr(experiment, "read_fmi", lambda *_args, **_kwargs: image)
    monkeypatch.setattr(experiment, "read_survey", lambda *_args, **_kwargs: deviated_survey(image))
    monkeypatch.setattr(experiment, "load_picks", lambda _well: list(picks))
    return picks


class TestRealImagePath:
    def test_it_asks_forge_for_the_processed_image(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Not a directory glob: the first DLIS is the raw button log."""
        called: list[str] = []

        def fake_require(**_kwargs: Any) -> Path:
            called.append("asked")
            return Path("processed.dlis")

        monkeypatch.setattr(experiment.forge, "require_processed_image", fake_require)
        assert experiment.real_image_path() == Path("processed.dlis")
        assert called == ["asked"]

    def test_missing_data_skips_the_run_instead_of_failing(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def fake_require(**_kwargs: Any) -> Path:
            raise ForgeDataError("no archive")

        monkeypatch.setattr(experiment.forge, "require_processed_image", fake_require)
        with caplog.at_level("WARNING"):
            assert experiment.real_image_path() is None
        assert "skipping the real-data run" in caplog.text

    def test_the_configured_channel_is_the_processed_one(self) -> None:
        assert experiment.IMAGE_CHANNEL == "TB_IMAGE_DYNAMIC_FINAL"


class TestRunOnReal:
    def test_it_returns_nothing_when_the_data_is_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(experiment, "real_image_path", lambda: None)
        assert experiment.run_on_real(WELL, config=BaselineConfig.from_yaml()) is None

    def test_the_run_declares_the_borehole_frame(self, stub_real_data: list[Pick]) -> None:
        report = experiment.run_on_real(WELL, config=BaselineConfig.from_yaml())
        assert report is not None
        assert report.frame == BOREHOLE_FRAME

    def test_it_scores_against_rotated_picks_not_published_ones(
        self, stub_real_data: list[Pick], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The fix itself: capture what `evaluate` was handed as truth."""
        seen: dict[str, Any] = {}
        original = experiment.evaluate

        def spy(predicted: Any, expert: Any, **kwargs: Any) -> Any:
            seen["expert"] = list(expert)
            return original(predicted, expert, **kwargs)

        monkeypatch.setattr(experiment, "evaluate", spy)
        experiment.run_on_real(WELL, config=BaselineConfig.from_yaml())

        scored = seen["expert"]
        assert len(scored) == len(stub_real_data)
        moves = [
            orientation_error_deg(published.as_plane(), used.as_plane())
            for published, used in zip(stub_real_data, scored, strict=True)
        ]
        assert float(np.median(moves)) > LARGE_ROTATION_DEG, (
            "the picks handed to evaluate are still the published attitudes"
        )

    def test_the_rotation_leaves_depth_alone(
        self, stub_real_data: list[Pick], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, Any] = {}
        original = experiment.evaluate

        def spy(predicted: Any, expert: Any, **kwargs: Any) -> Any:
            seen["expert"] = list(expert)
            return original(predicted, expert, **kwargs)

        monkeypatch.setattr(experiment, "evaluate", spy)
        experiment.run_on_real(WELL, config=BaselineConfig.from_yaml())
        assert [p.md_m for p in seen["expert"]] == [p.md_m for p in stub_real_data]

    def test_picks_outside_the_image_are_dropped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        image = planted_image()
        inside = published_pick(PLANTED.z0_m)
        outside = published_pick(PLANTED.z0_m + 500.0)
        monkeypatch.setattr(experiment, "real_image_path", lambda: Path("stub.dlis"))
        monkeypatch.setattr(experiment, "read_fmi", lambda *_a, **_k: image)
        monkeypatch.setattr(experiment, "read_survey", lambda *_a, **_k: deviated_survey(image))
        monkeypatch.setattr(experiment, "load_picks", lambda _well: [inside, outside])

        seen: dict[str, Any] = {}
        original = experiment.evaluate

        def spy(predicted: Any, expert: Any, **kwargs: Any) -> Any:
            seen["expert"] = list(expert)
            return original(predicted, expert, **kwargs)

        monkeypatch.setattr(experiment, "evaluate", spy)
        experiment.run_on_real(WELL, config=BaselineConfig.from_yaml())
        assert [p.md_m for p in seen["expert"]] == [inside.md_m]


class TestSyntheticRun:
    def test_the_synthetic_truth_needs_no_rotation(self) -> None:
        """The generator draws onto the image, so its truth is already there."""
        report, _strip, _result = experiment.run_on_synthetic(
            seed=0, strips=1, config=BaselineConfig.from_yaml()
        )
        assert report.frame == BOREHOLE_FRAME
