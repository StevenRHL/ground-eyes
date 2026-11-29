"""Experiment 15's own logic (GE-0073); the measurement runs on the real wells."""

from __future__ import annotations

import importlib

import numpy as np
from dipnet.eval.azimuth import ColumnFrame, ImageAxis
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.io.survey import Survey

experiment = importlib.import_module("15_polarity")


def _image() -> FmiImage:
    depth = np.arange(100.0, 101.3, 0.0025)
    values = np.full((depth.size, 360), 200.0)
    return FmiImage(
        image=values,
        depth_m=depth,
        azimuth_deg=np.arange(360.0),
        pad_mask=np.ones(values.shape, dtype=bool),
        azimuth_reference=AzimuthReference.UNKNOWN,
    )


def _survey() -> Survey:
    return Survey(
        depth_m=np.array([0.0, 1000.0]),
        deviation_deg=np.zeros(2),
        azimuth_deg=np.zeros(2),
        hole_diameter_m=np.full(2, 0.2),
        relative_bearing_deg=np.zeros(2),
    )


class TestPolarityExperiment:
    def test_as_published_undoes_the_reader_exactly(self) -> None:
        image = _image()
        twice = experiment.as_published(experiment.as_published(image))
        assert np.array_equal(twice.image, image.image)
        assert experiment.as_published(image).image[0, 0] == 56.0  # noqa: PLR2004

    def test_a_flat_pick_traces_one_row_band_in_every_column(self) -> None:
        pick = Pick(
            well="w",
            md_m=100.6,
            dip_deg=0.0,
            azimuth_deg=0.0,
            label="x",
            feature_type="conductive_fracture",
        )
        rows = experiment.trace_rows(pick, _image(), _survey(), ImageAxis(ColumnFrame.HIGHSIDE))
        per_column = rows.sum(axis=0)
        assert np.all(per_column >= 1)
        assert np.all(per_column <= 5)  # noqa: PLR2004  (a 1 cm band at 2.5 mm rows)

    def test_sampling_spreads_picks_and_keeps_short_lists_whole(self) -> None:
        picks = list(range(10))
        assert experiment.sample(picks, 20) == picks
        spread = experiment.sample(list(range(1000)), 5)
        assert spread[0] == 0
        assert spread[-1] == 999  # noqa: PLR2004
