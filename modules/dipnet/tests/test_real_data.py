"""Real labelled strips and the fine-tune config (GE-0074), on stand-in images.

The real wells are gigabytes; these build small images with known planes so
the drawing can be checked exactly, the way the generator's tests check it.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from dipnet.eval.azimuth import ColumnFrame, Handedness, ImageAxis
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.io.survey import Survey
from dipnet.model.finetune import FinetuneConfig, real_validation_tiles
from dipnet.model.real_data import (
    DEFAULT_HALF_BAND_M,
    LabelledWell,
    label_window,
    load_labelled_well,
    prepare_picks,
    real_strips,
)
from dipnet.model.train import TrainConfig
from dipnet.synth.generator import BACKGROUND_CLASS, CLASS_INDEX

SPACING_M = 0.0025
TOP_M, BOTTOM_M = 1000.0, 1010.0


def _image(columns: int = 360) -> FmiImage:
    depth = np.arange(TOP_M, BOTTOM_M, SPACING_M)
    values = np.full((depth.size, columns), 100.0)
    mask = np.ones(values.shape, dtype=bool)
    mask[:, :20] = False  # a pad gap
    values[~mask] = np.nan
    return FmiImage(
        image=values,
        depth_m=depth,
        azimuth_deg=np.arange(columns, dtype=np.float64) * (360.0 / columns),
        pad_mask=mask,
        azimuth_reference=AzimuthReference.UNKNOWN,
    )


def _survey(deviation: float = 0.0) -> Survey:
    return Survey(
        depth_m=np.array([0.0, 5000.0]),
        deviation_deg=np.full(2, deviation),
        azimuth_deg=np.zeros(2),
        hole_diameter_m=np.full(2, 0.2),
        relative_bearing_deg=np.zeros(2),
    )


def _pick(
    md: float, dip: float = 0.0, azimuth: float = 0.0, kind: str = "conductive_fracture"
) -> Pick:
    return Pick(well="w", md_m=md, dip_deg=dip, azimuth_deg=azimuth, label=kind, feature_type=kind)  # type: ignore[arg-type]


AXIS = ImageAxis(ColumnFrame.HIGHSIDE, Handedness.CLOCKWISE, 0.0)


def _well(
    picks: list[Pick], allowed: tuple[tuple[float, float], ...] = ((TOP_M, BOTTOM_M),)
) -> LabelledWell:
    return LabelledWell(
        well="w", image=_image(), survey=_survey(), picks=tuple(picks), axis=AXIS, allowed_m=allowed
    )


class TestLabelWindow:
    def test_a_flat_pick_is_a_band_at_its_depth_in_every_measured_column(self) -> None:
        image = _image()
        window = image.crop(1004.0, 1006.0)
        drawn = prepare_picks([_pick(1005.0)], _survey(), AXIS, image.azimuth_deg)
        classes = label_window(window, drawn)
        rows = np.flatnonzero((classes == CLASS_INDEX["conductive_fracture"]).any(axis=1))
        assert rows.size >= 3  # noqa: PLR2004
        assert abs(window.depth_m[rows].mean() - 1005.0) < SPACING_M
        assert np.ptp(window.depth_m[rows]) <= 2 * DEFAULT_HALF_BAND_M + 1e-9

    def test_pad_gaps_are_background(self) -> None:
        image = _image()
        window = image.crop(1004.0, 1006.0)
        classes = label_window(
            window, prepare_picks([_pick(1005.0)], _survey(), AXIS, image.azimuth_deg)
        )
        assert np.all(classes[:, :20] == BACKGROUND_CLASS)

    def test_a_dipping_pick_is_deepest_at_its_dip_direction(self) -> None:
        image = _image()
        window = image.crop(1004.5, 1005.5)
        pick = _pick(1005.0, dip=40.0, azimuth=90.0)
        classes = label_window(window, prepare_picks([pick], _survey(), AXIS, image.azimuth_deg))
        on = classes > 0
        deepest = [
            float(window.depth_m[np.flatnonzero(on[:, c])].mean()) if on[:, c].any() else -np.inf
            for c in range(window.image.shape[1])
        ]
        # Vertical hole, highside frame at north: the trough sits at azimuth 90.
        # A 40 deg trough is flat for several degrees, so test the side and the
        # neighbourhood rather than one quantised column.
        assert deepest[90] > deepest[270]
        assert abs(int(np.argmax(deepest)) - 90) <= 20  # noqa: PLR2004

    def test_a_pick_outside_the_window_draws_nothing(self) -> None:
        image = _image()
        window = image.crop(1004.0, 1005.0)
        classes = label_window(
            window, prepare_picks([_pick(1008.0)], _survey(), AXIS, image.azimuth_deg)
        )
        assert np.all(classes == BACKGROUND_CLASS)

    def test_each_class_is_drawn_with_its_own_index(self) -> None:
        image = _image()
        window = image.crop(1004.0, 1006.0)
        picks = [_pick(1004.5, kind="bed_boundary"), _pick(1005.5, kind="resistive_fracture")]
        classes = label_window(window, prepare_picks(picks, _survey(), AXIS, image.azimuth_deg))
        assert {CLASS_INDEX["bed_boundary"], CLASS_INDEX["resistive_fracture"]} <= set(
            np.unique(classes).tolist()
        )


class TestRealStrips:
    def test_windows_are_the_asked_for_height_and_labelled(self) -> None:
        well = _well([_pick(1000.5 + i) for i in range(9)])
        windows = list(itertools.islice(real_strips([well], rows=512, seed=0), 20))
        assert all(w.shape == (512, 360) for w in windows)
        assert any(bool(w.on_feature.any()) for w in windows)

    def test_the_stream_is_seeded(self) -> None:
        well = _well([_pick(1003.0)])
        a = [w.features for w in itertools.islice(real_strips([well], rows=256, seed=3), 5)]
        b = [w.features for w in itertools.islice(real_strips([well], rows=256, seed=3), 5)]
        assert all(bool((x == y).all()) for x, y in zip(a, b, strict=True))

    def test_no_window_is_cut_outside_the_allowed_depth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """What keeps a validation block unseen: every window starts and ends inside."""
        from dipnet.model import real_data  # noqa: PLC0415

        allowed = (1002.0, 1004.0)
        cut: list[tuple[float, float]] = []
        original = real_data._rows_from

        def spy(image: FmiImage, top_m: float, rows: int) -> FmiImage | None:
            window = original(image, top_m, rows)
            if window is not None:
                cut.append(window.md_range_m)
            return window

        monkeypatch.setattr(real_data, "_rows_from", spy)
        well = _well([], allowed=(allowed,))
        list(itertools.islice(real_strips([well], rows=256, seed=1), 50))
        assert cut
        assert all(allowed[0] <= low and high < allowed[1] for low, high in cut)

    def test_near_returns_only_picks_that_could_reach_the_window(self) -> None:
        well = _well([_pick(1001.0), _pick(1005.0), _pick(1009.0)])
        near = well.near(1004.8, 1005.2, 0.005)
        assert [d.pick.md_m for d in near] == [1005.0]


class TestFinetuneConfig:
    def test_the_committed_config_loads(self) -> None:
        tuning = FinetuneConfig.from_yaml()
        assert tuning.init_from.name.endswith(".pt")
        assert 0.0 < tuning.real_fraction <= 1.0

    def test_a_training_interval_overlapping_validation_is_refused(self, tmp_path: Path) -> None:
        text = (Path(__file__).resolve().parents[3] / "configs" / "finetune.yaml").read_text()
        bad = text.replace("train_m: [[674.9, 2150.0]]", "train_m: [[674.9, 2200.0]]")
        path = tmp_path / "finetune.yaml"
        path.write_text(bad)
        with pytest.raises(ValueError, match="overlaps the validation"):
            FinetuneConfig.from_yaml(path)

    def test_real_validation_tiles_are_fixed_batches(self) -> None:
        well = _well([_pick(1003.0)])
        config = TrainConfig.from_yaml()
        tiles = real_validation_tiles([well], windows=3, rows=512, config=config, seed=0)
        again = real_validation_tiles([well], windows=3, rows=512, config=config, seed=0)
        assert len(tiles) == len(again)
        assert all(
            bool((a.features == b.features).all()) for a, b in zip(tiles, again, strict=True)
        )


class TestRefusals:
    def test_a_well_without_an_established_axis_cannot_be_drawn(self) -> None:
        with pytest.raises(ValueError, match="no established image axis"):
            load_labelled_well("16A(78)-32", [(1800.0, 1900.0)])

    def test_a_well_with_nothing_allowed_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no depth interval"):
            _well([], allowed=())
