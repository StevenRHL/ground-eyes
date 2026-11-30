"""Tests for a single model's pick-confidence calibration (GE-0076)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from dipnet.eval.calibration import Calibrator
from dipnet.io.picks import Pick
from dipnet.model.calibrate import (
    BLOB_KEY,
    PickCalibration,
    fit_pick_calibration,
    pick_outcomes,
    write_calibration,
)

WELL = "58-32"
TOLERANCE_M = 0.2


def pick(md_m: float, confidence: float | None = None) -> Pick:
    return Pick(
        well=WELL,
        md_m=md_m,
        dip_deg=60.0,
        azimuth_deg=100.0,
        label="conductive_fracture",
        feature_type="conductive_fracture",
        confidence=confidence,
    )


def calibration(threshold: float = 0.9) -> PickCalibration:
    return PickCalibration(
        calibrator=Calibrator.fit([0.1, 0.2, 0.8, 0.9], [False, False, True, True]),
        threshold=threshold,
        tolerance_m=TOLERANCE_M,
        fitted_on="a test",
    )


class TestOutcomes:
    def test_a_false_positive_counts_as_wrong(self) -> None:
        # Fitting on matched picks only would teach the map every pick is right.
        predicted = [pick(10.0, 0.7), pick(20.0, 0.3)]
        scores, correct = pick_outcomes(predicted, [pick(10.05)], tolerance_m=TOLERANCE_M)
        assert sorted(zip(scores, correct, strict=True)) == [(0.3, False), (0.7, True)]

    def test_a_pick_without_a_score_is_refused(self) -> None:
        with pytest.raises(ValueError, match="raw confidence"):
            pick_outcomes([pick(10.0)], [pick(10.0)], tolerance_m=TOLERANCE_M)


class TestPickCalibration:
    def test_it_replaces_confidence_and_nothing_else(self) -> None:
        raw = [pick(10.0, 0.15), pick(11.0, 0.85)]
        out = calibration().apply(raw)
        assert [p.md_m for p in out] == [10.0, 11.0]
        assert out[0].confidence == pytest.approx(0.0)
        assert out[1].confidence == pytest.approx(1.0)

    def test_it_holds_only_at_its_own_threshold(self) -> None:
        assert calibration(0.9).applies_at(0.9)
        assert not calibration(0.9).applies_at(0.74)

    def test_the_blob_round_trips_with_plain_types(self) -> None:
        made = calibration()
        blob = made.as_blob()
        assert all(isinstance(v, float) for v in blob["scores"])
        back = PickCalibration.from_blob(blob)
        assert back.threshold == made.threshold
        assert back.fitted_on == made.fitted_on
        np.testing.assert_allclose(back.calibrator.probabilities, made.calibrator.probabilities)

    def test_fitting_ranks_matched_picks_above_false_ones(self) -> None:
        predicted = [pick(10.0, 0.9), pick(20.0, 0.1), pick(30.0, 0.8), pick(40.0, 0.2)]
        expert = [pick(10.0), pick(30.0)]
        made = fit_pick_calibration(
            predicted, expert, threshold=0.9, tolerance_m=TOLERANCE_M, fitted_on="x"
        )
        low, high = made.calibrator([0.1, 0.9])
        assert low < high


class TestStorage:
    def test_writing_keeps_every_other_key(self, tmp_path: Path) -> None:
        path = tmp_path / "c.pt"
        torch.save({"threshold": 0.9, "seed": 3}, path)
        write_calibration(path, calibration())
        blob = torch.load(path, weights_only=True)
        assert blob["threshold"] == 0.9  # noqa: PLR2004
        assert blob["seed"] == 3  # noqa: PLR2004
        assert PickCalibration.from_blob(blob[BLOB_KEY]).threshold == 0.9  # noqa: PLR2004
