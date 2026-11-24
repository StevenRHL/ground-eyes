"""Tests for ensemble confidence and its calibration (GE-0019).

The claim this code makes is that disagreement between independently seeded
models is informative about whether a pick is real. Two tests carry that:

* members that agree produce a high score and members that disagree a low one,
  with everything else held equal;
* a pick **one** member found, however precisely, is not confident - its
  orientation spread is zero only because there is a single number in it, and
  without the agreement term it would score a perfect 1.0.

The calibration side is tested for the property that makes it worth having: a
monotone map that turns a miscalibrated score into a calibrated one, and that
refuses to extrapolate past the data it was fitted on.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from dipnet.eval.calibration import (
    Calibrator,
    ReviewPoint,
    reliability,
    review_curve,
)
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.io.picks import Pick
from dipnet.model.ensemble import (
    DEFAULT_SPREAD_SCALE_DEG,
    Candidate,
    Ensemble,
    group_picks,
    raw_confidence,
)
from dipnet.model.predict import Thresholds, predict, segment
from dipnet.model.train import TrainConfig, train
from dipnet.model.unet import DipNet, ModelConfig
from dipnet.synth import SynthConfig

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
SPACING_M = 0.00254
TOLERANCE_M = 0.2
BINS = 10
TINY_DEPTH = 64
TINY_AZIMUTH = 36
PERFECT = 1.0
HALF = 0.5
FIFTH = 0.2
CLASSES = {0, 1, 2, 3, 4}
CALIBRATED_IS_BETTER_BY = 0.02
MEMBERS = 5
QUARTET = 4
TRIO = 3
PAIR = 2
MONOTONE_SLACK = -1e-12
"""Floating-point slack when asserting a sequence never decreases."""
"""How much the fitted curve must improve a deliberately skewed score."""


def pick_at(md_m: float, *, dip_deg: float = 45.0, azimuth_deg: float = 100.0) -> Pick:
    return Pick(
        well=WELL,
        md_m=md_m,
        dip_deg=dip_deg,
        azimuth_deg=azimuth_deg,
        label="Conductive fracture",
        feature_type="conductive_fracture",
    )


def flat_image(*, rows: int = 400, columns: int = 72) -> FmiImage:
    pad = np.ones((rows, columns), dtype=bool)
    pad[:, : columns // 9] = False
    image = np.ones((rows, columns))
    image[~pad] = np.nan
    return FmiImage(
        image=image,
        depth_m=np.asarray(100.0 + np.arange(rows) * SPACING_M, dtype=np.float64),
        azimuth_deg=np.linspace(0.0, 360.0, columns, endpoint=False),
        pad_mask=pad,
        azimuth_reference=AzimuthReference.UNKNOWN,
        well=WELL,
        hole_diameter_m=HOLE_D_M,
    )


class TestRawConfidence:
    def test_total_agreement_is_perfect_confidence(self) -> None:
        assert raw_confidence(1.0, 0.0) == pytest.approx(PERFECT)

    def test_orientation_disagreement_lowers_it(self) -> None:
        tight = raw_confidence(1.0, 2.0)
        loose = raw_confidence(1.0, 40.0)
        assert tight > loose
        assert loose > 0.0

    def test_the_scale_is_where_it_falls_to_one_over_e(self) -> None:
        assert raw_confidence(1.0, DEFAULT_SPREAD_SCALE_DEG) == pytest.approx(1.0 / math.e)

    def test_fewer_members_lowers_it_in_proportion(self) -> None:
        assert raw_confidence(FIFTH, 0.0) == pytest.approx(FIFTH)

    @pytest.mark.parametrize(
        ("agreement", "spread"),
        [(0.0, 0.0), (1.5, 0.0), (1.0, -1.0), (1.0, math.inf)],
    )
    def test_impossible_inputs_are_refused(self, agreement: float, spread: float) -> None:
        with pytest.raises(ValueError, match=".+"):
            raw_confidence(agreement, spread)

    def test_a_non_positive_scale_is_refused(self) -> None:
        with pytest.raises(ValueError, match="scale must be positive"):
            raw_confidence(1.0, 1.0, scale_deg=0.0)


class TestCandidate:
    def test_a_lone_member_is_not_confident(self) -> None:
        # The failure this guards: a single member's pick has zero spread
        # because there is one number in it, and would otherwise score 1.0.
        alone = Candidate(pick=pick_at(100.0), n_members=1, n_total=5, spread_deg=0.0)
        assert alone.confidence == pytest.approx(FIFTH)
        assert alone.confidence < PERFECT

    def test_the_pick_carries_the_ensemble_confidence_not_the_fitters(self) -> None:
        candidate = Candidate(pick=pick_at(100.0), n_members=4, n_total=5, spread_deg=0.0)
        assert candidate.as_pick().confidence == pytest.approx(candidate.confidence)

    def test_an_impossible_agreement_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a possible agreement"):
            Candidate(pick=pick_at(100.0), n_members=6, n_total=5, spread_deg=0.0)

    def test_a_negative_spread_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot be negative"):
            Candidate(pick=pick_at(100.0), n_members=1, n_total=1, spread_deg=-1.0)


class TestGrouping:
    def test_members_that_agree_become_one_confident_candidate(self) -> None:
        per_member = [[pick_at(100.0 + offset)] for offset in (0.0, 0.01, -0.01, 0.02, 0.0)]
        grouped = group_picks(per_member, tolerance_m=TOLERANCE_M)
        assert len(grouped) == 1
        assert grouped[0].n_members == MEMBERS
        assert grouped[0].spread_deg == pytest.approx(0.0, abs=1e-9)
        assert grouped[0].confidence == pytest.approx(PERFECT)

    def test_members_that_disagree_on_orientation_score_lower(self) -> None:
        # Same depths, so the only thing that differs is which way they face.
        agreeing = [[pick_at(100.0, azimuth_deg=100.0)] for _ in range(4)]
        differing = [
            [pick_at(100.0, azimuth_deg=azimuth)] for azimuth in (60.0, 100.0, 140.0, 180.0)
        ]
        tight = group_picks(agreeing, tolerance_m=TOLERANCE_M)[0]
        loose = group_picks(differing, tolerance_m=TOLERANCE_M)[0]
        assert loose.spread_deg > tight.spread_deg
        assert loose.confidence < tight.confidence

    def test_picks_far_apart_are_different_features(self) -> None:
        per_member = [[pick_at(100.0), pick_at(105.0)] for _ in range(3)]
        grouped = group_picks(per_member, tolerance_m=TOLERANCE_M)
        assert len(grouped) == PAIR
        assert all(candidate.n_members == TRIO for candidate in grouped)

    def test_a_member_contributes_at_most_once_to_a_group(self) -> None:
        # Otherwise a member that fitted two sinusoids a centimetre apart would
        # make the ensemble look more unanimous than it is.
        per_member = [[pick_at(100.0), pick_at(100.05)], [pick_at(100.01)]]
        grouped = group_picks(per_member, tolerance_m=TOLERANCE_M)
        assert len(grouped) == 1
        assert grouped[0].n_members == PAIR
        assert grouped[0].n_total == PAIR

    def test_the_consensus_is_a_pick_a_member_actually_made(self) -> None:
        # Averaging orientations would invent a plane nobody proposed.
        azimuths = [60.0, 100.0, 140.0]
        per_member = [[pick_at(100.0, azimuth_deg=azimuth)] for azimuth in azimuths]
        candidate = group_picks(per_member, tolerance_m=TOLERANCE_M)[0]
        assert candidate.pick.azimuth_deg in azimuths

    def test_a_tolerance_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="tolerance must be positive"):
            group_picks([[pick_at(1.0)]], tolerance_m=0.0)

    def test_an_ensemble_of_nothing_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one member"):
            group_picks([], tolerance_m=TOLERANCE_M)

    def test_members_that_found_nothing_still_count_against_agreement(self) -> None:
        per_member: list[list[Pick]] = [[pick_at(100.0)], [], [], []]
        candidate = group_picks(per_member, tolerance_m=TOLERANCE_M)[0]
        assert candidate.n_total == QUARTET
        assert candidate.agreement == pytest.approx(0.25)


class TestCalibrator:
    def skewed(self) -> tuple[np.ndarray, list[bool]]:
        """Scores that are systematically over-confident."""
        rng = np.random.default_rng(0)
        scores = rng.uniform(0.0, 1.0, 400)
        truth = rng.uniform(0.0, 1.0, 400) < scores * 0.5
        return scores, [bool(value) for value in truth]

    def test_it_is_monotone(self) -> None:
        scores, correct = self.skewed()
        fitted = Calibrator.fit(scores, correct)
        assert np.all(np.diff(fitted.probabilities) >= MONOTONE_SLACK)

    def test_it_improves_a_skewed_score(self) -> None:
        scores, correct = self.skewed()
        fitted = Calibrator.fit(scores, correct)
        before = reliability(scores, correct, bins=BINS).expected_calibration_error
        after = reliability(fitted(scores), correct, bins=BINS).expected_calibration_error
        assert after < before - CALIBRATED_IS_BETTER_BY

    def test_it_holds_the_ends_rather_than_extrapolating(self) -> None:
        # Beyond the fitted data there is no evidence; a line drawn past it
        # would invent confidence exactly where there is least of it.
        fitted = Calibrator.fit([0.2, 0.4, 0.6], [False, True, True])
        assert float(fitted([0.0])[0]) == pytest.approx(float(fitted([0.2])[0]))
        assert float(fitted([1.0])[0]) == pytest.approx(float(fitted([0.6])[0]))

    def test_every_output_is_a_probability(self) -> None:
        scores, correct = self.skewed()
        out = Calibrator.fit(scores, correct)(scores)
        assert np.all((out >= 0.0) & (out <= 1.0))

    def test_mismatched_lengths_are_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot be paired"):
            Calibrator.fit([0.1, 0.2], [True])

    def test_too_few_picks_to_fit_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least"):
            Calibrator.fit([0.5], [True])

    def test_a_score_outside_zero_to_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            Calibrator.fit([0.5, 1.5], [True, False])


class TestReliability:
    def test_a_perfectly_calibrated_set_has_no_error(self) -> None:
        confidences = [0.05] * 100 + [0.95] * 100
        correct = [False] * 95 + [True] * 5 + [True] * 95 + [False] * 5
        curve = reliability(confidences, correct, bins=BINS)
        assert curve.expected_calibration_error == pytest.approx(0.0, abs=0.02)

    def test_confident_and_wrong_is_a_large_error(self) -> None:
        curve = reliability([0.95] * 100, [False] * 100, bins=BINS)
        assert curve.expected_calibration_error == pytest.approx(0.95, abs=0.01)

    def test_empty_bins_are_not_drawn(self) -> None:
        curve = reliability([0.95] * 10, [True] * 10, bins=BINS)
        assert len(curve.populated) == 1
        assert len(curve.bins) == BINS

    def test_the_table_has_a_row_per_populated_bin(self) -> None:
        curve = reliability([0.05] * 5 + [0.95] * 5, [True] * 10, bins=BINS)
        rows = [line for line in curve.as_markdown().splitlines() if line.startswith("| 0")]
        assert len(rows) == PAIR

    def test_nothing_measured_is_not_perfect_calibration(self) -> None:
        assert math.isnan(reliability([], [], bins=BINS).expected_calibration_error)


class TestReviewCurve:
    def points(self) -> tuple[ReviewPoint, ...]:
        confidences = [0.1, 0.2, 0.8, 0.9]
        correct = [False, False, True, True]
        return review_curve(confidences, correct, thresholds=[0.0, 0.5, 1.0])

    def test_reviewing_nothing_keeps_every_pick_and_its_errors(self) -> None:
        nothing = self.points()[0]
        assert nothing.review_share == pytest.approx(0.0)
        assert nothing.kept == QUARTET
        assert nothing.remaining_error_rate == pytest.approx(HALF)

    def test_a_threshold_that_catches_the_wrong_ones_removes_the_error(self) -> None:
        middle = self.points()[1]
        assert middle.review_share == pytest.approx(HALF)
        assert middle.remaining_errors == 0
        assert middle.remaining_error_rate == pytest.approx(0.0)

    def test_reviewing_everything_leaves_nothing_to_be_wrong_about(self) -> None:
        everything = self.points()[2]
        assert everything.kept == 0
        assert everything.remaining_error_rate == pytest.approx(0.0)

    def test_mismatched_lengths_are_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot be paired"):
            review_curve([0.1], [True, False], thresholds=[0.5])


class TestSegment:
    def network(self) -> DipNet:
        torch.manual_seed(0)
        return DipNet(ModelConfig(base_channels=4, blocks_per_stage=(1, 1)))

    def test_the_mask_is_the_shape_the_fitter_expects(self) -> None:
        image = flat_image()
        mask = segment(self.network(), image)
        assert mask.shape == image.image.shape
        assert mask.dtype == np.int16
        assert set(np.unique(mask)) <= CLASSES

    def test_a_pad_gap_is_always_background(self) -> None:
        image = flat_image()
        assert not np.any(segment(self.network(), image)[~image.pad_mask])

    def test_a_threshold_outside_zero_to_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="threshold must be in"):
            segment(self.network(), flat_image(), threshold=1.0)

    def test_it_leaves_the_network_in_the_mode_it_found_it(self) -> None:
        # The ensemble calls this between training runs in the same process;
        # flipping a network to eval and leaving it there is a quiet bug.
        network = self.network()
        network.train()
        segment(network, flat_image())
        assert network.training

    def test_a_higher_threshold_marks_no_more_pixels(self) -> None:
        network = self.network()
        image = flat_image()
        low = int(np.count_nonzero(segment(network, image, threshold=0.1)))
        high = int(np.count_nonzero(segment(network, image, threshold=0.9)))
        assert high <= low

    def test_one_forward_pass_gives_the_same_mask_as_many(self) -> None:
        # What the real-data threshold sweep rests on (GE-0033): the network is
        # run once per strip and re-cut, so these two must not be allowed to
        # drift apart.
        network = self.network()
        image = flat_image()
        once = predict(network, image)
        for threshold in (0.1, 0.5, 0.9):
            direct = segment(network, image, threshold=threshold)
            assert np.array_equal(once.mask_at(threshold), direct)

    def test_a_cached_prediction_refuses_an_impossible_cut(self) -> None:
        with pytest.raises(ValueError, match="threshold must be in"):
            predict(self.network(), flat_image()).mask_at(0.0)


class TestEnsemble:
    def checkpoint(self, tmp_path: Path, seed: int) -> Path:
        synth = SynthConfig.from_yaml()
        synth = dataclasses.replace(
            synth,
            strip=dataclasses.replace(
                synth.strip, depth_samples=TINY_DEPTH, azimuth_samples=TINY_AZIMUTH
            ),
        )
        config = TrainConfig(
            model=ModelConfig(base_channels=4, blocks_per_stage=(1, 1)),
            seed=seed,
            steps=1,
            batch_size=1,
            tile_height=TINY_DEPTH,
            shuffle_buffer=1,
            learning_rate=0.001,
            weight_decay=0.0,
            type_weight=1.0,
            dice_weight=0.0,
            device="cpu",
            log_every=1,
            val_every=1,
            val_batches=1,
            warmup_steps=0,
            min_lr_fraction=0.05,
            checkpoint_dir=tmp_path,
            checkpoint_name=f"member-{seed}.pt",
        )
        result = train(config, synth=synth, save=True)
        assert result.checkpoint is not None
        return result.checkpoint

    def test_members_load_with_the_seeds_that_made_them(self, tmp_path: Path) -> None:
        paths = [self.checkpoint(tmp_path, seed) for seed in (0, 1, 2)]
        ensemble = Ensemble.from_checkpoints(paths)
        assert ensemble.size == TRIO
        assert set(ensemble.seeds) == {0, 1, 2}

    def test_repeated_seeds_are_refused(self, tmp_path: Path) -> None:
        # Members that saw the same initialisation and the same data cannot
        # disagree informatively, so an "ensemble" of them reports perfect
        # confidence everywhere.
        path = self.checkpoint(tmp_path, 0)
        with pytest.raises(ValueError, match="which repeat"):
            Ensemble.from_checkpoints([path, path])

    def test_an_ensemble_needs_a_checkpoint(self) -> None:
        with pytest.raises(ValueError, match="at least one checkpoint"):
            Ensemble.from_checkpoints([])

    def test_members_and_seeds_must_pair_up(self, tmp_path: Path) -> None:
        paths = [self.checkpoint(tmp_path, seed) for seed in (0, 1)]
        loaded = Ensemble.from_checkpoints(paths)
        with pytest.raises(ValueError, match="every member must say which seed"):
            Ensemble(members=loaded.members, seeds=(0,))

    def test_each_member_is_read_at_its_own_threshold(self, tmp_path: Path) -> None:
        """Not one value across the ensemble (GE-0031).

        The threshold is a property of how skewed a member's on-feature head
        came out, and members trained from different seeds come out
        differently. Reading them all at one number puts some of them at the
        wrong operating point and then calls the difference disagreement -
        which is the signal the confidence is built from, so it would be
        measuring its own mistake.
        """
        paths = [self.checkpoint(tmp_path, seed) for seed in (0, 1)]
        ensemble = Ensemble.from_checkpoints(paths)
        assert len(ensemble.thresholds) == ensemble.size
        assert ensemble.member_thresholds() == ensemble.thresholds

    def test_an_override_forces_one_threshold_across_the_ensemble(self, tmp_path: Path) -> None:
        paths = [self.checkpoint(tmp_path, seed) for seed in (0, 1)]
        ensemble = Ensemble.from_checkpoints(paths)
        assert ensemble.member_thresholds(0.5) == (0.5, 0.5)

    def test_members_without_a_threshold_fall_back_to_a_half(self, tmp_path: Path) -> None:
        """The GE-0019 checkpoints on disk carry none and are still the comparison."""
        paths = [self.checkpoint(tmp_path, seed) for seed in (0, 1)]
        loaded = Ensemble.from_checkpoints(paths)
        legacy = Ensemble(members=loaded.members, seeds=loaded.seeds)
        assert legacy.member_thresholds() == (0.5, 0.5)

    def test_a_threshold_per_member_or_none_at_all(self, tmp_path: Path) -> None:
        paths = [self.checkpoint(tmp_path, seed) for seed in (0, 1)]
        loaded = Ensemble.from_checkpoints(paths)
        with pytest.raises(ValueError, match="belongs to one member's weights"):
            Ensemble(members=loaded.members, seeds=loaded.seeds, thresholds=(0.9,))


class TestThresholds:
    """Per-domain thresholds (GE-0033): one number per checkpoint is one too few."""

    def test_the_committed_file_loads(self) -> None:
        # The committed value is a fitted constant, so a test reads it rather
        # than trusting that the file parses.
        thresholds = Thresholds.from_yaml()
        assert thresholds.synthetic is None
        assert thresholds.real is not None
        assert 0.0 < thresholds.real < 1.0

    def test_synthetic_defers_to_the_checkpoint(self) -> None:
        # None means "whatever the weights were swept at", which is the right
        # answer on the only data the sweep can be done against.
        assert Thresholds(synthetic=None, real=0.9).for_domain("synthetic") is None

    def test_a_domain_it_does_not_know_is_refused(self) -> None:
        with pytest.raises(ValueError, match="domain must be one of"):
            Thresholds(synthetic=None, real=0.9).for_domain("granite")

    def test_a_stored_threshold_outside_zero_to_one_is_refused(self, tmp_path: Path) -> None:
        # A typo in the config would otherwise reach the fitter as a mask that
        # is empty or the whole wall.
        path = tmp_path / "predict.yaml"
        path.write_text("synthetic: null\nreal: 1.0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="threshold must be in"):
            Thresholds.from_yaml(path)

    def test_a_file_naming_neither_domain_is_all_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "predict.yaml"
        path.write_text("{}\n", encoding="utf-8")
        loaded = Thresholds.from_yaml(path)
        assert loaded.synthetic is None
        assert loaded.real is None
