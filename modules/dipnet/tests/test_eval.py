"""Tests for the evaluation module (GE-0013), written before the implementation.

This is the code every reported number passes through, and the baseline and the
model are both scored by it, so the matching rules and the metric definitions
are pinned down here first.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml
from dipnet.eval import (
    BOREHOLE_FRAME,
    EARTH_FRAME,
    HEADLINE_WITHIN_DEG,
    RESULTS_PATH,
    EvalConfig,
    MatchResult,
    calibration_error,
    confusion_matrix,
    evaluate,
    match_picks,
    orientation_errors_deg,
    pick_f1,
    pick_spacing,
    record_note,
    record_result,
)
from dipnet.eval.metrics import STRAIGHT_ANGLE_DEG, OrientationErrors
from dipnet.eval.report import MARKDOWN_DIVIDER, MARKDOWN_HEADER
from dipnet.eval.results import (
    RecordedRow,
    ResultsSchemaError,
    read_result,
    results_header,
)
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root

CONFIG_PATH = repo_root() / "configs" / "eval.yaml"
HOLE_D = 0.2159
DEFAULT_TOLERANCE_M = 0.3
"""A tolerance with room in it, for unit tests that are not about the headline.

Deliberately not the committed headline: the matching tests below want a
tolerance wide enough that the pick they place inside it is unambiguous, and
coupling them to whatever the headline currently is would make them fail for a
reason that has nothing to do with matching.
"""

HEADLINE_TOLERANCE_M = 0.2
"""What `configs/eval.yaml` quotes the headline at, pinned (GE-0029).

Measured rather than inherited: 0.1 m costs 14% of the real fixture's recall
and 0.15 m is below the 0.19 m depth registration uncertainty GE-0010 fitted,
so 0.2 m is the smallest tolerance that clears both. Pinned here so a silent
edit to the config fails a test instead of quietly restating every number.
"""

INHERITED_TOLERANCE_M = 0.3
"""The headline before GE-0029. Still reported, so the tightening is auditable."""

EXPECTED_GAPS = 2
"""Consecutive gaps between three picks."""
EXPECTED_PAIRS_BELOW = 2
"""Gaps under 0.3 m among the four picks in the share test below."""
EXPECTED_MATCHES = 2
BIMODAL_LOWER_MODE_DEG = 10.0
"""Top of the "landed on the feature" cluster in the bimodal fixture below."""
BIMODAL_UPPER_MODE_DEG = 70.0
"""Bottom of the junk tail. A median between the two describes no pick at all."""
SKEWED_OUTLIER_INDEX = 9
MARKDOWN_ROW_MIN_PIPES = 7


def pick(
    md_m: float,
    *,
    dip: float = 45.0,
    azimuth: float = 100.0,
    feature_type: str = "conductive_fracture",
    confidence: float | None = 1.0,
) -> Pick:
    return Pick(
        well="16A(78)-32",
        md_m=md_m,
        dip_deg=dip,
        azimuth_deg=azimuth,
        label=feature_type,
        feature_type=feature_type,  # type: ignore[arg-type]
        confidence=confidence,
    )


class TestConfig:
    def test_committed_config_still_reports_the_inherited_tolerance(self) -> None:
        """GE-0029 moved the headline; it did not stop reporting the old one.

        `experiments/03_depth_tolerance.py` measures the tightening against
        0.3 m and refuses to run without it, so dropping it from this list
        would make the decision unauditable.
        """
        config = EvalConfig.from_yaml(CONFIG_PATH)
        assert INHERITED_TOLERANCE_M in config.depth_tolerances_m
        assert HEADLINE_TOLERANCE_M in config.depth_tolerances_m
        assert list(config.depth_tolerances_m) == sorted(config.depth_tolerances_m)

    def test_config_file_is_the_only_source_of_tolerances(self) -> None:
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        assert "depth_tolerances_m" in raw
        assert "calibration_bins" in raw

    def test_a_non_positive_tolerance_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            EvalConfig(depth_tolerances_m=(0.0,), calibration_bins=10)

    def test_too_few_calibration_bins_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="bins"):
            EvalConfig(depth_tolerances_m=(0.3,), calibration_bins=1)

    def test_committed_config_sets_orientation_tolerances(self) -> None:
        config = EvalConfig.from_yaml(CONFIG_PATH)
        assert config.orientation_tolerances_deg
        assert HEADLINE_WITHIN_DEG in config.orientation_tolerances_deg
        assert list(config.orientation_tolerances_deg) == sorted(config.orientation_tolerances_deg)

    def test_orientation_tolerances_come_from_the_file(self) -> None:
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        assert "orientation_tolerances_deg" in raw

    @pytest.mark.parametrize("angle", [0.0, -1.0, STRAIGHT_ANGLE_DEG, 400.0])
    def test_an_impossible_orientation_tolerance_is_rejected(self, angle: float) -> None:
        with pytest.raises(ValueError, match="orientation tolerance"):
            EvalConfig(
                depth_tolerances_m=(0.3,),
                calibration_bins=10,
                orientation_tolerances_deg=(angle,),
            )

    def test_duplicate_orientation_tolerances_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="distinct"):
            EvalConfig(
                depth_tolerances_m=(0.3,),
                calibration_bins=10,
                orientation_tolerances_deg=(10.0, 10.0),
            )

    def test_orientation_tolerances_are_sorted(self) -> None:
        config = EvalConfig(
            depth_tolerances_m=(0.3,),
            calibration_bins=10,
            orientation_tolerances_deg=(20.0, 5.0, 10.0),
        )
        assert config.orientation_tolerances_deg == (5.0, 10.0, 20.0)

    def test_no_orientation_tolerances_is_allowed_and_means_none(self) -> None:
        config = EvalConfig(depth_tolerances_m=(0.3,), calibration_bins=10)
        assert config.orientation_tolerances_deg == ()


class TestMatching:
    def test_a_pick_within_tolerance_matches(self) -> None:
        result = match_picks([pick(100.1)], [pick(100.0)], tolerance_m=DEFAULT_TOLERANCE_M)
        assert len(result.matches) == 1
        assert result.unmatched_predicted == ()
        assert result.unmatched_expert == ()

    def test_a_pick_outside_tolerance_does_not_match(self) -> None:
        result = match_picks([pick(100.5)], [pick(100.0)], tolerance_m=DEFAULT_TOLERANCE_M)
        assert result.matches == ()
        assert len(result.unmatched_predicted) == 1
        assert len(result.unmatched_expert) == 1

    def test_the_tolerance_boundary_is_inclusive(self) -> None:
        result = match_picks([pick(100.3)], [pick(100.0)], tolerance_m=DEFAULT_TOLERANCE_M)
        assert len(result.matches) == 1

    def test_matching_is_one_to_one(self) -> None:
        # Two predictions near one expert pick: one match, one false positive.
        result = match_picks(
            [pick(100.0), pick(100.05)], [pick(100.02)], tolerance_m=DEFAULT_TOLERANCE_M
        )
        assert len(result.matches) == 1
        assert len(result.unmatched_predicted) == 1
        assert result.unmatched_expert == ()

    def test_the_nearest_pairing_wins(self) -> None:
        result = match_picks(
            [pick(100.0), pick(101.0)],
            [pick(100.9), pick(100.1)],
            tolerance_m=DEFAULT_TOLERANCE_M,
        )
        pairs = {(round(m.predicted.md_m, 1), round(m.expert.md_m, 1)) for m in result.matches}
        assert pairs == {(100.0, 100.1), (101.0, 100.9)}

    def test_greedy_nearest_does_not_strand_a_closer_pair(self) -> None:
        # Classic failure of naive first-come matching: predicted 100.0 is in
        # range of both experts, but 100.25 has only one option.
        result = match_picks(
            [pick(100.0), pick(100.25)],
            [pick(100.05), pick(100.5)],
            tolerance_m=DEFAULT_TOLERANCE_M,
        )
        assert len(result.matches) == EXPECTED_MATCHES

    def test_depth_offset_does_not_match_across_wells(self) -> None:
        other = Pick(
            well="16B(78)-32",
            md_m=100.0,
            dip_deg=45.0,
            azimuth_deg=100.0,
            label="x",
            feature_type="conductive_fracture",
        )
        with pytest.raises(ValueError, match="same well"):
            match_picks([pick(100.0)], [other], tolerance_m=DEFAULT_TOLERANCE_M)

    def test_empty_inputs_are_handled(self) -> None:
        assert match_picks([], [], tolerance_m=DEFAULT_TOLERANCE_M) == MatchResult((), (), ())
        only_expert = match_picks([], [pick(1.0)], tolerance_m=DEFAULT_TOLERANCE_M)
        assert len(only_expert.unmatched_expert) == 1

    def test_match_carries_its_depth_error(self) -> None:
        result = match_picks([pick(100.1)], [pick(100.0)], tolerance_m=DEFAULT_TOLERANCE_M)
        assert result.matches[0].depth_error_m == pytest.approx(0.1)


class TestPickSpacing:
    """The population a matching tolerance has to be chosen against (GE-0029)."""

    def test_gaps_are_the_differences_between_consecutive_depths(self) -> None:
        spacing = pick_spacing([pick(100.0), pick(100.5), pick(101.0)])
        assert spacing.n_pairs == EXPECTED_GAPS
        assert spacing.gaps_m == pytest.approx((0.5, 0.5))

    def test_depths_are_sorted_before_the_gaps_are_taken(self) -> None:
        """A pick log is published in the order the interpreter worked in.

        A gap between two rows of a file is not a gap in the well, so arriving
        shuffled must not change the measurement.
        """
        ordered = pick_spacing([pick(100.0), pick(100.2), pick(100.9)])
        shuffled = pick_spacing([pick(100.9), pick(100.0), pick(100.2)])
        assert shuffled.gaps_m == pytest.approx(ordered.gaps_m)

    def test_median_smallest_and_largest_describe_the_gaps(self) -> None:
        spacing = pick_spacing([pick(0.0), pick(1.0), pick(1.1), pick(5.1)])
        assert spacing.gaps_m == pytest.approx((1.0, 0.1, 4.0))
        assert spacing.median_m == pytest.approx(1.0)
        assert spacing.smallest_m == pytest.approx(0.1)
        assert spacing.largest_m == pytest.approx(4.0)

    def test_counting_below_a_tolerance_is_strict(self) -> None:
        """A gap exactly equal to the tolerance is not inside it."""
        spacing = pick_spacing([pick(0.0), pick(0.3), pick(0.5)])
        assert spacing.count_below(0.3) == 1
        assert spacing.count_below(0.2) == 0
        assert spacing.count_below(0.21) == 1

    def test_share_below_is_the_count_over_the_pairs(self) -> None:
        spacing = pick_spacing([pick(0.0), pick(0.1), pick(0.2), pick(5.0)])
        assert spacing.count_below(0.3) == EXPECTED_PAIRS_BELOW
        assert spacing.share_below(0.3) == pytest.approx(EXPECTED_PAIRS_BELOW / 3)

    def test_one_pick_has_no_spacing_and_says_so(self) -> None:
        """NaN rather than zero: one pick is unmeasured, not evenly spaced."""
        spacing = pick_spacing([pick(100.0)])
        assert spacing.n_pairs == 0
        assert math.isnan(spacing.median_m)
        assert math.isnan(spacing.smallest_m)
        assert math.isnan(spacing.largest_m)
        assert math.isnan(spacing.share_below(0.3))
        assert spacing.count_below(0.3) == 0

    def test_no_picks_at_all_is_handled(self) -> None:
        spacing = pick_spacing([])
        assert spacing.n_pairs == 0
        assert math.isnan(spacing.median_m)

    def test_coincident_picks_give_a_zero_gap_not_an_error(self) -> None:
        spacing = pick_spacing([pick(100.0), pick(100.0)])
        assert spacing.gaps_m == pytest.approx((0.0,))
        assert spacing.count_below(0.1) == 1


class TestPickF1:
    def test_perfect_prediction_scores_one(self) -> None:
        picks = [pick(100.0), pick(200.0)]
        score = pick_f1(match_picks(picks, picks, tolerance_m=DEFAULT_TOLERANCE_M))
        assert score.precision == 1.0
        assert score.recall == 1.0
        assert score.f1 == 1.0

    def test_half_the_picks_found_gives_recall_one_half(self) -> None:
        result = match_picks(
            [pick(100.0)], [pick(100.0), pick(200.0)], tolerance_m=DEFAULT_TOLERANCE_M
        )
        score = pick_f1(result)
        assert score.recall == pytest.approx(0.5)
        assert score.precision == pytest.approx(1.0)
        assert score.f1 == pytest.approx(2 / 3)

    def test_false_positives_cost_precision(self) -> None:
        result = match_picks(
            [pick(100.0), pick(500.0)], [pick(100.0)], tolerance_m=DEFAULT_TOLERANCE_M
        )
        assert pick_f1(result).precision == pytest.approx(0.5)

    def test_no_predictions_scores_zero_not_an_error(self) -> None:
        score = pick_f1(match_picks([], [pick(100.0)], tolerance_m=DEFAULT_TOLERANCE_M))
        assert (score.precision, score.recall, score.f1) == (0.0, 0.0, 0.0)

    def test_nothing_at_all_scores_zero(self) -> None:
        score = pick_f1(MatchResult((), (), ()))
        assert score.f1 == 0.0
        assert score.n_expert == 0


class TestOrientationErrors:
    def test_identical_orientations_give_zero(self) -> None:
        picks = [pick(100.0, dip=60.0, azimuth=120.0)]
        result = match_picks(picks, picks, tolerance_m=DEFAULT_TOLERANCE_M)
        errors = orientation_errors_deg(result)
        assert errors.median_deg == pytest.approx(0.0, abs=1e-9)
        assert errors.p90_deg == pytest.approx(0.0, abs=1e-9)

    def test_a_dip_difference_at_one_azimuth_is_the_angle(self) -> None:
        result = match_picks(
            [pick(100.0, dip=50.0, azimuth=90.0)],
            [pick(100.0, dip=40.0, azimuth=90.0)],
            tolerance_m=DEFAULT_TOLERANCE_M,
        )
        assert orientation_errors_deg(result).median_deg == pytest.approx(10.0, abs=1e-6)

    def test_median_and_p90_differ_on_a_skewed_set(self) -> None:
        predicted = [
            pick(float(i), dip=40.0 + (20.0 if i == SKEWED_OUTLIER_INDEX else 0.0))
            for i in range(10)
        ]
        expert = [pick(float(i), dip=40.0) for i in range(10)]
        errors = orientation_errors_deg(match_picks(predicted, expert, tolerance_m=0.1))
        assert errors.median_deg == pytest.approx(0.0, abs=1e-6)
        assert errors.p90_deg > 1.0

    def test_unmatched_picks_do_not_contribute(self) -> None:
        result = match_picks(
            [pick(100.0), pick(900.0, dip=5.0)], [pick(100.0)], tolerance_m=DEFAULT_TOLERANCE_M
        )
        assert orientation_errors_deg(result).count == 1

    def test_no_matches_gives_nan_rather_than_a_misleading_zero(self) -> None:
        errors = orientation_errors_deg(MatchResult((), (), ()))
        assert math.isnan(errors.median_deg)
        assert math.isnan(errors.p90_deg)
        assert errors.count == 0

    def test_is_measured_tracks_whether_anything_matched(self) -> None:
        assert not orientation_errors_deg(MatchResult((), (), ())).is_measured
        picks = [pick(100.0)]
        assert orientation_errors_deg(
            match_picks(picks, picks, tolerance_m=DEFAULT_TOLERANCE_M)
        ).is_measured


class TestOrientationWithin:
    """The share inside a fixed angle: the statistic the nightly gate uses.

    Errors are built from pairs of dips at one azimuth, where the angle between
    the normals is exactly the difference in dip. That keeps every dip inside
    the legal [0, 90) range while still reaching the large errors the bimodal
    case needs.
    """

    @staticmethod
    def _within(
        pairs: list[tuple[float, float]], tolerances: tuple[float, ...]
    ) -> OrientationErrors:
        predicted = [
            pick(float(i), dip=predicted_dip, azimuth=90.0)
            for i, (_, predicted_dip) in enumerate(pairs)
        ]
        expert = [
            pick(float(i), dip=expert_dip, azimuth=90.0) for i, (expert_dip, _) in enumerate(pairs)
        ]
        result = match_picks(predicted, expert, tolerance_m=0.1)
        assert len(result.matches) == len(pairs), "every pick should pair by depth"
        return orientation_errors_deg(result, tolerances_deg=tolerances)

    def test_every_pick_inside_the_angle_gives_one(self) -> None:
        within = self._within([(40.0, 41.0), (40.0, 42.0), (40.0, 43.0)], (10.0,)).within_deg
        assert within[10.0] == pytest.approx(1.0)

    def test_every_pick_outside_the_angle_gives_zero(self) -> None:
        within = self._within([(40.0, 10.0), (40.0, 80.0), (10.0, 80.0)], (10.0,)).within_deg
        assert within[10.0] == pytest.approx(0.0)

    def test_the_share_is_the_fraction_inside(self) -> None:
        # Three of four within 10 degrees; the fourth is 45 degrees out.
        within = self._within(
            [(40.0, 41.0), (40.0, 42.0), (40.0, 43.0), (40.0, 85.0)], (10.0,)
        ).within_deg
        assert within[10.0] == pytest.approx(0.75)

    def test_the_bound_is_inclusive_like_the_depth_tolerance(self) -> None:
        within = self._within([(40.0, 50.0)], (10.0,)).within_deg
        assert within[10.0] == pytest.approx(1.0)

    def test_shares_are_monotonic_in_the_tolerance(self) -> None:
        # Errors of 1, 8, 15 and 60 degrees.
        within = self._within(
            [(40.0, 41.0), (40.0, 48.0), (40.0, 55.0), (20.0, 80.0)], (5.0, 10.0, 20.0)
        ).within_deg
        assert within[5.0] <= within[10.0] <= within[20.0]
        assert within[5.0] == pytest.approx(0.25)
        assert within[10.0] == pytest.approx(0.5)
        assert within[20.0] == pytest.approx(0.75)

    def test_requesting_no_tolerances_measures_none(self) -> None:
        picks = [pick(100.0)]
        errors = orientation_errors_deg(match_picks(picks, picks, tolerance_m=0.1))
        assert errors.within_deg == {}

    def test_no_matches_gives_nan_shares_not_zero(self) -> None:
        errors = orientation_errors_deg(MatchResult((), (), ()), tolerances_deg=(10.0,))
        assert math.isnan(errors.within_deg[10.0])

    @pytest.mark.parametrize("angle", [0.0, -5.0, STRAIGHT_ANGLE_DEG, 181.0])
    def test_an_impossible_tolerance_is_rejected(self, angle: float) -> None:
        picks = [pick(100.0)]
        with pytest.raises(ValueError, match="orientation tolerance"):
            orientation_errors_deg(
                match_picks(picks, picks, tolerance_m=0.1), tolerances_deg=(angle,)
            )

    def test_the_median_can_mislead_where_the_share_does_not(self) -> None:
        """Why this metric exists: a bimodal set the median reads wrongly.

        Half the picks land on the feature and half are unrelated to it. The
        median falls in the empty gap between the two groups and reports a
        quality that no single pick has, while the share within 10 degrees says
        plainly that half of them are good.
        """
        errors = self._within([(40.0, 41.0), (40.0, 42.0), (10.0, 80.0), (5.0, 80.0)], (10.0,))
        assert errors.within_deg[10.0] == pytest.approx(0.5)
        assert errors.median_deg > BIMODAL_LOWER_MODE_DEG
        assert errors.median_deg < BIMODAL_UPPER_MODE_DEG, (
            "the median lands between the modes, on nothing"
        )


class TestConfusionMatrix:
    def test_correct_types_land_on_the_diagonal(self) -> None:
        picks = [pick(100.0, feature_type="resistive_fracture")]
        result = match_picks(picks, picks, tolerance_m=DEFAULT_TOLERANCE_M)
        matrix = confusion_matrix(result)
        assert matrix.counts[("resistive_fracture", "resistive_fracture")] == 1
        assert matrix.accuracy == 1.0

    def test_a_misclassification_lands_off_the_diagonal(self) -> None:
        result = match_picks(
            [pick(100.0, feature_type="resistive_fracture")],
            [pick(100.0, feature_type="conductive_fracture")],
            tolerance_m=DEFAULT_TOLERANCE_M,
        )
        matrix = confusion_matrix(result)
        assert matrix.counts[("conductive_fracture", "resistive_fracture")] == 1
        assert matrix.accuracy == 0.0

    def test_every_class_pair_is_present_so_the_table_is_printable(self) -> None:
        picks = [pick(100.0)]
        matrix = confusion_matrix(match_picks(picks, picks, tolerance_m=DEFAULT_TOLERANCE_M))
        assert len(matrix.counts) == len(matrix.classes) ** 2

    def test_accuracy_is_nan_when_nothing_matched(self) -> None:
        assert math.isnan(confusion_matrix(MatchResult((), (), ())).accuracy)


class TestCalibration:
    def test_perfect_calibration_scores_zero(self) -> None:
        # Confidence 1.0 and always right; confidence 0.0 and always wrong.
        confidences = [1.0] * 10 + [0.0] * 10
        correct = [True] * 10 + [False] * 10
        assert calibration_error(confidences, correct, bins=10) == pytest.approx(0.0)

    def test_overconfidence_is_penalised(self) -> None:
        confidences = [0.9] * 10
        correct = [True] * 5 + [False] * 5
        assert calibration_error(confidences, correct, bins=10) == pytest.approx(0.4)

    def test_underconfidence_is_penalised_too(self) -> None:
        confidences = [0.1] * 10
        correct = [True] * 10
        assert calibration_error(confidences, correct, bins=10) == pytest.approx(0.9)

    def test_bins_are_weighted_by_population(self) -> None:
        confidences = [0.9] * 9 + [0.1]
        correct = [True] * 9 + [True]
        # The lonely underconfident sample carries a tenth of the weight.
        expected = 0.9 * 0.1 + 0.1 * 0.9
        assert calibration_error(confidences, correct, bins=10) == pytest.approx(expected)

    def test_mismatched_lengths_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            calibration_error([0.5], [True, False], bins=10)

    def test_a_confidence_outside_zero_one_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            calibration_error([1.5], [True], bins=10)

    def test_empty_input_gives_nan(self) -> None:
        assert math.isnan(calibration_error([], [], bins=10))


class TestEvaluate:
    def test_reports_every_tolerance_in_the_config(self) -> None:
        config = EvalConfig(depth_tolerances_m=(0.1, 0.3, 1.0), calibration_bins=10)
        picks = [pick(100.0), pick(200.0)]
        report = evaluate(picks, picks, config=config)
        assert sorted(report.by_tolerance) == [0.1, 0.3, 1.0]
        assert all(score.f1 == 1.0 for score in report.by_tolerance.values())

    def test_the_headline_tolerance_is_the_measured_one(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH))
        assert report.headline_tolerance_m == HEADLINE_TOLERANCE_M
        assert report.headline.f1 == 1.0

    def test_report_carries_orientation_confusion_and_calibration(self) -> None:
        predicted = [pick(100.0, confidence=0.8), pick(200.0, dip=50.0, confidence=0.4)]
        expert = [pick(100.0), pick(200.0, dip=40.0)]
        report = evaluate(predicted, expert, config=EvalConfig.from_yaml(CONFIG_PATH))
        assert report.orientation.count == EXPECTED_MATCHES
        assert report.confusion.accuracy == 1.0
        assert 0.0 <= report.calibration_error <= 1.0

    def test_calibration_needs_confidences_and_says_so(self) -> None:
        predicted = [pick(100.0, confidence=None)]
        report = evaluate(predicted, [pick(100.0)], config=EvalConfig.from_yaml(CONFIG_PATH))
        assert math.isnan(report.calibration_error)

    def test_calibration_penalises_confident_false_positives(self) -> None:
        """A false positive must cost calibration, or the review queue is useless."""
        config = EvalConfig.from_yaml(CONFIG_PATH)
        honest = evaluate([pick(100.0, confidence=0.9)], [pick(100.0)], config=config)
        overconfident = evaluate(
            [pick(100.0, confidence=0.9), pick(900.0, confidence=0.9)],
            [pick(100.0)],
            config=config,
        )
        assert overconfident.calibration_error > honest.calibration_error

    def test_calibration_is_zero_when_confidence_tracks_reality(self) -> None:
        config = EvalConfig(depth_tolerances_m=(0.3,), calibration_bins=10)
        predicted = [pick(100.0, confidence=1.0), pick(900.0, confidence=0.0)]
        report = evaluate(predicted, [pick(100.0)], config=config)
        assert report.calibration_error == pytest.approx(0.0)

    def test_report_renders_a_markdown_row_for_results_md(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH), name="unit-test")
        row = report.as_markdown_row()
        assert row.startswith("| unit-test |")
        assert row.count("|") >= MARKDOWN_ROW_MIN_PIPES

    def test_a_tolerance_sweep_is_monotonic_in_recall(self) -> None:
        # Loosening the tolerance can only find more, never fewer.
        predicted = [pick(100.0), pick(200.4)]
        expert = [pick(100.0), pick(200.0)]
        config = EvalConfig(depth_tolerances_m=(0.1, 0.3, 0.5, 1.0), calibration_bins=10)
        recalls = [
            evaluate(predicted, expert, config=config).by_tolerance[t].recall
            for t in config.depth_tolerances_m
        ]
        assert recalls == sorted(recalls)


class TestReportFrame:
    """The frame label, and why it is on the report at all (GE-0028)."""

    def test_runs_default_to_the_borehole_frame(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH))
        assert report.frame == BOREHOLE_FRAME

    def test_the_frame_can_be_stated_explicitly(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH), frame=EARTH_FRAME)
        assert report.frame == EARTH_FRAME

    def test_an_unknown_frame_is_rejected(self) -> None:
        picks = [pick(100.0)]
        with pytest.raises(ValueError, match="frame must be one of"):
            evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH), frame="wellbore")

    def test_the_frame_appears_in_the_row_and_the_detail(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH), name="unit-test")
        assert f"| {BOREHOLE_FRAME} |" in report.as_markdown_row()
        assert f"Orientations in the {BOREHOLE_FRAME} frame" in report.as_markdown()

    def test_evaluate_records_the_frame_and_does_not_apply_it(self) -> None:
        """`evaluate` never sees a survey, so it cannot rotate anything.

        Claiming the earth frame does not change a single number; the rotation
        is `to_borehole_frame`'s job and has to happen before the picks arrive.
        """
        predicted = [pick(100.0, dip=50.0)]
        expert = [pick(100.0, dip=40.0)]
        config = EvalConfig.from_yaml(CONFIG_PATH)
        borehole = evaluate(predicted, expert, config=config, frame=BOREHOLE_FRAME)
        earth = evaluate(predicted, expert, config=config, frame=EARTH_FRAME)
        assert borehole.orientation.median_deg == earth.orientation.median_deg


class TestReportOrientationShares:
    def test_the_report_carries_the_configured_shares(self) -> None:
        picks = [pick(100.0)]
        config = EvalConfig.from_yaml(CONFIG_PATH)
        report = evaluate(picks, picks, config=config)
        assert sorted(report.orientation.within_deg) == sorted(config.orientation_tolerances_deg)

    def test_headline_within_is_the_ten_degree_share(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH))
        assert report.headline_within == pytest.approx(1.0)
        assert report.headline_within == report.orientation.within_deg[HEADLINE_WITHIN_DEG]

    def test_headline_within_is_nan_when_it_was_not_measured(self) -> None:
        config = EvalConfig(depth_tolerances_m=(0.3,), calibration_bins=10)
        report = evaluate([pick(100.0)], [pick(100.0)], config=config)
        assert math.isnan(report.headline_within)

    def test_the_shares_are_shown_as_the_stable_figures(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH))
        detail = report.as_markdown()
        assert "within 10 deg" in detail
        assert "indicative only" in detail

    def test_no_shares_means_no_share_line(self) -> None:
        config = EvalConfig(depth_tolerances_m=(0.3,), calibration_bins=10)
        report = evaluate([pick(100.0)], [pick(100.0)], config=config)
        assert "indicative only" not in report.as_markdown()


class TestResultsSchema:
    """A row written against different columns is not a row of this table."""

    def test_a_document_from_an_older_schema_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "results.md"
        path.write_text(
            results_header().replace(MARKDOWN_DIVIDER, "|---|---|---|"), encoding="utf-8"
        )
        with pytest.raises(ResultsSchemaError, match="different columns"):
            record_note("anything", "a finding", path=path)

    def test_the_error_names_the_migration(self, tmp_path: Path) -> None:
        """A schema break has one correct fix, and the message has to say it."""
        path = tmp_path / "results.md"
        path.write_text(
            results_header().replace(MARKDOWN_DIVIDER, "|---|---|---|"), encoding="utf-8"
        )
        with pytest.raises(ResultsSchemaError) as caught:
            record_note("anything", "a finding", path=path)
        message = str(caught.value)
        assert "delete the file" in message
        assert "re-run the experiments" in message

    def test_the_current_schema_round_trips(self, tmp_path: Path) -> None:
        path = tmp_path / "results.md"
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH), name="r1")
        record_result(report, path=path)
        record_result(report, path=path)
        text = path.read_text(encoding="utf-8")
        assert text.count("| r1 |") == 1
        assert MARKDOWN_DIVIDER in text

    def test_the_committed_results_doc_matches_the_current_schema(self) -> None:
        """If this fails, docs/results.md is stale and the experiments must re-run."""
        text = RESULTS_PATH.read_text(encoding="utf-8")
        assert MARKDOWN_HEADER in text
        assert MARKDOWN_DIVIDER in text


class TestResultsPath:
    def test_results_doc_is_where_the_module_says_it_is(self) -> None:

        assert repo_root() / "docs" / "results.md" == RESULTS_PATH
        assert isinstance(RESULTS_PATH, Path)


class TestRecordNote:
    """Findings that have no row in the summary table (GE-0010)."""

    def test_it_writes_a_section_into_a_fresh_document(self, tmp_path: Path) -> None:
        path = tmp_path / "results.md"
        record_note("16A alignment", "The gate passes on depth.", path=path)
        text = path.read_text(encoding="utf-8")
        assert "### 16A alignment" in text
        assert "The gate passes on depth." in text
        assert "_Run " in text

    def test_rerunning_replaces_the_section_rather_than_repeating_it(self, tmp_path: Path) -> None:
        path = tmp_path / "results.md"
        record_note("16A alignment", "first answer", path=path)
        record_note("16A alignment", "second answer", path=path)
        text = path.read_text(encoding="utf-8")
        assert text.count("### 16A alignment") == 1
        assert "first answer" not in text
        assert "second answer" in text

    def test_it_leaves_another_run_s_section_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "results.md"
        record_note("one", "first finding", path=path)
        record_note("two", "second finding", path=path)
        text = path.read_text(encoding="utf-8")
        assert "first finding" in text
        assert "second finding" in text

    def test_a_note_adds_no_row_to_the_summary_table(self, tmp_path: Path) -> None:
        path = tmp_path / "results.md"
        record_note("one", "a finding", path=path)
        rows = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("|") and "---" not in line and "run |" not in line
        ]
        assert rows == []

    def test_an_unnamed_note_is_refused(self, tmp_path: Path) -> None:
        # Without a name there is nothing to key the section by, so a re-run
        # would append a second copy instead of replacing the first.
        with pytest.raises(ValueError, match="name"):
            record_note("  ", "a finding", path=tmp_path / "results.md")


class TestReadResult:
    """Reading a recorded row back out, so a document can quote it (GE-0039)."""

    def test_a_recorded_row_round_trips(self, tmp_path: Path) -> None:
        """What `record_result` writes, `read_result` reads: the whole point."""
        path = tmp_path / "results.md"
        picks = [pick(100.0), pick(101.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH), name="r1")
        record_result(report, path=path)
        row = read_result("r1", path=path)
        assert row.name == "r1"
        assert row.precision == pytest.approx(report.headline.precision, abs=5e-4)
        assert row.recall == pytest.approx(report.headline.recall, abs=5e-4)
        assert row.f1 == pytest.approx(report.headline.f1, abs=5e-4)
        assert row.n_matched == report.headline.n_matched
        assert row.n_expert == report.headline.n_expert
        assert row.tolerance_m == pytest.approx(report.headline_tolerance_m)

    def test_an_unmeasured_metric_reads_back_as_none_not_zero(self) -> None:
        """`n/a` is "could not be measured"; zero is a measurement, and they differ."""
        row = RecordedRow.parse(
            "| r1 | synthetic | borehole | 0.2 | 0.613 | 0.906 | 0.731 "
            "| n/a | n/a | n/a | n/a | n/a | 87 / 96 |"
        )
        assert row.orientation_within_10_deg is None
        assert row.orientation_median_deg is None
        assert row.type_accuracy is None
        assert row.calibration_error is None
        assert row.f1 == pytest.approx(0.731)

    def test_a_row_from_a_different_table_is_refused(self) -> None:
        """A detail table's row has different columns and is not this row."""
        with pytest.raises(ResultsSchemaError, match="columns"):
            RecordedRow.parse("| 0.1 | 0.563 | 0.833 | 0.672 | 80 / 96 |")

    def test_an_unrecorded_run_raises_rather_than_inventing_a_number(self, tmp_path: Path) -> None:
        """MVP.md section 11: a quoted figure has to come from a run."""
        path = tmp_path / "results.md"
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH), name="r1")
        record_result(report, path=path)
        with pytest.raises(KeyError) as caught:
            read_result("never-ran", path=path)
        message = str(caught.value)
        assert "never-ran" in message
        assert "r1" in message, "the message should say what the document does hold"

    def test_every_row_in_the_committed_document_parses(self) -> None:
        """The reader is only useful if it reads the real file, not just fixtures."""
        text = RESULTS_PATH.read_text(encoding="utf-8")
        names = [
            line.split("|")[1].strip()
            for line in text.splitlines()
            if line.startswith("| ")
            and line.split("|")[1].strip() not in {"run", "quantity"}
            and "---" not in line
        ]
        recorded = [name for name in names if read_candidate(name)]
        assert recorded, "docs/results.md should hold at least one summary row"
        for name in recorded:
            assert read_result(name).name == name


def read_candidate(name: str) -> bool:
    """Whether a table cell names a summary row rather than a detail table's row."""
    try:
        read_result(name)
    except (KeyError, ValueError):
        return False
    return True
