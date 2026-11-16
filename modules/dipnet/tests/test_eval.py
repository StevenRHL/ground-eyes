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
    RESULTS_PATH,
    EvalConfig,
    MatchResult,
    calibration_error,
    confusion_matrix,
    evaluate,
    match_picks,
    orientation_errors_deg,
    pick_f1,
    record_note,
)
from dipnet.io.picks import Pick
from dipnet.io.registry import repo_root

CONFIG_PATH = repo_root() / "configs" / "eval.yaml"
HOLE_D = 0.2159
DEFAULT_TOLERANCE_M = 0.3
EXPECTED_MATCHES = 2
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
    def test_committed_config_loads_and_has_the_mvp_tolerance(self) -> None:
        config = EvalConfig.from_yaml(CONFIG_PATH)
        assert DEFAULT_TOLERANCE_M in config.depth_tolerances_m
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

    def test_the_headline_tolerance_is_the_mvp_one(self) -> None:
        picks = [pick(100.0)]
        report = evaluate(picks, picks, config=EvalConfig.from_yaml(CONFIG_PATH))
        assert report.headline_tolerance_m == DEFAULT_TOLERANCE_M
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
