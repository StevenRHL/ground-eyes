"""Experiment 16's naming and table (GE-0075); the scoring is experiment 05's, tested there."""

from __future__ import annotations

import importlib
import math

experiment = importlib.import_module("16_real_labels")


class TestNames:
    def test_rows_are_named_by_predictor_and_well_and_never_collide_with_05(self) -> None:
        names = {
            experiment.row_name(p, w)
            for p in ("hough", "edge-ransac", "synthetic", "finetuned", "finetuned-pixelcut")
            for w in experiment.WELL_SLUG
        }
        assert len(names) == 10  # noqa: PLR2004
        assert all(name.startswith("16-") for name in names)

    def test_each_well_scores_its_own_split(self) -> None:
        assert experiment.SPLITS == {"16A(78)-32": "test", "16B(78)-32": "cross_well"}

    def test_the_16a_blocks_match_the_headline(self) -> None:
        first = importlib.import_module("05_first_real_eval")
        assert first.DEFAULT_BLOCKS == experiment.BLOCKS


class TestQuote:
    def test_missing_and_nan_read_as_not_available(self) -> None:
        assert experiment._q(None) == "n/a"
        assert experiment._q(math.nan) == "n/a"
        assert experiment._q(0.12345) == "0.123"


class TestPickCut:
    def test_the_grid_includes_the_pixel_choice_so_the_sweep_shows_moving_off_it(self) -> None:
        assert 0.74 in experiment.PICK_GRID  # noqa: PLR2004
        assert list(experiment.PICK_GRID) == sorted(experiment.PICK_GRID)

    def test_the_table_marks_the_chosen_threshold_once(self) -> None:
        cut = experiment.PickCut(
            threshold=0.9,
            rows=((0.8, 0.1, 0.9, 0.18, 9.0), (0.9, 0.3, 0.6, 0.4, 2.0)),
            n_blocks=78,
            n_expert=50,
        )
        assert experiment.cut_table(cut).count("<- chosen") == 1
