"""Experiment 7's reporting, which must not invent a curve (GE-0031).

The run itself needs a trained checkpoint and ninety minutes of `mps`, so what
is exercised here is the part that turns a stored history into a claim. Three
of these matter.

**A checkpoint with no history must be refused, not plotted.** Every checkpoint
from before GE-0031 carries weights and a seed and nothing else, and a curve
drawn from no rows would be a figure with a story and no measurement behind it.

**The verdict must follow the numbers in both directions.** The word for a low
score with a positive gap is "underfitting"; the word for a training loss below
the held-out one is "overfitting". Getting these the wrong way round is the
specific mistake the ticket was opened to correct, so both directions are
pinned.

**The history rows plotted must be the ones that were measured.** The loop
records a row per step and validates on an interval, so most rows carry no
held-out number; plotting those against a nonexistent one would interpolate a
curve that was never taken.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from dipnet.eval.config import EvalConfig
from dipnet.model.train import OVERFIT_GAP, UNDERFIT_F1, Checkpoint
from dipnet.model.unet import DipNet, ModelConfig
from dipnet.model.validate import VALIDATION_SEED_OFFSET
from dipnet.synth import SynthConfig

experiment = importlib.import_module("07_fit_and_accuracy")

TINY_MODEL = ModelConfig(base_channels=4, blocks_per_stage=(1, 1))
WELL_FITTED_F1 = 0.88
"""A score above the underfitting bar, for the "neither" case."""

POORLY_FITTED_F1 = 0.40
"""Around what the GE-0019 checkpoint actually scored."""

CHECKED_ROWS = 2
"""Validation checks in the planted history: a four-step run checking every two."""

TABLE_NEWLINES = 3
"""Header, divider and two rows."""

DEGREES_IN_A_TURN = 360

STEP_REACHING_0_5 = 4
"""Step at which the planted history's val_f1 reaches 0.5."""

STEP_REACHING_0_4 = 2
"""And 0.4."""


def history(rows: int = 4, *, every: int = 2) -> tuple[dict[str, float], ...]:
    """A history shaped like the loop's: a row per step, a check on an interval."""
    built: list[dict[str, float]] = []
    for step in range(1, rows + 1):
        row = {"step": float(step), "loss": 2.0 - step * 0.1}
        if step % every == 0:
            row |= {
                "train_loss_window": 2.0 - step * 0.1,
                "val_loss": 2.05 - step * 0.1,
                "val_f1": 0.3 + step * 0.05,
                "seen_loss": 2.04 - step * 0.1,
                "seen_f1": 0.31 + step * 0.05,
            }
        built.append(row)
    return tuple(built)


def checkpoint(**overrides: object) -> Checkpoint:
    fields: dict[str, object] = {
        "network": DipNet(TINY_MODEL),
        "threshold": 0.9,
        "seed": 0,
        "steps": 4,
        "best_step": 4,
        "validation": {"f1": 0.5, "train_loss_window": 1.6},
        "seen": {"loss": 1.6, "f1": 0.52},
        "history": history(),
    }
    fields.update(overrides)
    return Checkpoint(**fields)  # type: ignore[arg-type]


def fit(**overrides: object) -> object:
    fields: dict[str, object] = {
        "name": "test",
        "steps": 24000,
        "best_step": 20000,
        "seen_loss": 1.00,
        "val_loss": 1.00,
        "f1": WELL_FITTED_F1,
        "precision": 0.9,
        "recall": 0.86,
        "iou": 0.78,
        "threshold": 0.9,
        "type_accuracy": 0.8,
        "tuned": True,
    }
    fields.update(overrides)
    return experiment.Fit(**fields)


class TestVerdict:
    def test_a_training_loss_below_the_held_out_one_is_overfitting(self) -> None:
        over = fit(seen_loss=1.0, val_loss=1.0 + 2 * OVERFIT_GAP)
        assert over.gap < -OVERFIT_GAP  # type: ignore[attr-defined]
        assert over.verdict == "overfitting"  # type: ignore[attr-defined]

    def test_a_low_score_with_no_gap_is_underfitting(self) -> None:
        """The shape GE-0019's checkpoint had, and the word for it."""
        under = fit(f1=POORLY_FITTED_F1, seen_loss=1.0, val_loss=1.0)
        assert under.verdict == "underfitting"  # type: ignore[attr-defined]

    def test_a_good_score_with_no_gap_is_neither(self) -> None:
        good = fit(f1=WELL_FITTED_F1, seen_loss=1.0, val_loss=1.0)
        assert good.f1 > UNDERFIT_F1  # type: ignore[attr-defined]
        assert good.verdict == "neither"  # type: ignore[attr-defined]

    def test_overfitting_wins_over_a_low_score(self) -> None:
        """A run can be both; the gap is the more specific diagnosis."""
        both = fit(f1=POORLY_FITTED_F1, seen_loss=1.0, val_loss=1.0 + 2 * OVERFIT_GAP)
        assert both.verdict == "overfitting"  # type: ignore[attr-defined]

    def test_a_missing_seen_loss_does_not_read_as_a_gap_of_zero(self) -> None:
        """A pre-GE-0031 checkpoint scored nothing on seen strips; nan says so, 0.0 would lie."""
        unknown = fit(seen_loss=float("nan"))
        assert math.isnan(unknown.gap)  # type: ignore[attr-defined]


class TestHistory:
    def test_only_the_rows_that_were_checked_are_plotted(self) -> None:
        steps, train_loss, val_loss = experiment.history_of(checkpoint())
        assert list(steps) == [2.0, 4.0]
        assert len(train_loss) == len(val_loss) == CHECKED_ROWS

    def test_a_checkpoint_with_no_history_gives_empty_arrays(self) -> None:
        steps, train_loss, val_loss = experiment.history_of(checkpoint(history=()))
        assert steps.size == train_loss.size == val_loss.size == 0

    def test_the_f1_curve_follows_the_same_rows(self) -> None:
        steps, values = experiment.f1_history(checkpoint())
        assert list(steps) == [2.0, 4.0]
        assert values[-1] > values[0]

    def test_a_history_without_f1_gives_an_empty_curve(self) -> None:
        bare = ({"step": 1.0, "loss": 1.0},)
        steps, values = experiment.f1_history(checkpoint(history=bare))
        assert steps.size == values.size == 0


class TestComparisonTable:
    def test_every_fit_gets_a_row(self) -> None:
        table = experiment.comparison_table([fit(name="new"), fit(name="old")])
        assert table.count("\n") == TABLE_NEWLINES
        assert "| new |" in table
        assert "| old |" in table

    def test_an_unknown_gap_is_written_as_not_available(self) -> None:
        table = experiment.comparison_table([fit(seen_loss=float("nan"))])
        assert "| n/a |" in table
        assert "nan" not in table

    def test_a_checkpoint_with_no_best_step_still_tabulates(self) -> None:
        table = experiment.comparison_table([fit(best_step=None)])
        assert "| n/a |" in table


class TestNote:
    def test_it_states_the_verdict_it_measured(self) -> None:
        body = experiment.note([fit(f1=POORLY_FITTED_F1)], checkpoint())
        assert "underfitting" in body

    def test_it_carries_the_threshold_rather_than_a_half(self) -> None:
        body = experiment.note([fit(threshold=0.93)], checkpoint())
        assert "0.93" in body

    def test_it_names_the_figures_it_wrote(self) -> None:
        body = experiment.note([fit()], checkpoint())
        assert "figures/fit-train-vs-validation.png" in body
        assert "figures/fit-threshold-sweep.png" in body

    def test_it_keeps_the_real_data_orientation_caveat(self) -> None:
        """A pixel score must not read as a claim about orientation on 16A."""
        body = experiment.note([fit()], checkpoint())
        assert "GE-0026" in body
        assert "azimuth reference" in body

    def test_it_survives_a_checkpoint_with_no_curve(self) -> None:
        body = experiment.note([fit()], checkpoint(history=()))
        assert "verdict is" in body

    def test_the_pick_level_note_points_at_the_mask_behind_it(self) -> None:
        class Report:
            name = experiment.PICKS_RUN_NAME

        body = experiment.picks_note(Report(), fit(f1=0.9, threshold=0.93))
        assert "0.93" in body
        assert "01-hough-synthetic" in body
        assert "GE-0026" in body


class TestFigures:
    def test_the_curve_figure_is_written(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(experiment, "FIGURES", tmp_path)
        monkeypatch.setattr(experiment, "CURVE_FIGURE", tmp_path / "curve.png")
        written = experiment.curve_figure(checkpoint())
        assert written.exists()
        assert written.stat().st_size > 0

    def test_a_checkpoint_with_no_curve_still_writes_a_figure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An empty axis is honest; a crash in the reporting step is not."""
        monkeypatch.setattr(experiment, "FIGURES", tmp_path)
        monkeypatch.setattr(experiment, "CURVE_FIGURE", tmp_path / "curve.png")
        assert experiment.curve_figure(checkpoint(history=())).exists()


class TestMainRefusesWhatItCannotReport:
    def test_a_missing_checkpoint_is_an_error_not_an_empty_row(self, tmp_path: Path) -> None:
        missing = tmp_path / "nothing.pt"
        assert experiment.main(["--checkpoint", str(missing), "--no-record"]) == 1

    def test_a_checkpoint_from_before_the_ticket_is_refused(self, tmp_path: Path) -> None:
        """No history means no curve, and a figure with no measurement behind it."""
        path = tmp_path / "legacy.pt"
        network = DipNet(TINY_MODEL)
        torch.save(
            {
                "state_dict": network.state_dict(),
                "model": {"base_channels": 4, "blocks_per_stage": [1, 1]},
                "seed": 0,
                "steps": 2000,
            },
            path,
        )
        assert experiment.main(["--checkpoint", str(path), "--no-record"]) == 1


class TestHeldOutStripsAreHeldOut:
    def test_the_pick_level_seeds_sit_past_the_training_stream(self) -> None:
        """The row would be meaningless on strips the network trained on."""
        assert experiment.HELD_OUT_STRIPS < VALIDATION_SEED_OFFSET

    def test_stacked_strips_cannot_have_their_picks_paired_across_the_gap(self) -> None:
        """The gap between strips must exceed every tolerance the match runs at."""
        assert max(EvalConfig.from_yaml().depth_tolerances_m) < experiment.STRIP_GAP_M


def test_numpy_is_used_for_the_curve() -> None:
    """Guards the import the figure depends on, so a trim does not break the run."""
    steps, _, _ = experiment.history_of(checkpoint())
    assert isinstance(steps, np.ndarray)


class TestWidthRobustness:
    def test_the_real_width_is_a_whole_turn_of_one_degree_columns(self) -> None:
        """What `dipnet.io.forge` documents the processed deliverable as carrying."""
        assert experiment.REAL_AZIMUTH_COLUMNS == DEGREES_IN_A_TURN

    def test_the_generator_and_the_real_image_really_do_disagree(self) -> None:
        """If these ever matched, the measurement would be pointless and should go."""
        assert SynthConfig.from_yaml().strip.azimuth_samples != experiment.REAL_AZIMUTH_COLUMNS

    def test_the_note_reports_the_width_score_when_it_has_one(self) -> None:
        wide = experiment.SegmentationScore(
            loss=1.0,
            on_feature_loss=0.5,
            type_loss=0.5,
            threshold=0.9,
            precision=0.8,
            recall=0.7,
            f1=0.75,
            iou=0.6,
            type_accuracy=0.7,
            n_tiles=64,
            n_feature_pixels=1000,
        )
        body = experiment.note([fit(f1=0.76)], checkpoint(), wide)
        assert str(experiment.REAL_AZIMUTH_COLUMNS) in body
        assert "0.750" in body

    def test_the_note_omits_the_width_paragraph_without_one(self) -> None:
        body = experiment.note([fit()], checkpoint(), None)
        assert "azimuth columns of two degrees" not in body


class TestPickThresholdSweep:
    """The sweep exists because the two optima need not coincide (GE-0031).

    The threshold is chosen on pixel F1; the number anyone reads is pick F1.
    The table must therefore be able to say "they differ" without the write-up
    quietly editing a default to match.
    """

    def report(self, f1: float, *, within: float = 0.5) -> object:
        class Score:
            precision = 0.8
            recall = 0.7

        Score.f1 = f1  # type: ignore[attr-defined]

        class Orientation:
            within_deg = {experiment.WITHIN_DEG: within}

        class Report:
            headline = Score()
            orientation = Orientation()

        return Report()

    def test_the_pixel_optimal_point_is_marked_in_the_table(self) -> None:
        sweep = ((0.70, self.report(0.6)), (0.90, self.report(0.8)))
        table = experiment.pick_sweep_table(sweep, 0.90)  # type: ignore[arg-type]
        assert "0.90 (pixel-optimal)" in table
        assert "0.70 (pixel-optimal)" not in table

    def test_agreement_is_reported_as_the_threshold_standing(self) -> None:
        sweep = ((0.70, self.report(0.6)), (0.90, self.report(0.8)))
        body = experiment.picks_note(self.report(0.8), fit(threshold=0.90), sweep)  # type: ignore[arg-type]
        assert "threshold in the checkpoint stands" in body

    def test_disagreement_is_reported_rather_than_silently_adopted(self) -> None:
        sweep = ((0.70, self.report(0.9)), (0.90, self.report(0.6)))
        body = experiment.picks_note(self.report(0.6), fit(threshold=0.90), sweep)  # type: ignore[arg-type]
        assert "pick-level optimum is 0.70" in body
        assert "belongs in a ticket" in body

    def test_a_missing_orientation_share_is_written_as_not_available(self) -> None:
        sweep = ((0.90, self.report(0.8, within=float("nan"))),)
        table = experiment.pick_sweep_table(sweep, 0.90)  # type: ignore[arg-type]
        assert "n/a" in table

    def test_without_a_sweep_the_note_omits_the_question(self) -> None:
        body = experiment.picks_note(self.report(0.8), fit(), ())  # type: ignore[arg-type]
        assert "pick-optimal" not in body


class TestFitterCeiling:
    """The row that says which of the two stages to work on next (GE-0031).

    The network and the fitter are in series, so a pick-level score mixes two
    error sources. Handing the fitter the exact mask removes one of them, and
    the difference is the network's share. Without it, a reader cannot tell a
    fitter that needs loosening from a network that is missing features.
    """

    def report(self, *, precision: float, recall: float, f1: float, within: float = 0.9) -> object:
        class Score:
            pass

        Score.precision = precision  # type: ignore[attr-defined]
        Score.recall = recall  # type: ignore[attr-defined]
        Score.f1 = f1  # type: ignore[attr-defined]

        class Orientation:
            within_deg = {5.0: within, experiment.WITHIN_DEG: within}

        class Report:
            headline = Score()
            orientation = Orientation()

        return Report()

    def test_the_note_puts_both_masks_in_one_table(self) -> None:
        model = self.report(precision=1.0, recall=0.6, f1=0.75)
        exact = self.report(precision=0.98, recall=0.868, f1=0.921)
        body = experiment.picks_note(model, fit(), (), exact)  # type: ignore[arg-type]
        assert "the generator's, exact" in body
        assert "0.868" in body
        assert "0.921" in body

    def test_it_names_the_network_as_where_the_gap_is(self) -> None:
        model = self.report(precision=1.0, recall=0.6, f1=0.75)
        exact = self.report(precision=0.98, recall=0.868, f1=0.921)
        body = experiment.picks_note(model, fit(), (), exact)  # type: ignore[arg-type]
        assert "the network's recall, not the fitter's gates" in body
        assert "configs/fit.yaml` is therefore left alone" in body.replace("\n", " ")

    def test_without_a_ceiling_the_note_omits_the_comparison(self) -> None:
        model = self.report(precision=1.0, recall=0.6, f1=0.75)
        body = experiment.picks_note(model, fit(), (), None)  # type: ignore[arg-type]
        assert "the generator's, exact" not in body


class TestThresholdsAreNotMixedBetweenModels:
    """A results doc must not compare one model's swept score with another's untuned one.

    The GE-0019 member scores 0.370 at a threshold of 0.5 and 0.596 at its own
    swept 0.94. Quoting the first beside this run's swept score would make a
    threshold look like an improvement in the weights, which is the one
    confusion this whole ticket is about.
    """

    def test_the_comparison_names_the_predecessor_s_own_threshold(self) -> None:
        body = experiment.note(
            [fit(f1=0.718, threshold=0.93), fit(name="old", f1=0.596, threshold=0.94)],
            checkpoint(),
        )
        assert "own swept threshold of 0.94" in body
        assert "0.718 against 0.596 is the like-for-like" in body

    def test_the_untuned_figures_are_labelled_as_untuned(self) -> None:
        body = experiment.note(
            [fit(f1=0.718, threshold=0.93), fit(name="old", f1=0.596, threshold=0.94)],
            checkpoint(),
        )
        assert "at the untuned half" in body
        assert "mixing the two" in body

    def test_the_step_that_passed_the_baseline_comes_from_the_history(self) -> None:
        # The planted history reaches val_f1 0.4 at step 2 and 0.5 at step 4.
        assert experiment._step_that_passed(checkpoint(), 0.45) == STEP_REACHING_0_5
        assert experiment._step_that_passed(checkpoint(), 0.35) == STEP_REACHING_0_4

    def test_a_baseline_never_passed_is_not_claimed_to_have_been(self) -> None:
        assert experiment._step_that_passed(checkpoint(), 0.99) is None

    def test_without_a_baseline_there_is_no_claim_to_make(self) -> None:
        assert experiment._step_that_passed(checkpoint(), None) is None
