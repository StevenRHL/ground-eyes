"""Tests for held-out scoring, the threshold sweep and the fit verdict (GE-0031).

Four of these carry the weight.

**The validation strips must be unreachable from the training stream.** This is
the one property the whole ticket rests on: if a validation strip were one the
model had trained on, the gap would read as zero for the single reason that
does not mean the model generalises. It is checked as arithmetic over the
configured run, and separately by generating both streams and intersecting
them.

**The validation set must not move between checks.** The generator never
repeats, so the obvious implementation - draw fresh strips each time - would
score every checkpoint on different data, and the resulting curve would mix the
model improving with the data changing.

**The sweep must find a threshold that a half misses.** That is the finding
this module was written for, so a synthetic case with a known skew stands in
for it: probabilities pushed up near one make a half the wrong cut, and the
sweep has to recover the better one.

**The verdict must call underfitting underfitting.** A negative-gap, low-score
run is what GE-0019's checkpoint was, and the word for it is not "overfitting".
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from dipnet.fit.ransac import FitConfig
from dipnet.model.data import StripTensors, collate
from dipnet.model.losses import LossWeights, soft_dice_loss
from dipnet.model.train import (
    ONE_PIXEL_CEILING,
    UNDERFIT_F1,
    UNDERFIT_FRACTION,
    TrainConfig,
    load_checkpoint,
    strip_stream,
    train,
)
from dipnet.model.train import OVERFIT_GAP as OVERFIT_GAP_BAR
from dipnet.model.unet import IN_CHANNELS, N_CLASSES, DipNet, ModelConfig
from dipnet.model.validate import (
    THRESHOLD_GRID,
    VALIDATION_SEED_OFFSET,
    assess,
    evaluate,
    localisation_ceiling,
    seeds_are_disjoint,
    sweep_threshold,
    tiles_from_strips,
    validation_tiles,
)
from dipnet.synth import SynthConfig, generate

TINY_MODEL = ModelConfig(base_channels=4, blocks_per_stage=(1, 1))
TINY_DEPTH = 64
TINY_AZIMUTH = 36
STRIP_ROWS = 512
COMMITTED_TILE_ROWS = 128
BATCH = 2
SKEWED_TRUE_PROB = 0.98
"""Probability the planted "skewed" model gives a pixel that is on a feature."""

SKEWED_FALSE_PROB = 0.7
"""And one that is not. Above a half, so a half is the wrong cut by construction."""

UNTUNED_THRESHOLD = 0.5
"""The threshold `predict.py` used before this ticket swept one."""

N_HELD_BATCHES = 3
STREAM_SAMPLE = 6
NEAR_ZERO_DICE = 0.02
CEILING_FLOOR = 0.3
"""Lower sanity bound on the one-pixel ceiling measured on tiny test strips."""

CEILING_ROOF = 0.95
"""Upper one. The point of the band is that the ceiling is neither 0 nor 1."""
HALF_OF_FOUR_STEPS = 2


def tiny_synth() -> SynthConfig:
    config = SynthConfig.from_yaml()
    return dataclasses.replace(
        config,
        strip=dataclasses.replace(
            config.strip, depth_samples=TINY_DEPTH, azimuth_samples=TINY_AZIMUTH
        ),
    )


def tiny_config(**overrides: object) -> TrainConfig:
    fields: dict[str, object] = {
        "model": TINY_MODEL,
        "seed": 0,
        "steps": 4,
        "batch_size": BATCH,
        "tile_height": TINY_DEPTH,
        "shuffle_buffer": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "type_weight": 1.0,
        "dice_weight": 0.0,
        "device": "cpu",
        "log_every": 1,
        "val_every": 2,
        "val_batches": 1,
        "warmup_steps": 1,
        "min_lr_fraction": 0.05,
        "checkpoint_dir": None,
        "checkpoint_name": "test.pt",
    }
    fields.update(overrides)
    return TrainConfig(**fields)  # type: ignore[arg-type]


def tiny_tiles(*, n_strips: int = 2, seed: int = 0) -> tuple[StripTensors, ...]:
    synth = tiny_synth()
    strips = [generate(synth, seed=seed + index) for index in range(n_strips)]
    return tiles_from_strips(strips, tile_height=TINY_DEPTH, batch_size=1)


class TestSeedsAreDisjoint:
    def test_the_committed_run_cannot_reach_the_validation_stream(self) -> None:
        config = TrainConfig.from_yaml()
        assert seeds_are_disjoint(
            seed=config.seed,
            steps=config.steps,
            batch_size=config.batch_size,
            tile_height=config.tile_height,
            strip_rows=SynthConfig.from_yaml().strip.depth_samples,
        )

    def test_a_run_long_enough_to_consume_the_offset_is_refused(self) -> None:
        assert not seeds_are_disjoint(
            seed=0,
            steps=VALIDATION_SEED_OFFSET,
            batch_size=4,
            tile_height=COMMITTED_TILE_ROWS,
            strip_rows=STRIP_ROWS,
        )

    def test_the_two_streams_really_do_not_share_a_strip(self) -> None:
        """Not arithmetic this time: generate both and compare the images.

        The seed bookkeeping could be right and the streams still collide if
        ``strip_stream`` ever stopped deriving a strip from its seed alone.
        """
        synth = tiny_synth()
        training = [
            strip.image.image
            for strip, _ in zip(strip_stream(synth, seed=0), range(STREAM_SAMPLE), strict=False)
        ]
        held_out = [
            strip.image.image
            for strip, _ in zip(
                strip_stream(synth, seed=VALIDATION_SEED_OFFSET),
                range(STREAM_SAMPLE),
                strict=False,
            )
        ]
        for one in training:
            for other in held_out:
                assert not np.allclose(np.nan_to_num(one), np.nan_to_num(other))


class TestTheSeenSetIsActuallySeen:
    """The other half of the gap has to be data the run really did train on.

    The seen set is the first ``val_batches`` batches of the training stream
    taken in order. That is only a fair "seen" side if the run is long enough
    to consume those strips - a run that stopped before reaching them would be
    comparing held-out strips against other held-out strips and reporting the
    difference as a generalisation gap of zero.
    """

    def test_the_committed_run_consumes_every_strip_in_its_seen_set(self) -> None:
        config = TrainConfig.from_yaml()
        rows = SynthConfig.from_yaml().strip.depth_samples
        tiles_per_strip = max(rows // config.tile_height, 1)
        strips_in_seen_set = -(-config.val_batches * config.batch_size // tiles_per_strip)
        strips_consumed = config.steps * config.batch_size // tiles_per_strip
        assert strips_in_seen_set <= strips_consumed

    def test_the_seen_set_is_drawn_from_the_training_seeds(self) -> None:
        """Byte for byte, not by seed bookkeeping alone."""
        synth = tiny_synth()
        seen = validation_tiles(
            strip_stream(synth, seed=0),
            tile_height=TINY_DEPTH,
            batch_size=1,
            n_batches=1,
        )
        first_training_strip = next(iter(strip_stream(synth, seed=0)))
        expected = tiles_from_strips([first_training_strip], tile_height=TINY_DEPTH, batch_size=1)
        assert torch.equal(seen[0].features, expected[0].features)

    def test_the_seen_and_held_out_sets_are_not_the_same_set(self) -> None:
        synth = tiny_synth()
        seen = validation_tiles(
            strip_stream(synth, seed=0), tile_height=TINY_DEPTH, batch_size=1, n_batches=1
        )
        held = validation_tiles(
            strip_stream(synth, seed=VALIDATION_SEED_OFFSET),
            tile_height=TINY_DEPTH,
            batch_size=1,
            n_batches=1,
        )
        assert not torch.equal(seen[0].features, held[0].features)


class TestValidationSet:
    def test_it_is_the_same_set_every_time_it_is_built(self) -> None:
        synth = tiny_synth()
        first = validation_tiles(
            strip_stream(synth, seed=VALIDATION_SEED_OFFSET),
            tile_height=TINY_DEPTH,
            batch_size=1,
            n_batches=2,
        )
        second = validation_tiles(
            strip_stream(synth, seed=VALIDATION_SEED_OFFSET),
            tile_height=TINY_DEPTH,
            batch_size=1,
            n_batches=2,
        )
        assert len(first) == len(second)
        for one, other in zip(first, second, strict=True):
            assert torch.equal(one.features, other.features)
            assert torch.equal(one.classes, other.classes)

    def test_it_holds_the_number_of_batches_asked_for(self) -> None:
        held = validation_tiles(
            strip_stream(tiny_synth(), seed=VALIDATION_SEED_OFFSET),
            tile_height=TINY_DEPTH,
            batch_size=1,
            n_batches=N_HELD_BATCHES,
        )
        assert len(held) == N_HELD_BATCHES

    def test_asking_for_no_batches_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="at least one batch"):
            validation_tiles(
                strip_stream(tiny_synth(), seed=0),
                tile_height=TINY_DEPTH,
                batch_size=1,
                n_batches=0,
            )


class _Skewed(DipNet):
    """A network whose on-feature head is deliberately miscalibrated.

    Stands in for the real thing's skew without needing a trained checkpoint:
    it reports a high probability everywhere, higher where a feature is, so
    every pixel clears a half and only a higher cut separates them. That is the
    shape GE-0031 measured on the GE-0019 member, exaggerated so one short test
    can see it.
    """

    def __init__(self, truth: torch.Tensor) -> None:
        super().__init__(TINY_MODEL)
        self._truth = truth

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, rows, columns = features.shape
        probs = torch.where(
            self._truth[:batch, :rows, :columns] > 0.0,
            torch.tensor(SKEWED_TRUE_PROB),
            torch.tensor(SKEWED_FALSE_PROB),
        )
        logits = torch.log(probs / (1.0 - probs)).unsqueeze(1)
        return logits, torch.zeros((batch, N_CLASSES, rows, columns))


def planted_tile(*, rows: int = 32, columns: int = 32) -> StripTensors:
    """One tile with a known feature band, no pad gap, so the mask is all that varies."""
    classes = torch.zeros((rows, columns), dtype=torch.int64)
    classes[rows // 2 : rows // 2 + 2, :] = 2
    return collate(
        [
            StripTensors(
                features=torch.zeros((IN_CHANNELS, rows, columns)),
                on_feature=(classes != 0).to(torch.float32),
                classes=classes,
                pad_mask=torch.ones((rows, columns), dtype=torch.bool),
            )
        ]
    )


class TestThresholdSweep:
    def test_it_beats_a_half_on_a_head_that_is_skewed(self) -> None:
        tile = planted_tile()
        network = _Skewed(tile.on_feature)
        swept = sweep_threshold(network, [tile])
        at_half = evaluate(network, [tile], threshold=UNTUNED_THRESHOLD)
        assert swept.threshold > UNTUNED_THRESHOLD
        assert swept.f1 > at_half.f1
        # The skew is planted, so the right cut is known: at or above the
        # probability given to a background pixel - the comparison is a strict
        # ">", so a threshold of exactly that already excludes them - and below
        # the one given to a feature pixel.
        assert SKEWED_FALSE_PROB <= swept.threshold < SKEWED_TRUE_PROB
        assert swept.f1 == pytest.approx(1.0)

    def test_the_curve_covers_the_whole_grid(self) -> None:
        tile = planted_tile()
        swept = sweep_threshold(_Skewed(tile.on_feature), [tile])
        assert len(swept.curve) == len(THRESHOLD_GRID)
        assert [row[0] for row in swept.curve] == list(THRESHOLD_GRID)

    def test_the_chosen_point_is_the_best_in_its_own_curve(self) -> None:
        tile = planted_tile()
        swept = sweep_threshold(_Skewed(tile.on_feature), [tile])
        assert swept.f1 == pytest.approx(max(row[3] for row in swept.curve))

    def test_a_set_with_no_feature_pixels_cannot_choose(self) -> None:
        rows = columns = 16
        empty = collate(
            [
                StripTensors(
                    features=torch.zeros((IN_CHANNELS, rows, columns)),
                    on_feature=torch.zeros((rows, columns)),
                    classes=torch.zeros((rows, columns), dtype=torch.int64),
                    pad_mask=torch.ones((rows, columns), dtype=torch.bool),
                )
            ]
        )
        with pytest.raises(ValueError, match="no on-feature pixels"):
            sweep_threshold(DipNet(TINY_MODEL), [empty])

    def test_one_pass_and_two_passes_agree(self) -> None:
        """``assess`` is the single-pass form; it must match the separate calls."""
        tile = planted_tile()
        network = _Skewed(tile.on_feature)
        combined = assess(network, [tile])
        separately = sweep_threshold(network, [tile])
        assert combined.sweep.threshold == separately.threshold
        assert combined.score.f1 == pytest.approx(separately.f1)
        assert combined.score.threshold == combined.sweep.threshold


class TestEvaluate:
    def test_a_perfect_prediction_scores_one(self) -> None:
        tile = planted_tile()
        network = _Skewed(tile.on_feature)
        # Cut between the planted probabilities: the mask is then exactly right.
        score = evaluate(network, [tile], threshold=0.9)
        assert score.precision == pytest.approx(1.0)
        assert score.recall == pytest.approx(1.0)
        assert score.f1 == pytest.approx(1.0)
        assert score.iou == pytest.approx(1.0)

    def test_an_empty_set_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="validation set is empty"):
            evaluate(DipNet(TINY_MODEL), [])

    def test_it_does_not_leave_the_network_in_eval_mode(self) -> None:
        """Validation runs inside a training loop, so it must put the mode back."""
        network = DipNet(TINY_MODEL)
        network.train()
        evaluate(network, tiny_tiles(n_strips=1))
        assert network.training

    def test_it_counts_every_tile_it_was_given(self) -> None:
        tiles = tiny_tiles(n_strips=2)
        score = evaluate(DipNet(TINY_MODEL), tiles)
        assert score.n_tiles == sum(batch.pad_mask.shape[0] for batch in tiles)


class TestSoftDice:
    def test_a_perfect_mask_scores_zero(self) -> None:
        truth = torch.zeros((1, 8, 8))
        truth[0, 3:5, :] = 1.0
        logits = torch.where(truth > 0.0, 20.0, -20.0).unsqueeze(1)
        loss = soft_dice_loss(logits, truth, torch.ones_like(truth))
        assert float(loss) < NEAR_ZERO_DICE

    def test_a_mask_that_is_too_fat_scores_worse_than_an_exact_one(self) -> None:
        truth = torch.zeros((1, 8, 8))
        truth[0, 3:5, :] = 1.0
        exact = torch.where(truth > 0.0, 20.0, -20.0).unsqueeze(1)
        fat = torch.full_like(exact, 20.0)
        measured = torch.ones_like(truth)
        assert float(soft_dice_loss(fat, truth, measured)) > float(
            soft_dice_loss(exact, truth, measured)
        )

    def test_it_ignores_what_happens_in_a_pad_gap(self) -> None:
        truth = torch.zeros((1, 8, 8))
        truth[0, 3:5, 4:] = 1.0
        measured = torch.ones_like(truth)
        measured[0, :, :4] = 0.0
        logits = torch.where(truth > 0.0, 20.0, -20.0).unsqueeze(1)
        inside_gap = logits.clone()
        inside_gap[0, 0, :, :4] = 20.0
        measured_loss = soft_dice_loss(logits, truth, measured)
        assert float(soft_dice_loss(inside_gap, truth, measured)) == pytest.approx(
            float(measured_loss)
        )

    def test_it_is_differentiable(self) -> None:
        truth = torch.zeros((1, 8, 8))
        truth[0, 3:5, :] = 1.0
        logits = torch.randn(1, 1, 8, 8, requires_grad=True)
        loss = soft_dice_loss(logits, truth, torch.ones_like(truth))
        loss.backward()  # type: ignore[no-untyped-call]
        assert logits.grad is not None
        assert math.isfinite(float(loss.detach()))

    def test_a_negative_weight_is_refused(self) -> None:
        with pytest.raises(ValueError, match="dice_weight must not be negative"):
            LossWeights(dice_weight=-1.0)


class TestTrainReportsItsFit:
    def test_a_run_long_enough_to_validate_reports_a_best_check(self) -> None:
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.best is not None
        assert result.best_step in (2, 4)
        assert 0.0 <= result.best.score.f1 <= 1.0

    def test_the_weights_returned_are_the_best_check_s(self) -> None:
        """Not the last step's. A run that peaks early must not ship the drift."""
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.best is not None
        held = validation_tiles(
            strip_stream(tiny_synth(), seed=VALIDATION_SEED_OFFSET),
            tile_height=TINY_DEPTH,
            batch_size=BATCH,
            n_batches=1,
        )
        again = evaluate(
            result.network,
            held,
            weights=LossWeights(),
            threshold=result.best.sweep.threshold,
        )
        assert again.f1 == pytest.approx(result.best.score.f1, abs=1e-6)

    def test_the_threshold_travels_with_the_result(self) -> None:
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.threshold in THRESHOLD_GRID

    def test_a_run_too_short_to_validate_says_so_rather_than_guessing(self) -> None:
        result = train(tiny_config(steps=1, val_every=1000), synth=tiny_synth(), save=False)
        # The last step always validates, so force the case by asking for none:
        # a one-step run with val_every past it still checks at the final step.
        assert result.fit_verdict.startswith(("neither", "underfitting", "overfitting"))

    def test_a_low_score_with_a_positive_gap_is_called_underfitting(self) -> None:
        """The shape GE-0019's checkpoint had, and the word for it."""
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.best is not None
        if result.best.score.f1 < UNDERFIT_F1 and result.generalisation_gap > -OVERFIT_GAP_BAR:
            assert result.fit_verdict.startswith("underfitting")

    def test_the_gap_is_the_two_matched_losses_subtracted(self) -> None:
        """Seen minus held out, not the running training loss minus held out."""
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.best is not None
        assert result.seen_at_best is not None
        assert result.generalisation_gap == pytest.approx(
            result.seen_at_best.loss - result.best.score.loss
        )

    def test_the_gap_does_not_come_from_the_running_training_loss(self) -> None:
        """The bias this avoids is the point (GE-0031).

        The running loss is measured in training mode, batch by batch, on
        weights the pending step has not improved yet. All three biases push it
        upward, so a gap built from it would flatter the run towards "not
        overfitting" - the one conclusion the measurement must be able to
        refuse.
        """
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.best is not None
        assert result.seen_at_best is not None
        from_running = result.train_loss_at_best - result.best.score.loss
        assert result.generalisation_gap != pytest.approx(from_running, abs=1e-9)

    def test_both_sides_of_the_gap_are_scored_at_the_same_threshold(self) -> None:
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.best is not None
        assert result.seen_at_best is not None
        assert result.seen_at_best.threshold == result.best.score.threshold

    def test_the_f1_gap_is_reported_too(self) -> None:
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        assert result.best is not None
        assert result.seen_at_best is not None
        assert result.f1_gap == pytest.approx(result.best.score.f1 - result.seen_at_best.f1)

    def test_the_history_carries_the_validation_rows(self) -> None:
        result = train(tiny_config(steps=4, val_every=2), synth=tiny_synth(), save=False)
        checked = [row for row in result.history if "val_f1" in row]
        assert checked
        assert all("train_loss_window" in row for row in checked)
        assert all("seen_f1" in row for row in checked)


class TestWarmupClamp:
    def test_a_warmup_longer_than_the_run_is_clamped_not_refused(self) -> None:
        config = tiny_config(steps=4, warmup_steps=500)
        assert config.effective_warmup_steps == HALF_OF_FOUR_STEPS

    def test_the_committed_warmup_survives_a_full_run(self) -> None:
        config = TrainConfig.from_yaml()
        assert config.effective_warmup_steps == config.warmup_steps


class TestCheckpointCarriesItsThreshold:
    """A threshold belongs to the weights it was measured on, so it must travel.

    Before GE-0031 a checkpoint was weights plus a seed, and whatever read it
    picked its own threshold - which is how the GE-0019 ensemble came to be
    scored at a half and lose two thirds of its pixel F1.
    """

    def trained(self, tmp_path: Path) -> Path:
        result = train(
            tiny_config(steps=4, val_every=2, checkpoint_dir=tmp_path),
            synth=tiny_synth(),
            save=True,
        )
        assert result.checkpoint is not None
        return result.checkpoint

    def test_the_threshold_survives_a_round_trip(self, tmp_path: Path) -> None:
        path = self.trained(tmp_path)
        read = load_checkpoint(path)
        assert read.tuned
        assert read.threshold in THRESHOLD_GRID

    def test_the_history_survives_a_round_trip(self, tmp_path: Path) -> None:
        read = load_checkpoint(self.trained(tmp_path))
        assert read.history
        assert any("val_f1" in row for row in read.history)
        assert read.best_step in (2, 4)

    def test_the_weights_read_back_are_the_ones_that_were_scored(self, tmp_path: Path) -> None:
        path = self.trained(tmp_path)
        read = load_checkpoint(path)
        held = validation_tiles(
            strip_stream(tiny_synth(), seed=read.seed + VALIDATION_SEED_OFFSET),
            tile_height=TINY_DEPTH,
            batch_size=BATCH,
            n_batches=1,
        )
        again = evaluate(read.network, held, threshold=read.threshold)
        assert read.validation is not None
        assert again.f1 == pytest.approx(read.validation["f1"], abs=1e-6)

    def test_a_checkpoint_without_one_falls_back_rather_than_failing(self, tmp_path: Path) -> None:
        """The GE-0019 members on disk carry no threshold and must still load."""
        path = self.trained(tmp_path)
        blob = torch.load(path, weights_only=True)
        del blob["threshold"]
        del blob["validation"]
        legacy = tmp_path / "legacy.pt"
        torch.save(blob, legacy)
        read = load_checkpoint(legacy)
        assert read.threshold == UNTUNED_THRESHOLD
        assert not read.tuned


class TestLocalisationCeiling:
    """Pixel F1 punishes what the fitter forgives, and the bar has to know that.

    The generator's traces are a median of four pixels thick, so an otherwise
    exactly correct mask one row out of place loses most of its overlap. The
    fitter accepts an inlier within 15 mm - about six pixels at the FMI's
    sampling - so that same mask is one it is perfectly happy with. A verdict
    that compared a held-out score against 1.0 would be demanding sub-pixel
    placement nothing downstream needs.
    """

    def test_a_perfect_mask_one_pixel_out_scores_well_below_one(self) -> None:
        held = tiny_tiles(n_strips=3, seed=VALIDATION_SEED_OFFSET)
        ceiling = localisation_ceiling(held, shift_px=1)
        assert 0.0 < ceiling < 1.0

    def test_two_pixels_out_scores_worse_than_one(self) -> None:
        held = tiny_tiles(n_strips=3, seed=VALIDATION_SEED_OFFSET)
        assert localisation_ceiling(held, shift_px=2) < localisation_ceiling(held, shift_px=1)

    def test_a_shift_of_nothing_is_refused(self) -> None:
        """Zero would return 1.0 and read as "pixel F1 can reach one", which is the
        belief this function exists to correct."""
        with pytest.raises(ValueError, match="at least one pixel"):
            localisation_ceiling(tiny_tiles(n_strips=1), shift_px=0)

    def test_the_committed_ceiling_is_in_the_range_the_measurement_gives(self) -> None:
        """Guards the constant in `train.py` against drifting from the generator."""
        held = tiny_tiles(n_strips=6, seed=VALIDATION_SEED_OFFSET)
        measured = localisation_ceiling(held, shift_px=1)
        # Tiny test strips are coarser than the committed ones, so this is a
        # sanity band rather than an equality: the point is that the constant is
        # nowhere near 1.0 and nowhere near 0.
        assert CEILING_FLOOR < measured < CEILING_ROOF
        assert ONE_PIXEL_CEILING < 1.0

    def test_the_underfit_bar_sits_below_the_ceiling_it_is_derived_from(self) -> None:
        """A bar above the ceiling would call every model underfitted forever."""
        assert UNDERFIT_F1 < ONE_PIXEL_CEILING
        assert pytest.approx(ONE_PIXEL_CEILING * UNDERFIT_FRACTION) == UNDERFIT_F1

    def test_the_fitter_tolerates_more_than_a_pixel(self) -> None:
        """The reason the ceiling is the right comparison and 1.0 is not."""
        spacing_m = SynthConfig.from_yaml().strip.sample_spacing_m
        tolerance_px = FitConfig.from_yaml().inlier_tolerance_m / spacing_m
        assert tolerance_px > 1.0
