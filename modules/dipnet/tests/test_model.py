"""Tests for the DipNet network, its data layer and its training loop (GE-0016).

Three of these carry most of the weight.

**Pad gaps must not reach the loss.** A quarter to a half of every strip has no
measurement and no label, and the cheapest way to improve a loss that included
them would be to predict background wherever the tool lost contact - a fact
about the tool, not the rock. The test changes the predictions inside the gaps
and requires the loss not to move at all.

**The class head must only be scored where a feature is.** Same shape of
argument: a class prediction on background rock answers nothing, so moving those
logits must not move the loss either.

**The loop must run on CPU on tiny data.** That is the smoke test CI runs; it
is deliberately small enough to stay in a normal test suite, and it checks the
weights actually moved rather than only that nothing raised.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from dipnet.io.registry import repo_root
from dipnet.model.data import StripTensors, batches, collate, normalise, tile, to_tensors
from dipnet.model.losses import MAX_POSITIVE_WEIGHT, masked_losses, positive_weight
from dipnet.model.train import (
    TrainConfig,
    load_checkpoint,
    resolve_device,
    strip_stream,
    synth_fingerprint,
    train,
)
from dipnet.model.unet import (
    IN_CHANNELS,
    N_CLASSES,
    DipNet,
    ModelConfig,
    build,
    pad_to_multiple,
)
from dipnet.synth import SynthConfig, generate
from dipnet.synth.generator import BACKGROUND_CLASS

TINY_MODEL = ModelConfig(base_channels=4, blocks_per_stage=(1, 1))
SMOKE_STEPS = 3
TINY_DEPTH = 64
TINY_AZIMUTH = 36
STRIP_ROWS = 512
STRIP_COLUMNS = 180
TILE_ROWS = 128
TOLERANCE = 1e-6
MEAN_TOLERANCE = 1e-5
STD_TOLERANCE = 1e-4
FULL_MULTIPLE = 16
"""Granularity of a four-stage encoder: the committed config's."""

SHORT_MULTIPLE = 4
BATCH = 2
OVERRIDE_STEPS = 7


def tiny_synth() -> SynthConfig:
    """A strip small enough for a test suite, with everything else untouched."""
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
        "steps": SMOKE_STEPS,
        "batch_size": 2,
        "tile_height": TINY_DEPTH,
        "shuffle_buffer": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "type_weight": 1.0,
        "dice_weight": 0.0,
        "device": "cpu",
        "log_every": 1,
        "val_every": 1,
        "val_batches": 1,
        "warmup_steps": 1,
        "min_lr_fraction": 0.05,
        "checkpoint_dir": Path("models"),
        "checkpoint_name": "test.pt",
    }
    fields.update(overrides)
    return TrainConfig(**fields)  # type: ignore[arg-type]


def planted_targets(*, rows: int = 16, columns: int = 16, gap_columns: int = 4) -> StripTensors:
    """A batch of one tile with a known feature band and a known pad gap."""
    pad = torch.ones((rows, columns), dtype=torch.bool)
    pad[:, :gap_columns] = False
    classes = torch.zeros((rows, columns), dtype=torch.int64)
    classes[rows // 2, gap_columns:] = 2  # a conductive band, only where measured
    return collate(
        [
            StripTensors(
                features=torch.zeros((IN_CHANNELS, rows, columns)),
                on_feature=(classes != BACKGROUND_CLASS).to(torch.float32),
                classes=classes,
                pad_mask=pad,
            )
        ]
    )


class TestModelConfig:
    def test_each_stage_halves_the_resolution(self) -> None:
        assert (
            ModelConfig(base_channels=8, blocks_per_stage=(2, 2, 2, 2)).size_multiple
            == FULL_MULTIPLE
        )
        assert ModelConfig(base_channels=8, blocks_per_stage=(1, 1)).size_multiple == SHORT_MULTIPLE

    def test_channels_double_per_stage(self) -> None:
        config = ModelConfig(base_channels=8, blocks_per_stage=(1, 1, 1))
        assert config.stage_channels == (8, 16, 32)

    @pytest.mark.parametrize(
        ("base", "blocks"),
        [(0, (1,)), (-1, (1,)), (8, ()), (8, (1, 0))],
    )
    def test_a_shape_that_cannot_be_built_is_refused(
        self, base: int, blocks: tuple[int, ...]
    ) -> None:
        with pytest.raises(ValueError, match=".+"):
            ModelConfig(base_channels=base, blocks_per_stage=blocks)


class TestPadding:
    def test_azimuth_wraps_round(self) -> None:
        # Column 359 and column 0 are neighbours on the borehole wall, so the
        # padding that extends the axis has to come from the other end of it.
        x = torch.arange(6, dtype=torch.float32).reshape(1, 1, 1, 6)
        padded, (pad_h, pad_w) = pad_to_multiple(x, 4)
        assert (pad_h, pad_w) == (3, 2)
        assert padded[0, 0, 0, 6:].tolist() == [0.0, 1.0]

    def test_depth_is_replicated_not_wrapped(self) -> None:
        # A strip's top has no wrap-around to borrow from, so the depth axis is
        # extended by repeating its last row rather than by its first.
        x = torch.arange(6, dtype=torch.float32).reshape(1, 1, 6, 1).repeat(1, 1, 1, 4)
        padded, (pad_h, pad_w) = pad_to_multiple(x, 4)
        assert (pad_h, pad_w) == (2, 0)
        assert padded[0, 0, 6:, 0].tolist() == [5.0, 5.0]

    def test_a_size_already_a_multiple_is_untouched(self) -> None:
        x = torch.randn(1, 2, 16, 16)
        padded, padding = pad_to_multiple(x, 16)
        assert padding == (0, 0)
        assert torch.equal(padded, x)

    def test_a_wrap_wider_than_the_axis_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot wrap"):
            pad_to_multiple(torch.randn(1, 1, 4, 3), 16)


class TestNetwork:
    def test_both_heads_come_back_at_the_input_size(self) -> None:
        net = DipNet(TINY_MODEL)
        x = torch.randn(2, IN_CHANNELS, 20, 20)
        on, types = net(x)
        assert on.shape == (2, 1, 20, 20)
        assert types.shape == (2, N_CLASSES, 20, 20)

    def test_a_real_strip_width_is_accepted_without_the_caller_padding(self) -> None:
        # 180 columns is not a multiple of the encoder's granularity. The
        # caller should not have to know that.
        net = DipNet(ModelConfig(base_channels=4, blocks_per_stage=(1, 1, 1, 1)))
        on, types = net(torch.randn(1, IN_CHANNELS, TILE_ROWS, STRIP_COLUMNS))
        assert on.shape[-2:] == (TILE_ROWS, STRIP_COLUMNS)
        assert types.shape[-2:] == (TILE_ROWS, STRIP_COLUMNS)

    def test_the_same_seed_builds_the_same_weights(self) -> None:
        first = build(TINY_MODEL, seed=7)
        second = build(TINY_MODEL, seed=7)
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            assert torch.equal(a, b)

    def test_different_seeds_build_different_weights(self) -> None:
        first = build(TINY_MODEL, seed=1)
        second = build(TINY_MODEL, seed=2)
        assert any(
            not torch.equal(a, b)
            for a, b in zip(first.parameters(), second.parameters(), strict=True)
        )


class TestNormalise:
    def test_live_pixels_are_standardised(self) -> None:
        rng = np.random.default_rng(0)
        image = rng.lognormal(size=(32, 16))
        pad = np.ones((32, 16), dtype=bool)
        out = normalise(image, pad).numpy()
        assert abs(float(out.mean())) < MEAN_TOLERANCE
        assert abs(float(out.std()) - 1.0) < STD_TOLERANCE

    def test_gaps_are_exactly_zero_and_take_no_part(self) -> None:
        rng = np.random.default_rng(1)
        image = rng.lognormal(size=(32, 16))
        pad = np.ones((32, 16), dtype=bool)
        pad[:, :4] = False
        image[:, :4] = 1e9  # whatever is in a gap must not matter
        out = normalise(image, pad).numpy()
        assert np.all(out[:, :4] == 0.0)
        assert abs(float(out[:, 4:].mean())) < MEAN_TOLERANCE

    def test_absent_samples_marked_nan_are_treated_as_gaps(self) -> None:
        image = np.full((8, 8), 2.0)
        image[0, 0] = np.nan
        out = normalise(image, np.ones((8, 8), dtype=bool)).numpy()
        assert np.isfinite(out).all()

    def test_a_strip_with_no_contrast_does_not_divide_by_zero(self) -> None:
        out = normalise(np.full((8, 8), 3.0), np.ones((8, 8), dtype=bool)).numpy()
        assert np.isfinite(out).all()
        assert np.allclose(out, 0.0)

    def test_a_strip_with_no_live_pixels_is_all_zero(self) -> None:
        out = normalise(np.ones((8, 8)), np.zeros((8, 8), dtype=bool)).numpy()
        assert np.all(out == 0.0)


class TestTensors:
    def test_a_generated_strip_becomes_the_shapes_the_network_wants(self) -> None:
        strip = generate(tiny_synth(), seed=0)
        tensors = to_tensors(strip)
        assert tensors.features.shape == (IN_CHANNELS, TINY_DEPTH, TINY_AZIMUTH)
        assert tensors.classes.dtype == torch.int64
        assert tensors.pad_mask.dtype == torch.bool
        assert tensors.on_feature.dtype == torch.float32

    def test_the_mask_channel_is_the_pad_mask(self) -> None:
        tensors = to_tensors(generate(tiny_synth(), seed=0))
        assert torch.equal(tensors.features[1].bool(), tensors.pad_mask)

    def test_on_feature_is_exactly_the_non_background_classes(self) -> None:
        tensors = to_tensors(generate(tiny_synth(), seed=3))
        assert torch.equal(tensors.on_feature.bool(), tensors.classes != BACKGROUND_CLASS)

    def test_a_channel_count_that_is_not_the_image_and_its_mask_is_refused(self) -> None:
        with pytest.raises(ValueError, match="channel"):
            StripTensors(
                features=torch.zeros((3, 8, 8)),
                on_feature=torch.zeros((8, 8)),
                classes=torch.zeros((8, 8), dtype=torch.int64),
                pad_mask=torch.ones((8, 8), dtype=torch.bool),
            )

    def test_targets_that_do_not_match_the_mask_are_refused(self) -> None:
        with pytest.raises(ValueError, match="pad mask"):
            StripTensors(
                features=torch.zeros((IN_CHANNELS, 8, 8)),
                on_feature=torch.zeros((4, 4)),
                classes=torch.zeros((8, 8), dtype=torch.int64),
                pad_mask=torch.ones((8, 8), dtype=torch.bool),
            )


class TestTiling:
    def strip_tensors(self) -> StripTensors:
        config = SynthConfig.from_yaml()
        return to_tensors(generate(config, seed=0))

    def test_a_strip_cuts_into_whole_tiles(self) -> None:
        tiles = tile(self.strip_tensors(), TILE_ROWS)
        assert len(tiles) == STRIP_ROWS // TILE_ROWS
        assert all(item.shape == (TILE_ROWS, STRIP_COLUMNS) for item in tiles)

    def test_azimuth_is_never_cut(self) -> None:
        # A sinusoid spans the whole width; a model shown part of a turn would
        # be asked for an amplitude from an arc that does not constrain one.
        for item in tile(self.strip_tensors(), TILE_ROWS):
            assert item.shape[1] == STRIP_COLUMNS

    def test_a_strip_shorter_than_a_tile_comes_back_whole(self) -> None:
        tensors = to_tensors(generate(tiny_synth(), seed=0))
        assert tile(tensors, TILE_ROWS) == [tensors]

    def test_a_non_positive_tile_is_refused(self) -> None:
        with pytest.raises(ValueError, match="tile height must be positive"):
            tile(self.strip_tensors(), 0)

    def test_collating_mixed_shapes_is_refused(self) -> None:
        tensors = self.strip_tensors()
        tiles = tile(tensors, TILE_ROWS)
        with pytest.raises(ValueError, match="one shape"):
            collate([tiles[0], tile(tensors, 64)[0]])

    def test_collating_nothing_is_refused(self) -> None:
        with pytest.raises(ValueError, match="empty batch"):
            collate([])


class TestBatches:
    def stream(self, *, seed: int = 0, count: int = 8) -> list[StripTensors]:
        synth = tiny_synth()
        strips = (generate(synth, seed=index) for index in range(count))
        return list(
            batches(strips, tile_height=TINY_DEPTH, batch_size=2, shuffle_buffer=4, seed=seed)
        )

    def test_every_batch_has_the_asked_for_size(self) -> None:
        for batch in self.stream():
            assert batch.features.shape[0] == BATCH

    def test_the_same_seed_draws_the_same_batches(self) -> None:
        first, second = self.stream(seed=5), self.stream(seed=5)
        assert len(first) == len(second)
        for a, b in zip(first, second, strict=True):
            assert torch.equal(a.features, b.features)

    def test_a_different_seed_draws_a_different_order(self) -> None:
        first, second = self.stream(seed=1), self.stream(seed=2)
        assert any(
            not torch.equal(a.features, b.features) for a, b in zip(first, second, strict=True)
        )

    def test_a_negative_shuffle_buffer_is_refused(self) -> None:
        synth = tiny_synth()
        with pytest.raises(ValueError, match="shuffle_buffer"):
            list(
                batches(
                    (generate(synth, seed=0) for _ in range(1)),
                    tile_height=TINY_DEPTH,
                    batch_size=1,
                    shuffle_buffer=-1,
                )
            )


class TestLosses:
    def test_what_is_predicted_inside_a_pad_gap_does_not_change_the_loss(self) -> None:
        # The criterion this ticket turns on: gaps carry no label, so they must
        # carry no gradient either.
        targets = planted_targets()
        torch.manual_seed(0)
        on = torch.randn(1, 1, *targets.shape)
        types = torch.randn(1, N_CLASSES, *targets.shape)
        before = masked_losses(on, types, targets).total

        gap = ~targets.pad_mask
        on_changed = on.clone()
        on_changed[:, 0][gap] += 50.0
        types_changed = types.clone()
        types_changed.permute(0, 2, 3, 1)[gap] -= 50.0
        after = masked_losses(on_changed, types_changed, targets).total
        assert float(before) == pytest.approx(float(after), abs=TOLERANCE)

    def test_the_class_head_is_not_scored_on_background(self) -> None:
        targets = planted_targets()
        torch.manual_seed(1)
        on = torch.randn(1, 1, *targets.shape)
        types = torch.randn(1, N_CLASSES, *targets.shape)
        before = masked_losses(on, types, targets).feature_type

        background = (targets.classes == BACKGROUND_CLASS) & targets.pad_mask
        changed = types.clone()
        changed.permute(0, 2, 3, 1)[background] += 50.0
        after = masked_losses(on, changed, targets).feature_type
        assert float(before) == pytest.approx(float(after), abs=TOLERANCE)

    def test_the_class_head_is_scored_on_features(self) -> None:
        # The other half of the same claim: if nothing moved the loss, the mask
        # would be excluding everything rather than excluding background.
        targets = planted_targets()
        torch.manual_seed(2)
        on = torch.randn(1, 1, *targets.shape)
        types = torch.randn(1, N_CLASSES, *targets.shape)
        before = masked_losses(on, types, targets).feature_type
        changed = types.clone()
        # One channel, not all of them: adding the same number to every class
        # logit leaves the softmax unchanged, so a test that did that would
        # pass whether or not the pixels were being scored.
        changed[:, 0][targets.on_feature.bool()] += 50.0
        assert float(masked_losses(on, changed, targets).feature_type) != pytest.approx(
            float(before), abs=TOLERANCE
        )

    def test_a_batch_with_no_feature_at_all_scores_no_class_loss(self) -> None:
        rows = columns = 8
        pad = torch.ones((rows, columns), dtype=torch.bool)
        classes = torch.zeros((rows, columns), dtype=torch.int64)
        targets = collate(
            [
                StripTensors(
                    features=torch.zeros((IN_CHANNELS, rows, columns)),
                    on_feature=torch.zeros((rows, columns)),
                    classes=classes,
                    pad_mask=pad,
                )
            ]
        )
        parts = masked_losses(
            torch.zeros(1, 1, rows, columns), torch.zeros(1, N_CLASSES, rows, columns), targets
        )
        assert float(parts.feature_type) == 0.0
        assert parts.n_feature_pixels == 0

    def test_a_batch_with_no_measurement_is_an_error(self) -> None:
        rows = columns = 8
        targets = collate(
            [
                StripTensors(
                    features=torch.zeros((IN_CHANNELS, rows, columns)),
                    on_feature=torch.zeros((rows, columns)),
                    classes=torch.zeros((rows, columns), dtype=torch.int64),
                    pad_mask=torch.zeros((rows, columns), dtype=torch.bool),
                )
            ]
        )
        with pytest.raises(ValueError, match="no measured pixels"):
            masked_losses(
                torch.zeros(1, 1, rows, columns),
                torch.zeros(1, N_CLASSES, rows, columns),
                targets,
            )

    def test_the_loss_is_finite_and_differentiable(self) -> None:
        targets = planted_targets()
        on = torch.randn(1, 1, *targets.shape, requires_grad=True)
        types = torch.randn(1, N_CLASSES, *targets.shape, requires_grad=True)
        total = masked_losses(on, types, targets).total
        assert math.isfinite(float(total.detach()))
        total.backward()  # type: ignore[no-untyped-call]
        assert on.grad is not None
        assert types.grad is not None


class TestPositiveWeight:
    def test_a_balanced_batch_needs_no_weighting(self) -> None:
        on = torch.zeros(10, 10)
        on[:5] = 1.0
        assert float(positive_weight(on, torch.ones(10, 10, dtype=torch.bool))) == pytest.approx(
            1.0
        )

    def test_a_rare_feature_is_weighted_up(self) -> None:
        on = torch.zeros(10, 10)
        on[0, 0] = 1.0
        assert float(positive_weight(on, torch.ones(10, 10, dtype=torch.bool))) == pytest.approx(
            99.0
        )

    def test_the_weight_is_capped(self) -> None:
        on = torch.zeros(1000, 1000)
        on[0, 0] = 1.0
        weight = float(positive_weight(on, torch.ones(1000, 1000, dtype=torch.bool)))
        assert weight == pytest.approx(MAX_POSITIVE_WEIGHT)

    def test_pad_gaps_do_not_count_as_background(self) -> None:
        on = torch.zeros(10, 10)
        on[:5] = 1.0
        pad = torch.ones(10, 10, dtype=torch.bool)
        pad[8:] = False  # all background, and all excluded
        assert float(positive_weight(on, pad)) == pytest.approx(3 / 5)

    def test_a_batch_with_no_feature_is_unweighted(self) -> None:
        assert float(
            positive_weight(torch.zeros(4, 4), torch.ones(4, 4, dtype=torch.bool))
        ) == pytest.approx(1.0)


class TestDevice:
    def test_an_explicit_cpu_is_honoured(self) -> None:
        assert resolve_device("cpu").type == "cpu"

    def test_auto_returns_something_torch_can_use(self) -> None:
        assert resolve_device("auto").type in {"cpu", "mps", "cuda"}

    def test_a_device_that_is_not_there_is_an_error_not_a_fallback(self) -> None:
        # A run that asked for a GPU and quietly spent the night on a CPU is
        # worse than one that stopped.
        missing = "cuda" if not torch.cuda.is_available() else "mps"
        if missing == "mps" and torch.backends.mps.is_available():
            pytest.skip("this machine has both backends, so neither can be missing")
        with pytest.raises(RuntimeError, match="requested"):
            resolve_device(missing)


class TestTrainingSmoke:
    """The CPU smoke test the ticket asks CI to run."""

    def test_a_few_steps_run_on_cpu_and_move_the_weights(self) -> None:
        config = tiny_config()
        result = train(config, synth=tiny_synth(), save=False)
        assert result.steps == SMOKE_STEPS
        assert math.isfinite(result.final_loss)
        assert result.checkpoint is None
        assert len(result.history) == SMOKE_STEPS

        # `train` seeds from the config, so a freshly built network with the
        # same seed holds exactly the weights this run started from. If the
        # loop had optimised nothing, these would still be equal.
        torch.manual_seed(config.seed)
        start = DipNet(config.model)
        assert any(
            not torch.equal(a, b)
            for a, b in zip(start.parameters(), result.network.parameters(), strict=True)
        )

    def test_the_loss_history_records_both_heads(self) -> None:
        result = train(tiny_config(), synth=tiny_synth(), save=False)
        for entry in result.history:
            assert set(entry) >= {"step", "loss", "on_feature", "type", "feature_px"}
            assert math.isfinite(entry["loss"])

    def test_a_checkpoint_round_trips(self, tmp_path: Path) -> None:
        config = tiny_config(checkpoint_dir=tmp_path, checkpoint_name="smoke.pt")
        result = train(config, synth=tiny_synth(), save=True)
        assert result.checkpoint is not None
        assert result.checkpoint.exists()

        restored = load_checkpoint(result.checkpoint).network
        assert restored.config == config.model
        on, types = restored(torch.zeros(1, IN_CHANNELS, TINY_DEPTH, TINY_AZIMUTH))
        assert on.shape == (1, 1, TINY_DEPTH, TINY_AZIMUTH)
        assert types.shape == (1, N_CLASSES, TINY_DEPTH, TINY_AZIMUTH)

    def test_the_checkpoint_says_what_produced_it(self, tmp_path: Path) -> None:
        config = tiny_config(checkpoint_dir=tmp_path, checkpoint_name="stamped.pt")
        result = train(config, synth=tiny_synth(), save=True)
        assert result.checkpoint is not None
        blob = torch.load(result.checkpoint, weights_only=True)
        assert blob["seed"] == config.seed
        assert blob["steps"] == config.steps
        assert blob["model"]["base_channels"] == config.model.base_channels


class TestTrainConfig:
    def test_the_committed_file_loads(self) -> None:
        config = TrainConfig.from_yaml()
        assert config.steps > 0
        assert config.model.size_multiple == FULL_MULTIPLE
        assert config.checkpoint_path.suffix == ".pt"

    def test_the_checkpoint_is_written_somewhere_git_ignores(self) -> None:
        # MVP.md section 11: never commit model weights.
        config = TrainConfig.from_yaml()
        assert config.checkpoint_dir.name == "models"

    def test_an_override_wins_over_the_file(self) -> None:
        config = TrainConfig.from_yaml(steps=OVERRIDE_STEPS, device="cpu")
        assert config.steps == OVERRIDE_STEPS
        assert config.device == "cpu"

    def test_the_checkpoint_name_can_be_overridden(self) -> None:
        # GE-0047: without this, two runs of two configurations write the same
        # file, which is how GE-0031 lost the checkpoint behind its own rows.
        committed = TrainConfig.from_yaml()
        config = TrainConfig.from_yaml(checkpoint_name="ge0047-probe.pt")
        assert config.checkpoint_name == "ge0047-probe.pt"
        assert config.checkpoint_path == committed.checkpoint_dir / "ge0047-probe.pt"

    def test_overriding_the_name_does_not_change_the_committed_file(self) -> None:
        TrainConfig.from_yaml(checkpoint_name="ge0047-probe.pt")
        assert TrainConfig.from_yaml().checkpoint_name != "ge0047-probe.pt"

    def test_a_relative_checkpoint_dir_resolves_against_the_repository(self) -> None:
        # Not against the working directory: a run that asked for `models/` and
        # wrote into wherever the shell was is the failure `save=False` exists
        # for in `train`.
        config = TrainConfig.from_yaml(checkpoint_dir=Path("models/probes"))
        assert config.checkpoint_dir.is_absolute()
        assert config.checkpoint_dir == repo_root() / "models" / "probes"

    def test_an_absolute_checkpoint_dir_is_taken_as_given(self, tmp_path: Path) -> None:
        config = TrainConfig.from_yaml(checkpoint_dir=tmp_path)
        assert config.checkpoint_dir == tmp_path

    def test_a_checkpoint_records_the_generator_it_was_trained_on(self, tmp_path: Path) -> None:
        # The generator IS the training set, so two checkpoints trained on
        # different synth configs are models of different data and ADR 0003
        # decision 6 says their synthetic rows do not compare. Until this was
        # stored, that fact lived only in whoever remembered the run order.
        config = tiny_config(checkpoint_dir=tmp_path, checkpoint_name="fingerprint.pt")
        result = train(config, synth=tiny_synth(), save=True)
        assert result.checkpoint is not None
        held = torch.load(result.checkpoint, weights_only=False)
        assert held["synth_fingerprint"]
        assert held["synth"]["background"]["fractal_amplitude"] == pytest.approx(
            tiny_synth().background.fractal_amplitude
        )

    def test_the_stored_generator_round_trips(self, tmp_path: Path) -> None:
        # Not just stored but rebuilt: the probe scores each model against the
        # density *it* was trained to reproduce, so a config that came back
        # subtly different would compare a real mask against the wrong line.
        synth = tiny_synth()
        config = tiny_config(checkpoint_dir=tmp_path, checkpoint_name="roundtrip.pt")
        result = train(config, synth=synth, save=True)
        assert result.checkpoint is not None
        read = load_checkpoint(result.checkpoint)
        assert read.synth is not None
        assert synth_fingerprint(read.synth) == read.synth_fingerprint
        assert synth_fingerprint(read.synth) == synth_fingerprint(synth)

    def test_a_checkpoint_without_a_generator_reads_as_none(self, tmp_path: Path) -> None:
        # The GE-0019 ensemble on disk predates this and is still the
        # comparison every new number is quoted against, so it has to load.
        config = tiny_config(checkpoint_dir=tmp_path, checkpoint_name="old.pt")
        result = train(config, synth=tiny_synth(), save=True)
        assert result.checkpoint is not None
        blob = torch.load(result.checkpoint, weights_only=False)
        del blob["synth"], blob["synth_fingerprint"]
        torch.save(blob, result.checkpoint)
        read = load_checkpoint(result.checkpoint)
        assert read.synth is None
        assert read.synth_fingerprint is None

    def test_two_generators_fingerprint_differently(self) -> None:
        base = tiny_synth()
        moved = dataclasses.replace(
            base, background=dataclasses.replace(base.background, fractal_amplitude=0.9)
        )
        assert synth_fingerprint(base) != synth_fingerprint(moved)

    def test_the_same_generator_fingerprints_the_same(self) -> None:
        assert synth_fingerprint(tiny_synth()) == synth_fingerprint(tiny_synth())

    def test_a_tile_shorter_than_the_encoder_granularity_is_refused(self) -> None:
        with pytest.raises(ValueError, match="tile_height"):
            tiny_config(
                tile_height=2, model=ModelConfig(base_channels=4, blocks_per_stage=(1,) * 4)
            )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("steps", 0),
            ("batch_size", 0),
            ("learning_rate", 0.0),
            ("type_weight", -1.0),
            ("device", "tpu"),
            ("shuffle_buffer", -1),
            ("log_every", 0),
        ],
    )
    def test_a_setting_that_would_break_the_run_is_refused(self, field: str, value: object) -> None:
        with pytest.raises(ValueError, match=".+"):
            tiny_config(**{field: value})


class TestStripStream:
    def test_seeds_advance_so_a_longer_run_is_a_superset(self) -> None:
        # Training twice as long should see the same strips plus more, which
        # is what makes two runs comparable.
        synth = tiny_synth()
        stream = strip_stream(synth, seed=100)
        seeds = [next(stream).seed for _ in range(4)]
        assert seeds == [100, 101, 102, 103]
