"""Train DipNet on synthetic strips (GE-0016).

    uv run python -m dipnet.model.train                     # configs/train.yaml
    uv run python -m dipnet.model.train --steps 20 --device cpu

Everything comes from ``configs/train.yaml`` plus a seed, so a run is
reproducible from two things that are both written down. The seed drives the
network's initialisation *and* the generator's strips, which are the whole data
set - there is no fixed corpus here, so "an epoch" is however many strips the
config asks for and each one is new.

Weights go to ``models/`` (gitignored, MVP.md section 11: never commit model
weights). The checkpoint carries the config and the seed that produced it, so a
file on disk can say what it is rather than relying on a filename.

This trains; it does not evaluate. The model's numbers come from
``experiments/05_first_real_eval.py`` once a predictor is wired to a checkpoint
(GE-0018), and nothing here writes to ``docs/results.md`` - a training loss is
not a result (MVP.md section 11).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import logging
import math
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import torch
import yaml

from dipnet.io.registry import repo_root
from dipnet.model.calibrate import BLOB_KEY as CALIBRATION_KEY
from dipnet.model.calibrate import PickCalibration
from dipnet.model.data import StripTensors, batches
from dipnet.model.losses import LossWeights, masked_losses
from dipnet.model.unet import DipNet, ModelConfig, blocks_from
from dipnet.model.validate import (
    VALIDATION_SEED_OFFSET,
    Assessment,
    SegmentationScore,
    assess,
    evaluate,
    seeds_are_disjoint,
    validation_tiles,
)
from dipnet.synth import SynthConfig, generate
from dipnet.synth.config import (
    ArtefactConfig,
    BackgroundConfig,
    BreakoutConfig,
    ButtonNoiseConfig,
    FeatureConfig,
    InducedFractureConfig,
    OvalHoleConfig,
    PadGapConfig,
    StickSlipConfig,
    StripConfig,
)
from dipnet.synth.fingerprint import generator_code_digest
from dipnet.synth.generator import SyntheticStrip

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "Checkpoint",
    "TrainConfig",
    "load_checkpoint",
    "resolve_device",
    "train",
]

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "train.yaml"
AUTO_DEVICE: Final = "auto"
DEVICES: Final = (AUTO_DEVICE, "cpu", "mps", "cuda")

OVERFIT_GAP: Final = 0.05
"""How far training loss may sit below held-out loss before it is overfitting.

Both losses are means of the same masked objective over a few hundred tiles, so
they carry sampling noise of their own; a gap smaller than this is not
distinguishable from that noise.
"""

ONE_PIXEL_CEILING: Final = 0.785
"""Pixel F1 a *perfect* mask scores when it sits one row out of place.

Measured, not assumed, over twelve held-out strips by
:func:`dipnet.model.validate.localisation_ceiling`, which an experiment
re-measures rather than trusting this number.

It is here because the first version of the bar below was 0.75, chosen by eye,
and 0.75 turns out to sit almost *at* this ceiling. The generator draws traces
a median of four pixels thick, so pixel F1 collapses under sub-pixel
misplacement - 0.785 at one row out, 0.586 at two - while the fitter that
consumes the mask accepts an inlier within 15 mm, about six pixels at the FMI's
sampling. A bar at 0.75 was therefore not measuring underfitting; it was
demanding pixel-exact placement that nothing downstream needs, and would have
called a perfectly good model underfitted forever.
"""

UNDERFIT_FRACTION: Final = 0.85
"""Share of :data:`ONE_PIXEL_CEILING` a run has to reach not to be underfitting.

Underfitting means the model has not extracted the signal that is there, so the
bar belongs at a fraction of what the metric can actually award rather than at
a fraction of one. At 0.85 a run has to place its mask about as well as a
perfect mask misplaced by a single pixel - which is already finer than the
fitter's own tolerance - and the GE-0019 checkpoint, at 0.370, was not close.
"""

UNDERFIT_F1: Final = ONE_PIXEL_CEILING * UNDERFIT_FRACTION
"""Held-out on-feature pixel F1 below which the run is still underfitting.

About 0.67. Derived rather than chosen: see the two constants above.
"""


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Every knob, from ``configs/train.yaml``. Nothing defaulted in code."""

    model: ModelConfig
    seed: int
    steps: int
    batch_size: int
    tile_height: int
    shuffle_buffer: int
    learning_rate: float
    weight_decay: float
    type_weight: float
    dice_weight: float
    device: str
    log_every: int
    val_every: int
    val_batches: int
    warmup_steps: int
    min_lr_fraction: float
    checkpoint_dir: Path
    checkpoint_name: str

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be positive, got {self.steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.tile_height < self.model.size_multiple:
            raise ValueError(
                f"tile_height {self.tile_height} is smaller than the encoder's "
                f"{self.model.size_multiple}-row granularity, so the strip would be "
                "padded more than it is tall"
            )
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.type_weight < 0.0:
            raise ValueError(f"type_weight must not be negative, got {self.type_weight}")
        if self.dice_weight < 0.0:
            raise ValueError(f"dice_weight must not be negative, got {self.dice_weight}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if self.shuffle_buffer < 0:
            raise ValueError(f"shuffle_buffer must not be negative, got {self.shuffle_buffer}")
        if self.log_every < 1:
            raise ValueError(f"log_every must be positive, got {self.log_every}")
        self._check_validation()

    def _check_validation(self) -> None:
        """The knobs GE-0031 added, kept apart so neither check list sprawls."""
        if self.val_every < 1:
            raise ValueError(f"val_every must be positive, got {self.val_every}")
        if self.val_batches < 1:
            raise ValueError(f"val_batches must be positive, got {self.val_batches}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must not be negative, got {self.warmup_steps}")
        if not 0.0 <= self.min_lr_fraction <= 1.0:
            raise ValueError(
                f"min_lr_fraction is a fraction of the learning rate and must be in [0, 1], "
                f"got {self.min_lr_fraction}"
            )

    @property
    def effective_warmup_steps(self) -> int:
        """Warmup as the schedule applies it, clamped to half the run.

        The committed config warms up over 500 steps, which is a fortieth of a
        real run and most of a ``--steps 20`` debug one. Clamping rather than
        refusing keeps short runs usable - they are how the loop is smoke
        tested - while a warmup longer than half the run is not a warmup, so
        that is where the clamp sits.
        """
        return min(self.warmup_steps, self.steps // 2)

    @property
    def loss_weights(self) -> LossWeights:
        """The objective's weights, as the loss and the held-out score both take them."""
        return LossWeights(type_weight=self.type_weight, dice_weight=self.dice_weight)

    @property
    def checkpoint_path(self) -> Path:
        return self.checkpoint_dir / self.checkpoint_name

    @classmethod
    def from_yaml(
        cls,
        path: Path | str = DEFAULT_CONFIG_PATH,
        *,
        base_channels: int | None = None,
        checkpoint_dir: Path | str | None = None,
        **overrides: Any,
    ) -> TrainConfig:
        """Read the config, with optional overrides for a one-off comparison run.

        ``base_channels`` is called out separately because it sits inside the
        nested ``model`` block rather than beside the other knobs, and because
        it is the one a capacity comparison needs: the committed file should go
        on describing the run that produced the recorded numbers until a
        different width has actually beaten it.

        ``checkpoint_dir`` is called out because the config's value is resolved
        against the repository root, and an override that was not would put a
        relative path wherever the shell happened to be - the failure
        ``save=False`` exists to avoid in :func:`train`.
        """
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        model = raw["model"]
        if base_channels is not None:
            model = {**model, "base_channels": base_channels}
        train_block = raw["train"]
        checkpoint = raw["checkpoint"]
        fields: dict[str, Any] = {
            "model": ModelConfig(
                base_channels=int(model["base_channels"]),
                blocks_per_stage=blocks_from(model["blocks_per_stage"]),
            ),
            "seed": int(train_block["seed"]),
            "steps": int(train_block["steps"]),
            "batch_size": int(train_block["batch_size"]),
            "tile_height": int(train_block["tile_height"]),
            "shuffle_buffer": int(train_block["shuffle_buffer"]),
            "learning_rate": float(train_block["learning_rate"]),
            "weight_decay": float(train_block["weight_decay"]),
            "type_weight": float(train_block["type_weight"]),
            "dice_weight": float(train_block["dice_weight"]),
            "device": str(train_block["device"]),
            "log_every": int(train_block["log_every"]),
            "val_every": int(train_block["val_every"]),
            "val_batches": int(train_block["val_batches"]),
            "warmup_steps": int(train_block["warmup_steps"]),
            "min_lr_fraction": float(train_block["min_lr_fraction"]),
            "checkpoint_dir": repo_root() / str(checkpoint["dir"]),
            "checkpoint_name": str(checkpoint["name"]),
        }
        if checkpoint_dir is not None:
            fields["checkpoint_dir"] = repo_root() / Path(checkpoint_dir)
        fields.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**fields)


def resolve_device(requested: str) -> torch.device:
    """The device to train on, falling back loudly rather than silently.

    ``auto`` prefers Apple's Metal backend and then CUDA, because the machine
    this is developed on has the former and the Colab/Kaggle fallback has the
    latter. An explicitly requested device that is not there is an error: a run
    that asked for a GPU and quietly spent the night on a CPU is worse than one
    that stopped.
    """
    if requested == AUTO_DEVICE:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("mps was requested but this build of torch cannot see it")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda was requested but this build of torch cannot see it")
    return torch.device(requested)


def strip_stream(synth: SynthConfig, *, seed: int) -> Iterator[SyntheticStrip]:
    """An endless stream of strips, each from its own seed.

    Seeds advance by one from the configured seed, so a run of ``n`` steps is a
    prefix of a longer one: training twice as long sees the same strips plus
    more, which is what makes two runs comparable.
    """
    index = 0
    while True:
        yield generate(synth, seed=seed + index)
        index += 1


@dataclass(frozen=True, slots=True)
class TrainResult:
    """What a finished run produced."""

    network: DipNet
    """The trained network itself, so a caller can predict without a round trip to disk."""

    checkpoint: Path | None
    steps: int
    final_loss: float
    history: tuple[dict[str, float], ...]
    best: Assessment | None
    """The best validation check of the run, and the weights returned are its.

    ``None`` only when the run was too short to reach a single check, which the
    smoke test does deliberately.
    """

    best_step: int | None

    train_loss_at_best: float
    """Mean running training loss over the window ending at :attr:`best_step`.

    Logged for continuity with what the run printed. It is deliberately *not*
    what the gap is computed from: see :attr:`seen_at_best`.
    """

    seen_at_best: SegmentationScore | None
    """The same weights scored on strips the training stream does see.

    This is the other half of the gap, and it exists because the running
    training loss cannot play that part. That number is measured in training
    mode, batch by batch as the data arrives, on weights the pending step has
    not improved yet - three biases that all push it upward and so all flatter
    the gap towards "not overfitting", which is the one conclusion the
    measurement has to be able to refuse. This is a fixed set, scored in eval
    mode at the same threshold and the same moment as the held-out one.
    """

    @property
    def threshold(self) -> float:
        """The on-feature threshold swept at the best check.

        Falls back to a half when there was no check at all, which is the
        untuned default :mod:`dipnet.model.predict` used before this ticket.
        """
        return self.best.sweep.threshold if self.best is not None else 0.5

    @property
    def generalisation_gap(self) -> float:
        """Seen loss minus held-out loss, both measured the same way.

        Near zero or positive means the held-out strips score as well as or
        better than the ones the model trained on, which is the signature of
        underfitting: there is no memorised training performance to lose. A
        clearly negative gap - seen loss below held-out loss - is what
        overfitting looks like.
        """
        if self.best is None or self.seen_at_best is None:
            return float("nan")
        return self.seen_at_best.loss - self.best.score.loss

    @property
    def f1_gap(self) -> float:
        """Held-out pixel F1 minus the same weights' F1 on seen strips.

        The gap in the units anyone downstream cares about. Reported beside the
        loss gap because the two can disagree: a run can memorise the exact
        shape of a trace it has seen - lowering its loss there - while still
        thresholding to the same mask on both.
        """
        if self.best is None or self.seen_at_best is None:
            return float("nan")
        return self.best.score.f1 - self.seen_at_best.f1

    @property
    def fit_verdict(self) -> str:
        """Which way the run missed, from the gap and the held-out score.

        Deliberately coarse. The thresholds are stated here rather than left
        to a reader's eye so that two runs get the same verdict, and the
        numbers in them are the ones GE-0031 measured on the predecessor
        checkpoint: its held-out pixel F1 was 0.370 with a *negative* gap.
        """
        if self.best is None:
            return "not measured: the run was too short to reach a validation check"
        gap = self.generalisation_gap
        f1 = self.best.score.f1
        if gap < -OVERFIT_GAP:
            return f"overfitting: seen loss sits {-gap:.3f} below held-out loss"
        if f1 < UNDERFIT_F1:
            return f"underfitting: held-out pixel F1 {f1:.3f} with a gap of {gap:+.3f}"
        return f"neither: held-out pixel F1 {f1:.3f} with a gap of {gap:+.3f}"


def train(
    config: TrainConfig,
    *,
    synth: SynthConfig | None = None,
    save: bool = True,
) -> TrainResult:
    """Run the training loop and return what it produced.

    ``save=False`` is for the smoke test, which wants the loop exercised and
    not a checkpoint written into whatever directory CI happens to run in.
    """
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    synth = synth if synth is not None else SynthConfig.from_yaml()

    network = DipNet(config.model).to(device)
    network.train()
    optimiser = torch.optim.AdamW(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    log.info(
        "training %s parameters on %s for %d step(s), batch %d of %d-row tiles",
        f"{network.n_parameters:,}",
        device,
        config.steps,
        config.batch_size,
        config.tile_height,
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, _lr_factor(config))

    # Built before the first step, from seeds the training stream provably
    # cannot reach, and reused at every check: a curve whose data moves under
    # it measures the data and not the model.
    if not seeds_are_disjoint(
        seed=config.seed,
        steps=config.steps,
        batch_size=config.batch_size,
        tile_height=config.tile_height,
        strip_rows=synth.strip.depth_samples,
    ):
        raise ValueError(
            f"a {config.steps}-step run at batch {config.batch_size} consumes more strips than "
            f"the {VALIDATION_SEED_OFFSET} seeds held between the training and validation "
            "streams, so the two would overlap and the held-out score would be meaningless"
        )
    held_out = validation_tiles(
        strip_stream(synth, seed=config.seed + VALIDATION_SEED_OFFSET),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        n_batches=config.val_batches,
    )
    # A matched set from the *training* seeds, scored exactly as the held-out
    # one is. The running training loss cannot do this job: it is measured in
    # training mode, on each batch as it arrives, from weights that the step
    # about to be taken has not improved yet. All three biases push it upward,
    # so subtracting it from an eval-mode held-out loss flatters the gap in the
    # direction of "not overfitting" - which is the one claim this measurement
    # exists to be able to refuse. Two fixed sets, same mode, same moment.
    seen = validation_tiles(
        strip_stream(synth, seed=config.seed),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        n_batches=config.val_batches,
    )
    log.info(
        "validation: %d held-out tile(s) from seeds %d+, against %d tile(s) the "
        "training stream does see, both scored the same way",
        sum(batch.pad_mask.shape[0] for batch in held_out),
        config.seed + VALIDATION_SEED_OFFSET,
        sum(batch.pad_mask.shape[0] for batch in seen),
    )

    stream = batches(
        strip_stream(synth, seed=config.seed),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        shuffle_buffer=config.shuffle_buffer,
        seed=config.seed,
    )
    history: list[dict[str, float]] = []
    best: Assessment | None = None
    best_step: int | None = None
    best_state: dict[str, Any] | None = None
    train_loss_at_best = float("nan")
    seen_at_best: SegmentationScore | None = None
    started = time.monotonic()
    for step, batch in zip(range(1, config.steps + 1), stream, strict=False):
        parts = _step(network, optimiser, batch.to(device), config)
        scheduler.step()
        history.append({"step": float(step), **parts})
        if step % config.log_every == 0 or step == config.steps:
            # The mean since the last line, not this batch. At batch size 4 a
            # single batch's loss swings by more than the whole run's trend -
            # it was impossible to tell convergence from noise by eye - and
            # which strips happened to land in one batch is not information.
            window = history[-config.log_every :]
            log.info(
                "step %d/%d  loss %.4f  (on-feature %.4f, type %.4f)  lr %.2e  mean of %d  %.1f s",
                step,
                config.steps,
                _mean(window, "loss"),
                _mean(window, "on_feature"),
                _mean(window, "type"),
                scheduler.get_last_lr()[0],
                len(window),
                time.monotonic() - started,
            )
        if step % config.val_every == 0 or step == config.steps:
            checked = assess(network, held_out, weights=config.loss_weights, device=device)
            # Scored at the held-out set's threshold, not at its own: the
            # question is how these weights do on seen against unseen strips,
            # and letting each side pick its own operating point would answer a
            # different one.
            on_seen = evaluate(
                network,
                seen,
                weights=config.loss_weights,
                threshold=checked.sweep.threshold,
                device=device,
            )
            train_window = _mean(history[-config.val_every :], "loss")
            history[-1].update(
                {
                    "train_loss_window": train_window,
                    **{f"val_{key}": value for key, value in checked.score.as_floats().items()},
                    **{f"seen_{key}": value for key, value in on_seen.as_floats().items()},
                }
            )
            log.info(
                "  validation  loss %.4f vs seen %.4f (gap %+.4f)  pixel F1 %.3f vs %.3f "
                "(P %.3f R %.3f) at threshold %.2f  type %.3f",
                checked.score.loss,
                on_seen.loss,
                on_seen.loss - checked.score.loss,
                checked.score.f1,
                on_seen.f1,
                checked.score.precision,
                checked.score.recall,
                checked.score.threshold,
                checked.score.type_accuracy,
            )
            # Selected on held-out pixel F1, not on the loss. The loss is a
            # weighted surrogate whose scale moves with the per-batch rare-class
            # weight; F1 at the swept threshold is the mask the fitter actually
            # consumes, so it is the thing worth keeping the best of.
            if best is None or checked.score.f1 > best.score.f1:
                best, best_step, train_loss_at_best = checked, step, train_window
                seen_at_best = on_seen
                best_state = {
                    key: value.detach().to("cpu").clone()
                    for key, value in network.state_dict().items()
                }

    # The weights that leave here are the best check's, not the last step's.
    # Without this a run that peaked early and drifted would ship the drift,
    # and the reported held-out score would not belong to the saved file.
    if best_state is not None:
        network.load_state_dict(best_state)
        network.to(device)
        log.info(
            "keeping step %s: held-out pixel F1 %.3f at threshold %.2f",
            best_step,
            best.score.f1 if best is not None else float("nan"),
            best.sweep.threshold if best is not None else float("nan"),
        )

    result = TrainResult(
        network=network,
        checkpoint=None,
        steps=len(history),
        # The mean of the last logged window, matching what the run printed. A
        # single final batch at this batch size swings further than the whole
        # run's trend, so quoting it would misreport the run either way.
        final_loss=_mean(history[-config.log_every :], "loss"),
        history=tuple(history),
        best=best,
        best_step=best_step,
        train_loss_at_best=train_loss_at_best,
        seen_at_best=seen_at_best,
    )
    # Built before it is written, so the file carries exactly what the caller
    # is handed back rather than a second assembly of the same facts.
    return replace(result, checkpoint=_save(result, config, synth)) if save else result


def _lr_factor(config: TrainConfig) -> Callable[[int], float]:
    """Linear warmup, then cosine decay to ``min_lr_fraction`` of the rate.

    Warmup because the rare-class weight makes the first few batches'
    gradients large and unrepresentative - a strip that happens to hold one
    short trace carries a weight near the cap - and a full-rate step on one of
    those moves the network further than the data justifies.

    Cosine decay because the previous runs stopped while still improving, so
    the run this replaces them with is long, and a rate that never comes down
    spends a long run bouncing around the minimum instead of settling into it.
    """

    warmup = config.effective_warmup_steps
    if warmup != config.warmup_steps:
        log.info(
            "warmup clamped from %d to %d step(s): half of a %d-step run",
            config.warmup_steps,
            warmup,
            config.steps,
        )

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(config.steps - warmup, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return config.min_lr_fraction + (1.0 - config.min_lr_fraction) * cosine

    return factor


def _mean(window: list[dict[str, float]], key: str) -> float:
    return sum(entry[key] for entry in window) / len(window) if window else float("nan")


def _step(
    network: DipNet,
    optimiser: torch.optim.Optimizer,
    batch: StripTensors,
    config: TrainConfig,
) -> dict[str, float]:
    optimiser.zero_grad(set_to_none=True)
    on_logits, type_logits = network(batch.features)
    parts = masked_losses(on_logits, type_logits, batch, weights=config.loss_weights)
    # torch does not annotate Tensor.backward, so strict mode cannot see it.
    parts.total.backward()  # type: ignore[no-untyped-call]
    optimiser.step()
    return parts.as_floats()


def synth_fingerprint(synth: SynthConfig) -> str:
    """A short digest of the generator a run was trained on: its config and its code.

    The generator **is** the training set, so two checkpoints trained on
    different generators are models of different data - and ADR 0003 decision 6
    says a synthetic row scored on one does not compare with a row scored on
    the other. Until this existed that fact lived only in whoever remembered
    which run came first; a fingerprint in the file makes "same data?" a
    question the checkpoints can answer.

    **It only became able to answer it in GE-0059.** This hashed `repr(synth)`
    alone, so it spoke for `configs/synth.yaml` and not for the code reading
    it. GE-0058 changed what every synthetic pixel is worth - 64.8% of live
    pixels had been pinned to the log floor and stopped being - without moving
    the digest by a character: the clipped generator and the fixed one both
    read `f3da5caa1ca82a98`. The nightly gate noticed, two commits later, by
    the scores moving, which is the slow and expensive way round.

    So the code is in the digest now, by way of
    :func:`dipnet.synth.fingerprint.generator_code_digest`, which is also
    where the decision about *which* code counts is written down.
    """
    return hashlib.sha256(f"{generator_code_digest()}\0{synth!r}".encode()).hexdigest()[:16]


def _save(result: TrainResult, config: TrainConfig, synth: SynthConfig) -> Path:
    """Write the weights with enough beside them to say what they are.

    The threshold is saved with them deliberately. It is not a property of the
    image or of the fitter - it is a property of *these* weights and how skewed
    their on-feature head came out, so a checkpoint that travelled without it
    would be read at a half and lose most of its precision
    (:mod:`dipnet.model.validate`).
    """
    best = result.best
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = config.checkpoint_path
    torch.save(
        {
            "state_dict": result.network.state_dict(),
            "model": {
                "base_channels": config.model.base_channels,
                "blocks_per_stage": list(config.model.blocks_per_stage),
            },
            "seed": config.seed,
            "steps": config.steps,
            "dipnet_version": "0.1.0",
            # Which data this is a model *of*, not just how it was fitted.
            "synth_fingerprint": synth_fingerprint(synth),
            "synth": dataclasses.asdict(synth),
            "threshold": best.sweep.threshold if best is not None else None,
            "best_step": result.best_step,
            "validation": best.score.as_floats() if best is not None else None,
            "seen": (result.seen_at_best.as_floats() if result.seen_at_best is not None else None),
            "threshold_curve": list(best.sweep.curve) if best is not None else None,
            "history": [dict(row) for row in result.history],
        },
        path,
    )
    log.info("wrote %s", path)
    return path


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """A checkpoint read back: the network and what the run measured about it."""

    network: DipNet
    threshold: float
    seed: int
    steps: int
    best_step: int | None
    validation: dict[str, float] | None
    seen: dict[str, float] | None
    """The best check's score on strips the training stream does see, for the gap."""

    history: tuple[dict[str, float], ...]

    synth_fingerprint: str | None = None
    """Digest of the generator this was trained on, or ``None`` before GE-0036.

    What makes "were these two models trained on the same data?" answerable
    from the files rather than from memory. ADR 0003 decision 6 turns on it.
    """

    synth: SynthConfig | None = None
    """The generator itself, rebuilt, or ``None`` for a checkpoint predating it.

    Carried so a run can be scored against the density *it* was trained to
    reproduce rather than against whatever `configs/synth.yaml` says today -
    which, once the generator is fitted, is a different generator.
    """

    calibration: PickCalibration | None = None
    """The pick-confidence map fitted on held-out real picks (GE-0076), if any.

    Holds only at its own threshold - see
    :meth:`dipnet.model.calibrate.PickCalibration.applies_at`.
    """

    @property
    def tuned(self) -> bool:
        """Did the run that wrote this sweep a threshold, or is 0.5 a fallback?"""
        return self.validation is not None


def load_checkpoint(path: Path | str, *, device: torch.device | None = None) -> Checkpoint:
    """Read a checkpoint whole - weights, swept threshold and run history.

    This is the only way in: a network read without the threshold it was
    measured at is a model nobody evaluated, and the bare-network loader this
    replaced existed only to make that mistake available (GE-0033). Callers
    that want just the weights take ``.network``.

    A checkpoint written before GE-0031 carries no threshold. It is read at 0.5
    with ``tuned`` false rather than rejected, because the GE-0019 ensemble on
    disk is still the comparison every new number is quoted against.
    """
    blob = torch.load(Path(path), map_location=device or "cpu", weights_only=True)
    network = _network_from(blob)
    saved = blob.get("threshold")
    return Checkpoint(
        network=network.to(device) if device is not None else network,
        threshold=float(saved) if saved is not None else 0.5,
        seed=int(blob["seed"]),
        steps=int(blob["steps"]),
        best_step=blob.get("best_step"),
        validation=blob.get("validation"),
        seen=blob.get("seen"),
        history=tuple(blob.get("history") or ()),
        synth_fingerprint=blob.get("synth_fingerprint"),
        synth=_synth_from(blob),
        calibration=(
            PickCalibration.from_blob(blob[CALIBRATION_KEY]) if blob.get(CALIBRATION_KEY) else None
        ),
    )


def _synth_from(blob: dict[str, Any]) -> SynthConfig | None:
    """The generator a checkpoint was trained on, if it recorded one.

    Rebuilt through ``SynthConfig``'s own constructors, so a stored generator
    that would no longer validate - a knob that has since gained a constraint,
    say - fails here rather than producing strips nobody would recognise.
    """
    stored = blob.get("synth")
    if not stored:
        return None
    return SynthConfig(
        strip=StripConfig(**stored["strip"]),
        background=BackgroundConfig(**stored["background"]),
        features=FeatureConfig(**stored["features"]),
        artefacts=_artefacts_from(stored["artefacts"]),
    )


def _artefacts_from(stored: dict[str, Any]) -> ArtefactConfig:
    return ArtefactConfig(
        pad_gaps=PadGapConfig(**stored["pad_gaps"]),
        button_noise=ButtonNoiseConfig(**stored["button_noise"]),
        stick_slip=StickSlipConfig(**stored["stick_slip"]),
        oval_hole=OvalHoleConfig(**stored["oval_hole"]),
        breakouts=BreakoutConfig(**stored["breakouts"]),
        induced_fractures=InducedFractureConfig(**stored["induced_fractures"]),
    )


def _network_from(blob: dict[str, Any]) -> DipNet:
    network = DipNet(
        ModelConfig(
            base_channels=int(blob["model"]["base_channels"]),
            blocks_per_stage=blocks_from(blob["model"]["blocks_per_stage"]),
        )
    )
    network.load_state_dict(blob["state_dict"])
    network.eval()
    return network


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--val-batches", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--dice-weight", type=float, default=None)
    parser.add_argument(
        "--base-channels",
        type=int,
        default=None,
        help="override the model width, for a capacity comparison",
    )
    parser.add_argument(
        "--synth-config",
        type=Path,
        default=None,
        help=(
            "generator config to train on, instead of the committed "
            "configs/synth.yaml. What makes a before-and-after generator "
            "comparison and the realism ablation runnable at all"
        ),
    )
    parser.add_argument(
        "--checkpoint-name",
        default=None,
        help=(
            "filename to write the weights under, instead of the config's. "
            "Two runs of two configurations otherwise write the same file"
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="directory to write the weights into, instead of the config's",
    )
    parser.add_argument("--no-save", action="store_true", help="train without writing weights")
    args = parser.parse_args(argv)

    config = TrainConfig.from_yaml(
        args.config,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        device=args.device,
        val_every=args.val_every,
        val_batches=args.val_batches,
        warmup_steps=args.warmup_steps,
        dice_weight=args.dice_weight,
        base_channels=args.base_channels,
        checkpoint_name=args.checkpoint_name,
        checkpoint_dir=args.checkpoint_dir,
    )
    synth = SynthConfig.from_yaml(args.synth_config) if args.synth_config is not None else None
    if synth is not None:
        log.info("generator: %s", args.synth_config)
    result = train(config, synth=synth, save=not args.no_save)
    print(f"\n{result.steps} step(s), final loss {result.final_loss:.4f}")
    if result.best is not None:
        score = result.best.score
        print(
            f"best step {result.best_step}: held-out pixel F1 {score.f1:.3f} "
            f"(precision {score.precision:.3f}, recall {score.recall:.3f}) "
            f"at threshold {score.threshold:.2f}, type accuracy {score.type_accuracy:.3f}"
        )
        print(f"fit: {result.fit_verdict}")
    if result.checkpoint is not None:
        print(f"checkpoint: {result.checkpoint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
