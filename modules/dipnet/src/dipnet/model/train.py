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
import logging
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import torch
import yaml

from dipnet.io.registry import repo_root
from dipnet.model.data import StripTensors, batches
from dipnet.model.losses import masked_losses
from dipnet.model.unet import DipNet, ModelConfig, blocks_from
from dipnet.synth import SynthConfig, generate
from dipnet.synth.generator import SyntheticStrip

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "TrainConfig",
    "resolve_device",
    "train",
]

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "train.yaml"
AUTO_DEVICE: Final = "auto"
DEVICES: Final = (AUTO_DEVICE, "cpu", "mps", "cuda")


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
    device: str
    log_every: int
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
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if self.shuffle_buffer < 0:
            raise ValueError(f"shuffle_buffer must not be negative, got {self.shuffle_buffer}")
        if self.log_every < 1:
            raise ValueError(f"log_every must be positive, got {self.log_every}")

    @property
    def checkpoint_path(self) -> Path:
        return self.checkpoint_dir / self.checkpoint_name

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH, **overrides: Any) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        model = raw["model"]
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
            "device": str(train_block["device"]),
            "log_every": int(train_block["log_every"]),
            "checkpoint_dir": repo_root() / str(checkpoint["dir"]),
            "checkpoint_name": str(checkpoint["name"]),
        }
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

    stream = batches(
        strip_stream(synth, seed=config.seed),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        shuffle_buffer=config.shuffle_buffer,
        seed=config.seed,
    )
    history: list[dict[str, float]] = []
    started = time.monotonic()
    for step, batch in zip(range(1, config.steps + 1), stream, strict=False):
        parts = _step(network, optimiser, batch.to(device), config)
        history.append({"step": float(step), **parts})
        if step % config.log_every == 0 or step == config.steps:
            # The mean since the last line, not this batch. At batch size 4 a
            # single batch's loss swings by more than the whole run's trend -
            # it was impossible to tell convergence from noise by eye - and
            # which strips happened to land in one batch is not information.
            window = history[-config.log_every :]
            log.info(
                "step %d/%d  loss %.4f  (on-feature %.4f, type %.4f)  mean of %d  %.1f s",
                step,
                config.steps,
                _mean(window, "loss"),
                _mean(window, "on_feature"),
                _mean(window, "type"),
                len(window),
                time.monotonic() - started,
            )

    checkpoint = _save(network, config) if save else None
    return TrainResult(
        network=network,
        checkpoint=checkpoint,
        steps=len(history),
        # The mean of the last logged window, matching what the run printed. A
        # single final batch at this batch size swings further than the whole
        # run's trend, so quoting it would misreport the run either way.
        final_loss=_mean(history[-config.log_every :], "loss"),
        history=tuple(history),
    )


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
    parts = masked_losses(on_logits, type_logits, batch, type_weight=config.type_weight)
    # torch does not annotate Tensor.backward, so strict mode cannot see it.
    parts.total.backward()  # type: ignore[no-untyped-call]
    optimiser.step()
    return parts.as_floats()


def _save(network: DipNet, config: TrainConfig) -> Path:
    """Write the weights with enough beside them to say what they are."""
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = config.checkpoint_path
    torch.save(
        {
            "state_dict": network.state_dict(),
            "model": {
                "base_channels": config.model.base_channels,
                "blocks_per_stage": list(config.model.blocks_per_stage),
            },
            "seed": config.seed,
            "steps": config.steps,
            "dipnet_version": "0.1.0",
        },
        path,
    )
    log.info("wrote %s", path)
    return path


def load(path: Path | str, *, device: torch.device | None = None) -> DipNet:
    """Rebuild a network from a checkpoint, shape and all.

    The checkpoint carries its own architecture, so a caller does not have to
    guess which `configs/train.yaml` produced it - and a mismatch raises here
    rather than loading quietly wrong.
    """
    blob = torch.load(Path(path), map_location=device or "cpu", weights_only=True)
    network = DipNet(
        ModelConfig(
            base_channels=int(blob["model"]["base_channels"]),
            blocks_per_stage=blocks_from(blob["model"]["blocks_per_stage"]),
        )
    )
    network.load_state_dict(blob["state_dict"])
    network.eval()
    return network.to(device) if device is not None else network


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", choices=DEVICES, default=None)
    parser.add_argument("--no-save", action="store_true", help="train without writing weights")
    args = parser.parse_args(argv)

    config = TrainConfig.from_yaml(
        args.config,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        device=args.device,
    )
    result = train(config, save=not args.no_save)
    print(f"\n{result.steps} step(s), final loss {result.final_loss:.4f}")
    if result.checkpoint is not None:
        print(f"checkpoint: {result.checkpoint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
