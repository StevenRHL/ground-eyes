"""Fine-tune a synthetic DipNet on real labelled FMI as well (GE-0074).

    uv run python -m dipnet.model.finetune             # configs/finetune.yaml
    uv run python -m dipnet.model.finetune --steps 20  # smoke run

Starts from a synthetic checkpoint and keeps training on a mix of synthetic
strips and real windows labelled by :mod:`dipnet.model.real_data`. Three
choices are what make the run's numbers mean something:

* **Selection on real held-out data.** The step kept, and the threshold saved
  with it, are chosen on fixed windows from a depth block of a training well
  that is never trained on - not on synthetic strips, which would keep the
  model best at fake rock, and not on a test well.
* **Synthetic held-out scored alongside.** If fine-tuning makes the network
  forget the geometry the generator taught it, that shows here.
* **The same checkpoint format.** Saved through the same fields as
  :func:`dipnet.model.train._save`, so :func:`load_checkpoint` reads it and
  every experiment can score it like any other.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
import yaml

from dipnet.io.registry import repo_root
from dipnet.model.data import StripTensors, collate, tensor_batches, tile
from dipnet.model.real_data import LabelledWell, load_labelled_well, real_strips
from dipnet.model.train import (
    TrainConfig,
    _lr_factor,
    _step,
    load_checkpoint,
    resolve_device,
    strip_stream,
    synth_fingerprint,
)
from dipnet.model.validate import VALIDATION_SEED_OFFSET, assess, validation_tiles
from dipnet.synth import SynthConfig

__all__ = ["FinetuneConfig", "finetune", "main", "real_validation_tiles"]

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH: Final = repo_root() / "configs" / "finetune.yaml"


@dataclass(frozen=True)
class FinetuneConfig:
    """What `configs/finetune.yaml` adds to `configs/train.yaml`."""

    init_from: Path
    checkpoint_name: str
    steps: int
    learning_rate: float
    warmup_steps: int
    real_fraction: float
    train_m: dict[str, tuple[tuple[float, float], ...]]
    validation_m: dict[str, tuple[float, float]]
    validation_windows: int
    validation_seed: int

    def __post_init__(self) -> None:
        if not 0.0 < self.real_fraction <= 1.0:
            raise ValueError(f"real_fraction must be in (0, 1], got {self.real_fraction}")
        for well, (low, high) in self.validation_m.items():
            for start, stop in self.train_m.get(well, ()):
                if start < high and low < stop:
                    raise ValueError(
                        f"{well}: training interval {start}-{stop} m overlaps the validation "
                        f"block {low}-{high} m, so the kept step would be chosen on data it "
                        "trained on"
                    )

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_CONFIG_PATH, **overrides: Any) -> FinetuneConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        wells = raw["wells"]
        fields: dict[str, Any] = {
            "init_from": repo_root() / raw["init_from"],
            "checkpoint_name": str(raw["checkpoint_name"]),
            "steps": int(raw["steps"]),
            "learning_rate": float(raw["learning_rate"]),
            "warmup_steps": int(raw["warmup_steps"]),
            "real_fraction": float(raw["real_fraction"]),
            "train_m": {
                str(w): tuple((float(a), float(b)) for a, b in spec["train_m"])
                for w, spec in wells.items()
            },
            "validation_m": {
                str(w): (float(spec["validation_m"][0]), float(spec["validation_m"][1]))
                for w, spec in wells.items()
                if "validation_m" in spec
            },
            "validation_windows": int(raw["validation_windows"]),
            "validation_seed": int(raw["validation_seed"]),
        }
        fields.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**fields)


def real_validation_tiles(
    sources: Sequence[LabelledWell], *, windows: int, rows: int, config: TrainConfig, seed: int
) -> tuple[StripTensors, ...]:
    """Fixed real windows from the validation blocks, tiled and batched once."""
    tiles: list[StripTensors] = []
    for window in islice(real_strips(sources, rows=rows, seed=seed), windows):
        tiles += tile(window, config.tile_height)
    size = config.batch_size
    return tuple(collate(tiles[i : i + size]) for i in range(0, len(tiles), size))


def _mixed(
    synthetic: Iterator[StripTensors], real: Iterator[StripTensors], fraction: float, seed: int
) -> Iterator[tuple[str, StripTensors]]:
    rng = np.random.default_rng(seed)
    while True:
        yield ("real", next(real)) if rng.random() < fraction else ("synthetic", next(synthetic))


def finetune(
    tuning: FinetuneConfig, base: TrainConfig, *, save: bool = True
) -> tuple[Path | None, dict[str, Any]]:
    """Run the fine-tune; return the checkpoint written and a summary of the kept step."""
    torch.manual_seed(base.seed)
    device = resolve_device(base.device)
    start = load_checkpoint(tuning.init_from)
    synth = start.synth if start.synth is not None else SynthConfig.from_yaml()
    network = start.network.to(device)
    config = dataclasses.replace(
        base,
        steps=tuning.steps,
        learning_rate=tuning.learning_rate,
        warmup_steps=tuning.warmup_steps,
        checkpoint_name=tuning.checkpoint_name,
    )
    rows = synth.strip.depth_samples

    log.info("loading %s", ", ".join(tuning.train_m))
    train_sources = [load_labelled_well(w, spans) for w, spans in tuning.train_m.items()]
    val_sources = [
        dataclasses.replace(source, allowed_m=(tuning.validation_m[source.well],))
        for source in train_sources
        if source.well in tuning.validation_m
    ]
    real_val = real_validation_tiles(
        val_sources,
        windows=tuning.validation_windows,
        rows=rows,
        config=config,
        seed=tuning.validation_seed,
    )
    synthetic_val = validation_tiles(
        strip_stream(synth, seed=config.seed + VALIDATION_SEED_OFFSET),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        n_batches=config.val_batches,
    )
    log.info(
        "validation: %d real tile batch(es) from %s, %d synthetic",
        len(real_val),
        tuning.validation_m,
        len(synthetic_val),
    )

    from dipnet.model.data import batches  # noqa: PLC0415

    synthetic = batches(
        strip_stream(synth, seed=config.seed),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        shuffle_buffer=config.shuffle_buffer,
        seed=config.seed,
    )
    real = tensor_batches(
        real_strips(train_sources, rows=rows, seed=config.seed),
        tile_height=config.tile_height,
        batch_size=config.batch_size,
        shuffle_buffer=config.shuffle_buffer,
        seed=config.seed,
    )
    stream = _mixed(synthetic, real, tuning.real_fraction, config.seed)

    network.train()
    optimiser = torch.optim.AdamW(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, _lr_factor(config))

    def check(step: int) -> dict[str, Any]:
        on_real = assess(network, real_val, weights=config.loss_weights, device=device)
        on_synth = assess(network, synthetic_val, weights=config.loss_weights, device=device)
        network.train()
        log.info(
            "  step %d  real held-out pixel F1 %.3f (P %.3f R %.3f) at %.3f  type %.3f  |  "
            "synthetic held-out F1 %.3f",
            step,
            on_real.score.f1,
            on_real.score.precision,
            on_real.score.recall,
            on_real.sweep.threshold,
            on_real.score.type_accuracy,
            on_synth.score.f1,
        )
        return {"step": step, "real": on_real, "synthetic": on_synth}

    best = check(0)
    best_state = {k: v.detach().to("cpu").clone() for k, v in network.state_dict().items()}
    history: list[dict[str, float]] = []
    started = time.monotonic()
    counts = {"real": 0, "synthetic": 0}
    for step, (source, batch) in zip(range(1, config.steps + 1), stream, strict=False):
        counts[source] += 1
        parts = _step(network, optimiser, batch.to(device), config)
        scheduler.step()
        history.append({"step": float(step), "real": float(source == "real"), **parts})
        if step % config.log_every == 0:
            window = history[-config.log_every :]
            log.info(
                "step %d/%d  loss %.4f  %d real / %d synthetic  %.0f s",
                step,
                config.steps,
                float(np.mean([row["loss"] for row in window])),
                counts["real"],
                counts["synthetic"],
                time.monotonic() - started,
            )
        if step % config.val_every == 0 or step == config.steps:
            checked = check(step)
            history[-1].update(
                {
                    "val_real_f1": checked["real"].score.f1,
                    "val_synthetic_f1": checked["synthetic"].score.f1,
                }
            )
            if checked["real"].score.f1 > best["real"].score.f1:
                best = checked
                best_state = {
                    k: v.detach().to("cpu").clone() for k, v in network.state_dict().items()
                }

    network.load_state_dict(best_state)
    kept_real, kept_synth = best["real"], best["synthetic"]
    log.info(
        "keeping step %d: real held-out pixel F1 %.3f at threshold %.3f (synthetic %.3f)",
        best["step"],
        kept_real.score.f1,
        kept_real.sweep.threshold,
        kept_synth.score.f1,
    )
    summary = {
        "kept_step": best["step"],
        "real_validation": kept_real.score.as_floats(),
        "synthetic_validation": kept_synth.score.as_floats(),
        "threshold": kept_real.sweep.threshold,
        "batches": counts,
    }
    if not save:
        return None, summary
    path = _save(
        network,
        config=config,
        tuning=tuning,
        synth=synth,
        best=best,
        history=history,
        summary=summary,
    )
    return path, summary


def _save(  # noqa: PLR0913
    network: torch.nn.Module,
    *,
    config: TrainConfig,
    tuning: FinetuneConfig,
    synth: SynthConfig,
    best: dict[str, Any],
    history: list[dict[str, float]],
    summary: dict[str, Any],
) -> Path:
    """Write the kept weights in the format :func:`load_checkpoint` reads."""
    path = config.checkpoint_dir / config.checkpoint_name
    path.parent.mkdir(parents=True, exist_ok=True)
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
            "synth_fingerprint": synth_fingerprint(synth),
            "synth": dataclasses.asdict(synth),
            # Swept on the real validation block, so this is a real-domain cut.
            "threshold": best["real"].sweep.threshold,
            "best_step": best["step"],
            "validation": best["real"].score.as_floats(),
            "seen": best["synthetic"].score.as_floats(),
            "threshold_curve": list(best["real"].sweep.curve),
            "history": history,
            "finetune": {
                "init_from": str(tuning.init_from.relative_to(repo_root())),
                "real_fraction": tuning.real_fraction,
                "train_m": {k: [list(s) for s in v] for k, v in tuning.train_m.items()},
                "validation_m": {k: list(v) for k, v in tuning.validation_m.items()},
                "batches": summary["batches"],
            },
        },
        path,
    )
    log.info("wrote %s", path)
    return path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    tuning = FinetuneConfig.from_yaml(steps=args.steps)
    path, summary = finetune(tuning, TrainConfig.from_yaml(), save=not args.no_save)
    print(f"kept step {summary['kept_step']}, threshold {summary['threshold']:.3f}")
    print(f"real held-out: {summary['real_validation']}")
    print(f"synthetic held-out: {summary['synthetic_validation']}")
    if path is not None:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
