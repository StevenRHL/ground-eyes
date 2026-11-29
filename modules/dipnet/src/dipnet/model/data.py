"""Turning synthetic strips into tensors the network can train on (GE-0016).

The generator already produces everything needed - image, pad mask, per-pixel
class mask - so this module is only about representation, and the one decision
in it that matters is normalisation.

**Each strip is standardised by its own live pixels.** An FMI image has no
absolute scale worth learning: the synthetic generator draws resistivity and
the processed FORGE deliverable is in conductivity (1/OHMM), different tools
gain differently, and section gain was switched automatically while 16A was
logged. A network trained on raw values would learn one well's gain and fail on
the next. Taking the log first (the image is log-normal in character, so a
plain mean is pulled around by a few extreme pixels) and then standardising per
strip removes both scale and offset, which is the only part of the sim-to-real
gap that can be closed here rather than measured later.

Pad gaps take the value zero *after* standardising, so a gap reads as "average
rock" to the convolutions rather than as an extreme, and the mask channel is
what tells the network it is a gap at all.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from torch import Tensor

from dipnet.model.unet import IN_CHANNELS
from dipnet.synth.generator import BACKGROUND_CLASS, SyntheticStrip

__all__ = [
    "StripTensors",
    "normalise",
    "tile",
    "to_tensors",
]

_LOG_FLOOR: Final = 1e-3
"""Below this the image is noise; taking its log would amplify that noise."""

_MIN_LIVE_SPREAD: Final = 1e-6
"""A strip whose live pixels are all one value carries no contrast to scale."""

_UNBATCHED_RANK: Final = 2
"""A single tile's targets are ``(H, W)``; a batch adds one axis in front."""


def normalise(image: np.ndarray, pad_mask: np.ndarray) -> Tensor:
    """Log, then standardise by this strip's own live pixels. Gaps become zero.

    ``image`` may hold ``NaN`` in the gaps - the real reader puts it there - so
    the mask rather than the values decides what is live.
    """
    values = np.asarray(image, dtype=np.float64)
    live = np.asarray(pad_mask, dtype=bool) & np.isfinite(values)
    out = np.zeros(values.shape, dtype=np.float32)
    if not live.any():
        return torch.from_numpy(out)
    logged = np.log10(np.clip(values[live], _LOG_FLOOR, None))
    spread = float(logged.std())
    centred = logged - float(logged.mean())
    out[live] = (centred / spread if spread > _MIN_LIVE_SPREAD else centred).astype(np.float32)
    return torch.from_numpy(out)


@dataclass(frozen=True, slots=True)
class StripTensors:
    """One strip as the network and the losses see it."""

    features: Tensor
    """``(2, H, W)`` float32: the normalised image, then the pad mask."""

    on_feature: Tensor
    """``(H, W)`` float32, 1 where a pixel sits on any feature."""

    classes: Tensor
    """``(H, W)`` int64 class index, 0 for background - the generator's coding."""

    pad_mask: Tensor
    """``(H, W)`` bool, True where a real measurement was made."""

    def __post_init__(self) -> None:
        """Check the shapes agree, batched or not.

        A single tile is ``(2, H, W)`` with ``(H, W)`` targets; a collated
        batch is ``(B, 2, H, W)`` with ``(B, H, W)``. Both are valid here and
        the network accepts only the batched form, so the check is on the
        trailing axes rather than on the rank.
        """
        if self.features.shape[-3] != IN_CHANNELS:
            raise ValueError(
                f"features carry {self.features.shape[-3]} channel(s), expected "
                f"{IN_CHANNELS}: the normalised image and its pad mask"
            )
        grid = tuple(self.pad_mask.shape[-2:])
        for name in ("features", "on_feature", "classes"):
            other = tuple(getattr(self, name).shape[-2:])
            if other != grid:
                raise ValueError(f"{name} is {other} but the pad mask is {grid}")

    @property
    def shape(self) -> tuple[int, int]:
        """Height and width of one tile, ignoring any batch axis."""
        height, width = self.pad_mask.shape[-2:]
        return int(height), int(width)

    @property
    def batched(self) -> bool:
        return self.pad_mask.ndim > _UNBATCHED_RANK

    def to(self, device: torch.device) -> StripTensors:
        return StripTensors(
            features=self.features.to(device),
            on_feature=self.on_feature.to(device),
            classes=self.classes.to(device),
            pad_mask=self.pad_mask.to(device),
        )


def to_tensors(strip: SyntheticStrip) -> StripTensors:
    """One generated strip as tensors, nothing resampled or resized."""
    pad_mask = torch.from_numpy(np.asarray(strip.image.pad_mask, dtype=bool))
    normalised = normalise(strip.image.image, strip.image.pad_mask)
    classes = torch.from_numpy(np.asarray(strip.class_mask, dtype=np.int64))
    return StripTensors(
        features=torch.stack([normalised, pad_mask.to(torch.float32)]),
        on_feature=(classes != BACKGROUND_CLASS).to(torch.float32),
        classes=classes,
        pad_mask=pad_mask,
    )


def tile(tensors: StripTensors, height: int, *, stride: int | None = None) -> list[StripTensors]:
    """Cut a strip into tiles of ``height`` rows, full width.

    Only the depth axis is cut. Azimuth is never tiled: a sinusoid spans the
    whole width by definition, and a model shown a third of a turn would be
    asked to infer an amplitude from an arc that does not constrain one - the
    same failure `configs/fit.yaml` guards against with its azimuth span.

    A strip shorter than one tile comes back whole rather than padded, so the
    caller can train on small fixtures without special-casing.
    """
    if height < 1:
        raise ValueError(f"tile height must be positive, got {height}")
    rows = tensors.shape[0]
    if rows <= height:
        return [tensors]
    step = height if stride is None else stride
    if step < 1:
        raise ValueError(f"tile stride must be positive, got {step}")
    starts = range(0, rows - height + 1, step)
    return [
        StripTensors(
            features=tensors.features[:, start : start + height],
            on_feature=tensors.on_feature[start : start + height],
            classes=tensors.classes[start : start + height],
            pad_mask=tensors.pad_mask[start : start + height],
        )
        for start in starts
    ]


def collate(batch: list[StripTensors]) -> StripTensors:
    """Stack equally shaped tiles into one batch."""
    if not batch:
        raise ValueError("cannot collate an empty batch")
    shapes = {item.shape for item in batch}
    if len(shapes) > 1:
        raise ValueError(f"a batch needs one shape, got {sorted(shapes)}")
    return StripTensors(
        features=torch.stack([item.features for item in batch]),
        on_feature=torch.stack([item.on_feature for item in batch]),
        classes=torch.stack([item.classes for item in batch]),
        pad_mask=torch.stack([item.pad_mask for item in batch]),
    )


def batches(
    strips: Iterator[SyntheticStrip],
    *,
    tile_height: int,
    batch_size: int,
    shuffle_buffer: int = 0,
    seed: int = 0,
) -> Iterator[StripTensors]:
    """Stream batches of tiles from a stream of strips, mixed across strips.

    Generated lazily because the generator is the data set: there is no fixed
    corpus to shuffle, so an "epoch" is however many strips the config asks for
    and every one of them is new.

    ``shuffle_buffer`` is not a detail. A 512-row strip cut into 128-row tiles
    yields exactly four, so a batch of four taken in order is **one strip** -
    and every tile in it carries that strip's handful of planes and therefore
    its handful of classes. Trained that way the class head sees a batch that
    is nearly all conductive, then one that is nearly all resistive, and
    oscillates: measured over 150 steps its loss climbed from 0.58 to 1.79,
    past the 1.39 of guessing uniformly. Holding a buffer of tiles from several
    strips and drawing each batch from it fixes that, at the cost of keeping
    ``shuffle_buffer`` tiles in memory.

    Deterministic for a given ``seed``: the draw order is fixed, so two runs
    with the same config see the same batches.
    """
    return tensor_batches(
        (to_tensors(strip) for strip in strips),
        tile_height=tile_height,
        batch_size=batch_size,
        shuffle_buffer=shuffle_buffer,
        seed=seed,
    )


def tensor_batches(
    strips: Iterator[StripTensors],
    *,
    tile_height: int,
    batch_size: int,
    shuffle_buffer: int = 0,
    seed: int = 0,
) -> Iterator[StripTensors]:
    """:func:`batches` for strips already in tensor form - real labelled ones (GE-0074).

    The tiling, buffering and seeded draw are the same code, so a real batch is
    mixed across windows for exactly the reason a synthetic one is mixed across
    strips.
    """
    if shuffle_buffer < 0:
        raise ValueError(f"shuffle_buffer must not be negative, got {shuffle_buffer}")
    rng = np.random.default_rng(seed)
    target = max(shuffle_buffer, batch_size)
    pending: list[StripTensors] = []
    for tensors in strips:
        pending += tile(tensors, tile_height)
        while len(pending) >= target:
            chosen = rng.choice(len(pending), size=batch_size, replace=False)
            yield collate([pending[index] for index in sorted(chosen, reverse=True)])
            for index in sorted(chosen, reverse=True):
                pending.pop(int(index))
    while len(pending) >= batch_size:
        yield collate(pending[:batch_size])
        pending = pending[batch_size:]
    if pending:
        yield collate(pending)
