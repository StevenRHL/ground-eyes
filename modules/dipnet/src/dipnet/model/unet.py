"""The DipNet segmentation network: a small U-Net with a ResNet-style encoder (GE-0016).

Two heads, because the two questions are not the same question. *On a feature*
is asked of every measured pixel and is what the RANSAC fitter groups on
(:mod:`dipnet.fit.ransac`). *Which class* is only meaningful where there is a
feature at all, so it is trained and read only there - a class prediction on
background rock is not a wrong answer, it is an answer to nothing.

Three decisions in here are about borehole images rather than about U-Nets.

**The pad mask is an input channel, not a fill value.** A quarter to a half of
every FMI strip is gap where no electrode touched rock (MVP.md section 3: mask
them, never fill them silently). Handing the network a filled image alone would
have it learn the fill; handing it the mask alongside lets it learn that those
columns carry no evidence. The loss ignores them too
(:func:`dipnet.model.losses.masked_losses`).

**Azimuth wraps and depth does not.** Column 359 and column 0 are neighbours on
the borehole wall. Padding the azimuth axis circularly makes that true for the
convolutions as well, which matters because a sinusoid crossing the seam is one
feature and not two. Depth is padded by replication, since the top of a strip
has no wrap-around to borrow from.

**No downsampling in the stem.** A classification ResNet starts with a stride-2
7x7 convolution and a max-pool, dropping to a quarter resolution before the
first block. The features here are two to twenty millimetres thick on an image
sampled every 2.5 millimetres - a few pixels - so a quarter of the resolution
is most of the signal. The stem keeps full resolution and the stages do the
downsampling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn

from dipnet.eval.metrics import FEATURE_TYPES

__all__ = [
    "BasicBlock",
    "DipNet",
    "ModelConfig",
    "pad_to_multiple",
]

N_CLASSES: Final = len(FEATURE_TYPES)
"""Feature classes the type head predicts. Background is not one of them."""

IN_CHANNELS: Final = 2
"""The normalised image and its pad mask."""

_KERNEL: Final = 3
_MIN_STAGES: Final = 1


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Shape of the network, from the ``model`` block of ``configs/train.yaml``."""

    base_channels: int
    blocks_per_stage: tuple[int, ...]
    """Residual blocks in each encoder stage. ``(2, 2, 2, 2)`` is ResNet-18's."""

    def __post_init__(self) -> None:
        if self.base_channels < 1:
            raise ValueError(f"base_channels must be positive, got {self.base_channels}")
        if len(self.blocks_per_stage) < _MIN_STAGES:
            raise ValueError("the encoder needs at least one stage")
        if any(count < 1 for count in self.blocks_per_stage):
            raise ValueError(f"every stage needs at least one block, got {self.blocks_per_stage}")

    @property
    def stages(self) -> int:
        return len(self.blocks_per_stage)

    @property
    def size_multiple(self) -> int:
        """Input height and width must be a multiple of this.

        Each stage halves the resolution, so an input that is not a multiple
        cannot be reassembled exactly by the decoder.
        """
        return int(2**self.stages)

    @property
    def stage_channels(self) -> tuple[int, ...]:
        return tuple(self.base_channels * 2**index for index in range(self.stages))


def pad_to_multiple(x: Tensor, multiple: int) -> tuple[Tensor, tuple[int, int]]:
    """Pad ``(B, C, H, W)`` up to a multiple of ``multiple``, azimuth circularly.

    Returns the padded tensor and the padding added, so the caller can crop the
    output back to the size it asked about. Width is azimuth and wraps; height
    is depth and is replicated.
    """
    height, width = x.shape[-2:]
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    if pad_w:
        # Circular padding cannot exceed the axis it wraps around.
        if pad_w >= width:
            raise ValueError(f"cannot wrap {pad_w} column(s) around an axis of {width}")
        x = nn.functional.pad(x, (0, pad_w, 0, 0), mode="circular")
    if pad_h:
        x = nn.functional.pad(x, (0, 0, 0, pad_h), mode="replicate")
    return x, (pad_h, pad_w)


def _conv(in_channels: int, out_channels: int, *, stride: int = 1) -> nn.Conv2d:
    """A 3x3 convolution that wraps in azimuth.

    ``circular`` padding applies to both axes, which is wrong for depth by the
    one pixel a 3x3 kernel reaches. That is a better error than a zero border
    at the azimuth seam, where a real sinusoid crosses on every strip.
    """
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=_KERNEL,
        stride=stride,
        padding=1,
        padding_mode="circular",
        bias=False,
    )


class BasicBlock(nn.Module):
    """A ResNet basic block: two 3x3 convolutions and a skip."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _conv(in_channels, out_channels, stride=stride)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = _conv(out_channels, out_channels)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        residual: Tensor = self.shortcut(x)
        activated: Tensor = self.relu(out + residual)
        return activated


def _stage(in_channels: int, out_channels: int, blocks: int, *, stride: int) -> nn.Sequential:
    layers = [BasicBlock(in_channels, out_channels, stride=stride)]
    layers += [BasicBlock(out_channels, out_channels) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


class _Up(nn.Module):
    """One decoder step: upsample, concatenate the skip, then a block."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.block = BasicBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        upsampled: Tensor = self.up(x)
        out: Tensor = self.block(torch.cat([upsampled, skip], dim=1))
        return out


class DipNet(nn.Module):
    """Per-pixel "on a feature" and feature class for one FMI strip.

    ``forward`` takes ``(B, 2, H, W)`` - the normalised image and its pad mask -
    and returns logits at the same height and width: ``(B, 1, H, W)`` for
    on-feature and ``(B, 4, H, W)`` for the class. Both are logits, not
    probabilities: the losses take logits, and nothing downstream should read a
    confidence off this network before GE-0019 calibrates one.

    Any height and width are accepted; they are padded up to
    :attr:`ModelConfig.size_multiple` internally and the outputs are cropped
    back, so a caller never has to know the stage count.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        channels = config.stage_channels

        self.stem = nn.Sequential(
            _conv(IN_CHANNELS, channels[0]),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )
        # Stage 0 keeps the stem's resolution; every later stage halves it, so
        # a four-stage encoder sees the strip at 1, 1/2, 1/4 and 1/8.
        self.encoder = nn.ModuleList(
            [
                _stage(
                    channels[0] if index == 0 else channels[index - 1],
                    channels[index],
                    config.blocks_per_stage[index],
                    stride=1 if index == 0 else 2,
                )
                for index in range(config.stages)
            ]
        )
        self.decoder = nn.ModuleList(
            [
                _Up(channels[index], channels[index - 1], channels[index - 1])
                for index in range(config.stages - 1, 0, -1)
            ]
        )
        self.on_feature_head = nn.Conv2d(channels[0], 1, kernel_size=1)
        self.type_head = nn.Conv2d(channels[0], N_CLASSES, kernel_size=1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        height, width = x.shape[-2:]
        padded, _ = pad_to_multiple(x, self.config.size_multiple)
        out = self.stem(padded)
        skips: list[Tensor] = []
        for stage in self.encoder:
            out = stage(out)
            skips.append(out)
        for step, skip in zip(self.decoder, reversed(skips[:-1]), strict=True):
            out = step(out, skip)
        out = out[..., :height, :width]
        return self.on_feature_head(out), self.type_head(out)

    @property
    def n_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build(config: ModelConfig, *, seed: int | None = None) -> DipNet:
    """A freshly initialised network, reproducibly if a seed is given."""
    if seed is not None:
        torch.manual_seed(seed)
    return DipNet(config)


def blocks_from(raw: Sequence[object]) -> tuple[int, ...]:
    """Read a ``blocks_per_stage`` list from YAML."""
    return tuple(int(value) for value in raw)  # type: ignore[call-overload]
