"""U-Net, masked-autoencoder pretraining, ensembles.

The network and its training loop (GE-0016), held-out scoring and the
on-feature threshold sweep (GE-0031). Pretraining is GE-0020 and ensembles are
GE-0019.

Imported the way the other packages are, so a caller writes
``from dipnet.model import DipNet, train`` rather than reaching for submodules.

One name here is worth pointing at: prefer :func:`load_checkpoint` over
:func:`load` for anything that *runs* the network. A checkpoint carries the
on-feature threshold its weights were measured at, and reading those weights at
a default instead costs most of their precision (GE-0031).
"""

from dipnet.model.data import StripTensors, batches, normalise, tile, to_tensors
from dipnet.model.losses import LossParts, LossWeights, masked_losses, soft_dice_loss
from dipnet.model.train import (
    Checkpoint,
    TrainConfig,
    TrainResult,
    load,
    load_checkpoint,
    train,
)
from dipnet.model.unet import DipNet, ModelConfig, build
from dipnet.model.validate import (
    Assessment,
    SegmentationScore,
    ThresholdSweep,
    assess,
    evaluate,
    seeds_are_disjoint,
    sweep_threshold,
    validation_tiles,
)

__all__ = [
    "Assessment",
    "Checkpoint",
    "DipNet",
    "LossParts",
    "LossWeights",
    "ModelConfig",
    "SegmentationScore",
    "StripTensors",
    "ThresholdSweep",
    "TrainConfig",
    "TrainResult",
    "assess",
    "batches",
    "build",
    "evaluate",
    "load",
    "load_checkpoint",
    "masked_losses",
    "normalise",
    "seeds_are_disjoint",
    "soft_dice_loss",
    "sweep_threshold",
    "tile",
    "to_tensors",
    "train",
    "validation_tiles",
]
