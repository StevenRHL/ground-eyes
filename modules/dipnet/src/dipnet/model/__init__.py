"""U-Net, masked-autoencoder pretraining, ensembles.

The network and its training loop (GE-0016), held-out scoring and the
on-feature threshold sweep (GE-0031). Pretraining is GE-0020 and ensembles are
GE-0019.

Imported the way the other packages are, so a caller writes
``from dipnet.model import DipNet, train`` rather than reaching for submodules.

Two names here are worth pointing at. :func:`load_checkpoint` is the only
loader: a checkpoint carries the on-feature threshold its weights were measured
at, and reading those weights at a default instead costs most of their
precision (GE-0031). And :func:`predict` stops at the probabilities, so a
threshold sweep pays for the network once per strip rather than once per
candidate cut (GE-0033); :func:`segment` is the one-call form.
"""

from dipnet.model.data import StripTensors, batches, normalise, tile, to_tensors
from dipnet.model.losses import LossParts, LossWeights, masked_losses, soft_dice_loss
from dipnet.model.predict import (
    DEFAULT_THRESHOLD,
    Prediction,
    Thresholds,
    predict,
    segment,
)
from dipnet.model.train import (
    Checkpoint,
    TrainConfig,
    TrainResult,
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
    "DEFAULT_THRESHOLD",
    "Assessment",
    "Checkpoint",
    "DipNet",
    "LossParts",
    "LossWeights",
    "ModelConfig",
    "Prediction",
    "SegmentationScore",
    "StripTensors",
    "ThresholdSweep",
    "Thresholds",
    "TrainConfig",
    "TrainResult",
    "assess",
    "batches",
    "build",
    "evaluate",
    "load_checkpoint",
    "masked_losses",
    "normalise",
    "predict",
    "seeds_are_disjoint",
    "segment",
    "soft_dice_loss",
    "sweep_threshold",
    "tile",
    "to_tensors",
    "train",
    "validation_tiles",
]
