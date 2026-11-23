"""U-Net, masked-autoencoder pretraining, ensembles.

The network and its training loop (GE-0016). Pretraining is GE-0020 and
ensembles GE-0019; neither exists yet.

Imported the way the other packages are, so a caller writes
``from dipnet.model import DipNet, train`` rather than reaching for submodules.
"""

from dipnet.model.data import StripTensors, batches, normalise, tile, to_tensors
from dipnet.model.losses import LossParts, masked_losses
from dipnet.model.train import TrainConfig, TrainResult, load, train
from dipnet.model.unet import DipNet, ModelConfig, build

__all__ = [
    "DipNet",
    "LossParts",
    "ModelConfig",
    "StripTensors",
    "TrainConfig",
    "TrainResult",
    "batches",
    "build",
    "load",
    "masked_losses",
    "normalise",
    "tile",
    "to_tensors",
    "train",
]
