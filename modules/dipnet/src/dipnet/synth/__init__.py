"""dipnet.synth: unlimited, exactly labelled synthetic FMI strips.

* :mod:`dipnet.synth.config` - settings from ``configs/synth.yaml``, every
  artefact independently switchable for the realism ablation
* :mod:`dipnet.synth.generator` - :func:`~dipnet.synth.generator.generate`
"""

from dipnet.synth.config import DEFAULT_SYNTH_CONFIG_PATH, ArtefactConfig, SynthConfig
from dipnet.synth.generator import (
    BACKGROUND_CLASS,
    CLASS_INDEX,
    SyntheticStrip,
    generate,
    generate_many,
)

__all__ = [
    "BACKGROUND_CLASS",
    "CLASS_INDEX",
    "DEFAULT_SYNTH_CONFIG_PATH",
    "ArtefactConfig",
    "SynthConfig",
    "SyntheticStrip",
    "generate",
    "generate_many",
]
