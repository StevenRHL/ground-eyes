"""dipnet.synth: unlimited, exactly labelled synthetic FMI strips.

* :mod:`dipnet.synth.config` - settings from ``configs/synth.yaml``, every
  artefact independently switchable for the realism ablation
* :mod:`dipnet.synth.generator` - :func:`~dipnet.synth.generator.generate`
* :mod:`dipnet.synth.identifiability` - the best type accuracy the generator
  permits, whatever the network (GE-0041)
* :mod:`dipnet.synth.fit` - the texture knobs fitted to real FMI, from
  `configs/synthfit.yaml` (GE-0036, ADR 0003)
"""

from dipnet.synth.config import DEFAULT_SYNTH_CONFIG_PATH, ArtefactConfig, SynthConfig
from dipnet.synth.fit import FitConfig, FitResult, Targets, fit, targets_from
from dipnet.synth.generator import (
    BACKGROUND_CLASS,
    CLASS_INDEX,
    SyntheticStrip,
    generate,
    generate_many,
)
from dipnet.synth.identifiability import Ceiling, ceiling

__all__ = [
    "BACKGROUND_CLASS",
    "CLASS_INDEX",
    "DEFAULT_SYNTH_CONFIG_PATH",
    "ArtefactConfig",
    "Ceiling",
    "FitConfig",
    "FitResult",
    "SynthConfig",
    "SyntheticStrip",
    "Targets",
    "ceiling",
    "fit",
    "generate",
    "generate_many",
    "targets_from",
]
