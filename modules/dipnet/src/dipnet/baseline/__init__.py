"""dipnet.baseline: the classical interpreter DipNet has to beat.

Scored by the same :mod:`dipnet.eval` code and the same config as the model,
because a comparison measured two different ways is not a comparison.
"""

from dipnet.baseline.hough import (
    AXIS_SPACINGS,
    BASELINE_CLASS,
    DEFAULT_BASELINE_CONFIG_PATH,
    BaselineConfig,
    HoughResult,
    detect_edges,
    hough_accumulate,
    run_baseline,
)

__all__ = [
    "AXIS_SPACINGS",
    "BASELINE_CLASS",
    "DEFAULT_BASELINE_CONFIG_PATH",
    "BaselineConfig",
    "HoughResult",
    "detect_edges",
    "hough_accumulate",
    "run_baseline",
]
