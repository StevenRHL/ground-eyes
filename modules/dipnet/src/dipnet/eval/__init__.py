"""dipnet.eval: the one scoring path for the baseline and the model.

A comparison where the two sides were measured differently is not a
comparison, so everything that produces a number goes through here (MVP.md
section 6.2).

* :mod:`dipnet.eval.config` - tolerances and bins, from ``configs/eval.yaml``
* :mod:`dipnet.eval.matching` - pairing predicted picks with expert picks
* :mod:`dipnet.eval.metrics` - F1, orientation error, type confusion, calibration
* :mod:`dipnet.eval.report` - one run, and the row it writes to ``docs/results.md``
"""

from dipnet.eval.config import DEFAULT_CONFIG_PATH, EvalConfig
from dipnet.eval.matching import Match, MatchResult, match_picks
from dipnet.eval.metrics import (
    FEATURE_TYPES,
    ConfusionMatrix,
    OrientationErrors,
    PickScore,
    calibration_error,
    confusion_matrix,
    orientation_errors_deg,
    pick_f1,
)
from dipnet.eval.report import RESULTS_PATH, EvalReport, evaluate
from dipnet.eval.results import record_result, results_header

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "FEATURE_TYPES",
    "RESULTS_PATH",
    "ConfusionMatrix",
    "EvalConfig",
    "EvalReport",
    "Match",
    "MatchResult",
    "OrientationErrors",
    "PickScore",
    "calibration_error",
    "confusion_matrix",
    "evaluate",
    "match_picks",
    "orientation_errors_deg",
    "pick_f1",
    "record_result",
    "results_header",
]
