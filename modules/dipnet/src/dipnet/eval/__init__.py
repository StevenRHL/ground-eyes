"""dipnet.eval: the one scoring path for the baseline and the model.

A comparison where the two sides were measured differently is not a
comparison, so everything that produces a number goes through here (MVP.md
section 6.2).

* :mod:`dipnet.eval.alignment` - do expert picks sit on the image? (the GE-0010 gate)
* :mod:`dipnet.eval.config` - tolerances and bins, from ``configs/eval.yaml``
* :mod:`dipnet.eval.domain` - what separates a real strip from a generated one
  (GE-0035); a submodule rather than a re-export, like `azimuth` and `splits`,
  because only the experiment that measures the gap needs it
* :mod:`dipnet.eval.matching` - pairing predicted picks with expert picks
* :mod:`dipnet.eval.metrics` - F1, orientation error, type confusion, calibration
* :mod:`dipnet.eval.report` - one run, and the row it writes to ``docs/results.md``
"""

from dipnet.eval.alignment import (
    AlignmentConfig,
    AlignmentReport,
    PickTrace,
    align_picks,
    picks_in_image,
    to_borehole_frame,
)
from dipnet.eval.config import DEFAULT_CONFIG_PATH, EvalConfig
from dipnet.eval.matching import Match, MatchResult, PickSpacing, match_picks, pick_spacing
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
from dipnet.eval.report import (
    BOREHOLE_FRAME,
    EARTH_FRAME,
    FRAMES,
    HEADLINE_WITHIN_DEG,
    RESULTS_PATH,
    EvalReport,
    evaluate,
)
from dipnet.eval.results import (
    ResultsSchemaError,
    record_note,
    record_result,
    results_header,
)

__all__ = [
    "BOREHOLE_FRAME",
    "DEFAULT_CONFIG_PATH",
    "EARTH_FRAME",
    "FRAMES",
    "HEADLINE_WITHIN_DEG",
    "AlignmentConfig",
    "AlignmentReport",
    "FEATURE_TYPES",
    "RESULTS_PATH",
    "ConfusionMatrix",
    "EvalConfig",
    "EvalReport",
    "Match",
    "MatchResult",
    "OrientationErrors",
    "PickScore",
    "PickSpacing",
    "PickTrace",
    "ResultsSchemaError",
    "align_picks",
    "calibration_error",
    "confusion_matrix",
    "evaluate",
    "match_picks",
    "orientation_errors_deg",
    "pick_f1",
    "pick_spacing",
    "picks_in_image",
    "record_note",
    "record_result",
    "results_header",
    "to_borehole_frame",
]
