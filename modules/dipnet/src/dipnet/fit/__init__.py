"""RANSAC sinusoid fitting from predicted masks (GE-0017).

The step between "this pixel is on a feature" and "there is a conductive
fracture at this depth, dipping this much, this way". See
:mod:`dipnet.fit.ransac` for why it is sequential RANSAC rather than connected
components.
"""

from dipnet.fit.ransac import (
    DEFAULT_CONFIG_PATH,
    Candidate,
    FitConfig,
    FitResult,
    fit_mask,
    fit_sinusoid,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "Candidate",
    "FitConfig",
    "FitResult",
    "fit_mask",
    "fit_sinusoid",
]
