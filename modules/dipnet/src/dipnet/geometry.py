"""Sinusoid <-> plane geometry: the one equation the whole module is built on.

A planar feature cutting a cylindrical borehole traces a tilted ellipse. On an
unrolled borehole image (depth down, azimuth across) that ellipse is a single
sine wave. For a hole of diameter ``D`` and a plane of dip angle ``theta`` and
dip azimuth ``alpha`` centred at depth ``z0`` (MVP.md section 3)::

    z(phi) = z0 + (D / 2) * tan(theta) * cos(phi - alpha)

so the amplitude is ``A = (D / 2) * tan(theta)``, dip comes back as
``theta = arctan(2A / D)``, and the deepest point of the curve sits at
``phi = alpha``.

The synthetic generator draws features with these functions and the fitter
recovers orientations with the same ones, so the two can never drift apart.

Conventions used throughout:

* Depth increases **downward**, in metres along the borehole (measured depth).
* Azimuth is degrees clockwise from north, in ``[0, 360)``.
* Vectors are right-handed ``(north, east, down)``.
* Dip is in ``[0, 90)``: a vertical plane has no finite sinusoid amplitude.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

__all__ = [
    "FULL_TURN_DEG",
    "HALF_TURN_DEG",
    "MAX_DIP_DEG",
    "Plane",
    "amplitude_m",
    "dip_from_amplitude_deg",
    "orientation_error_deg",
    "plane_from_sinusoid",
    "plane_normal",
    "sinusoid_depth_m",
    "wrap_azimuth_deg",
]

FloatArray = npt.NDArray[np.float64]

MAX_DIP_DEG = 90.0
"""Exclusive upper bound on dip: ``tan(90 deg)`` is unbounded."""

FULL_TURN_DEG = 360.0
"""One full turn around the borehole wall, in degrees."""

HALF_TURN_DEG = 180.0
"""Half a turn: the azimuth shift that negating a sinusoid's amplitude amounts to."""


def wrap_azimuth_deg(azimuth_deg: float) -> float:
    """Wrap an azimuth into ``[0, 360)`` degrees.

    >>> wrap_azimuth_deg(-90.0)
    270.0
    """
    if not math.isfinite(azimuth_deg):
        raise ValueError(f"azimuth_deg must be finite, got {azimuth_deg}")
    wrapped = azimuth_deg % FULL_TURN_DEG
    # Float modulo can round up to exactly 360.0 for tiny negative inputs.
    return 0.0 if wrapped >= FULL_TURN_DEG else wrapped


def _check_dip(dip_deg: float) -> None:
    if not math.isfinite(dip_deg) or not 0.0 <= dip_deg < MAX_DIP_DEG:
        raise ValueError(f"dip_deg must be finite and in [0, {MAX_DIP_DEG}), got {dip_deg}")


def _check_diameter(hole_diameter_m: float) -> None:
    if not math.isfinite(hole_diameter_m) or hole_diameter_m <= 0.0:
        raise ValueError(f"hole diameter must be finite and positive, got {hole_diameter_m}")


@dataclass(frozen=True, slots=True)
class Plane:
    """A planar feature: where it crosses the borehole axis, and its orientation.

    Azimuth is normalised into ``[0, 360)`` on construction, so two planes that
    differ only by full turns compare equal.
    """

    z0_m: float
    """Depth at which the plane crosses the borehole axis, metres MD."""

    dip_deg: float
    """Dip angle from horizontal, degrees, in ``[0, 90)``."""

    azimuth_deg: float
    """Dip azimuth (direction of steepest descent), degrees clockwise from north."""

    def __post_init__(self) -> None:
        if not math.isfinite(self.z0_m):
            raise ValueError(f"z0_m must be finite, got {self.z0_m}")
        _check_dip(self.dip_deg)
        object.__setattr__(self, "azimuth_deg", wrap_azimuth_deg(self.azimuth_deg))


def amplitude_m(dip_deg: float, hole_diameter_m: float) -> float:
    """Sinusoid amplitude ``A = (D / 2) * tan(theta)``, in metres."""
    _check_dip(dip_deg)
    _check_diameter(hole_diameter_m)
    return 0.5 * hole_diameter_m * math.tan(math.radians(dip_deg))


def dip_from_amplitude_deg(amplitude: float, hole_diameter_m: float) -> float:
    """Dip angle ``theta = arctan(2A / D)``, in degrees: the inverse of :func:`amplitude_m`."""
    if not math.isfinite(amplitude) or amplitude < 0.0:
        raise ValueError(f"amplitude must be finite and non-negative, got {amplitude}")
    _check_diameter(hole_diameter_m)
    return math.degrees(math.atan2(2.0 * amplitude, hole_diameter_m))


def sinusoid_depth_m(
    plane: Plane,
    azimuth_deg: float | npt.ArrayLike,
    hole_diameter_m: float,
) -> FloatArray:
    """Depth of the plane's trace at one or more azimuths, metres MD.

    Evaluates ``z(phi) = z0 + A * cos(phi - alpha)``. Returns an array shaped
    like ``azimuth_deg`` (0-d for a scalar), so callers can pass a whole
    azimuth axis.
    """
    amplitude = amplitude_m(plane.dip_deg, hole_diameter_m)
    phi = np.asarray(azimuth_deg, dtype=np.float64)
    offset = np.cos(np.radians(phi - plane.azimuth_deg))
    return np.asarray(plane.z0_m + amplitude * offset, dtype=np.float64)


def plane_from_sinusoid(
    z0_m: float,
    amplitude: float,
    phase_deg: float,
    hole_diameter_m: float,
) -> Plane:
    """Recover a :class:`Plane` from a fitted sinusoid.

    ``amplitude`` (metres) and ``phase_deg`` are the ``A`` and ``alpha`` of
    ``z0 + A * cos(phi - alpha)``. A fitter may return a negative amplitude for
    a curve it has described half a turn out of phase; that is the same plane,
    so the sign is folded into the azimuth rather than rejected.
    """
    if not math.isfinite(amplitude):
        raise ValueError(f"amplitude must be finite, got {amplitude}")
    flipped = amplitude < 0.0
    return Plane(
        z0_m=z0_m,
        dip_deg=dip_from_amplitude_deg(-amplitude if flipped else amplitude, hole_diameter_m),
        azimuth_deg=phase_deg + (HALF_TURN_DEG if flipped else 0.0),
    )


def plane_normal(plane: Plane) -> FloatArray:
    """Unit normal (pole) of the plane as ``(north, east, down)``.

    Points upward, so the ``down`` component is ``-cos(theta)``. Only the axis
    matters for :func:`orientation_error_deg`, which takes the absolute dot
    product, so the choice of sign is a convention rather than a constraint.
    """
    theta = math.radians(plane.dip_deg)
    alpha = math.radians(plane.azimuth_deg)
    return np.array(
        [
            math.sin(theta) * math.cos(alpha),
            math.sin(theta) * math.sin(alpha),
            -math.cos(theta),
        ],
        dtype=np.float64,
    )


def orientation_error_deg(predicted: Plane, expert: Plane) -> float:
    """Angle between two plane normals, ``delta = arccos(|n_hat . n|)``, in degrees.

    This is DipNet's headline orientation metric (MVP.md section 3). Reporting
    dip error and azimuth error separately would be misleading, because azimuth
    is meaningless for a near-flat plane; the angle between normals degrades
    gracefully instead. Depth is ignored. The result is in ``[0, 90]``.

    Computed as ``2 * atan2(|a - b|, |a + b|)`` on the two unit normals rather
    than literally as ``arccos``: the two agree to machine precision, but
    ``arccos`` loses most of its significant digits near a dot product of 1,
    which is exactly where a good prediction lands.
    """
    a = plane_normal(predicted)
    b = plane_normal(expert)
    if float(np.dot(a, b)) < 0.0:  # same plane, opposite pole: fold to the acute angle
        b = -b
    return math.degrees(
        2.0 * math.atan2(float(np.linalg.norm(a - b)), float(np.linalg.norm(a + b)))
    )
