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
    "apparent_to_true",
    "borehole_frame",
    "dip_from_amplitude_deg",
    "orientation_error_deg",
    "plane_from_sinusoid",
    "plane_normal",
    "sinusoid_depth_m",
    "true_to_apparent",
    "wrap_azimuth_deg",
]

FloatArray = npt.NDArray[np.float64]

MAX_DIP_DEG = 90.0
"""Exclusive upper bound on dip: ``tan(90 deg)`` is unbounded."""

FULL_TURN_DEG = 360.0
"""One full turn around the borehole wall, in degrees."""

HALF_TURN_DEG = 180.0
"""Half a turn: the azimuth shift that negating a sinusoid's amplitude amounts to."""

_VERTICAL_HOLE_TOLERANCE = 1e-9
"""Below this, a hole is vertical and has no highside direction."""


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


def borehole_frame(
    deviation_deg: float,
    hole_azimuth_deg: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Unit vectors of the borehole frame, as ``(highside, across, axis)``.

    ``axis`` points along the hole in the drilling direction, ``highside`` is
    the up-facing direction perpendicular to it, and ``across`` completes a
    right-handed set. All in earth coordinates ``(north, east, down)``.

    This is the frame an unrolled image is actually drawn in: a feature's trace
    on the image is its apparent attitude relative to the hole, not its
    geological attitude. For a vertical hole the two coincide, which is why the
    distinction is easy to miss and expensive to get wrong - FORGE 16A reaches
    69 degrees of deviation.
    """
    if not 0.0 <= deviation_deg <= HALF_TURN_DEG:
        raise ValueError(f"hole deviation must be in [0, 180], got {deviation_deg}")
    deviation = math.radians(deviation_deg)
    hole_azimuth = math.radians(wrap_azimuth_deg(hole_azimuth_deg))
    axis = np.array(
        [
            math.sin(deviation) * math.cos(hole_azimuth),
            math.sin(deviation) * math.sin(hole_azimuth),
            math.cos(deviation),
        ],
        dtype=np.float64,
    )
    up = np.array([0.0, 0.0, -1.0])
    highside = up - float(np.dot(up, axis)) * axis
    norm = float(np.linalg.norm(highside))
    # A perfectly vertical hole has no highside; north stands in for it, which
    # is the convention an unoriented tool in a vertical hole uses.
    highside = np.array([1.0, 0.0, 0.0]) if norm < _VERTICAL_HOLE_TOLERANCE else highside / norm
    return highside, np.cross(axis, highside), axis


def apparent_to_true(
    apparent_dip_deg: float,
    apparent_azimuth_deg: float,
    deviation_deg: float,
    hole_azimuth_deg: float,
) -> tuple[float, float]:
    """Convert a borehole-frame attitude to a geological one.

    ``apparent_azimuth_deg`` is measured clockwise from borehole highside, and
    ``apparent_dip_deg`` from the plane perpendicular to the hole axis - the
    convention the published FORGE logs use, verified against well 16B to
    within 1e-4 degrees (``docs/pick-conventions.md``).

    Returns ``(true dip, true dip azimuth)`` in degrees.
    """
    highside, across, axis = borehole_frame(deviation_deg, hole_azimuth_deg)
    theta = math.radians(apparent_dip_deg)
    alpha = math.radians(apparent_azimuth_deg)
    local = (
        math.sin(theta) * math.cos(alpha),
        math.sin(theta) * math.sin(alpha),
        -math.cos(theta),
    )
    normal = local[0] * highside + local[1] * across + local[2] * axis
    return _attitude_from_normal(normal)


def true_to_apparent(
    dip_deg: float,
    azimuth_deg: float,
    deviation_deg: float,
    hole_azimuth_deg: float,
) -> tuple[float, float]:
    """Convert a geological attitude to the borehole frame the image is drawn in.

    The inverse of :func:`apparent_to_true`. This is what an expert pick has to
    go through before it can be drawn over an image from a deviated hole.
    """
    plane = Plane(z0_m=0.0, dip_deg=dip_deg, azimuth_deg=azimuth_deg)
    normal = plane_normal(plane)
    highside, across, axis = borehole_frame(deviation_deg, hole_azimuth_deg)
    local = np.array(
        [
            float(np.dot(normal, highside)),
            float(np.dot(normal, across)),
            float(np.dot(normal, axis)),
        ]
    )
    return _attitude_from_normal(local)


def _attitude_from_normal(normal: npt.ArrayLike) -> tuple[float, float]:
    """Dip and dip azimuth of the plane with this normal, in degrees.

    The normal is folded into the upward half first. Without that, the same
    plane yields azimuths 180 degrees apart depending on which pole was
    handed in - a discrepancy that shows up on roughly a third of real picks.
    """
    vector = np.asarray(normal, dtype=np.float64)
    if vector[2] > 0.0:
        vector = -vector
    dip = math.degrees(math.acos(min(1.0, abs(float(vector[2])))))
    azimuth = wrap_azimuth_deg(math.degrees(math.atan2(float(vector[1]), float(vector[0]))))
    return dip, azimuth
