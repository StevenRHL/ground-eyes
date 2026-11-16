"""Property and unit tests for the sinusoid <-> plane geometry (GE-0012).

Written before the implementation. The single equation under test is MVP.md
section 3::

    z(phi) = z0 + (D / 2) * tan(theta) * cos(phi - alpha)

so a plane of dip ``theta`` and dip azimuth ``alpha`` cutting a borehole of
diameter ``D`` unrolls to one sine wave whose deepest point lies at
``phi = alpha``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from dipnet.geometry import (
    FULL_TURN_DEG,
    MAX_DIP_DEG,
    Plane,
    amplitude_m,
    apparent_to_true,
    borehole_frame,
    dip_from_amplitude_deg,
    orientation_error_deg,
    plane_from_sinusoid,
    plane_normal,
    sinusoid_depth_m,
    true_to_apparent,
    wrap_azimuth_deg,
)
from hypothesis import assume, given, settings
from hypothesis import strategies as st

HOLE_D = 0.2159  # 8.5 in in metres, a common FMI hole size
MAX_SYNTH_DIP_DEG = 85.0  # the generator's dip range (MVP.md section 6.1)
FLAT_DIP_TOL_DEG = 1e-6  # below this, azimuth carries no information
HALF_TURN = 180.0
ROUND_TRIP_TOL_DEG = 1e-6
MIN_DEVIATION_EFFECT_DEG = 10.0
MAX_HOLE_DEVIATION_DEG = 80.0

dips = st.floats(min_value=0.0, max_value=MAX_SYNTH_DIP_DEG, allow_nan=False)
azimuths = st.floats(min_value=0.0, max_value=360.0, exclude_max=True, allow_nan=False)
depths = st.floats(min_value=0.0, max_value=5000.0, allow_nan=False)
diameters = st.floats(min_value=0.05, max_value=0.6, allow_nan=False)
planes = st.builds(Plane, z0_m=depths, dip_deg=dips, azimuth_deg=azimuths)


class TestAmplitude:
    def test_flat_plane_has_zero_amplitude(self) -> None:
        assert amplitude_m(0.0, HOLE_D) == 0.0

    def test_forty_five_degrees_gives_half_diameter(self) -> None:
        assert amplitude_m(45.0, HOLE_D) == pytest.approx(HOLE_D / 2)

    def test_amplitude_increases_with_dip(self) -> None:
        values = [amplitude_m(d, HOLE_D) for d in (0.0, 10.0, 30.0, 60.0, 80.0)]
        assert values == sorted(values)
        assert len(set(values)) == len(values)

    @given(dip=dips, diameter=diameters)
    def test_round_trip_dip_amplitude(self, dip: float, diameter: float) -> None:
        recovered = dip_from_amplitude_deg(amplitude_m(dip, diameter), diameter)
        assert recovered == pytest.approx(dip, abs=1e-7)

    @given(amplitude=st.floats(min_value=0.0, max_value=50.0), diameter=diameters)
    def test_dip_from_amplitude_stays_in_range(self, amplitude: float, diameter: float) -> None:
        assert 0.0 <= dip_from_amplitude_deg(amplitude, diameter) < MAX_DIP_DEG

    def test_negative_amplitude_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="amplitude"):
            dip_from_amplitude_deg(-0.1, HOLE_D)

    @pytest.mark.parametrize("bad_diameter", [0.0, -1.0])
    def test_non_positive_diameter_is_rejected(self, bad_diameter: float) -> None:
        with pytest.raises(ValueError, match="diameter"):
            amplitude_m(30.0, bad_diameter)

    @pytest.mark.parametrize("bad_dip", [-1.0, 90.0, 120.0])
    def test_out_of_range_dip_is_rejected(self, bad_dip: float) -> None:
        with pytest.raises(ValueError, match="dip"):
            amplitude_m(bad_dip, HOLE_D)


class TestSinusoid:
    def test_flat_plane_is_a_flat_line(self) -> None:
        plane = Plane(z0_m=100.0, dip_deg=0.0, azimuth_deg=0.0)
        phi = np.linspace(0.0, 360.0, 37)
        assert np.allclose(sinusoid_depth_m(plane, phi, HOLE_D), 100.0)

    def test_deepest_point_is_at_the_dip_azimuth(self) -> None:
        plane = Plane(z0_m=2410.5, dip_deg=62.0, azimuth_deg=118.0)
        phi = np.linspace(0.0, 360.0, 3601)
        z = sinusoid_depth_m(plane, phi, HOLE_D)
        assert phi[int(np.argmax(z))] == pytest.approx(118.0, abs=0.2)
        assert phi[int(np.argmin(z))] == pytest.approx(118.0 - 180.0 + 360.0, abs=0.2)

    def test_mean_depth_is_the_centre_depth(self) -> None:
        plane = Plane(z0_m=1500.0, dip_deg=40.0, azimuth_deg=200.0)
        phi = np.arange(0.0, 360.0, 0.1)
        mean_depth = float(np.mean(sinusoid_depth_m(plane, phi, HOLE_D)))
        assert mean_depth == pytest.approx(1500.0, abs=1e-6)

    def test_scalar_azimuth_returns_a_scalar_array(self) -> None:
        plane = Plane(z0_m=10.0, dip_deg=30.0, azimuth_deg=0.0)
        z = sinusoid_depth_m(plane, 0.0, HOLE_D)
        assert z.shape == ()
        assert float(z) == pytest.approx(10.0 + amplitude_m(30.0, HOLE_D))

    @given(plane=planes, diameter=diameters)
    @settings(max_examples=200)
    def test_peak_to_trough_is_twice_the_amplitude(self, plane: Plane, diameter: float) -> None:
        phi = np.linspace(0.0, 360.0, 721)
        z = sinusoid_depth_m(plane, phi, diameter)
        span = float(z.max() - z.min())
        assert span == pytest.approx(2 * amplitude_m(plane.dip_deg, diameter), rel=1e-3, abs=1e-9)

    @given(plane=planes, phi=st.floats(min_value=-1e4, max_value=1e4), turns=st.integers(-3, 3))
    def test_azimuth_is_periodic_in_360(self, plane: Plane, phi: float, turns: int) -> None:
        a = float(sinusoid_depth_m(plane, phi, HOLE_D))
        b = float(sinusoid_depth_m(plane, phi + 360.0 * turns, HOLE_D))
        assert a == pytest.approx(b, abs=1e-9)


class TestPlaneFromSinusoid:
    @given(plane=planes, diameter=diameters)
    @settings(max_examples=300)
    def test_round_trip_plane_to_sinusoid_to_plane(self, plane: Plane, diameter: float) -> None:
        amplitude = amplitude_m(plane.dip_deg, diameter)
        recovered = plane_from_sinusoid(plane.z0_m, amplitude, plane.azimuth_deg, diameter)
        assert recovered.z0_m == pytest.approx(plane.z0_m)
        assert recovered.dip_deg == pytest.approx(plane.dip_deg, abs=1e-7)
        # Azimuth is undefined for a flat plane, so only check it when there is dip.
        if plane.dip_deg > FLAT_DIP_TOL_DEG:
            assert orientation_error_deg(plane, recovered) == pytest.approx(0.0, abs=1e-6)

    def test_negative_amplitude_flips_the_azimuth_by_180(self) -> None:
        positive = plane_from_sinusoid(100.0, 0.05, 30.0, HOLE_D)
        negative = plane_from_sinusoid(100.0, -0.05, 210.0, HOLE_D)
        assert positive.azimuth_deg == pytest.approx(negative.azimuth_deg)
        assert positive.dip_deg == pytest.approx(negative.dip_deg)

    @given(phase=st.floats(min_value=-2000.0, max_value=2000.0))
    def test_phase_is_wrapped_into_range(self, phase: float) -> None:
        recovered = plane_from_sinusoid(0.0, 0.05, phase, HOLE_D)
        assert 0.0 <= recovered.azimuth_deg < FULL_TURN_DEG


class TestWrapAzimuth:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(0.0, 0.0), (360.0, 0.0), (-10.0, 350.0), (370.0, 10.0), (-360.0, 0.0), (720.5, 0.5)],
    )
    def test_known_values(self, value: float, expected: float) -> None:
        assert wrap_azimuth_deg(value) == pytest.approx(expected)

    @given(value=st.floats(min_value=-1e5, max_value=1e5))
    def test_always_in_half_open_range(self, value: float) -> None:
        assert 0.0 <= wrap_azimuth_deg(value) < FULL_TURN_DEG

    @given(value=st.floats(min_value=-1e5, max_value=1e5))
    def test_idempotent(self, value: float) -> None:
        once = wrap_azimuth_deg(value)
        assert wrap_azimuth_deg(once) == pytest.approx(once)


class TestPlaneNormal:
    @given(plane=planes)
    def test_normal_is_a_unit_vector(self, plane: Plane) -> None:
        assert float(np.linalg.norm(plane_normal(plane))) == pytest.approx(1.0)

    def test_flat_plane_normal_is_vertical(self) -> None:
        normal = plane_normal(Plane(z0_m=0.0, dip_deg=0.0, azimuth_deg=0.0))
        assert np.allclose(np.abs(normal), [0.0, 0.0, 1.0])

    def test_normal_tilts_towards_the_dip_azimuth(self) -> None:
        # North-dipping plane: the horizontal part of the pole points north (+x).
        north, east, _ = plane_normal(Plane(z0_m=0.0, dip_deg=45.0, azimuth_deg=0.0))
        assert north == pytest.approx(math.sin(math.radians(45.0)))
        assert east == pytest.approx(0.0)
        # East-dipping plane: the horizontal part points east (+y).
        north, east, _ = plane_normal(Plane(z0_m=0.0, dip_deg=45.0, azimuth_deg=90.0))
        assert north == pytest.approx(0.0, abs=1e-12)
        assert east == pytest.approx(math.sin(math.radians(45.0)))


class TestOrientationError:
    @given(plane=planes)
    def test_zero_against_itself(self, plane: Plane) -> None:
        assert orientation_error_deg(plane, plane) == pytest.approx(0.0, abs=1e-6)

    @given(a=planes, b=planes)
    @settings(max_examples=300)
    def test_symmetric_and_bounded(self, a: Plane, b: Plane) -> None:
        forward = orientation_error_deg(a, b)
        assert forward == pytest.approx(orientation_error_deg(b, a), abs=1e-9)
        assert 0.0 <= forward <= MAX_DIP_DEG

    @given(dip=st.floats(min_value=0.0, max_value=MAX_SYNTH_DIP_DEG), azimuth=azimuths)
    def test_equals_dip_difference_from_flat(self, dip: float, azimuth: float) -> None:
        flat = Plane(z0_m=0.0, dip_deg=0.0, azimuth_deg=0.0)
        tilted = Plane(z0_m=0.0, dip_deg=dip, azimuth_deg=azimuth)
        assert orientation_error_deg(flat, tilted) == pytest.approx(dip, abs=1e-6)

    @given(dip=st.floats(min_value=0.0, max_value=MAX_SYNTH_DIP_DEG), azimuth=azimuths, shift=dips)
    def test_equals_dip_difference_at_a_shared_azimuth(
        self, dip: float, azimuth: float, shift: float
    ) -> None:
        assume(dip + shift <= MAX_SYNTH_DIP_DEG)
        a = Plane(z0_m=0.0, dip_deg=dip, azimuth_deg=azimuth)
        b = Plane(z0_m=0.0, dip_deg=dip + shift, azimuth_deg=azimuth)
        assert orientation_error_deg(a, b) == pytest.approx(shift, abs=1e-6)

    def test_opposing_azimuths_add_their_dips(self) -> None:
        a = Plane(z0_m=0.0, dip_deg=30.0, azimuth_deg=0.0)
        b = Plane(z0_m=0.0, dip_deg=20.0, azimuth_deg=180.0)
        assert orientation_error_deg(a, b) == pytest.approx(50.0, abs=1e-6)

    def test_ignores_depth(self) -> None:
        a = Plane(z0_m=0.0, dip_deg=30.0, azimuth_deg=10.0)
        b = Plane(z0_m=3000.0, dip_deg=30.0, azimuth_deg=10.0)
        assert orientation_error_deg(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_azimuth_is_ignored_for_flat_planes(self) -> None:
        # The reason the headline metric is the normal angle, not separate dip
        # and azimuth errors (MVP.md section 3).
        a = Plane(z0_m=0.0, dip_deg=0.0, azimuth_deg=0.0)
        b = Plane(z0_m=0.0, dip_deg=0.0, azimuth_deg=270.0)
        assert orientation_error_deg(a, b) == pytest.approx(0.0, abs=1e-6)


class TestPlaneValidation:
    @pytest.mark.parametrize("bad_dip", [-0.1, 90.0, 91.0, float("nan")])
    def test_rejects_bad_dip(self, bad_dip: float) -> None:
        with pytest.raises(ValueError, match="dip"):
            Plane(z0_m=0.0, dip_deg=bad_dip, azimuth_deg=0.0)

    def test_rejects_non_finite_depth(self) -> None:
        with pytest.raises(ValueError, match="z0_m"):
            Plane(z0_m=float("inf"), dip_deg=10.0, azimuth_deg=0.0)

    def test_azimuth_is_normalised_on_construction(self) -> None:
        assert Plane(z0_m=0.0, dip_deg=10.0, azimuth_deg=370.0).azimuth_deg == pytest.approx(10.0)
        assert Plane(z0_m=0.0, dip_deg=10.0, azimuth_deg=-90.0).azimuth_deg == pytest.approx(270.0)

    def test_is_frozen(self) -> None:
        plane = Plane(z0_m=0.0, dip_deg=10.0, azimuth_deg=0.0)
        with pytest.raises(AttributeError):
            plane.dip_deg = 20.0  # type: ignore[misc]


class TestBoreholeFrame:
    """Apparent (borehole-frame) and true (geological) attitudes.

    A deviated hole shows a feature at an apparent attitude that is not its
    geological one. FORGE 16A reaches 69 degrees of deviation, so this is the
    difference between a sinusoid that sits on the feature and one that does
    not.
    """

    def test_the_frame_is_orthonormal(self) -> None:
        highside, across, axis = borehole_frame(30.0, 110.0)
        for vector in (highside, across, axis):
            assert float(np.linalg.norm(vector)) == pytest.approx(1.0)
        assert float(np.dot(highside, across)) == pytest.approx(0.0, abs=1e-12)
        assert float(np.dot(highside, axis)) == pytest.approx(0.0, abs=1e-12)
        assert float(np.dot(across, axis)) == pytest.approx(0.0, abs=1e-12)

    def test_highside_points_upward(self) -> None:
        highside, _, _ = borehole_frame(40.0, 250.0)
        assert highside[2] < 0.0, "down is positive, so highside has a negative z"

    def test_a_vertical_hole_has_axis_straight_down(self) -> None:
        _, _, axis = borehole_frame(0.0, 0.0)
        assert np.allclose(axis, [0.0, 0.0, 1.0])

    def test_a_vertical_hole_still_returns_a_usable_frame(self) -> None:
        # There is no highside in a vertical hole; the frame must not be NaN.
        highside, across, _ = borehole_frame(0.0, 123.0)
        assert np.isfinite(highside).all()
        assert np.isfinite(across).all()

    @pytest.mark.parametrize("bad", [-1.0, 181.0])
    def test_an_impossible_deviation_is_rejected(self, bad: float) -> None:
        with pytest.raises(ValueError, match="deviation"):
            borehole_frame(bad, 0.0)

    def test_in_a_vertical_hole_apparent_equals_true(self) -> None:
        for dip, azimuth in ((0.0, 0.0), (35.0, 120.0), (80.0, 350.0)):
            assert apparent_to_true(dip, azimuth, 0.0, 0.0) == pytest.approx((dip, azimuth))
            assert true_to_apparent(dip, azimuth, 0.0, 0.0) == pytest.approx((dip, azimuth))

    @given(
        dip=st.floats(min_value=0.0, max_value=MAX_SYNTH_DIP_DEG),
        azimuth=azimuths,
        deviation=st.floats(min_value=0.0, max_value=MAX_HOLE_DEVIATION_DEG),
        hole_azimuth=azimuths,
    )
    @settings(max_examples=200)
    def test_the_two_conversions_are_inverses(
        self, dip: float, azimuth: float, deviation: float, hole_azimuth: float
    ) -> None:
        apparent_dip, apparent_azimuth = true_to_apparent(dip, azimuth, deviation, hole_azimuth)
        back_dip, back_azimuth = apparent_to_true(
            apparent_dip, apparent_azimuth, deviation, hole_azimuth
        )
        # Compared as planes, not as a dip and an azimuth separately. Azimuth
        # is ill-conditioned for a near-flat plane and in a near-vertical hole,
        # so asserting on it directly would be testing floating point rather
        # than the conversion. This is the same reason the headline orientation
        # metric is the angle between normals (MVP.md section 3).
        original = Plane(z0_m=0.0, dip_deg=dip, azimuth_deg=azimuth)
        recovered = Plane(z0_m=0.0, dip_deg=back_dip, azimuth_deg=back_azimuth)
        assert orientation_error_deg(original, recovered) < ROUND_TRIP_TOL_DEG

    def test_it_reproduces_the_published_16b_conversion(self) -> None:
        """The row that proved the convention in docs/pick-conventions.md.

        Apparent 47.1969 deg at 157.1090 deg from highside, in a hole deviated
        30.0895 deg towards 110.9364, is published as true dip 75.5790 towards
        273.7982.
        """
        dip, azimuth = apparent_to_true(47.1969, 157.1090, 30.0895, 110.9364)
        assert dip == pytest.approx(75.5790, abs=1e-3)
        assert azimuth == pytest.approx(273.7982, abs=1e-3)

    def test_a_deviated_hole_really_does_change_the_attitude(self) -> None:
        # Guards against the conversion quietly becoming a no-op.
        straight = true_to_apparent(40.0, 90.0, 0.0, 0.0)
        deviated = true_to_apparent(40.0, 90.0, 60.0, 0.0)
        assert abs(deviated[0] - straight[0]) > MIN_DEVIATION_EFFECT_DEG
