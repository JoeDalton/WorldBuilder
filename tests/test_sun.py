"""The sun's geometry (``world_builder.sun``): the world's star, a sphere
with a position and a radius, and what every point sees of it."""

import math

import numpy as np
import pytest

from world_builder.shadows import SUN_ANGULAR_RADIUS
from world_builder.sun import SOLAR_RADIUS_M, StarGeometry
from world_builder.world import BodyLook, StarLook

R = SOLAR_RADIUS_M
D_REF = R / math.sin(SUN_ANGULAR_RADIUS)


def geometry(position=(D_REF, 0.0, 0.0), anchor=None, radius=R, **star) -> StarGeometry:
    star.setdefault("surface", None)  # its light alone
    star.setdefault("corona", None)
    star.setdefault("prominences", None)
    star.setdefault("chromosphere", None)
    return StarGeometry(position, radius, StarLook(**star), anchor=anchor)


# ── the looks ────────────────────────────────────────────────────────────────


def test_the_default_star_holds_its_colour_at_the_home_body():
    star = StarLook(surface=None, corona=None, prominences=None, chromosphere=None)
    assert star.reference_distance_m is None and star.brightness_curve_points == ()


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"reference_distance_m": -1.0}, "reference_distance_m"),
        ({"reference_distance_m": 0.0}, "reference_distance_m"),
        ({"brightness_curve_points": ((2.0, 1.0), (1.0, 1.0))}, "increasing"),
        ({"brightness_curve_points": ((1.0, 0.0),)}, "positive"),
        ({"brightness_curve_points": ((0.0, 1.0),)}, "positive"),
    ],
)
def test_a_star_is_checked(kwargs, message):
    with pytest.raises(ValueError, match=message):
        StarLook(
            surface=None, corona=None, prominences=None, chromosphere=None, **kwargs
        )


def test_a_star_states_its_surface_and_corona():
    with pytest.raises(TypeError, match="surface"):
        StarLook()  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="corona"):
        StarLook(surface=None)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="prominences"):
        StarLook(surface=None, corona=None)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="chromosphere"):
        StarLook(surface=None, corona=None, prominences=None)  # type: ignore[call-arg]


def test_a_star_is_a_body_without_terrain():
    sun = BodyLook(
        "sun",
        None,
        (D_REF, 0.0, 0.0),
        mass_kg=2e30,
        radius_m=R,
        star=StarLook(surface=None, corona=None, prominences=None, chromosphere=None),
    )
    assert sun.radius_m == R and sun.star is not None


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"radius_m": None}, "radius"),
        ({"radius_m": 0.0}, "radius"),
        ({"radius_m": R, "atmosphere": object()}, "atmosphere needs terrain"),
        ({"radius_m": R, "climate": object()}, "climate needs terrain"),
        ({"radius_m": R, "ocean": object()}, "ocean needs terrain"),
    ],
)
def test_a_body_without_terrain_is_checked(kwargs, message):
    with pytest.raises(ValueError, match=message):
        BodyLook("rock", None, mass_kg=1.0, **kwargs)


def test_a_body_with_terrain_takes_its_planet_s_radius():
    from world_builder.world_file import load_planet

    spec = load_planet("moon")
    assert BodyLook("p", spec, mass_kg=1.0).radius_m == spec.radius_m
    with pytest.raises(ValueError, match="radius"):
        BodyLook("p", spec, mass_kg=1.0, radius_m=spec.radius_m * 2)
    with pytest.raises(ValueError, match="a star has no terrain"):
        BodyLook(
            "p",
            spec,
            mass_kg=1.0,
            star=StarLook(
                surface=None, corona=None, prominences=None, chromosphere=None
            ),
        )


def test_a_geometry_is_checked():
    with pytest.raises(ValueError, match="radius"):
        geometry(radius=0.0, anchor=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="reference_distance_m"):
        geometry()


def test_one_point_gives_one_value():
    sun = geometry(position=(0.0, 0.0, D_REF), anchor=(0.0, 0.0, 0.0))
    np.testing.assert_allclose(sun.direction_at((0.0, 0.0, 7.0)), [0.0, 0.0, 1.0])
    assert np.shape(sun.angular_radius_at((5.0, 6.0, 7.0))) == ()
    assert np.shape(sun.colour_at((5.0, 6.0, 7.0))) == (3,)
    np.testing.assert_allclose(sun.position, (0.0, 0.0, D_REF))
    assert sun.radius == R


# ── what a point sees ───────────────────────────────────────────────────────


def test_the_direction_points_at_the_sun_centre():
    sun = geometry(anchor=(0.0, 0.0, 0.0))
    points = np.array([[0.0, 0.0, 0.0], [D_REF, D_REF, 0.0], [2 * D_REF, 0.0, 0.0]])
    expected = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]]
    np.testing.assert_allclose(sun.direction_at(points), expected, atol=1e-12)


def test_the_disc_shrinks_with_distance():
    sun = geometry(anchor=(0.0, 0.0, 0.0))
    d = np.array([D_REF, 10 * R, 3 * R, 1.2 * R])
    points = np.stack([D_REF - d, np.zeros(4), np.zeros(4)], axis=1)
    np.testing.assert_allclose(sun.angular_radius_at(points), np.arcsin(R / d))
    assert sun.angular_radius_at((0.0, 0.0, 0.0)) == pytest.approx(SUN_ANGULAR_RADIUS)


def test_inside_the_sun_the_disc_fills_half_the_sky():
    sun = geometry(anchor=(0.0, 0.0, 0.0))
    assert sun.angular_radius_at((D_REF - 0.5 * R, 0.0, 0.0)) == pytest.approx(
        math.pi / 2
    )
    # at the centre the direction is any unit vector, not a NaN
    assert np.isfinite(sun.direction_at((D_REF, 0.0, 0.0))).all()


def test_the_light_falls_as_the_inverse_square_of_distance():
    sun = geometry(anchor=(0.0, 0.0, 0.0), colour=(2.0, 1.0, 0.5))
    assert sun.reference_distance_m == pytest.approx(D_REF)
    assert sun.gain_at((0.0, 0.0, 0.0)) == pytest.approx(1.0)
    half = (D_REF / 2, 0.0, 0.0)
    assert sun.gain_at(half) == pytest.approx(4.0)
    np.testing.assert_allclose(sun.colour_at(half), [8.0, 4.0, 2.0])
    assert sun.gain_at((-D_REF, 0.0, 0.0)) == pytest.approx(0.25)


def test_the_reference_distance_is_given_or_the_anchor_s():
    given = geometry(reference_distance_m=3 * R)
    assert given.reference_distance_m == 3 * R
    assert given.gain_at((D_REF - 3 * R, 0.0, 0.0)) == pytest.approx(1.0)
    anchored = geometry(anchor=(D_REF - 5 * R, 0.0, 0.0))
    assert anchored.reference_distance_m == pytest.approx(5 * R)
    with pytest.raises(ValueError, match="reference_distance_m"):
        geometry()


def test_the_artist_curve_is_log_log_and_clamped():
    points = ((2.0, 0.5), (8.0, 2.0))  # (distance in sun radii, factor)
    sun = geometry(brightness_curve_points=points, reference_distance_m=4 * R)

    def artist(d_radii: float) -> float:
        at = (D_REF - d_radii * R, 0.0, 0.0)
        return float(sun.gain_at(at)) / (4.0 / d_radii) ** 2

    assert artist(2.0) == pytest.approx(0.5)
    assert artist(8.0) == pytest.approx(2.0)
    assert artist(4.0) == pytest.approx(1.0)  # half way in log: sqrt(0.5 * 2)
    assert artist(1.1) == pytest.approx(0.5)  # clamped at both ends
    assert artist(100.0) == pytest.approx(2.0)


def test_the_gain_table_holds_the_artist_curve():
    points = ((2.0, 0.5), (8.0, 2.0), (50.0, 1.5))
    sun = geometry(brightness_curve_points=points, reference_distance_m=4 * R)
    lut = sun.gain_lut(64)
    assert lut.values.shape == (64,) and lut.values.dtype == np.float32
    assert (lut.log_lo, lut.log_hi) == pytest.approx((math.log(2.0), math.log(50.0)))
    # texel i at log distance lo + i / 63 * (hi - lo), the shader multiplies
    # by (d_ref / d)^2
    for i in (0, 21, 63):
        d_radii = math.exp(lut.log_lo + i / 63 * (lut.log_hi - lut.log_lo))
        at = (D_REF - d_radii * R, 0.0, 0.0)
        expected = float(sun.gain_at(at)) * (d_radii / 4.0) ** 2
        assert lut.values[i] == pytest.approx(expected, rel=1e-6)


def test_no_artist_curve_is_a_table_of_ones():
    lut = geometry(reference_distance_m=R * 4).gain_lut()
    np.testing.assert_array_equal(lut.values, 1.0)
    assert lut.log_hi > lut.log_lo


# ── the parts that take it ──────────────────────────────────────────────────


def test_the_shadows_give_the_shaders_the_sun_from_the_camera():
    from world_builder.shadows import Shadows

    shadows = Shadows()
    shadows.set_sun((0.0, 0.0, 1.0))
    shadows.update(np.zeros(3))
    # without a world: a direction
    assert tuple(shadows._sun_input[0]) == (0.0, 0.0, 1.0, 0.0)
    sun = geometry(anchor=(0.0, 0.0, 0.0))
    shadows.set_star_geometry(sun)
    camera = np.array([D_REF - 10 * R, 0.0, 0.0])
    shadows.update(camera)
    np.testing.assert_allclose(tuple(shadows._sun_input[0]), (10 * R, 0, 0, 1), 1e-6)
    assert shadows.sun_angular_radius == pytest.approx(math.asin(0.1))
    points = np.array([[0.0, 0.0, 0.0], [D_REF - 2 * R, 0.0, 0.0]])
    np.testing.assert_allclose(
        shadows.sun_angular_radius_at(points), sun.angular_radius_at(points)
    )
    shadows.set_star_geometry(None)  # back to a direction
    assert shadows._sun_input[0][3] == 0.0


def test_a_near_sun_widens_an_eclipse_s_penumbra():
    """The same moon, the same separation: seen 3 sun radii from a near sun
    the disc is wider, so the moon covers less of it."""
    from world_builder.shadows import Shadows

    def coverage(sun_position):
        shadows = Shadows()
        shadows.add(1e6, (0.0, 0.0, 1e8))  # a moon 100,000 km up
        shadows.set_star_geometry(geometry(sun_position, anchor=(0.0, 0.0, 0.0)))
        sun = np.asarray(sun_position) / np.linalg.norm(sun_position)
        return 1.0 - float(shadows.eclipse(np.zeros((1, 3)), sun)[0])

    far, near = coverage((0.0, 0.0, D_REF)), coverage((0.0, 0.0, 3 * R))
    # a 0.57 degree moon on a 0.55 degree sun: total; on a 19.5 degree one,
    # its area's share
    assert far == pytest.approx(1.0)
    assert near == pytest.approx((0.01 / math.asin(1 / 3)) ** 2, rel=0.01)


def test_the_air_scatters_the_sun_by_its_gain():
    from world_builder.atmosphere import AtmosphereParams, Atmospheres

    air = Atmospheres()
    index = air.add(6e5, AtmosphereParams())
    air.update(np.array([0.0, 0.0, 7e5]))
    assert air._arrays["uAtmoMie"][index][2] == pytest.approx(22.0)
    air.set_sun_gain(index, 4.0)
    air.update(np.array([0.0, 0.0, 7e5]))
    assert air._arrays["uAtmoMie"][index][2] == pytest.approx(88.0)


def test_a_near_sun_s_shadow_cone_is_the_true_one():
    """The bodies whose shadow can reach another, for a sun with a position:
    the caster's penumbra cone lit by a sphere (apex between them,
    R d / (R_sun + R) from it, half-angle asin((R_sun + R) / d)) is wider
    than the one of a point sun of the same angular size, which missed a
    body near its edge."""
    from world_builder.shadows import Shadows

    shadows = Shadows()
    caster = shadows.add(7e7, (0.0, 0.0, 0.0))
    edge = shadows.add(1e6, (4.5e8, 0.0, -1e9), reach=1e6)
    outside = shadows.add(1e6, (6e8, 0.0, -1e9), reach=1e6)
    shadows.set_star_geometry(geometry((0.0, 0.0, 3 * R), reference_distance_m=3 * R))
    assert shadows.casters(edge) == [caster]
    assert shadows.casters(outside) == []
