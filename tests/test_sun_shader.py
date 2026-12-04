"""sun.glsl read back from the GPU against its CPU twin (world_builder.sun),
with the inputs Shadows binds: a sun at infinity, and a sphere seen from
near and far (direction, angular radius, the gain's inverse square and the
artist's curve)."""

import math

import numpy as np
import pytest
from test_atmosphere_tables import _evaluate

from world_builder.atmosphere import Atmospheres
from world_builder.shadows import Shadows
from world_builder.sun import SOLAR_RADIUS_M, StarGeometry
from world_builder.world import StarLook

R = SOLAR_RADIUS_M
D_REF = 1.5e11


@pytest.fixture(scope="module")
def window(showbase):
    """The session's ShowBase with an offscreen window; skipped where none
    can be opened."""
    if showbase.win is None:
        try:
            showbase.openMainWindow(type="offscreen", size=(64, 64))
        except Exception as error:  # no GL context here
            pytest.skip(f"no offscreen window: {error}")
    if showbase.win is None:
        pytest.skip("no offscreen window")
    return showbase


def _sun_at(window, tmp_path, shadows, rel):
    """sunAt(rel) for each row of *rel* (from the camera): (L, angular
    radius, gain) as (n, 5)."""
    inputs = np.concatenate([rel, np.zeros((len(rel), 1))], axis=1)
    air = Atmospheres()
    direction = _evaluate(
        window, tmp_path, air, "sunAt(q.xyz).L", inputs, bind=shadows.bind
    )
    size = _evaluate(
        window,
        tmp_path,
        air,
        "vec3(sunAt(q.xyz).angularRadius, sunAt(q.xyz).gain, 0.0)",
        inputs,
        bind=shadows.bind,
    )
    return np.concatenate([direction, size[:, :2]], axis=1)


def test_the_shader_sees_the_sun_at_infinity_as_one_direction(window, tmp_path):
    shadows = Shadows(0.01)
    shadows.set_sun((0.0, 0.6, 0.8))
    shadows.update(np.zeros(3))
    rel = np.array([[0.0, 0.0, 0.0], [1e7, -2e6, 3e5], [-5e8, 0.0, 1e3]])
    got = _sun_at(window, tmp_path, shadows, rel)
    np.testing.assert_allclose(got[:, :3], [[0.0, 0.6, 0.8]] * 3, atol=1e-6)
    np.testing.assert_allclose(got[:, 3], 0.01, rtol=1e-6)
    np.testing.assert_allclose(got[:, 4], 1.0)


@pytest.mark.parametrize(
    "brightness_curve_points", [(), ((2.0, 0.5), (20.0, 2.0), (300.0, 1.2))]
)
def test_the_shader_sees_a_sphere_as_its_twin(
    window, tmp_path, brightness_curve_points
):
    centre = (D_REF, 3e9, -2e9)
    star = StarLook(
        reference_distance_m=D_REF,
        brightness_curve_points=brightness_curve_points,
        surface=None,
        corona=None,
        prominences=None,
        chromosphere=None,
    )
    sun = StarGeometry(centre, R, star)
    shadows = Shadows()
    shadows.set_star_geometry(sun)
    camera = np.array([2e8, -1e7, 5e6])
    shadows.update(camera)
    # From far (the reference distance) to 1.1 sun radii, on all sides
    rng = np.random.default_rng(4)
    directions = rng.normal(size=(64, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = R * np.exp(rng.uniform(math.log(1.1), math.log(D_REF / R), 64))
    points = np.asarray(centre) + directions * radii[:, None]
    got = _sun_at(window, tmp_path, shadows, points - camera)
    # float32 positions from the camera: an error of eps |rel| over d
    rel = np.linalg.norm(points - camera, axis=1)
    d = sun.distance_at(points)
    tolerance = 4.0 * np.finfo(np.float32).eps * rel / d + 1e-6
    error = np.linalg.norm(got[:, :3] - sun.direction_at(points), axis=1)
    assert (error < tolerance).all()
    angular = sun.angular_radius_at(points)
    assert (np.abs(got[:, 3] - angular) < tolerance + 1e-4 * angular).all()
    # The artist's curve linearly filtered between texels (64 over its span)
    np.testing.assert_allclose(got[:, 4], sun.gain_at(points), rtol=2e-3)
