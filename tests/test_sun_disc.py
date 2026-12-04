"""The sun impostor (world_builder.sky.sun): the disc as a sphere and its limb
darkening on the CPU, the same read back from the GPU (sun_surface.glsl),
and the cap's reach."""

import math
from dataclasses import replace

import numpy as np
import pytest
from magma_looks import SOLAR_SURFACE
from test_atmosphere_tables import _evaluate

from world_builder.atmosphere import Atmospheres
from world_builder.sky.sun import (
    CAP_MAX,
    SHADER_PATH,
    cap_radius,
    disc_along,
    limb_darkening,
)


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


def _rays(toward, angles):
    """Unit rays at *angles* (radians) from *toward*, in one plane."""
    toward = np.asarray(toward, dtype=np.float64)
    side = np.cross(toward, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    return np.cos(angles)[:, None] * toward + np.sin(angles)[:, None] * side


def test_the_disc_is_a_sphere_seen_from_the_camera():
    toward = np.array([0.6, 0.8, 0.0])
    D = 10.0  # ten radii away: asin(0.1)
    alpha = math.asin(0.1)
    angles = np.array([0.0, 0.5 * alpha, 0.999 * alpha, 1.01 * alpha, 0.2, 3.0])
    coverage, mu, h = disc_along(_rays(toward, angles), toward, D, 1e-5)
    np.testing.assert_allclose(coverage, [1, 1, 1, 0, 0, 0])
    # the impact parameter D sin(angle); mu = sqrt(1 - h^2)
    np.testing.assert_allclose(h, D * np.sin(angles), atol=1e-12)
    np.testing.assert_allclose(mu[:3], np.sqrt(1.0 - h[:3] ** 2))
    # inside it, all is sun
    coverage, mu, _ = disc_along(_rays(toward, angles), toward, 0.5, 1e-5)
    np.testing.assert_allclose(coverage, 1.0)


def test_the_edge_is_antialiased_over_a_pixel():
    toward = np.array([0.0, 1.0, 0.0])
    D, pixel = 100.0, 1e-3  # a pixel spans 0.1 radii at the sun
    edge = math.asin(1.0 / D)
    angles = edge + np.array([-0.2, 0.0, 0.2]) * pixel * 0.5
    coverage, _, _ = disc_along(_rays(toward, angles), toward, D, pixel)
    assert coverage[0] > coverage[1] > coverage[2]
    assert coverage[1] == pytest.approx(0.5, abs=0.02)


def test_the_limb_is_darker_and_redder_and_the_disc_as_bright():
    look = SOLAR_SURFACE
    mu = np.linspace(0.0, 1.0, 2001)
    light = (
        limb_darkening(mu, look.limb_darkening_linear, look.limb_darkening_quadratic)
        / look.limb_mean()
    )
    centre, limb = light[-1], light[0]
    assert (limb < centre).all()
    assert limb[0] / limb[2] > centre[0] / centre[2]  # redder at the limb
    # Over the disc's area (2 mu dmu), the light of a uniform disc
    mean = np.trapezoid(2.0 * mu[:, None] * light, mu, axis=0)
    np.testing.assert_allclose(mean, 1.0, rtol=1e-4)


def test_a_surface_that_gives_no_light_is_refused():
    with pytest.raises(ValueError, match="no light"):
        replace(SOLAR_SURFACE, limb_darkening_linear=(3.0, 3.0, 3.0))


def test_the_cap_is_the_disc_and_a_few_pixels():
    assert cap_radius(0.01, 1e-3) == pytest.approx(0.018)
    assert cap_radius(1e-5, 1e-3) == pytest.approx(1e-5 + 8e-3)
    assert cap_radius(3.0, 1e-3) == CAP_MAX  # near: half the sky and more


def test_the_shader_s_disc_and_limb_are_the_twins(window, tmp_path):
    toward = np.array([0.0, 0.6, 0.8])
    D, pixel = 20.0, 2e-3
    alpha = math.asin(1.0 / D)
    angles = np.linspace(0.0, 1.3 * alpha, 64)
    rays = _rays(toward, angles)
    u, v = (0.45, 0.62, 0.78), (0.15, 0.13, 0.08)
    prelude = f"""
#pragma include "{SHADER_PATH}/sun_surface.glsl"
const vec3 SUN_L = vec3({toward[0]}, {toward[1]}, {toward[2]});
"""
    inputs = np.concatenate([rays, np.zeros((len(rays), 1))], axis=1)
    disc = _evaluate(
        window,
        tmp_path,
        Atmospheres(),
        f"sunDiscAlong(normalize(q.xyz), SUN_L, {D}, {pixel})",
        inputs,
        prelude=prelude,
    )
    limb = _evaluate(
        window,
        tmp_path,
        Atmospheres(),
        f"limbDarkening(sunDiscAlong(normalize(q.xyz), SUN_L, {D}, {pixel}).y, "
        f"vec3{u}, vec3{v})",
        inputs,
        prelude=prelude,
    )
    coverage, mu, h = disc_along(rays, toward, D, pixel)
    np.testing.assert_allclose(disc[:, 0], coverage, atol=2e-3)
    np.testing.assert_allclose(disc[:, 2], h, atol=1e-4)
    inside = coverage > 0.99
    np.testing.assert_allclose(disc[inside, 1], mu[inside], atol=2e-3)
    np.testing.assert_allclose(
        limb[inside], limb_darkening(mu, u, v)[inside], atol=3e-3
    )
