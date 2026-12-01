"""A surface lit by the sun as a sphere (shaders/sun_light.glsl): the CPU
twins (world_builder.sun) against a brute-force integration over the disc,
and the shader read back from the GPU against them."""

import math

import numpy as np
import pytest
from test_atmosphere_tables import _evaluate

from world_builder.atmosphere import Atmospheres
from world_builder.sun import representative_point, sphere_light_cosine, widened_a

SHADERS = __import__("pathlib").Path(__file__).parents[1] / "src/world_builder/shaders"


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


def _brute(theta: float, sigma: float, samples: int = 400_000) -> float:
    """The sphere's light on a surface (its normal theta from the disc's
    centre), its disc sigma wide, over pi sin^2 sigma: sampled over the
    disc's solid angle."""
    rng = np.random.default_rng(3)
    cos_t = rng.uniform(math.cos(sigma), 1.0, samples)
    phi = rng.uniform(0.0, 2.0 * math.pi, samples)
    sin_t = np.sqrt(1.0 - cos_t**2)
    # directions round the disc's centre (z), the normal tilted by theta in x
    w = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)
    n = np.array([math.sin(theta), 0.0, math.cos(theta)])
    solid = 2.0 * math.pi * (1.0 - math.cos(sigma))
    return float(
        solid * np.mean(np.maximum(w @ n, 0.0)) / (math.pi * math.sin(sigma) ** 2)
    )


@pytest.mark.parametrize("sigma", [math.radians(0.55), 0.2, math.asin(1 / 3), 1.2])
def test_the_sphere_light_is_its_integral_over_the_disc(sigma):
    for theta in np.linspace(0.0, math.pi / 2 + sigma * 0.99, 9):
        got = float(sphere_light_cosine(math.cos(theta), math.sin(sigma)))
        assert got == pytest.approx(_brute(theta, sigma), abs=3e-3)


def test_a_small_sun_is_a_point_until_it_sets():
    s = math.sin(math.radians(0.55))
    c = np.linspace(-1.0, 1.0, 2001)
    up = np.abs(c) > s
    np.testing.assert_array_equal(sphere_light_cosine(c, s)[up], np.maximum(c, 0)[up])
    # setting: a soft edge from -s to s, half at the horizon
    # (half the disc up: the integral of its height over it, 2 s / 3 pi)
    assert float(sphere_light_cosine(0.0, s)) == pytest.approx(
        2 * s / (3 * math.pi), rel=0.02
    )
    assert float(sphere_light_cosine(-s * 1.0001, s)) == 0.0


def test_the_representative_point_is_on_the_disc_nearest_the_ray():
    L = np.array([0.0, 0.0, 1.0])
    s = math.sin(0.1)
    # a ray inside the disc: itself
    r = np.array([0.05, 0.0, 1.0]) / math.hypot(0.05, 1.0)
    np.testing.assert_allclose(representative_point(r, L, s), r, atol=1e-12)
    # outside it: at its edge (the sphere a unit away, sin 0.1 wide), toward
    # the ray
    r = np.array([1.0, 0.0, 1.0]) / math.sqrt(2.0)
    p = representative_point(r, L, s)
    assert p[1] == 0.0 and p[0] > 0.0
    # on the sphere's surface nearest the ray (Karis): within the disc
    expected = np.array([0.0, 0.0, 1.0]) + s * np.array([1.0, 0.0, -1.0]) / math.sqrt(2)
    np.testing.assert_allclose(p, expected / np.linalg.norm(expected), atol=1e-12)
    assert 0.0 < math.atan2(p[0], p[2]) <= 0.1
    assert float(widened_a(0.2, s)) == pytest.approx(0.2 + 0.5 * s)


def test_the_shader_s_sphere_light_is_the_twin(window, tmp_path):
    prelude = f'#pragma include "{SHADERS}/sun_light.glsl"\n'
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(128):
        rows.append((rng.uniform(-1, 1), rng.choice([0.0096, 0.1, 0.33, 0.9]), 0, 0))
    rows = np.array(rows)
    got = _evaluate(
        window,
        tmp_path,
        Atmospheres(),
        "vec3(sphereLightCosine(q.x, q.y), sunWidenedA(q.x * 0.5 + 0.5, q.y), 0.0)",
        rows,
        prelude,
    )
    want = [float(sphere_light_cosine(c, s)) for c, s, _, _ in rows]
    np.testing.assert_allclose(got[:, 0], want, atol=2e-4)
    want = [float(widened_a(c * 0.5 + 0.5, s)) for c, s, _, _ in rows]
    np.testing.assert_allclose(got[:, 1], want, atol=1e-6)
    # the representative point, rays round a disc 0.2 wide toward z
    r = rng.normal(size=(128, 3))
    r[:, 2] = np.abs(r[:, 2]) + 1.0
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    got = _evaluate(
        window,
        tmp_path,
        Atmospheres(),
        "sunRepresentativeL(normalize(q.xyz), vec3(0.0, 0.0, 1.0), sin(0.2))",
        np.concatenate([r, np.zeros((128, 1))], axis=1),
        prelude,
    )
    np.testing.assert_allclose(
        got, representative_point(r, [0.0, 0.0, 1.0], math.sin(0.2)), atol=2e-6
    )


def test_the_air_lets_through_the_disc_s_share_over_the_horizon():
    """Atmospheres.transmittance_to_sun (atmoSunlight's twin) with a disc:
    unchanged with the sun well up; with its centre on the geometric
    horizon, half of it, seen along that half's middle; none once set."""
    from world_builder.atmosphere import AtmosphereParams

    air = Atmospheres()
    R = 600e3
    air.add(R, AtmosphereParams())
    point = np.array([[0.0, 0.0, R + 2000.0]])
    dip = math.acos(R / (R + 2000.0))
    a = 0.05

    def toward(elevation):  # above the horizontal, in the x-z plane
        return np.array([math.cos(elevation), 0.0, math.sin(elevation)])

    high = toward(0.3)
    np.testing.assert_array_equal(
        air.transmittance_to_sun(0, point, high, a),
        air.transmittance_to_sun(0, point, high),
    )
    on = air.transmittance_to_sun(0, point, toward(-dip), a)
    middle = air.transmittance_to_sun(0, point, toward(-dip + 0.5 * a))
    np.testing.assert_allclose(on, 0.5 * middle, rtol=1e-9)
    assert (air.transmittance_to_sun(0, point, toward(-dip - 1.01 * a), a) == 0).all()


# ── eclipses of a big sun ────────────────────────────────────────────────────


def _monte_carlo_coverage(a, b, s, samples=2_000_000):
    """The share of a cap of radius a covered by one of radius b, s apart,
    sampled uniformly over the first cap."""
    rng = np.random.default_rng(11)
    cos_t = rng.uniform(math.cos(a), 1.0, samples)
    phi = rng.uniform(0.0, 2 * math.pi, samples)
    sin_t = np.sqrt(1 - cos_t**2)
    w = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)
    centre = np.array([math.sin(s), 0.0, math.cos(s)])
    return float(np.mean(w @ centre >= math.cos(b)))


@pytest.mark.parametrize(
    "a,b,s", [(0.34, 0.1, 0.3), (0.34, 0.5, 0.4), (1.0, 0.3, 0.9), (0.6, 0.6, 0.5)]
)
def test_the_caps_overlap_is_exact(a, b, s):
    from world_builder.shadows import cap_coverage

    assert float(cap_coverage(a, b, s)) == pytest.approx(
        _monte_carlo_coverage(a, b, s), abs=2e-3
    )


def test_a_small_sun_s_eclipse_is_as_before():
    """At 0.55 degrees the caps' exact overlap is the flat discs' to 1e-4."""
    from world_builder.shadows import SUN_ANGULAR_RADIUS, cap_coverage, disc_coverage

    a = SUN_ANGULAR_RADIUS
    for b in (0.5 * a, a, 1.05 * a, 3 * a):
        s = np.linspace(0.0, a + b, 200)
        np.testing.assert_allclose(
            cap_coverage(a, b, s), disc_coverage(a, b, s), atol=1e-4
        )


def test_the_shader_s_cap_coverage_is_the_twin(window, tmp_path):
    from world_builder.shadows import disc_coverage

    # (the harness includes atmosphere.glsl, which has shadows.glsl)
    rng = np.random.default_rng(2)
    a = rng.uniform(0.005, 1.2, 128)
    b = rng.uniform(0.005, 1.2, 128)
    s = rng.uniform(0.0, 1.0, 128) * (a + b) * 1.1
    rows = np.stack([a, b, s, np.zeros(128)], axis=1)
    got = _evaluate(
        window, tmp_path, Atmospheres(), "vec3(discCoverage(q.x, q.y, q.z))", rows
    )
    np.testing.assert_allclose(got[:, 0], disc_coverage(a, b, s), atol=2e-3)
