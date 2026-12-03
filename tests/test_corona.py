"""The star's corona (world_builder.sky.corona, sky/shaders/corona.glsl,
shaders/envelope.glsl): its look, its line-of-sight integral against a
numerical one, the dipole field's structure, and the shader read back
against its NumPy twins in both fields."""

import math
from dataclasses import replace

import numpy as np
import pytest
from test_atmosphere_tables import _evaluate

from world_builder.atmosphere import Atmospheres
from world_builder.config import from_config, to_config
from world_builder.sky import corona as twin
from world_builder.sky.corona import CoronaField, CoronaLook
from world_builder.sky.sun import SHADER_PATH

PRELUDE = f'#pragma include "{SHADER_PATH}/corona.glsl"\n'
PLAIN = CoronaLook(
    magnetic_field_shape=CoronaField.RAYS, ray_contrast=0.0, reach_radii=1e9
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


def _sphere(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


# ── the look ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"falloff_exponent": 2.0}, "falloff_exponent"),
        ({"reach_radii": 1.0}, "reach_radii"),
        ({"cusp_radii": 0.9}, "cusp_radii"),
        ({"streamer_sheet_half_width": 0.0}, "streamer_sheet_half_width"),
        ({"gain_light": -1.0}, "gain_light"),
        ({"helmet_brightening": -1.0}, "helmet_brightening"),
        ({"colour": (1.0, -0.1, 1.0)}, "colour"),
        ({"magnetic_field_shape": "dipole"}, "magnetic_field_shape"),
    ],
)
def test_a_bad_corona_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CoronaLook(**kwargs)


def test_a_corona_is_read_from_a_file_with_its_field():
    look = CoronaLook(
        magnetic_field_shape=CoronaField.RAYS, colour=(1.0, 0.9, 0.8), tilt_deg=20.0
    )
    data = to_config(look)
    assert data["magnetic_field_shape"] == "rays"
    assert from_config(CoronaLook, data) == look


# ── the integral ─────────────────────────────────────────────────────────────


def test_the_corona_is_its_line_of_sight_integral():
    """Without structure, from afar: h^(1-k); from near, the numerical
    integral of r^-k along the ray, over its value at the limb from afar."""
    for h in (1.2, 2.0, 4.0):
        far = twin.corona(
            np.array([h, -1e6, 0.0]), np.array([0.0, 1.0, 0.0]), h, 1e6, PLAIN, 64
        )
        assert far == pytest.approx(h ** (1 - PLAIN.falloff_exponent), rel=1e-3)
    # From 3 radii out, looking past the sun at impact 1.5: half the ray
    o = np.array([0.0, -3.0, 0.0])
    d = np.array([0.5, math.sqrt(3.0) / 2.0, 0.0])
    tc = float(-(o @ d))
    h = float(np.linalg.norm(o + d * tc))
    s = np.linspace(0.0, 2000.0, 2_000_001)
    r = np.linalg.norm(o[None] + d[None] * s[:, None], axis=1)
    reference = np.trapezoid(r**-PLAIN.falloff_exponent, s) / twin.corona_beta(
        PLAIN.falloff_exponent
    )
    assert twin.corona(o, d, h, tc, PLAIN, 16) == pytest.approx(reference, rel=2e-3)


def test_the_integral_stops_where_the_envelope_ends():
    """Inside a reach of 3 radii, the ray's light is the integral up to the
    sphere of radius 3 (the envelope's edge), not to infinity."""
    look = replace(PLAIN, reach_radii=3.0)
    o = np.array([0.0, -2.0, 0.0])
    d = np.array([1.2 / 2.0, math.sqrt(1.0 - 0.36), 0.0])
    tc = float(-(o @ d))
    h = float(np.linalg.norm(o + d * tc))
    exit_ = tc + math.sqrt(9.0 - h * h)
    s = np.linspace(0.0, exit_, 2_000_001)
    r = np.linalg.norm(o[None] + d[None] * s[:, None], axis=1)
    reference = np.trapezoid(r**-look.falloff_exponent, s) / twin.corona_beta(
        look.falloff_exponent
    )
    fade = 1.0 - float(twin._smoothstep(0.7 * 3.0, 3.0, h))
    got = twin.corona(o, d, h, tc, look, 32)
    assert got == pytest.approx(reference * fade, rel=2e-3)


def test_looking_away_from_the_sun_shows_no_edge_at_its_radius():
    """A ray leaving the sun (its closest approach behind the camera) passes
    its axis within a radius of its centre: the corona is in front of it all
    the same, so nothing changes at h = 1 (it drew a circle round the
    direction away from the sun)."""
    o = np.array([0.0, -3.5, 0.0])  # 3.5 radii out, looking away
    for look in (replace(PLAIN, reach_radii=6.0), CoronaLook()):
        values = []
        for h in (0.98, 0.999, 1.001, 1.02):
            d = np.array([h / 3.5, -math.sqrt(1 - (h / 3.5) ** 2), 0.0])
            tc = float(-(o @ d))
            assert tc < 0.0
            values.append(twin.corona(o, d, h, tc, look, 12))
        assert min(values) > 0.0
        np.testing.assert_allclose(values, values[0], rtol=0.05)


# ── the dipole ───────────────────────────────────────────────────────────────

#: The dipole straight along the pole, unwarped, no plumes: its shape alone
STRAIGHT = CoronaLook(tilt_deg=0.0, streamer_sheet_fold=0.0, polar_plume_contrast=0.0)


def test_the_dipole_s_helmets_sheet_and_holes():
    """Under the cusp, the equator's closed loops are bright and the poles'
    open field dim; past it, only the sheet round the equator stays bright."""
    look = STRAIGHT
    f = twin.dipole_field
    near_equator = f(np.array([1.5, 0.0, 0.0]), look)
    near_pole = f(np.array([0.0, 0.0, 1.5]), look)
    assert near_equator == pytest.approx(1.0 + look.helmet_brightening)
    assert near_pole == pytest.approx(look.polar_hole_light)
    # the helmet's edge: the field line through (r, latitude) tops out at
    # r / cos^2(latitude); one closing well under the cusp is bright, one
    # opening well past it dim
    inside = 1.1 * np.array([math.cos(0.4), 0.0, math.sin(0.4)])  # top 1.30
    outside = 2.2 * np.array([math.cos(0.7), 0.0, math.sin(0.7)])  # top 3.76
    assert f(inside, look) == pytest.approx(1.0 + look.helmet_brightening)
    assert f(outside, look) < 0.5 * (1.0 + look.helmet_brightening)
    # past the cusp: the sheet at the equator, the holes off it
    assert f(np.array([4.0, 0.0, 0.0]), look) == pytest.approx(
        1.0 + look.helmet_brightening
    )
    off = 4.0 * np.array([math.cos(0.4), 0.0, math.sin(0.4)])
    assert f(off, look) == pytest.approx(look.polar_hole_light, rel=0.05)


def test_the_dipole_tilts_warps_and_has_plumes():
    look = CoronaLook(tilt_deg=30.0, streamer_sheet_fold=0.0, polar_plume_contrast=0.0)
    tilted_pole = np.array(
        [math.sin(math.radians(30.0)), 0.0, math.cos(math.radians(30))]
    )
    assert twin.dipole_field(1.5 * tilted_pole, look) == pytest.approx(
        look.polar_hole_light
    )
    # warped: the sheet's latitude moves round the star
    warped = CoronaLook(tilt_deg=0.0, polar_plume_contrast=0.0, streamer_sheet_fold=0.2)
    ring = 4.0 * np.stack(
        [
            np.cos(np.linspace(0, 2 * math.pi, 64)),
            np.sin(np.linspace(0, 2 * math.pi, 64)),
            np.zeros(64),
        ],
        axis=1,
    )
    assert np.ptp(twin.dipole_field(ring, warped)) > 0.5
    # plumes: the holes' light varies over the polar cap
    cap = _sphere(4000, 3)
    cap = 1.5 * cap[cap[:, 2] > 0.9]
    plumed = twin.dipole_field(
        cap, CoronaLook(tilt_deg=0.0, streamer_sheet_fold=0.0, polar_plume_contrast=0.6)
    )
    assert plumed.std() > 0.05 and plumed.min() >= 0.0


def test_the_fields_differ_and_rays_is_the_old_corona():
    """The switch changes the look; rays is the streamer noise of the ray's
    nearest point, as the corona was."""
    o = np.array([0.0, -10.0, 0.0])
    d = np.array([0.15, math.sqrt(1 - 0.0225), 0.0])
    tc = float(-(o @ d))
    h = float(np.linalg.norm(o + d * tc))
    rays = CoronaLook(magnetic_field_shape=CoronaField.RAYS)
    dipole = CoronaLook()
    plain = replace(rays, ray_contrast=0.0)
    a = twin.corona(o, d, h, tc, rays, 12)
    b = twin.corona(o, d, h, tc, dipole, 12)
    c = twin.corona(o, d, h, tc, plain, 12)
    assert a != pytest.approx(b, rel=0.05)
    assert a != pytest.approx(c, rel=1e-3) and c > 0.0


# ── the shader ───────────────────────────────────────────────────────────────


def _rays(count, seed, top=6.0):
    """Rays from 2 to 40 radii out, past the sun at impacts 1 to *top*."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        distance = rng.uniform(2.0, 40.0)
        o = _sphere(1, int(rng.integers(1 << 30)))[0] * distance
        h = rng.uniform(1.0, min(top, distance * 0.99))
        side = np.cross(o, rng.normal(size=3))
        side /= np.linalg.norm(side)
        angle = math.asin(h / distance)
        d = -o / distance * math.cos(angle) + side * math.sin(angle)
        rows.append((o, d, float(h), float(-(o @ d))))
    return rows


def _vec(values):
    return "vec4(" + ", ".join(repr(float(v)) for v in values) + ")"


@pytest.mark.parametrize("field", list(CoronaField))
def test_the_shader_s_corona_is_the_twin(window, tmp_path, field):
    look = CoronaLook(magnetic_field_shape=field)
    inputs = twin.shader_inputs(look)
    got = []
    rays = _rays(32, 6)
    for o, d, h, tc in rays:
        prelude = (
            PRELUDE
            + f"""
const vec3 O = vec3({float(o[0])!r}, {float(o[1])!r}, {float(o[2])!r});
const vec3 D = vec3({float(d[0])!r}, {float(d[1])!r}, {float(d[2])!r});
"""
        )
        expression = (
            f"vec3(sunCorona(O, D, {h!r}, {tc!r}, {_vec(inputs['uCorona'])}, "
            f"{_vec(inputs['uCoronaDipole'])}, {_vec(inputs['uCoronaShape'])}, "
            f"{inputs['uCoronaField']}, 12, {look.seed}u), 0.0, 0.0)"
        )
        result = _evaluate(
            window, tmp_path, Atmospheres(), expression, np.zeros((1, 4)), prelude
        )
        got.append(result[0, 0])
    want = [twin.corona(o, d, h, tc, look, 12) for o, d, h, tc in rays]
    np.testing.assert_allclose(got, want, rtol=3e-3, atol=1e-6)
    assert max(want) > 0.0
