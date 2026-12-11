"""The clouds swirling round tropical cyclones' eyes (clouds.motion's swirls,
cloud_swirl.glsl): the weather's own winds as angular speeds, the turn about
the eye on the CPU and the GPU, the two phases' weights and blend."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from world_builder.climate import weather_spec
from world_builder.clouds.motion import (
    LOW_WIND_HEIGHT,
    STILL,
    SWIRL_FADE,
    SWIRL_PERIOD_S,
    motion_at,
    stale,
    swirl_phases,
    weather_swirls,
)
from world_builder.clouds.noise import (
    SWIRL_SAMPLES,
    DensityField,
    field_coords,
    hp_blend,
    swirl_points,
)
from world_builder.clouds.synoptic.fields import POLE_EAST, wind
from world_builder.clouds.synoptic.presets import Preset, WeatherPin
from world_builder.clouds.synoptic.state import synoptic_state
from world_builder.utils.chart import TangentFrame, dirs_from_latlon
from world_builder.utils.maths import east_north_many
from world_builder.world_file import WORLDS_PATH, parse_world

STORM = (15.0, 51.0)


@pytest.fixture(scope="module")
def stormy():
    world = parse_world(WORLDS_PATH / "solar_system.yaml")
    look = next(b for b in world.bodies if b.name == "planet")
    spec = weather_spec(look.climate, look.spec)
    return replace(spec, pins=(WeatherPin(*STORM, Preset.HURRICANE),))


@pytest.fixture(scope="module")
def swirl(stormy):
    swirls = weather_swirls(stormy)
    near = [
        s
        for s in swirls
        if np.dot(s.eye, dirs_from_latlon(*STORM)[0]) > math.cos(math.radians(1.0))
    ]
    assert len(near) == 1
    return near[0]


def _ring(eye, angle, n=64):
    frame = TangentFrame(np.asarray(eye), *_eye_axes(eye))
    az = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    d = math.cos(angle) * frame.up + math.sin(angle) * (
        np.cos(az)[:, None] * frame.east + np.sin(az)[:, None] * frame.north
    )
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _eye_axes(eye):
    east = np.cross([0.0, 0.0, 1.0], eye)
    east /= np.linalg.norm(east)
    return east, np.cross(eye, east)


def _grid():
    return np.linspace(0.0, 1.0, SWIRL_SAMPLES) ** 2


def test_the_low_swirl_is_the_storms_gradient_wind(stormy, swirl):
    """omega(r) R sin(r) is the cyclone's gradient wind on the ring (the
    weather's own near its core: synoptic.fields.wind), cyclonic in the
    north."""
    state = synoptic_state(stormy)
    radius = stormy.planet.radius_m + LOW_WIND_HEIGHT
    eye = np.asarray(swirl.eye)
    for k in (3, 5, 8):  # within 3 radii of maximum wind
        u = _grid()[k]
        angle = u * swirl.reach
        ring = _ring(eye, angle)
        east, north = east_north_many(ring, POLE_EAST)
        w = wind(ring, state.systems, state.scales, state.t, surface=False)
        v = w[:, :1] * east + w[:, 1:] * north
        tangent = np.cross(eye, ring)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        expected = float(np.mean(np.sum(v * tangent, axis=1)))
        got = swirl.omega[k] * radius * math.sin(angle)
        assert got == pytest.approx(expected, rel=0.05, abs=0.5)
    assert min(swirl.omega) >= 0.0 and max(swirl.omega) > 0.0  # a northern cyclone
    # past the core it slows outward (no geostrophic jump)
    peak = int(np.argmax(swirl.omega))
    assert np.all(np.diff(swirl.omega[peak:]) <= 0.0)


def test_the_turn_keeps_heights_and_stops_at_the_reach(swirl):
    eye = np.asarray(swirl.eye)
    rng = np.random.default_rng(3)
    angles = rng.uniform(0.0, 1.5 * swirl.reach, 500)
    az = rng.uniform(0.0, 2.0 * math.pi, 500)
    east, north = _eye_axes(eye)
    d = np.cos(angles)[:, None] * eye + np.sin(angles)[:, None] * (
        np.cos(az)[:, None] * east + np.sin(az)[:, None] * north
    )
    p = d * (6.4e6 + rng.uniform(500.0, 12e3, 500))[:, None]
    q = swirl_points(p, (300.0, (swirl.low,)))
    np.testing.assert_allclose(
        np.linalg.norm(q, axis=1), np.linalg.norm(p, axis=1), rtol=1e-12
    )
    out = angles >= swirl.reach
    np.testing.assert_array_equal(q[out], p[out])
    # near the reach the turn fades to nothing (no seam with the rigid wind)
    moved = np.linalg.norm(q - p, axis=1)
    edge = (angles > 0.99 * swirl.reach) & ~out
    assert edge.any() and moved[edge].max() < 0.01 * moved.max()
    assert moved.max() > 1e3  # inside it the clouds do turn


def test_the_phases_weights_are_continuous_and_hide_the_resets():
    t = np.linspace(0.0, 3.0 * SWIRL_PERIOD_S, 30001)
    phases = np.array([swirl_phases(x) for x in t])
    tau_a, tau_b, w_a, w_b = phases.T
    np.testing.assert_allclose(w_a + w_b, 1.0)
    assert np.abs(np.diff(w_a)).max() < 0.01
    for tau, w in ((tau_a, w_a), (tau_b, w_b)):
        jumps = np.flatnonzero(np.abs(np.diff(tau)) > 0.5 * SWIRL_PERIOD_S)
        assert len(jumps) >= 2
        assert np.all(w[jumps] < 1e-9) and np.all(w[jumps + 1] < 1e-9)
        assert np.abs(tau).max() <= 0.5 * SWIRL_PERIOD_S
    # one phase alone most of the time: the blend (twice the noise) only in
    # the fades
    blending = np.mean((w_a > 1e-6) & (w_b > 1e-6))
    assert blending == pytest.approx(2.0 * SWIRL_FADE, abs=0.02)
    # time 0: the static field
    assert swirl_phases(0.0)[1] == 0.0 and swirl_phases(0.0)[3] == 1.0


def test_the_blend_keeps_the_noises_spread():
    rng = np.random.default_rng(5)
    a, b = rng.normal(0.4, 0.1, 200000), rng.normal(0.4, 0.1, 200000)
    for w in (0.0, 0.25, 0.5, 0.8, 1.0):
        v = hp_blend(a, b, w, 1.0 - w, 0.4)
        assert v.mean() == pytest.approx(0.4, abs=2e-3)
        assert v.std() == pytest.approx(0.1, rel=0.02)


def test_the_coverage_holds_near_the_eye_as_the_clouds_turn(stormy, swirl):
    """The blended field's coverage over the bands, 0 to 2 hours: as the
    static field's (the pattern stays; the clouds flow through it)."""
    from world_builder.clouds.field_setup import _noise
    from world_builder.clouds.noise import volume_fbm

    volume = _noise(7)
    field = DensityField(noise_scale=(2e-3, 2e-3, 2e-3))
    eye = np.asarray(swirl.eye)
    rng = np.random.default_rng(8)
    angles = np.sqrt(rng.uniform(0.0, 1.0, 20000)) * swirl.reach
    az = rng.uniform(0.0, 2.0 * math.pi, 20000)
    east, north = _eye_axes(eye)
    d = np.cos(angles)[:, None] * eye + np.sin(angles)[:, None] * (
        np.cos(az)[:, None] * east + np.sin(az)[:, None] * north
    )
    p = d * (stormy.planet.radius_m + 1500.0)
    mean = float(np.mean(volume_fbm(volume, field_coords(p, field), field)))
    values = volume_fbm(volume, field_coords(p, field), field)
    threshold = float(np.quantile(values, 0.4))
    covers = []
    for t in np.linspace(0.0, 7200.0, 13):
        tau_a, tau_b, w_a, w_b = swirl_phases(t)
        a = volume_fbm(
            volume, field_coords(p, replace(field, swirl=(tau_a, (swirl.low,)))), field
        )
        b = volume_fbm(
            volume, field_coords(p, replace(field, swirl=(tau_b, (swirl.low,)))), field
        )
        covers.append(np.mean(hp_blend(a, b, w_a, w_b, mean) > threshold))
    assert np.ptp(covers) < 0.04
    assert np.mean(covers) == pytest.approx(0.6, abs=0.03)


def test_the_motion_carries_the_swirls_and_moves_the_field(swirl):
    frame = TangentFrame.at(0.0, 0.0)
    still = motion_at(STILL, 0.0, frame, 6.4e6, swirls=(swirl,))
    assert still.moved(DensityField(), None).swirl == (0.0, (swirl.low,))
    later = motion_at(STILL, 0.3 * SWIRL_PERIOD_S, frame, 6.4e6, swirls=(swirl,))
    tau_a, tau_b, w_a, w_b = swirl_phases(later.time_s)
    tau = tau_a if w_a >= 0.5 else tau_b
    assert later.moved(DensityField(), None).swirl == (tau, (swirl.low,))
    assert motion_at(STILL, 5.0, frame, 6.4e6).moved(DensityField(), None).swirl is None


def test_a_bake_goes_stale_once_a_half_period_with_swirls(swirl):
    frame = TangentFrame.at(0.0, 0.0)

    def at(t, swirls=(swirl,)):
        return motion_at(STILL, t, frame, 6.4e6, swirls=swirls)

    half = 0.5 * SWIRL_PERIOD_S
    baked = at(0.3 * half)
    assert not stale(baked, at(0.4 * half))
    assert stale(baked, at(0.3 * half + half))
    assert not stale(at(0.3 * half, ()), at(0.3 * half + half, ()))


def test_the_shaders_swirl_is_the_cpus(showbase, tmp_path, swirl):
    """cloud_swirl.glsl's swirlPoint (each phase, both layers) against
    noise.swirl_points, and its blend against noise.hp_blend."""
    from test_atmosphere_tables import _evaluate

    from world_builder.atmosphere import Atmospheres
    from world_builder.clouds.motion import swirl_rows
    from world_builder.clouds.shadow_defaults import still_swirls

    if showbase.win is None:
        try:
            showbase.openMainWindow(type="offscreen", size=(64, 64))
        except Exception as error:  # no GL context here
            pytest.skip(f"no offscreen window: {error}")
    from panda3d.core import LVecBase4f

    from world_builder.clouds.march import _SHADERS as SHADER_DIR

    frame = TangentFrame.at(0.0, 0.0)
    motion = motion_at(STILL, 0.74 * SWIRL_PERIOD_S, frame, 6.4e6, swirls=(swirl,))
    tau_a, tau_b, w_a, w_b = motion.phases
    assert 0.0 < w_a < 1.0  # in a fade
    inputs = still_swirls()
    rows_by_name = swirl_rows(motion)
    assert set(rows_by_name) == set(inputs)
    for name, rows in rows_by_name.items():
        assert len(rows) == len(inputs[name])
        for k, row in enumerate(rows):
            inputs[name][k] = LVecBase4f(*row)

    def bind(card):
        card.set_shader_inputs(**inputs)

    eye = np.asarray(swirl.eye)
    rng = np.random.default_rng(4)
    angles = rng.uniform(0.0, 1.2 * swirl.reach, 128)
    az = rng.uniform(0.0, 2.0 * math.pi, 128)
    east, north = _eye_axes(eye)
    d = np.cos(angles)[:, None] * eye + np.sin(angles)[:, None] * (
        np.cos(az)[:, None] * east + np.sin(az)[:, None] * north
    )
    radius = 6.4e6 + 2000.0
    rows = np.zeros((128, 4))
    rows[:, :3] = d  # unit directions: float32 keeps them, not metres
    prelude = f'#define CLOUD_SWIRL\n#pragma include "{SHADER_DIR}/cloud_swirl.glsl"\n'
    for phase, tau in ((0, tau_a), (1, tau_b)):
        expression = f"swirlPoint(q.xyz * {radius:.1f}, {phase}) / {radius:.1f}"
        got = _evaluate(
            showbase, tmp_path, Atmospheres(), expression, rows, prelude, bind
        )
        want = swirl_points(d * radius, (tau, (swirl.low,))) / radius
        np.testing.assert_allclose(got, want, atol=2e-6)
    values = rng.uniform(0.0, 1.0, (16, 4))
    inside = eye * radius
    got = _evaluate(
        showbase,
        tmp_path,
        Atmospheres(),
        "vec3(swirlBlend(q.x, q.y, 0.4), "
        f"float(swirlBlends(vec3({inside[0]:.3f}, {inside[1]:.3f}, {inside[2]:.3f}))), "
        "float(swirlBlends(-q.xyz - 1.0)))",
        values,
        prelude,
        bind,
    )
    np.testing.assert_allclose(
        got[:, 0], hp_blend(values[:, 0], values[:, 1], w_a, w_b, 0.4), atol=1e-6
    )
    assert np.all(got[:, 1] == 1.0)  # at the eye, in a fade: both phases
    assert np.all(got[:, 2] == 0.0)  # far from it: one


def test_the_shaders_swirl_constants_are_the_cpus():
    import re
    from pathlib import Path

    from world_builder.clouds import shadow_defaults
    from world_builder.clouds.motion import MAX_SWIRLS
    from world_builder.clouds.noise import SWIRL_TAPER

    text = (
        Path(__file__).parents[1] / "src/world_builder/clouds/shaders/cloud_swirl.glsl"
    ).read_text()
    assert int(re.search(r"const int MAX_SWIRLS = (\d+);", text)[1]) == MAX_SWIRLS
    assert int(re.search(r"const int SWIRL_SAMPLES = (\d+);", text)[1]) == SWIRL_SAMPLES
    taper = re.search(r"const vec2 SWIRL_TAPER = vec2\(([\d.]+), ([\d.]+)\);", text)
    assert (float(taper[1]), float(taper[2])) == SWIRL_TAPER
    assert shadow_defaults.MAX_SWIRLS == MAX_SWIRLS
    assert shadow_defaults.SWIRL_TABLE_ROWS == MAX_SWIRLS * SWIRL_SAMPLES // 4


def test_the_swirls_are_compiled_in_only_near_a_storm(swirl):
    """The march's swirl variant (CLOUD_SWIRL) for the storms whose reach can
    be above the horizon: by the eye, from orbit over it, not from the far
    side or 1000 km off at the ground."""
    from world_builder.clouds.march import _SHADERS, march_fragment
    from world_builder.clouds.motion import swirls_in_view

    radius = 600e3
    eye = np.asarray(swirl.eye)
    assert swirls_in_view((swirl,), eye * (radius + 1000.0), radius) == (swirl,)
    assert swirls_in_view((swirl,), eye * (radius + 300e3), radius) == (swirl,)
    assert swirls_in_view((swirl,), -eye * (radius + 1000.0), radius) == ()
    assert swirls_in_view((), eye * (radius + 1000.0), radius) == ()
    east, _ = _eye_axes(eye)
    far = math.cos(1e6 / radius) * eye + math.sin(1e6 / radius) * east
    assert swirls_in_view((swirl,), far * (radius + 1000.0), radius) == ()
    assert (
        march_fragment(True, True, swirl=True) == "cloud_march_recipes_high_swirl.frag"
    )
    for recipes in (False, True):
        for high in (False, True):
            text = (_SHADERS / march_fragment(recipes, high, swirl=True)).read_text()
            assert "#define CLOUD_SWIRL" in text
            plain = (_SHADERS / march_fragment(recipes, high)).read_text()
            assert "CLOUD_SWIRL" not in plain


def _look(eye: np.ndarray, target: np.ndarray, fov_deg: float = 60.0) -> np.ndarray:
    """rel_to_clip (a row vector times it) of a camera at *eye* looking at
    *target*, 16:9, its up the planet's."""
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, eye / np.linalg.norm(eye))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    view = np.eye(4)
    view[:3, :3] = np.stack([right, up, -forward])
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    near, far = 1.0, 1e8
    projection = np.zeros((4, 4))
    projection[0, 0] = f / (16.0 / 9.0)
    projection[1, 1] = f
    projection[2, 2] = (far + near) / (near - far)
    projection[2, 3] = 2.0 * far * near / (near - far)
    projection[3, 2] = -1.0
    return (projection @ view).T


def _volume(swirl, radius: float, n: int, seed: int) -> np.ndarray:
    """Random points of a swirl's volume, planet frame."""
    from world_builder.clouds.motion import SWIRL_VIEW_TOP

    eye = np.asarray(swirl.eye)
    rng = np.random.default_rng(seed)
    angles = swirl.reach * np.sqrt(rng.uniform(0.0, 1.0, n))
    az = rng.uniform(0.0, 2.0 * math.pi, n)
    east, north = _eye_axes(eye)
    d = np.cos(angles)[:, None] * eye + np.sin(angles)[:, None] * (
        np.cos(az)[:, None] * east + np.sin(az)[:, None] * north
    )
    return d * (radius + rng.uniform(0.0, SWIRL_VIEW_TOP, n))[:, None]


@pytest.mark.parametrize(
    "pose",
    [
        ("over", 0.0, 300e3, 0.0),  # from orbit over the eye
        ("oblique", -0.4, 150e3, 0.0),  # from 150 km, to the south, at the eye
        ("inside", -0.3, 1000.0, 0.0),  # within the reach at 1 km, at the eye
        ("beside", -1.6, 1000.0, 0.0),  # beside it at 1 km, looking at the eye
        ("aside", -1.6, 1000.0, 1.0),  # beside it, looking away from the eye
    ],
    ids=lambda p: p[0],
)
def test_the_swirls_rectangle_holds_their_storm(swirl, pose):
    """swirl_screen_rect of swirl_hull: every point of the swirl's volume
    the camera sees is within it; out of view, none (the plain march)."""
    from world_builder.clouds.march import swirl_screen_rect
    from world_builder.clouds.motion import swirl_hull

    _, along, altitude, away = pose
    radius = 600e3
    eye = np.asarray(swirl.eye)
    east, north = _eye_axes(eye)
    angle = along * swirl.reach
    at = (math.cos(angle) * eye + math.sin(angle) * north) * (radius + altitude)
    target = eye * radius if not away else at + north * -1e5 + east * 1e4
    if pose[0] == "over":
        target = eye * radius + east * 1.0  # straight down
    rel_to_clip = _look(at, target)
    rect = swirl_screen_rect(swirl_hull((swirl,), radius) - at, rel_to_clip)
    points = _volume(swirl, radius, 4000, 5) - at
    clip = np.c_[points, np.ones(len(points))] @ rel_to_clip
    seen = clip[:, 3] > 0.0
    ndc = clip[seen, :2] / clip[seen, 3:4]
    seen_ndc = ndc[np.all(np.abs(ndc) <= 1.0, axis=1)]
    if pose[0] == "aside":
        assert len(seen_ndc) == 0 and rect is None
        return
    assert rect is not None and len(seen_ndc)
    lo, hi = np.array(rect[:2]) - 1e-9, np.array(rect[2:]) + 1e-9
    assert np.all(seen_ndc >= lo) and np.all(seen_ndc <= hi)
    if pose[0] in ("over", "oblique"):
        # from afar, the storm is a part of the view
        assert (rect[2] - rect[0]) * (rect[3] - rect[1]) < 0.8 * 4.0


def test_no_swirls_no_rectangle():
    from world_builder.clouds.march import swirl_screen_rect
    from world_builder.clouds.motion import swirl_hull

    assert swirl_hull((), 600e3).shape == (0, 3)
    assert swirl_screen_rect(np.zeros((0, 3)), np.eye(4)) is None


def test_the_march_splits_the_view_between_its_variants():
    """The plain march and the swirls' variant each discard the other's
    pixels, by the same test on the same NDC (cloud_march.glsl)."""
    from world_builder.clouds.march import _SHADERS

    text = (_SHADERS / "cloud_march.glsl").read_text()
    main = text[text.index("void main()") :]
    assert "uniform vec4  uSwirlRect;" in text
    split = main[main.index("bool swirled") : main.index("#endif")]
    assert "#ifdef CLOUD_SWIRL\n    if (!swirled) discard;" in split
    assert "#else\n    if (swirled) discard;" in split
