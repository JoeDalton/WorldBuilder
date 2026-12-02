"""The sun's surface and what is above it (sun_surface.glsl, parts E and F of
SUN_PLAN.md): the NumPy twins against their own references (the shapes'
means, the spots' cover, the chromosphere's column), and every GLSL function
read back from the GPU against its twin."""

import math
from dataclasses import replace

import numpy as np
import pytest
from magma_looks import SOLAR_SURFACE
from panda3d.core import LMatrix4f
from test_atmosphere_tables import _evaluate

from world_builder.atmosphere import Atmospheres
from world_builder.magma import magma_inputs
from world_builder.sky import sun_surface as twin
from world_builder.sky.sun import SHADER_PATH, sun_frame

PRELUDE = f'#pragma include "{SHADER_PATH}/sun_surface.glsl"\n'
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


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


def _gpu(window, tmp_path, expression, inputs, prelude="", bind=None):
    rows = np.zeros((len(inputs), 4))
    rows[:, : np.shape(inputs)[1]] = inputs
    return _evaluate(
        window, tmp_path, Atmospheres(), expression, rows, PRELUDE + prelude, bind
    )


def _sphere(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


# ── the twins ────────────────────────────────────────────────────────────────


def test_the_noises_are_in_their_ranges():
    p = np.random.default_rng(2).uniform(-20, 20, size=(5000, 3))
    for n in (twin.value_noise(p, 3), twin.fbm(p, 3, 3)):
        assert n.min() >= 0.0 and n.max() <= 1.0


def test_the_spots_cover_their_share_of_the_band():
    for cover in (0.02, 0.1):
        threshold = twin.spot_threshold(cover, 7)
        p = twin._band_points(20000, 99)  # other points of the band
        n = twin.fbm(p * twin.SPOT_FREQUENCY, 7 + twin.SPOT_SEED, twin.SPOT_OCTAVES)
        assert np.mean(n > threshold) == pytest.approx(cover, rel=0.15)
    assert twin.spot_threshold(0.0, 7) > 1.0  # none


def test_the_sun_frame_turns_with_the_sun():
    frame = sun_frame((0.0, 0.0, 1.0), 0.0)
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
    pole = np.array([1.0, 2.0, 2.0]) / 3.0
    np.testing.assert_allclose(sun_frame(pole, 1.3) @ pole, [0, 0, 1], atol=1e-12)
    # a quarter turn moves a point of the equator a quarter round
    a, b = sun_frame(pole, 0.0), sun_frame(pole, 0.5 * math.pi)
    x = a.T @ np.array([1.0, 0.0, 0.0])  # a point of the equator, world
    np.testing.assert_allclose(b @ x, [0.0, -1.0, 0.0], atol=1e-12)


def test_a_bad_surface_is_refused():
    for bad in (
        {"spot_cover": 2.0},
        {"pole": (0.0, 0.0, 0.0)},
        {"prominences": -1.0},
        {"prominence_color": (1.0, -0.5, 0.0)},
        {"chromosphere_height": 0.0},
        {"chromosphere": -1.0},
        {"chromosphere_color": (1.0, -0.5, 0.0)},
    ):
        with pytest.raises(ValueError):
            replace(SOLAR_SURFACE, **bad)


# ── the shader against the twins ─────────────────────────────────────────────


def test_the_shader_s_hash_and_noises_are_the_twins(window, tmp_path):
    p = np.random.default_rng(3).uniform(-30, 30, size=(128, 3))
    got = _gpu(window, tmp_path, "hash01(floor(q.xyz), 9u)", p)
    np.testing.assert_allclose(got, twin.hash01(np.floor(p), 9), atol=1e-7)
    got = _gpu(
        window,
        tmp_path,
        "vec3(valueNoise(q.xyz, 9u), valueFbm(q.xyz, 9u, 3), 0.0)",
        p,
    )
    np.testing.assert_allclose(got[:, 0], twin.value_noise(p, 9), atol=2e-5)
    np.testing.assert_allclose(got[:, 1], twin.fbm(p, 9, 3), atol=2e-5)


@pytest.mark.parametrize(
    "detail,footprint", [(1, 1e-5), (2, 1e-5), (3, 1e-5), (3, 0.2)]
)
def test_the_shader_s_surface_is_the_twin(window, tmp_path, detail, footprint):
    look = replace(SOLAR_SURFACE, spot_cover=0.2)  # spots enough to be sampled
    inputs = magma_inputs(look.magma)
    threshold = twin.spot_threshold(look.spot_cover, look.seed)
    spots = (threshold, look.faculae, look.spot_cover)
    p = _sphere(256, 4)
    mu = np.random.default_rng(5).uniform(0.1, 1.0, 256)
    prelude = f"""
const vec4 SPOTS = vec4({spots[0]}, {spots[1]}, {spots[2]}, 0.0);
"""
    got = _gpu(
        window,
        tmp_path,
        f"sunSurface(normalize(q.xyz), q.w, {footprint}, {detail}, SPOTS, 7u)",
        np.concatenate([p, mu[:, None]], axis=1),
        prelude,
        lambda node: inputs.bind(node).set_time(41.0),
    )
    want = twin.surface(p, mu, footprint, detail, 41.0, spots, 7, inputs)
    # the heat's 8-bit error (magma's twin, 6e-3) through the table's slope
    np.testing.assert_allclose(got, want, rtol=5e-3, atol=1.5e-2)
    if footprint < 1e-3:
        assert want.std(axis=0).min() > 0.01  # every layer drawn
    else:  # every one faded to its mean (no shimmer): the spots' band's
        mean = 1.0 - twin.spot_band(p) * 0.2 * 0.5
        hue = want / mean[:, None] ** twin.SPOT_COOLING  # the look's mean colour
        np.testing.assert_allclose(hue, np.broadcast_to(hue[0], hue.shape), rtol=0.01)
        assert hue[0] @ LUMINANCE == pytest.approx(1.0, rel=0.01)


def test_the_disc_s_mean_light_is_the_spots_only():
    """The magma's brightness averages to 1: the disc's light stays its
    radiance's (the spots aside), near and far; its mean hue is the
    look's, near and far (near, its whitest granules' blue a little more:
    the mean of the colours, not the colour of the mean heat)."""
    inputs = magma_inputs(SOLAR_SURFACE.magma)
    spots = (twin.spot_threshold(0.0, 7), 0.0, 0.0)  # none
    p = _sphere(20000, 6)
    hues = []
    for footprint in (1e-6, 1e-3, 0.3):
        light = twin.surface(p, np.ones(20000), footprint, 3, 0.0, spots, 7, inputs)
        assert (light @ LUMINANCE).mean() == pytest.approx(1.0, rel=0.01)
        hues.append(light.mean(axis=0))
    hues = np.array(hues)
    np.testing.assert_allclose(
        hues[:, :2], np.broadcast_to(hues[-1, :2], (3, 2)), rtol=0.02
    )
    np.testing.assert_allclose(hues[:, 2], hues[-1, 2], rtol=0.25)


def test_the_surface_is_finite_on_it_and_at_the_limb():
    inputs = magma_inputs(SOLAR_SURFACE.magma)
    spots = (twin.spot_threshold(0.02, 7), 0.3, 0.02)
    p = _sphere(2000, 7)
    for footprint, mu in ((1e-7, 1.0), (1e-3, 0.01), (1e-7, 0.0)):
        light = twin.surface(p, np.full(2000, mu), footprint, 3, 1e6, spots, 7, inputs)
        assert np.isfinite(light).all()


def _rays(count, seed, top=6.0):
    """Rays from 2 to 40 radii out, past the sun at impacts 1 to *top*."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        distance = rng.uniform(2.0, 40.0)
        o = _sphere(1, rng.integers(1 << 30))[0] * distance
        h = rng.uniform(1.0, min(top, distance * 0.99))
        side = np.cross(o, rng.normal(size=3))
        side /= np.linalg.norm(side)
        angle = math.asin(h / distance)
        d = -o / distance * math.cos(angle) + side * math.sin(angle)
        rows.append((o, d, float(h), float(-(o @ d))))
    return rows


def _noise_bound(node):
    node.set_shader_input("uProminenceNoise", twin.prominence_noise_texture(7))


def test_the_prominences_noise_cube_reads_as_the_fbm(window, tmp_path):
    """The baked fbm read back in any direction (OpenGL's faces, filtered)
    is the fbm there."""
    p = _sphere(256, 12)
    got = _gpu(
        window,
        tmp_path,
        "vec3(textureLod(uProminenceNoise, q.xyz, 0.0).r)",
        p,
        bind=_noise_bound,
    )
    want = twin.fbm(p * twin.PROMINENCE_FREQUENCY, 7 + twin.PROMINENCE_SEED, 2)
    # its texels interpolated linearly (the fbm's own are smooth): within
    # 0.02, most within 0.006
    np.testing.assert_allclose(got[:, 0], want, atol=0.02)
    assert np.mean(np.abs(got[:, 0] - want) < 6e-3) > 0.95


def test_the_shader_s_prominences_are_the_twin(window, tmp_path):
    rays = _rays(24, 9, top=1.25) + _climbing(1.0009, [1.0, 5.0, 20.0])
    threshold = twin.prominence_threshold(0.1, 7)
    prominences = []
    for o, d, h, tc in rays:
        prelude = f"""
const vec3 O = vec3({float(o[0])!r}, {float(o[1])!r}, {float(o[2])!r});
const vec3 D = vec3({float(d[0])!r}, {float(d[1])!r}, {float(d[2])!r});
"""
        got = _gpu(
            window,
            tmp_path,
            f"vec3(sunProminences(O, D, {h!r}, {tc!r}, {threshold!r}, "
            f"0.1, 1.3, 1e-4, 12, 7u), 0.0, 0.0)",
            np.zeros((1, 1)),
            prelude,
            _noise_bound,
        )
        prominences.append(got[0, 0])
    want = np.array(
        [
            twin.prominences(o, d, h, tc, threshold, 0.1, 1.3, 1e-4, 12, 7)
            for o, d, h, tc in rays
        ]
    )
    # the noise's texels filtered (the twin reads the fbm itself), through
    # the threshold's steep step
    np.testing.assert_allclose(prominences, want, rtol=0.05, atol=3e-3)
    assert max(want) > 0.0  # some rays met them


def test_the_frame_reaches_the_shader_as_it_turns_points(window, tmp_path):
    frame = sun_frame((1.0, 2.0, 2.0), 0.7)
    m = np.eye(4)
    m[:3, :3] = frame.T  # as SunImpostor gives it
    p = _sphere(16, 8)

    def bind(card):
        card.set_shader_input("uFrameProbe", LMatrix4f(*m.ravel()))

    got = _gpu(
        window, tmp_path, "uFrameProbe * q.xyz", p, "uniform mat3 uFrameProbe;\n", bind
    )
    np.testing.assert_allclose(got, p @ frame.T, atol=1e-6)


@pytest.mark.parametrize("granules_per_pixel", [0.5, 1.0, 2.0])
def test_the_surface_does_not_shimmer_in_motion(granules_per_pixel):
    """A row of pixels across the spots' band, moved half a pixel: with the
    layers faded under their pixel size the image changes little; drawn
    unfaded (point-sampled granules), it flickers several times more."""
    inputs = magma_inputs(SOLAR_SURFACE.magma)
    spots = (twin.spot_threshold(0.02, 7), 0.3, 0.02)
    footprint = 0.0015 * granules_per_pixel
    lat = math.radians(20.0)

    def row(offset):
        angle = (np.arange(400) + offset) * footprint
        return np.stack(
            [
                np.cos(angle) * math.cos(lat),
                np.sin(angle) * math.cos(lat),
                np.full(400, math.sin(lat)),
            ],
            axis=1,
        )

    def flicker(width):
        a, b = (
            twin.surface(row(o), np.ones(400), width, 2, 3.0, spots, 7, inputs)
            for o in (0.0, 0.5)
        )
        return np.mean(np.abs(a - b))

    assert flicker(footprint) < 0.3 * flicker(1e-9)


def _climbing(distance, elevations_deg):
    """Rays from a camera *distance* radii from the centre, climbing at
    *elevations_deg* over its horizon: (o, d, h, tc) each."""
    o = np.array([0.0, 0.0, distance])
    rows = []
    for e in np.radians(elevations_deg):
        d = np.array([math.cos(e), 0.0, math.sin(e)])
        tc = float(-(o @ d))
        h = float(np.linalg.norm(o + d * tc))
        rows.append((o, d, h, tc))
    return rows


def test_prominences_over_a_near_camera_are_not_cut():
    """636 km up, a ray climbing more than 2.4 degrees has its closest
    approach behind the camera, under a radius: it still crosses the
    prominences' shell ahead (they were cut there, a flat line over them)."""
    elevations = np.linspace(0.5, 30.0, 60)
    values = [
        twin.prominences(o, d, h, tc, -2.0, 1.0, 1.3, 1e-6, 12, 7)
        for o, d, h, tc in _climbing(1.0009, elevations)
    ]
    assert min(values) > 0.0
    steps = np.abs(np.diff(values))
    assert steps.max() < 0.2 * max(values)  # smooth: no edge


def test_prominences_over_a_near_camera_are_sampled_finely_enough():
    """From near the surface a climbing ray sweeps tens of degrees round the
    sun inside the shell: its steps follow that sweep (they were 12 over it,
    each a separate blob: a column showed as a stack of them, its light
    going up and down ten times as much as the column's own)."""
    threshold = twin.prominence_threshold(0.04, 7)
    rows = _climbing(1.0009, np.linspace(2.0, 30.0, 200))
    for lon in (0.0, 0.7, 1.9):
        turn = np.array(
            [
                [math.cos(lon), -math.sin(lon), 0],
                [math.sin(lon), math.cos(lon), 0],
                [0, 0, 1],
            ]
        )
        turned = [(turn @ o, turn @ d, h, tc) for o, d, h, tc in rows]

        def column(steps, turned=turned):
            return np.array(
                [
                    twin.prominences(o, d, h, tc, threshold, 0.04, 1.3, 1e-6, steps, 7)
                    for o, d, h, tc in turned
                ]
            )

        got, fine = column(12), column(400)
        variation = np.abs(np.diff(got)).sum()
        assert variation < 3.0 * np.abs(np.diff(fine)).sum()
        assert np.abs(got - fine).mean() < 0.1 * fine.mean()


# ── the chromosphere ─────────────────────────────────────────────────────────

HEIGHT = 0.003


def _layer(o, d, height=HEIGHT):
    """The exponential layer's column along the ray from the camera, to the
    surface or far past the layer, over the limb's seen from afar."""
    tc = float(-(o @ d))
    s = np.linspace(max(tc - 0.4, 0.0), max(tc, 0.0) + 0.4, 400_001)
    q = o[None] + d[None] * s[:, None]
    r = np.linalg.norm(q, axis=1)
    hit = np.nonzero(r < 1.0)[0]
    if hit.size:
        s, r = s[: hit[0]], r[: hit[0]]
    if s.size < 2:
        return 0.0
    column = np.trapezoid(np.exp(-(r - 1.0) / height), s)
    return float(column / math.sqrt(2.0 * math.pi * height))


def test_the_chromosphere_from_afar_is_its_limb_profile():
    """1 at the limb, falling by e every scale height (and as the curvature's
    sqrt(h)), nothing on the disc; box-filtered over a wide pixel."""
    h = np.array([0.9, 1.0, 1.0 + HEIGHT, 1.0 + 3 * HEIGHT])
    got = twin.chromosphere(h, 1e6, HEIGHT, 1e-6)
    want = np.sqrt(np.maximum(h, 1.0)) * np.exp(-(np.maximum(h, 1.0) - 1.0) / HEIGHT)
    np.testing.assert_allclose(got, np.where(h < 1.0, 0.0, want), rtol=2e-3)
    footprint = 0.004
    h = np.linspace(0.99, 1.03, 81)
    fine = np.linspace(-0.5, 0.5, 4001) * footprint
    x = h[:, None] + fine[None]
    profile = np.where(
        x >= 1.0, np.sqrt(x) * np.exp(-(np.maximum(x, 1.0) - 1) / HEIGHT), 0
    )
    np.testing.assert_allclose(
        twin.chromosphere(h, 1e6, HEIGHT, footprint), profile.mean(axis=1), atol=3e-3
    )


def test_the_chromosphere_is_the_column_ahead_of_the_camera():
    """From afar, 10 radii and 636 km up (inside the layer), along rays
    climbing over the horizon: the layer's column from the camera on (it
    was drawn only where the ray's closest approach was ahead, cut flat
    over a near camera's horizon)."""
    for distance, elevations in (
        (10.0, np.degrees(np.arccos(np.linspace(1.0005, 1.02, 24) / 10.0))),
        (1.0009, np.linspace(-1.0, 12.0, 40)),
    ):
        rows = _climbing(distance, -elevations if distance > 2 else elevations)
        got = np.array([twin.chromosphere(h, tc, HEIGHT, 1e-7) for _, _, h, tc in rows])
        want = np.array([_layer(o, d) for o, d, _, _ in rows])
        np.testing.assert_allclose(got, want, atol=0.03 * max(want.max(), 1e-9))
        if distance < 2.0:  # no edge where the closest approach goes behind
            assert np.abs(np.diff(got)).max() < 0.2 * got.max()


def test_the_shader_s_chromosphere_is_the_twin(window, tmp_path):
    rows = []
    for h, tc in (
        *((h, 5.0) for h in np.linspace(0.995, 1.02, 40)),  # from afar
        *((h, -0.05) for h in np.linspace(0.9, 1.0008, 20)),  # climbing, near
    ):
        rows.append((h, tc))
    rows = np.array(rows)
    for footprint in (1e-6, 0.004):
        got = _gpu(
            window,
            tmp_path,
            f"vec3(sunChromosphere(q.x, q.y, {HEIGHT}, {footprint}))",
            rows,
        )
        want = twin.chromosphere(rows[:, 0], rows[:, 1], HEIGHT, footprint)
        np.testing.assert_allclose(got[:, 0], want, rtol=2e-3, atol=2e-4)
