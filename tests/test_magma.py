"""The magma material (world_builder.magma, shaders/magma.glsl): its
blackbody table, its noise volume, its looks, and the shader read back
against its NumPy twins."""

from dataclasses import replace

import numpy as np
import pytest
from magma_looks import SOLAR_MAGMA

from world_builder.config import ConfigError, from_config, to_config
from world_builder.magma import (
    MAGMA_MAX_SCALES,
    MagmaLook,
    MagmaScale,
    blackbody_rgb,
    blackbody_table,
    magma_volume,
    sample_volume,
)

LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


# ── the blackbody table ──────────────────────────────────────────────────────


def test_blackbody_is_whitish_at_6500_k_and_red_when_cool():
    rgb = blackbody_rgb(6500.0)
    assert np.ptp(rgb / rgb.max()) < 0.06
    cool = blackbody_rgb(1000.0)
    assert cool[0] > 5 * cool[2]


def test_blackbody_brightens_with_temperature():
    lum = blackbody_rgb(np.linspace(800.0, 7000.0, 50)) @ LUMINANCE
    assert np.all(np.diff(lum) > 0)


def test_the_table_spans_its_range():
    table = blackbody_table(5600.0, 6100.0)
    assert table.shape == (256, 3) and table.dtype == np.float32
    np.testing.assert_allclose(table[0], blackbody_rgb(5600.0), rtol=1e-6)
    np.testing.assert_allclose(table[-1], blackbody_rgb(6100.0), rtol=1e-6)
    np.testing.assert_allclose(
        table[128], blackbody_rgb(5600.0 + 128 / 255 * 500.0), rtol=1e-6
    )


# ── the volume ───────────────────────────────────────────────────────────────


def test_the_volume_tiles_and_its_gradient_is_the_height_s():
    v = magma_volume(size=32, low_cut=4.0)
    assert v.shape == (32, 32, 32, 4) and v.dtype == np.uint8
    h = v[..., 3] / 255.0
    g = v[..., :3] / 255.0 * 2.0 - 1.0
    assert h.min() == 0.0 and h.max() == 1.0
    # the stored gradient is the height's spectral derivative (x along the
    # last axis; its scale is normalised: correlation, not equality; the
    # 8-bit height's steps cost a little at high frequencies)
    spectrum = np.fft.fftn(h)
    k = np.fft.fftfreq(32) * 32
    for axis, channel in ((2, 0), (1, 1), (0, 2)):
        shape = [1, 1, 1]
        shape[axis] = 32
        d = np.fft.ifftn(spectrum * 1j * k.reshape(shape)).real.ravel()
        assert np.corrcoef(d, g[..., channel].ravel())[0, 1] > 0.98


def test_sampling_wraps_and_interpolates():
    v = magma_volume(size=32, low_cut=4.0)
    a = sample_volume(v, [[0.5, 0.5, 0.5]])
    b = sample_volume(v, [[32.5, 0.5, -31.5]])
    np.testing.assert_allclose(a, b)
    # a texel's centre is the texel; half way between two, their mean
    np.testing.assert_allclose(a[0], v[0, 0, 0] / 255.0)
    mid = sample_volume(v, [[1.0, 0.5, 0.5]])[0]
    np.testing.assert_allclose(mid, (v[0, 0, 0] / 255.0 + v[0, 0, 1] / 255.0) / 2)


def test_the_textures_hold_the_volume_and_the_table():
    from panda3d.core import SamplerState, Texture

    from world_builder.magma import make_blackbody_texture, make_volume_texture

    volume = make_volume_texture()
    assert volume is make_volume_texture()  # one, shared
    assert (volume.get_x_size(), volume.get_z_size()) == (128, 128)
    assert volume.get_texture_type() == Texture.TT_3d_texture
    assert volume.get_wrap_w() == SamplerState.WM_repeat
    # Panda's RGBA RAM order is BGRA
    ram = np.frombuffer(volume.get_ram_image(), np.uint8).reshape(128, 128, 128, 4)
    np.testing.assert_array_equal(ram[..., [2, 1, 0, 3]], magma_volume())
    table = make_blackbody_texture(5600.0, 6100.0)
    assert table.get_x_size() == 256 and table.get_wrap_u() == SamplerState.WM_clamp
    ram = np.frombuffer(table.get_ram_image(), np.float32).reshape(256, 3)
    np.testing.assert_allclose(ram[:, ::-1], blackbody_table(5600.0, 6100.0))


# ── the looks ────────────────────────────────────────────────────────────────

SCALE = MagmaScale(size=0.01, weight=1.0, period_s=600.0)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"t_min": 6000.0, "t_max": 6000.0}, "t_min.*t_max"),
        ({"t_min": 0.0}, "t_min"),
        ({"scales": ()}, "scales"),
        ({"scales": (SCALE,) * (MAGMA_MAX_SCALES + 1)}, "at most 4"),
        ({"scales": (replace(SCALE, weight=0.0),)}, "weight"),
        ({"flow": -0.1}, "flow"),
        ({"flow_scale": 0.5}, "flow_scale"),
    ],
)
def test_a_bad_magma_look_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        replace(SOLAR_MAGMA, **kwargs)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"size": 0.0}, "size"),
        ({"weight": -1.0}, "weight"),
        ({"period_s": 0.0}, "period_s"),
    ],
)
def test_a_bad_magma_scale_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        replace(SCALE, **kwargs)


def test_a_magma_look_has_no_defaults():
    with pytest.raises(TypeError):
        MagmaLook()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        MagmaScale()  # type: ignore[call-arg]


def test_a_magma_look_is_read_whole_from_a_file():
    data = to_config(SOLAR_MAGMA)
    assert from_config(MagmaLook, data) == SOLAR_MAGMA
    data.pop("t_min")
    with pytest.raises(ConfigError, match="t_min"):
        from_config(MagmaLook, data)


# ── the material ─────────────────────────────────────────────────────────────


def _sphere(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def inputs():
    from world_builder.magma import MagmaInputs

    return MagmaInputs(SOLAR_MAGMA)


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


def _gpu(window, tmp_path, inputs, expression, rows):
    from test_atmosphere_tables import _evaluate

    from world_builder.atmosphere import Atmospheres
    from world_builder.magma import SHADER_PATH

    prelude = f'#pragma include "{SHADER_PATH}/magma.glsl"\n'
    return _evaluate(
        window, tmp_path, Atmospheres(), expression, rows, prelude, inputs.bind
    )


@pytest.mark.parametrize("footprint", [1e-6, 3e-4, 0.5])
def test_the_shader_s_heat_is_the_twin(window, tmp_path, inputs, footprint):
    from world_builder.magma import heat

    p = _sphere(256, 1)
    rows = np.concatenate([p, np.zeros((256, 1))], axis=1)
    got = _gpu(
        window,
        tmp_path,
        inputs,
        f"vec3(magmaHeat(q.xyz, q.xyz, {footprint}, 3, 1234.5), 0.0)",
        rows,
    )
    want_heat, want_column = heat(p, p, footprint, 3, 1234.5, inputs)
    # the GPU's 8-bit filter weights, through the flow's phase stagger
    np.testing.assert_allclose(got[:, 0], want_heat, atol=6e-3)
    np.testing.assert_allclose(got[:, 1], want_column, atol=1e-5)
    if footprint < 1e-5:
        assert want_heat.std() > 0.1  # every scale drawn
    elif footprint > 0.1:
        np.testing.assert_allclose(want_column, 1.0)  # every one faded


def test_the_shader_s_light_is_the_twin(window, tmp_path, inputs):
    from world_builder.magma import light

    rows = np.zeros((256, 4))
    rows[:, 0] = np.linspace(0.0, 1.0, 256)
    rows[:, 1] = np.linspace(1.0, 0.0, 256)
    for scales in (1, 3):
        got = _gpu(window, tmp_path, inputs, f"magmaLight(q.xy, {scales})", rows)
        want = light(rows[:, 0], rows[:, 1], scales, inputs)
        np.testing.assert_allclose(got, want, rtol=5e-3)


def test_the_light_s_mean_is_one_at_every_fade(inputs):
    from world_builder.magma import heat, light

    p = _sphere(20000, 2)
    for footprint in (1e-6, 4e-4, 2e-3, 1.0):
        rgb = light(*heat(p, p, footprint, 3, 0.0, inputs), 3, inputs)
        np.testing.assert_allclose(rgb.mean(axis=0), 1.0, rtol=0.01)


def test_the_heat_does_not_repeat(inputs):
    """Along a great circle over six periods of the first scale: the heat's
    autocorrelation at the volume's period is low, where a single plain read
    of the volume (no rotations, blend or warp) repeats exactly."""
    from world_builder.magma import (
        MAGMA_VOLUME_SIZE,
        MagmaInputs,
        heat,
        magma_volume,
    )

    look = replace(SOLAR_MAGMA, scales=SOLAR_MAGMA.scales[:1])
    one = MagmaInputs(look)
    frequency = one.scales[0, 0]  # texels per radius
    period = MAGMA_VOLUME_SIZE / frequency  # radians along a great circle
    samples = 64
    angle = np.arange(6 * samples) * period / samples
    p = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)
    h, _ = heat(p, p, 1e-9, 1, 0.0, one)
    row = magma_volume()[0, 0, :, 3].astype(float)  # along x
    x = np.arange(6 * samples) * MAGMA_VOLUME_SIZE / samples
    plain = np.interp(x, np.arange(MAGMA_VOLUME_SIZE), row, period=MAGMA_VOLUME_SIZE)

    def at_period(x):
        x = x - x.mean()
        return float(np.dot(x[:-samples], x[samples:]) / np.dot(x, x))

    assert at_period(plain) > 0.8
    assert abs(at_period(h)) < 0.3


def test_the_flow_moves_and_never_jumps(inputs):
    from world_builder.magma import heat

    p = _sphere(2000, 3)
    period = SOLAR_MAGMA.scales[0].period_s
    times = np.linspace(0.0, period, 201)
    frames = np.array([heat(p, p, 1e-9, 1, t, inputs)[0] for t in times])
    steps = np.abs(np.diff(frames, axis=0))
    assert steps.mean() < 0.02 and steps.max() < 0.2
    assert np.std(frames[100] - frames[0]) > 0.05  # it moves


def test_the_flow_is_smooth_at_large_times(window, tmp_path, inputs):
    from world_builder.magma import heat

    p = _sphere(256, 4)
    rows = np.concatenate([p, np.zeros((256, 1))], axis=1)
    got = _gpu(
        window,
        tmp_path,
        inputs,
        "vec3(magmaHeat(q.xyz, q.xyz, 1e-6, 3, 1e6), 0.0)",
        rows,
    )
    np.testing.assert_allclose(
        got[:, 0], heat(p, p, 1e-6, 3, 1e6, inputs)[0], atol=6e-3
    )


def test_a_one_kelvin_range_is_a_factor_near_one():
    from world_builder.magma import MagmaInputs, heat, light

    one = MagmaInputs(replace(SOLAR_MAGMA, t_min=5800.0, t_max=5801.0))
    p = _sphere(5000, 5)
    rgb = light(*heat(p, p, 1e-6, 3, 0.0, one), 3, one)
    assert np.isfinite(rgb).all()
    np.testing.assert_allclose(rgb, 1.0, atol=2e-3)


# ── the final review's findings ──────────────────────────────────────────────

#: A lava field's wide range, its features many over the unit sphere (as
#: a planet's are: a sphere's mean at one instant is then the table's)
LAVA = replace(
    SOLAR_MAGMA,
    t_min=700.0,
    t_max=1600.0,
    scales=(
        MagmaScale(size=0.001, weight=1.0, period_s=600.0),
        MagmaScale(size=0.008, weight=0.5, period_s=3000.0),
    ),
)


def test_the_disc_does_not_breathe(inputs):
    """Each patch takes its own phase: the surface's contrast over the
    sphere stays the same through a flow's period (not swinging together)."""
    from world_builder.magma import heat

    p = _sphere(20000, 8)
    period = SOLAR_MAGMA.scales[0].period_s
    spread = [
        heat(p, p, 1e-9, 1, t, inputs)[0].std() for t in np.linspace(0, period, 9)
    ]
    assert max(spread) / min(spread) < 1.03


@pytest.mark.parametrize(
    "look,rtol", [(SOLAR_MAGMA, 0.01), (LAVA, 0.05)], ids=["sun", "lava"]
)
def test_the_light_s_mean_is_one_however_far(look, rtol):
    """Near (every scale drawn), between (the fine ones faded) and far (all
    faded), at every detail: the light's mean is 1 per channel, a lava
    field's wide range too, and never a NaN. (A lava field's red spans 1e4
    from its coolest to its hottest: its mean is its hottest half percent's,
    which the table's 20000 points measure to a few percent.)"""
    from world_builder.magma import heat, light, magma_inputs

    inputs = magma_inputs(look)
    p = _sphere(20000, 9)
    sizes = [s.size for s in look.scales]
    for scales in range(1, len(sizes) + 1):
        for footprint in (min(sizes) / 8, min(sizes) / 2, max(sizes) / 3, 1.0):
            rgb = light(*heat(p, p, footprint, scales, 77.0, inputs), scales, inputs)
            assert np.isfinite(rgb).all()
            # a channel with light (a lava field's blue is none below ~1600 K)
            lit = inputs.mean_table.min(axis=(0, 1)) > 0.0
            np.testing.assert_allclose(rgb.mean(axis=0)[lit], 1.0, rtol=rtol)


def test_origins_are_each_binding_s_own():
    """Two planets of one look share its measured inputs, not their origins."""
    from panda3d.core import NodePath

    from world_builder.magma import magma_inputs

    inputs = magma_inputs(SOLAR_MAGMA)
    a, b = inputs.bind(NodePath("a")), inputs.bind(NodePath("b"))
    a.set_origins(np.full((4, 3), 5.0))
    np.testing.assert_array_equal(a.origins, 5.0)
    np.testing.assert_array_equal(b.origins, 0.0)


def test_origins_reach_the_shader(window, tmp_path, inputs):
    from world_builder.magma import heat

    origins = np.arange(12.0).reshape(4, 3) * 9.5
    p = _sphere(256, 10)
    rows = np.concatenate([p, np.zeros((256, 1))], axis=1)

    def bind(node):
        inputs.bind(node).set_origins(origins)

    from test_atmosphere_tables import _evaluate

    from world_builder.atmosphere import Atmospheres
    from world_builder.magma import SHADER_PATH

    prelude = f'#pragma include "{SHADER_PATH}/magma.glsl"\n'
    expression = "vec3(magmaHeat(q.xyz, q.xyz, 1e-6, 3, 10.0), 0.0)"
    got = _evaluate(window, tmp_path, Atmospheres(), expression, rows, prelude, bind)
    want = heat(p, p, 1e-6, 3, 10.0, inputs, origins)[0]
    np.testing.assert_allclose(got[:, 0], want, atol=6e-3)
