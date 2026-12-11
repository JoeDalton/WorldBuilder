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
)
from world_builder.noise.volumes import sample_rgba_volume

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
    table = blackbody_table(5600.0, 6100.0, 1.0)
    assert table.shape == (256, 3) and table.dtype == np.float32
    np.testing.assert_allclose(table[0], blackbody_rgb(5600.0), rtol=1e-6)
    np.testing.assert_allclose(table[-1], blackbody_rgb(6100.0), rtol=1e-6)
    np.testing.assert_allclose(
        table[128], blackbody_rgb(5600.0 + 128 / 255 * 500.0), rtol=1e-6
    )


def test_a_lower_contrast_brightens_the_cool_end_and_keeps_its_hue():
    """The contrast is the power of the brightness against the hottest's:
    1 physical, 0.1 a red end bright enough to be red, not black."""
    physical = blackbody_table(800.0, 5500.0, 1.0).astype(float)
    soft = blackbody_table(800.0, 5500.0, 0.1).astype(float)
    np.testing.assert_allclose(soft[-1], physical[-1], rtol=1e-6)
    ratio = (physical @ LUMINANCE) / (physical[-1] @ LUMINANCE)
    np.testing.assert_allclose(
        (soft @ LUMINANCE) / (soft[-1] @ LUMINANCE), ratio**0.1, rtol=1e-5
    )
    hue = soft / soft.max(axis=1, keepdims=True)
    np.testing.assert_allclose(
        hue, physical / physical.max(axis=1, keepdims=True), atol=1e-6
    )
    assert (soft[0] @ LUMINANCE) / (soft[-1] @ LUMINANCE) > 0.05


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
    a = sample_rgba_volume(v, [[0.5, 0.5, 0.5]])
    b = sample_rgba_volume(v, [[32.5, 0.5, -31.5]])
    np.testing.assert_allclose(a, b)
    # a texel's centre is the texel; half way between two, their mean
    np.testing.assert_allclose(a[0], v[0, 0, 0] / 255.0)
    mid = sample_rgba_volume(v, [[1.0, 0.5, 0.5]])[0]
    np.testing.assert_allclose(mid, (v[0, 0, 0] / 255.0 + v[0, 0, 1] / 255.0) / 2)


def test_the_textures_hold_the_volume_and_the_table():
    from panda3d.core import SamplerState, Texture

    from world_builder.magma import make_blackbody_texture, make_volume_texture

    volume = make_volume_texture()
    assert volume is make_volume_texture()  # one, shared
    assert (volume.get_x_size(), volume.get_z_size()) == (128, 128)
    assert volume.get_texture_type() == Texture.TT_3d_texture
    assert volume.get_wrap_w() == SamplerState.WM_repeat
    # read at level 0 only (each scale fades out before it would alias)
    assert volume.get_minfilter() == SamplerState.FT_linear
    assert not volume.uses_mipmaps()
    # Panda's RGBA RAM order is BGRA
    ram = np.frombuffer(volume.get_ram_image(), np.uint8).reshape(128, 128, 128, 4)
    np.testing.assert_array_equal(ram[..., [2, 1, 0, 3]], magma_volume())
    table = make_blackbody_texture(5600.0, 6100.0, 0.5)
    assert table.get_x_size() == 256 and table.get_wrap_u() == SamplerState.WM_clamp
    ram = np.frombuffer(table.get_ram_image(), np.float32).reshape(256, 3)
    np.testing.assert_allclose(ram[:, ::-1], blackbody_table(5600.0, 6100.0, 0.5))


# ── the looks ────────────────────────────────────────────────────────────────

SCALE = MagmaScale(size_radii=0.01, weight=1.0, period_s=600.0)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"temperature_k": (6000.0, 6000.0)}, "temperature_k.*not under"),
        ({"temperature_k": (0.0, 6000.0)}, "temperature_k.*not positive"),
        ({"scales": ()}, "scales"),
        ({"scales": (SCALE,) * (MAGMA_MAX_SCALES + 1)}, "at most 4"),
        ({"scales": (replace(SCALE, weight=0.0),)}, "weight"),
        ({"flow_texels": -0.1}, "flow_texels"),
        ({"steering_noise_scale": 0.5}, "steering_noise_scale"),
        ({"contrast": 0.0}, "contrast"),
        ({"contrast": 1.5}, "contrast"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**31}, "seed"),
        ({"seed": 1.5}, "seed"),
        ({"seed": True}, "seed"),
    ],
)
def test_a_bad_magma_look_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        replace(SOLAR_MAGMA, **kwargs)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"size_radii": 0.0}, "size_radii"),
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
    data.pop("temperature_k")
    with pytest.raises(ConfigError, match="temperature_k"):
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


def _gpu(window, tmp_path, inputs, expression, rows, time=0.0, origins=None):
    """*expression* read back, the look bound at *time* (its clock) and
    *origins*."""
    from test_atmosphere_tables import _evaluate

    from world_builder.atmosphere import Atmospheres
    from world_builder.magma import SHADER_PATH

    def bind(node):
        binding = inputs.bind(node)
        binding.set_time(time)
        if origins is not None:
            binding.set_origins(origins)

    prelude = f'#pragma include "{SHADER_PATH}/magma.glsl"\n'
    return _evaluate(window, tmp_path, Atmospheres(), expression, rows, prelude, bind)


@pytest.mark.parametrize("footprint", [1e-6, 3e-4, 0.5])
def test_the_shader_s_heat_is_the_twin(window, tmp_path, inputs, footprint):
    from world_builder.magma import heat

    p = _sphere(256, 1)
    rows = np.concatenate([p, np.zeros((256, 1))], axis=1)
    got = _gpu(
        window,
        tmp_path,
        inputs,
        f"vec3(magmaHeat(q.xyz, q.xyz, {footprint}, 3), 0.0)",
        rows,
        time=1234.5,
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


def test_the_light_s_mean_brightness_is_one_at_every_fade(inputs):
    from world_builder.magma import heat, light

    p = _sphere(20000, 2)
    for footprint in (1e-6, 4e-4, 2e-3, 1.0):
        rgb = light(*heat(p, p, footprint, 3, 0.0, inputs), 3, inputs)
        assert (rgb @ LUMINANCE).mean() == pytest.approx(1.0, rel=0.01)


def test_the_light_keeps_its_colours(inputs):
    """Its brightness is normalised, not each channel: the hottest light is
    whiter than the coolest (red), and the mean is the look's own hue."""
    from world_builder.magma import heat, light

    p = _sphere(20000, 2)
    h, column = heat(p, p, 1e-6, 3, 0.0, inputs)
    rgb = light(h, column, 3, inputs)
    hot, cool = rgb[np.argmax(h)], rgb[np.argmin(h)]
    assert hot[2] / hot[0] > 0.5 and cool[2] / cool[0] < 0.05
    mean = rgb.mean(axis=0)
    assert mean[0] > 1.2 * mean[2]  # orange on the whole, not white


def _repeat(inputs):
    """The heat's correlation between points and the same points a period
    of the volume and of its steering read further along the heaviest
    scale's lattice (its x axis): where a plain read is the same texel and
    flows the same way."""
    from world_builder.magma import MAGMA_VOLUME_SIZE, heat

    i = inputs.breaker
    axis = inputs.rotations[i][0]  # the surface's direction to the lattice's x
    steering_noise_scale = inputs.look.steering_noise_scale  # a whole number of volumes
    period = (
        steering_noise_scale * MAGMA_VOLUME_SIZE / inputs.scales[i, 0]
    )  # surface units
    rng = np.random.default_rng(11)
    p = rng.uniform(-50.0, 50.0, size=(4000, 3)) * period
    normal = np.broadcast_to(np.cross(axis, (0.3, 0.5, 0.8)), p.shape)
    a, _ = heat(p, normal, 1e-9, 1, 0.0, inputs)
    b, _ = heat(p + period * axis, normal, 1e-9, 1, 0.0, inputs)
    return float(np.corrcoef(a, b)[0, 1])


def test_the_heat_does_not_repeat(monkeypatch):
    """A volume's period apart on its lattice, the heat is all but
    uncorrelated; without the repeat breakers (their noise flat: no warp,
    no second read) it repeats."""
    from world_builder import magma

    look = replace(SOLAR_MAGMA, scales=SOLAR_MAGMA.scales[:1])
    assert abs(_repeat(magma.MagmaInputs(look))) < 0.3
    monkeypatch.setattr(magma, "value_noise", lambda p, seed: np.zeros(p.shape[:-1]))
    assert _repeat(magma.MagmaInputs(look)) > 0.9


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
    """Eleven days in, frame after frame (60 Hz): each frame is the twin's
    and the steps between them are as small as they are at time 0."""
    from world_builder.magma import heat

    p = _sphere(256, 4)
    rows = np.concatenate([p, np.zeros((256, 1))], axis=1)
    steps = {}
    for start in (0.0, 1e6):
        frames = []
        for k in range(6):
            t = start + k / 60.0
            got = _gpu(
                window,
                tmp_path,
                inputs,
                "vec3(magmaHeat(q.xyz, q.xyz, 1e-6, 3), 0.0)",
                rows,
                time=t,
            )
            np.testing.assert_allclose(
                got[:, 0], heat(p, p, 1e-6, 3, t, inputs)[0], atol=6e-3
            )
            frames.append(got[:, 0])
        steps[start] = np.abs(np.diff(frames, axis=0))
    assert steps[1e6].max() < 0.02
    assert steps[1e6].mean() < 2.0 * steps[0.0].mean() + 1e-3


def test_a_one_kelvin_range_is_its_colour_everywhere():
    from world_builder.magma import MagmaInputs, blackbody_rgb, heat, light

    one = MagmaInputs(replace(SOLAR_MAGMA, temperature_k=(5800.0, 5801.0)))
    p = _sphere(5000, 5)
    rgb = light(*heat(p, p, 1e-6, 3, 0.0, one), 3, one)
    assert np.isfinite(rgb).all()
    want = blackbody_rgb(5800.0)
    want = np.broadcast_to(want / (want @ LUMINANCE), rgb.shape)
    np.testing.assert_allclose(rgb, want, atol=2e-3)


def test_a_scale_s_mean_is_its_flowed_height_s(monkeypatch):
    """What a faded scale is drawn as: the mean of its flowed height for
    the look's own flow and steering_noise_scale (its steering read near its own at a
    steering_noise_scale of 1: their slopes and heights go together)."""
    from world_builder.magma import MagmaInputs, _scale_heights

    # the second scale: the first, the heaviest, has the repeat breakers
    scales = (SOLAR_MAGMA.scales[0], replace(SOLAR_MAGMA.scales[0], weight=0.5))
    look = replace(
        SOLAR_MAGMA, scales=scales, flow_texels=3.0, steering_noise_scale=1.0
    )
    inputs = MagmaInputs(look)
    p = _sphere(200000, 12) * 3.0
    times = np.random.default_rng(13).uniform(0.0, 1e4, len(p))
    measured = _scale_heights(p, p, times, inputs)[1].mean()
    assert inputs.scales[1, 3] == pytest.approx(measured, rel=0.003)


# ── the final review's findings ──────────────────────────────────────────────

#: A lava field's wide range, its features many over the unit sphere (as
#: a planet's are: a sphere's mean at one instant is then the table's)
LAVA = replace(
    SOLAR_MAGMA,
    temperature_k=(700.0, 1600.0),
    contrast=1.0,
    scales=(
        MagmaScale(size_radii=0.001, weight=1.0, period_s=600.0),
        MagmaScale(size_radii=0.008, weight=0.5, period_s=3000.0),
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
    faded), at every detail: the light's mean brightness is 1, a lava
    field's wide range too, and never a NaN. (A lava field's light spans 1e4
    from its coolest to its hottest: its mean is its hottest half percent's,
    which the table's 20000 points measure to a few percent.)"""
    from world_builder.magma import heat, light, magma_inputs

    inputs = magma_inputs(look)
    p = _sphere(20000, 9)
    sizes = [s.size_radii for s in look.scales]
    for scales in range(1, len(sizes) + 1):
        for footprint in (min(sizes) / 8, min(sizes) / 2, max(sizes) / 3, 1.0):
            rgb = light(*heat(p, p, footprint, scales, 77.0, inputs), scales, inputs)
            assert np.isfinite(rgb).all()
            assert (rgb @ LUMINANCE).mean() == pytest.approx(1.0, rel=rtol)


@pytest.mark.parametrize(
    "look,rtol", [(SOLAR_MAGMA, 0.02), (LAVA, 0.06)], ids=["sun", "lava"]
)
def test_the_light_s_mean_hue_is_the_near_one_however_far(look, rtol):
    """A faded field is the colour of its mean heat, not the mean of its
    colours (the blackbody is not linear: the flat lava came out yellower
    than the textured lava's average). The table divides per channel: the
    mean colour is the near field's at every footprint."""
    from world_builder.magma import heat, light, magma_inputs

    inputs = magma_inputs(look)
    p = _sphere(20000, 9)
    sizes = [s.size_radii for s in look.scales]
    count = len(sizes)
    near = light(*heat(p, p, min(sizes) / 8, count, 77.0, inputs), count, inputs)
    near = near.mean(axis=0)
    for footprint in (max(sizes) / 3, 10.0 * max(sizes)):
        rgb = light(*heat(p, p, footprint, count, 77.0, inputs), count, inputs)
        np.testing.assert_allclose(rgb.mean(axis=0), near, rtol=rtol, atol=1e-3)
    far = light(
        *heat(p[:1], p[:1], 10.0 * max(sizes), count, 0.0, inputs), count, inputs
    )
    np.testing.assert_allclose(far[0], near, rtol=rtol, atol=1e-3)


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
    expression = "vec3(magmaHeat(q.xyz, q.xyz, 1e-6, 3), 0.0)"
    got = _gpu(window, tmp_path, inputs, expression, rows, 10.0, origins)
    want = heat(p, p, 1e-6, 3, 10.0, inputs, origins)[0]
    np.testing.assert_allclose(got[:, 0], want, atol=6e-3)


def test_the_clock_is_exact_at_any_time(inputs):
    """Each scale's phase is wrapped in float64: a frame (1/60 s) moves it by
    a frame's share of its period, a century in as at time 0."""
    year = 3.156e7
    period = np.array([s.period_s for s in SOLAR_MAGMA.scales])
    for start in (0.0, year, 100 * year):
        step = inputs.phases(start + 1.0 / 60.0) - inputs.phases(start)
        step = np.mod(step[: len(period)], 1.0)
        np.testing.assert_allclose(step, 1.0 / 60.0 / period, atol=1e-6)
    assert np.all(inputs.phases(5.0)[len(period) :] == 0.0)


def test_the_shown_relief_is_white_hot_and_red_cool(inputs):
    """On a disc large on screen: the hottest granules past white, the
    coolest lanes red (not brown: their red well above their green), the
    whole warm (orange on the mean)."""
    from world_builder.magma import heat, light
    from world_builder.sky.sun_surface import relief

    p = _sphere(20000, 14)
    h, column = heat(p, p, 1e-9, 3, 5.0, inputs)
    shown = relief(light(h, column, 3, inputs))
    order = np.argsort(h)
    hot = shown[order[-200:]].mean(axis=0)
    cool = shown[order[:200]].mean(axis=0)
    assert hot.min() > 0.85
    assert cool[0] > 0.6 and cool[1] < 0.5 * cool[0]
    mean = shown.mean(axis=0)
    assert mean[0] - mean[2] > 0.2
