"""
The post chain (world_builder.post): its settings, and its passes drawn
offscreen from a known view (skipped without a GL context): a flat view
stays flat through every chain, pure black and white make no NaN, the
passes take the view's and the output's sizes, RCAS's sharpness shows.
"""

import dataclasses
import math

import numpy as np
import pytest
from panda3d.core import (
    FrameBufferProperties,
    GraphicsOutput,
    GraphicsPipe,
    Texture,
    WindowProperties,
)

from world_builder.post import (
    BILINEAR,
    FSR1,
    FSR_MODES,
    MIN_SCALE,
    SCALE_PRESETS,
    ULTRA_PERFORMANCE,
    PostChain,
    RenderSettings,
)
from world_builder.post.settings import NATIVE
from world_builder.quality import QualityLevel
from world_builder.settings import WorldSettings


def _render(**changes) -> RenderSettings:
    """Render settings: the view as it is (NATIVE), with *changes*."""
    return dataclasses.replace(NATIVE, **changes)


# ── settings ─────────────────────────────────────────────────────────────


def test_native_draws_the_view_as_it_is():
    settings = NATIVE
    assert settings.scale == 1.0 and settings.msaa == 0
    assert not settings.fxaa and settings.upscaler == BILINEAR
    assert not settings.needs_chain


def test_each_preset_is_an_fsr_mode_with_msaa():
    """ULTRA native with 8x, HIGH (the default) ultra quality with 8x, MID
    quality with 4x, LOW performance with 2x: FSR 1 upscales them all."""
    expected = {
        QualityLevel.ULTRA: (1.0, 8),
        QualityLevel.HIGH: (FSR_MODES["Ultra quality"], 8),
        QualityLevel.MID: (FSR_MODES["Quality"], 4),
        QualityLevel.LOW: (FSR_MODES["Performance"], 2),
    }
    for level, (scale, msaa) in expected.items():
        settings = RenderSettings.preset(level)
        assert (settings.scale, settings.msaa) == (scale, msaa)
        assert settings.fsr and not settings.fxaa_active and settings.needs_chain
        assert RenderSettings.level_of(settings) is level
    assert WorldSettings().render == RenderSettings.preset(QualityLevel.HIGH)


def test_fsr_without_msaa_forces_fxaa():
    fsr = _render(upscaler=FSR1)
    assert fsr.fsr and fsr.fxaa_forced and fsr.fxaa_active
    with_msaa = _render(upscaler=FSR1, msaa=4)
    assert not with_msaa.fxaa_forced and not with_msaa.fxaa_active
    assert _render(upscaler=FSR1, msaa=4, fxaa=True).fxaa_active
    assert not _render(msaa=0).fxaa_forced  # bilinear never forces it


def test_render_size_rounds_each_axis_and_keeps_a_pixel():
    settings = _render(scale=0.67)
    assert settings.render_size((1600, 900)) == (1072, 603)
    assert _render(scale=MIN_SCALE).render_size((1, 1)) == (1, 1)
    assert NATIVE.render_size((1600, 900)) == (1600, 900)


def test_the_fsr_modes_are_within_the_scale_range():
    for scale in FSR_MODES.values():
        assert MIN_SCALE <= scale < 1.0
        _render(scale=scale)  # strict: in range


def test_the_scale_presets_run_from_native_to_ultra_performance():
    """A menu's list, best first: native, AMD's FSR 1 modes (2x at most),
    then ultra performance (3x), the least scale."""
    scales = list(SCALE_PRESETS.values())
    assert scales == sorted(scales, reverse=True)
    assert scales[0] == 1.0 and scales[-1] == ULTRA_PERFORMANCE == MIN_SCALE
    assert scales[1:-1] == list(FSR_MODES.values())
    assert min(FSR_MODES.values()) == 0.5


def test_the_render_section_follows_the_presets_and_is_saved():
    """Scale, MSAA and the upscaler are quality: a preset sets them, a change
    makes the world custom, saved and read back by label. FXAA, the
    sharpening and the heat shimmer are choices, kept by every preset."""
    assert RenderSettings.LEVELLED
    kept = {name for name, k in RenderSettings.knobs() if k.kept}
    assert kept == {"fxaa", "sharpness", "heat_shimmer"}
    world = (
        WorldSettings()
        .with_value("render", "scale", 0.59)
        .with_value("render", "upscaler", "Bilinear")
        .with_value("render", "msaa", "4x")
        .with_value("render", "sharpness", 1.0)
    )
    assert world.render == RenderSettings(
        scale=0.59, upscaler=BILINEAR, msaa=4, sharpness=1.0
    )
    assert world.is_custom()
    # moving to a preset sets the quality, keeps the choices
    low = world.with_level(QualityLevel.LOW).render
    assert low == dataclasses.replace(
        RenderSettings.preset(QualityLevel.LOW), sharpness=1.0
    )
    saved = world.to_dict()
    assert saved["overrides"]["render"] == {
        "scale": 0.59,
        "msaa": "4x",
        "upscaler": "Bilinear",
        "sharpness": 1.0,
    }
    assert WorldSettings.from_dict(saved).render == world.render


def test_out_of_range_render_values_are_clamped_or_refused():
    world = WorldSettings().with_value("render", "scale", 0.1)
    assert world.render.scale == MIN_SCALE
    kept = WorldSettings().render.msaa
    assert WorldSettings().with_value("render", "msaa", 3).render.msaa == kept
    with pytest.raises(ValueError):
        _render(scale=1.5)


def test_only_the_sharpness_applies_live():
    changes = NATIVE.changes(
        _render(scale=0.5, msaa=2, fxaa=True, upscaler=FSR1, sharpness=1.0)
    )
    assert changes == {
        "scale": "rebuild",
        "msaa": "rebuild",
        "fxaa": "rebuild",
        "upscaler": "rebuild",
        "sharpness": "live",
    }


# ── the passes, drawn ────────────────────────────────────────────────────

#: The output's size: odd sizes, so a scale's rounding shows.
OUT = (61, 37)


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


def _view(pixels: np.ndarray, alpha: np.ndarray | None = None) -> Texture:
    """A view's texture from (h, w) grey values 0-1, row 0 at the bottom,
    and its alpha 0-1 (1: no heat)."""
    height, width = pixels.shape
    grey = np.round(np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgra = np.empty((height, width, 4), np.uint8)
    bgra[..., :3] = grey[..., None]
    bgra[..., 3] = 255
    if alpha is not None:
        bgra[..., 3] = np.round(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
    texture = Texture("view")
    texture.setup_2d_texture(width, height, Texture.T_unsigned_byte, Texture.F_rgba8)
    texture.set_ram_image(bgra.tobytes())
    from world_builder.utils.panda import render_target

    template = render_target("filters")
    texture.set_minfilter(template.get_minfilter())
    texture.set_magfilter(template.get_magfilter())
    return texture


class _Target:
    """An offscreen output standing for the game's window, read back."""

    def __init__(self, window, size=OUT):
        props = FrameBufferProperties()
        props.set_rgba_bits(8, 8, 8, 8)
        self.engine = window.graphicsEngine
        self.output = self.engine.make_output(
            window.pipe,
            "post_target",
            0,
            props,
            WindowProperties.size(*size),
            GraphicsPipe.BF_refuse_window | GraphicsPipe.BF_resizeable,
            window.win.get_gsg(),
            window.win,
        )
        assert self.output is not None
        # Red where the chain would leave a pixel undrawn.
        self.output.set_clear_color_active(True)
        self.output.set_clear_color((1, 0, 0, 1))
        self.texture = Texture("post_target")
        self.output.add_render_texture(self.texture, GraphicsOutput.RTM_copy_ram)

    def draw(self) -> np.ndarray:
        """:returns: (h, w, 3) RGB 0-1, row 0 at the bottom"""
        self.engine.render_frame()
        self.engine.render_frame()
        width, height = self.output.get_x_size(), self.output.get_y_size()
        raw = np.frombuffer(self.texture.get_ram_image_as("RGB"), np.uint8)
        return raw.reshape(height, width, 3).astype(np.float64) / 255.0

    def destroy(self):
        self.engine.remove_window(self.output)


@pytest.fixture
def target(window):
    made = _Target(window)
    yield made
    made.destroy()


def _chain(window, target, settings, pixels, alpha=None):
    size = settings.render_size(OUT)
    assert pixels.shape == (size[1], size[0])
    return PostChain(
        window.graphicsEngine,
        target.output,
        _view(pixels, alpha),
        settings,
        size,
        buffer_sort=-10,
    )


CHAINS = {
    "copy": NATIVE,
    "bilinear": _render(scale=0.67),
    "fxaa": _render(scale=0.67, fxaa=True),
    "fsr_forced_fxaa": _render(scale=0.67, upscaler=FSR1),
    "fsr_over_msaa": _render(scale=0.5, upscaler=FSR1, msaa=4),
    "fsr_native": _render(upscaler=FSR1),
    "fsr_ultra_performance": _render(scale=ULTRA_PERFORMANCE, upscaler=FSR1),
}


@pytest.mark.parametrize("name", list(CHAINS))
def test_a_flat_view_stays_flat(window, target, name):
    """Every chain compiles, covers its region and keeps a flat grey (the
    kernels' weights sum to one; RCAS has nothing to sharpen)."""
    settings = CHAINS[name]
    width, height = settings.render_size(OUT)
    chain = _chain(window, target, settings, np.full((height, width), 0.5))
    try:
        image = target.draw()
    finally:
        chain.destroy()
    assert np.all(np.abs(image - 128 / 255) <= 1.5 / 255), name


@pytest.mark.parametrize(
    "name", ["fsr_forced_fxaa", "fsr_over_msaa", "fsr_native", "fsr_ultra_performance"]
)
def test_pure_black_and_white_make_no_nan(window, target, name):
    """FSR 1's reciprocals over a black or a white neighbourhood (0 / 0
    unguarded): the flat parts stay exactly black and white, the edge
    between them in [0, 1] and monotonic across it."""
    settings = CHAINS[name]
    width, height = settings.render_size(OUT)
    pixels = np.zeros((height, width))
    pixels[:, width // 2 :] = 1.0
    chain = _chain(window, target, settings, pixels)
    try:
        image = target.draw()[..., 0]
    finally:
        chain.destroy()
    assert np.all(image[:, : OUT[0] // 4] == 0.0)
    assert np.all(image[:, -OUT[0] // 4 :] == 1.0)
    row = image[OUT[1] // 2]
    assert np.all(np.diff(row) >= -1.0 / 255.0)  # deringed: no overshoot


def test_the_passes_take_the_view_and_output_sizes(window, target):
    settings = _render(scale=0.67, upscaler=FSR1)
    size = settings.render_size(OUT)
    chain = _chain(window, target, settings, np.full((size[1], size[0]), 0.5))
    try:
        fxaa, easu = chain.buffers()
        assert (fxaa.get_x_size(), fxaa.get_y_size()) == size
        assert (easu.get_x_size(), easu.get_y_size()) == OUT
        assert chain.output_size == OUT
        assert chain.describe() == (
            f"{size[0]}x{size[1]} -> {OUT[0]}x{OUT[1]} | "
            "FXAA (forced) -> EASU -> RCAS 0.10"
        )
        # A new output size: the EASU pass follows the region, the FXAA one
        # the view.
        target.output.set_size(80, 45)
        smaller = (50, 30)
        chain.resize(smaller)
        assert chain.output_size == (80, 45)
        assert (fxaa.get_x_size(), fxaa.get_y_size()) == smaller
        assert (easu.get_x_size(), easu.get_y_size()) == (80, 45)
    finally:
        chain.destroy()


def test_destroy_removes_the_region_and_the_buffers(window, target):
    engine = window.graphicsEngine
    engine.render_frame()  # new outputs are counted from the next frame
    windows = engine.get_num_windows()
    regions = target.output.get_num_display_regions()
    settings = _render(scale=0.5, upscaler=FSR1)
    size = settings.render_size(OUT)
    chain = _chain(window, target, settings, np.full((size[1], size[0]), 0.5))
    engine.render_frame()
    assert engine.get_num_windows() == windows + 2
    assert target.output.get_num_display_regions() == regions + 1
    chain.destroy()
    engine.render_frame()
    assert engine.get_num_windows() == windows
    assert target.output.get_num_display_regions() == regions


@pytest.mark.parametrize("name", ["copy", "bilinear", "fxaa"])
def test_bilinear_draws_straight_into_the_region(window, target, name):
    """No intermediate pass: the copy or FXAA samples the view itself."""
    settings = CHAINS[name]
    width, height = settings.render_size(OUT)
    chain = _chain(window, target, settings, np.full((height, width), 0.5))
    try:
        assert chain.passes == 0
    finally:
        chain.destroy()


def _stripes(width: int, height: int) -> np.ndarray:
    """Soft vertical stripes: edges for RCAS to sharpen, no clipping."""
    x = np.arange(width)
    row = 0.5 + 0.3 * np.sin(2.0 * math.pi * x / 6.0)
    return np.tile(row, (height, 1))


def test_rcas_sharpness_shows_and_applies_live(window, target):
    """Sharper (fewer stops) means more contrast; set_sharpness changes the
    drawn image without a rebuild."""
    settings = _render(scale=0.5, upscaler=FSR1, msaa=4, sharpness=2.0)
    width, height = settings.render_size(OUT)
    chain = _chain(window, target, settings, _stripes(width, height))
    try:
        soft = target.draw()[..., 0]
        chain.set_sharpness(0.0)
        sharp = target.draw()[..., 0]
    finally:
        chain.destroy()
    inner = (slice(4, -4), slice(4, -4))
    assert sharp[inner].std() > soft[inner].std() * 1.02
    assert chain.settings.sharpness == 0.0


def _valid_size(texture) -> tuple[int, int]:
    """A render target's drawn size: its size times its tex scale (the GSG
    may pad it to powers of two)."""
    sx, sy = texture.get_tex_scale()
    return round(texture.get_x_size() * sx), round(texture.get_y_size() * sy)


@pytest.mark.parametrize("name", ["bilinear", "fxaa", "fsr_forced_fxaa"])
def test_a_chain_can_end_in_a_texture(window, name):
    """Given an output size (a mirror's card on screen), the chain ends in a
    texture of that size instead of a region, a flat view still flat in it;
    resize follows a new size; destroy removes every buffer."""
    engine = window.graphicsEngine
    engine.render_frame()
    windows = engine.get_num_windows()
    regions = window.win.get_num_display_regions()
    settings = CHAINS[name]
    width, height = settings.render_size(OUT)
    chain = PostChain(
        engine,
        window.win,
        _view(np.full((height, width), 0.5)),
        settings,
        (width, height),
        buffer_sort=-50,
        output_size=OUT,
    )
    try:
        assert chain.region is None and chain.output_size == OUT
        assert window.win.get_num_display_regions() == regions
        engine.render_frame()
        engine.render_frame()
        assert engine.get_num_windows() == windows + chain.passes + 1
        texture = chain.texture
        assert engine.extract_texture_data(texture, window.win.get_gsg())
        assert _valid_size(texture) == OUT  # the rest padding, maybe
        raw = np.frombuffer(texture.get_ram_image_as("RGB"), np.uint8)
        image = raw.reshape(texture.get_y_size(), texture.get_x_size(), 3)
        valid = image[: OUT[1], : OUT[0]].astype(int)
        assert np.all(np.abs(valid - 128) <= 1), name
        chain.resize((width, height), (40, 20))
        assert chain.output_size == (40, 20)
        engine.render_frame()
        assert _valid_size(chain.texture) == (40, 20)
    finally:
        chain.destroy()
    engine.render_frame()
    assert engine.get_num_windows() == windows


def test_set_active_stops_and_restarts_every_pass(window):
    """A hidden view (a game's mirror): no buffer of the chain draws."""
    engine = window.graphicsEngine
    settings = CHAINS["fsr_forced_fxaa"]
    width, height = settings.render_size(OUT)
    chain = PostChain(
        engine,
        window.win,
        _view(np.full((height, width), 0.5)),
        settings,
        (width, height),
        buffer_sort=-50,
        output_size=OUT,
    )
    try:
        engine.render_frame()
        buffers = [*chain.buffers(), chain._out.buffer]
        assert len(buffers) == 3 and all(b.is_active() for b in buffers)
        chain.set_active(False)
        assert not any(b.is_active() for b in buffers)
        chain.set_active(True)
        assert all(b.is_active() for b in buffers)
    finally:
        chain.destroy()


# ── the heat shimmer ─────────────────────────────────────────────────────


def test_the_heat_shimmer_is_a_live_render_choice():
    assert NATIVE.heat_shimmer
    assert NATIVE.changes(_render(heat_shimmer=False)) == {"heat_shimmer": "live"}


def _settled(target, chain) -> np.ndarray:
    """A frame drawn once the new pass's texture exists, its padding read
    (the per-frame update the depth camera runs)."""
    target.engine.render_frame()
    chain.update()
    return target.draw()


def _checks(width: int, height: int) -> np.ndarray:
    """A 2-pixel black and white checkerboard: any shift shows."""
    y, x = np.mgrid[0:height, 0:width]
    return (((x // 2) + (y // 2)) % 2).astype(np.float64)


def _heat_image(window, chain) -> np.ndarray:
    """:returns: (h, w, 4) the heat pass's output read back, 0-1"""
    from panda3d.core import GraphicsOutput

    texture = Texture("heat_readback")
    chain._heat.buffer.add_render_texture(texture, GraphicsOutput.RTM_copy_ram)
    window.graphicsEngine.render_frame()
    window.graphicsEngine.render_frame()
    raw = np.frombuffer(texture.get_ram_image_as("RGBA"), np.uint8)
    return raw.reshape(texture.get_y_size(), texture.get_x_size(), 4) / 255.0


@pytest.mark.parametrize("name", ["copy", "fxaa", "fsr_forced_fxaa", "fsr_native"])
def test_the_shimmer_moves_only_hot_pixels(window, target, name):
    """The heat pass goes first, at the view's size: where the view's alpha
    is 1 (no heat) it copies the view exactly, where it is 0 the pixels
    move; switched off, its pass goes. (The passes after it read a padded
    texture, as they read the scene buffer's, so the chain's output is
    compared with the pass on both times.)"""
    settings = CHAINS[name]
    width, height = settings.render_size(OUT)
    pixels = _checks(width, height)
    cold = np.ones((height, width))
    hot = cold.copy()
    hot[:, width // 2 :] = 0.0  # the right half is hot
    strength = 6.0 * 1440.0 / height
    images = []
    for alpha in (cold, hot):
        chain = _chain(window, target, settings, pixels, alpha)
        try:
            target.engine.render_frame()  # the chain's buffers made
            windows = target.engine.get_num_windows()
            chain.set_heat(strength, 0.0, 1.0, 3.7)
            assert chain.heat
            assert chain.describe().split(" | ")[1].startswith("heat -> ")
            images.append(_settled(target, chain))
            assert target.engine.get_num_windows() == windows + 1
            heat = _heat_image(window, chain)[:height, :width]
            if alpha is cold:
                assert np.array_equal(heat[..., 0], pixels)  # copied as it is
            assert np.all(heat[..., 3] == 1.0)
            chain.set_heat(0.0)  # off: the pass removed, the view read again
            assert not chain.heat
            target.engine.render_frame()
            assert target.engine.get_num_windows() == windows
        finally:
            chain.destroy()
    plain, shimmered = images
    left = slice(0, OUT[0] // 3)
    right = slice(OUT[0] - OUT[0] // 3, OUT[0])
    assert np.array_equal(shimmered[:, left], plain[:, left])
    assert np.abs(shimmered[:, right] - plain[:, right]).max() > 0.25
    assert np.isfinite(shimmered).all()


def test_hot_air_rises(window, target):
    """A pixel above the heat shimmers (the rise), one below it does not."""
    settings = CHAINS["copy"]
    width, height = settings.render_size(OUT)
    pixels = _checks(width, height)
    alpha = np.ones((height, width))
    band = slice(height // 2 - 2, height // 2 + 2)
    alpha[band] = 0.0  # a hot band across the middle (row 0 at the bottom)
    chain = _chain(window, target, settings, pixels, np.ones((height, width)))
    try:
        plain = target.draw()
    finally:
        chain.destroy()
    chain = _chain(window, target, settings, pixels, alpha)
    try:
        chain.set_heat(6.0 * 1440.0 / height, 10.0 * 1440.0 / height, 1.0, 1.0)
        image = target.draw()
    finally:
        chain.destroy()
    moved = np.abs(image - plain).max(axis=(1, 2)) > 0.1
    top = band.stop
    assert moved[top : top + 6].any()  # above the band
    assert not moved[: band.start - 1].any()  # under it


def test_the_depth_camera_keeps_the_shimmer_across_a_new_chain(window):
    """ReversedDepthCamera.set_heat reaches its chain, a rebuilt one, and
    stops where the render settings turn it off."""
    from world_builder.depth import ReversedDepthCamera

    depth = ReversedDepthCamera(window, render=_render(scale=0.5))
    try:
        depth.set_heat(3.0, 40.0, 1.0, 2.0)
        assert depth.chain.heat
        depth.set_settings(_render(scale=0.75))  # a new chain
        assert depth.chain.heat
        depth.set_settings(_render(scale=0.75, heat_shimmer=False))
        assert not depth.chain.heat
        depth.set_settings(_render(scale=0.75))
        assert depth.chain.heat
        depth.set_heat(0.0)
        assert not depth.chain.heat
    finally:
        depth.destroy()
