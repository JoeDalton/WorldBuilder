"""
A lava sea (world_builder.ocean.lava): its look, a body's ``lava`` in a world
file (it gives the body its sea, as ``ocean`` does; not both), and the
terrain's lava shader on the GPU.
"""

from dataclasses import replace

import numpy as np
import pytest

from world_builder.config import ConfigError, load_yaml, parse_yaml, to_config
from world_builder.magma import MagmaLook, MagmaScale
from world_builder.ocean.lava import HeatShimmer, LavaLook, LavaSurface
from world_builder.world import BodyLook
from world_builder.world_file import WORLDS_PATH, parse_world, world_to_yaml

VOLCANIC = load_yaml(WORLDS_PATH / "volcanic.yaml")
LAVA = VOLCANIC["lava"]


def _body(**keys) -> dict:
    body = load_yaml(WORLDS_PATH / "moon.yaml")
    body.pop("mass_kg", None)
    body.pop("density_kg_m3", None)
    return {"name": "m", "position_m": [0.0, 0.0, 0.0], "mass_kg": 1.0, **body, **keys}


def _look(**changes) -> LavaLook:
    magma = MagmaLook(
        (650.0, 1450.0), 1.0, (MagmaScale(300.0, 1.0, 180.0),), 2.0, 10.0, 5
    )
    look = LavaLook(magma, 2.5, (0.05, 0.05, 0.05), 0.7, (1.2, 0.25, 0.05), 40.0)
    return replace(look, **changes)


def test_lava_gives_a_body_its_sea_and_reads_back():
    body = parse_world({"bodies": [_body(lava=LAVA)]}).bodies[0]
    assert body.spec.has_ocean
    assert body.ocean is None
    assert body.lava.magma.contrast == 1.0
    written = parse_yaml(world_to_yaml(parse_world({"bodies": [_body(lava=LAVA)]})))
    again = parse_world(written).bodies[0]
    assert again.lava == body.lava and again.spec.has_ocean


def test_a_body_without_lava_does_not_write_it():
    written = parse_yaml(world_to_yaml(parse_world({"bodies": [_body()]})))
    assert "lava" not in written["bodies"][0]
    assert parse_world(written).bodies[0].spec.has_ocean is False


def test_water_and_lava_together_are_refused():
    ocean = load_yaml(WORLDS_PATH / "planet.yaml")["ocean"]
    with pytest.raises(ConfigError, match="not both"):
        parse_world({"bodies": [_body(lava=LAVA, ocean=ocean)]})


def test_a_lava_block_needs_every_key():
    lava = {k: v for k, v in LAVA.items() if k != "emission_gain"}
    with pytest.raises(ConfigError, match="lava.emission_gain: is required"):
        parse_world({"bodies": [_body(lava=lava)]})


def test_lava_needs_terrain():
    with pytest.raises(ValueError, match="lava needs terrain"):
        BodyLook("star", None, radius_m=1.0, mass_kg=1.0, lava=_look())


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"emission_gain": -1.0}, "emission_gain"),
        ({"crust_roughness": 1.5}, "crust_roughness"),
        ({"crust_albedo": (0.1, -0.1, 0.1)}, "crust_albedo"),
        ({"shore_glow": (1.0, 1.0)}, "shore_glow"),
        ({"shore_glow_height_m": 0.0}, "shore_glow_height_m"),
    ],
)
def test_a_bad_look_says_what(changes, message):
    with pytest.raises(ValueError, match=message):
        _look(**changes)


def test_the_volcanic_planet_s_lava_is_physical():
    """Its crust is black where cool (contrast 1), its scales in metres."""
    body = parse_world(WORLDS_PATH / "solar_system.yaml")
    volcanic = next(b for b in body.bodies if b.name == "volcanic")
    assert volcanic.lava.magma.contrast == 1.0
    assert volcanic.ocean is None and volcanic.spec.has_ocean
    assert to_config(volcanic.lava)["emission_gain"] > 1.0


SHIMMER = HeatShimmer(2.5, 3000.0, 60.0, 1.5)


def test_the_heat_shimmer_is_optional_and_reads_back():
    assert "heat_shimmer" in LAVA
    body = parse_world({"bodies": [_body(lava=LAVA)]}).bodies[0]
    assert body.lava.heat_shimmer == HeatShimmer(**LAVA["heat_shimmer"])
    still = {k: v for k, v in LAVA.items() if k != "heat_shimmer"}
    body = parse_world({"bodies": [_body(lava=still)]}).bodies[0]
    assert body.lava.heat_shimmer is None
    written = parse_yaml(world_to_yaml(parse_world({"bodies": [_body(lava=still)]})))
    assert "heat_shimmer" not in written["bodies"][0]["lava"]
    broken = {
        **LAVA,
        "heat_shimmer": {k: v for k, v in LAVA["heat_shimmer"].items() if k != "speed"},
    }
    with pytest.raises(ConfigError, match="heat_shimmer.speed: is required"):
        parse_world({"bodies": [_body(lava=broken)]})


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"strength_px": 0.0}, "strength_px"),
        ({"max_distance_m": -1.0}, "max_distance_m"),
        ({"rise_px": -1.0}, "rise_px"),
        ({"speed": -0.5}, "speed"),
    ],
)
def test_a_bad_shimmer_says_what(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(SHIMMER, **changes)


def test_the_shimmer_is_seen_low_and_gone_high():
    surface = LavaSurface.__new__(LavaSurface)
    surface.look = _look(heat_shimmer=SHIMMER)
    assert surface.heat_reach(-50.0) == 1.0
    assert surface.heat_reach(SHIMMER.max_distance_m) == 1.0
    assert surface.heat_reach(1.5 * SHIMMER.max_distance_m) == pytest.approx(0.5)
    assert surface.heat_reach(2.0 * SHIMMER.max_distance_m) == 0.0
    surface.look = _look()
    assert surface.heat_reach(0.0) == 0.0


# ── the GPU ────────────────────────────────────────────────────────────────────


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


def test_the_lava_shader_compiles(window):
    """A lava planet's terrain draws with terrain_lava.frag (compiled, its
    inputs bound); without the lava it is water again."""
    from timing import unbudgeted

    from world_builder.ocean.lava import LavaSurface
    from world_builder.terrain.chart import TangentFrame
    from world_builder.terrain.terrain import Terrain, TerrainSettings, _shader
    from world_builder.terrain.workers import ChunkExecutor
    from world_builder.world_file import load_planet

    spec = load_planet("volcanic").resolved()
    executor = ChunkExecutor(backend="inline", inline_budget=64)
    terrain = Terrain(
        window.render,
        spec,
        executor=executor,
        settings=unbudgeted(TerrainSettings(min_level=5)),
    )
    lava = LavaSurface(terrain, _look(), clock=lambda: 12.0, exposure=0.9)
    try:
        assert terrain.liquid_kind == 2
        camera = TangentFrame.at(0.0, 0.0).up * (terrain.radius + 300e3)
        window.camera.set_pos(0.0, 0.0, 0.0)
        for _ in range(30):
            terrain.update(camera)
            window.graphicsEngine.render_frame()
        shader = _shader("terrain_lava.frag")
        assert not shader.get_error_flag()
        assert np.isfinite(lava.binding.origins).all()
    finally:
        lava.destroy()
        assert terrain.liquid_kind == 1
        terrain.destroy()
        executor.shutdown()


def test_the_lava_s_heat_spreads_on_its_planet():
    """The look's heat range and mean are measured on the planet's sphere
    (metres): a patch of the sea is dark crust and glowing cracks, about 1
    bright on average. On a unit sphere its 300 m features would not vary,
    and the heat clipped to its hottest: a flat white sea."""
    from world_builder import magma

    look = parse_world({"bodies": [_body(lava=LAVA)]}).bodies[0].lava.magma
    xs = np.linspace(-1000.0, 1000.0, 120)
    x, y = np.meshgrid(xs, xs)
    p = np.stack([x, y, np.full_like(x, 6e5)], axis=-1)
    unit = magma.MagmaInputs(look)
    h, _ = magma.heat(p, p, 1.0, 3, 0.0, unit)
    assert np.percentile(h, 5) > 0.99  # the bug: all at the hot end
    planet = magma.MagmaInputs(look, 6e5)
    h, column = magma.heat(p, p, 1.0, 3, 0.0, planet)
    low, mid, high = np.percentile(h, [5, 50, 95])
    assert low < 0.35 < mid < 0.7 < high
    light = magma.light(h, column, 3, planet) @ magma.LUMINANCE
    assert np.median(light) < 0.3 < 2.0 < np.percentile(light, 95)
    assert 0.5 < light.mean() < 1.5
    with pytest.raises(ValueError, match="radius"):
        magma.MagmaInputs(look, 0.0)


def test_the_far_lava_shows_the_near_lava_s_mean_colour():
    """The tonemap is not linear: a faded (flat) lava, its mean heat
    everywhere, was the tonemap of the mean, yellower and brighter on screen
    than a textured patch's black crust and saturated cracks. With the
    light's factor before the tonemap (`shown`) the table keeps what the
    screen emits the same on average, near and far, blue included (the hot
    cracks' white)."""
    from world_builder import magma
    from world_builder.ocean.ocean import aces_tonemap

    data = load_yaml(WORLDS_PATH / "volcanic.yaml")
    look = parse_world({"bodies": [_body(lava=data["lava"])]}).bodies[0].lava
    shown = look.emission_gain * 0.9
    inputs = magma.MagmaInputs(look.magma, 6e5, shown)
    sizes = [s.size_radii for s in look.magma.scales]
    rng = np.random.default_rng(3)
    n = rng.normal(size=(20000, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]

    def emitted(footprint):
        h, column = magma.heat(n * 6e5, n, footprint, 3, 7.0, inputs)
        light = magma.light(h, column, 3, inputs)
        return (aces_tonemap((shown * light).T, 1.0).T ** 2.2).mean(axis=0)

    near = emitted(min(sizes) / 8)
    np.testing.assert_allclose(emitted(10 * max(sizes)), near, rtol=0.05)
    assert near[2] > 0.1 * near[0]  # the white of the hot cracks
    # Without it, the far lava is the yellower tonemap of the mean
    plain = magma.MagmaInputs(look.magma, 6e5)
    h, column = magma.heat(n[:1] * 6e5, n[:1], 10 * max(sizes), 3, 7.0, plain)
    flat = aces_tonemap((shown * magma.light(h, column, 3, plain)).T, 1.0).T[0] ** 2.2
    assert flat[1] / flat[0] > 1.3 * near[1] / near[0]  # 0.59 against 0.41
    with pytest.raises(ValueError, match="shown"):
        magma.MagmaInputs(look.magma, 6e5, 0.0)
