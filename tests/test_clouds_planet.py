"""
Unit tests for a planet's clouds as one part (world_builder.clouds.planet):
the rule its layers must keep, the volume driven through it, and the
weather's cirrus in the march's high layer
(``GeneraSpec.cirrus_weather``). The march
itself: test_clouds_march.py; the high layer: test_clouds_high.py.
"""

import numpy as np
import pytest
from cloud_fixtures import convective_only

from world_builder.atmosphere import AtmosphereParams, Atmospheres
from world_builder.clouds.cloud import CloudSettings
from world_builder.clouds.genera import HIGH_SLAB
from world_builder.clouds.march import HIGH_MASK_SHIFT, CloudMarch
from world_builder.clouds.planet import PlanetClouds, check_layers
from world_builder.clouds.weather import WeatherSpec
from world_builder.terrain.planet import PlanetSpec
from world_builder.terrain.workers import ChunkExecutor
from world_builder.utils.chart import TangentFrame
from world_builder.world_file import load_planet

R = 600e3


@pytest.mark.parametrize(
    "altitude,air_top,message",
    [
        # The convective clouds' slab (8.3 km deep) through the high layer's
        # base (11 km)
        (5000.0, None, "above the clouds"),
        (2200.0, 12000.0, "inside the air"),
    ],
)
def test_the_cirrus_must_lie_above_the_volume_and_inside_the_air(
    altitude, air_top, message
):
    with pytest.raises(ValueError, match=message):
        check_layers(_genera(cirrus_weather=True), altitude, air_top)


def test_layers_that_fit_pass():
    check_layers(_genera(cirrus_weather=True), 2200.0, 60e3)
    check_layers(_genera(high=()), 2200.0, 1000.0)  # no high layer to check


def _genera(**changes):
    weather = WeatherSpec(PlanetSpec(name="clouds", radius_m=R))
    return convective_only(weather, **changes)


@pytest.fixture
def executor():
    made = ChunkExecutor(backend="inline", inline_budget=64)
    yield made
    made.shutdown()


def _clouds(showbase, executor, cirrus=False, weather_seed=11, **kwargs):
    weather = WeatherSpec(load_planet("forest"), seed=weather_seed)
    return PlanetClouds(
        showbase.render,
        R,
        executor,
        convective_only(weather, cirrus_weather=cirrus),
        altitude_m=2200.0,
        settings=CloudSettings(octave_bands=2),
        **kwargs,
    )


def test_the_air_bounds_the_cirrus_before_anything_is_built(showbase, executor):
    atmospheres = Atmospheres()
    index = atmospheres.add(R, AtmosphereParams(height_m=8500.0))
    before = showbase.render.get_num_children()
    with pytest.raises(ValueError, match="inside the air"):
        _clouds(
            showbase,
            executor,
            atmospheres=atmospheres,
            atmosphere=index,
            cirrus=True,
        )
    assert showbase.render.get_num_children() == before


def test_no_cirrus_is_the_volume_alone(showbase, executor):
    clouds = _clouds(showbase, executor)
    try:
        assert isinstance(clouds.volume, CloudMarch)
        assert clouds.volume.root.get_parent() == clouds.root
        assert clouds.volume.high_genera == []
        assert clouds.high_slab is None
        band = clouds.volume.sky_bands[-1]
        assert clouds.top_radius == pytest.approx(R + band[0] + band[1])
    finally:
        clouds.remove()


def test_the_cirrus_is_the_marchs_high_layer(showbase, executor):
    """The weather's cirrus (GeneraSpec.cirrus_weather) over the convective
    genus alone is the march's high layer, on the clouds' own weather; the C
    key's toggle is its bit of uGenusMask."""
    clouds = _clouds(showbase, executor, cirrus=True, weather_seed=5)
    try:
        march = clouds.volume
        assert march.genus_names == ["convective"]
        assert march.high_genera[0] == "cirrus"  # the weather's cirrostratus too
        assert clouds.high_slab == HIGH_SLAB
        assert clouds.top_radius == pytest.approx(R + sum(HIGH_SLAB))
        assert march._high_spec.weather is clouds.weather
        assert march._high_spec.cirrus_weather
        assert clouds.genus_visible("cirrus")
        everything = march._genus_mask[0]
        clouds.set_genus_visible("cirrus", False)
        assert not clouds.genus_visible("cirrus")
        assert march._genus_mask[0] == everything & ~(1 << HIGH_MASK_SHIFT)
        assert clouds.genus_visible(0)  # the low clouds untouched
        clouds.set_genus_visible("cirrus", True)
        assert march._genus_mask[0] == everything
    finally:
        clouds.remove()


def test_the_volume_is_driven_through_it(showbase, executor):
    clouds = _clouds(showbase, executor, cirrus=True)
    try:
        volume = clouds.volume
        clouds.set_sun((0.0, 0.0, 2.0))
        assert tuple(volume._sun[0]) == (0.0, 0.0, 1.0)
        clouds.set_sky_light(0.7)
        assert volume._sky_light == 0.7
        # The volume takes the pixel angle at its scale
        clouds.set_pixel_angle(0.001, volume_scale=2.0)
        assert volume._pixel_angle == pytest.approx(0.002)
        reflected = CloudSettings(octave_bands=2, reflected=False)
        clouds.set_settings(reflected)
        assert clouds.settings is reflected and volume.settings is reflected
        camera = TangentFrame.at(20.0, 40.0).up * (R + 1000.0)
        for _ in range(4):
            clouds.update(camera)
        assert clouds.stats == volume.stats
        # Drawn camera-relative: the planet's centre less the camera
        np.testing.assert_allclose(
            volume.deck.get_pos(showbase.render), -camera, atol=1.0
        )
    finally:
        clouds.remove()
    assert clouds.root.is_empty()


# ── tiers: near (the march, its light volume and shadow maps) or far (the
# decks alone, those freed) ──────────────────────────────────────────────────

GROUND = np.array([0.0, 0.0, R + 3000.0])
SUN = np.array([0.3, 0.2, 0.9]) / np.linalg.norm([0.3, 0.2, 0.9])
LIGHT_TILE, MAP_SIZE = 8, 256


@pytest.fixture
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


@pytest.fixture
def tiered(window, executor):
    """A planet's clouds as World makes them: on the view's depth camera,
    with their light volume and shadow maps (World's Body owns them) adopted,
    the set-up done."""
    from world_builder.clouds.light_volume import CloudLightVolumes
    from world_builder.clouds.shadow_map import CloudShadowMaps
    from world_builder.depth import ReversedDepthCamera

    clouds = _clouds(window, executor)
    depth = ReversedDepthCamera(window, near=1.0)
    clouds.use_depth_camera(window, depth)
    light = CloudLightVolumes(window.win, clouds, LIGHT_TILE, per_frame=8)
    maps = CloudShadowMaps(window.win, clouds, MAP_SIZE)
    clouds.bind_maps(maps.bind)
    clouds.bind_maps(light.bind)
    clouds.adopt(light, maps)
    clouds.set_shadow_sizes(LIGHT_TILE, MAP_SIZE)
    clouds.volume._finish()
    yield clouds, depth, light, maps
    clouds.remove()
    light.destroy()
    maps.destroy()
    depth.destroy()


def _frames(window, tiered, count, camera=GROUND):
    """*count* frames as World runs them: the light volume and the maps
    updated for a near body alone."""
    clouds, depth, light, maps = tiered
    for _ in range(count):
        depth.update(5.0e6)
        clouds.update(camera)
        if clouds.tier == "near":
            light.update(camera, SUN)
            maps.update(camera, SUN, 8)
        window.graphicsEngine.render_frame()


def _until(window, tiered, done, limit=400):
    frames = 0
    while not done():
        _frames(window, tiered, 1)
        frames += 1
        assert frames < limit
    return frames


def _freed(window, tiered):
    clouds = tiered[0]
    _frames(window, tiered, 3)
    clouds.set_tier(False)
    _until(window, tiered, lambda: tiered[3].pair is None)


def test_far_frees_the_march_volume_and_maps(window, tiered):
    clouds, _, light, maps = tiered
    _frames(window, tiered, 3)
    assert clouds.volume._layers and light.volume is not None and maps.pair
    clouds.set_tier(False)
    assert clouds.tier == "far" and not clouds.ready
    _frames(window, tiered, 1)
    # The decks fade in first: nothing freed while the march still shows
    assert clouds.volume._layers
    assert 0.0 < clouds.deck_fade < 1.0
    _until(window, tiered, lambda: maps.pair is None)
    assert clouds.deck_fade == 1.0
    assert clouds.volume._layers == []
    assert light.volume is None
    assert maps.pair is None


def test_near_rebuilds_and_reports_ready(window, tiered):
    clouds, _, light, maps = tiered
    _freed(window, tiered)
    clouds.set_tier(True)
    assert clouds.tier == "near" and not clouds.ready
    _until(window, tiered, lambda: clouds.ready)
    assert light.tile == LIGHT_TILE and maps.size == MAP_SIZE  # the settings'
    (layer,) = clouds.volume._layers
    assert light.volume.front is not None
    assert all(m.drawn is not None for m in maps.pair)
    # At the ground the march alone, once faded in
    _until(window, tiered, lambda: clouds.deck_fade == 0.0)
    assert layer.active


def test_going_near_spreads_its_work_over_frames(window, tiered):
    """A handover's frame spike (the handover flight: 8.2 ms against a p95
    of 5 ms at HIGH): going near makes the shadow maps one frame, the light
    volume the next, and only then starts the march's warm-up stages, each
    in a frame of its own (and its first draw: the GL buffers made then)."""
    clouds, _, light, maps = tiered
    _freed(window, tiered)
    clouds.set_tier(True)
    assert maps.size == 0 and light.tile == 0  # nothing made in set_tier
    _frames(window, tiered, 1)
    assert maps.size == MAP_SIZE and light.tile == 0
    assert clouds.volume._build is None and not clouds.volume._layers
    _frames(window, tiered, 1)
    assert light.tile == LIGHT_TILE
    assert clouds.volume._build is None and not clouds.volume._layers
    assert not clouds.ready
    _frames(window, tiered, 1)
    assert clouds.volume._layers or clouds.volume._build is not None
    _until(window, tiered, lambda: clouds.ready)


def _at_footprint(clouds, footprint):
    """The camera straight over the clouds where their footprint is
    *footprint* (linear in the height over the slab's top)."""
    volume = clouds.volume
    top = volume.sky_bands[-1][0] + volume.sky_bands[-1][1]
    pixel = float(volume._inputs["uPixelAngle"])
    height = footprint * volume.feature / pixel
    camera = volume.position + np.array([0.0, 0.0, volume.radius + top + height])
    assert clouds.footprint(camera) == pytest.approx(footprint, rel=1e-6)
    return camera


def test_a_flight_runs_the_footprint_fade_and_warms_before_it(window, tiered):
    """World's choice (``World._choose_cloud_tiers``, the real one) over a
    body flown out and back: flying out, the body is still near at
    footprint 0.8, half-way through the footprint fade, and is released
    only past 1.2 x ``march_warm`` (the fade at 1 by then: the freeing
    unseen); flying in, it is near and ready before the footprint drops
    under ``deck_fade_end`` (the march warmed while the decks draw alone)."""
    from types import SimpleNamespace as NS

    from world_builder.clouds.tiers import TierChooser
    from world_builder.world import World

    clouds = tiered[0]
    settings = clouds.settings
    now = [0.0]
    world = NS(
        bodies=[NS(clouds=clouds)],
        _forced_tiers={},
        _cloud_tiers=TierChooser(settings.march_warm),
        settings=NS(clouds=settings),
        _tier_clock=lambda: now[0],
    )

    def fly(footprint, frames=1):
        camera = _at_footprint(clouds, footprint)
        for _ in range(frames):
            now[0] += 1.0 / 60.0
            World._choose_cloud_tiers(world, camera)
            _frames(window, tiered, 1, camera)

    fly(0.1)
    _until(window, tiered, lambda: clouds.ready and clouds.deck_fade == 0.0)
    for footprint in np.linspace(0.1, 0.8, 30):
        fly(footprint)
    fly(0.8, 30)
    assert clouds.tier == "near"
    assert 0.0 < clouds.deck_fade < 1.0
    release = 1.2 * settings.march_warm
    fly(0.98 * release, 30)
    assert clouds.tier == "near" and clouds.deck_fade == 1.0
    fly(1.02 * release)
    assert clouds.tier == "far"
    # Flying in
    fly(3.0 * release, 40)
    assert clouds.tier == "far"
    fly(0.99 * settings.march_warm)
    assert clouds.tier == "near" and not clouds.ready
    frames = 0
    while not clouds.ready:
        fly(0.99 * settings.march_warm)
        frames += 1
        assert frames < 400
    assert clouds.footprint(_at_footprint(clouds, 0.99 * settings.march_warm)) > (
        settings.deck_fade_end
    )
    assert clouds.deck_fade == 1.0  # the decks alone until the fade's end
    fly(0.8, 30)
    assert 0.0 < clouds.deck_fade < 1.0


def test_teleport_keeps_the_deck_until_warm(window, tiered):
    clouds = tiered[0]
    _freed(window, tiered)
    clouds.set_tier(True)  # at the ground straight away: footprint 0
    while not clouds.ready:
        assert clouds.deck_fade == 1.0
        assert not any(layer.active for layer in clouds.volume._layers)
        _frames(window, tiered, 1)
    _frames(window, tiered, 1)
    assert clouds.deck_fade < 1.0


def test_far_visibility_drives_the_decks(window, tiered):
    from world_builder.depth import FAR_CAMERA_MASK

    clouds = tiered[0]
    march = clouds.volume
    _freed(window, tiered)
    assert not march.view_root.is_hidden(FAR_CAMERA_MASK)
    clouds.set_visible(False)
    _frames(window, tiered, 2)
    assert march.view_root.is_hidden(FAR_CAMERA_MASK)
    clouds.set_visible(True)
    _frames(window, tiered, 5)
    assert not march.view_root.is_hidden(FAR_CAMERA_MASK)
    assert march._layers == [] and march._warming is None


def test_deck_masks_by_tier(window, tiered):
    """A far body's view decks are shown to the view's cameras and never to
    the reflection's; the reflection's decks keep ``settings.reflected``
    whatever the tier and the visibility; a near body's view decks are
    hidden from the view."""
    from dataclasses import replace

    from panda3d.core import BitMask32

    from world_builder.depth import FAR_CAMERA_MASK, NEAR_CAMERA_MASK

    reflection = BitMask32.bit(0)
    clouds = tiered[0]
    march = clouds.volume
    _frames(window, tiered, 3)
    assert march.view_root.is_hidden(FAR_CAMERA_MASK)  # near: the march alone
    _freed(window, tiered)
    for view in (FAR_CAMERA_MASK, NEAR_CAMERA_MASK):
        assert not march.view_root.is_hidden(view)
    assert march.view_root.is_hidden(reflection)
    assert not march.root.is_hidden(reflection)  # reflected
    assert march.root.is_hidden(FAR_CAMERA_MASK)
    clouds.set_settings(replace(clouds.settings, reflected=False))
    assert march.root.is_hidden(reflection)
    clouds.set_visible(False)
    clouds.set_visible(True)
    assert march.root.is_hidden(reflection)  # still as the settings say
    assert not march.view_root.is_hidden(FAR_CAMERA_MASK)
    # The view decks drawn among the planets' clouds, lowest genus first
    from world_builder.clouds.passes import LAYER_BIN

    clouds.set_draw_order(10)
    for deck in march.view_decks:
        assert deck.get_bin_name() == LAYER_BIN
        assert 10 <= deck.get_bin_draw_order() < 10 + len(march.view_decks)
    clouds.set_tier(True)
    _until(window, tiered, lambda: clouds.deck_fade == 0.0)
    assert march.view_root.is_hidden(FAR_CAMERA_MASK)
    assert march.root.is_hidden(reflection)  # not reflected, near too


def test_far_settings_change_does_not_rebuild(window, tiered):
    """The quality menu while far: a new resolution or new shadow sizes
    bring nothing back; going near takes the new sizes."""
    from dataclasses import replace

    clouds, _, light, maps = tiered
    _freed(window, tiered)
    clouds.set_settings(replace(clouds.settings, march_block=(2, 2)))
    clouds.set_shadow_sizes(2 * LIGHT_TILE, 2 * MAP_SIZE)
    _frames(window, tiered, 5)
    assert clouds.volume._layers == []
    assert light.volume is None and maps.pair is None
    clouds.set_tier(True)
    _until(window, tiered, lambda: clouds.ready)
    assert light.tile == 2 * LIGHT_TILE and maps.size == 2 * MAP_SIZE
    (layer,) = clouds.volume._layers
    assert layer.block == (2, 2)


def test_near_takes_new_shadow_sizes_at_once(window, tiered):
    clouds, _, light, maps = tiered
    clouds.set_tier(True)
    clouds.set_shadow_sizes(2 * LIGHT_TILE, 2 * MAP_SIZE)
    assert light.tile == 2 * LIGHT_TILE and maps.size == 2 * MAP_SIZE


def test_settings_change_does_not_fade_the_near_body(window, tiered):
    """New shadow sizes while near and shown: the light volume and the maps
    are made again (not ready a while), but the march stays shown, the decks
    do not fade in and the body is not warming (``World.loading``)."""
    clouds, _, light, maps = tiered
    clouds.set_tier(True)
    assert clouds.warming
    _until(window, tiered, lambda: clouds.ready and clouds.deck_fade == 0.0)
    assert not clouds.warming
    clouds.set_shadow_sizes(2 * LIGHT_TILE, 2 * MAP_SIZE)
    assert not clouds.ready  # the rebake
    rebaked = []
    for _ in range(60):
        _frames(window, tiered, 1)
        assert clouds.deck_fade == 0.0
        assert not clouds.warming
        rebaked.append(clouds.ready)
    assert rebaked[-1]
    # Far, then near again: warming until shown, the decks meanwhile
    clouds.set_tier(False)
    _until(window, tiered, lambda: maps.pair is None)
    clouds.set_tier(True)
    assert clouds.warming and clouds.deck_fade == 1.0


def test_a_freed_body_leaves_no_pass_node_for_the_binders_to_keep(window, tiered):
    """A removed pass's cards are empty, so the binders (the maps', the
    light's, the terrain's) drop them and with them the textures they hold:
    each handover would keep a march's worth of video memory otherwise."""
    clouds, _, light, maps = tiered
    seen: list = []
    clouds.bind_maps(seen.append)
    _frames(window, tiered, 3)
    cards = [m.card for m in maps.pair] + [light.volume._holder]
    assert seen
    clouds.set_tier(False)
    _until(window, tiered, lambda: maps.pair is None and light.volume is None)
    decks = [clouds.volume.root, clouds.volume.view_root]  # these stay
    assert [n for n in seen if not n.is_empty() and n not in decks] == []
    assert all(card.is_empty() for card in cards)
    # Pruned from the clouds' shaded nodes too
    clouds.bind_shadow_inputs(window.render.attach_new_node("shaded"))
    assert not any(node.is_empty() for node in clouds._shadow_nodes)
    assert not any(node.is_empty() for node in clouds.volume._shadow_nodes)


def test_a_freed_body_leaves_its_receivers_no_map_or_light(window, tiered):
    """A receiver bound to the maps and the light holds the 1-texel
    "no shadow" texture once they are freed, not the freed textures."""
    clouds, _, light, maps = tiered
    receiver = window.render.attach_new_node("receiver")
    maps.bind(receiver)
    light.bind(receiver)
    _until(window, tiered, lambda: light.volume.front is not None)
    names = ("cloudShadowNear", "cloudShadowFar", "cloudLight")
    held = [receiver.get_shader_input(n).get_texture().name for n in names]
    assert "no_cloud_shadow_map" not in held
    _freed(window, tiered)
    held = [receiver.get_shader_input(n).get_texture().name for n in names]
    assert held == ["no_cloud_shadow_map"] * 3
    receiver.remove_node()


def test_a_far_body_shows_no_lightning(showbase, executor):
    """A far body draws its decks, which have no flash pass: its storms
    neither flash nor strike, even in lightning's reach (at 1600 x 900 a
    body goes far from about 1.8 Mm, inside LIGHTNING_REACH_M); near again,
    they do."""
    from types import SimpleNamespace as NS

    clouds = _clouds(showbase, executor)
    try:
        asked = []
        top = np.array([0.0, 0.0, R + 12e3])  # 1.8 Mm under the camera: in reach
        strike = NS(
            key=(0, 0, 0),
            top=top,
            bottom=top - 10e3,
            start_s=0.0,
            branches=lambda shape: [],
        )
        clouds.lightning = NS(
            flashes=lambda t, cam, carry: asked.append("flashes") or [],
            strikes=lambda t: asked.append("strikes") or [strike],
            timeline=None,
        )
        cleared = []
        clouds.bolts = NS(
            strike=lambda *a, **k: asked.append("bolt"),
            update=lambda *a: None,
            clear=lambda: cleared.append(True),
        )
        clouds.lightning_on = True
        clouds._settings = CloudSettings(octave_bands=2, lightning_light=False)
        clouds._struck = {(9, 9, 9)}
        camera = clouds.volume.position + np.array([0.0, 0.0, R + 12e3 + 1.8e6])
        clouds.set_tier(False)
        clouds._update_lightning(1.0, camera, (0.0, 0.0, 0.0))
        assert asked == [] and cleared and clouds._struck == set()
        clouds.set_tier(True)
        clouds._update_lightning(1.0, camera, (0.0, 0.0, 0.0))
        assert asked == ["flashes", "strikes", "bolt"]
    finally:
        clouds.bolts = None
        clouds.remove()
