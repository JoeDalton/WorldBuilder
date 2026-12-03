"""
World files (world_builder.world_file): the shipped worlds are the code's own
definitions written out, a file's rules are checked, and one world is loaded
on an offscreen window.
"""

import math
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from magma_looks import SOLAR_SURFACE
from panda3d.core import Camera

import world_builder
from world_builder.asteroids.spec import KeepOut
from world_builder.config import ConfigError, load_yaml, parse_yaml, to_config
from world_builder.shadows import SUN_ANGULAR_RADIUS
from world_builder.sky.corona import CoronaField, CoronaLook
from world_builder.sky.prominences import ProminenceLook
from world_builder.sky.sun import ChromosphereLook
from world_builder.sun import SOLAR_RADIUS_M, StarGeometry
from world_builder.world import AutoExposureLook, BodyLook, StarLook
from world_builder.world_file import (
    GameWorld,
    WorldSpec,
    load_field,
    load_planet,
    load_world,
    parse_world,
    with_keep_outs,
    world_to_yaml,
)

WORLDS = Path(world_builder.__file__).parent / "worlds"
THREE = WORLDS / "three_planets.yaml"
DEEP = WORLDS / "deep_space.yaml"


@pytest.fixture(scope="module")
def three():
    return parse_world(THREE)


def body(world, name):
    return next(b for b in world.bodies if b.name == name)


# ── the shipped worlds are the code's definitions ───────────────────────────


def test_the_home_planet_is_the_600_km_demo_planet_with_its_stamps(three):
    planet = body(three, "planet")
    spec = planet.spec
    assert (spec.name, spec.seed, spec.radius_m) == ("earthlike", 19, 600e3)
    assert not hasattr(spec, "reference_lat_deg")  # the origin is lat 0, lon 0
    assert [s.blend_mode for s in spec.stamps] == ["add", "max", "flatten", "replace"]
    assert len(spec.paints) == 3
    # The images sit beside the world files, and exist
    for image in [s.heightmap for s in spec.stamps] + [p.mask for p in spec.paints]:
        assert Path(image).parent == WORLDS / "stamps" and Path(image).exists()
    assert planet.mass_kg == 5.97e24
    assert planet.atmosphere is not None and planet.ocean is not None
    clouds = planet.climate.weather.clouds
    assert clouds.convective_base_altitude_m == 2200.0
    assert clouds.noise_seed is None and planet.climate.weather.seed is None


def test_the_moon_is_airless_21000_km_out(three):
    moon = body(three, "moon")
    assert (moon.spec.seed, moon.spec.radius_m) == (7, 200e3)
    assert not moon.spec.has_ocean and not moon.spec.has_vegetation
    assert moon.atmosphere is None and moon.ocean is None
    assert moon.climate.weather is None  # its temperatures alone
    home = body(three, "planet")
    assert math.dist(moon.position_m, home.position_m) == pytest.approx(
        21.0e6, rel=1e-6
    )


def test_the_ice_planet_is_3000_km_across_with_air_and_no_sea(three):
    ice = body(three, "ice")
    assert ice.spec.radius_m * 2 == 3.0e6
    assert ice.spec.seed == 3 and ice.spec.climate.temperature.sea_level_mean_c < 0.0
    assert ice.spec == load_planet("ice")  # linked, not copied
    assert not ice.spec.has_ocean and ice.ocean is None
    assert ice.atmosphere is not None and ice.climate is not None
    assert ice.mass_kg == pytest.approx(5.97e24 * 2.5**3)  # the home planet's density


def test_the_ring_is_the_demo_ring_around_the_ice_planet(three):
    (ring,) = three.fields
    ice = body(three, "ice")
    assert ring.name == "ring" and ring.position_m == ice.position_m
    shape = ring.spec.shape
    assert (shape.inner_m, shape.outer_m) == (5.0e6, 1.0e7)  # 5000 to 10,000 km
    assert ring.spec == load_field("ring")
    assert (shape.thickness_m, shape.radial_edge_m) == (4000.0, 5e5)
    assert len(shape.radial_profile) == 129  # ringlets, a gap and a dense band
    # The axis is the ring's normal: the quaternion turns +z onto it
    w, x, y, z = ring.orientation
    assert w * w + x * x + y * y + z * z == pytest.approx(1.0)
    normal = np.array(
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
    )
    expected = np.array([0.25, 0.1, 1.0])
    assert normal == pytest.approx(expected / np.linalg.norm(expected))


def test_the_ring_clears_the_other_two_bodies(three):
    (ring,) = three.fields
    outer = ring.spec.shape.outer_m
    for name in ("planet", "moon"):
        b = body(three, name)
        assert math.dist(b.position_m, ring.position_m) > 2 * outer


def star_of(world: WorldSpec) -> BodyLook:
    (star,) = [b for b in world.bodies if b.star is not None]
    return star


def geometry_of(world: WorldSpec) -> StarGeometry:
    """The star as the world would see it: its reference distance the home
    body's when it gives none."""
    star, home = star_of(world), world.home_body()
    anchor = None if home is None else home.position_m
    return StarGeometry(star.position_m, star.radius_m, star.star, anchor)


def test_deep_space_is_the_cube_of_asteroids():
    world = parse_world(DEEP)
    assert [b.name for b in world.bodies] == ["sun"]
    assert world.home is None and world.home_body() is None
    (cube,) = world.fields
    assert cube.spec == load_field("asteroid_cube")
    sun = star_of(world)
    assert sun.spec is None and sun.star.colour == (2.6, 2.5, 2.35)
    assert sun.radius_m == SOLAR_RADIUS_M
    assert world.space_ambient == (0.03, 0.03, 0.04)


@pytest.mark.parametrize(
    "path,direction",
    [
        (THREE, (0.887774, 0.045991, -0.457976)),
        (WORLDS / "tiny_world.yaml", (0.887774, 0.045991, -0.457976)),
        (DEEP, (-0.45, -0.85, 0.3)),
    ],
)
def test_the_shipped_suns_are_the_sun_at_1_au(path, direction):
    """The Sun (its radius and mean density), a body 1 AU from the home body
    (or the origin), in the direction of the sun at infinity they had: its
    real size (0.27 degrees of radius), gain 1 there."""
    world = parse_world(path)
    home = world.home_body()
    anchor = home.position_m if home is not None else (0.0, 0.0, 0.0)
    sun = geometry_of(world)
    star = star_of(world)
    assert star.spec is None and star.atmosphere is None
    expected = np.asarray(direction) / np.linalg.norm(direction)
    np.testing.assert_allclose(sun.direction_at(anchor), expected, atol=1e-12)
    assert sun.distance_at(anchor) == pytest.approx(1.495978707e11, rel=1e-12)
    assert sun.angular_radius_at(anchor) == pytest.approx(
        math.asin(SOLAR_RADIUS_M / 1.495978707e11), 1e-10
    )
    volume = 4.0 / 3.0 * math.pi * SOLAR_RADIUS_M**3
    assert star.mass_kg == pytest.approx(1408.0 * volume)
    assert sun.gain_at(anchor) == pytest.approx(1.0, 1e-10)


def test_a_star_and_the_home_are_written_and_read_back():
    sun = BodyLook(
        "sun",
        None,
        (1e11, 2e10, -3e9),
        ground_ambient_light=(0.0, 0.0, 0.0),
        mass_kg=2e30,
        radius_m=7e8,
        star=StarLook(
            reference_distance_m=1.5e11,
            brightness_curve_points=((2.0, 0.5), (10.0, 1.0)),
            surface=SOLAR_SURFACE,
            corona=CoronaLook(magnetic_field_shape=CoronaField.RAYS, reach_radii=5.0),
            prominences=ProminenceLook(alive_count=3),
            chromosphere=ChromosphereLook(height_radii=0.004),
        ),
    )
    home = parse_world(moon_world(mass_kg=1.0)).bodies[0]
    spec = WorldSpec(
        bodies=(home, sun), home="m", auto_exposure=AutoExposureLook(compensation=0.5)
    )
    again = parse_world(parse_yaml(world_to_yaml(spec)))
    assert again.bodies == spec.bodies
    assert again.home == "m" and again.home_body() == home
    assert again.auto_exposure == spec.auto_exposure


def test_a_file_has_no_defaults_for_its_world():
    """No star, no sky, no ambient in a file: none in the world."""
    world = parse_world(moon_world(mass_kg=1.0))
    assert all(b.star is None for b in world.bodies)
    assert world.sky is None and world.space_ambient is None
    assert world.auto_exposure is None and world.home is None
    assert world.home_body() is world.bodies[0]  # the first with terrain
    assert parse_world({"sky": None}).sky is None
    text = parse_yaml(world_to_yaml(world))
    assert not set(text) & {"home", "exposure", "sky", "space_ambient"}


@pytest.mark.parametrize("path", sorted(WORLDS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_shipped_star_states_its_magma(path):
    data = load_yaml(path)
    if not isinstance(data, dict) or "bodies" not in data:
        return  # a body, field or sky file
    for body in parse_world(path).bodies:
        if body.star is not None:
            magma = body.star.surface.magma
            assert 0.0 < magma.temperature_k[0] < magma.temperature_k[1]


def test_a_world_file_has_no_run_time_values():
    for path in (THREE, DEEP):
        keys = set(load_yaml(path))
        assert not keys & {"quality", "settings", "camera", "backend", "clock"}


def test_a_world_written_in_full_reads_back():
    world = parse_world(DEEP)
    text = world_to_yaml(world)
    assert parse_world(parse_yaml(text)).fields == world.fields


def test_load_planet_and_load_field_read_files_by_name_or_path():
    assert load_planet("earth") is load_planet(WORLDS / "earth.yaml")  # cached
    assert load_planet("earth").radius_m == 6.371e6
    assert load_planet("desert").has_ocean is False
    assert load_planet("moon").radius_m == 200e3
    assert load_planet("ice").radius_m == 1.5e6
    assert load_planet("tiny").radius_m == 20e3
    assert load_field("asteroid_cube").keep_outs  # the corridor
    assert load_field(THREE).shape.inner_m == 5.0e6  # a world's first field
    assert load_planet(THREE).name == "earthlike"  # a world's first body


# ── the rules of a file ─────────────────────────────────────────────────────


def moon_body(**body):
    """The shipped moon's file, whole (a file has no defaults), as a body."""
    data = load_yaml(WORLDS / "moon.yaml")
    data.pop("mass_kg")
    return {"name": "m", "position_m": [0.0, 0.0, 0.0], **data, **body}


def moon_world(**body):
    return {"bodies": [moon_body(**body)]}


def test_has_ocean_follows_the_ocean_key():
    """A body has a sea when it has an ``ocean``: the terrain's flag is the
    body's, never written in the file."""
    ocean = load_yaml(WORLDS / "planet.yaml")["ocean"]
    assert parse_world(moon_world(mass_kg=1.0)).bodies[0].spec.has_ocean is False
    wet = parse_world(moon_world(mass_kg=1.0, ocean=ocean)).bodies[0]
    assert wet.spec.has_ocean is True
    terrain = load_yaml(WORLDS / "moon.yaml")["terrain"] | {"has_ocean": True}
    with pytest.raises(ConfigError, match="has_ocean.*ocean"):
        parse_world(moon_world(mass_kg=1.0, terrain=terrain))
    wet_world = parse_world(moon_world(mass_kg=1.0, ocean=ocean))
    written = parse_yaml(world_to_yaml(wet_world))["bodies"][0]
    assert "has_ocean" not in written["terrain"]
    assert parse_world({"bodies": [written]}).bodies[0].spec.has_ocean


def test_the_terrain_s_climate_is_the_body_s():
    """A body's temperatures and humidity are in its ``climate``, given to its
    terrain: never in the terrain, needed with one, written back there."""
    climate = load_yaml(WORLDS / "moon.yaml")["climate"]
    climate["temperature"]["sea_level_mean_c"] = -42.0
    moon = parse_world(moon_world(mass_kg=1.0, climate=climate)).bodies[0]
    assert moon.spec.climate.temperature.sea_level_mean_c == -42.0
    assert moon.spec.climate == moon.climate.terrain_climate
    with pytest.raises(ConfigError, match="climate: a body with terrain needs one"):
        parse_world(moon_world(mass_kg=1.0, climate=None))
    written = parse_yaml(world_to_yaml(parse_world(moon_world(mass_kg=1.0))))
    body = written["bodies"][0]
    assert "climate" not in body["terrain"]
    assert body["climate"]["weather"] is None
    # A code-built body without a climate writes its terrain's
    spec = replace(load_planet("moon"), name="bare")
    bare = WorldSpec(bodies=(BodyLook("m", spec, mass_kg=1.0),))
    body = parse_yaml(world_to_yaml(bare))["bodies"][0]
    assert body["climate"]["temperature"] == to_config(spec.climate.temperature)
    assert parse_world({"bodies": [body]}).bodies[0].spec == spec


def test_body_chart_is_from_lat_0_lon_0(three):
    chart = three.chart("planet")
    at_origin = chart.position(0.0, 0.0, 0.0)
    planet = body(three, "planet")
    expected = (
        np.asarray(planet.position_m) + np.array([1.0, 0.0, 0.0]) * planet.radius_m
    )
    assert np.allclose(at_origin, expected, atol=1e-3)


def test_a_body_has_a_mass_or_a_density():
    radius = 2e5
    by_density = parse_world(moon_world(density_kg_m3=3000.0)).bodies[0]
    assert by_density.mass_kg == pytest.approx(3000.0 * 4 / 3 * math.pi * radius**3)
    assert parse_world(moon_world(mass_kg=7.0)).bodies[0].mass_kg == 7.0
    for given in ({}, {"mass_kg": 1.0, "density_kg_m3": 2.0}):
        with pytest.raises(ConfigError, match="exactly one of mass"):
            parse_world(moon_world(**given))


#: A star's own keys as a file writes them (beside the body's, with
#: ``is_star: true``)
FILE_STAR = {
    "colour": [1, 1, 1],
    "reference_distance_m": None,
    "brightness_curve_points": [],
    "surface": to_config(SOLAR_SURFACE),
    "corona": to_config(CoronaLook()),
    "prominences": to_config(ProminenceLook()),
    "chromosphere": to_config(ChromosphereLook()),
}


def star_body(**star):
    """A whole star body (a file has no defaults)."""
    return {
        "name": "sun",
        "position_m": [1e11, 0.0, 0.0],
        "terrain": None,
        "radius_m": 7e8,
        "density_kg_m3": 1408.0,
        "atmosphere": None,
        "climate": None,
        "ocean": None,
        "ground_ambient_light": [0.0, 0.0, 0.0],
        "exposure": 0.9,
        "is_star": True,
        **(FILE_STAR | star),
    }


def test_a_planet_file_has_one_radius_and_no_star_keys():
    """A planet's radius is the body's (one key, given to its terrain); not a
    star by default (``is_star`` false, no star keys)."""
    data = load_yaml(WORLDS / "moon.yaml")
    assert "radius_m" in data and "radius_m" not in data["terrain"]
    assert "is_star" not in data and "star" not in data
    moon = parse_world(moon_world(mass_kg=1.0)).bodies[0]
    assert moon.radius_m == moon.spec.radius_m == data["radius_m"]
    assert moon.star is None


def test_a_star_s_keys_are_the_body_s():
    """``is_star: true`` and its light, surface, corona and prominences at
    the body's level."""
    body = parse_world({"bodies": [star_body(colour=[2, 1, 0.5])]}).bodies[0]
    assert body.star is not None and body.star.colour == (2.0, 1.0, 0.5)
    assert body.star.surface == SOLAR_SURFACE
    assert body.star.prominences == ProminenceLook()
    assert body.radius_m == 7e8


@pytest.mark.parametrize(
    "world,message",
    [
        ({"quality": "high"}, "unknown keys.*quality"),
        # the old star block, the old radius in the planet: where they went
        (moon_world(mass_kg=1, star=None), "star: .*is_star"),
        (
            {
                "bodies": [
                    moon_body(mass_kg=1)
                    | {
                        "terrain": load_yaml(WORLDS / "moon.yaml")["terrain"]
                        | {"radius_m": 2e5}
                    }
                ]
            },
            "terrain.radius_m: .*the body.s radius_m",
        ),
        # a star's keys on a body that is not one
        (moon_world(mass_kg=1, colour=[1, 1, 1]), r"unknown keys \['colour'\]"),
        # a star without its surface
        (
            {"bodies": [{k: v for k, v in star_body().items() if k != "surface"}]},
            "surface",
        ),
        ({"bodies": [{"name": "a", "mass_kg": 1.0}]}, "terrain: is required"),
        # a body's keys wrapped in a key of their own (a linked file's):
        # that key named, not the first required one as missing
        (
            {"bodies": [{"name": "sun", "position_m": [0, 0, 0], "sun": star_body()}]},
            r"bodies\[0\]: unknown keys \['sun'\]",
        ),
        (moon_world(mass_kg=1, x=1), "unknown keys.*x"),
        (moon_world(mass_kg=1) | {"sun": {}}, "sun: the sun is a body now"),
        (
            {"bodies": [star_body(brightness_curve_points=[[1, 1, 1]])]},
            r"bodies\[0\].brightness_curve_points\[0\]: needs 2 values",
        ),
        (
            {"bodies": [star_body() | {"radius_m": None}]},
            r"bodies\[0\].radius_m",
        ),
        (
            {"bodies": [moon_body(mass_kg=1, is_star=True, **FILE_STAR)]},
            "a star has no terrain",
        ),
        (
            {"bodies": [star_body(), star_body() | {"name": "sun2"}]},
            "one star at most",
        ),
        ({"home": "nowhere", "bodies": [star_body()]}, "home: no body called"),
        (
            moon_world(mass_kg=1) | {"sky": {"stars": None}},
            "sky.painted_map_radiance: is required",
        ),
        (
            {"bodies": [moon_body(mass_kg=1, terrain={"name": "a"})]},
            "terrain.seed: is required",
        ),
        ({"fields": [{"name": "f", "spec": {}, "axis": [0, 0, 0]}]}, "zero vector"),
        (
            {"fields": [{"name": "f", "axis": [0, 0, 1], "orientation": [1, 0, 0, 0]}]},
            "axis or orientation",
        ),
    ],
)
def test_a_bad_world_says_what_and_where(world, message):
    with pytest.raises(ConfigError, match=message):
        parse_world(world)


def test_clouds_need_air_in_a_file_as_in_a_world(tmp_path):
    climate = load_yaml(WORLDS / "planet.yaml")["climate"]
    text = moon_world(mass_kg=1.0, climate=climate)
    # Parsing accepts it; the world refuses it when built (World's own check)
    world = parse_world(text)
    assert world.bodies[0].atmosphere is None and world.bodies[0].climate is not None


def test_a_game_keeps_its_world_anywhere(tmp_path):
    """The links and the images are looked for next to the world file."""
    rock = load_yaml(WORLDS / "moon.yaml")
    (tmp_path / "rock.yaml").write_text(yaml.safe_dump(rock))
    path = tmp_path / "mine.yaml"
    path.write_text(
        "bodies:\n  - {name: rock, file: rock.yaml, position_m: [1, 2, 3]}\n"
    )
    (rock,) = parse_world(path).bodies
    assert rock.position_m == (1.0, 2.0, 3.0) and rock.spec == load_planet("moon")


def test_load_world_is_exported_lazily():
    assert world_builder.load_world is load_world
    with pytest.raises(AttributeError):
        world_builder.nonsense


# ── loaded ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def window(showbase):
    if showbase.win is None:
        try:
            showbase.openMainWindow(type="offscreen", size=(64, 64))
        except Exception as error:  # no GL context here
            pytest.skip(f"no offscreen window: {error}")
    if showbase.win is None:
        pytest.skip("no offscreen window")
    return showbase


# ── loading steps (no window: a stand-in world) ─────────────────────────────


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _gate(loading, dt=0.125, **args):
    """GameWorld.load_steps over a world whose loading flag follows *loading*,
    one value per step (the last repeats), the clock advancing *dt* each.

    :return: (yielded, steps taken, the clock, the pauses, the return value)
    """
    from types import SimpleNamespace

    clock, states, pauses = _Clock(), iter(loading), []
    world = SimpleNamespace(loading=True)
    game = GameWorld.__new__(GameWorld)
    game.world = world
    steps = []

    def step():
        steps.append(1)
        world.loading = next(states, loading[-1])
        clock.now += dt

    gen = game.load_steps(step, clock=clock, pause=pauses.append, **args)
    yielded = 0
    while True:
        try:
            next(gen)
        except StopIteration as done:
            return yielded, len(steps), clock, pauses, done.value
        yielded += 1


def test_load_steps_end_once_quiet_for_the_quiet_time():
    yielded, steps, clock, _, loaded = _gate([True, True, False])
    # Two loading steps, then quiet from the third (0.375 s) on
    assert clock.now == 0.375 + 0.5 and loaded is True
    assert yielded == steps - 1


def test_one_quiet_frame_is_not_enough():
    _, _, clock, _, _ = _gate([False, True, True, False], quiet_s=0.25)
    assert clock.now == 0.5 + 0.25  # quiet again from the fourth step on


def test_load_steps_yield_to_the_workers_only_while_loading():
    from world_builder.world_file import LOADING_PAUSE_S

    _, _, _, pauses, _ = _gate([True, True, False])
    assert pauses == [LOADING_PAUSE_S] * 2


def test_load_steps_give_up_after_the_timeout(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        _, _, clock, _, loaded = _gate([True], dt=1.0, timeout_s=10.0)
    assert clock.now == pytest.approx(10.0) and loaded is False
    assert "still loading" in caplog.text


def test_a_levels_keep_outs_are_added_to_the_files(window):
    from world_builder.settings import WorldSettings

    own = parse_world(DEEP).fields[0].keep_outs
    room = KeepOut((0.0, 0.0, 0.0), 50.0)
    spec = with_keep_outs(parse_world(DEEP), {"cube": [room]})
    assert spec.fields[0].keep_outs == (*own, room)
    with pytest.raises(ConfigError, match="no field called.*nope"):
        with_keep_outs(parse_world(DEEP), {"nope": [room]})
    # By path or as a spec, the loaded world has them
    for source in (DEEP, parse_world(DEEP)):
        world = load_world(
            window,
            source,
            keep_outs={"cube": [room]},
            settings=WorldSettings.preset("low"),
            backend="inline",
        )
        try:
            assert world.spec.fields[0].keep_outs == (*own, room)
        finally:
            world.destroy()


def test_game_world_views_reach_the_fields(window):
    from world_builder.settings import WorldSettings

    world = load_world(
        window, DEEP, settings=WorldSettings.preset("low"), backend="inline"
    )
    mirror = window.render.attach_new_node(Camera("mirror"))
    seen = []
    field = world.field("cube")
    real = field.update
    field.update = lambda *args, cameras=None: (
        seen.append(cameras) or real(*args, cameras=cameras)
    )
    try:
        world.update(np.array([0.0, -9000.0, 500.0]))
        world.views.append(mirror)
        world.update(np.array([0.0, -9000.0, 500.0]))
        world.views.clear()
        world.update(np.array([0.0, -9000.0, 500.0]))
        assert seen[0] is None and seen[2] is None
        assert seen[1] == [window.cam, mirror]
    finally:
        mirror.remove_node()
        world.destroy()


def test_deep_space_loads_and_updates(window):
    from world_builder.settings import WorldSettings

    world = load_world(
        window, DEEP, settings=WorldSettings.preset("low"), backend="inline"
    )
    try:
        assert window.camLens.get_far() >= 1.0
        assert world.field("cube") is world.world.field("cube")
        for t in range(3):
            world.update(np.array([0.0, -9000.0, 500.0 + t]))
        assert world.depth.far >= 1.0e6 * 0.5
        assert world.world.depth is world.depth
    finally:
        world.destroy()


def test_a_loaded_world_draws_with_one_reversed_camera(window):
    """load_world's camera is the reversed one (#57): the world's renderers
    take its depth mode, given back on destroy."""
    from panda3d.core import DepthTestAttrib

    from world_builder.depth import (
        DEPTH_STANDARD,
        ReversedDepthCamera,
        depth_mode_input,
    )
    from world_builder.settings import WorldSettings

    world = load_world(
        window, DEEP, settings=WorldSettings.preset("low"), backend="inline"
    )
    try:
        depth = world.depth
        assert isinstance(depth, ReversedDepthCamera)
        assert world.world.depth is depth
        assert depth_mode_input()[0] == depth.mode
        greater_equal = DepthTestAttrib.M_greater_equal
        haze = world.field("cube").haze.node
        assert haze.get_attrib(DepthTestAttrib).get_mode() == greater_equal
        if world.world.sky is not None:
            sky = world.world.sky.node
            assert sky.get_attrib(DepthTestAttrib).get_mode() == greater_equal
        world.update(np.array([0.0, -9000.0, 500.0]))
        assert depth.far >= 1.0 and depth.near >= 1.0
    finally:
        world.destroy()
    assert depth_mode_input()[0] == DEPTH_STANDARD


_WINDOWLESS = """
import sys

import numpy as np
from direct.showbase.ShowBase import ShowBase
from panda3d.core import loadPrcFileData

loadPrcFileData("", "window-type none\\naudio-library-name null")
from world_builder import load_world
from world_builder.settings import WorldSettings

app = ShowBase()
for path in sys.argv[1:]:
    world = load_world(
        app, path, settings=WorldSettings.preset("low"), backend="inline"
    )
    assert world.depth is None and world.world.depth is None
    assert all(body.ocean is None for body in world.world.bodies)
    origin = np.zeros(3)
    if world.world.bodies:
        body = world.world.bodies[0]
        origin = np.asarray(body.position) + (0.0, 0.0, body.radius + 2000.0)
    for _ in range(3):
        world.update(origin)
        app.taskMgr.step()
    world.destroy()
    print("loaded", path)
"""


def test_a_world_loads_without_a_window():
    """A game's headless runs (``window-type none``): no depth camera and no
    sea (both draw through the window), the rest built and updated as usual.
    ShowBase is one per process and the suite's has a window: a process of
    its own."""
    import subprocess
    import sys

    from world_builder.terrain.native import library_path

    if not library_path().exists():
        # Every terrain is solid from the start: a world needs the library
        pytest.skip("the native collision library is not built (invoke native)")
    worlds = [WORLDS / "tiny_world.yaml", DEEP]  # a sea; an asteroid field
    run = subprocess.run(
        [sys.executable, "-c", _WINDOWLESS, *map(str, worlds)],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "PYTHONPATH": str(Path(world_builder.__file__).parents[1])},
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.count("loaded") == len(worlds)


def test_float_depth_props_ask_for_a_float_buffer():
    from world_builder.depth import float_depth_fbprops

    props = float_depth_fbprops()
    assert props.get_float_depth() and props.get_depth_bits() == 32


def test_the_near_sun_world_has_the_old_shipped_sun():
    """near_sun.yaml (SUN_PLAN.md part I): the Sun's radius and density,
    0.55 degrees of radius from the home planet (the shipped worlds' before
    they took the real size), its light there as on the other worlds."""
    world = parse_world(WORLDS / "near_sun.yaml")
    home = world.home_body()
    assert home.name == "planet"
    sun = geometry_of(world)
    assert star_of(world).radius_m == SOLAR_RADIUS_M
    assert star_of(world).mass_kg == pytest.approx(1.989e30, rel=0.01)  # the Sun's
    assert sun.angular_radius_at(home.position_m) == pytest.approx(SUN_ANGULAR_RADIUS)
    assert sun.gain_at(home.position_m) == pytest.approx(1.0)
    assert [f.name for f in world.fields] == ["rocks"]


def test_a_key_given_twice_is_refused(tmp_path):
    """YAML keeps the last of two equal keys without a word: a world file
    with one twice (near_sun.yaml's exposure, once) is refused, naming the
    file, the key and its line, in the world file and in a linked one."""
    world = tmp_path / "world.yaml"
    world.write_text("bodies: []\nfields: []\nbodies: []\n")
    with pytest.raises(ConfigError, match=r"world\.yaml.*'bodies'.*line 3"):
        parse_world(world)
    (tmp_path / "body.yaml").write_text("a: {x: 1, x: 2}\n")
    world.write_text("bodies: [{file: body.yaml}]\nfields: []\n")
    with pytest.raises(ConfigError, match=r"body\.yaml.*'x'.*line 1"):
        parse_world(world)


@pytest.mark.parametrize("path", sorted(WORLDS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_shipped_world_s_cloud_layers_fit(path, monkeypatch):
    """The weather's genera (at every cap) and the cirrus family fit
    between the ground and the air's top, in every shipped world: the world
    refuses them otherwise (World's own check, before anything is built)."""
    from world_builder.clouds.cloud import CloudSettings, CloudType
    from world_builder.clouds.planet import check_layers
    from world_builder.quality import QualityLevel
    from world_builder.world import _cloud_specs, _clouds_of

    data = load_yaml(path)
    if isinstance(data, dict) and "terrain" in data:  # a body file
        link = {"name": "b", "file": path.name, "position_m": [0, 0, 0]}
        monkeypatch.chdir(path.parent)  # a mapping's links are looked for here
        world = parse_world({"bodies": [link]})
    elif isinstance(data, dict) and "bodies" in data:
        world = parse_world(path)
    else:
        return
    for look in world.bodies:
        clouds = _clouds_of(look)
        if clouds is None:
            continue
        for level in QualityLevel:
            _, genera = _cloud_specs(look, CloudSettings.preset(level))
            check_layers(  # as World._make_clouds draws them
                CloudType.CUMULUS if genera is None else CloudType.CONVECTIVE,
                clouds.convective_base_altitude_m,
                True,
                look.atmosphere.height_m,
                genera,
                clouds.cirrus_family.slab_m,
            )
