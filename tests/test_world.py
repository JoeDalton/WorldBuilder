"""
The world facade (world_builder.world): its looks against the parts'
arguments, its checks, its per-frame wiring and maths on stand-ins, and one
whole world built on an offscreen window.
"""

import dataclasses
import inspect
import math
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from magma_looks import SOLAR_SURFACE
from panda3d.core import BitMask32, Camera, LPoint3f, NodePath, Shader, ShaderAttrib

from world_builder.asteroids.distributions import Distribution
from world_builder.asteroids.field import AsteroidField
from world_builder.asteroids.spec import Annulus, Density, FieldSpec, ShapeSpec
from world_builder.atmosphere import AtmosphereParams
from world_builder.climate import (
    ClimateLook,
    CloudLightingLook,
    CloudsLook,
    WeatherLook,
)
from world_builder.clouds.cover import CloudCover
from world_builder.clouds.genera import HIGH_SLAB
from world_builder.clouds.planet import PlanetClouds
from world_builder.clouds.tiers import TierChooser
from world_builder.depth import (
    FAR_CAMERA_MASK,
    NEAR_CAMERA_MASK,
    ReversedDepthCamera,
    planet_far,
    system_far,
)
from world_builder.lights import TrackedLights
from world_builder.objects import PBR_FULL, ModelLighting, ModelSettings, model_shader
from world_builder.ocean import Sea
from world_builder.settings import WorldSettings
from world_builder.shadows import ECLIPSE_SKY_FLOOR, SUN_ANGULAR_RADIUS, Shadows
from world_builder.sky import Sky
from world_builder.sky.corona import CoronaLook
from world_builder.sky.prominences import ProminenceLook
from world_builder.sky.sun import ChromosphereLook
from world_builder.sun import StarGeometry
from world_builder.terrain.planet import LOW_TEMPERATURE, PLANET_HEIGHT_BOUNDS, Planet
from world_builder.terrain.quadtree import UNKNOWN_BOUNDS
from world_builder.utils.chart import TangentFrame
from world_builder.world import (
    ABSOLUTE_ZERO_C,
    COLLISION_RANGE_FIELDS_M,
    LIGHT_STAGES,
    MIN_GRAVITY_NORM,
    AutoExposureLook,
    Body,
    BodyLook,
    FieldLook,
    OceanLook,
    SkyLook,
    StarLook,
    World,
)
from world_builder.world_file import load_planet

R = 600e3
EARTHLIKE = load_planet("earthlike")
#: A small icy ring around the world's origin.
RING = FieldSpec(
    shape=Annulus((2.0e6, 3.0e6), 2000.0, edge_m=300.0),
    density=Density(5.0),
    sizes_m=Distribution.power_law(3.0, 50.0, 2000.0),
    shapes=ShapeSpec(prototype_count=2),
)
MOON = replace(load_planet("moon"), seed=7)


# ── looks ──────────────────────────────────────────────────────────────────────


def _defaults(function) -> dict:
    return {
        name: p.default
        for name, p in inspect.signature(function).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


def _same(a, b) -> bool:
    try:
        return tuple(a) == pytest.approx(tuple(b))
    except TypeError:
        return a == b


def test_cloud_light_looks_are_the_clouds_defaults():
    """The clouds' light knobs default to PlanetClouds' own."""
    defaults = _defaults(PlanetClouds.__init__)
    light = CloudLightingLook()
    assert light.cloud_sunlight_gain == defaults["sun_brightness"]
    assert light.cloud_skylight_gain == defaults["sky_strength"]
    assert light.cloud_base_skylight == defaults["sky_occlusion"]
    assert light.cloud_albedo == defaults["cloud_albedo"] == (1.0, 1.0, 1.0)
    assert CloudsLook().motion == defaults["wind"]


@pytest.mark.parametrize("albedo", [(1.2, 1.0, 1.0), (0.5, 0.5), (0.5, -0.1, 0.5)])
def test_a_cloud_albedo_is_a_colour(albedo):
    with pytest.raises(ValueError, match="cloud_albedo"):
        CloudLightingLook(cloud_albedo=albedo)


def _climate(altitude_m: float, cirrus_base_m: float | None = None) -> ClimateLook:
    """A climate whose convective clouds' base is *altitude_m* (and the
    cirrus family's *cirrus_base_m*, None: its default)."""
    clouds = CloudsLook(convective_base_altitude_m=altitude_m)
    if cirrus_base_m is not None:
        cirrus = replace(clouds.cirrus_family, base_altitude_m=cirrus_base_m)
        clouds = replace(clouds, cirrus_family=cirrus)
    return ClimateLook.of(EARTHLIKE, WeatherLook(clouds=clouds))


def test_a_body_s_climate_is_its_terrain_s():
    """The body's temperatures and humidity replace its spec's (a world
    file gives them once, there); without a climate the spec keeps its own."""
    climate = replace(
        ClimateLook.of(EARTHLIKE),
        temperature=replace(EARTHLIKE.climate.temperature, sea_level_mean_c=-20.0),
    )
    body = BodyLook("a", EARTHLIKE, climate=climate, mass_kg=1.0)
    assert body.spec.climate == climate.terrain_climate
    assert body.spec.climate.temperature.sea_level_mean_c == -20.0
    assert replace(body.spec, climate=EARTHLIKE.climate) == EARTHLIKE
    assert BodyLook("b", EARTHLIKE, mass_kg=1.0).spec is EARTHLIKE
    same = BodyLook("c", EARTHLIKE, climate=ClimateLook.of(EARTHLIKE), mass_kg=1.0)
    assert same.spec is EARTHLIKE  # nothing to replace


@pytest.mark.parametrize(
    "look,part,own",
    [
        (OceanLook, Sea.__init__, OceanLook.WORLD_FIELDS),
        (SkyLook, Sky.__init__, ("stars",)),
        (
            FieldLook,
            AsteroidField.__init__,
            ("name", "spec", "rock_ambient_light", "draw_far_rocks_as_haze"),
        ),
    ],
)
def test_looks_are_their_parts_arguments(look, part, own):
    """Each look field is the part's argument of that name, with its default:
    the looks invent nothing, and follow the parts."""
    defaults = _defaults(part)
    for f in fields(look):
        if f.name in own:
            continue
        assert f.name in defaults, f"{look.__name__}.{f.name} is no argument"
        assert _same(f.default, defaults[f.name]), f"{look.__name__}.{f.name}"


# ── checks ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bodies,message",
    [
        (
            [BodyLook("a", EARTHLIKE, mass_kg=1.0), BodyLook("a", MOON, mass_kg=1.0)],
            "must differ",
        ),
        (
            [BodyLook("a", EARTHLIKE, climate=ClimateLook(), mass_kg=1.0)],
            "needs an atmosphere",
        ),
        (
            [BodyLook("a", load_planet("desert"), ocean=OceanLook(), mass_kg=1.0)],
            "has_ocean",
        ),
        (
            # The cirrus's slab (11-12.5 km) inside the clouds' (10.8-11.8)
            [
                BodyLook(
                    "a",
                    EARTHLIKE,
                    atmosphere=AtmosphereParams(),
                    climate=_climate(10800.0),
                    mass_kg=1.0,
                )
            ],
            "above the clouds",
        ),
        (
            [
                BodyLook(
                    "a",
                    EARTHLIKE,
                    atmosphere=AtmosphereParams(height_m=8500.0),
                    climate=ClimateLook(),
                    mass_kg=1.0,
                )
            ],
            "inside the air",
        ),
    ],
)
def test_a_world_refuses_what_it_cannot_build(bodies, message):
    with pytest.raises(ValueError, match=message):
        World(None, bodies)


def test_a_world_refuses_two_fields_of_one_name():
    with pytest.raises(ValueError, match="must differ"):
        World(None, [], fields=[FieldLook("a", RING), FieldLook("a", RING)])


def test_fields_follow_the_camera_the_sun_and_the_loading():
    """Each field: updated around the camera, lit by the bare sun and its
    own ambient (or the space's), part of the loading, found by name."""
    world = _world(camera_render=(1.0, 2.0, 3.0))
    ring = _field(world)
    belt = _field(world, "belt", ambient=(0.5, 0.5, 0.5), loading=True)
    origin = np.array([2.5e6, 0.0, 0.0])
    world.update(origin)
    (camera, render), _ = ring.update.call_args
    np.testing.assert_allclose(camera, origin + [1.0, 2.0, 3.0])
    np.testing.assert_allclose(render, [1.0, 2.0, 3.0])
    assert world.loading  # the belt
    belt.loading = False
    assert not world.loading
    world.set_sun((0.0, 1.0, 0.0))
    _, colour, ambient = ring.set_sun.call_args[0]
    np.testing.assert_allclose(colour, [2.0, 2.0, 2.0])
    np.testing.assert_allclose(ambient, [0.1, 0.2, 0.3])  # the space's
    np.testing.assert_allclose(belt.set_sun.call_args[0][2], [0.5, 0.5, 0.5])
    assert world.field("belt") is belt
    with pytest.raises(KeyError):
        world.field("rings")


# ── stand-ins ──────────────────────────────────────────────────────────────────


def _body(name="planet", spec=EARTHLIKE, position=(0.0, 0.0, 0.0), mass=1.0, **look):
    terrain = MagicMock(position=np.array(position, float), radius=spec.radius_m)
    terrain.loading = False
    terrain.planet.height_bounds = PLANET_HEIGHT_BOUNDS
    return Body(
        look=BodyLook(name, spec, position, mass_kg=mass, **look), terrain=terrain
    )


#: The stand-ins' sun: so far along +z that its direction and gain are the
#: same anywhere near the origin, as large as the shipped worlds' old sun
FAR_SUN_M = 1e20


def _far_sun(toward=(0.0, 0.0, 1.0), colour=(2.0, 2.0, 2.0)) -> StarGeometry:
    radius = FAR_SUN_M * math.sin(SUN_ANGULAR_RADIUS)
    star = StarLook(
        colour=colour,
        reference_distance_m=FAR_SUN_M,
        surface=None,
        corona=None,
        prominences=None,
        chromosphere=None,
    )
    return StarGeometry(np.multiply(toward, FAR_SUN_M), radius, star)


#: The worlds' stars' distance
SUN_DISTANCE_M = 1.5e11


def _sun(
    direction=(0.3, -0.8, 0.5), distance=SUN_DISTANCE_M, radius=None, **star
) -> BodyLook:
    """A star *distance* from the origin toward *direction*, its colour held
    there, as wide as the shipped worlds' old sun by default."""
    unit = np.asarray(direction, dtype=np.float64)
    unit /= np.linalg.norm(unit)
    if radius is None:
        radius = distance * math.sin(SUN_ANGULAR_RADIUS)
    star.setdefault("reference_distance_m", distance)
    star.setdefault("surface", SOLAR_SURFACE)
    star.setdefault("corona", CoronaLook())
    star.setdefault("prominences", ProminenceLook())
    star.setdefault("chromosphere", ChromosphereLook())
    return BodyLook(
        "sun",
        None,
        tuple(unit * distance),
        ground_ambient_light=(0.0, 0.0, 0.0),
        mass_kg=2e30,
        radius_m=radius,
        star=StarLook(**star),
    )


def _world(*bodies, camera_render=(0.0, 0.0, 0.0), sky=True):
    """A World over stand-in parts, without building any."""
    world = object.__new__(World)
    camera = MagicMock()
    camera.get_pos.return_value = LPoint3f(*camera_render)
    world.app = SimpleNamespace(camera=camera, render=MagicMock(), camLens=None)
    world.bodies = list(bodies)
    world.shadows = Shadows()
    for body in bodies:
        body.shadow = world.shadows.add(body.radius, body.position)
    world.shadows.set_sun([0.0, 0.0, 1.0])  # as world._sun below
    world.tracked = TrackedLights(NodePath("render"))
    world.light_scale = 1.0
    world.space_models = ModelLighting()
    world.casters = None
    world.atmospheres = MagicMock()
    world.atmospheres.light_at.return_value = (np.ones(3), np.full(3, 0.5))
    world.sky = MagicMock() if sky else None
    world.sun_light = world.ambient_light = None
    world._sun = np.array([0.0, 0.0, 1.0])
    world.star_geometry = _far_sun()  # toward +z, gain 1 near the origin
    world._sky_sun = None
    world.auto_exposure = None  # no auto-exposure
    world.star_disc = None
    world.star = world.home = None
    world._smooth_collisions = []
    world._sun_colour = np.array([2.0, 2.0, 2.0])
    world._space_ambient = np.array([0.1, 0.2, 0.3])
    world.fields = []
    world._ready, world._quiet_frames, world._ready_callbacks = False, 0, []
    world._field_looks = []
    world.cover = CloudCover()
    world._field_looks = []
    world.light_period = 1
    world._light_age = 0
    world.settings = WorldSettings()
    world._light_key = None
    world._light_job = None
    world._body_centres = world._body_radii = None
    world._clock = lambda: 0.0
    world._tier_clock = lambda: 0.0
    world._cloud_tiers = TierChooser(world.settings.clouds.march_warm)
    world._forced_tiers = {}
    return world


def _field(world, name="ring", ambient=None, loading=False):
    """A stand-in field added to a stand-in world."""
    field = MagicMock(loading=loading)
    field.reach.return_value = 0.0
    field.position = np.zeros(3)
    world.fields.append(field)
    world._field_looks.append(FieldLook(name, RING, rock_ambient_light=ambient))
    return field


# ── frames, ranges, light ──────────────────────────────────────────────────────


def test_the_far_plane_reaches_the_fields_rocks():
    """The far plane reaches as far as a field's rocks are drawn, past the
    bodies' and open space's: short of it, the biggest rocks were cut while
    a few pixels wide. Nearer fields leave it as it was."""
    from world_builder.world import SPACE_FAR_M

    space = _world()
    ring = _field(space)
    assert space.far_distance(np.zeros(3)) == SPACE_FAR_M
    ring.reach.return_value = 2.6e6
    assert space.far_distance(np.zeros(3)) == 2.6e6
    body = _body()
    world = _world(body)
    origin = np.array([0.0, 0.0, R + 1000.0])
    bodies_far = world.far_distance(origin)
    near = _field(world)
    near.reach.return_value = 0.5 * bodies_far
    assert world.far_distance(origin) == bodies_far
    near.reach.return_value = 2.0 * bodies_far
    assert world.far_distance(origin) == 2.0 * bodies_far


def test_update_works_around_the_camera():
    """The camera is render's origin plus its own render position: every part
    gets that, the terrain both."""
    body = _body()
    world = _world(body, camera_render=(1.0, 2.0, 3.0))
    origin = np.array([10.0, 20.0, R + 1000.0])

    world.update(origin, far=5e6)

    camera = origin + [1.0, 2.0, 3.0]
    (got, render), _ = body.terrain.update.call_args
    np.testing.assert_allclose(got, camera)
    np.testing.assert_allclose(render, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(world.atmospheres.update.call_args[0][0], camera)
    world.sky.update.assert_called_once()
    assert world.sky.update.call_args[0][1] == 5e6
    np.testing.assert_allclose(world.camera_world, camera)


def test_update_without_far_takes_the_far_distance():
    world = _world(_body())
    origin = np.array([0.0, 0.0, R + 1000.0])
    world.update(origin)
    assert world.sky.update.call_args[0][1] == world.far_distance(origin)


def test_open_space_is_a_world_without_bodies():
    """No planet: the sky, the sun and the lights alone, a fixed far
    distance, the bare sun and the space ambient light, nothing loading."""
    from world_builder.world import SPACE_FAR_M

    world = _world()
    origin = np.array([1e6, -2e6, 3e5])
    assert world.far_distance(origin) == SPACE_FAR_M
    direct, ambient = world.light_at(origin)
    np.testing.assert_allclose(direct, [2.0, 2.0, 2.0])
    np.testing.assert_allclose(ambient, [0.1, 0.2, 0.3])
    assert not world.loading
    world.update(origin)
    world.sky.update.assert_called_once()
    assert world.sky.update.call_args[0][1] == SPACE_FAR_M


def test_the_far_distance_covers_every_body():
    planet = _body()
    moon = _body("moon", MOON, position=(0.0, 1e7, 0.0))
    world = _world(planet, moon)
    origin = np.array([0.0, 0.0, R + 800.0])
    expected = system_far(
        [
            (R, R + 800.0, UNKNOWN_BOUNDS[1], 0.0),
            (
                MOON.radius_m,
                float(np.linalg.norm(origin - [0.0, 1e7, 0.0])),
                UNKNOWN_BOUNDS[1],
                UNKNOWN_BOUNDS[0],
            ),
        ]
    )
    assert world.far_distance(origin) == pytest.approx(expected)


def test_nearest_body_is_by_sea_level():
    planet = _body()
    moon = _body("moon", MOON, position=(0.0, 1e7, 0.0))
    world = _world(planet, moon)
    assert world.nearest([0.0, 0.0, R + 1e5]) is planet
    assert world.nearest([0.0, 1e7 - MOON.radius_m - 10.0, 0.0]) is moon


def test_gravity_field_pulls_toward_the_bodies():
    planet = _body(mass=6e24)
    moon = _body("moon", MOON, position=(0.0, 1e7, 0.0), mass=7e22)
    field = _world(planet, moon).gravity_field(g_constant=6.674e-11)
    g = field.acceleration([0.0, 0.0, R + 1e5])
    assert g[2] == pytest.approx(-6.674e-11 * 6e24 / (R + 1e5) ** 2, rel=1e-2)
    assert field.acceleration([0.0, 1e7 - MOON.radius_m, 0.0])[1] > 0


def test_light_through_the_air():
    planet = _body(atmosphere=AtmosphereParams())
    planet.atmosphere = 3
    world = _world(planet)
    direct, ambient = world.light_at([0.0, 0.0, R + 10.0])
    assert world.atmospheres.light_at.call_args[0][0] == 3
    np.testing.assert_allclose(direct, np.ones(3))


def test_panda_lights_are_the_light_at_the_camera_scaled():
    """Panda3D's lights take the world's light at the camera, times the
    world's light scale (for models with no tone map)."""
    planet = _body(atmosphere=AtmosphereParams())
    planet.atmosphere = 0
    world = _world(planet)
    world.light_scale = 0.5
    world.sun_light, world.ambient_light = MagicMock(), MagicMock()

    camera = np.array([0.0, 0.0, R + 10.0])
    world._light(camera, camera + world.tracked.positions())

    world.sun_light.node().set_color.assert_called_once_with((0.5, 0.5, 0.5, 1.0))
    world.ambient_light.node().set_color.assert_called_once_with(
        (0.25, 0.25, 0.25, 1.0)
    )


def test_airless_light_is_the_sun_or_the_shadow():
    moon = _body("moon", MOON, ground_ambient_light=(0.01, 0.01, 0.01))
    world = _world(moon)
    lit, ambient = world.light_at([0.0, 0.0, MOON.radius_m + 10.0])  # sun overhead
    np.testing.assert_allclose(lit, world._sun_colour)
    np.testing.assert_allclose(ambient, 0.01)
    dark, _ = world.light_at([0.0, 0.0, -MOON.radius_m - 10.0])  # night side
    np.testing.assert_allclose(dark, 0.0)


def test_a_moon_eclipses_the_light_on_the_planet():
    """Under a moon as wide as the sun, straight toward it: no sunlight,
    and the sky's light down to its floor; well off its shadow, both
    whole."""
    planet = _body(atmosphere=AtmosphereParams())
    planet.atmosphere = 0
    distance = MOON.radius_m / math.sin(SUN_ANGULAR_RADIUS) + R
    moon = _body("moon", MOON, position=(0.0, 0.0, distance))
    world = _world(planet, moon)
    direct, ambient = world.light_at([0.0, 0.0, R + 10.0])
    np.testing.assert_allclose(direct, 0.0, atol=1e-6)
    np.testing.assert_allclose(ambient, 0.5 * ECLIPSE_SKY_FLOOR, rtol=1e-4)
    side = [R * math.sin(1.2), 0.0, R * math.cos(1.2)]  # past the penumbra
    direct, ambient = world.light_at(side)
    np.testing.assert_allclose(direct, 1.0)
    np.testing.assert_allclose(ambient, 0.5)


def test_a_planet_eclipses_an_airless_moon():
    """A lunar eclipse: the moon's day side, behind the planet from the
    sun, is dark (its own shadow alone left it lit)."""
    planet = _body()
    moon = _body(
        "moon", MOON, position=(0.0, 0.0, -1e7), ground_ambient_light=(0.01,) * 3
    )
    world = _world(planet, moon)
    # The sun along +z: the planet stands between it and the moon.
    direct, _ = world.light_at([0.0, 0.0, -1e7 + MOON.radius_m + 10.0])
    np.testing.assert_allclose(direct, 0.0)


def test_lights_at_many_points_are_each_points_light():
    """The vectorised light is the single point's, point by point, each by
    its nearest body; sun_visibility is its eclipse share."""
    planet = _body(ground_ambient_light=(0.2, 0.2, 0.2))
    distance = MOON.radius_m / math.sin(SUN_ANGULAR_RADIUS) + R
    moon = _body(
        "moon", MOON, position=(0.0, 0.0, distance), ground_ambient_light=(0.01,) * 3
    )
    world = _world(planet, moon)
    rng = np.random.default_rng(2)
    points = rng.normal(size=(50, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    points = np.concatenate([points * (R + 100.0), points[:10] * 3e5 + moon.position])
    direct, ambient = world.lights_at(points)
    for point, d, a in zip(points, direct, ambient):
        one_d, one_a = world.light_at(point)
        np.testing.assert_allclose(d, one_d)
        np.testing.assert_allclose(a, one_a)
    visible = world.sun_visibility(points)
    assert visible[0] == pytest.approx(
        world.shadows.eclipse(points[0], world._sun, 0)[()]
    )
    assert visible.shape == (60,) and visible.min() >= 0.0


def test_one_light_call_lights_the_camera_the_nodes_and_the_sea():
    """The frame's lights come from one lights_at call: the camera's, each
    tracked node's and the near sea's, each the light where it is."""
    from world_builder.atmosphere import Atmospheres

    planet = _body(atmosphere=AtmosphereParams(), ocean=OceanLook())
    planet.atmosphere = 0
    planet.ocean = MagicMock(near=1.0)
    world = _world(planet)
    world.atmospheres = Atmospheres()
    world.atmospheres.add(R, AtmosphereParams())
    world.star_geometry = _far_sun((0.6, 0.0, 0.8))
    planet.sun_direction = np.array([0.6, 0.0, 0.8])
    world._sun = np.array([0.6, 0.0, 0.8])
    world.sun_light, world.ambient_light = MagicMock(), MagicMock()
    camera = np.array([0.0, 0.0, R + 300.0])
    ball = world.tracked.render.attach_new_node("ball")
    ball.set_pos(0.0, 2e5, 0.0)  # 200 km away, still near the planet
    world.track_light(ball)
    calls = []
    stages = world._lights_at_stages

    def counted(points, local=True):
        calls.append(len(points))
        return (yield from stages(points, local))

    world._lights_at_stages = counted

    world._light(camera, camera + world.tracked.positions())

    assert calls == [3]
    direct, ambient = world.light_at(camera)
    assert world.sun_light.node().set_color.call_args[0][0][:3] == pytest.approx(
        tuple(direct)
    )
    ball_sun = world.tracked.render.find("**/ball_sun").node().get_color()
    expected, _ = world.light_at(camera + [0.0, 2e5, 0.0])
    np.testing.assert_allclose(tuple(ball_sun)[:3], expected, rtol=1e-6)
    sea = np.array([0.0, 0.0, R])
    direct, ambient = world.light_at(sea)
    light = direct * 0.8 + ambient
    (sky,), kwargs = planet.ocean.set_light.call_args
    total = np.clip(light / planet.ocean_reference, 0.0, 1.5)
    np.testing.assert_allclose(sky + kwargs["sun"], total)
    np.testing.assert_allclose(kwargs["sun"], total * direct * 0.8 / light)


def test_the_clouds_shade_the_sun_not_the_sky_nor_the_near_sea():
    """A body's clouds dim the sunlight under them (their CPU twin, with
    the world's step count), not the sky light; the near sea's light leaves
    them out (its shader shades it per pixel); no steps, no cloud shadow."""
    from world_builder.shadows import ShadowSettings

    planet = _body(ground_ambient_light=(0.2, 0.2, 0.2))
    planet.clouds = MagicMock()
    planet.clouds.sun_visibility.side_effect = lambda points, sun, steps: np.full(
        len(points), 0.25
    )
    world = _world(planet)
    points = np.array([[0.0, 0.0, R + 10.0], [0.0, 1e3, R + 10.0]])

    direct, ambient = world.lights_at(points)
    np.testing.assert_allclose(direct, 0.25 * world._sun_colour[None].repeat(2, 0))
    np.testing.assert_allclose(ambient, 0.2)
    steps = planet.clouds.sun_visibility.call_args[0][2]
    assert steps == world.shadows.settings.cloud_shadow_steps > 0
    np.testing.assert_allclose(world.sun_visibility(points), 0.25)
    direct, _ = world.lights_at(points, local=[True, False])
    np.testing.assert_allclose(direct[1], world._sun_colour)
    np.testing.assert_allclose(direct[0], 0.25 * world._sun_colour)

    world.shadows.set_settings(ShadowSettings(cloud_shadow_steps=0))
    planet.clouds.sun_visibility.reset_mock()
    np.testing.assert_allclose(world.sun_visibility(points), 1.0)
    planet.clouds.sun_visibility.assert_not_called()


def test_the_mountains_shade_the_sun_where_asked():
    """A body's shadow map dims its sunlight with the clouds' term, at the
    sun's angular radius, but not the near sea's (shaded per pixel)."""
    planet = _body(ground_ambient_light=(0.2, 0.2, 0.2))
    planet.shadow_map = MagicMock()
    planet.shadow_map.visibility.side_effect = lambda points, radius: np.full(
        len(points), 0.5
    )
    world = _world(planet)
    points = np.array([[0.0, 0.0, R + 10.0], [0.0, 1e3, R + 10.0]])
    direct, ambient = world.lights_at(points, local=[True, False])
    np.testing.assert_allclose(direct[0], 0.5 * world._sun_colour)
    np.testing.assert_allclose(direct[1], world._sun_colour)
    np.testing.assert_allclose(ambient, 0.2)
    radius = planet.shadow_map.visibility.call_args[0][1]
    assert radius == world.shadows.sun_angular_radius
    np.testing.assert_allclose(world.sun_visibility(points), 0.5)


def test_a_tracked_node_is_lit_where_it_is():
    """A ball in the moon's umbra goes dark while the camera, outside the
    shadow, keeps the sun; untracked, it takes the camera's light again."""
    planet = _body()
    distance = MOON.radius_m / math.sin(SUN_ANGULAR_RADIUS) + R
    moon = _body("moon", MOON, position=(0.0, 0.0, distance))
    world = _world(planet, moon)
    world.light_scale = 0.5
    world.sun_light, world.ambient_light = MagicMock(), MagicMock()
    origin = np.array([R * math.sin(1.2), 0.0, R * math.cos(1.2) + 10.0])
    ball = world.tracked.render.attach_new_node("ball")
    ball.set_pos(*(np.array([0.0, 0.0, R + 10.0]) - origin))
    world.track_light(ball)

    world.update(origin)

    camera_sun = world.sun_light.node().set_color.call_args[0][0]
    assert camera_sun[:3] == pytest.approx((1.0, 1.0, 1.0))  # 2.0 * 0.5
    ball_sun = world.tracked.render.find("**/ball_sun").node()
    assert tuple(ball_sun.get_color())[:3] == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    ball_sky = world.tracked.render.find("**/ball_ambient").node().get_color()
    expected = 0.5 * np.asarray(planet.look.ground_ambient_light) * ECLIPSE_SKY_FLOOR
    np.testing.assert_allclose(tuple(ball_sky)[:3], expected, rtol=1e-4)
    world.untrack_light(ball)
    assert world.tracked.render.find("**/ball_sun").is_empty()


def test_a_shaded_node_takes_its_nearest_bodys_inputs():
    """World gives a node tracked with shader=True the inputs of the body
    nearest it, every update; untracked, its own shader state is back."""
    planet = _body()
    moon = _body("moon", position=(0.0, 0.0, 5e6))
    world = _world(planet, moon)
    planet.models, moon.models = ModelLighting(), ModelLighting()
    ball = world.tracked.render.attach_new_node("ball")
    own = Shader.make(Shader.SL_GLSL, "#version 330\nvoid main(){}", "")
    ball.set_shader(own)
    ball.set_pos(0.0, 0.0, R + 10.0)
    world.track_light(ball, shader=True)
    origin = np.zeros(3)

    world.update(origin)
    attrib = ball.get_attrib(ShaderAttrib)
    assert attrib.get_shader() == model_shader()
    assert attrib == planet.models.inputs.get_attrib(ShaderAttrib)

    ball.set_pos(0.0, 0.0, 5e6 - R - 10.0)  # by the moon
    world.update(origin)
    assert ball.get_attrib(ShaderAttrib) == moon.models.inputs.get_attrib(ShaderAttrib)

    world.track_light(ball, shader=False)  # lit by its own lights only now
    assert ball.get_attrib(ShaderAttrib).get_shader() == own
    world.track_light(ball, shader=True)
    world.update(origin)
    world.untrack_light(ball)
    assert ball.get_attrib(ShaderAttrib).get_shader() == own


# ── loading, collision ─────────────────────────────────────────────────────────


def test_loading_waits_for_every_terrain_and_cloud_layer():
    planet, moon = _body(), _body("moon", MOON)
    planet.clouds = SimpleNamespace(stats={"pending": 0})
    world = _world(planet, moon)
    assert not world.loading
    moon.terrain.loading = True
    assert world.loading
    moon.terrain.loading = False
    planet.clouds.stats["pending"] = 2
    assert world.loading


def test_the_far_plane_reaches_the_cirrus_above_the_mountains():
    """The far plane reaches the cirrus's far limb when it is higher than
    any ground."""
    planet = _body()
    planet.terrain.planet.height_bounds = (-1000.0, 3000.0)
    world = _world(planet)
    origin = np.array([0.0, 0.0, R + 800.0])
    bare = world.far_distance(origin)
    planet.clouds = SimpleNamespace(high_slab=HIGH_SLAB)
    far = world.far_distance(origin)
    mid = HIGH_SLAB[0] + 0.5 * HIGH_SLAB[1]
    assert far > bare
    assert far == pytest.approx(planet_far(R, R + 800.0, mid, 0.0))


def test_collision_for_the_chosen_bodies():
    planet, moon = _body(), _body("moon", MOON)
    world = _world(planet, moon)
    world.enable_collision("mask", bodies=["planet"], max_distance=5.0)
    planet.terrain.enable_collision.assert_called_once_with(
        "mask", name="terrain", max_distance=5.0
    )
    moon.terrain.enable_collision.assert_not_called()
    world.enable_collision("mask")
    moon.terrain.enable_collision.assert_called_once()


def _field_stub(name):
    field = MagicMock()
    field.enable_collision.return_value = f"{name} node"
    return field


def test_collision_covers_the_fields_with_one_name():
    planet = _body()
    world = _world(planet)
    ring, cube = _field_stub("ring"), _field_stub("cube")
    world.fields = [ring, cube]
    world._field_looks = [SimpleNamespace(name="ring"), SimpleNamespace(name="cube")]

    made = world.enable_collision(
        "mask", name="terrain", max_distance=7.0, include_ocean=False, samples=3
    )

    planet.terrain.enable_collision.assert_called_once_with(
        "mask", name="terrain", max_distance=7.0, include_ocean=False
    )
    for field in (ring, cube):
        field.enable_collision.assert_called_once_with(
            "mask", name="terrain", max_distance=7.0, samples=3
        )
    assert made.fields == ["ring node", "cube node"]
    assert made.bodies == [planet.terrain.enable_collision.return_value]

    ring.enable_collision.reset_mock()
    cube.enable_collision.reset_mock()
    world.enable_collision("mask", bodies=(), fields=["cube"])
    ring.enable_collision.assert_not_called()
    cube.enable_collision.assert_called_once_with(
        "mask", name="terrain", max_distance=COLLISION_RANGE_FIELDS_M
    )
    world.enable_collision("mask", fields=())
    assert cube.enable_collision.call_count == 1

    world.disable_collision()
    ring.disable_collision.assert_called_once()
    planet.terrain.disable_collision.assert_called_once()


def test_collision_refuses_what_it_does_not_know():
    world = _world(_body())
    with pytest.raises(ValueError, match="no field called.*nope"):
        world.enable_collision("mask", fields=["nope"])
    with pytest.raises(ValueError, match="no body called.*nope"):
        world.enable_collision("mask", bodies=["nope"])
    with pytest.raises(TypeError, match="speed"):
        world.enable_collision("mask", speed=1)


def test_altitude_is_the_nearest_bodys():
    planet = _body()
    moon = _body("moon", MOON, position=(1e8, 0.0, 0.0))
    world = _world(planet, moon)
    planet.terrain.query.height_at.return_value = 2000.0
    point = np.array([0.0, 0.0, R + 700.0 + 2000.0])

    assert world.altitude_at(point) == pytest.approx(700.0)
    relative = planet.terrain.query.height_at.call_args.args[0]
    np.testing.assert_allclose(relative, point)
    # Only what is already generated, unless asked
    assert planet.terrain.query.height_at.call_args.kwargs == {"generate": False}
    world.altitude_at(point, generate=True)
    assert planet.terrain.query.height_at.call_args.kwargs == {"generate": True}
    # Under the ground: 0
    assert world.altitude_at(np.array([0.0, 0.0, R])) == 0.0


def test_up_is_against_gravity_unless_negligible():
    planet = _body(mass=9.8 * R**2)  # 9.8 m/s2 at the surface, G = 1
    world = _world(planet)
    near = np.array([0.6, 0.0, 0.8]) * (R + 10_000.0)
    np.testing.assert_allclose(world.up_at(near), [0.6, 0.0, 0.8])
    # The field is built once per G
    first = world._gravity_fields[1.0]
    world.up_at(near)
    assert world._gravity_fields[1.0] is first
    # Too weak far away (or by a higher threshold): no "up"
    assert world.up_at(near * 1e6) is None  # below MIN_GRAVITY_NORM
    assert MIN_GRAVITY_NORM == 0.1
    assert world.up_at(near, minimum=100.0) is None


def test_altitude_and_up_in_open_space():
    world = _world()
    assert world.altitude_at([1e6, 0.0, 0.0]) == np.inf
    assert world.up_at([1e6, 0.0, 0.0]) is None


def test_gravity_is_the_bodies_pull():
    planet = _body(mass=9.8 * R**2)  # 9.8 m/s2 at the surface, G = 1
    world = _world(planet)
    surface = np.array([0.0, 0.0, R])
    np.testing.assert_allclose(world.gravity_at(surface), [0.0, 0.0, -9.8])
    # The same field as up_at's, built once per G
    assert world._gravity_fields[1.0] is not None
    np.testing.assert_allclose(world.up_at(surface), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(
        world.gravity_at(surface, g_constant=2.0), [0.0, 0.0, -19.6]
    )
    # Open space: none
    np.testing.assert_array_equal(_world().gravity_at([1e6, 0.0, 0.0]), np.zeros(3))


def test_air_is_the_nearest_bodys_up_to_its_top():
    planet = _body()
    rock = _body("rock", MOON, position=(1e8, 0.0, 0.0))
    planet.atmosphere = 0
    world = _world(planet, rock)
    params = AtmosphereParams()
    world.atmospheres.params.return_value = params
    up = np.array([0.0, 0.0, 1.0])

    assert world.in_atmosphere_at(up * R)
    assert world.air_density_at(up * R) == pytest.approx(1.0)
    # Below sea level: as at sea level
    assert world.air_density_at(up * (R - 100.0)) == pytest.approx(1.0)
    # One scale height up: 1/e
    point = up * (R + params.rayleigh_height_m)
    assert world.air_density_at(point) == pytest.approx(math.exp(-1.0))
    # At the top and above: none
    for point in (up * (R + params.height_m), up * (R + 2.0 * params.height_m)):
        assert not world.in_atmosphere_at(point)
        assert world.air_density_at(point) == 0.0
    world.atmospheres.params.assert_called_with(0)
    # Airless body, open space: none
    near_rock = np.array([1e8, 0.0, MOON.radius_m + 10.0])
    assert not world.in_atmosphere_at(near_rock)
    assert world.air_density_at(near_rock) == 0.0
    assert not _world().in_atmosphere_at(up)
    assert _world().air_density_at(up) == 0.0


def test_temperature_is_the_climates_cooled_with_height():
    planet = _body()
    planet.terrain.planet = Planet(EARTHLIKE)
    world = _world(planet)
    direction = np.array([0.6, 0.0, 0.8])
    sea_level = planet.terrain.planet.low_band(direction[None, :])[0, LOW_TEMPERATURE]

    assert world.temperature_at(direction * R) == pytest.approx(sea_level)
    lapse = EARTHLIKE.climate.temperature.altitude_cooling_c_per_m
    assert world.temperature_at(direction * (R + 1000.0)) == pytest.approx(
        sea_level - 1000.0 * lapse
    )
    # Not below absolute zero
    assert world.temperature_at(direction * 1e9) == ABSOLUTE_ZERO_C
    # Not modelled: open space, a body without terrain
    assert _world().temperature_at(direction) == 0.0
    planet.terrain = None
    assert world.temperature_at(direction * R) == 0.0


def test_wind_is_still_for_now():
    world = _world(_body())
    np.testing.assert_array_equal(world.wind_at([0.0, 0.0, R]), np.zeros(3))
    np.testing.assert_array_equal(_world().wind_at([0.0, 0.0, R]), np.zeros(3))


def test_translucent_surfaces_read_the_nearest_cloudy_bodys_clouds():
    planet = _body()
    moon = _body("moon", MOON, position=(1e8, 0.0, 0.0))
    airless = _body("rock", MOON, position=(2e8, 0.0, 0.0))
    planet.clouds = MagicMock()
    moon.clouds = MagicMock()
    world = _world(planet, moon, airless)
    near_moon = np.array([1e8, 0.0, 3e5])
    assert world._cover_inputs(near_moon) is moon.clouds.cover_inputs.return_value
    # The nearest body has no clouds: the nearest that has
    near_rock = np.array([2e8, 0.0, 3e5])
    assert world._cover_inputs(near_rock) is moon.clouds.cover_inputs.return_value
    assert _world()._cover_inputs(near_rock) is None
    node = NodePath("shield")
    world.track_translucent(node)
    assert world.cover.nodes == [node]
    world.untrack_translucent(node)
    assert world.cover.nodes == []


def test_body_by_name():
    planet = _body()
    world = _world(planet)
    assert world.body("planet") is planet
    with pytest.raises(KeyError):
        world.body("nope")


# ── ocean ──────────────────────────────────────────────────────────────────────


def _sea(look=OceanLook()):
    """A Sea over stand-ins: what its altitude band and its chart do."""
    sea = object.__new__(Sea)
    sea.near_look_fade_altitudes_m = look.near_look_fade_altitudes_m
    sea.wave_reanchor_distance_m = look.wave_reanchor_distance_m
    sea.terrain = MagicMock(radius=R, position=np.zeros(3))
    sea.terrain.to_render.side_effect = lambda p: np.asarray(p)
    sea.terrain.spec.has_ocean = True
    sea.app = MagicMock()
    sea.frame = MagicMock()
    sea.refl_buffer = MagicMock()
    sea._showing = None
    sea._frame_inputs = MagicMock()
    sea._phase_view = np.zeros(64, np.float32)
    sea._anchor = None
    return sea


def test_the_near_look_fades_through_its_band():
    sea = _sea()
    sea._place = MagicMock()
    sea._mirror = MagicMock()
    sea._drift_swell = MagicMock()
    sea._clock = lambda: 1.0
    sea._directions = np.zeros((64, 2))
    sea._chart_xy = (0.0, 0.0)
    low, high = OceanLook().near_look_fade_altitudes_m
    up = TangentFrame.at(10.0, 20.0).up
    sea.update(up * (R + low - 1.0))
    assert sea.near == 1.0
    sea.terrain.set_sea_near.assert_called_with(True)
    sea.update(up * (R + 0.5 * (low + high)))
    assert sea.near == pytest.approx(0.5)
    sea.update(up * (R + high + 1.0))
    assert sea.near == 0.0
    sea.refl_buffer.set_active.assert_called_with(False)
    sea.terrain.set_sea_near.assert_called_with(False)
    sea.terrain.spec.has_ocean = False  # a dry planet: never the near look
    sea.update(up * (R + 10.0))
    assert sea.near == 0.0


def test_the_waves_stay_anchored_then_re_anchor():
    sea = _sea()
    start = TangentFrame.at(10.0, 20.0).up
    sea._place(start)
    assert sea._chart_xy == (0.0, 0.0)
    near = TangentFrame.at(10.0 + math.degrees(10e3 / R), 20.0).up  # 10 km north
    sea._place(near)
    gx, gy = sea._chart_xy
    assert gx == pytest.approx(0.0, abs=1.0) and gy == pytest.approx(10e3, rel=1e-3)
    far = TangentFrame.at(10.0 + math.degrees(60e3 / R), 20.0).up  # past 50 km
    sea._place(far)
    assert sea._chart_xy == (0.0, 0.0)


# ── a whole world ──────────────────────────────────────────────────────────────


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


def test_a_whole_world(window, monkeypatch):
    """A planet with air, clouds (and cirrus) and ocean, and an airless moon,
    under a sky: one pool, one air, the parts wired, the sea's frame on the
    nadir's tangent plane, Panda3D's lights on, and all of it gone after
    destroy."""
    window.camLens.set_near_far(1.0, 600e3)
    frame = TangentFrame.at(30.0, 40.0)
    low = WorldSettings.preset("low")
    low_with_object_shadows = replace(
        low, shadows=replace(low.shadows, object_shadows=True)
    )
    world = World(
        window,
        bodies=[
            BodyLook(
                "planet",
                EARTHLIKE,
                atmosphere=AtmosphereParams(),
                climate=_climate(2200.0, cirrus_base_m=12000.0),
                ocean=OceanLook(),
                mass_kg=5.97e24,
            ),
            BodyLook("moon", MOON, position_m=tuple(frame.up * 1e7), mass_kg=7.35e22),
            _sun(frame.up + frame.north),
        ],
        sky=SkyLook(),
        settings=low_with_object_shadows,
        backend="inline",
        clock=lambda: 2.0,
    )
    shutdowns = []
    monkeypatch.setattr(world.executor, "shutdown", lambda: shutdowns.append(1))
    depth = ReversedDepthCamera(window)
    world.use_depth_camera(depth)
    try:
        planet, moon = world.body("planet"), world.body("moon")
        assert planet.terrain.executor is world.executor
        assert moon.terrain.executor is world.executor
        assert planet.clouds.volume.executor is world.executor
        assert planet.atmosphere == 0 and moon.atmosphere is None
        # Drawn by the view's camera (both its bits)
        assert not world.sky.node.is_hidden(NEAR_CAMERA_MASK | FAR_CAMERA_MASK)

        origin = frame.up * (R + 300.0)
        # A ball drawn by the model shader, casting its shadow.
        ball = window.loader.load_model("models/smiley")
        ball.reparent_to(window.render)
        ball.set_pos(window.camera.get_pos(window.render) + (0.0, 50.0, 0.0))
        world.track_light(ball, cast=True, shader=True)
        for _ in range(2):
            depth.update(world.far_distance(origin))
            world.update(origin, far=depth.far)
            window.graphicsEngine.render_frame()
        assert world.casters._on[0] == 1
        shading = world.settings.models.shading
        assert ball.get_attrib(ShaderAttrib).get_shader() == model_shader(shading)
        # The sky's table reaches the models (the sky-reflection tier)
        assert planet.models.inputs.get_shader_input("uSkyView").get_texture() == (
            world.sky.view.texture
        )
        # The models' tier is live: the next update gives the ball its shader
        world.set_settings(
            dataclasses.replace(world.settings, models=ModelSettings(PBR_FULL))
        )
        world.update(origin, far=depth.far)
        assert ball.get_attrib(ShaderAttrib).get_shader() == model_shader(PBR_FULL)
        window.graphicsEngine.render_frame()
        world.untrack_light(ball)
        ball.remove_node()

        assert planet.ocean.near == 1.0
        # The low preset's cap: the convective genus alone, under the
        # weather's cirrus at the climate's slab
        assert low.clouds.genera == "convective"
        assert planet.clouds.genera.genera == ("convective",)
        assert planet.clouds.volume.high_slab == (12000.0, 1500.0)
        # The cirrus family is the march's high layer, as the weather has it
        assert planet.clouds.volume.high_genera[0] == "cirrus"
        assert set(planet.clouds.volume.high_genera) <= {
            "cirrus",
            "cirrostratus",
            "cirrocumulus",
        }
        # The sea's plane is the tangent plane at the camera's nadir (the
        # camera is wherever earlier tests left it, near render's origin)
        nadir = world.camera_world / np.linalg.norm(world.camera_world)
        up = planet.ocean.frame.get_quat(window.render).get_up()
        np.testing.assert_allclose(np.array(up), nadir, atol=1e-5)
        assert window.render.has_light(world.sun_light)
        assert world.sun_light.node().get_color()[0] > 0.0
    finally:
        depth.destroy()
        world.destroy()
    assert shutdowns == [1]
    assert world.bodies == [] and world.sky is None and world.casters is None
    assert not window.render.find("**/planet_sea_frame")
    assert not window.render.find("**/planet_clouds")


def test_open_space_builds_and_draws(window):
    """A world of the sky, the sun and the lights alone (no body), as a space
    level has: built, drawn, its lights the bare sun, gone after destroy."""
    world = World(
        window,
        bodies=[_sun()],
        sky=SkyLook(),
        settings=WorldSettings.preset("low"),
        backend="inline",
        light_scale=0.5,
        space_ambient=(0.1, 0.1, 0.2),
    )
    try:
        assert world.bodies == [world.star] and not world.loading
        for _ in range(2):
            world.update(np.array([5e6, 0.0, 0.0]), far=1e6)
            window.graphicsEngine.render_frame()
        sun = np.array(world.sun_light.node().get_color())[:3]
        # 5,000 km off the reference distance: 1e-4 of the light
        np.testing.assert_allclose(
            sun,
            0.5
            * np.array(
                StarLook(
                    surface=None, corona=None, prominences=None, chromosphere=None
                ).colour
            ),
            rtol=1e-4,
        )
        ambient = np.array(world.ambient_light.node().get_color())[:3]
        np.testing.assert_allclose(ambient, [0.05, 0.05, 0.1], rtol=1e-6)
    finally:
        world.destroy()
    assert world.sky is None or world.sky.node.is_empty()


def test_a_world_without_sun_nor_ambient_gives_no_light(window):
    """No star, space_ambient=None (a file's missing keys): the lights at
    the camera are black, and the sky draws no sun."""
    world = World(
        window,
        bodies=[],
        sky=SkyLook(),
        settings=WorldSettings.preset("low"),
        backend="inline",
        space_ambient=None,
    )
    try:
        for _ in range(2):
            world.update(np.array([5e6, 0.0, 0.0]), far=1e6)
            window.graphicsEngine.render_frame()
        sun = np.array(world.sun_light.node().get_color())[:3]
        ambient = np.array(world.ambient_light.node().get_color())[:3]
        np.testing.assert_array_equal(sun, 0.0)
        np.testing.assert_array_equal(ambient, 0.0)
        # its dark stand-in has no surface: no disc drawn, no magma
        assert world.star_geometry.star.surface is None
        assert world.star_disc is None
    finally:
        world.destroy()


def test_extra_views_see_the_fields_too(window):
    """update(views=...) gives the fields the main camera and the others (a
    rear-view mirror's); without, the app's alone."""
    world = World(
        window,
        bodies=[_sun()],
        settings=WorldSettings.preset("low"),
        backend="inline",
        fields=[FieldLook("ring", RING, far_m=200_000.0)],
    )
    seen = []
    field = world.field("ring")
    real = field.update
    field.update = lambda *args, cameras=None: (
        seen.append(cameras) or real(*args, cameras=cameras)
    )
    mirror = window.render.attach_new_node(Camera("mirror"))
    try:
        world.update(np.zeros(3), far=1e6)
        world.update(np.zeros(3), far=1e6, views=[mirror])
        assert seen[0] is None
        assert seen[1] == [window.cam, mirror]
    finally:
        mirror.remove_node()
        world.destroy()


def test_every_terrain_is_solid_from_the_start(window):
    """Bodies' ground and fields' rocks get a "terrain" collision node with
    the world's mask, no call needed; None leaves them out."""
    native = pytest.importorskip("world_builder.terrain.native")
    mask = BitMask32.bit(3)

    def build(**args):
        return World(
            window,
            bodies=[BodyLook("moon", MOON, mass_kg=7.35e22), _sun()],
            settings=WorldSettings.preset("low"),
            backend="inline",
            fields=[FieldLook("ring", RING, position_m=(1e7, 0.0, 0.0))],
            **args,
        )

    try:
        world = build(collision_mask=mask)
    except native.NativeCollisionError as error:
        pytest.skip(f"No native collision: {error}")
    try:
        ground = world.body("moon").terrain.collision
        rocks = world.field("ring").collision
        assert ground is not None and rocks is not None
        assert ground.node.name == rocks.node.name == "terrain"
        assert ground.node.node().get_into_collide_mask() == mask
        assert rocks.node.node().get_into_collide_mask() == mask
        world.disable_collision()
        assert world.body("moon").terrain.collision is None
        assert world.field("ring").collision is None
    finally:
        world.destroy()
    world = build(collision_mask=None)
    try:
        assert world.body("moon").terrain.collision is None
        assert world.field("ring").collision is None
    finally:
        world.destroy()


def test_a_missing_native_library_stops_the_load(window, monkeypatch):
    """Solid terrain is not optional: no library, no world (and nothing left
    behind)."""
    from world_builder.terrain.terrain import Terrain

    native = pytest.importorskip("world_builder.terrain.native")

    def missing(*args, **kwargs):
        raise native.NativeCollisionError("not built")

    monkeypatch.setattr(Terrain, "enable_collision", missing)
    with pytest.raises(native.NativeCollisionError):
        World(
            window,
            bodies=[BodyLook("moon", MOON, mass_kg=7.35e22), _sun()],
            settings=WorldSettings.preset("low"),
            backend="inline",
        )
    # ... unless nothing is to be solid
    world = World(
        window,
        bodies=[BodyLook("moon", MOON, mass_kg=7.35e22), _sun()],
        settings=WorldSettings.preset("low"),
        backend="inline",
        collision_mask=None,
    )
    world.destroy()


def test_a_sun_with_a_position_is_seen_where_it_is_and_moved(window):
    """The star: its direction and disc from the camera, its light by the
    inverse square of the distance, moved by set_sun (round the camera in
    open space, its distance kept) or set_sun_position."""
    sun = _sun(
        (0.0, 0.6, 0.8),
        distance=5e11,
        radius=7e8,
        reference_distance_m=2.5e11,
        colour=(2.0, 1.0, 0.5),
    )
    world = World(
        window,
        bodies=[sun],
        settings=WorldSettings.preset("low"),
        backend="inline",
    )
    try:
        np.testing.assert_allclose(world.sun, [0.0, 0.6, 0.8])
        assert world.shadows.sun_angular_radius == pytest.approx(math.asin(7e8 / 5e11))
        direct, _ = world.light_at((0.0, 0.0, 0.0))
        np.testing.assert_allclose(direct, [0.5, 0.25, 0.125])  # (2.5 / 5)^2
        # Twice as near, four times as bright, and seen from there
        direct, _ = world.light_at((0.0, 1.5e11, 2e11))
        np.testing.assert_allclose(direct, [2.0, 1.0, 0.5])
        # Moved round the camera (the origin, no body), its distance kept
        world.set_sun((1.0, 0.0, 0.0))
        np.testing.assert_allclose(world.star_geometry.position, [5e11, 0, 0])
        np.testing.assert_allclose(world.star.position, [5e11, 0, 0])
        np.testing.assert_allclose(world.sun, [1.0, 0.0, 0.0])
        world.set_sun_position((0.0, 0.0, 2.5e11))
        np.testing.assert_allclose(world.sun, [0.0, 0.0, 1.0])
        np.testing.assert_allclose(world.light_at((0.0, 0.0, 0.0))[0], [2.0, 1.0, 0.5])
    finally:
        world.destroy()


def test_a_sun_with_a_mass_is_a_body(window):
    """The star is a body: it pulls (gravity_field, up_at), is the nearest
    body near it, has an altitude over its surface, is within the far
    distance, and is solid: a plane tangent to it under the camera."""
    from panda3d.core import (
        CollisionHandlerQueue,
        CollisionNode,
        CollisionSphere,
        CollisionTraverser,
    )

    radius = 7e8
    centre = np.array([0.0, 0.0, -radius])  # its surface through the origin
    sun = _sun(centre, distance=radius, radius=radius)
    sun = replace(sun, mass_kg=1400.0 * 4 / 3 * math.pi * radius**3)
    world = World(
        window,
        bodies=[sun],
        settings=WorldSettings.preset("low"),
        backend="inline",
        collision_mask=BitMask32.bit(5),
    )
    window.camera.set_pos(0.0, 0.0, 0.0)
    try:
        body = world.body("sun")
        assert body is world.star and body.terrain is None and body.parts() == []
        assert body.mass == pytest.approx(1400.0 * 4 / 3 * math.pi * radius**3)
        point = np.array([0.0, 0.0, 300.0])
        g = world.gravity_field(1e-9).acceleration(point[None])[0]
        np.testing.assert_allclose(
            g, [0, 0, -1e-9 * body.mass / (radius + 300.0) ** 2], rtol=1e-9
        )
        np.testing.assert_allclose(world.up_at(point, 1e-9, minimum=0.0), [0, 0, 1])
        assert world.nearest(point) is body
        assert world.altitude_at(point) == pytest.approx(300.0)
        assert world.far_distance(point) >= 2 * radius

        origin = np.array([0.0, 0.0, 50.0])  # the camera 50 m over it
        world.update(origin)
        queue = CollisionHandlerQueue()
        traverser = CollisionTraverser()
        ball = CollisionNode("ball")
        ball.add_solid(CollisionSphere(0.0, 0.0, 0.0, 1.0))
        ball.set_from_collide_mask(BitMask32.bit(5))
        ball_np = window.render.attach_new_node(ball)
        traverser.add_collider(ball_np, queue)
        try:
            for height, hit in ((-49.5, True), (-48.0, False)):  # render frame
                ball_np.set_pos(0.0, 0.0, height)
                traverser.traverse(window.render)
                assert (queue.get_num_entries() > 0) is hit, height
            # Out of range, 1000 km up: the sphere, whole
            world.update(np.array([0.0, 0.0, 1e6]))
            for height, hit in ((-1e6 - 500.0, True), (-5e5, False)):
                ball_np.set_pos(0.0, 0.0, height)
                traverser.traverse(window.render)
                assert (queue.get_num_entries() > 0) is hit, height
            ball_np.set_pos(0.0, 2e9, 0.0)  # far round it: clear
            traverser.traverse(window.render)
            assert queue.get_num_entries() == 0
        finally:
            ball_np.remove_node()
    finally:
        world.destroy()


def test_the_exposure_follows_the_sun_s_distance(window):
    """Twice as near the sun (four times its light), the exposure factor is
    4^-k, eased toward over adaptation_s; 1 at the reference distance."""
    sun = _sun((0.0, 0.0, 1.0), distance=4e11, radius=7e8)
    now = [0.0]
    world = World(
        window,
        bodies=[sun],
        settings=WorldSettings.preset("low"),
        backend="inline",
        clock=lambda: now[0],
        auto_exposure=AutoExposureLook(compensation=0.8, adaptation_s=1.0),
        auto_exposure_on=True,
    )
    window.camera.set_pos(0.0, 0.0, 0.0)
    try:
        world.update(np.zeros(3))
        assert world.auto_exposure_factor == 1.0
        near = np.array([0.0, 0.0, 2e11])
        world.update(near)  # no time passed: still the eye's
        assert world.auto_exposure_factor == pytest.approx(1.0)
        now[0] = 1.0  # one time constant: 63 % of the way, in log
        world.update(near)
        target = 4.0**-0.8
        assert world.auto_exposure_factor == pytest.approx(
            target ** (1.0 - math.exp(-1.0))
        )
        now[0] = 30.0
        world.update(near)
        assert world.auto_exposure_factor == pytest.approx(target)
        exposure = world.space_models.inputs.get_shader_input("uExposure")
        assert exposure.get_vector()[0] == pytest.approx(0.9 * target, rel=1e-6)
        # Off: every part's look's own exposure (the home's), at once
        world.auto_exposure_on = False
        world.update(near)
        assert world.auto_exposure_factor == 1.0
        exposure = world.space_models.inputs.get_shader_input("uExposure")
        assert exposure.get_vector()[0] == pytest.approx(0.9, rel=1e-6)
        # On again: straight to the target, no easing from the looks'
        world.auto_exposure_on = True
        world.update(near)
        assert world.auto_exposure_factor == pytest.approx(target)
    finally:
        world.destroy()


def test_the_auto_exposure_is_off_by_default(window):
    """Far from the sun's reference distance, the looks' exposure stays: the
    auto-exposure is the game's to switch on, and never on without a look."""
    sun = _sun((0.0, 0.0, 1.0), distance=4e11, radius=7e8)
    world = World(
        window, bodies=[sun], settings=WorldSettings.preset("low"), backend="inline"
    )
    try:
        assert not world.auto_exposure_on
        world.update(np.array([0.0, 0.0, 3e11]))  # 16 times the light
        assert world.auto_exposure_factor == 1.0
    finally:
        world.destroy()
    world = World(
        window,
        bodies=[sun],
        settings=WorldSettings.preset("low"),
        backend="inline",
        auto_exposure=None,
    )
    try:
        world.auto_exposure_on = True
        assert not world.auto_exposure_on
    finally:
        world.destroy()


def test_the_exposure_factor_is_clamped():
    look = AutoExposureLook(compensation=1.0, factor_range=(0.5, 2.0))
    assert look.factor(1.0) == 1.0
    assert look.factor(100.0) == 0.5
    assert look.factor(0.01) == 2.0
    for bad in (
        {"factor_range": (0.0, 2.0)},
        {"factor_range": (0.5, 0.9)},
        {"adaptation_s": -1.0},
    ):
        with pytest.raises(ValueError):
            AutoExposureLook(**bad)


def test_a_ring_in_open_space(window):
    """A world of a ring alone: built on the world's pool and settings,
    loaded, drawn (rocks and haze), set, and gone after destroy."""
    world = World(
        window,
        bodies=[_sun()],
        settings=WorldSettings.preset("low"),
        backend="inline",
        clock=lambda: 4.0,
        fields=[FieldLook("ring", RING, far_m=200_000.0)],
    )
    try:
        ring = world.field("ring")
        assert ring.executor is world.executor
        assert ring.settings == world.settings.asteroids
        assert ring.far == 200_000.0
        origin = np.array([2.5e6, 0.0, 5000.0])
        for _ in range(300):
            world.update(origin, far=1e6)
            window.graphicsEngine.render_frame()
            if not world.loading:
                break
        assert not world.loading
        assert ring.population.count > 0
        high = WorldSettings.preset("high")
        world.set_settings(high)
        assert ring.settings == high.asteroids
    finally:
        world.destroy()
    assert world.fields == [] and ring.root.is_empty()


def _staged(world):
    """Stand-in light stages recording what runs: ("stage", n) per stage,
    "set" when the lights are set (the last), "all" for a reckoning at once."""
    log = []

    def stages(camera, tracked):
        for n in range(1, LIGHT_STAGES):
            log.append(("stage", n))
            yield
        log.append(("stage", LIGHT_STAGES))
        log.append("set")

    world._light_stages = stages
    world._light = lambda camera, tracked: log.append("all")
    return log


def _frames(world, count):
    camera, tracked = np.zeros(3), np.zeros((0, 3))
    for _ in range(count):
        world._step_lights(camera, tracked)


def test_the_lights_are_set_every_light_period_frames_a_stage_a_frame():
    """With light_period 3: at once on the first frame, then one stage a
    frame (no frame takes the whole reckoning), set every third frame."""
    world = _world(_body())
    world.light_period = 3
    log = _staged(world)
    _frames(world, 1)
    assert log == ["all"]
    for _ in range(3):
        log.clear()
        _frames(world, 3)
        assert log == [("stage", 1), ("stage", 2), ("stage", 3), "set"]


def test_a_longer_period_waits_then_spreads_its_stages():
    world = _world(_body())
    world.light_period = 6
    log = _staged(world)
    _frames(world, 1)
    log.clear()
    _frames(world, 3)
    assert log == []
    _frames(world, 3)
    assert log == [("stage", 1), ("stage", 2), ("stage", 3), "set"]


def test_a_moved_sun_or_a_new_tracked_node_sets_the_lights_at_once():
    world = _world(_body())
    world.light_period = 3
    log = _staged(world)
    _frames(world, 2)  # at once, then a stage of the next job
    log.clear()
    world.star_geometry = _far_sun((0.0, 1.0, 0.0))
    _frames(world, 1)
    assert log == ["all"]  # the job under way dropped
    log.clear()
    world.track_light(NodePath("ship"))
    _frames(world, 1)
    assert log == ["all"]
    log.clear()
    _frames(world, 3)
    assert log == [("stage", 1), ("stage", 2), ("stage", 3), "set"]


def test_a_light_period_of_one_sets_the_lights_every_frame():
    world = _world(_body())
    log = _staged(world)
    _frames(world, 4)
    assert log.count("all") + log.count("set") == 4
    assert log[1:] == [("stage", 1), ("stage", 2), ("stage", 3), "set"] * 3


def test_the_staged_lights_are_the_lights_at_once():
    """lights_at stepped stage by stage (one yield fewer than its stages)
    gives what it gives at once (its own correctness:
    test_lights_at_many_points_are_each_points_light)."""
    world = _world(_body(), _body("moon", MOON, position=(0.0, 1e7, 0.0)))
    points = np.array([[0.0, 0.0, R + 10.0], [0.0, 1e7, 2e6], [0.0, 0.0, -R - 5.0]])
    stages = world._lights_at_stages(points, [True, True, False])
    yields = 0
    while True:
        try:
            next(stages)
            yields += 1
        except StopIteration as done:
            staged = done.value
            break
    assert yields == LIGHT_STAGES - 1
    whole = world.lights_at(points, [True, True, False])
    for a, b in zip(staged, whole, strict=True):
        np.testing.assert_array_equal(a, b)


def test_points_without_local_shadows_skip_the_rings_and_mountains():
    """lights_at(points, local=False) (what a shader shades per pixel: the
    near sea) asks the rings' and the mountains' shadows nothing; with
    local=True it does."""
    world = _world(_body())
    world.shadows.ring_visibility = MagicMock(
        side_effect=lambda p, sun: np.ones(len(p))
    )
    points = np.array([[0.0, 0.0, R + 10.0], [0.0, 0.0, R + 20.0]])
    world.lights_at(points, False)
    world.shadows.ring_visibility.assert_not_called()
    world.lights_at(points, [False, True])
    (called, _), _ = world.shadows.ring_visibility.call_args
    assert len(called) == 1


def test_the_bodies_centres_are_gathered_once():
    world = _world(_body())
    points = np.array([[0.0, 0.0, R + 10.0]])
    world._nearest_indices(points)
    centres = world._body_centres
    world._nearest_indices(points)
    assert world._body_centres is centres


def test_the_depth_camera_reaches_every_part_that_pins_or_reads_depth():
    """use_depth_camera: the sky, each sea's mirror and each field's haze take
    its depth mode; each body's clouds draw their passes with it."""
    from types import SimpleNamespace as NS

    from world_builder.depth import DEPTH_REVERSED_01

    planet = _body()
    planet.ocean = MagicMock()
    planet.clouds = MagicMock()
    moon = _body("moon", MOON, position=(0.0, 1e7, 0.0))
    world = _world(planet, moon)
    field = _field(world)
    depth = NS(mode=DEPTH_REVERSED_01, set_settings=MagicMock(return_value=False))
    world.use_depth_camera(depth)
    assert world.depth is depth
    depth.set_settings.assert_called_once_with(world.settings.render)
    world.sky.set_depth_mode.assert_called_once_with(DEPTH_REVERSED_01)
    planet.ocean.set_depth_mode.assert_called_once_with(DEPTH_REVERSED_01)
    planet.clouds.use_depth_camera.assert_called_once_with(world.app, depth)
    field.haze.set_depth_mode.assert_called_once_with(DEPTH_REVERSED_01)


def test_the_world_gives_its_render_settings_to_the_depth_camera(window):
    """use_depth_camera hands the camera the world's ``render`` section;
    set_settings changes it, and a new scene buffer (new multisamples)
    attaches the clouds' march again, nothing else does."""
    from world_builder.post import FSR1, RenderSettings

    window.camLens.set_near_far(1.0, 600e3)
    render = RenderSettings(scale=0.75, upscaler=FSR1)
    settings = replace(WorldSettings.preset("low"), render=render)
    world = World(
        window,
        bodies=[
            BodyLook(
                "planet",
                EARTHLIKE,
                atmosphere=AtmosphereParams(),
                climate=_climate(2200.0),
                mass_kg=5.97e24,
            ),
            _sun(),
        ],
        settings=settings,
        backend="inline",
        clock=lambda: 2.0,
    )
    depth = ReversedDepthCamera(window)
    try:
        world.use_depth_camera(depth)
        assert depth.render == render and depth.chain.settings.fsr
        clouds = world.body("planet").clouds
        attached = []
        original = clouds.use_depth_camera
        clouds.use_depth_camera = lambda app, camera: (
            attached.append(camera),
            original(app, camera),
        )
        world.set_settings(settings.with_value("render", "sharpness", 1.0))
        world.set_settings(world.settings.with_value("render", "scale", 0.5))
        assert attached == []
        output = depth.output
        world.set_settings(world.settings.with_value("render", "msaa", "2x"))
        assert attached == [depth] and depth.output is not output
        assert depth.render.msaa == 2 and depth.render.sharpness == 1.0
    finally:
        depth.destroy()
        world.destroy()


def test_clouds_and_haze_are_drawn_farthest_first():
    """The planets' clouds and the fields' haze before their clouds' tops
    write no depth: World orders them each frame, farthest first, a field
    right after its own planet's clouds. Composited in any order, a distant
    planet's clouds and ring showed through the near planet's cirrus."""
    from world_builder.world import World

    orders = {}

    class Part:
        def __init__(self, name):
            self.name = name

        def set_draw_order(self, order):
            orders[self.name] = order

        set_front_order = set_draw_order

    home = SimpleNamespace(position=np.zeros(3), clouds=Part("home clouds"))
    moon = SimpleNamespace(position=np.array([2e7, 0.0, 0.0]), clouds=None)
    ice = SimpleNamespace(position=np.array([6e7, 0.0, 0.0]), clouds=Part("ice clouds"))
    ring = SimpleNamespace(position=ice.position.copy(), haze=Part("ice ring"))
    belt = SimpleNamespace(position=np.array([3e7, 0.0, 0.0]), haze=Part("belt"))
    world = SimpleNamespace(bodies=[home, moon, ice], fields=[belt, ring])
    camera = np.array([0.0, 0.0, 600e3 + 1e3])  # on the home planet
    World._order_clouds_and_haze(world, camera)
    ranked = sorted(orders, key=orders.get)
    assert ranked == ["ice clouds", "ice ring", "belt", "home clouds"]
    # From beyond the ice planet the home planet is the far one
    orders.clear()
    World._order_clouds_and_haze(world, np.array([9e7, 0.0, 0.0]))
    assert sorted(orders, key=orders.get) == [
        "home clouds",
        "belt",
        "ice clouds",
        "ice ring",
    ]
    # The same order again: nothing set (each set is a new render state)
    orders.clear()
    World._order_clouds_and_haze(world, np.array([9e7, 0.0, 0.0]))
    assert orders == {}


def test_clouds_and_haze_bin_orders_increase_farthest_first(window):
    """The real draw orders in the clouds' fixed bin: each planet's view
    decks, then its composite, then its field's haze, strictly increasing
    from the farthest planet to the nearest (``passes.ORDER_STRIDE`` apart:
    a planet's decks and composite take several orders)."""
    from cloud_fixtures import convective_only

    from world_builder.clouds.cloud import CloudSettings
    from world_builder.clouds.passes import LAYER_BIN
    from world_builder.clouds.weather import WeatherSpec
    from world_builder.depth import ReversedDepthCamera
    from world_builder.terrain.workers import ChunkExecutor
    from world_builder.world import World

    class Haze:
        def __init__(self):
            self.node = NodePath("haze")

        def set_front_order(self, order):
            self.node.set_bin(LAYER_BIN, order)

    executor = ChunkExecutor(backend="inline", inline_budget=64)
    depth = ReversedDepthCamera(window, near=1.0)
    clouds = []
    try:
        for seed in (11, 12):
            weather = WeatherSpec(load_planet("forest"), seed=seed)
            made = PlanetClouds(
                window.render,
                600e3,
                executor,
                convective_only(weather),
                altitude_m=2200.0,
                settings=CloudSettings(octave_bands=2),
            )
            made.use_depth_camera(window, depth)
            clouds.append(made)
        home = SimpleNamespace(position=np.zeros(3), clouds=clouds[0])
        ice = SimpleNamespace(position=np.array([6e7, 0.0, 0.0]), clouds=clouds[1])
        ring = SimpleNamespace(position=ice.position.copy(), haze=Haze())
        world = SimpleNamespace(bodies=[home, ice], fields=[ring])
        World._order_clouds_and_haze(world, np.array([0.0, 0.0, 601e3]))

        def sorts(part):
            march = part.volume
            decks = [d.get_bin_draw_order() for d in march.view_decks]
            composites = [
                card.get_bin_draw_order()
                for layer in march._layers
                for card in layer.composites
            ]
            assert composites
            return [*sorted(decks), *composites]

        drawn = [
            *sorts(clouds[1]),
            ring.haze.node.get_bin_draw_order(),
            *sorts(clouds[0]),
        ]
        assert drawn == sorted(drawn) and len(set(drawn)) == len(drawn), drawn
    finally:
        for made in clouds:
            made.remove()
        depth.destroy()
        executor.shutdown()


# ── cloud tiers ────────────────────────────────────────────────────────────────


def _tiered_body(name, footprint, position):
    """A stand-in body whose clouds run tiers: their footprint is given,
    set_tier sets their tier; with stand-in shadow maps and light volume."""
    body = _body(name, MOON, position=position)
    clouds = MagicMock()
    clouds.footprint.return_value = footprint
    clouds.tier = "near"  # unmanaged until set
    clouds.warming = False
    clouds.stats = {"pending": 0}

    def set_tier(near):
        clouds.tier = "near" if near else "far"

    clouds.set_tier.side_effect = set_tier
    body.clouds = clouds
    body.cloud_maps = MagicMock()
    body.cloud_light = MagicMock()
    return body


def _tiered_world(*footprints):
    bodies = [
        _tiered_body(f"b{i}", f, (i * 1e8, 0.0, 0.0)) for i, f in enumerate(footprints)
    ]
    world = _world(*bodies)
    world.depth = MagicMock()  # the clouds have a depth camera: tiers run
    now = [0.0]
    world._clock = lambda: 0.0  # the game clock frozen: the hold runs anyway
    world._tier_clock = lambda: now[0]  # real frame time
    return world, bodies, now


def _near(bodies):
    """The bodies set near at the last set_tier call."""
    return [b.name for b in bodies if b.clouds.set_tier.call_args == ((True,),)]


def test_world_one_near_body():
    """Three cloudy bodies: at most one is near at any frame, the one with
    the least footprint under ``march_warm``; the hold keeps it a while."""
    warm = WorldSettings().clouds.march_warm
    world, bodies, now = _tiered_world(0.5 * warm, 0.1 * warm, 0.3 * warm)
    origin = np.zeros(3)
    for frame in range(40):
        now[0] = frame * 0.1
        if frame == 10:  # b0 the nearest now: after the hold
            bodies[0].clouds.footprint.return_value = 0.01 * warm
        world.update(origin, far=1e6)
        for body in bodies:
            assert body.clouds.set_tier.call_count == frame + 1
        near = _near(bodies)
        assert len(near) <= 1
        assert near == (["b1"] if frame < 20 else ["b0"]), frame
    # None under march_warm: none near (once the hold allows)
    for body in bodies:
        body.clouds.footprint.return_value = 10.0 * warm
    now[0] = 100.0
    world.update(origin, far=1e6)
    assert _near(bodies) == []


def test_near_body_changes_with_the_game_clock_frozen():
    """The hold runs on real frame time: with the game clock frozen (the
    scripts' --time-scale 0, a paused game) a swap between two bodies in
    range still happens once hold_s of frame time has passed."""
    warm = WorldSettings().clouds.march_warm
    world, bodies, now = _tiered_world(0.1 * warm, 0.5 * warm)
    world._clock = lambda: 42.0
    origin = np.zeros(3)
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b0"]
    bodies[0].clouds.footprint.return_value = 0.5 * warm
    bodies[1].clouds.footprint.return_value = 0.01 * warm
    now[0] = 1.0
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b0"]  # held
    now[0] = 2.5
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b1"]


def test_teleport_to_another_body_within_the_hold_loads_it():
    """Right after a change, a teleport to another body: it is near at
    once (not held), and the world loads until it is shown."""
    warm = WorldSettings().clouds.march_warm
    world, (a, b), now = _tiered_world(0.1 * warm, 10.0 * warm)
    origin = np.zeros(3)
    world.update(origin, far=1e6)
    assert _near([a, b]) == ["b0"]
    now[0] = 0.1  # the teleport
    a.clouds.footprint.return_value = 10.0 * warm
    b.clouds.footprint.return_value = 0.0
    b.clouds.warming = True  # what set_tier(True) makes it until shown
    world.update(origin, far=1e6)
    assert _near([a, b]) == ["b1"]
    assert world.loading


def test_forced_far_is_far_at_once():
    """Forcing the near body far takes effect the next frame, even within
    the hold; another candidate takes its place."""
    warm = WorldSettings().clouds.march_warm
    world, bodies, now = _tiered_world(0.1 * warm, 0.5 * warm)
    origin = np.zeros(3)
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b0"]
    world.force_cloud_tier(0, False)
    now[0] = 0.1
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b1"]
    world.force_cloud_tier(1, False)
    world.update(origin, far=1e6)
    assert _near(bodies) == []


def test_force_cloud_tier_rejects_a_body_without_clouds():
    warm = WorldSettings().clouds.march_warm
    world, bodies, _ = _tiered_world(0.1 * warm)
    world.bodies.append(_body("bare", MOON, position=(5e8, 0.0, 0.0)))
    world.force_cloud_tier(0, True)
    for index in (1, 7, -1):
        with pytest.raises(ValueError):
            world.force_cloud_tier(index, True)
    assert world._forced_tiers == {0: True}  # the valid entry kept


def test_far_body_skips_maps_and_light_updates():
    """The far body's shadow maps and light volume are not updated (they are
    freed); every body's clouds are (the fade, the freeing, the warm-up)."""
    warm = WorldSettings().clouds.march_warm
    world, (near, far), _ = _tiered_world(0.1 * warm, 10.0 * warm)
    world.update(np.zeros(3), far=1e6)
    near.cloud_maps.update.assert_called_once()
    near.cloud_light.update.assert_called_once()
    far.cloud_maps.update.assert_not_called()
    far.cloud_light.update.assert_not_called()
    near.clouds.update.assert_called_once()
    far.clouds.update.assert_called_once()


def test_world_loading_while_a_body_warms():
    """``loading`` while a body is near but its march not yet shown."""
    warm = WorldSettings().clouds.march_warm
    world, (body,), _ = _tiered_world(0.1 * warm)
    world.update(np.zeros(3), far=1e6)
    body.clouds.warming = True
    assert world.loading
    body.clouds.warming = False
    assert not world.loading


def test_force_cloud_tier_overrides_the_chooser():
    """A body forced near is the near one, the others far; forced far, it
    is never chosen; None gives it back to the chooser."""
    warm = WorldSettings().clouds.march_warm
    world, bodies, now = _tiered_world(0.1 * warm, 0.5 * warm, 10.0 * warm)
    origin = np.zeros(3)
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b0"]
    world.force_cloud_tier(2, True)  # far from the camera, but forced
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b2"]
    world.force_cloud_tier(1, True)  # one near at most: the last forced
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b1"]
    world.force_cloud_tier(1, None)
    world.force_cloud_tier(0, False)  # b0 never: b1 the nearest left
    now[0] = 10.0
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b1"]
    world.force_cloud_tier(0, None)
    now[0] = 20.0
    world.update(origin, far=1e6)
    assert _near(bodies) == ["b0"]


def test_march_warm_reaches_the_chooser():
    """A live change of ``march_warm`` is the chooser's next frame."""
    world, (body,), _ = _tiered_world(1.5)
    low = replace(world.settings.clouds, march_warm=1.3)
    world.settings = replace(world.settings, clouds=low)
    world.update(np.zeros(3), far=1e6)
    assert _near([body]) == []
    high = replace(low, march_warm=2.0)
    world.settings = replace(world.settings, clouds=high)
    world.update(np.zeros(3), far=1e6)
    assert _near([body]) == ["b0"]


def test_without_a_depth_camera_the_clouds_are_unmanaged():
    """No depth camera (no window, headless tools): no tier is set, the
    maps and the light volume update as before."""
    warm = WorldSettings().clouds.march_warm
    world, (a, b), _ = _tiered_world(0.1 * warm, 10.0 * warm)
    world.depth = None
    world.update(np.zeros(3), far=1e6)
    for body in (a, b):
        body.clouds.set_tier.assert_not_called()
        body.cloud_maps.update.assert_called_once()
        body.cloud_light.update.assert_called_once()
    assert not world.loading


def test_settings_change_keeps_far_bodies_freed(window, monkeypatch):
    """New shadow sizes from the quality menu: the near body's light volume
    and maps take them at once, the far body's stay freed and take them when
    it comes near."""
    from cloud_fixtures import convective_only

    from world_builder.clouds.cloud import CloudSettings
    from world_builder.clouds.weather import WeatherSpec
    from world_builder.terrain.workers import ChunkExecutor

    monkeypatch.setattr(WorldSettings, "apply", lambda self, *parts: None)
    executor = ChunkExecutor(backend="inline", inline_budget=64)
    bodies = []
    try:
        for i in range(2):
            body = _body(f"b{i}", MOON, position=(i * 1e8, 0.0, 0.0))
            weather = WeatherSpec(load_planet("forest"), seed=11 + i)
            body.clouds = PlanetClouds(
                window.render,
                R,
                executor,
                convective_only(weather),
                altitude_m=2200.0,
                settings=CloudSettings(octave_bands=2),
            )
            body.cloud_light = MagicMock(tile=8)
            body.cloud_maps = MagicMock(size=64)
            body.clouds.adopt(body.cloud_light, body.cloud_maps)
            bodies.append(body)
        world = _world(*bodies)
        world.frame_cap = None
        near, far = bodies
        near.clouds.set_tier(True)
        far.clouds.set_tier(False)
        for body in bodies:
            body.cloud_light.reset_mock()
            body.cloud_maps.reset_mock()
        shadows = replace(
            world.settings.shadows, cloud_light_size=128, cloud_map_size=512
        )
        world.set_settings(replace(world.settings, shadows=shadows))
        near.cloud_light.set_tile.assert_called_once_with(128)
        near.cloud_maps.set_size.assert_called_once_with(512)
        assert near.cloud_light.per_frame == shadows.cloud_light_slices
        far.cloud_light.set_tile.assert_not_called()
        far.cloud_maps.set_size.assert_not_called()
        far.clouds.set_tier(True)
        # made over the next two frames (the maps, then the light volume)
        for _ in range(2):
            far.clouds._step_tier(far.position + np.array([0.0, 0.0, 2 * R]))
        far.cloud_light.set_tile.assert_called_once_with(128)
        far.cloud_maps.set_size.assert_called_once_with(512)
    finally:
        for body in bodies:
            body.clouds.remove()
        executor.shutdown()
