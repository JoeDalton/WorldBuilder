"""
A world: every WorldBuilder part a game draws around its camera, built and
updated as one.

A game describes its world in a world file
(:mod:`world_builder.world_file`) and loads it in one line,
``world_builder.load_world(app, "my_world.yaml")``, which builds this
:class:`World` and its reversed depth camera. :class:`World` builds and wires the
parts: each body's terrain, its air,
its planet clouds (and their cirrus) and its sea, the asteroid fields and
rings, the sky, the sun, and Panda3D lights for everything else (the game's
own models). Every frame, :meth:`World.update` does the terrain, the fields,
the air, the sky, the clouds, the lights and the sea's frame.

Usage, for code that builds its world itself (``load_world`` does this from
a file)::

    from world_builder.climate import ClimateLook
    from world_builder.world import BodyLook, OceanLook, StarLook, World

    world = World(
        app,
        bodies=[
            BodyLook(
                "planet",
                spec,
                atmosphere=AtmosphereParams(),
                climate=ClimateLook.of(spec),  # its temperatures, weather, clouds
                ocean=OceanLook(),
                mass_kg=5.97e24,
            ),
            # The star: a body without terrain, with a StarLook (its light)
            BodyLook(
                "sun",
                None,
                position_m=(6.0e10, -7.5e10, 1.1e11),
                radius_m=6.957e8,
                mass_kg=1.989e30,
                # its magma, spots; its envelope
                star=StarLook(
                    surface=solar_surface,
                    corona=CoronaLook(),
                    prominences=ProminenceLook(),
                    chromosphere=ChromosphereLook(),
                ),
            ),
        ],
        sky=SkyLook(),
        settings=world_settings,
    )
    depth = ReversedDepthCamera(app)  # after the world (see below)
    world.use_depth_camera(depth)
    # Every frame, once the camera is placed:
    depth.update(world.far_distance(origin_world))
    world.update(origin_world, far=depth.far)
    ...
    world.destroy()

Frames:

- **World frame**: float64 metres, with render's axes (nothing is rotated).
  Each body's centre (:attr:`BodyLook.position`), the star's too, is
  in it.
- **Render frame**: what Panda3D draws in (float32). The game keeps its
  origin near the camera, so its numbers stay small: the parts are placed
  relative to the camera in float64, then handed to render.
- **origin_world**: where render's origin is in the world frame, which the
  game knows (its camera, or the object it keeps at the origin). The camera's
  own render position is read from ``app.camera``; the two give the camera's
  world position.

Build a world before its :class:`world_builder.depth.ReversedDepthCamera`
(``load_world`` does both): the sea's reflection camera copies the app's lens
once.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import (
    AmbientLight,
    BitMask32,
    ClockObject,
    CollisionNode,
    CollisionPlane,
    CollisionSphere,
    DirectionalLight,
    NodePath,
    Plane,
    Point3,
    Texture,
    Vec3,
)

from world_builder import SHALLOW_WATER_COLOR, SHALLOW_WATER_DEPTH_M
from world_builder.asteroids.field import AsteroidField
from world_builder.asteroids.haze import ring_depth
from world_builder.asteroids.spec import Annulus, FieldSpec, KeepOut
from world_builder.atmosphere import AtmosphereParams, Atmospheres, in_shadow
from world_builder.climate import (
    ClimateLook,
    CloudsLook,
    clouds_seed,
    genera_spec,
    weather_spec,
)
from world_builder.clouds.cloud import CloudSettings
from world_builder.clouds.cover import TAG as COVER_TAG
from world_builder.clouds.cover import CloudCover
from world_builder.clouds.genera import GeneraSpec
from world_builder.clouds.light_volume import CloudLightVolumes
from world_builder.clouds.passes import ORDER_STRIDE
from world_builder.clouds.planet import PlanetClouds, check_layers
from world_builder.clouds.shadow_map import CloudShadowMaps
from world_builder.clouds.tiers import TierChooser
from world_builder.depth import ReversedDepthCamera, system_far, view_size
from world_builder.display import FrameCap
from world_builder.gravity import Gravity
from world_builder.lights import TrackedLights
from world_builder.objects import ModelLighting
from world_builder.ocean import Sea
from world_builder.ocean.lava import LavaLook, LavaSurface
from world_builder.perf.cpu_spans import span
from world_builder.quality import REBUILD
from world_builder.settings import SECTIONS, WorldSettings
from world_builder.shadows import ECLIPSE_SKY_FLOOR, Shadows
from world_builder.shadows.casters import CasterMap
from world_builder.sky import Sky
from world_builder.sky.corona import CoronaLook
from world_builder.sky.prominences import ProminenceLook
from world_builder.sky.starfield import NebulaStyle, Starfield
from world_builder.sky.sun import ChromosphereLook, StarImpostor, StarSurfaceLook
from world_builder.sun import SOLAR_RADIUS_M, StarGeometry
from world_builder.terrain.collision import TerrainCollision
from world_builder.terrain.planet import (
    LOW_TEMPERATURE,
    PLANET_HEIGHT_BOUNDS,
    PlanetSpec,
)
from world_builder.terrain.shadow_map import ShadowMap
from world_builder.terrain.terrain import Terrain
from world_builder.terrain.workers import ChunkExecutor
from world_builder.utils import run_all
from world_builder.utils.maths import east_north

#: Open space (a world with no body): the view's far distance, metres.
SPACE_FAR_M = 1.0e6
#: The into mask of the terrain's collision nodes unless the game gives its own
COLLISION_MASK = BitMask32.all_on()
#: How far from the camera the ground is solid, metres (each chunk farther
#: costs a check every frame), and how far the rocks are
COLLISION_RANGE_BODIES_M = 10_000.0
COLLISION_RANGE_FIELDS_M = 20_000.0
#: A gravity weaker than this (norm of the raw vector, in the units of the
#: bodies' masses and the gravity constant) gives no "up" (:meth:`World.up_at`)
MIN_GRAVITY_NORM = 0.1
#: Absolute zero, degrees Celsius: the floor of :meth:`World.temperature_at`
ABSOLUTE_ZERO_C = -273.15
#: The auto-exposure's step: a factor this near 1 (in log) is 1, and the
#: parts are given a new one only when it moved this much (every input
#: written anew is a new render state)
EXPOSURE_STEP = 1e-3
#: A world without a star is lit by a dark one this far above its home (every
#: part still takes a sun: it gives no light and has no disc)
DARK_STAR_DISTANCE = 1.495978707e11
#: The model shader's exposure in open space (no body's look)
SPACE_MODEL_EXPOSURE = 0.9
#: The stages the light at the camera and the tracked nodes is reckoned in
#: (``World(light_period=...)`` spreads them over its frames): the air's
#: light; the eclipses and the clouds' shadow; the rings' and the mountains'
#: shadows, and the lights set.
LIGHT_STAGES = 3
#: Frames :attr:`World.loading` must stay False for the world to be
#: :attr:`World.ready` (it flickers in flight: one quiet frame is not enough).
READY_FRAMES = 10


def _rebuilds(old: WorldSettings, new: WorldSettings) -> bool:
    """:returns: whether going from *old* to *new* changes a knob that
    rebuilds a part (:data:`~world_builder.quality.REBUILD`)"""
    return any(
        apply == REBUILD
        for name in SECTIONS
        for apply in getattr(old, name).changes(getattr(new, name)).values()
    )


# ── looks: what the game decides ─────────────────────────────────────────────


@dataclass(frozen=True)
class StarLook:
    """A body's light as the world's star (:attr:`BodyLook.star`): the sun
    every shader is lit by, its direction, size and brightness derived from
    the body's position and radius where they are used
    (:class:`world_builder.sun.StarGeometry`). At most one in a world.

    :ivar colour: sunlight above any air, linear (may exceed 1), at the
        reference distance; the air reddens it where it must
    :ivar reference_distance_m: the distance *colour* (and every other tuned
        brightness) is meant at, metres; None = the home body's
    :ivar brightness_curve_points: the artist's curve over the inverse square:
        (distance in the star's radii, factor) pairs, distances increasing,
        interpolated in log-log and clamped at both ends; () = none
    :ivar surface: its disc's look (:class:`StarSurfaceLook`: limb
        darkening, glare, its magma, spots);
        keyword only, no default: None draws no disc (the world's dark
        stand-in without a star)
    :ivar corona: its envelope (:class:`~world_builder.sky.corona.CoronaLook`:
        its light round it, rays or a dipole field's); keyword only, no
        default: None draws none (drawn with the disc: needs a surface)
    :ivar prominences: its prominences
        (:class:`~world_builder.sky.prominences.ProminenceLook`: loops,
        arcades, hedgerows, eruptions); keyword only, no default: None draws
        none (drawn with the disc: needs a surface)
    :ivar chromosphere: its chromosphere
        (:class:`~world_builder.sky.sun.ChromosphereLook`: the glowing
        layer over its surface); keyword only, no default: None draws none
    """

    colour: tuple[float, float, float] = (2.6, 2.5, 2.35)
    reference_distance_m: float | None = None
    brightness_curve_points: tuple[tuple[float, float], ...] = ()
    surface: StarSurfaceLook | None = field(kw_only=True)
    corona: CoronaLook | None = field(kw_only=True)
    prominences: ProminenceLook | None = field(kw_only=True)
    chromosphere: ChromosphereLook | None = field(kw_only=True)

    def __post_init__(self) -> None:
        if (
            self.reference_distance_m is not None
            and not self.reference_distance_m > 0.0
        ):
            raise ValueError(
                f"reference_distance_m: {self.reference_distance_m!r} is not positive"
            )
        distances = [d for d, _ in self.brightness_curve_points]
        if any(not v > 0.0 for pair in self.brightness_curve_points for v in pair):
            raise ValueError(
                "brightness_curve_points: distances and factors must be positive"
            )
        if any(b <= a for a, b in zip(distances, distances[1:])):
            raise ValueError("brightness_curve_points: distances must be increasing")


@dataclass(frozen=True)
class AutoExposureLook:
    """The world's auto-exposure, for a sun with a position: every part's
    exposure (its look's own, an artistic bias: ``SkyLook.exposure``,
    ``BodyLook.exposure``, ...) times one factor that follows the sun's
    brightness at the camera::

        factor = clamp(gain(d_camera) ** -compensation, *factor_range)

    eased toward over *adaptation_s*. 1 at the reference distance: the images
    are the looks'. With a compensation of 1 the
    sun's distance is fully compensated; under 1, it gets brighter near the
    sun. An exposure that follows the image itself (eclipses, night) needs an
    HDR pipeline (BACKLOG.md, "Sun").

    :ivar compensation: the share of the sun's gain taken back, k
    :ivar adaptation_s: the eye's time constant, seconds (0: at once)
    :ivar factor_range: the factor's floor and ceiling, [least, most]
    """

    compensation: float = 0.8
    adaptation_s: float = 0.5
    factor_range: tuple[float, float] = (0.01, 100.0)

    def __post_init__(self) -> None:
        least, most = self.factor_range
        if not 0.0 < least <= 1.0 <= most:
            raise ValueError("factor_range: needs 0 < least <= 1 <= most")
        if self.adaptation_s < 0.0:
            raise ValueError("adaptation_s: must not be negative")

    def factor(self, gain: float) -> float:
        """:returns: the exposure factor the sun's *gain* asks for (no
        easing)"""
        return float(np.clip(gain**-self.compensation, *self.factor_range))


@dataclass(frozen=True)
class SkyLook:
    """The sky's look: :class:`world_builder.sky.Sky`'s arguments of the same
    names.

    :ivar stars: a procedural :class:`Starfield` or a painted cube map; None
        = a default Starfield
    """

    stars: Starfield | Texture | None = None
    painted_map_radiance: float = 0.6
    procedural_star_flux: float = 8.0
    nebula: NebulaStyle = NebulaStyle()
    sun_radiance: tuple[float, float, float] = (4000.0, 3800.0, 3500.0)
    exposure: float = 0.9
    star_hpr_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    star_dimming_by_sky: float = 60.0


@dataclass(frozen=True)
class OceanLook:
    """A body's sea, as :class:`world_builder.ocean.Sea` draws it near the
    camera: its arguments of the same names, plus how the world lights it.

    :ivar tuned_elevation_deg: the sun's elevation (degrees) the water's colour
        was tuned in: the water is lit relative to that daylight
    """

    water_colour: tuple[float, float, float] = (0.02, 0.06, 0.14)
    reflection_ripple_strength: float = 0.02
    wave_wind_direction: tuple[float, float] = (1.0, 0.0)
    wave_wind_alignment: float = 0.5
    swell_amplitude_m: float = 20.0
    swell_frequency_per_m: float = 0.004
    swell_drift_per_s: float = 0.1
    swell_phase_modulation_rad: float = 0.2
    shallow_colour: tuple[float, float, float] = SHALLOW_WATER_COLOR
    shallow_depth_m: float = SHALLOW_WATER_DEPTH_M
    foam_colour: tuple[float, float, float] = (0.8, 0.8, 0.8)
    foam_depth_m: float = 2.5
    foam_spacing_m: float = 0.6
    foam_speed_rad_per_s: float = 1.2
    foam_opacity: float = 0.85
    swell_depth_m: tuple[float, float] = (5.0, 60.0)
    near_look_fade_altitudes_m: tuple[float, float] = (12000.0, 18000.0)
    wave_reanchor_distance_m: float = 50000.0
    tuned_elevation_deg: float = 35.0

    #: The fields that are not Sea's arguments: the world's own
    WORLD_FIELDS = ("tuned_elevation_deg",)


@dataclass(frozen=True)
class BodyLook:
    """One body: a planet or a moon (with terrain), the star (its light), or
    a body without either (solid, with a mass and an altitude). Each part is
    built only if the body has it.

    :ivar name: what :meth:`World.body` finds it by
    :ivar spec: its planet (a preset, or one read from a world file:
        :mod:`world_builder.world_file`); None = no terrain
    :ivar position_m: its centre, world frame, metres
    :ivar mass_kg: its mass, in the units of the gravity constant given to
        :meth:`World.gravity_field` (keyword only: it has no default)
    :ivar atmosphere: its air; None = airless (needs terrain)
    :ivar climate: its temperatures and humidity (given to its terrain:
        they replace ``spec.climate``), weather, winds and clouds
        (:class:`climate.ClimateLook`; :meth:`climate.ClimateLook.of` keeps
        the spec's own); None = the spec's own climate, no weather. A
        weather needs air
    :ivar ocean: its sea's near look (needs ``spec.has_ocean``); None = the
        terrain draws a code-built planet's sea as flat water only. A world
        file has no such sea: its ``has_ocean`` is the body's ``ocean``
        being given, so a body written without one reads back dry
    :ivar lava: its lava sea (:class:`~world_builder.ocean.lava.LavaLook`):
        its lowlands hold lava instead of water (needs ``spec.has_ocean``;
        not with ``ocean``); None = none. Optional in a world file, where it
        gives the body its sea as ``ocean`` does
    :ivar ground_ambient_light: the sky light on its ground, linear: the sky's with air,
        next to nothing without
    :ivar exposure: its terrain's exposure (shared tonemap)
    :ivar radius_m: its radius, metres: needed without a spec, the spec's
        otherwise (given, it must be the same)
    :ivar star: its light as the world's star; None = none (a star has no
        terrain, air, clouds or sea)
    """

    name: str
    spec: PlanetSpec | None
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    atmosphere: AtmosphereParams | None = None
    climate: ClimateLook | None = None
    ocean: OceanLook | None = None
    lava: LavaLook | None = None
    ground_ambient_light: tuple[float, float, float] = (0.34, 0.44, 0.64)
    exposure: float = 0.9
    mass_kg: float = field(kw_only=True)
    radius_m: float | None = field(default=None, kw_only=True)
    star: StarLook | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.spec is None:
            if self.radius_m is None or not self.radius_m > 0.0:
                raise ValueError(
                    f"{self.name}: a body without terrain needs a positive radius"
                )
            for part in ("atmosphere", "climate", "ocean", "lava"):
                if getattr(self, part) is not None:
                    raise ValueError(f"{self.name}: its {part} needs terrain")
        else:
            if self.radius_m is None:
                object.__setattr__(self, "radius_m", float(self.spec.radius_m))
            elif self.radius_m != self.spec.radius_m:
                raise ValueError(
                    f"{self.name}: radius {self.radius_m} is not its planet's "
                    f"{self.spec.radius_m}"
                )
            if self.star is not None:
                raise ValueError(f"{self.name}: a star has no terrain")
            if self.ocean is not None and self.lava is not None:
                raise ValueError(f"{self.name}: a sea of water or of lava, not both")
            if (
                self.climate is not None
                and self.spec.climate != self.climate.terrain_climate
            ):
                object.__setattr__(
                    self,
                    "spec",
                    replace(self.spec, climate=self.climate.terrain_climate),
                )


@dataclass(frozen=True)
class FieldLook:
    """An asteroid field or a planet's ring
    (:class:`~world_builder.asteroids.field.AsteroidField`'s arguments of the
    same names). Its rocks are massless; they turn with the world's clock.

    :ivar name: what :meth:`World.field` finds it by
    :ivar spec: the field
    :ivar position_m: its centre, world frame, metres (a ring's planet's)
    :ivar orientation: world from field, unit quaternion (w, x, y, z): a
        ring lies in the field's xy plane
    :ivar keep_outs: room no rock enters, added to the spec's
    :ivar rock_ambient_light: the sky light on its rocks, linear; None = the world's
        ``space_ambient``
    :ivar exposure: its exposure (shared tonemap)
    :ivar far_m: no rock farther is drawn (they fade into its haze); None =
        as far as each is drawn by its size
    :ivar draw_far_rocks_as_haze: draw the rocks not drawn as a haze
    """

    name: str
    spec: FieldSpec
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    keep_outs: tuple[KeepOut, ...] = ()
    rock_ambient_light: tuple[float, float, float] | None = None
    exposure: float = 0.9
    far_m: float | None = None
    draw_far_rocks_as_haze: bool = True


# ── the parts of one body ────────────────────────────────────────────────────


@dataclass
class Collisions:
    """What :meth:`World.enable_collision` made.

    :ivar bodies: the bodies' terrain collisions
    :ivar fields: the fields' collision nodes
    :ivar smooth: the bodies' without terrain (the star's): each a plane
        tangent to it under the camera within range, its sphere beyond
    """

    bodies: list[TerrainCollision]
    fields: list[NodePath]
    smooth: list[NodePath] = field(default_factory=list)


@dataclass
class Body:
    """A built body: its look and its parts.

    :ivar look: what it was built from
    :ivar terrain: its terrain; None = none (the star, a body without
        terrain: none of the parts below either)
    :ivar atmosphere: its index in the world's :class:`Atmospheres`; None =
        airless
    :ivar shadow: its index in the world's :class:`Shadows` (an eclipse
        body: one with terrain); None = none
    :ivar clouds: its planet clouds, or None
    :ivar ocean: its sea's near look, or None
    :ivar lava: its lava sea, or None
    :ivar ocean_reference: the light its water's colour was tuned in (see
        :meth:`World._light_ocean`); set on the first update
    :ivar shadow_map: its mountains' shadow (one per body)
    :ivar cloud_maps: its clouds' shadow maps, or None
    :ivar cloud_light: its clouds' light volumes, or None
    :ivar models: the model shader's inputs near it (``track_light(...,
        shader=True)``)
    :ivar sun_direction: toward the sun from its centre (its terrain's,
        air's, clouds' and shadow maps' sun: a body is small against its
        distance to the sun)
    :ivar sun_gain: the sun's brightness at its centre against the
        reference distance (:meth:`StarGeometry.gain_at`)
    """

    look: BodyLook
    terrain: Terrain | None = None
    atmosphere: int | None = None
    shadow: int | None = None
    clouds: PlanetClouds | None = None
    ocean: Sea | None = None
    lava: LavaSurface | None = None
    ocean_reference: np.ndarray | None = None
    shadow_map: ShadowMap | None = None
    cloud_maps: CloudShadowMaps | None = None
    cloud_light: CloudLightVolumes | None = None
    models: ModelLighting | None = None
    sun_direction: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    sun_gain: float = 1.0

    @property
    def name(self) -> str:
        return self.look.name

    @property
    def position(self) -> np.ndarray:
        return np.asarray(self.look.position_m, dtype=np.float64)

    @property
    def radius(self) -> float:
        return float(self.look.radius_m)

    @property
    def mass(self) -> float:
        return self.look.mass_kg

    def parts(self) -> list:
        """:returns: its parts that take world settings"""
        if self.terrain is None:
            return []
        parts = [self.terrain, self.terrain.vegetation]
        if self.clouds is not None:
            parts.append(self.clouds)
        if self.ocean is not None:
            parts.append(self.ocean)
        return parts


# ── the world ────────────────────────────────────────────────────────────────


def _clouds_of(look: BodyLook) -> CloudsLook | None:
    """:returns: a body's clouds (its climate's weather's), None without"""
    if look.climate is None or look.climate.weather is None:
        return None
    return look.climate.weather.clouds


def _genera_of(look: BodyLook, settings: CloudSettings) -> GeneraSpec:
    """:returns: the engine's clouds by genus of a body with clouds (its
    weather's)"""
    return genera_spec(look.climate, weather_spec(look.climate, look.spec), settings)


class World:
    """Every WorldBuilder part around a game's camera: bodies, sky, sun and
    lights (see the module).

    :ivar bodies: the built bodies, in the order given
    :ivar fields: the asteroid fields and rings, in the order given
    :ivar atmospheres: the bodies' air, one :class:`Atmospheres` for all
    :ivar shadows: the bodies as sun occluders (eclipses), one
        :class:`Shadows` for all, in the order of :attr:`bodies`
    :ivar sky: the sky, or None
    :ivar executor: the worker pool every terrain and cloud layer shares
    :ivar settings: what every part costs
    :ivar sun_light: Panda3D's sun on render (None without lights)
    :ivar ambient_light: Panda3D's ambient light on render (None without)
    :ivar casters: the objects' shadow map (None without a window)
    """

    #: The game's depth camera (:meth:`use_depth_camera`)
    depth: ReversedDepthCamera | None = None

    def __init__(
        self,
        app: Any,
        bodies: Sequence[BodyLook],
        sky: SkyLook | None = None,
        settings: WorldSettings | None = None,
        lights: bool = True,
        light_scale: float = 1.0,
        clock: Callable[[], float] | None = None,
        backend: str = "process",
        space_ambient: ArrayLike | None = (0.025, 0.025, 0.03),
        fields: Sequence[FieldLook] = (),
        light_period: int = 1,
        collision_mask: BitMask32 | None = COLLISION_MASK,
        auto_exposure: AutoExposureLook | None = AutoExposureLook(),
        home: str | None = None,
        auto_exposure_on: bool = False,
    ) -> None:
        """
        :param app: the ShowBase: its render, camera, lens and window
        :param bodies: the planets and moons, and the star (the body with a
            :class:`StarLook`: the sun, at most one; none: no direct light,
            no disc in the sky, no shadow it casts, the world lit by its
            ambient alone); none at all for open space
        :param home: the home body's name (the star's default reference
            distance, the poses of the tools); None = the first body with
            terrain
        :param sky: the sky; None = none (the game draws its own)
        :param auto_exposure: the auto-exposure; None = none (every part's
            exposure its look's)
        :param auto_exposure_on: start with the auto-exposure on
            (:attr:`auto_exposure_on`). Off by default for now: without an HDR
            pipeline, far from the sun it saturates the sky, near it the
            side away goes black. Off, the exposure is the looks' own: the
            home body's, as tuned
        :param settings: what every part costs; None = HIGH
        :param lights: put Panda3D's sun and ambient lights on render, as the
            world's light at the camera, for the game's own models
        :param light_scale: multiplies those lights' colours. The world's
            light is physical (noon sun about 2.5), and models lit by
            Panda3D's fixed-function lighting, with no tone map, clip every
            channel at 1 (see docs/source/object_lighting.md): a game whose
            models are lit that way scales it down. 1 = as the world is lit
        :param clock: game time in seconds, for the swell and the rocks'
            spin; None = Panda's frame time
        :param backend: where chunks and cloud tiles are generated
            (:class:`ChunkExecutor`)
        :param space_ambient: the sky light where there is no body (open
            space), linear; None = none (black)
        :param fields: the asteroid fields and rings
        :param light_period: frames between two settings of the light at
            the camera and at the tracked nodes (:meth:`lights_at`, ~1 ms in
            a game with a score of nodes): its :data:`LIGHT_STAGES` stages
            are spread over the frames before (one a frame at 3), and the
            lights keep their last values in between. They are reckoned
            again at once when the sun moves or the tracked nodes change.
            1 = all of it every frame
        :param collision_mask: the into mask of the collision nodes every
            terrain gets (bodies' ground and sea, fields' rocks): all of it is
            solid to the game's collision traverser from the start, whatever
            its kind (see :meth:`enable_collision`). The nodes are named
            ``"terrain"``. None = nothing is solid
        :raises NativeCollisionError: the native collision library is not
            built for the running Panda3D (``invoke native``)
        :raises ValueError: two bodies (or fields) of one name, two stars, an
            unknown home, clouds without air, a high layer (the cirrus) not
            above the clouds or not inside the air, or an ocean on a dry
            planet
        """
        names = [look.name for look in bodies]
        if len(set(names)) != len(names):
            raise ValueError(f"body names must differ: {names}")
        field_names = [look.name for look in fields]
        if len(set(field_names)) != len(field_names):
            raise ValueError(f"field names must differ: {field_names}")
        for look in bodies:
            has_weather = look.climate is not None and look.climate.weather is not None
            if has_weather and look.atmosphere is None:
                raise ValueError(f"{look.name}: a weather needs an atmosphere")
            if _clouds_of(look) is not None:
                # Before anything is built (PlanetClouds checks it too), as
                # the genera at every cap: a file runs at every quality
                every = CloudSettings(genera="all")
                try:
                    check_layers(
                        _genera_of(look, every),
                        _clouds_of(look).convective_base_altitude_m,
                        look.atmosphere.height_m,
                    )
                except ValueError as error:
                    raise ValueError(f"{look.name}: {error}") from None
            if look.ocean is not None and not look.spec.has_ocean:
                raise ValueError(f"{look.name}: an ocean needs spec.has_ocean")
            if look.lava is not None and not look.spec.has_ocean:
                raise ValueError(f"{look.name}: lava needs spec.has_ocean")
        stars = [look for look in bodies if look.star is not None]
        if len(stars) > 1:
            raise ValueError(f"one star at most: {[s.name for s in stars]}")
        landed = [look for look in bodies if look.spec is not None]
        if home is None:
            home_look = landed[0] if landed else None
        else:
            home_look = next((look for look in bodies if look.name == home), None)
            if home_look is None:
                raise ValueError(f"no body called {home!r} (there is {names})")

        self.app = app
        self.light_period = max(1, int(light_period))
        # Frames since the lights were last reckoned, and what they were
        # reckoned for (the sun, the tracked nodes)
        self._light_age = 0
        self._light_key: tuple | None = None
        self._light_job: Generator[None, None, None] | None = None
        self._light_stage = 0
        # The bodies' centres and radii (they do not move), for
        # _nearest_indices
        self._body_centres: np.ndarray | None = None
        self._body_radii: np.ndarray | None = None
        self.settings = settings or WorldSettings()
        # The cloud tiers (_choose_cloud_tiers): the near cloudy body's
        # chooser, its warm-up footprint the settings' (live), its hold on
        # real frame time (the camera moves with the game clock frozen or
        # paused), and the bodies forced near or far (force_cloud_tier)
        self._cloud_tiers = TierChooser(self.settings.clouds.march_warm)
        self._tier_clock: Callable[[], float] = (
            ClockObject.get_global_clock().get_frame_time
        )
        self._forced_tiers: dict[int, bool] = {}
        #: The frame-rate cap (``WorldSettings.display``, off by default):
        #: Panda3D's global clock, process-wide.
        self.frame_cap = FrameCap(self.settings.display)
        # The sun: the star, a sphere seen per body, per camera and per pixel
        # (sun.py), its reference distance the home body's by default; _sun
        # is its direction from the home. Without a star, a dark one far
        # away: no light, no disc, nothing solid (every part still has a sun).
        anchor = np.asarray(
            home_look.position_m if home_look is not None else (0.0, 0.0, 0.0),
            dtype=np.float64,
        )
        if stars:
            star_look = stars[0]
            geometry = StarGeometry(
                star_look.position_m, star_look.radius_m, star_look.star, anchor
            )
        else:
            geometry = StarGeometry(
                anchor + (0.0, 0.0, DARK_STAR_DISTANCE),
                SOLAR_RADIUS_M,
                StarLook(
                    colour=(0.0, 0.0, 0.0),
                    reference_distance_m=DARK_STAR_DISTANCE,
                    surface=None,
                    corona=None,
                    prominences=None,
                    chromosphere=None,
                ),
            )
            if sky is not None:
                sky = replace(sky, sun_radiance=(0.0, 0.0, 0.0))
        #: The star as the sun is lit by (:meth:`set_sun`,
        #: :meth:`set_sun_position`)
        self.star_geometry = geometry
        self._sun = self._unit(geometry.direction_at(anchor))
        #: Sunlight above any air at the reference distance
        self._sun_colour = np.asarray(geometry.star.colour, dtype=np.float64)
        sun_angular_radius = float(self.star_geometry.angular_radius_at(anchor))
        if space_ambient is None:
            space_ambient = (0.0, 0.0, 0.0)
        self._space_ambient = np.asarray(space_ambient, dtype=np.float64)
        if clock is None:
            frame_clock = ClockObject.get_global_clock()
            clock = frame_clock.get_frame_time
        self._clock = clock
        self._ready = False
        self._quiet_frames = 0
        self._ready_callbacks: list[Callable[[], None]] = []
        #: The auto-exposure (None: none), its factor now
        #: (:attr:`auto_exposure_factor`)
        self.auto_exposure = auto_exposure
        self._exposure: tuple[float, float] | None = None  # (factor, time)
        self._exposure_applied = 1.0  # last given to the parts (their looks)
        self._auto_exposure = bool(auto_exposure_on) and auto_exposure is not None
        self._sky_exposure = None if sky is None else sky.exposure
        self.executor = ChunkExecutor(
            backend=backend, workers=self.settings.terrain.workers or None
        )
        # The sky's glow is made in the pool while the bodies are built.
        stars = None
        if sky is not None:
            stars = sky.stars if sky.stars is not None else Starfield()
            if isinstance(stars, Starfield):
                stars.prefetch_glow(self.executor, self.settings.sky.glow_size)

        # Every body's air and shadow first: the terrains and clouds bind
        # them all.
        self.atmospheres = Atmospheres(self.settings.atmosphere)
        self.shadows = Shadows(sun_angular_radius, self.settings.shadows)
        # The eclipse bodies (Shadows) are those with terrain: the star is
        # the light, a body without terrain casts none for now.
        indices, shadow_indices = [], []
        for look in bodies:
            if look.spec is None:
                indices.append(None)
                shadow_indices.append(None)
                continue
            # What the body holds reaches its highest ground, or its air's top.
            top = (
                PLANET_HEIGHT_BOUNDS[1]
                + getattr(look.spec, "ground_offset", 0.0)
                + getattr(look.spec, "volcano_peak_m", 0.0)
            )
            if look.atmosphere is not None:
                top = max(top, look.atmosphere.height_m)
            body_index = self.shadows.add(
                look.spec.radius_m, look.position_m, reach=look.spec.radius_m + top
            )
            index = None
            if look.atmosphere is not None:
                index = self.atmospheres.add(
                    look.spec.radius_m, look.atmosphere, look.position_m
                )
                self.shadows.set_atmosphere(index, body_index)
            indices.append(index)
            shadow_indices.append(body_index)
        self.shadows.set_star_geometry(self.star_geometry)
        self.shadows.set_sun(self._sun)

        render = app.render
        # The casting models' shadow map: every terrain and model reads it.
        output = getattr(app, "win", None)
        self.casters = None
        if output is not None:
            self.casters = CasterMap(output, render, self.settings.shadows.caster_size)
            self.casters.soft_samples = self.settings.shadows.caster_soft_samples
        self.bodies: list[Body] = []
        materials = None
        for look, index, shadow in zip(bodies, indices, shadow_indices, strict=True):
            body_sun = self.star_geometry.direction_at(look.position_m)
            body_gain = float(self.star_geometry.gain_at(look.position_m))
            if look.spec is None:  # the star, or a body without terrain
                self.bodies.append(
                    Body(look=look, sun_direction=body_sun, sun_gain=body_gain)
                )
                continue
            if index is not None:
                self.atmospheres.set_sun_gain(index, body_gain)
            terrain = Terrain(
                parent=render,
                spec=look.spec,
                executor=self.executor,
                atmospheres=self.atmospheres,
                atmosphere=index,
                sun_direction=tuple(body_sun),
                sun_colour=tuple(self._sun_colour * body_gain),
                ambient=tuple(np.asarray(look.ground_ambient_light) * body_gain),
                exposure=look.exposure,
                materials=materials,
                position=look.position_m,
                settings=self.settings.terrain,
                vegetation=self.settings.vegetation,
            )
            self.shadows.bind(terrain.root, shadow)
            # One texture set for every body (they load once)
            materials = materials or terrain.materials
            body = Body(
                look=look,
                terrain=terrain,
                atmosphere=index,
                shadow=shadow,
                sun_direction=body_sun,
                sun_gain=body_gain,
            )
            shadow_settings = self.settings.shadows
            body.shadow_map = ShadowMap(
                terrain,
                self.executor,
                shadow_settings.terrain_map_size,
                body_sun,
                shadow_settings.local_map_size,
                shadow_settings.local_map_spacing,
                output=output,  # baked on its GPU (none: in the pool)
            )
            body.shadow_map.bind(terrain.root)
            if self.casters is not None:
                self.casters.bind(terrain.root)
            if _clouds_of(look) is not None:
                body.clouds = self._make_clouds(look, index, body)
                body.clouds.bind_shadow_inputs(terrain.root)  # their shadow
                # What hides the sun from them: other bodies, the rings, the
                # planet's mountains (the march's cloudSunAndSky, the deck's cloud.frag)
                body.clouds.bind_maps(functools.partial(self.shadows.bind, body=shadow))
                body.clouds.bind_maps(body.shadow_map.bind)
                output = getattr(app, "win", None)
                if output is not None:
                    body.cloud_maps = CloudShadowMaps(
                        output, body.clouds, self.settings.shadows.cloud_map_size
                    )
                    body.cloud_maps.bind(terrain.root)
                    body.clouds.bind_maps(body.cloud_maps.bind)  # their own light
                    body.cloud_light = CloudLightVolumes(
                        output,
                        body.clouds,
                        self.settings.shadows.cloud_light_size,
                        per_frame=self.settings.shadows.cloud_light_slices,
                    )
                    body.clouds.bind_maps(body.cloud_light.bind)
                    # Freed while far, made again near (set_tier); Body
                    # keeps them
                    body.clouds.adopt(body.cloud_light, body.cloud_maps)
                    body.clouds.set_shadow_sizes(
                        self.settings.shadows.cloud_light_size,
                        self.settings.shadows.cloud_map_size,
                    )
                # Their shadow on the view's ground from the march's pass, not
                # per pixel (the shadow's steps from the world's Shadows).
                body.clouds.bind_ground_shadow(
                    terrain.root,
                    [functools.partial(self.shadows.bind, body=shadow)],
                )
            body.models = self._model_lighting(
                look.exposure, index, terrain, shadow, light_scale, body_sun
            )
            body.shadow_map.bind(body.models.inputs)
            if body.clouds is not None:
                body.clouds.bind_shadow_inputs(body.models.inputs)
            if body.cloud_maps is not None:
                body.cloud_maps.bind(body.models.inputs)
            # The sea draws through its reflection camera (a copy of the
            # app's lens, a buffer of the window's): none without a window.
            if look.ocean is not None and getattr(app, "win", None) is not None:
                kwargs = {
                    name: getattr(look.ocean, name)
                    for name in look.ocean.__dataclass_fields__
                    if name not in OceanLook.WORLD_FIELDS
                }
                body.ocean = Sea(
                    app,
                    terrain,
                    clock,
                    settings=self.settings.ocean,
                    name=f"{look.name}_sea",
                    **kwargs,
                )
            if look.lava is not None:
                body.lava = LavaSurface(terrain, look.lava, clock, look.exposure)
                if body.clouds is not None:
                    body.clouds.set_lava_light(body.lava.light)
                for effect in body.lava.effects:
                    effect.attach(app.render)
            self.bodies.append(body)

        self.fields: list[AsteroidField] = []
        self._field_looks = list(fields)
        for look in fields:
            ambient = (
                self._space_ambient
                if look.rock_ambient_light is None
                else look.rock_ambient_light
            )
            self.fields.append(
                AsteroidField(
                    app,
                    look.spec,
                    clock=clock,
                    settings=self.settings.asteroids,
                    keep_outs=look.keep_outs,
                    executor=self.executor,
                    position_m=look.position_m,
                    orientation=look.orientation,
                    sun_direction=tuple(self._sun),
                    sun_colour=tuple(self._sun_colour),
                    ambient=tuple(ambient),
                    exposure=look.exposure,
                    materials=materials,
                    far_m=look.far_m,
                    name=look.name,
                    haze=look.draw_far_rocks_as_haze,
                )
            )
            built = self.fields[-1]
            built.set_sun(
                self.star_geometry.direction_at(built.position),
                self._sun_colour,
                ambient,
                gain=float(self.star_geometry.gain_at(built.position)),
            )
            # The bodies' shadows across it (a planet's on its ring), and a
            # ring's own across the planet; the air it is seen through (a
            # ring from a planet's ground: its dark side under the day sky).
            self.shadows.bind(built.root)
            self.atmospheres.bind(built.root)
            shape = look.spec.shape
            # Its haze split at its planet's clouds' tops: what is beyond them
            # drawn before them (a ring is centred on its planet).
            for body in self.bodies:
                centred = np.allclose(body.position, built.position, atol=1.0)
                if centred and body.clouds is not None:
                    built.haze.set_clouds_top(body.clouds.top_radius)
            if isinstance(shape, Annulus):
                self.shadows.add_ring(
                    built.position,
                    built.axis,
                    shape.inner_m,
                    shape.outer_m,
                    ring_depth(look.spec, built.haze.model.cover),
                    shape.thickness_m,
                )

        self.sky = None
        if sky is not None:
            self.sky = Sky(
                render,
                stars,
                self.atmospheres,
                painted_map_radiance=sky.painted_map_radiance,
                procedural_star_flux=sky.procedural_star_flux,
                nebula=sky.nebula,
                sun_radiance=sky.sun_radiance,
                exposure=sky.exposure,
                star_hpr_deg=sky.star_hpr_deg,
                star_dimming_by_sky=sky.star_dimming_by_sky,
                settings=self.settings.sky,
            )
            self.shadows.bind(self.sky.node)
            if getattr(app, "win", None) is not None:
                self.sky.attach_view(app.win, self.shadows)
                self.atmospheres.attach_aerial(
                    app.win, app.cam, app.camLens, self.sky.sun_input, self.shadows
                )
                self._bind_god_rays()
            self.sky.set_sun(self._sun)
        #: The star's body (None without), and the home body (None without
        #: a body)
        self.star: Body | None = next(
            (body for body in self.bodies if body.look.star is not None), None
        )
        self.home: Body | None = next(
            (body for body in self.bodies if body.look is home_look), None
        )
        # The bodies without terrain made solid (enable_collision)
        self._smooth_collisions: list[tuple[Body, NodePath]] = []
        self._smooth_range = COLLISION_RANGE_BODIES_M
        #: The sun drawn over the sky (None without a sky, a star or its
        #: surface)
        self.star_disc: StarImpostor | None = None
        surface = None if self.star is None else self.star.look.star.surface
        if self.sky is not None and surface is not None:
            self.star_disc = StarImpostor(
                self.sky,
                surface,
                self.settings.star,
                self.star.look.star.corona,
                self.star.look.star.prominences,
                self.star.look.star.chromosphere,
            )

        self.light_scale = float(light_scale)
        #: The game's models lit where they are (:meth:`track_light`)
        self.tracked = TrackedLights(render)
        #: The game's translucent surfaces and the clouds in front of them
        #: (:meth:`track_translucent`)
        self.cover = CloudCover()
        #: The model shader's inputs in open space (no body)
        self.space_models = self._model_lighting(
            SPACE_MODEL_EXPOSURE, None, None, None, light_scale, self._sun
        )
        # The sky reflected in the models (ModelSettings' PBR_SKY): the
        # sky's own table, baked inside an air
        if self.sky is not None and self.sky.view is not None:
            for lighting in self._model_lightings():
                self.sky.view.bind(lighting.inputs)
            # The air before the fields (a ring from a planet's ground)
            for built in self.fields:
                self.sky.view.bind(built.root)
        self.sun_light = self.ambient_light = None
        if lights:
            self.sun_light = render.attach_new_node(DirectionalLight("world_sun"))
            self.ambient_light = render.attach_new_node(AmbientLight("world_ambient"))
            render.set_light(self.sun_light)
            render.set_light(self.ambient_light)

        #: The camera's world position at the last update
        self.camera_world = anchor.copy()
        self._sky_sun: tuple | None = None  # the sky's sun, last set
        self._sun_at_camera(self.camera_world)
        if collision_mask is not None:
            try:
                self.enable_collision(collision_mask)
            except BaseException:
                self.destroy()
                raise

    def _model_lighting(
        self,
        exposure: float,
        atmosphere: int | None,
        terrain: Terrain | None,
        body: int | None,
        light_scale: float,
        sun_direction: np.ndarray,
    ) -> ModelLighting:
        """The model shader's inputs near a body (or none), with the air
        and the eclipses; its maps and clouds are bound by the caller."""
        lighting = ModelLighting(
            exposure, atmosphere, terrain, light_scale, self.settings.models
        )
        self.atmospheres.bind(lighting.inputs)
        self.shadows.bind(lighting.inputs, body)
        if self.casters is not None:
            self.casters.bind(lighting.inputs)
        lighting.set_sun(sun_direction, self._sun_colour)
        return lighting

    def _make_clouds(self, look: BodyLook, atmosphere: int, body: Body) -> PlanetClouds:
        cl = _clouds_of(look)
        light = cl.lighting
        clouds = PlanetClouds(
            self.app.render,
            look.spec.radius_m,
            self.executor,
            _genera_of(look, self.settings.clouds),
            position=look.position_m,
            atmospheres=self.atmospheres,
            atmosphere=atmosphere,
            altitude_m=cl.convective_base_altitude_m,
            seed=clouds_seed(cl, look.spec),
            settings=self.settings.clouds,
            sun_brightness=light.cloud_sunlight_gain,
            sky_strength=light.cloud_skylight_gain,
            sky_occlusion=light.cloud_base_skylight,
            cloud_albedo=light.cloud_albedo,
            exposure=look.exposure,
            wind=cl.motion,
            clock=self._clock,
        )
        clouds.set_sun(body.sun_direction, sun_colour=(body.sun_gain,) * 3)
        return clouds

    @staticmethod
    def _unit(vector: ArrayLike) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float64)
        return v / np.linalg.norm(v)

    # ── queries ─────────────────────────────────────────────────────────────

    def body(self, name: str) -> Body:
        """:returns: the body of that name
        :raises KeyError: for an unknown name"""
        for body in self.bodies:
            if body.name == name:
                return body
        raise KeyError(name)

    def field(self, name: str) -> AsteroidField:
        """:returns: the asteroid field of that name
        :raises KeyError: for an unknown name"""
        for look, built in zip(self._field_looks, self.fields):
            if look.name == name:
                return built
        raise KeyError(name)

    @property
    def sun(self) -> np.ndarray:
        """Toward the sun from the camera (as of the last :meth:`update`),
        world frame (unit)."""
        return self._sun_toward(self.camera_world)

    def _sun_toward(self, points: ArrayLike) -> np.ndarray:
        """:returns: toward the sun's centre from points ((n, 3) or (3,))"""
        return self.star_geometry.direction_at(points)

    @property
    def _landed(self) -> list[Body]:
        """The bodies with terrain: what has air, clouds, a sea, shadow maps,
        model lighting, and the light groups of :meth:`lights_at`."""
        return [body for body in self.bodies if body.terrain is not None]

    @property
    def loading(self) -> bool:
        """Whether any terrain still waits for ground, any clouds for
        tiles, or any field for its rocks: for a game's loading phase. Wait
        for it to stay False for a moment rather than for one frame (see
        :attr:`Terrain.loading`). A body's clouds set near count until their
        march is shown (:attr:`PlanetClouds.warming`)."""
        tiers = self.depth is not None  # the clouds run tiers (update)
        return any(
            body.terrain.loading
            or (body.clouds is not None and body.clouds.stats["pending"] > 0)
            or (tiers and body.clouds is not None and body.clouds.warming)
            or (body.shadow_map is not None and body.shadow_map.loading)
            for body in self._landed
        ) or any(asteroids.loading for asteroids in self.fields)

    @property
    def ready(self) -> bool:
        """Whether the world has loaded around the camera: :attr:`loading`
        has stayed False for :data:`READY_FRAMES` frames in a row (the
        clouds' set-up, staged over frames, included).

        Latched: once True it stays so while loading flickers in flight,
        until :meth:`reset_ready` (a settings change that rebuilds a part
        resets it, :meth:`set_settings`). What a game's loading screen and a
        benchmark wait for (:meth:`on_ready`)."""
        return self._ready

    def on_ready(self, callback: Callable[[], None]) -> None:
        """Call *callback* (once) when the world is next :attr:`ready`; at
        once if it is now."""
        if self._ready:
            callback()
        else:
            self._ready_callbacks.append(callback)

    def reset_ready(self) -> None:
        """Wait for the world to be :attr:`ready` again (after a change
        that makes it load)."""
        self._ready = False
        self._quiet_frames = 0

    def _update_ready(self) -> None:
        """Per frame: latch :attr:`ready` once loading has stayed off."""
        if self._ready:
            return
        self._quiet_frames = 0 if self.loading else self._quiet_frames + 1
        if self._quiet_frames < READY_FRAMES:
            return
        self._ready = True
        callbacks, self._ready_callbacks = self._ready_callbacks, []
        for callback in callbacks:
            callback()

    def camera_render(self) -> np.ndarray:
        """:returns: the camera's position in render, float64 (the origin
        without a camera)"""
        camera = getattr(self.app, "camera", None)
        if camera is None:
            return np.zeros(3)
        return np.array(camera.get_pos(self.app.render), dtype=np.float64)

    def camera_forward(self) -> np.ndarray | None:
        """:returns: the camera's view direction (render's axes are the
        world's), or None without a camera"""
        camera = getattr(self.app, "camera", None)
        if camera is None:
            return None
        f = camera.get_quat(self.app.render).get_forward()
        return np.array([f.x, f.y, f.z])

    def far_distance(self, origin_world: ArrayLike) -> float:
        """How far the view reaches this frame: the farthest visible part of
        any body, and as far as any field's rocks are drawn
        (:meth:`AsteroidField.reach`: a far distance short of it cut the
        biggest rocks while they were still a few pixels wide, a line where
        they met the haze).

        :param origin_world: render's origin in the world frame (float64)
        :returns: metres, past every body without terrain (the star); in
            open space (no body with terrain) at least :data:`SPACE_FAR_M`
        """
        camera = np.asarray(origin_world, dtype=np.float64) + self.camera_render()
        reach = max((f.reach(camera) for f in self.fields), default=0.0)
        for body in self.bodies:  # as far as a smooth body's far side
            if body.terrain is None:
                gap = float(np.linalg.norm(camera - body.position)) + body.radius
                reach = max(reach, gap)
        if not self._landed:
            return max(SPACE_FAR_M, reach)
        far = system_far(
            (
                body.radius,
                float(np.linalg.norm(camera - body.position)),
                # The cirrus's far limb is as far as ground that high
                max(
                    body.terrain.planet.height_bounds[1],
                    0.0
                    if body.clouds is None or body.clouds.high_slab is None
                    else body.clouds.high_slab[0] + 0.5 * body.clouds.high_slab[1],
                ),
                0.0
                if body.look.spec.has_ocean
                else body.terrain.planet.height_bounds[0],
            )
            for body in self._landed
        )
        return max(far, reach)

    def gravity_field(self, g_constant: float = 1.0) -> Gravity:
        """The bodies' gravity as point masses (see :mod:`world_builder.gravity`),
        the star among them. Build it once and evaluate it for many points:
        the bodies do not move (:meth:`up_at` builds it again when the star
        does).

        :param g_constant: G, in the units of the bodies' masses
        :returns: the field; ``acceleration(points)`` is the raw gravity vector
        """
        return Gravity.from_bodies(self.bodies, g_constant)

    def nearest(self, camera_world: ArrayLike, terrain: bool = False) -> Body:
        """:returns: the body whose sea level (or surface) is nearest a point,
        the star too; with *terrain*, the nearest with terrain
        :raises ValueError: no such body
        """
        point = np.asarray(camera_world, dtype=np.float64)
        candidates = self._landed if terrain else self.bodies
        return min(
            candidates,
            key=lambda b: float(np.linalg.norm(point - b.position)) - b.radius,
        )

    def altitude_at(self, point_world: ArrayLike, generate: bool = False) -> float:
        """Height above the ground of the nearest body.

        :param point_world: world frame, metres
        :param generate: build the ground chunks the query needs rather than
            answer from what is already generated (a query must not stall a
            frame)
        :returns: the height, metres (0 under the ground; over a body without
            terrain, its surface); infinite in open space (no body)
        """
        if not self.bodies:
            return math.inf
        point = np.asarray(point_world, dtype=np.float64)
        body = self.nearest(point)
        relative = point - body.position
        ground = 0.0
        if body.terrain is not None:
            ground = float(body.terrain.query.height_at(relative, generate=generate))
        return max(float(np.linalg.norm(relative)) - body.radius - ground, 0.0)

    def up_at(
        self,
        point_world: ArrayLike,
        g_constant: float = 1.0,
        minimum: float = MIN_GRAVITY_NORM,
    ) -> np.ndarray | None:
        """Up at a point: against the bodies' gravity there
        (:meth:`gravity_field`, built once per *g_constant*).

        :param point_world: world frame, metres
        :param g_constant: G, in the units of the bodies' masses
        :param minimum: a gravity weaker than this (norm of the raw vector)
            gives no "up" (:data:`MIN_GRAVITY_NORM`)
        :returns: a unit vector; None in open space (no body) or where
            gravity is negligible, for the game to choose
        """
        if not self.bodies:
            return None
        gravity = self.gravity_at(point_world, g_constant)
        norm = float(np.linalg.norm(gravity))
        if not np.isfinite(norm) or norm < minimum:
            return None
        return -gravity / norm

    # ── physics helpers: what a game's physics reads at a point ──────────────

    def gravity_at(self, point_world: ArrayLike, g_constant: float = 1.0) -> np.ndarray:
        """The bodies' gravity at a point (:meth:`gravity_field`, built once
        per *g_constant*).

        :param point_world: world frame, metres
        :param g_constant: G, in the units of the bodies' masses
        :returns: (3,) acceleration, world frame (m/s^2 with SI masses and
            G); zeros in open space (no body)
        """
        if not self.bodies:
            return np.zeros(3)
        fields = self.__dict__.setdefault("_gravity_fields", {})
        if g_constant not in fields:
            fields[g_constant] = self.gravity_field(g_constant)
        return fields[g_constant].acceleration(
            np.asarray(point_world, dtype=np.float64).reshape(3)
        )

    def _air_at(self, point: np.ndarray) -> tuple[AtmosphereParams, float] | None:
        """:returns: the air of the nearest body and the height above its sea
        level (0 under it), if the point is in that air; else None"""
        if not self.bodies:
            return None
        body = self.nearest(point)
        if body.atmosphere is None:
            return None
        params = self.atmospheres.params(body.atmosphere)
        height = max(float(np.linalg.norm(point - body.position)) - body.radius, 0.0)
        if height >= params.height_m:
            return None
        return params, height

    def in_atmosphere_at(self, point_world: ArrayLike) -> bool:
        """:param point_world: world frame, metres
        :returns: whether the point is in the nearest body's air (below the
            top of its atmosphere); False in open space and over airless
            bodies
        """
        return self._air_at(np.asarray(point_world, dtype=np.float64)) is not None

    def air_density_at(self, point_world: ArrayLike) -> float:
        """The air density at a point, relative to the nearest body's at sea
        level: an exponential fall-off with the height above sea level, over
        the air's Rayleigh scale height (as the sky draws it), 0 above the top
        of the atmosphere.

        :param point_world: world frame, metres
        :returns: 1 at sea level and below, falling toward 0 at the top; 0
            in open space and over airless bodies
        """
        air = self._air_at(np.asarray(point_world, dtype=np.float64))
        if air is None:
            return 0.0
        params, height = air
        return math.exp(-height / params.rayleigh_height_m)

    def temperature_at(self, point_world: ArrayLike) -> float:
        """The air temperature at a point, degrees Celsius: the nearest
        body's climate at sea level under it (its terrain's
        :class:`~world_builder.terrain.planet.TemperatureParams`: mean,
        regional patches, latitude), cooled by its altitude cooling over the
        height above sea level, not below absolute zero.

        Not modelled yet (0 until it is): open space, bodies without
        terrain (the star), day and night, seasons, the upper atmosphere.
        About 0.35 ms a call (the climate's noise is evaluated): not for
        many points every frame.

        :param point_world: world frame, metres
        :returns: degrees Celsius
        """
        if not self.bodies:
            return 0.0
        point = np.asarray(point_world, dtype=np.float64)
        body = self.nearest(point)
        if body.terrain is None:
            return 0.0
        relative = point - body.position
        distance = float(np.linalg.norm(relative))
        if distance == 0.0:
            return 0.0
        planet = body.terrain.planet
        low = planet.low_band((relative / distance)[None, :])
        height = np.array([distance - body.radius])
        temperature = float(planet.lapse(low[:, LOW_TEMPERATURE], height)[0])
        return max(temperature, ABSOLUTE_ZERO_C)

    def wind_at(self, point_world: ArrayLike) -> np.ndarray:
        """The wind at a point. Not modelled yet: always still air.

        :param point_world: world frame, metres
        :returns: (3,) velocity of the air, world frame, m/s (zeros)
        """
        np.asarray(point_world, dtype=np.float64).reshape(3)
        return np.zeros(3)

    def light_at(self, point_world: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """The light at a point, as the terrain's shader lights the ground
        there: through the nearest body's air, or in its shadow if airless,
        and in the other world shadows (:meth:`sun_visibility`).

        :param point_world: world frame, metres
        :returns: (direct, ambient), linear rgb; in open space (no body) the
            bare sun and ``space_ambient``
        """
        direct, ambient = self.lights_at(np.asarray(point_world, float)[None, :])
        return direct[0], ambient[0]

    def lights_at(
        self, points_world: ArrayLike, local: bool | ArrayLike = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`light_at` for many points at once, each by its nearest
        body.

        :param points_world: (n, 3) world frame, metres
        :param local: whether the local shadows (the planet's clouds', its
            mountains') shade each point (one flag, or one per point): False
            for what the shaders shade per pixel (the near sea)
        :returns: (direct, ambient), (n, 3) each, linear rgb
        """
        return run_all(self._lights_at_stages(points_world, local))

    def _lights_at_stages(
        self, points_world: ArrayLike, local: bool | ArrayLike = True
    ) -> Generator[None, None, tuple[np.ndarray, np.ndarray]]:
        """:meth:`lights_at` in :data:`LIGHT_STAGES` stages of about equal
        cost (a ``yield`` between two): the air's light; the eclipses and the
        clouds' shadow; the rings' and the mountains' shadows. Returns what
        :meth:`lights_at` does."""
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if not self._landed:
            shape = (len(points), 3)
            return (
                self._sun_colour * self.star_geometry.gain_at(points)[:, None],
                np.broadcast_to(self._space_ambient, shape).copy(),
            )
        shaded = np.broadcast_to(np.asarray(local, dtype=bool), (len(points),))
        nearest = self._nearest_indices(points)
        groups = [(int(index), nearest == index) for index in np.unique(nearest)]
        airs = [self._air_light(index, points[mask]) for index, mask in groups]
        yield
        shades = [
            self._sun_visibility_first(index, points[mask], shaded[mask])
            for index, mask in groups
        ]
        yield
        direct = np.empty((len(points), 3))
        ambient = np.empty((len(points), 3))
        for (index, mask), (air_direct, air_ambient), (eclipse, shade) in zip(
            groups, airs, shades, strict=True
        ):
            self._sun_visibility_rest(index, points[mask], shaded[mask], shade)
            # The sky's light dims in an eclipse, not under a cloud (lit air
            # all round).
            sky = ECLIPSE_SKY_FLOOR + (1.0 - ECLIPSE_SKY_FLOOR) * eclipse[:, None]
            count = int(mask.sum())
            direct[mask] = np.broadcast_to(
                air_direct * (eclipse * shade)[:, None], (count, 3)
            )
            ambient[mask] = np.broadcast_to(air_ambient * sky, (count, 3))
        return direct, ambient

    def sun_visibility(self, points_world: ArrayLike) -> np.ndarray:
        """The share of the sun the world's shadows leave each point, each
        by its nearest body: the product of the shadow terms the shaders
        draw (:mod:`world_builder.shadows`: the other bodies' eclipses, the
        rings, the planet's clouds and its mountains). The nearest body's own
        shadow is not in it: that is its air's or its day and night
        (:meth:`light_at` has both).

        :param points_world: (n, 3) world frame, metres
        :returns: (n,) in [0, 1]
        """
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        visible = np.ones(len(points))
        if not self._landed:
            return visible
        nearest = self._nearest_indices(points)
        for index in np.unique(nearest):
            mask = nearest == index
            eclipse, shade = self._sun_visibility_first(int(index), points[mask])
            self._sun_visibility_rest(int(index), points[mask], True, shade)
            visible[mask] = eclipse * shade
        return visible

    def _nearest_indices(self, points: np.ndarray) -> np.ndarray:
        """:returns: (n,) each point's nearest body with terrain (by sea
        level): its light group, an index into :attr:`_landed`"""
        if self._body_centres is None:
            landed = self._landed
            self._body_centres = np.array([body.position for body in landed])
            self._body_radii = np.array([body.radius for body in landed])
        centres, radii = self._body_centres, self._body_radii
        gaps = np.linalg.norm(points[:, None, :] - centres[None], axis=-1) - radii
        return np.argmin(gaps, axis=1)

    def _air_light(
        self, index: int, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The light at points of body *index* before the shadows: its air's
        (or, airless, its own shadow's), (direct, ambient)."""
        body = self._landed[index]
        # The sun's brightness at each point, its direction the body's.
        sun = body.sun_direction
        gain = self.star_geometry.gain_at(points)[:, None]
        sun_colour = self._sun_colour * gain
        ambient = np.asarray(body.look.ground_ambient_light, float) * gain
        if body.atmosphere is not None:
            return self.atmospheres.light_at(
                body.atmosphere,
                points,
                sun,
                sun_colour,
                ambient,
                self.shadows.sun_angular_radius,  # the shaders' uSunAngularRadius
            )
        hidden = in_shadow(points - body.position, sun, body.radius)
        direct = np.where(np.asarray(hidden)[..., None], 0.0, sun_colour)
        return direct, ambient

    def _sun_visibility_first(
        self, index: int, points: np.ndarray, local: ArrayLike = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """The sun's visibility at points of body *index*, first part: (the
        eclipses, the clouds' shadow where *local*), (n,) each; the shade is
        completed in place by :meth:`_sun_visibility_rest`."""
        body = self._landed[index]
        eclipse = self.shadows.eclipse(points, body.sun_direction, body.shadow)
        shade = np.ones(len(points))
        shaded = np.broadcast_to(np.asarray(local, dtype=bool), (len(points),))
        steps = self.shadows.settings.cloud_shadow_steps
        if body.clouds is not None and steps > 0 and shaded.any():
            shade[shaded] = body.clouds.sun_visibility(
                points[shaded], body.sun_direction, steps
            )
        return eclipse, shade

    def _sun_visibility_rest(
        self, index: int, points: np.ndarray, local: ArrayLike, shade: np.ndarray
    ) -> None:
        """The rings' and the mountains' shadows into *shade* where *local*
        (after :meth:`_sun_visibility_first`)."""
        shaded = np.broadcast_to(np.asarray(local, dtype=bool), (len(points),))
        if not shaded.any():
            return
        body = self._landed[index]
        sun = body.sun_direction
        shade[shaded] *= self.shadows.ring_visibility(points[shaded], sun)
        if body.shadow_map is not None:
            radius = float(self.shadows.sun_angular_radius_at(body.position))
            shade[shaded] *= body.shadow_map.visibility(points[shaded], radius)

    # ── objects ─────────────────────────────────────────────────────────────

    def track_light(
        self, node: NodePath, cast: bool = False, shader: bool = False
    ) -> None:
        """Light a game's model by the light at its own position, not the
        camera's: its own Panda3D sun and ambient lights (the world's are
        off on it), set at every :meth:`update` from :meth:`lights_at`, in
        the world's shadows, times ``light_scale``. Its position is read
        there: place it before. See :class:`world_builder.lights.TrackedLights`.

        :param node: the model (its children are lit alike)
        :param cast: whether it casts shadows: on the terrain, the sea and
            the models drawn by the model shader (itself too), through the
            objects' shadow map (:mod:`world_builder.shadows.casters`;
            ``ShadowSettings.object_shadows``)
        :param shader: draw it with the world's model shader
            (:mod:`world_builder.objects`): lit and tonemapped as the
            terrain is, every world shadow per pixel, the air in front.
            Its own shader state is set aside (put back when untracked)
        """
        self.tracked.track(node, cast, shader)

    def untrack_light(self, node: NodePath) -> None:
        """Back to the world's lights (the light at the camera)."""
        self.tracked.untrack(node)

    def track_translucent(self, node: NodePath) -> None:
        """Let a game's translucent surface (one that writes no depth and is
        drawn after the clouds: a shield bubble) be hidden by the clouds in
        front of it: its shader includes ``cloud_cover.glsl`` (on Panda's
        model path from now) and fades itself by ``cloudCoverBefore``, whose
        inputs every :meth:`update` sets on *node*: the clouds composited
        that frame, of the body the camera is nearest (see
        :mod:`world_builder.clouds.cover`).

        :param node: the surface (its children read the same inputs)
        """
        self.cover.track(node)

    def untrack_translucent(self, node: NodePath) -> None:
        """Take the clouds' inputs off a node :meth:`track_translucent` gave
        them to."""
        self.cover.untrack(node)

    def cover_off_in(self, camera: NodePath) -> None:
        """No cloud cover in another view than the main one (a rear-view
        mirror's camera): the clouds are marched for the main view's pixels
        alone (:meth:`CloudCover.off_in`)."""
        self.cover.off_in(camera)

    # ── changes ─────────────────────────────────────────────────────────────

    def set_sun(self, direction: ArrayLike, about: str | None = None) -> None:
        """Move the star along *direction* (toward it, world frame, any
        length) from a body, keeping its distance (and its brightness: the
        reference distance is kept): the body named *about*, else the body
        with terrain nearest the camera (the camera itself without one).
        There it is seen in *direction*. Every part follows at once, the
        lights at the next :meth:`update`.

        :raises ValueError: no star to move
        """
        direction = self._unit(direction)
        if about is not None:
            anchor = self.body(about).position
        elif self._landed:
            anchor = self.nearest(self.camera_world, terrain=True).position
        else:
            anchor = self.camera_world
        distance = float(self.star_geometry.distance_at(anchor))
        self.set_sun_position(np.asarray(anchor) + direction * distance)

    def set_sun_position(self, position: ArrayLike) -> None:
        """Move the star (its centre, world frame, metres), keeping its
        reference distance: every part follows at once. Without a star, its
        dark stand-in moves (the shadows' direction)."""
        old = self.star_geometry
        star = replace(old.star, reference_distance_m=old.reference_distance_m)
        if self.star is not None:
            self.star.look = replace(
                self.star.look, position_m=tuple(float(x) for x in position), star=star
            )
        geometry = StarGeometry(position, old.radius, star)
        anchor = self.home.position if self.home is not None else np.zeros(3)
        self._set_sun_geometry(geometry, geometry.direction_at(anchor))

    def _set_sun_geometry(self, geometry: StarGeometry, anchor_sun: np.ndarray) -> None:
        """Give every part the sun *geometry*: each body its own direction
        and gain, the fields theirs, the sky and the shadows the camera's.

        :param anchor_sun: toward the sun from the home body"""
        self.star_geometry = geometry
        self._sun = self._unit(anchor_sun)
        self.shadows.set_star_geometry(geometry)
        self.shadows.set_sun(self._sun)
        # The star moved: the gravity fields and nearest bodies with it
        self.__dict__.pop("_gravity_fields", None)
        for body in self.bodies:
            body.sun_direction = geometry.direction_at(body.position)
            body.sun_gain = float(geometry.gain_at(body.position))
        for body in self._landed:
            if body.atmosphere is not None:
                self.atmospheres.set_sun_gain(body.atmosphere, body.sun_gain)
            body.terrain.set_sun(
                tuple(body.sun_direction),
                tuple(self._sun_colour * body.sun_gain),
                tuple(np.asarray(body.look.ground_ambient_light) * body.sun_gain),
            )
            if body.clouds is not None:
                body.clouds.set_sun(body.sun_direction, sun_colour=(body.sun_gain,) * 3)
            if body.shadow_map is not None:
                # baked again, in the pool
                body.shadow_map.set_sun(body.sun_direction)
            if body.models is not None:
                body.models.set_sun(body.sun_direction, self._sun_colour)
        self.space_models.set_sun(self._sun, self._sun_colour)
        for look, built in zip(self._field_looks, self.fields):
            ambient = (
                self._space_ambient
                if look.rock_ambient_light is None
                else look.rock_ambient_light
            )
            built.set_sun(
                geometry.direction_at(built.position),
                self._sun_colour,
                ambient,
                gain=float(geometry.gain_at(built.position)),
            )
        self._sky_sun = None
        self._sun_at_camera(self.camera_world)

    @property
    def auto_exposure_factor(self) -> float:
        """The auto-exposure's factor now (:class:`AutoExposureLook`): 1 at the
        reference distance, or with the auto-exposure off."""
        return 1.0 if self._exposure is None else self._exposure[0]

    @property
    def auto_exposure_on(self) -> bool:
        """Whether the exposure follows the sun's brightness at the camera
        (:class:`AutoExposureLook`); off, every part's exposure is its look's
        (the home body's, as tuned). Never on without an exposure look."""
        return self._auto_exposure

    @auto_exposure_on.setter
    def auto_exposure_on(self, on: bool) -> None:
        on = bool(on) and self.auto_exposure is not None
        if on == self._auto_exposure:
            return
        self._auto_exposure = on
        self._exposure = None  # on: straight to the target, no easing
        if not on and self._exposure_applied != 1.0:
            self._exposure_applied = 1.0
            self._apply_exposure(1.0)

    def _expose(self, camera: np.ndarray) -> None:
        """Ease the exposure factor toward what the sun's gain at the camera
        asks for, and give it to every part when it changes."""
        look = self.auto_exposure
        if look is None or not self._auto_exposure:
            return
        target = look.factor(float(self.star_geometry.gain_at(camera)))
        if abs(math.log(target)) < EXPOSURE_STEP:
            target = 1.0  # the looks' own, near the reference distance
        now = float(self._clock())
        factor = target
        if self._exposure is not None and look.adaptation_s > 0.0:
            before, then = self._exposure
            ease = 1.0 - math.exp(-max(now - then, 0.0) / look.adaptation_s)
            factor = before * (target / before) ** ease  # in log space
            if abs(factor / target - 1.0) < 1e-4:
                factor = target
        self._exposure = (factor, now)
        applied = self._exposure_applied
        if abs(math.log(factor / applied)) >= EXPOSURE_STEP or (
            factor == target != applied
        ):
            self._exposure_applied = factor
            self._apply_exposure(factor)

    def _apply_exposure(self, factor: float) -> None:
        """Every part's exposure: its look's times *factor*."""
        if self.sky is not None and self._sky_exposure is not None:
            self.sky.set_exposure(self._sky_exposure * factor)
        for body in self._landed:
            exposure = body.look.exposure * factor
            body.terrain.set_exposure(exposure)
            if body.ocean is not None:
                body.ocean.set_exposure(exposure)
            if body.models is not None:
                body.models.set_exposure(exposure)
            if body.clouds is not None:
                body.clouds.set_exposure(exposure)
            if body.lava is not None:
                for effect in body.lava.effects:
                    effect.set_exposure(exposure)
        self.space_models.set_exposure(SPACE_MODEL_EXPOSURE * factor)
        for look, built in zip(self._field_looks, self.fields):
            built.set_exposure(look.exposure * factor)

    def _place_sun_disc(self, camera: np.ndarray, pixel_angle: float | None) -> None:
        """The sun impostor as the camera sees it this frame."""
        geometry = self.star_geometry
        radius = geometry.radius
        distance = float(geometry.distance_at(camera)) / radius
        toward = geometry.direction_at(camera)
        self.star_disc.update(
            toward, distance, radius, pixel_angle, time=float(self._clock())
        )

    def _sun_at_camera(self, camera: np.ndarray) -> None:
        """The sky's sun (its disc, its air's bakes) as the camera sees it:
        set again only when it changes."""
        if self.sky is None:
            return
        geometry = self.star_geometry
        direction = geometry.direction_at(camera)
        radius = float(geometry.angular_radius_at(camera))
        key = (tuple(direction), radius)
        if key != self._sky_sun:
            self._sky_sun = key
            self.sky.set_sun(direction)

    def set_settings(self, settings: WorldSettings) -> None:
        """Change what every part costs (see :meth:`WorldSettings.apply`).
        A change of a knob that rebuilds a part (:data:`~world_builder.quality.REBUILD`)
        makes the world wait to be :attr:`ready` again."""
        if _rebuilds(self.settings, settings):
            self.reset_ready()
        self.settings = settings
        parts: list = [self.atmospheres, self.shadows, self.frame_cap]
        if self.sky is not None:
            parts.append(self.sky)
        if self.star_disc is not None:
            parts.append(self.star_disc)
        for body in self.bodies:
            parts += body.parts()
        parts += self.fields
        parts += self._model_lightings()
        settings.apply(*parts)
        if self.depth is not None and self.depth.set_settings(settings.render):
            # A new scene buffer (new multisamples): the march draws over it.
            for body in self.bodies:
                if body.clouds is not None:
                    body.clouds.use_depth_camera(self.app, self.depth)
        for body in self.bodies:
            if body.shadow_map is not None:
                body.shadow_map.set_size(settings.shadows.terrain_map_size)
                body.shadow_map.set_local(
                    settings.shadows.local_map_size, settings.shadows.local_map_spacing
                )
            if body.clouds is not None and (
                body.cloud_maps is not None or body.cloud_light is not None
            ):
                # Made now while near; kept for the next time near while
                # far (a far body's stay freed)
                body.clouds.set_shadow_sizes(
                    settings.shadows.cloud_light_size,
                    settings.shadows.cloud_map_size,
                )
            if body.cloud_light is not None:
                body.cloud_light.per_frame = settings.shadows.cloud_light_slices
        if self.casters is not None:
            self.casters.set_size(settings.shadows.caster_size)
            self.casters.soft_samples = settings.shadows.caster_soft_samples

    def _model_lightings(self) -> list[ModelLighting]:
        """The model shader's inputs: every body's, and open space's."""
        lightings = [body.models for body in self.bodies if body.models is not None]
        return lightings + [self.space_models]

    def _bind_god_rays(self) -> None:
        """The god rays (``AtmosphereSettings.god_rays``) of the first body
        with air: its mountains' and its clouds' shadows on the aerial
        bake."""
        for body in self.bodies:
            if body.atmosphere is None:
                continue
            binders = []
            if body.shadow_map is not None:
                binders.append(body.shadow_map.bind)
            if body.clouds is not None:
                binders.append(body.clouds.bind_shadow_inputs)
            for part in (body.cloud_maps, body.cloud_light):
                if part is not None:
                    binders.append(part.bind)
            self.atmospheres.bind_god_rays(body.atmosphere, binders)
            return

    def _shimmer(self, camera: np.ndarray) -> None:
        """The view's heat shimmer: the nearest lava's with one, as much as
        the camera's altitude over it lets it be seen (off past twice its
        distance, and without a depth camera's chain)."""
        if self.depth is None:
            return
        best, reach = None, 0.0
        for body in self._landed:
            lava = body.lava
            if lava is None or lava.look.heat_shimmer is None:
                continue
            altitude = float(np.linalg.norm(camera - body.position)) - body.radius
            seen = lava.heat_reach(altitude)
            if seen > reach:
                best, reach = lava, seen
        if best is None:
            self.depth.set_heat(0.0)
            return
        shimmer = best.look.heat_shimmer
        self.depth.set_heat(
            shimmer.strength_px * reach, shimmer.rise_px, shimmer.speed, best.time
        )

    def use_depth_camera(self, depth: ReversedDepthCamera) -> None:
        """The game's reversed camera (#57): the renderers that pin or read
        depth take its convention (the sky, the seas' reflections, the
        fields' haze), the clouds' raymarch draws its passes with it. Call
        ``depth.update(world.far_distance(origin))`` before :meth:`update`
        every frame. It takes the world's ``render`` settings
        (``WorldSettings.render``: render scale, MSAA, FSR 1)."""
        self.depth = depth
        depth.set_settings(self.settings.render)
        if self.sky is not None:
            self.sky.set_depth_mode(depth.mode)
        for body in self.bodies:
            if body.ocean is not None:
                body.ocean.set_depth_mode(depth.mode)
            if body.clouds is not None:
                body.clouds.use_depth_camera(self.app, depth)
                if body.clouds.bolts is not None:
                    # Lightning's bolts behind a cloud fade by it
                    self.track_translucent(body.clouds.bolts.root)
            if body.lava is not None:
                # The lava's spatter behind the scene is hidden,
                # behind a cloud faded
                for effect in body.lava.effects:
                    effect.set_depth_mode(depth.mode)
                    self.track_translucent(effect.root)
        for asteroids in self.fields:
            asteroids.haze.set_depth_mode(depth.mode)

    def enable_collision(
        self,
        into_mask: Any,
        bodies: Iterable[str] | None = None,
        fields: Iterable[str] | None = None,
        **kwargs: Any,
    ) -> Collisions:
        """Make the drawn terrain of bodies and the rocks of fields solid to
        the game's collision traverser, as one world
        (:meth:`Terrain.enable_collision`,
        :meth:`AsteroidField.enable_collision`). The constructor already does
        it for all of them (``collision_mask``): call this to change the mask
        or the range, or to leave a body or field out.

        :param into_mask: the into mask of their collision nodes
        :param bodies: the names of the bodies; None = every body, () = none
        :param fields: the names of the fields and rings; None = every field,
            () = none
            A body without terrain (the star) is a smooth sphere: a plane
            tangent to it under the camera while the camera is within
            ``max_distance`` of it (a 700 Mm sphere in float32 is off by
            tens of metres; the plane is right to centimetres over
            kilometres), its sphere farther (whole: a fast mover meets it);
            its node's owner tag holds its :class:`Body`
        :param kwargs: what both take, given to both: ``name`` (the nodes'
            name, for the game's event patterns; "terrain"), ``owner_tag``,
            ``max_distance`` (:data:`COLLISION_RANGE_BODIES_M` and
            :data:`COLLISION_RANGE_FIELDS_M`); and what only one takes:
            ``include_ocean`` (bodies), ``samples`` (fields). Each part gets
            only its own
        :returns: what was made, in the order of :attr:`bodies` and
            :attr:`fields`
        :raises TypeError: an argument none of them takes
        :raises ValueError: a name that is not a body's (or a field's)
        """
        unknown = set(kwargs) - self._BODY_COLLISION - self._FIELD_COLLISION
        if unknown:
            raise TypeError(f"enable_collision: unexpected arguments {sorted(unknown)}")
        for kind, names, built in (
            ("body", bodies, [b.name for b in self.bodies]),
            ("field", fields, [look.name for look in self._field_looks]),
        ):
            missing = sorted(set(names or ()) - set(built))
            if missing:
                raise ValueError(f"no {kind} called {missing} (there is {built})")
        chosen_bodies = None if bodies is None else set(bodies)
        chosen_fields = None if fields is None else set(fields)
        kwargs.setdefault("name", "terrain")
        body_args = {
            "max_distance": COLLISION_RANGE_BODIES_M,
            **{k: v for k, v in kwargs.items() if k in self._BODY_COLLISION},
        }
        field_args = {
            "max_distance": COLLISION_RANGE_FIELDS_M,
            **{k: v for k, v in kwargs.items() if k in self._FIELD_COLLISION},
        }
        made_bodies = [
            body.terrain.enable_collision(into_mask, **body_args)
            for body in self._landed
            if chosen_bodies is None or body.name in chosen_bodies
        ]
        made_fields = [
            built.enable_collision(into_mask, **field_args)
            for look, built in zip(self._field_looks, self.fields)
            if chosen_fields is None or look.name in chosen_fields
        ]
        self._remove_smooth_collisions()
        for body in self.bodies:
            if body.terrain is not None:
                continue
            if chosen_bodies is not None and body.name not in chosen_bodies:
                continue
            node = CollisionNode(kwargs["name"])
            node.add_solid(CollisionPlane(Plane(Vec3(0, 0, 1), Point3(0, 0, -1e9))))
            node.set_into_collide_mask(into_mask)
            node.set_from_collide_mask(BitMask32.all_off())
            path = self.app.render.attach_new_node(node)
            path.set_python_tag(kwargs.get("owner_tag", "owner"), body)
            path.stash()
            self._smooth_collisions.append((body, path))
        self._smooth_range = body_args["max_distance"]
        return Collisions(
            made_bodies, made_fields, [path for _, path in self._smooth_collisions]
        )

    def _remove_smooth_collisions(self) -> None:
        for _, path in self._smooth_collisions:
            path.remove_node()
        self._smooth_collisions = []

    def _place_smooth_collisions(self, camera: np.ndarray, origin: np.ndarray) -> None:
        """Each body without terrain's collision solid (render frame)."""
        for body, node in self._smooth_collisions:
            self._place_smooth(body, node, camera, origin)

    def _place_smooth(
        self, body: Body, node: NodePath, camera: np.ndarray, origin: np.ndarray
    ) -> None:
        """A smooth body's solid: a plane tangent to it under the camera
        within range of it, its sphere beyond."""
        sun = body
        offset = camera - sun.position
        distance = float(np.linalg.norm(offset))
        if distance <= 0.0 or distance - sun.radius > self._smooth_range:
            # Farther: the sphere itself (its centre in float32, off by tens of
            # metres, but whole: a fast mover still meets it, as a game's
            # fluid collisions sweep through it)
            centre = sun.position - origin
            solid = CollisionSphere(Point3(*centre), sun.radius)
        else:
            normal = offset / distance
            point = sun.position + normal * sun.radius - origin
            solid = CollisionPlane(Plane(Vec3(*normal), Point3(*point)))
        node.node().set_solid(0, solid)
        if node.is_stashed():
            node.unstash()

    _BODY_COLLISION = frozenset({"name", "owner_tag", "max_distance", "include_ocean"})
    _FIELD_COLLISION = frozenset({"name", "owner_tag", "max_distance", "samples"})

    def disable_collision(self) -> None:
        """Remove every body's and every field's collision node, and the
        sun's."""
        self._remove_smooth_collisions()
        for body in self._landed:
            body.terrain.disable_collision()
        for built in self.fields:
            built.disable_collision()

    # ── per frame ───────────────────────────────────────────────────────────

    def update(
        self,
        origin_world: ArrayLike,
        far: float | None = None,
        views: Sequence[NodePath] = (),
    ) -> None:
        """Per frame, once the camera is placed: everything around it.

        :param origin_world: render's origin in the world frame (float64);
            the camera's render position is read from ``app.camera``
        :param far: the view's far distance this frame
            (:attr:`~world_builder.depth.ReversedDepthCamera.far`), metres.
            None = :meth:`far_distance`'s
        :param views: more cameras (a rear-view mirror's) that see the
            asteroid fields and rings: their rocks are held and drawn for
            them too, not only for the main camera. The terrain, the sea,
            the trees and the clouds are the main camera's alone
        """
        camera_render = self.camera_render()
        camera = np.asarray(origin_world, dtype=np.float64) + camera_render
        self.camera_world = camera
        forward = self.camera_forward()

        for body in self._landed:
            with span("terrain"):
                body.terrain.update(camera, camera_render, camera_forward=forward)
            if body.shadow_map is not None:
                with span("terrain shadow map"):
                    body.shadow_map.update(camera)  # the local map follows it
        if views and self.fields:
            cameras = [getattr(self.app, "cam", None), *views]
        else:
            cameras = None  # the app's
        with span("asteroids"):
            for asteroids in self.fields:
                asteroids.update(camera, camera_render, cameras=cameras)
        with span("atmosphere"):
            self.atmospheres.update(camera)
        with span("shadows"):
            self.shadows.update(camera)
        with span("sun and exposure"):
            self._sun_at_camera(camera)
            self._expose(camera)
        with span("sky"):
            if self.sky is not None:
                if far is None:
                    far = self.far_distance(origin_world)
                self.sky.update(tuple(camera_render), far)
            pixel_angle = self._pixel_angle()
            if self.star_disc is not None:
                self._place_sun_disc(camera, pixel_angle)
        for body in self._landed:
            if pixel_angle is not None and body.terrain.trees is not None:
                body.terrain.trees.set_pixel_angle(pixel_angle)
            if body.clouds is not None and pixel_angle is not None:
                body.clouds.set_pixel_angle(pixel_angle)
        tiers = self.depth is not None
        if tiers:
            with span("clouds"):
                self._choose_cloud_tiers(camera)
        for body in self._landed:
            if body.clouds is not None:
                with span("clouds"):
                    body.clouds.update(camera, camera_render)
                if tiers and body.clouds.tier != "near":
                    continue  # its maps and light volume freed (or freeing)
                if body.cloud_maps is not None:
                    with span("cloud shadow maps"):
                        steps = self.shadows.settings.cloud_shadow_steps
                        body.cloud_maps.update(camera, body.sun_direction, steps)
                if body.cloud_light is not None:
                    with span("cloud light volumes"):
                        body.cloud_light.update(camera, body.sun_direction)
        with span("cloud order and cover"):
            self._order_clouds_and_haze(camera)
            if self.cover.nodes:
                self.cover.update(self._cover_inputs(camera))
                # The seas' reflections draw the surfaces with their own
                # camera (rebuilt with the sea's settings): no cover there
                for body in self.bodies:
                    if body.ocean is not None:
                        refl = body.ocean.refl_cam
                        if refl.node().get_tag_state_key() != COVER_TAG:
                            self.cover.off_in(refl)
        with span("sea and lava"):
            for body in self.bodies:
                if body.ocean is not None:
                    body.ocean.update(camera)
                if body.lava is not None:
                    if pixel_angle is not None and body.lava.spatter is not None:
                        body.lava.spatter.set_pixel_angle(pixel_angle)
                    body.lava.update()
            self._shimmer(camera)
        origin = np.asarray(origin_world, dtype=np.float64)
        with span("collisions"):
            self._place_smooth_collisions(camera, origin)
        tracked = origin + self.tracked.positions()
        self._step_lights(camera, tracked)
        with span("models"):
            self._shade_models(camera_render, tracked)
        with span("shadow casters"):
            if self.casters is not None:
                self.casters.update(
                    self.tracked.casting,
                    self._sun_toward(camera),
                    camera_render,
                    pixel_angle,
                    sun_angular_radius=self.shadows.sun_angular_radius,
                )
        self._update_ready()

    def _choose_cloud_tiers(self, camera: np.ndarray) -> None:
        """The near cloudy body (:class:`~world_builder.clouds.tiers.TierChooser`,
        by the clouds' footprint, held on real frame time, not the game
        clock: the camera moves while the game is paused): its clouds alone run
        the march, the light volume and the shadow maps; every other's draw
        their decks and free those (:meth:`PlanetClouds.set_tier`). A body
        forced (:meth:`force_cloud_tier`) overrides the choice."""
        cloudy = [i for i, body in enumerate(self.bodies) if body.clouds is not None]
        forced = self._forced_tiers
        near = next((i for i in cloudy if forced.get(i)), None)
        if near is None:
            footprints = [
                math.inf
                if forced.get(i) is False
                else float(self.bodies[i].clouds.footprint(camera))
                for i in cloudy
            ]
            self._cloud_tiers.warm = self.settings.clouds.march_warm
            chosen = self._cloud_tiers.choose(footprints, float(self._tier_clock()))
            near = None if chosen is None else cloudy[chosen]
            if near is not None and forced.get(near) is False:
                near = None  # never, even held (its inf leaves at once)
        for i in cloudy:
            self.bodies[i].clouds.set_tier(i == near)

    def force_cloud_tier(self, body: int, near: bool | None) -> None:
        """Force a cloudy body's tier over the world's choice (a shot of a
        far planet's march, or of its decks).

        :param body: its index in :attr:`bodies`
        :param near: True: near (any other body forced near is no longer:
            one near body at most, the others far); False: far, never
            chosen; None: chosen again by the camera
        :raises ValueError: *body* is not a cloudy body's index
        """
        if not 0 <= body < len(self.bodies) or self.bodies[body].clouds is None:
            raise ValueError(f"force_cloud_tier: body {body} has no clouds")
        if near is None:
            self._forced_tiers.pop(body, None)
            return
        if near:
            for other, forced in list(self._forced_tiers.items()):
                if forced:
                    del self._forced_tiers[other]
        self._forced_tiers[body] = bool(near)

    def _order_clouds_and_haze(self, camera: np.ndarray) -> None:
        """The planets' clouds and the fields' haze before their clouds'
        tops write no depth: each frame, drawn farthest first (their
        centres' distance), a field right after its own planet's clouds (a
        ring over its planet's, under a nearer planet's). Drawn in any
        order, a distant planet's clouds and ring showed through the near
        planet's cirrus."""
        items = []
        for body in self.bodies:
            if body.clouds is not None:
                items.append((body.position, 0, body.clouds, "set_draw_order"))
        for built in self.fields:
            items.append((built.position, 1, built.haze, "set_front_order"))
        items.sort(key=lambda it: (-float(np.linalg.norm(camera - it[0])), it[1]))
        # Set again only when it changes (each set is a new render state).
        key = tuple(id(part) for _, _, part, _ in items)
        if key != getattr(self, "_draw_order_key", None):
            self._draw_order_key = key
            # ORDER_STRIDE apart: a planet's clouds take several orders (its
            # view decks, then its composite: CloudMarch.set_composite_order)
            for order, (_, _, part, method) in enumerate(items):
                getattr(part, method)(order * ORDER_STRIDE)

    def _step_lights(self, camera: np.ndarray, tracked: np.ndarray) -> None:
        """Advance the lights' reckoning by this frame's share (see
        ``light_period``): a job of :data:`LIGHT_STAGES` stages (the light at
        the camera, the tracked nodes and the near seas, as of its first
        frame) finished every ``light_period`` frames, its stages spread
        over the frames before (one a frame at 3), so no frame takes it
        whole. At once when the sun or the tracked nodes changed."""
        sun = tuple(self.star_geometry.position)
        key = (sun, tuple(node.get_key() for node in self.tracked.nodes))
        if key != self._light_key:
            self._light_key = key
            self._light_job = None
            self._light_age = 0
            with span("lights at once"):
                self._light(camera, tracked)
            return
        self._light_age += 1
        per_frame = math.ceil(LIGHT_STAGES / self.light_period)
        frames = math.ceil(LIGHT_STAGES / per_frame)
        if self._light_job is None:
            if self._light_age < self.light_period - frames + 1:
                return
            self._light_job = self._light_stages(camera, tracked)
            self._light_stage = 0
        for _ in range(per_frame):
            self._light_stage += 1
            try:
                with span(f"lights stage {self._light_stage}"):
                    next(self._light_job)
            except StopIteration:
                self._light_job = None
                self._light_age = 0
                return

    def _pixel_angle(self) -> float | None:
        """:returns: the angle one pixel of the view spans (vertical fov /
        its height: :func:`depth.view_size`, the render scale's), or None
        without a camera"""
        lens = getattr(self.app, "camLens", None)
        cam = getattr(self.app, "cam", None)
        if lens is None or cam is None or cam.node().get_num_display_regions() == 0:
            return None
        height = view_size(self.app)[1]
        return math.radians(lens.get_fov()[1]) / max(height, 1)

    def _light(self, camera: np.ndarray, tracked: np.ndarray) -> None:
        """Panda3D's sun and ambient lights as they are at the camera, each
        tracked node's as they are where it is, and each near sea's look as
        the sea under the camera: one :meth:`lights_at` for them all (each
        call costs ~0.3 ms, whatever its points), all at once."""
        run_all(self._light_stages(camera, tracked))

    def _light_stages(
        self, camera: np.ndarray, tracked: np.ndarray
    ) -> Generator[None, None, None]:
        """:meth:`_light` in :data:`LIGHT_STAGES` stages (a ``yield``
        between two), the lights set in the last."""
        seas = [
            body
            for body in self.bodies
            if body.ocean is not None and body.ocean.near > 0.0
        ]
        ups = [
            (camera - b.position) / np.linalg.norm(camera - b.position) for b in seas
        ]
        if self.sun_light is None and not seas and not len(tracked):
            return
        points = [camera[None, :], tracked]
        points += [
            (body.position + up * body.radius)[None, :] for body, up in zip(seas, ups)
        ]
        # The near seas take the local shadows per pixel (sea.glsl).
        local = np.arange(1 + len(tracked) + len(seas)) < 1 + len(tracked)
        direct, ambient = yield from self._lights_at_stages(
            np.concatenate(points), local
        )
        scale = self.light_scale
        if self.sun_light is not None:
            self.sun_light.node().set_color((*(direct[0] * scale), 1.0))
            toward = self._sun_toward(camera)
            self.sun_light.node().set_direction(Vec3(*(-toward)))
            self.ambient_light.node().set_color((*(ambient[0] * scale), 1.0))
        count = len(tracked)
        if count:
            self.tracked.apply(
                direct[1 : 1 + count] * scale,
                ambient[1 : 1 + count] * scale,
                self._sun_toward(tracked),
            )
        for i, (body, up) in enumerate(zip(seas, ups), start=1 + count):
            self._light_ocean(body, up, direct[i], ambient[i])

    def _cover_inputs(self, camera: np.ndarray):
        """The clouds a game's translucent surfaces read: those of the body
        with clouds the camera is nearest (by sea level), as composited this
        frame; None without."""
        cloudy = [body for body in self.bodies if body.clouds is not None]
        if not cloudy:
            return None
        body = min(
            cloudy, key=lambda b: float(np.linalg.norm(camera - b.position)) - b.radius
        )
        return body.clouds.cover_inputs()

    def _shade_models(self, camera_render: np.ndarray, tracked: np.ndarray) -> None:
        """The tracked nodes drawn by the model shader: each given the inputs
        of the body nearest it (open space's without a body), this frame's.

        :param tracked: (n, 3) the tracked nodes' world positions"""
        shaded = self.tracked.shaded
        if not any(shaded):
            return
        lightings = [body.models for body in self._landed] or [self.space_models]
        for lighting in lightings:
            lighting.set_light_scale(self.light_scale)
            lighting.update(camera_render)
        nearest = np.zeros(len(shaded), dtype=int)
        if self._landed:
            nearest = self._nearest_indices(tracked)
        for node, shader, index in zip(self.tracked.nodes, shaded, nearest):
            if shader:
                lightings[index].apply(node)

    def _light_ocean(
        self, body: Body, up: np.ndarray, direct: np.ndarray, ambient: np.ndarray
    ) -> None:
        """Light the sea's near look as the sea under the camera (*direct*
        and *ambient* there, the clouds' shadow left out), relative to the
        daylight its colour was tuned in (dark at night): the sun's share
        apart, which the clouds' shadow dims per pixel."""
        sea = body.position + up * body.radius
        sun_light = direct * max(float(body.sun_direction @ up), 0.0)
        light = sun_light + ambient
        if body.ocean_reference is None:
            elevation = math.radians(body.look.ocean.tuned_elevation_deg)
            east, _ = east_north(up)
            tuned = math.sin(elevation) * up + math.cos(elevation) * east
            sun = self._sun_colour  # at the reference distance
            if body.atmosphere is not None:
                sun = sun * self.atmospheres.transmittance_to_sun(
                    body.atmosphere, sea, tuned
                )
            body.ocean_reference = sun * math.sin(elevation) + np.asarray(
                body.look.ground_ambient_light
            )
        # As lit as before the split (the sum is clipped), shared as the
        # sun and the sky share it.
        total = np.clip(light / body.ocean_reference, 0.0, 1.5)
        sun_share = np.divide(sun_light, light, out=np.zeros(3), where=light > 0.0)
        body.ocean.set_light(total * (1.0 - sun_share), sun=total * sun_share)

    # ── teardown ────────────────────────────────────────────────────────────

    def destroy(self) -> None:
        """Remove every part and the lights, and stop the workers."""
        self.tracked.clear()
        self.cover.clear()
        self.space_models.destroy()
        if self.casters is not None:
            self.casters.destroy()
            self.casters = None
        render = self.app.render
        for light in (self.sun_light, self.ambient_light):
            if light is not None:
                render.clear_light(light)
                light.remove_node()
        self.sun_light = self.ambient_light = None
        if self.star_disc is not None:
            self.star_disc.remove()
            self.star_disc = None
        if self.sky is not None:
            self.sky.remove()
            self.sky = None
        for body in self.bodies:
            if body.ocean is not None:
                body.ocean.destroy()
            if body.lava is not None:
                body.lava.destroy()
            if body.cloud_maps is not None:
                body.cloud_maps.destroy()
            if body.cloud_light is not None:
                body.cloud_light.destroy()
            if body.models is not None:
                body.models.destroy()
            if body.shadow_map is not None:
                body.shadow_map.destroy()
            if body.clouds is not None:
                body.clouds.remove()
            if body.terrain is not None:
                body.terrain.destroy()
        self.bodies = []
        for asteroids in self.fields:
            asteroids.destroy()
        self.fields = []
        self._field_looks = []
        self._remove_smooth_collisions()
        self.executor.shutdown()
