"""
World files: a whole world (its planets, moons and star, its rings and
asteroid fields, its sky) in YAML, loaded in one line::

    from world_builder.world_file import load_world

    world = load_world(app, "my_world.yaml")      # once
    ...
    world.update(camera_position_world)            # every frame

The file defines the world and nothing about how it is run: no quality, no
camera, no clock (they are arguments of :func:`load_world` and of the game).
It has every knob of every object, and a part of it may live in another file
of the same folder (``{name: my_planet, file: my_planet.yaml}``), so a world
reads as a list of bodies and a body can be reused (see :mod:`config` for the
rules, and ``docs/source/world_file.md`` for the keys)::

    home: planet                    # the home body (None: the first with terrain)
    auto_exposure: {...}            # AutoExposureLook, or null
    sky: {...}                      # SkyLook: every field
    space_ambient: [r, g, b]
    bodies:
      - name: planet
        position_m: [x, y, z]
        density_kg_m3: 5514           # or mass_kg
        radius_m: 6.0e5               # its terrain's too
        terrain: {...}                # PlanetSpec: every field but its radius,
                                      # sea and climate (the body's)
        atmosphere: {...}             # AtmosphereParams, or null for airless
        climate:                      # ClimateLook (needed with terrain)
          temperature: {...}          # the terrain's temperatures
          humidity: {...}             # its humidity
          weather: {pins, upper_wind, clouds}  # WeatherLook, or null
        ocean: {...}                  # OceanLook, or null: no sea
        ambient: [r, g, b]
        exposure: ..
      - name: sun                     # the star: no terrain
        position_m: [x, y, z]
        density_kg_m3: 1408
        terrain: null
        radius_m: 6.957e8
        is_star: true                 # default false; then StarLook's keys here:
        colour: [..]
        reference_distance_m: ..
        brightness_curve_points: [..]
        surface: {...}
        corona: {...}
        prominences: {...}
        chromosphere: {...}
        atmosphere: null, climate: null, ocean: null, ambient: .., exposure: ..
    fields:
      - name: ring
        position_m: [x, y, z]
        axis: [x, y, z]               # its z axis (a ring's normal); or
                                      # orientation: [w, x, y, z]
        spec: {...}                   # FieldSpec: shape, density, sizes_m, ...
        ambient: .., exposure: .., far_m: .., haze: .., keep_outs: [..]

Positions are metres in the world frame; the game places its camera there.
"""

from __future__ import annotations

import functools
import logging
import math
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from world_builder.asteroids.spec import FieldSpec, KeepOut
from world_builder.climate import ClimateLook
from world_builder.config import (
    _MOVED,
    MIGRATE,
    RENAMED,
    ConfigError,
    Context,
    build,
    dump_yaml,
    load_document,
    to_config,
)
from world_builder.depth import ReversedDepthCamera
from world_builder.settings import WorldSettings
from world_builder.terrain.chart import BodyChart
from world_builder.terrain.planet import PlanetSpec
from world_builder.world import (
    COLLISION_MASK,
    AutoExposureLook,
    BodyLook,
    FieldLook,
    SkyLook,
    StarLook,
    World,
)

#: The camera's far plane before the first frame: the sea's reflection camera
#: copies the lens when it is built, so it is set before the world.
INITIAL_FAR_M = 600000.0
#: Sleep this long after a loading step that still loads (:meth:`GameWorld.load_steps`)
LOADING_PAUSE_S = 0.005

__all__ = [
    "SHIPPED_FIELDS",
    "SHIPPED_PLANETS",
    "SHIPPED_STARTS",
    "WORLDS_PATH",
    "GameWorld",
    "WorldSpec",
    "load_field",
    "load_planet",
    "load_world",
    "parse_world",
    "shipped_start",
    "with_keep_outs",
    "world_to_yaml",
]

#: The shipped world files (and the bodies they link).
WORLDS_PATH = Path(__file__).parent / "worlds"
#: The shipped body files, for tools that draw one planet.
SHIPPED_PLANETS = ("planet", "earth", "desert", "forest", "moon", "ice")
#: The shipped field files, for tools that draw one field.
SHIPPED_FIELDS = ("asteroid_cube", "asteroid_icy_ball", "ring")

#: Where the demos and tools start on the shipped worlds (lat, lon degrees),
#: by file name: the files place nothing there (their origin is lat 0, lon 0),
#: it is a good place to look from (:func:`shipped_start`).
SHIPPED_STARTS = {
    **dict.fromkeys(("planet", "three_planets", "near_sun"), (20.91, 30.4)),
    **dict.fromkeys(("tiny", "tiny_world"), (33.3, -147.0)),
    **dict.fromkeys(
        ("earthlike", "earth", "forest", "desert", "ice", "moon"), (42.0, 10.0)
    ),
}

_TOP = {"home", "auto_exposure", "sky", "space_ambient", "bodies", "fields"}

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorldSpec:
    """What a world file defines.

    :ivar bodies: its planets and moons, and its star (a body with a
        :class:`StarLook`; none: no direct light)
    :ivar fields: its asteroid fields and rings
    :ivar home: its home body's name (None: the first body with terrain; the
        file has no ``home`` or ``home: null``)
    :ivar exposure: its auto-exposure (None: none, every part's exposure its
        look's; the file has no ``exposure`` or ``exposure: null``)
    :ivar sky: its sky (None: no skybox; the file has no ``sky`` or ``sky: null``)
    :ivar space_ambient: the sky light away from every body, linear (None:
        none; a file without ``space_ambient``)
    """

    bodies: tuple[BodyLook, ...] = ()
    fields: tuple[FieldLook, ...] = ()
    home: str | None = None
    auto_exposure: AutoExposureLook | None = None
    sky: SkyLook | None = None
    space_ambient: tuple[float, float, float] | None = None

    def home_body(self) -> BodyLook | None:
        """:returns: the home body (:attr:`home`, else the first with
        terrain), None without one"""
        for body in self.bodies:
            if (self.home is None and body.spec is not None) or body.name == self.home:
                return body
        return None

    def chart(self, body_name: str) -> BodyChart:
        """The chart of a body of the world, placed where the file puts it
        (no window needed): levels write positions in chart metres. Every body
        is charted from latitude 0, longitude 0.

        :raises KeyError: for a name that is not a body's
        """
        for body in self.bodies:
            if body.name == body_name:
                return BodyChart(0.0, 0.0, body.radius_m, body.position_m)
        raise KeyError(body_name)


def parse_world(source: Path | str | dict) -> WorldSpec:
    """Read a world file (no window needed).

    :param source: the YAML file, or its parsed mapping (links are then
        looked for in the current folder)
    :raises ConfigError: (a ValueError) on anything that is not valid, with
        where it is
    """
    if isinstance(source, dict):
        base = Path.cwd()
        from world_builder.config import expand

        data = expand(source, base)
    else:
        base = Path(source).parent
        data = load_document(source)
    if "sun" in data:
        raise ConfigError(
            "sun: the sun is a body now: an entry of bodies with terrain: null, "
            "a radius, is_star: true and its keys (docs/source/world_file.md)"
        )
    unknown = set(data) - _TOP
    if unknown:
        raise ConfigError(
            f"unknown keys {sorted(unknown)} (a world has {sorted(_TOP)})"
        )
    ctx = Context(base)
    kwargs: dict[str, Any] = {}
    if "home" in data:
        kwargs["home"] = build(str | None, data["home"], ctx, "home")
    if "auto_exposure" in data:
        kwargs["auto_exposure"] = build(
            AutoExposureLook | None, data["auto_exposure"], ctx, "auto_exposure"
        )
    if "sky" in data:
        kwargs["sky"] = build(SkyLook | None, data["sky"], ctx, "sky")
    if "space_ambient" in data:
        kwargs["space_ambient"] = build(
            tuple[float, float, float] | None,
            data["space_ambient"],
            ctx,
            "space_ambient",
        )
    bodies = data.get("bodies") or []
    fields_ = data.get("fields") or []
    for kind, items in (("bodies", bodies), ("fields", fields_)):
        if not isinstance(items, list):
            raise ConfigError(f"{kind}: must be a list")
    looks = tuple(_body(b, base, f"bodies[{i}]") for i, b in enumerate(bodies))
    names = [look.name for look in looks]
    home = kwargs.get("home")
    if home is not None and home not in names:
        raise ConfigError(f"home: no body called {home!r} (there is {names})")
    stars = [look.name for look in looks if look.star is not None]
    if len(stars) > 1:
        raise ConfigError(f"bodies: one star at most, not {stars}")
    return WorldSpec(
        bodies=looks,
        fields=tuple(_field(f, base, f"fields[{i}]") for i, f in enumerate(fields_)),
        **kwargs,
    )


def shipped_start(source: Path | str) -> tuple[float, float]:
    """:returns: where tools start on a world file or body file (its
    :data:`SHIPPED_STARTS` entry by file name), else lat 0, lon 0"""
    return SHIPPED_STARTS.get(Path(source).stem, (0.0, 0.0))


def load_planet(source: Path | str) -> PlanetSpec:
    """The planet of a body file (``terrain:`` block) or of a world file's
    first body (no window needed). Read once per file version: the specs are
    frozen, so callers share them.

    :param source: a path, or the name of a body file of the shipped worlds
        folder (``"desert"``: see :data:`SHIPPED_PLANETS`)
    :raises ConfigError: if the file has no planet, or it is not valid
    """
    return _planet(*_locate(source))


def load_field(source: Path | str) -> FieldSpec:
    """The spec of a field file (``spec:`` block) or of a world file's first
    field (no window needed). Read once per file version, as
    :func:`load_planet`.

    :param source: a path, or the name of a field file of the shipped worlds
        folder (``"ring"``: see :data:`SHIPPED_FIELDS`)
    :raises ConfigError: if the file has no field, or it is not valid
    """
    return _field_spec(*_locate(source))


def _locate(source: Path | str) -> tuple[str, int]:
    """:returns: the file's path and modification time, for the caches"""
    path = Path(source)
    if not path.suffix and not path.exists():
        path = WORLDS_PATH / f"{source}.yaml"
    return str(path), path.stat().st_mtime_ns


@functools.lru_cache(maxsize=64)
def _planet(path: str, mtime: int) -> PlanetSpec:
    data = load_document(path)
    if "terrain" not in data and data.get("bodies"):
        data = data["bodies"][0]
    if "terrain" not in data:
        raise ConfigError(f"{path}: has no terrain")
    planet = _planet_data(data, "")
    ctx = Context(Path(path).parent, has_ocean=data.get("ocean") is not None)
    _read_climate(data, ctx, "")
    return build(PlanetSpec, planet, ctx, "terrain")


def _read_climate(data: dict, ctx: Context, path: str) -> None:
    """Put a body's temperatures and humidity in *ctx*, for its terrain.

    :raises ConfigError: a body with terrain and no climate
    """
    where = f"{path}." if path else ""
    climate = data.get("climate")
    if isinstance(data.get("terrain"), dict) and climate is None:
        raise ConfigError(
            f"{where}climate: a body with terrain needs one: its temperature "
            "and humidity (weather: null for no weather)"
        )
    if climate is not None:
        look = build(ClimateLook, climate, ctx, f"{where}climate")
        ctx.climate = look.terrain_climate


def _planet_data(data: dict, path: str) -> Any:
    """A body's terrain block with the body's radius in it (a file gives it
    once, at the body: the terrain's is that)."""
    planet = data["terrain"]
    where = f"{path}." if path else ""
    if not isinstance(planet, dict):
        return planet
    if "radius_m" in planet:
        raise ConfigError(
            f"{where}terrain.radius_m: give it once, as the body's radius_m "
            "(beside terrain:)"
        )
    if data.get("radius_m") is None:
        raise ConfigError(f"{where}radius_m: is required (the body's)")
    return {**planet, "radius_m": data["radius_m"]}


@functools.lru_cache(maxsize=64)
def _field_spec(path: str, mtime: int) -> FieldSpec:
    data = load_document(path)
    if "spec" not in data and data.get("fields"):
        data = data["fields"][0]
    if "spec" not in data:
        raise ConfigError(f"{path}: has no field")
    return build(FieldSpec, data["spec"], Context(Path(path).parent), "spec")


#: A body's keys in a file: BodyLook's (its spec as ``terrain``, its star's
#: as ``is_star``), and its mass or density
_BODY_KEYS = {f.name for f in fields(BodyLook)} - {"spec", "star"} | {
    "terrain",
    "density_kg_m3",
}
#: A star's keys, beside the body's when ``is_star: true``
_STAR_KEYS = {f.name for f in fields(StarLook)}


def _body(data: Any, base: Path, path: str) -> BodyLook:
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: needs a mapping")
    data = dict(data)
    ctx = Context(base, has_ocean=data.get("ocean") is not None)
    if "star" in data:
        raise ConfigError(
            f"{path}.star: is now is_star: true, the star's keys (colour, "
            "surface, corona, ...) beside the body's (docs/source/world_file.md)"
        )
    is_star = build(bool, data.pop("is_star", False), ctx, f"{path}.is_star")
    # Unknown keys first: a body's keys wrapped in one of their own (a linked
    # file's) would otherwise read as its first required key missing; a
    # star's keys are a star's only
    for key in sorted(data):
        moved = _MOVED.get(("BodyLook", key))
        if moved is not None:
            raise ConfigError(f"{path}.{key}: {moved} ({MIGRATE})")
        renamed = RENAMED.get(("BodyLook", key)) or RENAMED.get(("StarLook", key))
        if renamed is not None:
            raise ConfigError(f"{path}.{key}: renamed to {renamed} ({MIGRATE})")
    unknown = set(data) - _BODY_KEYS - (_STAR_KEYS if is_star else set())
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    if "terrain" not in data:
        raise ConfigError(f"{path}.terrain: is required (null: none)")
    _read_climate(data, ctx, path)
    planet = build(PlanetSpec | None, _planet_data(data, path), ctx, f"{path}.terrain")
    data.pop("terrain")
    ctx.planet = planet
    star = None
    if is_star:
        star = {key: data.pop(key) for key in _STAR_KEYS if key in data}
    data["star"] = None if star is None else build(StarLook, star, ctx, path)
    mass = data.pop("mass_kg", None)
    density = data.pop("density_kg_m3", None)
    if (mass is None) == (density is None):
        raise ConfigError(f"{path}: give exactly one of mass_kg and density_kg_m3")
    if mass is None:
        if planet is not None:
            radius = planet.radius_m
        else:
            radius = _number(data.get("radius_m"), f"{path}.radius_m")
        mass = (
            _number(density, f"{path}.density_kg_m3") * 4.0 / 3.0 * math.pi * radius**3
        )
    data["mass_kg"] = _number(mass, f"{path}.mass_kg")
    data["spec"] = planet
    return build(BodyLook, data, ctx, path)


def _number(value: Any, path: str) -> float:
    return build(float, value, Context(), path)


def _field(data: Any, base: Path, path: str) -> FieldLook:
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: needs a mapping")
    data = dict(data)
    if "axis" in data:
        if "orientation" in data:
            raise ConfigError(f"{path}: give axis or orientation, not both")
        axis = build(tuple[float, float, float], data.pop("axis"), Context(), path)
        data["orientation"] = _z_to(axis, f"{path}.axis")
    return build(FieldLook, data, Context(base), path)


def _z_to(axis: tuple[float, float, float], path: str) -> tuple[float, ...]:
    """:returns: the unit quaternion (w, x, y, z) turning +z onto *axis* by
    the shortest way"""
    a = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if norm == 0.0:
        raise ConfigError(f"{path}: cannot be the zero vector")
    a /= norm
    if a[2] < -1.0 + 1e-12:  # straight down: half a turn about x
        return (0.0, 1.0, 0.0, 0.0)
    q = np.array([1.0 + a[2], -a[1], a[0], 0.0])
    q /= np.linalg.norm(q)
    return tuple(float(x) for x in q)


def world_to_yaml(spec: WorldSpec) -> str:
    """:returns: *spec* as one self-contained world file (no links; image
    paths absolute). Mostly to read what a world is made of."""
    out: dict[str, Any] = {}
    if spec.home is not None:
        out["home"] = spec.home
    if spec.auto_exposure is not None:
        out["auto_exposure"] = to_config(spec.auto_exposure)
    if spec.sky is not None:
        out["sky"] = to_config(spec.sky)
    if spec.space_ambient is not None:
        out["space_ambient"] = list(spec.space_ambient)
    out |= {"bodies": [], "fields": []}
    for body in spec.bodies:
        ctx = Context(planet=body.spec)
        if body.spec is not None and body.climate is None:
            # The terrain's climate is written as the body's, without weather
            body = replace(body, climate=ClimateLook.of(body.spec, None))
        dumped = to_config(body, ctx=ctx)
        planet = dumped.pop("spec")
        if isinstance(planet, dict):
            planet.pop("radius_m")  # the body's
        star = dumped.pop("star")
        dumped = {"terrain": planet, **dumped}
        if star is not None:
            dumped |= {"is_star": True, **star}
        out["bodies"].append(dumped)
    out["fields"] = [to_config(f) for f in spec.fields]
    return dump_yaml(out)


# ── the loaded world ─────────────────────────────────────────────────────────


class GameWorld:
    """A world loaded from a file: the :class:`World` and its depth camera,
    updated in one call.

    :ivar spec: what the file defined
    :ivar world: the :class:`World`: bodies, fields, sky, lights, gravity,
        collisions (see its docs)
    :ivar views: more cameras (camera NodePaths: a rear-view mirror's) the
        asteroid fields and rings are drawn for, besides the game's own; the
        game adds and removes them as they are shown (the list is read on
        every :meth:`update`)
    :ivar depth: the reversed camera
        (:class:`~world_builder.depth.ReversedDepthCamera`); None in an app
        without a window (``window-type none``: a game's headless runs),
        which draws nothing
    """

    def __init__(self, app: Any, spec: WorldSpec, world: World) -> None:
        self.app = app
        self.spec = spec
        self.world = world
        self.views: list[Any] = []
        self.depth: ReversedDepthCamera | None = None
        if getattr(app, "win", None) is None:
            LOGGER.info("no window: the world is built without its depth camera")
            return
        self.depth = ReversedDepthCamera(app, near=1.0, render=world.settings.render)
        if not self.depth.float_depth:
            LOGGER.warning(
                "the window has no float depth buffer: depth precision is a "
                "24-bit range's (open it with depth.float_depth_fbprops())"
            )
        world.use_depth_camera(self.depth)

    def body(self, name: str):
        """:returns: the built body called *name* (:meth:`World.body`)"""
        return self.world.body(name)

    def chart(self, body_name: str) -> BodyChart:
        """:returns: the chart of a body, as the file places it
        (:meth:`WorldSpec.chart`)"""
        return self.spec.chart(body_name)

    def field(self, name: str):
        """:returns: the built field called *name* (:meth:`World.field`)"""
        return self.world.field(name)

    def update(self, origin_world: Any) -> None:
        """Draw the world for a frame: call it once per frame, after moving
        the camera.

        :param origin_world: the camera's position in the world frame, metres
            (float64; the camera itself stays at render's origin)

        The asteroid fields are drawn for :attr:`views` too.
        """
        views = tuple(self.views)
        if self.depth is None:
            self.world.update(origin_world, views=views)
            return
        self.depth.update(self.world.far_distance(origin_world))
        self.world.update(origin_world, far=self.depth.far, views=views)

    def load_steps(
        self,
        step: Callable[[], None],
        quiet_s: float = 0.5,
        timeout_s: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        pause: Callable[[float], None] = time.sleep,
    ) -> Generator[None, None, bool]:
        """Hold a game's loading phase until the world has loaded around the
        camera (ground not drawn yet is not solid): *step* once per
        iteration, until :attr:`World.loading` has stayed False for *quiet_s*
        (it flickers in flight, one quiet frame is not enough).

        The generator yields once per step, for the game to advance a loading
        animation by, and returns whether the world loaded (True) or
        *timeout_s* ran out (False, logged: the game may start anyway)::

            for _ in game_world.load_steps(step):
                render_loading_frame()

        :param step: advance the game by a frame: the game loop is paused
            while it loads, so this is what runs a frame (it moves render's
            origin and calls :meth:`update`)
        :param quiet_s: how long :attr:`World.loading` must stay False, seconds
        :param timeout_s: give up after this long, seconds
        :param clock: real time, seconds
        :param pause: sleeps, seconds: a few milliseconds after each step
            that still loads, as the workers' results come back through a
            thread of this process, which a loop that never sleeps starves
        """
        start = clock()
        quiet_since = None
        while True:
            step()
            now = clock()
            if self.world.loading:
                quiet_since = None
                pause(LOADING_PAUSE_S)
            elif quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= quiet_s:
                return True
            if now - start >= timeout_s:
                LOGGER.warning(
                    f"world still loading after {timeout_s:.0f} s: giving up waiting"
                )
                return False
            yield

    def destroy(self) -> None:
        """Remove the world and stop its workers."""
        if self.depth is not None:
            self.depth.destroy()
        self.world.destroy()


def with_keep_outs(
    spec: WorldSpec, keep_outs: Mapping[str, Sequence[KeepOut]]
) -> WorldSpec:
    """*spec* with more room kept clear in some of its fields.

    :param keep_outs: field name -> the room to keep clear there, added to the
        field's own (the file's)
    :raises ConfigError: a name that is not one of the fields
    """
    names = {look.name for look in spec.fields}
    unknown = sorted(set(keep_outs) - names)
    if unknown:
        raise ConfigError(
            f"keep_outs: no field called {unknown} (the world has {sorted(names)})"
        )
    fields = tuple(
        replace(look, keep_outs=(*look.keep_outs, *keep_outs[look.name]))
        if look.name in keep_outs
        else look
        for look in spec.fields
    )
    return replace(spec, fields=fields)


def load_world(
    app: Any,
    source: Path | str | WorldSpec,
    *,
    keep_outs: Mapping[str, Sequence[KeepOut]] | None = None,
    settings: WorldSettings | None = None,
    backend: str = "process",
    clock: Any = None,
    collision_mask: Any = COLLISION_MASK,
    **world_args: Any,
) -> GameWorld:
    """Build the world a file defines around a game's camera.

    :param app: the ShowBase
    :param source: the world file (YAML), or a :class:`WorldSpec` (what
        :func:`parse_world` returns, changed or built by the game)
    :param keep_outs: room a level keeps clear in some fields, by field name,
        added to the file's (see :func:`with_keep_outs`)
    :param settings: what every part costs; None = HIGH
    :param backend: where chunks and cloud tiles are generated
        (``"process"``, ``"thread"`` or ``"inline"``)
    :param clock: game time in seconds, a callable; None = Panda's frame time
    :param collision_mask: the into mask of the collision nodes of every
        terrain: bodies' ground and sea, fields' rocks, all solid from the
        start (named ``"terrain"``; None = nothing is solid). The game only
        gives its mask
    :param world_args: any other argument of :class:`World` that is the
        game's (``lights``, ``light_scale``, ``light_period``)
    :returns: the loaded world
    :raises ConfigError: a keep-out for a field the world does not have
    :raises NativeCollisionError: the native collision library is missing
        (``invoke native``)
    """
    spec = source if isinstance(source, WorldSpec) else parse_world(source)
    if keep_outs:
        spec = with_keep_outs(spec, keep_outs)
    # Before the world is built: the sea's reflection camera copies the lens.
    # (An app without a window has none.)
    if getattr(app, "camLens", None) is not None:
        app.camLens.set_near_far(1.0, INITIAL_FAR_M)
    world = World(
        app,
        spec.bodies,
        sky=spec.sky,
        auto_exposure=spec.auto_exposure,
        home=spec.home,
        settings=settings,
        clock=clock,
        collision_mask=collision_mask,
        backend=backend,
        space_ambient=spec.space_ambient,
        fields=spec.fields,
        **world_args,
    )
    return GameWorld(app, spec, world)
