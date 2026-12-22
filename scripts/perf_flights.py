"""
The flights ``perf_sweep.py`` measures in: six environments of the solar
system world, each a camera path flown in real time (the position follows the
clock: the same path on every machine, the frame count is what differs).

- ``ring``: across the ice planet's ring (rocks, haze, the planet beside)
- ``low_veg``: low over the home planet, vegetation and clouds
- ``high``: high over the home planet, the clouds below
- ``skim``: fast over the home planet's cloud tops
- ``volcano``: low over the volcanic planet, toward its volcanoes
- ``handover``: from over the home planet to the moon and back, looking at
  the planet: its clouds go far (to their decks) on the way out and come
  near again (the march warmed) on the way back

A path is precomputed (the ground under a low flight is sampled before it
starts), so flying costs the frame nothing but placing the camera.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from panda3d.core import LQuaternionf

import tools
from world_builder.terrain.planet import Planet
from world_builder.utils.chart import TangentFrame, dirs_from_latlon, latlon

#: Ground samples along a low flight's path.
PATH_SAMPLES = 96


@dataclass(frozen=True)
class SurfaceFlight:
    """A flight over a body, along the great circle from *start* toward
    *toward* (lat, lon degrees).

    :ivar body: the body's name
    :ivar agl_m: height over the ground (the highest ground near the path:
        it never dives into a hill); None = *asl_m* above sea level
    :ivar asl_m: height above sea level when *agl_m* is None
    :ivar speed_m_s: ground speed
    :ivar pitch_deg: nose down (negative) or up from the horizon
    :ivar sun: (azimuth, elevation) of the sun at the start, degrees
    """

    name: str
    body: str
    start: tuple[float, float]
    toward: tuple[float, float]
    speed_m_s: float
    pitch_deg: float
    agl_m: float | None = None
    asl_m: float = 0.0
    sun: tuple[float, float] = (210.0, 35.0)
    seconds: float = 6.0


@dataclass(frozen=True)
class RingFlight:
    """A straight flight across a field's ring (an annulus round its axis),
    through its plane at *radius_share* between its inner and outer radii.

    :ivar field: the field's name
    :ivar body: the body it circles (the sun is set from it)
    :ivar across_m_s: speed through the plane (along the axis)
    :ivar along_m_s: speed along the ring (round the axis)
    :ivar start_off_m: start this far off the plane
    """

    name: str
    field: str
    body: str
    radius_share: float
    across_m_s: float
    along_m_s: float
    start_off_m: float
    sun: tuple[float, float] = (120.0, 30.0)
    seconds: float = 6.0


@dataclass(frozen=True)
class TransferFlight:
    """From over a body to over another, along the line between their
    centres, and back, looking at the first body all along. The distance
    from the first body's centre changes by a constant factor a second (its
    clouds' footprint too), out in the first half, back in the second.

    :ivar body: the body left and come back to (the sun is set over it)
    :ivar to: the body flown to
    :ivar start_m: altitude over *body* at the start and the end
    :ivar turn_m: altitude over *to* at the turn (half-way in time)
    :ivar sun: (azimuth, elevation) of the sun over the start, degrees
    """

    name: str
    body: str
    to: str
    start_m: float
    turn_m: float
    sun: tuple[float, float] = (210.0, 35.0)
    seconds: float = 20.0


#: The environments, in the order they are flown.
ENVIRONMENTS = {
    "ring": RingFlight(
        "ring",
        field="ring",
        body="ice",
        radius_share=0.45,
        across_m_s=900.0,
        along_m_s=1200.0,
        start_off_m=2700.0,
    ),
    # Over the forest north-west of the home point (the forest biome's
    # weight times the vegetation density over 0.8 along it)
    "low_veg": SurfaceFlight(
        "low_veg",
        body="planet",
        start=(22.29, 29.10),
        toward=(22.29, 29.20),
        speed_m_s=120.0,
        pitch_deg=-12.0,
        agl_m=120.0,
    ),
    "high": SurfaceFlight(
        "high",
        body="planet",
        start=(20.6, 30.0),
        toward=(21.6, 31.0),
        speed_m_s=1500.0,
        pitch_deg=-25.0,
        asl_m=30000.0,
    ),
    "skim": SurfaceFlight(
        "skim",
        body="planet",
        start=(20.4, 29.6),
        toward=(20.4, 31.6),
        speed_m_s=2500.0,
        pitch_deg=-3.0,
        asl_m=7000.0,
    ),
    "volcano": SurfaceFlight(
        "volcano",
        body="volcanic",
        start=(-7.0, 30.2),
        toward=(-6.4, 33.4),
        speed_m_s=350.0,
        pitch_deg=-4.0,
        agl_m=500.0,
        sun=(250.0, 25.0),
    ),
    # The far-planet cloud tiers' handovers (the planet's clouds near under
    # about 1 300 km at 2560 x 1440, decks alone over about 3 000 km)
    "handover": TransferFlight(
        "handover",
        body="planet",
        to="moon",
        start_m=300e3,
        turn_m=2000e3,
    ),
}


def describe() -> dict:
    """:returns: every environment as plain data (a result file's header)"""
    return {
        name: asdict(env) | {"type": type(env).__name__}
        for name, env in ENVIRONMENTS.items()
    }


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _orientation(forward: np.ndarray, up: np.ndarray) -> LQuaternionf:
    """:returns: the camera rotation looking along *forward*, *up* above"""
    forward = _unit(forward)
    right = _unit(np.cross(forward, up))
    return tools.quat_from_axes(right, forward, np.cross(right, forward))


class Path:
    """A flight's camera, as a function of the time since it started."""

    def __init__(self, demo, env):
        self.env = env
        self._demo = demo
        world = demo.world.world
        if isinstance(env, RingFlight):
            self._ring(demo, world)
        elif isinstance(env, TransferFlight):
            self._transfer(world)
        else:
            self._surface(world)

    # ── set-up ─────────────────────────────────────────────────────────────

    def _surface(self, world) -> None:
        env = self.env
        body = world.body(env.body)
        self._body = body
        a = dirs_from_latlon(*env.start).reshape(3)
        b = dirs_from_latlon(*env.toward).reshape(3)
        self._a = _unit(a)
        self._axis = _unit(np.cross(a, b))  # the great circle's pole
        self._radius = body.radius
        distance = env.speed_m_s * env.seconds
        self._angles = np.linspace(0.0, distance / body.radius, PATH_SAMPLES)
        if env.agl_m is None:
            self._heights = np.full(PATH_SAMPLES, env.asl_m)
            return
        dirs = np.stack([self._dir(angle) for angle in self._angles])
        planet = Planet(body.look.spec)
        fine, _, _ = planet.sample_dirs(dirs, None, apply_stamps=True)
        coarse, _, _ = planet.sample_dirs(dirs, tools.START_COARSE_M, apply_stamps=True)
        ground = np.maximum(np.maximum(fine, coarse), 0.0)
        # The highest ground within a few samples either side: no diving.
        reach = 4
        padded = np.pad(ground, reach, mode="edge")
        lifted = np.max(
            np.stack([padded[i : i + PATH_SAMPLES] for i in range(2 * reach + 1)]), 0
        )
        self._heights = lifted + env.agl_m

    def _ring(self, demo, world) -> None:
        env = self.env
        look = next(f for f in demo.world.spec.fields if f.name == env.field)
        centre = np.asarray(look.position_m, dtype=np.float64)
        w, x, y, z = look.orientation  # world from field: its z is the axis
        axis = _unit(
            np.array(
                [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
            )
        )
        inner, outer = look.spec.shape.radius_m
        radius = inner + env.radius_share * (outer - inner)
        # A point of the ring, then round it and through its plane.
        side = _unit(np.cross(axis, [1.0, 0.0, 0.0]))
        self._body = world.body(env.body)
        self._start = centre + radius * side + env.start_off_m * axis
        along = _unit(np.cross(axis, side))
        self._velocity = env.along_m_s * along - env.across_m_s * axis
        inward = -side
        self._look = _unit(_unit(self._velocity) + 0.35 * inward)
        self._up = axis

    def _transfer(self, world) -> None:
        env = self.env
        self._body = world.body(env.body)
        to = world.body(env.to)
        line = to.position - self._body.position
        self._out = _unit(line)
        self._near = self._body.radius + env.start_m
        self._far = float(np.linalg.norm(line)) - to.radius - env.turn_m
        # Up on screen: the world's z, or x if the line is along z
        side = np.array([0.0, 0.0, 1.0])
        if abs(self._out @ side) > 0.9:
            side = np.array([1.0, 0.0, 0.0])
        self._up = _unit(side - (side @ self._out) * self._out)

    def _dir(self, angle: float) -> np.ndarray:
        """:returns: the unit direction *angle* radians along the circle"""
        a, k = self._a, self._axis
        return a * math.cos(angle) + np.cross(k, a) * math.sin(angle)

    # ── flying ─────────────────────────────────────────────────────────────

    def sun(self) -> np.ndarray:
        """:returns: the sun's direction (world) for the flight"""
        if isinstance(self.env, RingFlight):
            up = self._up
            frame_east = _unit(np.cross([0.0, 0.0, 1.0], up))
            frame_north = np.cross(up, frame_east)
            az, el = (math.radians(v) for v in self.env.sun)
            return (
                math.cos(el) * math.sin(az) * frame_east
                + math.cos(el) * math.cos(az) * frame_north
                + math.sin(el) * up
            )
        if isinstance(self.env, TransferFlight):
            lat, lon = latlon(self._out[None, :])
            frame = TangentFrame.at(float(lat[0]), float(lon[0]))
        else:
            frame = TangentFrame.at(*self.env.start)
        return tools.local_sun(*self.env.sun, frame)

    def place(self, seconds: float) -> None:
        """Put the demo's camera where the flight is *seconds* in."""
        demo = self._demo
        if isinstance(self.env, RingFlight):
            demo.cam_world = self._start + self._velocity * seconds
            demo._orientation = _orientation(self._look, self._up)
            return
        if isinstance(self.env, TransferFlight):
            self._place_transfer(seconds)
            return
        env = self.env
        angle = (env.speed_m_s * seconds) / self._radius
        height = float(np.interp(angle, self._angles, self._heights))
        up = self._dir(angle)
        ahead = np.cross(self._axis, up)  # along the circle
        pitch = math.radians(env.pitch_deg)
        forward = math.cos(pitch) * ahead + math.sin(pitch) * up
        demo.cam_world = self._body.position + up * (self._radius + height)
        demo._orientation = _orientation(forward, up)
        demo.body = self._body

    def _place_transfer(self, seconds: float) -> None:
        half = self.env.seconds / 2
        share = min(max(seconds, 0.0), self.env.seconds) / half
        share = share if share <= 1.0 else 2.0 - share  # out, then back
        distance = self._near * (self._far / self._near) ** share
        demo = self._demo
        demo.cam_world = self._body.position + self._out * distance
        demo._orientation = _orientation(-self._out, self._up)
