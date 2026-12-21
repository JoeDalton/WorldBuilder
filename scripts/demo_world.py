"""
Fly through a world file.

    python scripts/demo_world.py [WORLD.yaml] [options]

The default world is src/world_builder/worlds/solar_system.yaml (a home
planet and its moon, an ice planet and its ring); deep_space.yaml is a field
of asteroids in open space. Any world file works: write your own (see
docs/source/world_file.md).

The whole of loading it is two lines (see :class:`WorldDemo`)::

    self.world = load_world(self, path, settings=settings)    # once
    self.world.update(self.cam_world)                         # every frame

and the rest of this script is a camera, a HUD and the keys.

Options: ``--quality`` (and ``--terrain-quality`` etc.: a preset per part),
``--backend``, ``--size "W H"``, ``--frame-cap``, the view's way to the
screen (``--render-scale``, ``--msaa``, ``--fxaa``, ``--fsr``,
``--sharpness``), the game clock (``--cloud-time T`` seconds to start at,
``--time-scale S``, default 1: real time). The camera starts above the
home point, world_file.SHIPPED_STARTS (or at the first asteroid field's clear corridor
or edge); place it elsewhere with ``--body NAME --lat LAT --lon LON --alt M
[--heading DEG --pitch DEG]`` or ``--position X Y Z [--heading --pitch]`` (world
frame, metres). ``--frames N [--shot FILE.png]`` quits after N frames, saving
a picture.

Controls (AZERTY; the keys are where they are for the left hand)::

    arrows     forward / back, slide right / left     W / X   up / down
    S / Z      pitch up / down     D / Q   roll     A / E   yaw (all three
               about the camera's own axes)
    SHIFT      x5 speed (speed grows with the height above the ground)
    J / K      swing the sun round the home planet (its azimuth as seen
               from the point under the camera)
    I / U      raise / lower it there (its elevation; below the horizon too)
    PAGE UP/DN double / halve the speed
    Y          level the roll
    HOME       3 radii above the nearest body, looking down
    TAB        to the next body, over the side facing the camera
    R / END    back to the start
    F1 - F5, F7, F8   cycle terrain, atmosphere, sky, clouds, ocean, shadows,
               models quality;  F6 all
    B          cycle the clouds: LOW, MID, HIGH, ULTRA as today, then the
               sweep's proposals LOW*, MID*, HIGH*, ULTRA* (performance.md §51)
    F9         cycle the render scale: native, FSR 1's modes (0.77 to 0.5),
               ultra performance (0.33)
    F10        FSR 1 on / off (else bilinear)
    F11        cycle MSAA (off, 2, 4, 8, 16)     F12   FXAA on / off
    , / .      FSR 1 sharper / softer (RCAS, 0.1 stop steps)
    N          native (scale 1, no AA, no FSR) and back
    V          auto-exposure on / off (off: the home planet's look, as tuned)
    C          the star's corona off / on (as its file has it)
    H          the star's chromosphere off / on (as its file has it)
    P          the star's prominences off / on (as its file has them)
    ] / [      the game clock twice / half as fast (the clouds' wind, morph
               and boiling: a time-lapse)
    O          pause / resume the game clock
    BACKSPACE  the game clock back to 0
    F          print the camera pose in the --lat/--lon/--alt form
    ESC        quit

The HUD (top left) shows the nearest body, the height above it and above
its ground, where the camera looks and what the terrain is doing.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    ClockObject,
    Filename,
    GraphicsWindow,
    LQuaternionf,
    TextNode,
    Vec3,
)

sys.path.insert(0, str(Path(__file__).parent))

import tools  # noqa: E402
from world_builder import load_world  # noqa: E402
from world_builder.asteroids.spec import Annulus, Box, Sphere  # noqa: E402
from world_builder.clock import RealTimeClock  # noqa: E402
from world_builder.clouds.cover import translucent_bubble  # noqa: E402
from world_builder.post import (  # noqa: E402
    BILINEAR,
    FSR1,
    SCALE_PRESETS,
    RenderSettings,
)
from world_builder.quality import QualityLevel  # noqa: E402
from world_builder.settings import SECTIONS, WorldSettings  # noqa: E402
from world_builder.utils.chart import TangentFrame, latlon  # noqa: E402
from world_builder.world_file import shipped_start  # noqa: E402

DEFAULT_WORLD = tools.DEFAULT_WORLD
SPEED = 300.0  # metres/second at low altitude
BOOST = 5.0
MIN_CLEARANCE = 3.0  # metres the camera stays above the ground
ORBIT_RADII = 3.0  # HOME and TAB jump this high
HUD_PERIOD = 0.2  # seconds between HUD refreshes
#: Frames between two reckonings of the light at the camera, the game's
#: (SpaceFlight's LIGHT_PERIOD_FRAMES): a benchmark of the demo costs what it does
LIGHT_PERIOD = 3
HUD_LINE = 0.048  # the HUD's line spacing (its text's scale 0.04, as one text's)
#: Where a world with no body starts: this many times a field's extent from
#: its centre, when it has no corridor to start in.
START_EXTENT = 1.2

_ROTATIONS = (
    ("s", "z", "pitch", 40.0),
    ("d", "q", "roll", 60.0),
    ("a", "e", "yaw", 40.0),
)
#: Camera-local axes of pitch, roll and yaw (Panda's P, R and H).
_LOCAL_AXES = {"pitch": Vec3(1, 0, 0), "roll": Vec3(0, 1, 0), "yaw": Vec3(0, 0, 1)}
_TRANSLATIONS = (
    ("arrow_up", "arrow_down", 1),  # forward (+Y)
    ("arrow_right", "arrow_left", 0),  # right (+X)
    ("w", "x", 2),  # up (+Z)
)
#: Held, these swing the sun round the home planet, as seen from the point
#: under the camera: (plus, minus, axis: 0 its azimuth, 1 its elevation,
#: degrees a second)
_SUN_KEYS = (("j", "k", 0, 45.0), ("i", "u", 1, 25.0))
#: The sun's elevation swings between these, degrees
SUN_ELEVATION = (-89.0, 89.0)
_CONTROLS = (
    "shift",
    *(k for row in (*_ROTATIONS, *_TRANSLATIONS, *_SUN_KEYS) for k in row[:2]),
)
#: F1 - F5, F7 and F8 cycle these parts' presets, F6 all.
QUALITY_KEYS = (
    ("f1", "terrain"),
    ("f2", "atmosphere"),
    ("f3", "sky"),
    ("f4", "clouds"),
    ("f5", "ocean"),
    ("f7", "shadows"),
    ("f8", "models"),
)
QUALITY_ALL_KEY = "f6"
#: B cycles the clouds through these: today's presets, then the ones
#: proposed by the knob sweep (performance.md §51), "*" (name, the preset
#: they start from, the knobs changed). The rest of the settings stay.
CLOUD_CANDIDATES_KEY = "b"
CLOUD_CANDIDATES = (
    ("low", "low", {}),
    ("mid", "mid", {}),
    ("high", "high", {}),
    ("ultra", "ultra", {}),
    ("low*", "low", {"march_block": (4, 4), "march_steps": 32, "march_scale": 1.0}),
    ("mid*", "mid", {"march_block": (4, 4), "march_steps": 64, "march_scale": 1.0}),
    ("high*", "high", {"march_block": (4, 2), "march_steps": 96, "march_scale": 1.5}),
    (
        "ultra*",
        "ultra",
        {"march_block": (4, 2), "march_steps": 128, "march_scale": 1.5},
    ),
)


def cloud_candidate(settings: WorldSettings, index: int) -> WorldSettings:
    """:returns: *settings* with the clouds of :data:`CLOUD_CANDIDATES`'
    *index*-th (its preset, then its knobs)"""
    _, level, knobs = CLOUD_CANDIDATES[index]
    settings = settings.with_section_level("clouds", level)
    for name, value in knobs.items():
        settings = settings.with_value("clouds", name, value)
    return settings


#: F9 cycles these render scales: native, FSR 1's modes, ultra performance.
RENDER_SCALES = tuple(SCALE_PRESETS.values())
#: F11 cycles these.
MSAA_STEPS = (0, 2, 4, 8, 16)


def _level_name(settings: WorldSettings, section: str) -> str:
    level = settings.section_level(section)
    return "custom" if level is None else level.value


def _next_level(level: QualityLevel | None) -> QualityLevel:
    """:returns: the next preset, cheapest after dearest (HIGH after custom)"""
    if level is None:
        return QualityLevel.HIGH
    levels = list(QualityLevel)
    return levels[(levels.index(level) + 1) % len(levels)]


def _short_of(bodies, start: np.ndarray, step: np.ndarray) -> np.ndarray:
    """:returns: start + step, or where that move first meets a body's
    surface (MIN_CLEARANCE above its sea level): a fast frame's step can
    cross a whole body (the sun), and the floor alone sees only where it
    ends."""
    end = start + step
    length = float(np.linalg.norm(step))
    if length == 0.0:
        return end
    d = step / length
    nearest = length
    for body in bodies:
        oc = start - body.position
        radius = body.radius + MIN_CLEARANCE
        b = float(oc @ d)
        c = float(oc @ oc) - radius * radius
        disc = b * b - c
        if c <= 0.0 or disc < 0.0:  # inside already (the floor's), or a miss
            continue
        t = -b - disc**0.5  # the nearer crossing
        if 0.0 <= t < nearest:
            nearest = t
    return start + d * nearest


class WorldDemo(ShowBase):
    """A free-flying camera in a world file's world.

    :ivar world: the loaded :class:`GameWorld` (``world.world`` is the
        :class:`World`)
    :ivar settings: what every part costs
    :ivar cam_world: the camera in the world frame, metres, float64 (the
        camera itself stays at render's origin)
    :ivar speed: metres/second at low altitude
    """

    def __init__(
        self,
        path: Path | str = DEFAULT_WORLD,
        settings: WorldSettings | None = None,
        backend: str = "process",
        start: dict | None = None,
        bubble: tuple[float, float] | None = None,
        cover: bool = True,
        clock: RealTimeClock | None = None,
    ) -> None:
        """
        :param path: the world file
        :param settings: what every part costs; None = HIGH
        :param backend: where chunks and cloud tiles are generated
        :param start: where the camera starts: ``{body, lat, lon, alt,
            heading, pitch}`` or ``{position: (x, y, z), heading, pitch}``;
            None = :meth:`default_start`
        :param bubble: a translucent bubble (``clouds.cover.translucent_bubble``)
            this far ahead of the start, of this radius, metres: to see the
            clouds in front of a game's translucent surfaces hide it
        :param cover: the bubble is faded by the clouds in front of it
            (``World.track_translucent``); False: as before (laid over them)
        :param clock: the game clock the world's time comes from (the
            clouds' motion); None = real time from 0
        """
        super().__init__()
        self.setFrameRateMeter(True)
        self.disable_mouse()
        self._clock = ClockObject.get_global_clock()
        self.camLens.set_fov(70)
        self.set_background_color(0.0, 0.0, 0.0, 1.0)
        self.settings = settings or WorldSettings()
        self.speed = SPEED
        self.cam_world = np.zeros(3)
        self._orientation = LQuaternionf()
        self._ground = 0.0
        print("starting terrain workers ...")
        # The one line: lens, bodies, fields, sky, sun, lights, depth camera.
        #: The game clock (the clouds move with it: [ ] O BACKSPACE)
        self.game_clock = clock or RealTimeClock()
        #: Where the demo starts on its home body (lat, lon degrees)
        self.home_point = shipped_start(path)
        self.world = load_world(
            self,
            path,
            settings=self.settings,
            backend=backend,
            clock=self.game_clock.get_current_time,
            light_period=LIGHT_PERIOD,
        )
        #: Every body, the star too; the home (the world's)
        self.bodies = list(self.world.world.bodies)
        #: The bodies with terrain, in order (what the tools index)
        self.planets = [b for b in self.bodies if b.terrain is not None]
        self.home = self.world.world.home
        #: The nearest body, a sun with a position counted (the camera's
        #: frame: its lat/lon, altitude, up, the printed pose); and the
        #: nearest planet (its terrain: the ground under the camera)
        self.body = self.home
        self.planet = self.home
        self.start = start or self.default_start()
        self._keys = dict.fromkeys(_CONTROLS, False)
        self._native_saved: RenderSettings | None = None
        self._bind_keys()
        # One text per line, set only when its text changed.
        self._hud: list[OnscreenText] = []
        self._hud_hidden = False
        self._hud_time = -1.0
        self.reset_camera()
        self.bubble = None
        if bubble is not None:
            distance, radius = bubble
            self.bubble = translucent_bubble(radius)
            self.bubble.reparent_to(self.render)
            self._bubble_world = self.cam_world + self._forward() * distance
            if cover:
                self.world.world.track_translucent(self.bubble)
        self.taskMgr.add(self._update, "world_demo_update")

    # ── start ──────────────────────────────────────────────────────────────

    def default_start(self) -> dict:
        """:returns: a start: over :attr:`home_point`; else at
        the first field's first keep-out (a corridor to fly along), else at
        the field's edge looking at it; else the origin"""
        if self.home is not None:
            spec = self.home.look.spec
            lat, lon = self.home_point
            return {
                "body": self.home.name,
                "lat": lat,
                "lon": lon,
                "alt": tools.ground_height(spec, lat, lon) + tools.START_CLEARANCE,
                "heading": 0.0,
                "pitch": -8.0,
            }
        if not self.world.spec.fields:
            return {"position": (0.0, 0.0, 0.0)}
        look = self.world.spec.fields[0]
        centre = np.array(look.position_m)
        keep_outs = look.spec.keep_outs
        if keep_outs and keep_outs[0].end_m is not None:
            a, b = np.array(keep_outs[0].centre_m), np.array(keep_outs[0].end_m)
            return {"position": tuple(centre + a), **_look_along(b - a)}
        shape = look.spec.shape
        extent = {
            Box: lambda s: max(s.half_size_m),
            Sphere: lambda s: s.radius_m,
            Annulus: lambda s: s.outer_m,
        }.get(type(shape), lambda s: 1000.0)(shape)
        return {
            "position": tuple(centre + (0.0, -START_EXTENT * extent, 0.0)),
            **_look_along(np.array([0.0, 1.0, 0.0])),
        }

    def reset_camera(self) -> None:
        """Back to the start."""
        s = self.start
        if "position" in s:
            self.place_at(s["position"], s.get("heading", 0.0), s.get("pitch", 0.0))
            return
        body = next((b for b in self.bodies if b.name == s["body"]), self.home)
        self.place_camera(
            s["lat"],
            s["lon"],
            s["alt"],
            s.get("heading", 0.0),
            s.get("pitch", 0.0),
            body,
        )

    def place_at(self, position, heading: float = 0.0, pitch: float = 0.0) -> None:
        """Put the camera at a world position, heading and pitch (degrees) in
        the world frame, no roll."""
        self.cam_world = np.array(position, dtype=np.float64)
        q = LQuaternionf()
        q.set_hpr((heading, pitch, 0.0))
        self._orientation = q
        self._ground = 0.0

    def place_camera(
        self, lat: float, lon: float, altitude: float, heading, pitch, body=None
    ) -> None:
        """Put the camera over (lat, lon) of a body (the first by default),
        heading and pitch in the local geographic frame (degrees; heading
        counter-clockwise from north, as Panda's H), no roll."""
        body = body or self.home
        # (a body without terrain too, the star: over it, the world's axes)
        frame = TangentFrame.at(lat, lon)
        self.cam_world = body.position + frame.up * (body.radius + altitude)
        local = LQuaternionf()
        local.set_hpr((heading, pitch, 0.0))
        self._orientation = local * tools.quat_from_axes(
            frame.east, frame.north, frame.up
        )
        self.body = body
        self.planet = self._nearest_planet()
        self._ground = 0.0

    # ── per frame ──────────────────────────────────────────────────────────

    def _update(self, task) -> int:
        dt = min(self._clock.get_dt(), 0.1)
        self.planet = self._nearest_planet()
        if self.bodies:
            self.body = self.world.world.nearest(self.cam_world)
        self._fly(dt)
        self._swing_sun(dt)
        self.camera.set_pos(0.0, 0.0, 0.0)
        self.camera.set_quat(self.render, self._orientation)
        if self.bubble is not None:
            self.bubble.set_pos(*(self._bubble_world - self.cam_world))
        self.world.update(self.cam_world)  # the other line
        now = self._clock.get_frame_time()
        if now - self._hud_time >= HUD_PERIOD:
            self._hud_time = now
            self._update_hud()
        return task.cont

    def _sun_frame(self) -> tuple[TangentFrame, np.ndarray] | None:
        """The local frame at the point of the home planet under the camera,
        and the direction toward the sun from the planet's centre; None
        without a home planet."""
        home = self.home
        if home is None:
            return None
        relative = self.cam_world - home.position
        lat, lon = latlon((relative / np.linalg.norm(relative))[None, :])
        frame = TangentFrame.at(float(lat[0]), float(lon[0]))
        sun = self.world.world.star_geometry.direction_at(home.position)
        return frame, np.asarray(sun, dtype=np.float64).reshape(3)

    def sun_azimuth_elevation(self) -> tuple[float, float] | None:
        """:returns: the sun's (azimuth, elevation), degrees, as seen from the
        home planet under the camera (azimuth from north toward east)"""
        found = self._sun_frame()
        if found is None:
            return None
        frame, sun = found
        elevation = math.degrees(math.asin(float(np.clip(sun @ frame.up, -1.0, 1.0))))
        azimuth = math.degrees(
            math.atan2(float(sun @ frame.east), float(sun @ frame.north))
        )
        return azimuth % 360.0, elevation

    def _swing_sun(self, dt: float) -> None:
        """J / K, I / U held: the sun turned round the home planet (kept
        at its distance), its azimuth or elevation as seen from the point
        under the camera."""
        turn = [0.0, 0.0]
        for plus, minus, axis, rate in _SUN_KEYS:
            turn[axis] += (self._keys[plus] - self._keys[minus]) * rate * dt
        if not any(turn):
            return
        found = self._sun_frame()
        if found is None:
            return
        frame = found[0]
        azimuth, elevation = self.sun_azimuth_elevation()
        elevation = min(max(elevation + turn[1], SUN_ELEVATION[0]), SUN_ELEVATION[1])
        direction = tools.local_sun(azimuth + turn[0], elevation, frame)
        try:
            self.world.world.set_sun(direction, about=self.home.name)
        except ValueError:  # no star to move
            pass

    def _forward(self) -> np.ndarray:
        f = self._orientation.get_forward()
        return np.array([f.x, f.y, f.z])

    def _nearest_planet(self):
        """:returns: the nearest body with terrain, None without one"""
        if not any(b.terrain is not None for b in self.bodies):
            return None
        return self.world.world.nearest(self.cam_world, terrain=True)

    def _relative(self, body=None) -> np.ndarray:
        """:returns: the camera in a body's frame (the nearest's by default)"""
        return self.cam_world - (body or self.body).position

    def _up(self) -> np.ndarray:
        if self.body is None:
            return np.array([0.0, 0.0, 1.0])
        p = self._relative()
        return p / np.linalg.norm(p)

    def _fly(self, dt: float) -> None:
        for plus, minus, kind, rate in _ROTATIONS:
            sign = self._keys[plus] - self._keys[minus]
            if sign:
                self._rotate(kind, sign * rate * dt)
        body = self.body
        above = 1.0e3
        ground = 0.0
        if body is not None:  # a planet's ground; the sun's surface (none)
            relative = self._relative(body)
            if body.terrain is not None:
                ground = float(body.terrain.query.height_at(relative, generate=False))
            above = max(float(np.linalg.norm(relative)) - body.radius - ground, 0.0)
        # Speed grows with the height above the nearest ground: a descent
        # from orbit is exponential, a few seconds per factor of e.
        speed = (
            self.speed
            * max(1.0, above / 300.0)
            * (BOOST if self._keys["shift"] else 1.0)
        )
        move = np.zeros(3)
        for plus, minus, axis in _TRANSLATIONS:
            move[axis] = self._keys[plus] - self._keys[minus]
        if move.any():
            moved = self._orientation.xform(Vec3(*move))
            step = np.array(moved) * speed * dt
            self.cam_world = _short_of(self.bodies, self.cam_world, step)
        if body is not None:  # stay above the nearest ground (or the sun)
            relative = self._relative(body)
            rho = float(np.linalg.norm(relative))
            low = body.radius + ground + MIN_CLEARANCE
            if rho < low:
                self.cam_world = body.position + relative * (low / rho)
        self._ground = ground

    def _rotate(self, kind: str, degrees: float) -> None:
        """Pitch, roll and yaw about the camera's own right, forward and up
        axes (Y levels the roll against the nearest body)."""
        q = LQuaternionf()
        q.set_from_axis_angle(degrees, _LOCAL_AXES[kind])
        self._orientation = q * self._orientation  # a camera-frame turn
        self._orientation.normalize()

    # ── HUD ────────────────────────────────────────────────────────────────

    def _true_heading_pitch(self) -> tuple[float, float]:
        """:returns: the view's heading (degrees counter-clockwise from north,
        as Panda's H) and pitch in the nearest body's geographic frame"""
        f = self._forward()
        if self.body is None:
            return _heading_pitch(f)
        up = self._up()
        lat, lon = latlon(up[None, :])
        frame = TangentFrame.at(float(lat[0]), float(lon[0]))
        heading = math.degrees(math.atan2(-(f @ frame.east), f @ frame.north))
        pitch = math.degrees(math.asin(np.clip(f @ up, -1.0, 1.0)))
        return heading, pitch

    def _scale_time(self, factor: float) -> None:
        """The game clock twice or half as fast (the clouds' time-lapse)."""
        clock = self.game_clock
        clock.scale = (
            min(max(clock.scale * factor, 0.125), 4096.0) if clock.scale else 1.0
        )

    def _pause_time(self) -> None:
        if self.game_clock.is_paused:
            self.game_clock.resume()
        else:
            self.game_clock.pause()

    def _update_hud(self) -> None:
        quality = "   ".join(
            f"{SECTIONS[name].LABEL.lower()} {self._quality_name(name)}"
            for _, name in QUALITY_KEYS
        )
        depth = self.world.depth
        heading, pitch = self._true_heading_pitch()
        lines = [
            f"camera {self.cam_world[0]:,.0f} {self.cam_world[1]:,.0f} "
            f"{self.cam_world[2]:,.0f}   heading {heading:.0f}  pitch {pitch:.0f}"
            f"   speed x{self.speed / SPEED:g}"
            f"   depth near {depth.near:,.0f} m, far {depth.far / 1e3:,.0f} km"
        ]
        sun = self.sun_azimuth_elevation()
        if sun is not None:
            lines.append(
                f"sun azimuth {sun[0]:.0f}  elevation {sun[1]:.1f} from "
                f"{self.home.name} under the camera   (J / K swing it, I / U raise "
                "/ lower it)"
            )
        clock = self.game_clock
        lines.append(
            f"game time {clock.get_current_time() / 60:,.1f} min   "
            f"x{clock.scale:g}{'  paused' if clock.is_paused else ''}   "
            "([ ] slower / faster, O pause, BACKSPACE to 0: the clouds' wind)"
        )
        body = self.body
        if body is not None and body.terrain is None:  # the star, ...
            altitude = float(np.linalg.norm(self._relative())) - body.radius
            lat, lon = latlon(self._up()[None, :])
            lines.insert(
                0,
                f"{body.name}: radius {body.radius / 1e3:,.0f} km   altitude "
                f"{altitude:,.0f} m   lat {lat[0]:.4f}  lon {lon[0]:.4f}",
            )
        elif body is not None:
            relative = self._relative()
            altitude = float(np.linalg.norm(relative)) - body.radius
            lat, lon = latlon(self._up()[None, :])
            lines.insert(
                0,
                f"{body.name}: {body.look.spec.name}  seed {body.look.spec.seed}  "
                f"radius {body.radius / 1e3:,.0f} km   altitude {altitude:,.0f} m   "
                f"above ground {altitude - self._ground:,.0f} m   "
                f"lat {lat[0]:.4f}  lon {lon[0]:.4f}",
            )
        planet = self.planet
        if planet is not None:
            s = planet.terrain.stats
            lines.append(
                f"{planet.name} chunks: {s['shown']} shown "
                f"(finest level {s['finest']}), "
                f"{s['uploaded']} on GPU, {s['pending']} generating, "
                f"{s['wanted']} wanted"
            )
            others = "   ".join(
                f"{b.name} {np.linalg.norm(self._relative(b)) / 1e3:,.0f} km"
                for b in self.bodies
                if b is not body
            )
            if others:
                lines.append(others)
        lines.append(f"quality: {quality}")
        if not self.world.world.ready:
            lines.insert(0, "loading ...")
        exposure = "off"
        if self.world.world.auto_exposure_on:
            exposure = f"x{self.world.world.auto_exposure_factor:.3g}"
        lines.append(
            f"render: {depth.describe()}   auto-exposure (V) {exposure}"
            f"   corona (C) {self._corona_name()}"
            f"   chromosphere (H) {self._chromosphere_name()}"
            f"   prominences (P) {self._prominences_name()}"
        )
        self._show_hud(lines)

    def hide_hud(self) -> None:
        """No HUD from now on (shots and benchmarks)."""
        self._hud_hidden = True
        for text in self._hud:
            text.hide()

    def _show_hud(self, lines: list[str]) -> None:
        """The HUD's lines, each its own text, set only when it changed."""
        if self._hud_hidden:
            return
        while len(self._hud) < len(lines):
            self._hud.append(
                OnscreenText(
                    text="",
                    pos=(-1.32, 0.92 - HUD_LINE * len(self._hud)),
                    scale=0.04,
                    fg=(1, 1, 1, 0.9),
                    shadow=(0, 0, 0, 0.7),
                    align=TextNode.ALeft,
                    mayChange=True,
                )
            )
        for k, text in enumerate(self._hud):
            line = lines[k] if k < len(lines) else ""
            if text.getText() != line:
                text.setText(line)

    # ── keys ───────────────────────────────────────────────────────────────

    def _bind_keys(self) -> None:
        for key in _CONTROLS:
            self.accept(key, self._set_key, [key, True])
            self.accept(f"{key}-up", self._set_key, [key, False])
        presses = [
            ("y", self._level_roll, []),
            ("page_up", self._scale_speed, [2.0]),
            ("page_down", self._scale_speed, [0.5]),
            ("home", self._jump_to_orbit, []),
            ("tab", self._jump_to_next_body, []),
            ("end", self.reset_camera, []),
            ("r", self.reset_camera, []),
            ("f", self._print_pose, []),
            ("escape", self._quit, []),
            (QUALITY_ALL_KEY, self._cycle_all_quality, []),
            (CLOUD_CANDIDATES_KEY, self._cycle_cloud_candidate, []),
        ]
        presses += [(k, self._cycle_quality, [n]) for k, n in QUALITY_KEYS]
        presses += [
            ("f9", self._cycle_render, ["scale", RENDER_SCALES]),
            ("f10", self._toggle_fsr, []),
            ("f11", self._cycle_render, ["msaa", MSAA_STEPS]),
            ("f12", self._toggle_fxaa, []),
            (",", self._sharpen, [-0.1]),
            (".", self._sharpen, [0.1]),
            ("n", self._toggle_native, []),
            ("v", self._toggle_exposure, []),
            ("c", self._cycle_corona, []),
            ("h", self._toggle_chromosphere, []),
            ("p", self._toggle_prominences, []),
            ("+", self._scale_time, [2.0]),
            ("-", self._scale_time, [0.5]),
            ("o", self._pause_time, []),
            ("backspace", self.game_clock.set_time, [0.0]),
        ]
        for key, method, args in presses:
            self.accept(key, method, extraArgs=args)
        if isinstance(self.win, GraphicsWindow):
            self.win.set_close_request_event("window-close")
            self.accept("window-close", self._quit)

    def _set_key(self, key: str, pressed: bool) -> None:
        self._keys[key] = pressed

    def _scale_speed(self, factor: float) -> None:
        self.speed = max(10.0, min(SPEED * 64, self.speed * factor))

    def _level_roll(self) -> None:
        """Keep the view direction, bring the camera's up into the plane of
        it and the local vertical (no roll)."""
        forward = self._forward()
        right = np.cross(forward, self._up())
        norm = np.linalg.norm(right)
        if norm < 1e-6:
            return  # looking straight up or down: any roll is level
        right /= norm
        self._orientation = tools.quat_from_axes(
            right, forward, np.cross(right, forward)
        )

    def _jump_over(self, body, direction: np.ndarray) -> None:
        """3 radii above a body, along *direction* from its centre, looking
        down."""
        lat, lon = latlon(direction[None, :] / np.linalg.norm(direction))
        self.place_camera(
            float(lat[0]), float(lon[0]), ORBIT_RADII * body.radius, 0.0, -89.9, body
        )

    def _jump_to_orbit(self) -> None:
        if self.body is not None:
            self._jump_over(self.body, self._relative())

    def _jump_to_next_body(self) -> None:
        """To the next body, over its side facing the camera."""
        if not self.bodies:
            return
        index = self.bodies.index(self.body) if self.body in self.bodies else -1
        target = self.bodies[(index + 1) % len(self.bodies)]
        self._jump_over(target, self.cam_world - target.position)

    def _print_pose(self) -> None:
        heading, pitch = self._true_heading_pitch()
        if self.body is None:
            p = self.cam_world
            print(
                f"--position {p[0]:.1f} {p[1]:.1f} {p[2]:.1f} "
                f"--heading {heading:.1f} --pitch {pitch:.1f}"
            )
            return
        relative = self._relative()
        lat, lon = latlon(self._up()[None, :])
        altitude = float(np.linalg.norm(relative)) - self.body.radius
        print(
            f"--body {self.body.name} --lat {lat[0]:.5f} --lon {lon[0]:.5f} "
            f"--alt {altitude:.0f} --heading {heading:.1f} --pitch {pitch:.1f}"
        )
        for planet in self.bodies:
            if planet.terrain is not None:
                print(f"{planet.name} terrain: {planet.terrain.stats}")

    def _cycle_quality(self, section: str) -> None:
        """One part (a WorldSettings section) to its next preset."""
        level = _next_level(self.settings.section_level(section))
        self._set_settings(self.settings.with_section_level(section, level))
        print(f"{SECTIONS[section].LABEL} quality: {level.value}")

    def _quality_name(self, section: str) -> str:
        """A part's preset, or the B key's candidate while the clouds are it."""
        index = getattr(self, "_cloud_candidate", None)
        if section == "clouds" and index is not None:
            if cloud_candidate(self.settings, index).clouds == self.settings.clouds:
                return CLOUD_CANDIDATES[index][0]
        return _level_name(self.settings, section)

    def _cycle_cloud_candidate(self) -> None:
        """The clouds to the next of :data:`CLOUD_CANDIDATES`."""
        index = (getattr(self, "_cloud_candidate", -1) + 1) % len(CLOUD_CANDIDATES)
        self._cloud_candidate = index
        self._set_settings(cloud_candidate(self.settings, index))
        name, _, knobs = CLOUD_CANDIDATES[index]
        changed = " ".join(f"{k}={v}" for k, v in knobs.items())
        print(f"clouds: {name} {changed}".rstrip())

    def _cycle_all_quality(self) -> None:
        level = _next_level(self.settings.level)
        self._set_settings(self.settings.with_level(level))
        print(f"quality: {level.value}")

    def _set_render(self, render: RenderSettings, keep: bool = False) -> None:
        """The view's ``render`` settings (*keep*: as N's saved ones)."""
        if not keep:
            self._native_saved = None
        self._set_settings(replace(self.settings, render=render))
        print(f"render: {self.world.depth.describe()}")

    def _cycle_render(self, name: str, steps: tuple) -> None:
        """One ``render`` knob to the step after the one it is nearest."""
        render = self.settings.render
        value = getattr(render, name)
        here = min(range(len(steps)), key=lambda i: abs(steps[i] - value))
        following = steps[(here + 1) % len(steps)]
        self._set_render(replace(render, **{name: following}))

    def _toggle_fsr(self) -> None:
        render = self.settings.render
        upscaler = BILINEAR if render.fsr else FSR1
        self._set_render(replace(render, upscaler=upscaler))

    def _toggle_fxaa(self) -> None:
        render = self.settings.render
        self._set_render(replace(render, fxaa=not render.fxaa))

    def _sharpen(self, stops: float) -> None:
        render = self.settings.render
        sharpness = round(min(2.0, max(0.0, render.sharpness + stops)), 2)
        self._set_render(replace(render, sharpness=sharpness), keep=True)

    def _toggle_exposure(self) -> None:
        world = self.world.world
        world.auto_exposure_on = not world.auto_exposure_on
        print(f"auto-exposure: {'on' if world.auto_exposure_on else 'off'}")

    def _corona_name(self) -> str:
        disc = self.world.world.star_disc
        if disc is None or disc.corona is None:
            return "off"
        return "on"

    def _cycle_corona(self) -> None:
        """The star's corona off, or back as its file has it (live)."""
        world = self.world.world
        disc = world.star_disc
        star = None if world.star is None else world.star.look.star
        if disc is None or star is None or star.corona is None:
            return
        disc.set_corona(None if disc.corona is not None else star.corona)
        print(f"corona: {self._corona_name()}")

    def _chromosphere_name(self) -> str:
        disc = self.world.world.star_disc
        if disc is None or disc.chromosphere is None:
            return "off"
        return "on"

    def _toggle_chromosphere(self) -> None:
        """The star's chromosphere off, and back to its file's (live)."""
        world = self.world.world
        disc = world.star_disc
        if disc is None or world.star is None:
            return
        own = world.star.look.star.chromosphere
        if own is None:
            return
        disc.set_chromosphere(None if disc.chromosphere is not None else own)
        print(f"chromosphere: {self._chromosphere_name()}")

    def _prominences_name(self) -> str:
        disc = self.world.world.star_disc
        return "off" if disc is None or disc.prominences is None else "on"

    def _toggle_prominences(self) -> None:
        """The star's prominences off, and back to its file's (live)."""
        world = self.world.world
        disc = world.star_disc
        if disc is None or world.star is None:
            return
        own = world.star.look.star.prominences
        if own is None:
            return
        disc.set_prominences(None if disc.prominences is not None else own)
        print(f"prominences: {self._prominences_name()}")

    def _toggle_native(self) -> None:
        """Native (scale 1, no AA, no FSR), and back to what it was."""
        saved = self._native_saved
        if saved is None:
            render = self.settings.render
            self._set_render(RenderSettings(sharpness=render.sharpness))
            self._native_saved = render
        else:
            self._set_render(replace(saved, sharpness=self.settings.render.sharpness))

    def _set_settings(self, settings: WorldSettings) -> None:
        self.settings = settings
        self.world.world.set_settings(settings)

    def destroy_world(self) -> None:
        """Remove the world and stop its workers."""
        self.world.destroy()

    def _quit(self) -> None:
        self.destroy_world()
        sys.exit()


def _heading_pitch(forward: np.ndarray) -> tuple[float, float]:
    """:returns: heading (degrees counter-clockwise from +Y) and pitch of a
    direction in the world frame, as Panda's H and P"""
    heading = math.degrees(math.atan2(-forward[0], forward[1]))
    pitch = math.degrees(
        math.asin(np.clip(forward[2] / np.linalg.norm(forward), -1, 1))
    )
    return heading, pitch


def _look_along(direction: np.ndarray) -> dict:
    heading, pitch = _heading_pitch(np.asarray(direction, dtype=np.float64))
    return {"heading": heading, "pitch": pitch}


def start_from_args(args: argparse.Namespace) -> dict | None:
    """:returns: the start the camera arguments ask for, or None"""
    if args.position is not None:
        return {
            "position": tuple(args.position),
            "heading": args.heading or 0.0,
            "pitch": args.pitch or 0.0,
        }
    if args.lat is not None or args.lon is not None or args.body is not None:
        return {
            "body": args.body,
            "lat": args.lat or 0.0,
            "lon": args.lon or 0.0,
            "alt": args.alt if args.alt is not None else 800.0,
            "heading": args.heading or 0.0,
            "pitch": args.pitch or 0.0,
        }
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fly through a world file")
    parser.add_argument("world", nargs="?", default=str(DEFAULT_WORLD))
    parser.add_argument(
        "--backend", default="process", choices=("process", "thread", "inline")
    )
    parser.add_argument("--size", default="1600 900", help='"width height"')
    parser.add_argument("--body", default=None, help="start over this body")
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--alt", type=float, default=None, help="metres above sea")
    parser.add_argument(
        "--position", type=float, nargs=3, default=None, metavar=("X", "Y", "Z")
    )
    parser.add_argument("--heading", type=float, default=None)
    parser.add_argument("--pitch", type=float, default=None)
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="quit after N frames and what is still loading",
    )
    parser.add_argument("--shot", default=None, help="save a picture at the end")
    parser.add_argument(
        "--bubble",
        type=float,
        nargs=2,
        default=None,
        metavar=("DISTANCE", "RADIUS"),
        help="a translucent bubble this far ahead, of this radius (metres)",
    )
    parser.add_argument(
        "--no-cover",
        action="store_true",
        help="the bubble not faded by the clouds in front of it",
    )
    tools.add_quality_arguments(parser)
    tools.add_clock_arguments(parser, scale=1.0)
    args = parser.parse_args()
    tools.window_config(
        "WorldBuilder: " + Path(args.world).stem, size=args.size, vsync=False
    )
    demo = WorldDemo(
        args.world,
        settings=tools.settings_from_args(args),
        backend=args.backend,
        start=start_from_args(args),
        bubble=args.bubble,
        cover=not args.no_cover,
        clock=tools.clock_from_args(args),
    )
    print(tools.describe_window(demo))
    if args.frames is None:
        demo.run()
        return
    try:
        for _ in range(args.frames):
            demo.taskMgr.step()
        # What streams in (ground, rocks, cloud tiles) gets time to arrive.
        deadline = time.time() + 180.0
        while not demo.world.world.ready and time.time() < deadline:
            demo.taskMgr.step()
            time.sleep(0.02)
        if args.shot:
            demo.win.save_screenshot(Filename.from_os_specific(args.shot))
    finally:
        demo.destroy_world()


if __name__ == "__main__":
    main()
