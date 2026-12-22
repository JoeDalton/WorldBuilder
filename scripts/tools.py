"""
What the scripts share: the window's settings, the quality arguments, a few
camera maths. Nothing here draws a world: that is
``world_builder.load_world`` (see ``scripts/demo_world.py``).
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import math
import sys
import time
from pathlib import Path

import numpy as np
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    GraphicsWindow,
    LMatrix3f,
    LQuaternionf,
    Vec3,
    loadPrcFileData,
)

from world_builder.climate import GENERA_CAPS
from world_builder.clock import RealTimeClock
from world_builder.post import FSR1
from world_builder.quality import QualityLevel
from world_builder.settings import SECTIONS, WorldSettings
from world_builder.terrain.planet import Planet
from world_builder.utils.chart import TangentFrame, dirs_from_latlon, latlon

#: The world the scripts fly by default.
WORLDS_PATH = Path(__file__).resolve().parents[1] / "src/world_builder/worlds"
DEFAULT_WORLD = WORLDS_PATH / "solar_system.yaml"
#: Height of a start above the ground there, metres.
START_CLEARANCE = 400.0
#: Shortest wavelength of the coarse ground a start also clears, metres:
#: about what the first chunks drawn there resolve.
START_COARSE_M = 20e3


def window_config(
    title: str, size: str = "1600 900", offscreen: bool = False, vsync: bool = True
) -> None:
    """Load the window's PRC settings (before ShowBase opens it).

    No multisampling: the driver's choice of sample count is not ours to
    make (Panda picks the config with the most samples, x16 on a GTX 1070,
    whatever count is asked for), and it was most of the clouds' cost.

    Clip control (``gl-depth-zero-to-one``) but on macOS: the world's
    reversed camera keeps a float depth buffer's precision with it.

    No transform cache: the world moves around the camera, so every drawn
    node's net transform is new every frame and Panda's cache of composed
    transforms only filled up for its garbage collection to empty (1 ms a
    frame in low flight). A game drawing WorldBuilder's world wants the same.

    :param title: the window's title
    :param size: "width height"
    :param offscreen: an offscreen buffer (no display refresh cap or
        throttling: timings are the GPU's)
    :param vsync: False turns the display's sync off (the demo and the
        scripts all do)
    """
    lines = [
        f"window-title {title}",
        f"win-size {size}",
        "audio-library-name null",
        "framebuffer-multisample 0",
        "multisamples 0",
        "depth-bits 24",
        "transform-cache false",
    ]
    # The reversed camera's 0-1 depth (clip control): read when the GL
    # context is made; macOS's OpenGL has none (depth.DEPTH_REVERSED_11).
    if sys.platform != "darwin":
        lines.append("gl-depth-zero-to-one #t")
    if not vsync:
        lines.append("sync-video false")
    if offscreen:
        lines.append("window-type offscreen")
    loadPrcFileData("", "\n".join(lines))


def describe_window(demo: ShowBase) -> str:
    """:returns: the window's kind and size, and its samples per pixel if
    more than one"""
    win = demo.win
    kind = "window" if isinstance(win, GraphicsWindow) else "offscreen"
    samples = win.get_fb_properties().get_multisamples()
    msaa = f", MSAA x{samples}" if samples > 1 else ""
    return f"{kind} {win.get_x_size()}x{win.get_y_size()}{msaa}"


def add_clock_arguments(parser: argparse.ArgumentParser, scale: float = 0.0) -> None:
    """The game clock's arguments (the clouds move with it): ``--cloud-time``
    (seconds) and ``--time-scale`` (game seconds a real second; 0 frozen:
    shots and benchmarks are taken at one time by default)."""
    parser.add_argument(
        "--cloud-time",
        type=float,
        default=0.0,
        help="the game time the clouds start at, seconds (default 0)",
    )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=scale,
        help=f"game seconds a real second, 0 frozen (default {scale:g})",
    )


def clock_from_args(args: argparse.Namespace) -> RealTimeClock:
    """:returns: the game clock :func:`add_clock_arguments`' arguments ask
    for"""
    return RealTimeClock(start=args.cloud_time, scale=args.time_scale)


def add_quality_arguments(parser: argparse.ArgumentParser) -> None:
    """The run-time arguments every script takes: ``--quality``, a
    ``--<part>-quality`` per WorldSettings section, ``--workers`` (the
    terrain's setting), ``--frame-cap`` and the view's way to the screen
    (the ``render`` section: ``--render-scale``, ``--msaa``, ``--fxaa``,
    ``--fsr``, ``--sharpness``)."""
    levels = [level.value for level in QualityLevel]
    parser.add_argument(
        "--quality", default="high", choices=levels, help="every part's preset"
    )
    for section in SECTIONS:
        parser.add_argument(
            f"--{section}-quality",
            default=None,
            choices=levels,
            help=f"the {section}'s preset, over --quality",
        )
    parser.add_argument(
        "--workers", type=int, default=None, help="generation processes"
    )
    parser.add_argument(
        "--genera",
        default=None,
        choices=sorted(GENERA_CAPS),
        help="the clouds' genera cap, over the preset's (CloudSettings.genera)",
    )
    parser.add_argument(
        "--frame-cap",
        type=int,
        default=None,
        help="the most frames a second, 0 none (default: the settings', none)",
    )
    parser.add_argument(
        "--render-scale",
        type=float,
        default=None,
        help="the view's resolution over the window's, 0.5-1 (default 1)",
    )
    parser.add_argument(
        "--msaa", type=int, default=None, choices=(0, 2, 4, 8, 16), help="samples"
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KNOB=VALUE",
        help="one knob over the presets, e.g. clouds.march_steps=48 or "
        "clouds.march_block=(2,2) (a Python literal); repeatable",
    )
    parser.add_argument("--fxaa", action="store_true", help="FXAA over the view")
    parser.add_argument(
        "--fsr", action="store_true", help="upscale with FSR 1 (else bilinear)"
    )
    parser.add_argument(
        "--sharpness",
        type=float,
        default=None,
        help="FSR 1's sharpening in stops: 0 the most (default 0.1)",
    )


def settings_from_args(args: argparse.Namespace) -> WorldSettings:
    """:returns: the WorldSettings :func:`add_quality_arguments`' arguments
    ask for"""
    settings = WorldSettings.preset(args.quality)
    for section in SECTIONS:
        level = getattr(args, f"{section}_quality")
        if level is not None:
            settings = settings.with_section_level(section, level)
    if args.workers is not None:
        settings = settings.with_value("terrain", "workers", args.workers)
    if getattr(args, "genera", None) is not None:
        settings = settings.with_value("clouds", "genera", args.genera)
    if args.frame_cap is not None:
        settings = settings.with_value("display", "frame_cap", args.frame_cap)
    render = {
        "scale": args.render_scale,
        "msaa": args.msaa,
        "fxaa": True if args.fxaa else None,
        "upscaler": FSR1 if args.fsr else None,
        "sharpness": args.sharpness,
    }
    for name, value in render.items():
        if value is not None:
            settings = settings.with_value("render", name, value)
    for item in getattr(args, "set", None) or []:
        settings = _set_knob(settings, item)
    return settings


def _set_knob(settings: WorldSettings, item: str) -> WorldSettings:
    """:returns: *settings* with ``--set``'s ``SECTION.KNOB=VALUE`` applied
    (VALUE a Python literal, a choice's label, else the text). Exits on an
    unknown knob or a value the settings would not take (a typo must not
    measure the preset as if it were the change); a number out of the
    knob's range is clamped, with a warning."""
    key, sep, text = item.partition("=")
    section, dot, name = key.partition(".")
    current = getattr(settings, section, None) if section in SECTIONS else None
    fields = {f.name: f for f in dataclasses.fields(current)} if current else {}
    if not (sep and dot) or name not in fields:
        sys.exit(f"--set {item!r}: not a SECTION.KNOB=VALUE of the settings")
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        value = text
    knob = fields[name].metadata.get("knob")
    choices = getattr(knob, "choices", None) or {}
    wanted = choices.get(value, value) if isinstance(value, str) else value
    changed = settings.with_value(section, name, value)
    got = getattr(getattr(changed, section), name)
    if got != wanted:
        numeric = isinstance(wanted, (int, float)) and not isinstance(wanted, bool)
        if not (numeric and getattr(knob, "range", None)):
            sys.exit(f"--set {item!r}: the settings would keep {got!r}")
        print(f"--set {item!r}: clamped to {got!r}", file=sys.stderr)
    return changed


def quat_from_axes(x, y, z) -> LQuaternionf:
    """:returns: the rotation taking +X, +Y, +Z to the given unit vectors"""
    q = LQuaternionf()
    q.set_from_matrix(LMatrix3f(Vec3(*x), Vec3(*y), Vec3(*z)))
    return q


def ground_height(spec, lat: float, lon: float) -> float:
    """:returns: the height above sea level (never below 0) of the ground at
    (lat, lon), degrees, over the full detail and over the coarse ground
    first drawn there (a start above it is not lifted while the detail
    loads)"""
    planet = Planet(spec)
    dirs = dirs_from_latlon(lat, lon)
    fine, _, _ = planet.sample_dirs(dirs, None, apply_stamps=True)
    coarse, _, _ = planet.sample_dirs(dirs, START_COARSE_M, apply_stamps=True)
    return max(float(fine[0]), float(coarse[0]), 0.0)


def local_sun(azimuth: float, elevation: float, frame: TangentFrame) -> np.ndarray:
    """:returns: the world-frame direction of a sun at an azimuth (degrees,
    0 = north, increasing toward east) and elevation, in a local frame"""
    az, el = math.radians(azimuth), math.radians(elevation)
    return (
        math.cos(el) * math.sin(az) * frame.east
        + math.cos(el) * math.cos(az) * frame.north
        + math.sin(el) * frame.up
    )


def set_local_sun(demo, azimuth: float, elevation: float) -> None:
    """Put the world's sun at an azimuth/elevation (degrees; 0 = north, toward
    east) as seen from the point under the camera.

    :param demo: a ``demo_world.WorldDemo``
    """
    lat, lon = latlon(demo._up()[None, :])
    frame = TangentFrame.at(float(lat[0]), float(lon[0]))
    demo.world.world.set_sun(local_sun(azimuth, elevation, frame))


#: A sun pose's line off the one from the home planet to the sun, degrees
#: (so no planet stands between the camera and the sun)
SUN_VIEW_OFF_LINE = 20.0


def sun_view_pose(demo, radii: float) -> tuple:
    """A pose *radii* of the star's radii from its centre, looking at
    it: on a line from it 20 degrees off the one to the home planet (round
    the world's z, or x when that line is along z), as (lat, lon, altitude,
    heading, pitch) over the home planet (``demo.place_camera``).

    :param demo: a ``demo_world.WorldDemo``, its sun with a position
    """
    sun = demo.world.world.star_geometry
    centre = sun.position
    home = demo.home
    out = (home.position - centre) / np.linalg.norm(home.position - centre)
    axis = np.array([0.0, 0.0, 1.0]) if abs(out[2]) < 0.9 else np.array([1, 0, 0.0])
    side = np.cross(axis, out)
    side /= np.linalg.norm(side)
    angle = math.radians(SUN_VIEW_OFF_LINE)
    line = math.cos(angle) * out + math.sin(angle) * side
    eye = centre + line * radii * sun.radius
    return pose_looking_at(demo, eye, centre)


def pose_looking_at(demo, eye: np.ndarray, target: np.ndarray) -> tuple:
    """:returns: the pose at *eye* (world, metres) looking at *target*, as
    (lat, lon, altitude, heading, pitch) over the home planet
    (``demo.place_camera``)"""
    home = demo.home
    up = (eye - home.position) / np.linalg.norm(eye - home.position)
    lat, lon = (float(v[0]) for v in latlon(up[None, :]))
    altitude = float(np.linalg.norm(eye - home.position)) - home.radius
    frame = TangentFrame.at(lat, lon)
    forward = (target - eye) / np.linalg.norm(target - eye)
    heading = math.degrees(math.atan2(-(forward @ frame.east), forward @ frame.north))
    pitch = math.degrees(math.asin(float(np.clip(forward @ frame.up, -1.0, 1.0))))
    return lat, lon, altitude, heading, pitch


def look_at(body, lat: float, lon: float, altitude: float, target: np.ndarray):
    """:returns: (heading, pitch), degrees, in the tangent frame at (*lat*,
    *lon*) of *body*, for the camera *altitude* metres over it to look at
    *target* (world, metres); ``demo.place_camera``'s convention (heading
    counter-clockwise from north)

    :param body: anything with ``position`` and ``radius``
    """
    frame = TangentFrame.at(lat, lon)
    eye = body.position + frame.up * (body.radius + altitude)
    forward = (target - eye) / np.linalg.norm(target - eye)
    heading = math.degrees(math.atan2(-(forward @ frame.east), forward @ frame.north))
    pitch = math.degrees(math.asin(float(np.clip(forward @ frame.up, -1.0, 1.0))))
    return heading, pitch


def prominence_view_pose(demo, radii: float | None) -> tuple | None:
    """A pose at the star's biggest live prominence (its envelope times its
    height; not erupting): from *radii* of its radii from the centre, the
    prominence just over the limb seen across its arc (along its plane's
    normal, tipped toward its side); or (None) under its arch, a third of
    its height up, looking up at its top.

    :returns: (lat, lon, altitude, heading, pitch) over the home planet, or
        None without prominences
    """
    world = demo.world.world
    disc = world.star_disc
    if disc is None or disc.prominences is None or disc.prominences.alive_count == 0:
        return None
    from world_builder.sky.prominences import instances

    insts = instances(disc.prominences, disc.time)
    # not an eruption: by then a faint swell far over the surface
    best = max(insts, key=lambda i: i.envelope * i.height * (not i.erupting))
    sun = world.star_geometry
    to_world = disc.frame_at(disc.time).T  # the star's frame -> world
    apex = sun.position + sun.radius * (
        to_world @ (best.centre + best.radius * best.up)
    )
    middle = to_world @ best.middle
    if radii is None:
        eye = sun.position + sun.radius * (1.0 + best.height / 3.0) * middle
        return pose_looking_at(demo, eye, apex)
    normal = to_world @ best.normal
    line = normal - float(normal @ middle) * middle
    line /= np.linalg.norm(line)
    # Partly over its side, so its top stands just beyond the limb (straight
    # across, from near, the line to it passes inside the star)
    line = (line + 0.4 * middle) / np.linalg.norm(line + 0.4 * middle)
    eye = sun.position + radii * sun.radius * line
    return pose_looking_at(demo, eye, apex)


def settle(demo, timeout: float) -> bool:
    """Step frames until the world is ready (``World.ready``), then until
    nothing is wanted or generating for 10 frames.

    :param demo: a ``demo_world.WorldDemo``
    :returns: whether that happened before *timeout* seconds
    """
    start = time.perf_counter()
    quiet = 0
    world = demo.world.world
    while time.perf_counter() - start < timeout:
        demo.taskMgr.step()
        if not world.ready:
            continue
        busy = (
            world.executor.pending
            or world.loading
            or any(body.terrain.stats["wanted"] for body in demo.planets)
            or not all(body.shadow_map.current for body in demo.planets)
        )
        quiet = 0 if busy else quiet + 1
        if quiet >= 10:
            return True
    return False


def uniform_cover_world(path: str | Path, coverage: float) -> str:
    """A temporary copy of a world file whose home body's low and middle
    clouds cover *coverage* of the sky everywhere: no pressure systems, no
    pins, no climate (dry air, deserts, sea, slopes) and no mesoscale
    texture (cloud_bench.py's ``uniform_weather``, on the whole world, its
    terrain and sea drawn). Delete it when done.

    :returns: the temporary file's path
    """
    import tempfile
    from dataclasses import replace

    from world_builder.world_file import parse_world, world_to_yaml

    spec = parse_world(path)
    home = spec.home_body()
    weather = home.climate.weather
    cover = replace(
        weather.clouds.cover,
        background_by_latitude=((0.0, coverage), (90.0, coverage)),
        background_bias=0.0,
        dry_air_factor=1.0,
        hot_desert_loss=0.0,
        over_sea_gain=0.0,
        windward_slope_gain=0.0,
        mesoscale_strength=0.0,
    )
    weather = replace(
        weather,
        pressure_systems=False,
        pins=(),
        clouds=replace(weather.clouds, cover=cover),
    )
    body = replace(home, climate=replace(home.climate, weather=weather))
    uniform = replace(spec, bodies=tuple(body if b is home else b for b in spec.bodies))
    out = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    out.write(world_to_yaml(uniform))
    out.close()
    return out.name
