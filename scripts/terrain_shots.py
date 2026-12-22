"""
Render a world file from fixed poses to PNG: a visual regression check.

The shaders cannot be validated headless (see tests/test_terrain_mesh.py), so
this drives the real world (planet, moon, atmosphere, clouds, ocean, sky): for
each pose it waits until the world has finished loading (or a timeout), times
a few frames, then saves a screenshot::

    python scripts/terrain_shots.py [WORLD.yaml] [--out DIR]
        [--start LAT LON] [--pose NAME ...]
        [--at LAT LON ALT HEADING PITCH [--at-body NAME] [--sun AZ EL | --world-sun]]
        [--timeout SECONDS] [--size "1600 900"] [--offscreen]
        [--quality low|mid|high|ultra] [--<part>-quality LEVEL] [--no-clouds]
        [--workers N] [--cloud-debug BITS] [--frames N] [--ocean-debug MODE]
        [--cloud-tier near|far [--cloud-tier-body NAME]]

    WORLD            the world file (default: the demo's solar_system.yaml:
                     its first body is the home planet, the second its moon;
                     the poses are those of that world)
    --out            where the PNGs go (default ./terrain_shots)
    --start          the "ground" pose over this latitude and longitude of the
                     first body (degrees), 400 m above the ground
    --pose           the poses to shoot (default: all, in the order below)
    --at             one more pose, "at": LAT LON ALT HEADING PITCH, as the
                     demo prints its camera (F key), over --at-body (default:
                     the first body)
    --sun            the "at" pose's sun: AZIMUTH ELEVATION, degrees
    --world-sun      the "at" pose keeps the world's own sun (its star at the
                     game time, ``--cloud-time``), as demo_world.py shows it
    --timeout        seconds to wait for a pose to settle (default 90)
    --size           window or buffer size (default "1600 900")
    --offscreen      render to an offscreen buffer, not a window
    --quality        every part's preset (WorldSettings), default high
    --<part>-quality one part's preset over it: terrain, atmosphere, sky,
                     clouds, ocean, shadows, models
    --no-clouds      hide the clouds
    --workers        generation processes (the terrain's setting)
    --cloud-debug    PlanetClouds.set_debug bits (uCloudDebug, listed in
                     cloud_field.glsl: 1 no sun march, 2 no local sun
                     steps, 4 two octaves at most, 8 flat colour...;
                     default 0)
    --frames         frames timed once settled (default 60)
    --ocean-debug    Sea.set_debug_mode view (sea.glsl's uSeaDebug, on water
                     in its near look: 9 octaves resolved, 10 unresolved
                     slope spread, 12 depth, ...; default 0)
    --cloud-tier     force a body's clouds near (the march, its light volume
                     and shadow maps) or far (its decks only), whatever the
                     camera's distance (World.force_cloud_tier); default:
                     the world chooses
    --cloud-tier-body
                     the body --cloud-tier forces (default: the home planet)

No multisampling, vsync off. Once a pose has settled, N frames are timed,
each waiting for the GPU to finish (a one-pixel read back): CPU and GPU time
in series, so a difference between two runs is the difference in work.
Without the wait, an offscreen frame is not held back by the GPU at all. Each
pose prints whether it settled, the body's chunk count and finest level, the
LOD pass and the median frame time.

Poses (the lat/lon ones are those of the home planet of the shipped worlds):
ground (the start), ground_up (the same,
11 degrees up), coast (2 km up over the home point), high (20 km up),
swell / sea_surface (13 and 17 km up, inside the sea's 12-18 km fade from its
near look to its flat far one), stratosphere (200 km up), orbit (3 radii up,
looking down), corner (over a cube corner, where three faces meet), lod (the
LOD debug view from 20 km), in_clouds (inside the cloud deck, 2.7 km up),
sunset (600 m up, looking west at the sun 3 degrees up), moonrise (the moon
over the northern horizon, from the start area), moon_orbit (3 moon radii up,
looking down), moon_ground (2 km over the moon's sand), cirrus_up (from the
ground, looking 35 degrees up: the cumulus in front of the cirrus),
cirrus_between (5 km up, between the cumulus and the cirrus, looking at the
horizon), cirrus_above (15 km up, above both, looking down at the horizon: the
cirrus in front of the cumulus), cirrus_dusk (the cirrus still lit after the
cumulus has gone grey: the sun 2 degrees down), night_orbit (1.5 radii up,
looking down at the terminator: the sun 60 degrees below the nadir's horizon),
night_sea (3 m over the sea, the sun 8 degrees down: the sky's reflection must
be as dark as the sky), beach (40 m up, 300 m off the coast nearest the
home point, looking at it: the sea's foam, colour by depth and swell),
open_sea (150 m over open water, looking along it: the swell and how it
flattens with distance).

Eclipses, the sun aimed at a body from the point under the camera (plus an
offset): eclipse_ground (the moonrise view, looking at the moon, the sun
0.6 degrees off its centre: a partial eclipse), eclipse_total (the same, the
sun behind the moon's centre: the camera in the umbra's tip),
eclipse_orbit (3 radii over the point under the moon, looking down: the
moon's shadow on the planet, noon there), lunar_eclipse (the moon_orbit view,
the sun behind the planet, 0.8 degrees off: the planet's umbra edge across
the moon). Cloud shadows: clouds_noon and clouds_low (6 km up, over the
clouds, looking across the sun's azimuth: the sun 80 and 20 degrees up, the
shadows under the clouds and offset from them), clouds_grazing (mountains
under the cloud base, the sun 4 degrees up: no bands). Mountain shadows:
mountains_low (clouds_grazing's view, the sun 6 degrees up in the
south-east), mountains_orbit (1 radius up, the sun 8 degrees up),
moon_terminator (1 moon radius up over its craters, the sun 4 degrees up),
mesas_low (the ground view, the sun 8 degrees up in the west: the mesas'
shadows, near and far), mesa_above (straight down on a mesa from
6 km, the same sun). The clouds' long shadows: dusk_in_clouds and
dusk_above_clouds (2.7 km, in the deck, and 4.5 km, over it, looking north,
the sun 4 degrees up in the west). A world with a field (a ring) also has
ring_orbit: 6 radii over the body nearest the first field, looking down.
The star (SunView, skipped without one): sun_far (400 km
over the point under it, looking up at it), sun_10r, sun_3r, sun_1_2r (that
many of its radii from its centre, on a line 20 degrees off the one to the
home planet, looking at it), eclipse_corona (in the moon's shadow in space,
where it looks 5 % wider than the sun, looking at it: the corona round it),
prominence (1.6 radii out, the biggest live prominence on the limb seen across
its arc), prominence_under (under that one's arch, looking up at its top).

Every other pose has the sun at azimuth 210, elevation 35, as seen there.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from panda3d.core import Filename

sys.path.insert(0, str(Path(__file__).parent))

import tools  # noqa: E402
from demo_world import DEFAULT_WORLD, WorldDemo  # noqa: E402
from world_builder.utils.chart import (  # noqa: E402
    AzimuthalEquidistantChart,
    TangentFrame,
    latlon,
)

CORNER = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)


@dataclass(frozen=True)
class AimedSun:
    """A sun aimed at a body: the direction from the point under the camera
    (at sea level) to the body's centre, turned *offset* degrees toward that
    point's north (an eclipse's depth).

    :ivar body: the body's index in ``demo.planets``
    :ivar offset: degrees
    """

    body: int
    offset: float = 0.0


@dataclass(frozen=True)
class SunView:
    """A pose toward a sun with a position (SUN_PLAN.md part I), placed once
    the sun is (at 210, 35 from the home point): *radii* of its radii
    from its centre, on a line 20 degrees off the one to the home planet
    (``tools.sun_view_pose``: no planet in the way), looking at it (None:
    400 km over the point under it, looking up); *eclipse*: in the moon's shadow
    in space instead, behind it, looking at it, the sun behind
    it (its corona round it): where the moon looks 5 % wider than the sun.
    Skipped without a star.
    """

    radii: float | None = None
    eclipse: bool = False
    #: at its biggest live prominence instead (tools.prominence_view_pose):
    #: from *radii*, or (None) under its arch
    prominence: bool = False


#: Sun per pose: (azimuth, elevation) as seen there, an :class:`AimedSun`,
#: or a :class:`SunView` (the pose placed from the sun); default (210, 35).
SUNS = {
    "sunset": (270.0, 3.0),
    "night_orbit": (90.0, -60.0),
    "night_sea": (90.0, -8.0),
    "cirrus_dusk": (270.0, -2.0),
    "eclipse_ground": AimedSun(1, 0.6),
    "eclipse_total": AimedSun(1),
    "eclipse_orbit": AimedSun(1),
    "lunar_eclipse": AimedSun(0, 0.8),
    "clouds_noon": (210.0, 80.0),
    "clouds_low": (210.0, 20.0),
    "clouds_grazing": (240.0, 4.0),
    "mountains_low": (140.0, 6.0),
    "mountains_orbit": (210.0, 8.0),
    "moon_terminator": (90.0, 4.0),
    "mesas_low": (270.0, 8.0),
    "mesa_above": (270.0, 8.0),
    "dusk_in_clouds": (270.0, 4.0),
    "dusk_above_clouds": (270.0, 4.0),
    "sun_far": SunView(),
    "sun_10r": SunView(10.0),
    "sun_3r": SunView(3.0),
    "sun_1_2r": SunView(1.2),
    "eclipse_corona": SunView(eclipse=True),
    "prominence": SunView(radii=1.6, prominence=True),
    "prominence_under": SunView(prominence=True),
}


def _poses(demo: WorldDemo) -> dict:
    """:returns: name -> (lat, lon, altitude, heading, pitch, debug view,
    body index)"""
    start = demo.start
    home = demo.home
    ref_lat, ref_lon = demo.home_point
    lat0 = start.get("lat", ref_lat)
    lon0 = start.get("lon", ref_lon)
    ground_alt = start.get("alt", 800.0)
    corner_lat, corner_lon = (float(v[0]) for v in latlon(CORNER[None, :]))
    radius = home.radius
    poses = {
        "ground": (
            lat0,
            lon0,
            ground_alt,
            start.get("heading", 0.0),
            start.get("pitch", 0.0),
            0,
            0,
        ),
        "ground_up": (lat0, lon0, ground_alt, start.get("heading", 0.0), 11.0, 0, 0),
        "coast": (ref_lat, ref_lon, 2000.0, 0.0, -10.0, 0, 0),
        "high": (lat0, lon0, 20000.0, 0.0, -25.0, 0, 0),
        "swell": (ref_lat, ref_lon, 13000.0, 0.0, -20.0, 0, 0),
        "sea_surface": (ref_lat, ref_lon, 17000.0, 0.0, -20.0, 0, 0),
        "stratosphere": (lat0, lon0, 200e3, 0.0, -45.0, 0, 0),
        "orbit": (lat0, lon0, 3.0 * radius, 0.0, -89.9, 0, 0),
        "corner": (corner_lat, corner_lon, 3000.0, 30.0, -30.0, 0, 0),
        "lod": (lat0, lon0, 20000.0, 0.0, -25.0, 1, 0),
        # Inside the cloud deck (2.2-3.2 km above sea level).
        "in_clouds": (ref_lat, ref_lon, 2700.0, 0.0, 0.0, 0, 0),
        # The sun low in the west, looking at it (heading 90 = west).
        "sunset": (ref_lat, ref_lon, 600.0, 90.0, 2.0, 0, 0),
    }
    if len(demo.planets) > 1:
        moon = demo.planets[1]
        poses["moonrise"] = (ref_lat, ref_lon, 1500.0, 0.0, 6.0, 0, 0)
        # Over the moon's side facing the planet.
        facing = (home.position - moon.position) / np.linalg.norm(
            home.position - moon.position
        )
        lat, lon = (float(v[0]) for v in latlon(facing[None, :]))
        poses["moon_orbit"] = (lat, lon, 3.0 * moon.radius, 0.0, -89.9, 0, 1)
        poses["moon_ground"] = (lat + 1.0, lon, 2000.0, 0.0, -15.0, 0, 1)
        # Eclipses (SUNS): looking at the moon (a little above the middle
        # of the view, the horizon in it), and their shadows from orbit.
        heading, pitch = _look_at(home, ref_lat, ref_lon, 1500.0, moon.position)
        eclipse = (ref_lat, ref_lon, 1500.0, heading, pitch - 8.0, 0, 0)
        poses["eclipse_ground"] = poses["eclipse_total"] = eclipse
        under = (moon.position - home.position) / np.linalg.norm(
            moon.position - home.position
        )
        lat, lon = (float(v[0]) for v in latlon(under[None, :]))
        poses["eclipse_orbit"] = (lat, lon, 3.0 * radius, 0.0, -89.9, 0, 0)
        poses["lunar_eclipse"] = poses["moon_orbit"]
        # The moon's craters at its terminator: their rims' shadows.
        poses["moon_terminator"] = (lat, lon, 1.0 * moon.radius, 0.0, -89.9, 0, 1)
    # The cirrus (11-12.5 km) against the cumulus (2.2-3.2 km): under both,
    # between, above both, and at dusk (looking west, toward the set sun).
    poses["cirrus_up"] = (lat0, lon0, ground_alt, 0.0, 35.0, 0, 0)
    poses["cirrus_between"] = (ref_lat, ref_lon, 5000.0, 0.0, 3.0, 0, 0)
    poses["cirrus_above"] = (ref_lat, ref_lon, 15000.0, 0.0, -8.0, 0, 0)
    poses["cirrus_dusk"] = (ref_lat, ref_lon, 600.0, 90.0, 15.0, 0, 0)
    # The clouds' shadows from above them, looking across the sun's azimuth
    # (210): under the clouds at noon, offset from them by altitude / tan
    # (elevation) at a low sun.
    poses["clouds_noon"] = (ref_lat, ref_lon, 6000.0, -120.0, -35.0, 0, 0)
    poses["clouds_low"] = poses["clouds_noon"]
    # Mountains under the clouds' base at a grazing sun: their shadow must
    # not band with the ground's height.
    poses["clouds_grazing"] = (36.7391, -126.6355, 1897.0, -50.0, -7.0, 0, 0)
    # The mountains' shadows (their map): clouds_grazing's peaks with the
    # sun low in the south-east, and from orbit, long shadows across the land
    # under an 8 degree sun.
    poses["mountains_low"] = poses["clouds_grazing"]
    poses["mountains_orbit"] = (lat0, lon0, 1.0 * radius, 0.0, -89.9, 0, 0)
    # The start view's mesas (750 m) in a low western sun: their shadows
    # nearer than the global map's reach are the local map's.
    poses["mesas_low"] = poses["ground"]
    # And straight down on a mesa (its stamp), 6 km up.
    poses["mesa_above"] = (39.0879, -125.2894, 6000.0, 0.0, -89.9, 0, 0)
    # Dusk in and over the cloud deck, the sun low in the west across the
    # view: the clouds' long shadows on each other.
    poses["dusk_in_clouds"] = (ref_lat, ref_lon, 2700.0, 0.0, 0.0, 0, 0)
    poses["dusk_above_clouds"] = (ref_lat, ref_lon, 4500.0, 0.0, -10.0, 0, 0)
    # The terminator from orbit: the sun 60 degrees below the nadir's horizon.
    poses["night_orbit"] = (lat0, lon0, 1.5 * radius, 0.0, -89.9, 0, 0)
    # At sea level by night: the sky's reflection must be as dark as the sky.
    poses["night_sea"] = (-6.272, -52.0456, 3.0, -115.0, 2.0, 0, 0)
    # The open sea by day, 150 m up, looking out over it: the swell, and
    # where it fades out with the terrain's LOD (4-7 km away).
    poses["open_sea"] = (-6.272, -52.0456, 150.0, -115.0, -4.0, 0, 0)
    beach = _beach_pose(home, (ref_lat, ref_lon))
    if beach is not None:
        poses["beach"] = beach
    # The sun with a position (SunView: placed from it, in main)
    reference = (ref_lat, ref_lon, 3000.0, 0.0, 0.0, 0, 0)
    for name in (
        "sun_far",
        "sun_10r",
        "sun_3r",
        "sun_1_2r",
        "prominence",
        "prominence_under",
    ):
        poses[name] = reference
    if len(demo.planets) > 1:
        poses["eclipse_corona"] = reference
    if demo.world.spec.fields and len(demo.planets) > 0:
        field = np.array(demo.world.spec.fields[0].position_m)
        index = min(
            range(len(demo.planets)),
            key=lambda i: np.linalg.norm(demo.planets[i].position - field),
        )
        body = demo.planets[index]
        poses["ring_orbit"] = (35.0, lon0, 6.0 * body.radius, 0.0, -89.9, 0, index)
    return poses


def _look_at(body, lat: float, lon: float, altitude: float, target) -> tuple:
    """:returns: (heading, pitch) from altitude over (lat, lon) of a body
    toward a point of the world frame (degrees, as :func:`_poses`')"""
    frame = TangentFrame.at(lat, lon)
    eye = body.position + frame.up * (body.radius + altitude)
    forward = (target - eye) / np.linalg.norm(target - eye)
    heading = math.degrees(math.atan2(-(forward @ frame.east), forward @ frame.north))
    return heading, math.degrees(math.asin(float(forward @ frame.up)))


def _aim_sun(demo: WorldDemo, sun: AimedSun) -> None:
    """Point the sun as *sun* says, from the point under the camera (once it
    is placed)."""
    relative = demo.cam_world - demo.planet.position
    up = relative / np.linalg.norm(relative)
    ground = demo.planet.position + up * demo.planet.radius
    toward = demo.planets[sun.body].position - ground
    toward /= np.linalg.norm(toward)
    lat, lon = latlon(up[None, :])
    side = TangentFrame.at(float(lat[0]), float(lon[0])).north
    side = side - toward * float(side @ toward)
    side /= np.linalg.norm(side)
    angle = math.radians(sun.offset)
    demo.world.world.set_sun(math.cos(angle) * toward + math.sin(angle) * side)


def _sun_view(demo: WorldDemo, view: SunView) -> tuple | None:
    """:returns: a :class:`SunView`'s pose (as :func:`_poses`'), the sun
    placed; None without a star"""
    geometry = demo.world.world.star_geometry
    if demo.world.world.star is None:
        return None
    centre = geometry.position
    if view.eclipse:
        moon = demo.planets[1]
        demo.world.world.set_sun(  # the moon between the home planet and it
            moon.position - demo.home.position, about=demo.home.name
        )
        geometry = demo.world.world.star_geometry
        centre = demo.world.world.star_geometry.position
        away = (moon.position - centre) / np.linalg.norm(moon.position - centre)
        lat, lon = (float(v[0]) for v in latlon(away[None, :]))
        # Where the moon looks 5 % wider than the sun: a total eclipse, its
        # corona all round.
        alpha = float(geometry.angular_radius_at(moon.position))
        distance = moon.radius / math.sin(min(1.05 * alpha, 1.5))
        return (lat, lon, distance - moon.radius, 0.0, -89.9, 0, 1)
    if view.prominence:
        pose = tools.prominence_view_pose(demo, view.radii)
        return None if pose is None else (*pose, 0, 0)
    if view.radii is None:  # 400 km over the point under it, looking up
        home = demo.home
        toward = (centre - home.position) / np.linalg.norm(centre - home.position)
        lat, lon = (float(v[0]) for v in latlon(toward[None, :]))
        return (lat, lon, 400e3, 0.0, 89.9, 0, 0)
    return (*tools.sun_view_pose(demo, view.radii), 0, 0)


def _beach_pose(home, point: tuple[float, float]) -> tuple | None:
    """The ocean's shoreline up close: 40 m up, 300 m off the coast nearest
    *point* (lat, lon), looking at it (its foam, colour by depth and swell).

    :returns: a pose (see :func:`_poses`), or None without a coast in 10 km
    """
    chart = AzimuthalEquidistantChart(*point, home.radius)
    angles = np.radians(np.arange(0.0, 360.0, 10.0))
    reach = np.arange(0.0, 10000.0, 20.0)
    x = np.outer(np.sin(angles), reach)  # east
    y = np.outer(np.cos(angles), reach)  # north
    heights = home.terrain.planet.sample_dirs(chart.to_dirs(x, y), apply_stamps=True)[
        0
    ].reshape(x.shape)
    best = None
    for ray, h in enumerate(heights):
        # The steps from sea onto land along this ray, with 300 m of sea
        # before them.
        for step in np.nonzero((h[:-1] < 0.0) & (h[1:] >= 0.0))[0]:
            if step >= 15 and np.all(h[step - 15 : step + 1] < 0.0):
                if best is None or step < best[1]:
                    best = (ray, int(step))
                break
    if best is None:
        return None
    ray, step = best
    back = step - 15  # 300 m out to sea
    dirs = chart.to_dirs(x[ray, back], y[ray, back])
    lat, lon = (float(v[0]) for v in latlon(dirs))
    # Heading toward the shore, counter-clockwise from north.
    heading = -math.degrees(angles[ray])
    return (lat, lon, 40.0, heading, -8.0, 0, 0)


def force_cloud_tier(demo, tier: str | None, body: str | None) -> None:
    """--cloud-tier: force *body*'s clouds (its name; None: the home
    planet's) "near" or "far" (``World.force_cloud_tier``); None: nothing."""
    if tier is None:
        return
    world = demo.world.world
    target = demo.home
    if body is not None:
        target = next(b for b in demo.planets if b.name == body)
    world.force_cloud_tier(world.bodies.index(target), tier == "near")


def _set_debug_view(demo: WorldDemo, view: int) -> None:
    """0 shaded, 1 LOD, ... (Terrain.set_debug_mode), all bodies."""
    for body in demo.planets:
        body.terrain.set_debug_mode(view)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("world", nargs="?", default=str(DEFAULT_WORLD))
    parser.add_argument(
        "--out", type=Path, default=Path("terrain_shots"), help="PNG directory"
    )
    parser.add_argument(
        "--start",
        type=float,
        nargs=2,
        default=None,
        metavar=("LAT", "LON"),
        help="the ground pose over this place of the first body, degrees",
    )
    parser.add_argument("--pose", nargs="*", default=None, help="default: all")
    suns = parser.add_mutually_exclusive_group()
    suns.add_argument(
        "--sun",
        nargs=2,
        type=float,
        metavar=("AZIMUTH", "ELEVATION"),
        default=None,
        help='the sun of the "at" pose, degrees (default 210 35)',
    )
    parser.add_argument(
        "--at",
        nargs=5,
        type=float,
        metavar=("LAT", "LON", "ALT", "HEADING", "PITCH"),
        default=None,
        help='one more pose, "at", from the demo\'s printed camera line',
    )
    suns.add_argument(
        "--world-sun",
        action="store_true",
        help='the "at" pose keeps the world\'s own sun (its star at the game time)',
    )
    parser.add_argument(
        "--at-body", default=None, help='the body of the "at" pose (default: first)'
    )
    parser.add_argument(
        "--timeout", type=float, default=90.0, help="seconds to settle a pose"
    )
    parser.add_argument("--size", default="1600 900", help='"width height"')
    parser.add_argument(
        "--offscreen", action="store_true", help="an offscreen buffer, no window"
    )
    tools.add_quality_arguments(parser)
    tools.add_clock_arguments(parser)  # frozen at 0 unless asked
    parser.set_defaults(frame_cap=0)  # timings: never capped (--frame-cap N)
    parser.add_argument("--no-clouds", action="store_true", help="hide the clouds")
    parser.add_argument(
        "--cloud-debug", type=int, default=0, help="PlanetClouds.set_debug bits"
    )
    parser.add_argument(
        "--frames", type=int, default=60, help="frames timed once settled"
    )
    parser.add_argument(
        "--ocean-debug", type=int, default=0, help="Sea.set_debug_mode view"
    )
    parser.add_argument(
        "--cloud-tier",
        choices=("near", "far"),
        default=None,
        help="force a body's clouds near (the march) or far (the decks)",
    )
    parser.add_argument(
        "--cloud-tier-body",
        default=None,
        help="the body --cloud-tier forces (default: the home planet)",
    )
    args = parser.parse_args()
    tools.window_config("Terrain shots", args.size, args.offscreen, vsync=False)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = tools.settings_from_args(args)
    demo = WorldDemo(args.world, settings=settings, clock=tools.clock_from_args(args))
    if args.start is not None:
        lat, lon = args.start
        spec = demo.home.look.spec
        demo.start = {
            "body": demo.home.name,
            "lat": lat,
            "lon": lon,
            "alt": tools.ground_height(spec, lat, lon) + tools.START_CLEARANCE,
            "heading": demo.start.get("heading", 0.0),
            "pitch": demo.start.get("pitch", 0.0),
        }
    demo.setFrameRateMeter(False)
    demo.hide_hud()
    for body in demo.planets:
        if body.clouds is not None:
            body.clouds.set_debug(args.cloud_debug)
            if args.no_clouds:
                body.clouds.set_visible(False)
        if body.ocean is not None:
            body.ocean.set_debug_mode(args.ocean_debug)
    force_cloud_tier(demo, args.cloud_tier, args.cloud_tier_body)
    print(tools.describe_window(demo), f"settings {settings.to_dict()}")
    win = demo.win
    probe = win.make_display_region(0, 1 / win.get_x_size(), 0, 1 / win.get_y_size())
    poses = _poses(demo)
    if args.at is not None:
        at_body = 0
        if args.at_body is not None:
            names = [b.name for b in demo.planets]
            at_body = names.index(args.at_body)
        poses["at"] = (*args.at, 0, at_body)
    for name in args.pose or list(poses):
        lat, lon, alt, heading, pitch, view, body = poses[name]
        _set_debug_view(demo, view)
        demo.place_camera(lat, lon, alt, heading, pitch, demo.planets[body])
        sun = SUNS.get(name, (210.0, 35.0))
        if name == "at" and args.sun is not None:
            sun = tuple(args.sun)
        if name == "at" and args.world_sun:
            pass  # the world's own sun, as the demo shows it
        elif isinstance(sun, SunView):
            tools.set_local_sun(demo, 210.0, 35.0)
            pose = _sun_view(demo, sun)
            if pose is None:
                print(f"{name:<13} skipped: the world has no star")
                continue
            lat, lon, alt, heading, pitch, view, body = pose
            demo.place_camera(lat, lon, alt, heading, pitch, demo.planets[body])
        elif isinstance(sun, AimedSun):
            _aim_sun(demo, sun)
        else:
            tools.set_local_sun(demo, *sun)
        settled = tools.settle(demo, args.timeout)
        for _ in range(3):  # let the last uploads reach the screen
            demo.taskMgr.step()
        times = []
        for _ in range(args.frames):  # the settled view's frame time
            began = time.perf_counter()
            demo.taskMgr.step()
            probe.get_screenshot()  # waits for the GPU
            times.append(time.perf_counter() - began)
        median = float(np.median(times)) * 1e3
        path = args.out / f"{name}.png"
        demo.win.save_screenshot(Filename.from_os_specific(str(path)))
        s = demo.planets[body].terrain.stats
        bake = demo.planets[body].shadow_map.bake_seconds
        print(
            f"{name:<13} {'settled' if settled else 'TIMEOUT'}  {s['shown']} chunks, "
            f"finest {s['finest']}, LOD {s['select_ms']:.1f} ms, "
            f"shadow map {bake:.1f} s, "
            f"{median:.2f} ms ({1e3 / median:.0f} fps) -> {path}"
        )
    demo.destroy_world()


if __name__ == "__main__":
    main()
