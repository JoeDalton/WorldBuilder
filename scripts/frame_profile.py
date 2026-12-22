"""
Where a frame's time goes, per part, at fixed poses of a world file (the
reference profile; results in docs/source/frame_profile.md)::

    python scripts/frame_profile.py [WORLD.yaml] [--pose NAME ...] [--size "W H"]
        [--quality LEVEL] [--frames N] [--offscreen] [--pipelined]
        [--terrain-passes] [--at LAT LON ALT HEADING PITCH ...]
        [--scene bench-sea|bench-dry] [--parts NAME ...]
        [--uniform-coverage C] [--cloud-debug BITS ...] [--gpu-passes]

The poses are over the world file's first body (default: the home planet of
solar_system.yaml), at its home point (world_file.SHIPPED_STARTS).

At each pose (POSES below), settled, GPU-synced frames (a one-pixel
read back after each step, as terrain_shots.py times them):

* **frame** the median frame, everything shown, and its p95;
* **step** the median of ``taskMgr.step()`` alone, before the GPU sync: the
  CPU's part (cull, draw and submission, the demo's update). Close to the
  frame: CPU-bound there;
* each part's cost: the median frame with it shown less with it off:
  **terrain** (the terrain's roots, the near sea with them), **refl** (the
  sea's reflection pass), **sky**, **sun** (the sun impostor's cap),
  **clouds** (the low clouds and their
  passes), **cirrus** (the march's, its high layer), **skyview** (the sky-view table and
  its bake against the sky's march: negative where it saves), **aerial** (the
  aerial-perspective cells and their bake against the terrain's, sea's and
  models' march: the same), **godrays** (the
  clouds' and the mountains' shadows in that bake,
  ``AtmosphereSettings.god_rays``);
* **atmo** the per-pixel atmosphere's share: the frame at the preset's
  samples less at 2 (``AtmosphereSettings.steps``), scaled to all of them
  (``* steps / (steps - 2)``): a linear estimate of the whole march.

With --pipelined, every frame is timed as a game runs it: steps not held
for the GPU, the CPU's next frame overlapping the GPU's last, so **frame** is
the slower of the two (the game's frame); **step** stays GPU-synced (the
CPU's part). Read the default mode to rank GPU parts against each other (its
frame is the CPU and the GPU added); read --pipelined for what a change does
to the game's frame and which side bounds it (frame close to step: the CPU;
frame over step: the GPU). --terrain-passes adds the terrain's cost per
camera pass: **t_view** (the view's camera), **t_refl** (the sea's
reflection).
**asteroids** is the fields' per-frame update skipped (CPU only).

With --scene, a bench scene (BENCH_SCENES): the first planet simple (no
vegetation, mountains 600 m), with its reflective sea or without, at the
ground, 1.5 km and 10 km up over the start.

--parts times only the parts named (e.g. ``clouds``). --uniform-coverage C
gives the home body's low and middle clouds coverage C everywhere
(``tools.uniform_cover_world``). --cloud-debug BITS adds a column a value,
**d<BITS>**: the frame with those ``uCloudDebug`` bits less without
(negative: they save). --gpu-passes adds the GPU time of the clouds' passes
(``perf.gpu_timer``, the median frame's): **g_march**, **g_resolve**,
**g_ground**, **g_light**, **g_shadow**, and **g_m<BITS>** the march's with
each --cloud-debug value. The composite draws in the scene's pass (none of
its own).

A part's cost includes its CPU's when the frame is CPU-bound. Every number
is a median of --frames frames; two runs differ by 0.3-0.5 ms. Frames faster
than the display's refresh are held to it in a window even with vsync off
(5.53 ms at 180 Hz, every part 0): use --offscreen there (LOW).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from panda3d.core import BitMask32  # noqa: E402

import tools  # noqa: E402
from demo_world import DEFAULT_WORLD, WorldDemo  # noqa: E402
from world_builder import depth  # noqa: E402
from world_builder.world_file import WorldSpec, parse_world, world_to_yaml  # noqa: E402

#: --terrain-passes: the terrain hidden from one camera at a time (its cull
#: and draw in that pass): the view's camera (both its bits), the sea's
#: reflection.
TERRAIN_PASSES = {
    "t_view": BitMask32.bit(depth.NEAR_BIT) | BitMask32.bit(depth.FAR_BIT),
    "t_refl": depth.REFLECTION_CAMERA_MASK,
}

#: The bench scenes (--scene): the first body's planet, simple: no vegetation,
#: its mountains 600 m (not 4.8 km), with its reflective sea (bench-sea) or
#: none (bench-dry). Their poses: the ground, 1.5 km and 10 km up at the
#: start, the default clouds in view.
BENCH_SCENES = {"bench-sea": True, "bench-dry": False}
BENCH_POSES = ("ground", "bench_1500", "bench_10000")

#: The poses profiled by default.
POSES = (
    "ground",
    "coast",
    "ground_up",
    "in_clouds",
    "clouds_low",
    "sunset",
    "high",
    "orbit",
)
#: The clouds' mid-range poses (100 km to a radius away in view; Phase 1 of the
#: mid-range plan, performance.md "Mid-range clouds"), and two controls.
MID_POSES = ("graze10", "graze20", "graze30", "limb", "radii3", "ground", "in_clouds")

#: --space: poses over several bodies of the solar system (body index into
#: ``demo.planets``: planet 0, moon 1, ice 2, volcanic 3), as (lat, lon,
#: altitude, heading, pitch, body). Heading and pitch are ``tools.look_at``'s
#: for the target below; where the target is straight up or down, the heading
#: is arbitrary (0). Other poses keep the near body as controls (``ground``,
#: ``graze20``: the default poses over the home planet).
#:
#: - moon_planet: on the moon at 2 m, at the point facing the home planet,
#:   looking at it (straight up);
#: - between: the same point 5 000 km up, looking at the planet;
#: - ice_orbit: 3 000 km over the ice body, over the point facing the planet
#:   and the volcanic planet (both behind the camera), looking down at the ice;
#: - planet_orbit: 1 200 km over the home point, looking down at the planet.
SPACE_POSES = {
    "moon_planet": (-84.09, 30.4, 2.0, 0.0, 90.0, 1),
    "between": (-84.09, 30.4, 5.0e6, 0.38, 90.0, 1),
    "ice_orbit": (1.389, 180.0, 3.0e6, 96.47, -90.0, 2),
    "planet_orbit": (20.91, 30.4, 1.2e6, 0.0, -90.0, 0),
}
SPACE_CONTROLS = ("ground", "graze20")

#: Sun per pose: (azimuth, elevation) as seen there; default (210, 35).
SUNS = {
    "sunset": (270.0, 3.0),
    "clouds_noon": (210.0, 80.0),
    "clouds_low": (210.0, 20.0),
    # On the horizon ahead (heading -120): the terminator across the view
    "dusk20": (240.0, 0.0),
}
DEFAULT_SUN = (210.0, 35.0)
#: Poses toward the star, that many of its radii from its centre
#: (``tools.sun_view_pose``, terrain_shots.py's of the same names); not
#: default: ``--pose sun_3r`` on a world with a star (near_sun.yaml)
SUN_VIEWS = {"sun_10r": 10.0, "sun_3r": 3.0, "sun_1_2r": 1.2}


def _poses(demo: WorldDemo) -> dict:
    """:returns: name -> (lat, lon, altitude, heading, pitch, body index), over
    the demo's home point"""
    lat, lon = demo.home_point
    radius = demo.home.radius
    return {
        "ground": (lat, lon, 800.0, 0.0, 0.0, 0),
        "ground_up": (lat, lon, 800.0, 0.0, 11.0, 0),
        "coast": (lat, lon, 2000.0, 0.0, -10.0, 0),
        "high": (lat, lon, 20000.0, 0.0, -25.0, 0),
        "orbit": (lat, lon, 3.0 * radius, 0.0, -89.9, 0),
        # Inside the cloud deck (2.2-3.2 km above sea level).
        "in_clouds": (lat, lon, 2700.0, 0.0, 0.0, 0),
        # The sun low in the west, looking at it (heading 90 = west).
        "sunset": (lat, lon, 600.0, 90.0, 2.0, 0),
        # The clouds from above, looking across the sun's azimuth (210).
        "clouds_noon": (lat, lon, 6000.0, -120.0, -35.0, 0),
        "clouds_low": (lat, lon, 6000.0, -120.0, -35.0, 0),
        # Grazing views 5 degrees down (the horizon 10-18 degrees down), the
        # clouds 100 km to a radius away across most of the view.
        "graze10": (lat, lon, 10000.0, -120.0, -5.0, 0),
        "graze20": (lat, lon, 20000.0, -120.0, -5.0, 0),
        # graze20 at dusk: the sun on the horizon ahead, the terminator across
        # the clouds (the light taken again along a ray, performance.md §54)
        "dusk20": (lat, lon, 20000.0, -120.0, -5.0, 0),
        "graze30": (lat, lon, 30000.0, -120.0, -5.0, 0),
        # The limb from a radius up (the horizon 60 degrees down) and from 3
        # radii (75.5 degrees down).
        "limb": (lat, lon, radius, -120.0, -60.0, 0),
        "radii3": (lat, lon, 3.0 * radius, -120.0, -70.0, 0),
    }


def _bench_world(path: str, ocean: bool) -> str:
    """:returns: a temporary world file: *path*'s with the home body simple
    (no vegetation, mountains 600 m, a sea or none)"""
    spec = parse_world(path)
    body = spec.home_body()
    planet = replace(
        body.spec,
        has_vegetation=False,
        has_ocean=ocean,
        elevation=replace(body.spec.elevation, mountain_height_m=600.0),
    )
    if not ocean:
        body = replace(body, ocean=None)
    body = replace(body, spec=planet)
    home = spec.home_body()
    simple = WorldSpec(
        bodies=tuple(body if b is home else b for b in spec.bodies),
        fields=spec.fields,
        home=spec.home,
        auto_exposure=spec.auto_exposure,
        sky=spec.sky,
        space_ambient=spec.space_ambient,
    )
    out = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    out.write(world_to_yaml(simple))
    out.close()
    return out.name


def _time(demo: WorldDemo, probe, frames: int) -> tuple[float, float, float]:
    """:returns: the median frame, its p95 and the median step alone, ms"""
    for _ in range(5):
        demo.taskMgr.step()
    whole, steps = [], []
    for _ in range(frames):
        start = time.perf_counter()
        demo.taskMgr.step()
        stepped = time.perf_counter()
        probe.get_screenshot()  # waits for the GPU
        end = time.perf_counter()
        whole.append(end - start)
        steps.append(stepped - start)
    return (
        float(np.median(whole)) * 1e3,
        float(np.percentile(whole, 95)) * 1e3,
        float(np.median(steps)) * 1e3,
    )


def _summary(seconds) -> tuple[float, float]:
    """:returns: the median and the 95th percentile of *seconds*, in ms"""
    ms = np.asarray(seconds, dtype=np.float64) * 1e3
    return float(np.median(ms)), float(np.percentile(ms, 95))


def _time_pipelined(demo: WorldDemo, probe, frames: int) -> tuple[float, float, float]:
    """The frame as a game runs it: steps not held for the GPU, so the CPU and
    the GPU overlap and the frame is the slower of the two (the driver queues
    a few frames at most).

    :returns: the median pipelined frame, its p95, and the median step
        alone GPU-synced (the CPU's part, as :func:`_time`'s), ms"""
    for _ in range(30):
        demo.taskMgr.step()
    whole = []
    for _ in range(frames):
        start = time.perf_counter()
        demo.taskMgr.step()
        whole.append(time.perf_counter() - start)
    probe.get_screenshot()  # drain the queue before the synced steps
    steps = []
    for _ in range(100):
        start = time.perf_counter()
        demo.taskMgr.step()
        steps.append(time.perf_counter() - start)
        probe.get_screenshot()
    frame, p95 = _summary(whole)
    return frame, p95, _summary(steps)[0]


#: --gpu-passes: column -> the GPU timer's pass names (prefixes) it sums
GPU_COLUMNS = {
    "g_march": ("cloud_march",),
    "g_resolve": ("cloud_march_resolve",),
    "g_ground": ("cloud_march_ground",),
    "g_light": ("cloud_light",),
    "g_shadow": ("cloud_shadow",),
}


def _gpu_passes(timer) -> dict:
    """:returns: GPU_COLUMNS' median ms over the frames *timer* holds (then
    emptied); ``cloud_march`` alone, not its resolve, ground or flash"""
    frames = timer.take()
    out = {}
    for column, prefixes in GPU_COLUMNS.items():
        totals = []
        for frame in frames:
            total = 0.0
            for name, ms in frame.passes.items():
                base = name.split(":")[0]
                if column == "g_march":
                    hit = base == "cloud_march"
                else:
                    hit = any(base.startswith(p) for p in prefixes)
                total += ms if hit else 0.0
            totals.append(total)
        if totals:
            out[column] = float(np.median(totals))
    return out


def _cell(value: float | None) -> str:
    """A table cell: ``-`` for a part not measured, ``n/a`` for no reading."""
    if value is None:
        return f"{'-':>7}"
    return f"{'n/a':>7}" if value != value else f"{value:>7.2f}"


def _vram_mb(demo, timer, probe, time_frames) -> float:
    """:returns: the video memory in use, MB, read after a few frames (nan
    when the driver gives none: not NVIDIA). The timer lets go first: its
    draw callbacks keep every region it timed alive, so passes freed since
    (a body the tiers made far) would still count."""
    if timer is None:
        return float("nan")
    timer.detach()
    time_frames(demo, probe, 4)
    timer.attach()  # a reading is taken in a timed region's draw
    timer.read_vram()
    timer.vram_kb = None
    time_frames(demo, probe, 4)
    if timer.vram_kb is None:
        return float("nan")
    total, free = timer.vram_kb
    return (total - free) / 1024.0


def _free_part(body, shadows) -> tuple:
    """(off, on) for ``free:<body>``: the body's cloud march detached, its
    light volume and cloud shadow maps freed; then each put back (the march
    on the depth camera it had, the others at the settings' sizes; a body
    the tiers made far stays freed)."""

    def off() -> None:
        body.clouds.volume.detach()
        if body.cloud_light is not None:
            body.cloud_light.set_tile(0)
        if body.cloud_maps is not None:
            body.cloud_maps.set_size(0)

    def on() -> None:
        if body.clouds._camera is not None:
            body.clouds.use_depth_camera(*body.clouds._camera)
        if getattr(body.clouds, "tier", "near") == "far":
            return  # the tiers keep a far body's freed (its decks drawn)
        if body.cloud_light is not None:
            body.cloud_light.set_tile(shadows.cloud_light_size)
        if body.cloud_maps is not None:
            body.cloud_maps.set_size(shadows.cloud_map_size)

    return off, on


def _parts(demo: WorldDemo, terrain_passes: bool = False) -> dict:
    """Each part as (off, on) callables."""
    world = demo.world.world
    terrains = [body.terrain.root for body in demo.planets]
    parts = {
        "terrain": (
            lambda: [t.hide() for t in terrains],
            lambda: [t.show() for t in terrains],
        ),
    }
    if terrain_passes:
        for name, mask in TERRAIN_PASSES.items():
            parts[name] = (
                lambda m=mask: [t.hide(m) for t in terrains],
                lambda m=mask: [t.show(m) for t in terrains],
            )
    if world.fields:
        # The fields' per-frame work (CPU only): their update skipped.
        fields = list(world.fields)
        parts["asteroids"] = (
            lambda: [setattr(f, "update", lambda *a, **k: None) for f in fields],
            lambda: [f.__dict__.pop("update", None) for f in fields],
        )
    if world.sky is not None:
        parts["sky"] = (world.sky.node.hide, world.sky.node.show)
    if getattr(world, "star_disc", None) is not None:
        # the sun impostor's cap (the sky drawn again round the sun)
        parts["sun"] = (world.star_disc.node.hide, world.star_disc.node.show)
    atmospheres = world.atmospheres
    if getattr(atmospheres, "aerial", None) is not None:
        # the aerial-perspective cells against the per-pixel march
        on = atmospheres.settings
        parts["aerial"] = (
            lambda: atmospheres.set_settings(replace(on, aerial=False)),
            lambda: atmospheres.set_settings(on),
        )
        if on.god_rays:
            # the clouds' and the mountains' shadows in the air's bake
            parts["godrays"] = (
                lambda: atmospheres.set_settings(replace(on, god_rays=False)),
                lambda: atmospheres.set_settings(on),
            )
    view = getattr(world.sky, "view", None)
    if view is not None:
        # the sky-view table against the sky's march (negative: it saves)
        parts["skyview"] = (
            lambda: view.set_active(False),
            lambda: view.set_active(True),
        )
    oceans = [body.ocean for body in demo.planets if body.ocean is not None]
    if oceans:
        parts["refl"] = (
            lambda: [o.refl_buffer.set_active(False) for o in oceans],
            lambda: [o.refl_buffer.set_active(bool(o._showing)) for o in oceans],
        )
    cloudy = [body for body in demo.planets if body.clouds is not None]
    shadows = world.settings.shadows
    for body in cloudy:
        parts[f"clouds:{body.name}"] = (
            lambda c=body.clouds: c.set_visible(False),
            lambda c=body.clouds: c.set_visible(True),
        )
        parts[f"free:{body.name}"] = _free_part(body, shadows)
    clouds = [body.clouds for body in cloudy]
    if clouds:
        parts["clouds"] = (
            lambda: [c.set_visible(False) for c in clouds],
            lambda: [c.set_visible(True) for c in clouds],
        )
        cirrus = [c for c in clouds if "cirrus" in c.volume.high_genera]
        if cirrus:
            # the march's cirrus (its high layer's channel)
            parts["cirrus"] = (
                lambda: [c.set_genus_visible("cirrus", False) for c in cirrus],
                lambda: [c.set_genus_visible("cirrus", True) for c in cirrus],
            )
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "world", nargs="?", default=str(DEFAULT_WORLD), help="the world file"
    )
    parser.add_argument("--pose", nargs="*", default=None, help="default: POSES")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--size", default="2560 1440", help='"width height"')
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument(
        "--frames", type=int, default=None, help="default 80, 400 pipelined"
    )
    parser.add_argument(
        "--pipelined",
        action="store_true",
        help="time frames as a game runs them (CPU and GPU overlapping), not "
        "GPU-synced: the frame is the slower of the two",
    )
    parser.add_argument(
        "--terrain-passes",
        action="store_true",
        help="also the terrain's cost per camera pass (t_near ... t_cldfar)",
    )
    parser.add_argument(
        "--at",
        nargs=5,
        type=float,
        action="append",
        default=[],
        metavar=("LAT", "LON", "ALT", "HEADING", "PITCH"),
        help='more poses, "at1", "at2"...: the demo\'s printed camera line',
    )
    parser.add_argument(
        "--scene",
        choices=sorted(BENCH_SCENES),
        default=None,
        help="a bench scene (BENCH_SCENES) and its poses instead of the default",
    )
    parser.add_argument(
        "--parts", nargs="*", default=None, help="only these parts (default: all)"
    )
    parser.add_argument(
        "--uniform-coverage",
        type=float,
        default=None,
        help="the home body's low and middle clouds this coverage everywhere",
    )
    parser.add_argument(
        "--cloud-debug",
        type=int,
        nargs="*",
        default=[],
        help="uCloudDebug values, each timed against none (columns d<BITS>)",
    )
    parser.add_argument(
        "--gpu-passes",
        action="store_true",
        help="the clouds' passes' GPU time (columns g_*)",
    )
    parser.add_argument(
        "--space",
        action="store_true",
        help="the poses over several bodies (SPACE_POSES) and the controls "
        "by default; parts clouds:<body> and free:<body> per cloudy body",
    )
    parser.add_argument(
        "--vram",
        action="store_true",
        help="a column vram_mb: the video memory in use (NVIDIA only: n/a)",
    )
    parser.add_argument(
        "--mid",
        action="store_true",
        help="the clouds' mid-range poses (MID_POSES) by default",
    )
    tools.add_quality_arguments(parser)
    tools.add_clock_arguments(parser)  # frozen at 0 unless asked
    parser.set_defaults(frame_cap=0)  # timings: never capped (--frame-cap N)
    args = parser.parse_args()
    tools.window_config("Frame profile", args.size, args.offscreen, vsync=False)
    settings = tools.settings_from_args(args)
    path = args.world
    temporary = []
    if args.scene:
        path = _bench_world(path, BENCH_SCENES[args.scene])
        temporary.append(path)
    if args.uniform_coverage is not None:
        path = tools.uniform_cover_world(path, args.uniform_coverage)
        temporary.append(path)
    demo = WorldDemo(path, settings=settings, clock=tools.clock_from_args(args))
    demo.setFrameRateMeter(False)
    print(tools.describe_window(demo))
    timer = None
    if args.gpu_passes or args.vram:
        from world_builder.perf.gpu_timer import GpuTimer

        timer = GpuTimer(demo.graphicsEngine)
        if not timer.available:
            print("warning: no GPU timer queries here: no g_* or vram columns")
            timer = None
    clouds = [body.clouds for body in demo.planets if body.clouds is not None]
    win = demo.win
    probe = win.make_display_region(0, 1 / win.get_x_size(), 0, 1 / win.get_y_size())
    poses = _poses(demo)
    extra = [f"at{i + 1}" for i in range(len(args.at))]
    for name, at in zip(extra, args.at):
        poses[name] = (*at, 0)
    if args.scene:
        lat, lon = poses["ground"][:2]
        for alt in (1500.0, 10000.0):
            poses[f"bench_{alt:.0f}"] = (lat, lon, alt, 0.0, 3.0, 0)
    poses.update(SPACE_POSES)
    atmo = settings.atmosphere
    time_frames = _time_pipelined if args.pipelined else _time
    frames = args.frames or (400 if args.pipelined else 80)
    columns = ["frame", "p95", "step", "terrain"]
    if args.terrain_passes:
        columns += list(TERRAIN_PASSES)
    columns += ["refl", "sky", "sun", "clouds", "cirrus", "asteroids"]
    columns += ["skyview", "aerial", "godrays", "atmo"]
    if args.parts is not None:
        columns = ["frame", "p95", "step", *args.parts]
    if args.vram:
        columns += ["vram_mb"]
    columns += [f"d{bits}" for bits in args.cloud_debug]
    columns += [f"cpu:{p}" for p in (args.parts or []) if p.startswith("free:")]
    if args.vram:
        columns += [f"mb:{p}" for p in (args.parts or []) if p.startswith("free:")]
    if timer is not None and args.gpu_passes:
        columns += list(GPU_COLUMNS) + [f"g_m{bits}" for bits in args.cloud_debug]
    print(f"{'pose':<12} " + " ".join(f"{c:>7}" for c in columns))
    default = list(
        BENCH_POSES
        if args.scene
        else (*SPACE_CONTROLS, *SPACE_POSES)
        if args.space
        else MID_POSES
        if args.mid
        else POSES
    )
    try:
        for name in (args.pose or default) + extra:
            if name in SUN_VIEWS:
                tools.set_local_sun(demo, *DEFAULT_SUN)
                pose = tools.sun_view_pose(demo, SUN_VIEWS[name])
                demo.place_camera(*pose, demo.home)
            else:
                lat, lon, alt, heading, pitch, body = poses[name]
                demo.place_camera(lat, lon, alt, heading, pitch, demo.planets[body])
                tools.set_local_sun(demo, *SUNS.get(name, DEFAULT_SUN))
            settled = tools.settle(demo, args.timeout)
            if timer is not None:
                timer.attach()  # again: the settling may have made buffers
                time_frames(demo, probe, 8)
                timer.take()
            frame, p95, step = time_frames(demo, probe, frames)
            row = {"frame": frame, "p95": p95, "step": step}
            if args.vram:
                row["vram_mb"] = _vram_mb(demo, timer, probe, time_frames)
            if timer is not None and args.gpu_passes:
                row.update(_gpu_passes(timer))
            for part, (off, on) in _parts(demo, args.terrain_passes).items():
                if args.parts is not None and part not in args.parts:
                    continue
                before = (
                    _vram_mb(demo, timer, probe, time_frames)
                    if args.vram and part.startswith("free:")
                    else None
                )
                off()
                timed = time_frames(demo, probe, frames)
                row[part] = frame - timed[0]
                row[f"cpu:{part}"] = step - timed[2]
                if args.vram and part.startswith("free:"):
                    # The timer holds every region it timed (and so the
                    # freed passes' buffers): let go before reading.
                    timer.detach()
                    used = _vram_mb(demo, timer, probe, time_frames)
                    row[f"mb:{part}"] = before - used
                    on()
                else:
                    on()
            for bits in args.cloud_debug:
                for c in clouds:
                    c.set_debug(bits)
                if timer is not None:
                    time_frames(demo, probe, 8)
                    timer.take()
                row[f"d{bits}"] = time_frames(demo, probe, frames)[0] - frame
                if timer is not None:
                    row[f"g_m{bits}"] = _gpu_passes(timer).get("g_march", float("nan"))
                for c in clouds:
                    c.set_debug(0)
            if args.parts is None and atmo.steps > 2:
                demo.world.world.atmospheres.set_settings(replace(atmo, steps=2))
                fewer = time_frames(demo, probe, frames)[0]
                demo.world.world.atmospheres.set_settings(atmo)
                row["atmo"] = (frame - fewer) * atmo.steps / (atmo.steps - 2)
            cells = " ".join(_cell(row.get(c)) for c in columns)
            print(f"{name:<12} {cells}{'' if settled else '  (not settled)'}")
            sys.stdout.flush()
    finally:
        if timer is not None:
            timer.detach()
        demo.destroy_world()
        for name in temporary:
            Path(name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
