"""
Pictures of the sweep's flight environments, taken the same way every run, to
check that a change meant to change nothing draws the same pixels::

    python scripts/scene_shots.py --out BEFORE            # MID, still + flight
    python scripts/scene_shots.py --out AFTER --levels low,mid,ultra --still
    python scripts/compare_shots.py BEFORE AFTER --diff DIFF

Each preset is drawn by its own process (``solar_system.yaml``, offscreen,
1920x1080). Panda's clock steps 1/60 s a frame whatever the frame took, and
the game clock is held at ``--time``.

- still (``<level>_<env>.png``): the camera at the flight's start; once the
  world is ready and has settled (nothing loading or generating for 10
  frames, the asteroid fields full: ``perf_sweep``'s rule), ``--frames`` more
  frames, then the picture;
- flight (``<level>_<env>_fNNN.png``): from there, the flight flown a frame
  at a time, 1/60 s of its path and of game time a frame, a picture at each
  of ``--flight-frames``. Before each frame the world's workers are waited
  for, so what streams in arrives on the same frame every run.

The pictures are the window's (post-processed, upscaled).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

WORLD = "solar_system.yaml"
SIZE = (1920, 1080)
#: Frames drawn after settling, before a still picture (the clouds' history
#: and the auto-exposure converge in fewer)
FRAMES = 64
#: Frames of a flight with a picture
FLIGHT_FRAMES = (30, 120, 240)
READY_TIMEOUT_S = 240.0
SETTLE_TIMEOUT_S = 90.0
FRAME_S = 1.0 / 60.0


def _busy(world) -> bool:
    filling = any(
        not getattr(getattr(field, "population", None), "grown", True)
        or getattr(getattr(field, "population", None), "shrinking", False)
        for field in world.fields
    )
    return bool(world.executor.pending or world.loading or filling)


def _step(demo) -> None:
    demo.taskMgr.step()


def _settle(demo, timeout: float) -> bool:
    """Step until the world is ready and nothing has loaded for 10 frames."""
    world = demo.world.world
    start = time.perf_counter()
    quiet = 0
    while time.perf_counter() - start < timeout:
        _step(demo)
        busy = not world.ready or _busy(world)
        quiet = 0 if busy else quiet + 1
        if quiet >= 10:
            return True
        if busy:
            time.sleep(0.002)  # the workers' results come back on a thread
    return False


def _restart_clouds(world) -> None:
    """The clouds' history dropped and their frame count back to 0: the
    march's jitter (indexed by that count) and what its history accumulated
    no longer depend on how many frames loading took."""
    for body in world.bodies:
        volume = getattr(getattr(body, "clouds", None), "volume", None)
        if volume is None:
            continue
        volume._frame[0] = 0
        for layer in volume._layers:
            layer._previous = None


def _await_workers(world, timeout: float = 30.0) -> None:
    """Wait until every task given to the world's workers has finished
    (their results are taken on the next frame)."""
    start = time.perf_counter()
    channels = world.executor._channels.values()
    while time.perf_counter() - start < timeout:
        if all(f.done() for c in channels for f in list(c.pending.values())):
            return
        time.sleep(0.001)


def _shot(demo, path: Path) -> None:
    from panda3d.core import Filename

    path.parent.mkdir(parents=True, exist_ok=True)
    demo.win.save_screenshot(Filename.from_os_specific(str(path)))


def run_level(args, level: str) -> None:
    from panda3d.core import ClockObject
    from perf_flights import ENVIRONMENTS
    from perf_flights import Path as FlightPath

    import tools
    from demo_world import WorldDemo
    from world_builder.clock import RealTimeClock
    from world_builder.settings import WorldSettings
    from world_builder.world_file import WORLDS_PATH

    out = Path(args.out)
    settings = WorldSettings.preset(level).with_value("display", "frame_cap", 0)
    tools.window_config(
        "scene shots", size=f"{SIZE[0]} {SIZE[1]}", offscreen=True, vsync=False
    )
    clock = RealTimeClock(start=args.time, scale=0.0)
    demo = WorldDemo(WORLDS_PATH / WORLD, settings=settings, clock=clock)
    frame_clock = ClockObject.get_global_clock()
    frame_clock.set_mode(ClockObject.M_non_real_time)
    frame_clock.set_frame_rate(1.0 / FRAME_S)
    demo.setFrameRateMeter(False)
    demo.hide_hud()
    demo._fly = lambda dt: None  # the paths place the camera
    world = demo.world.world
    envs = args.envs.split(",") if args.envs else list(ENVIRONMENTS)
    try:
        for name in envs:
            env = ENVIRONMENTS[name]
            path = FlightPath(demo, env)
            world.set_sun(path.sun(), about=env.body)
            clock.scale = 0.0
            clock.set_time(args.time)
            path.place(0.0)
            settled = _settle(demo, READY_TIMEOUT_S + SETTLE_TIMEOUT_S)
            _restart_clouds(world)
            for _ in range(args.frames):
                _step(demo)
            if args.still:
                _shot(demo, out / f"{level}_{name}.png")
            print(
                f"  {level} {name}: still{'' if settled else ' (not settled)'}",
                flush=True,
            )
            if not args.flight:
                continue
            marks = sorted(args.flight_frames)
            clock.set_time(args.time)
            clock.scale = 1.0
            for frame in range(1, marks[-1] + 1):
                path.place(frame * FRAME_S)
                _await_workers(world)
                _step(demo)
                if frame in marks:
                    _shot(demo, out / f"{level}_{name}_f{frame:03d}.png")
            print(f"  {level} {name}: flight", flush=True)
    finally:
        demo.destroy_world()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True, help="the pictures' folder")
    parser.add_argument("--levels", default="mid", help="comma-separated presets")
    parser.add_argument("--envs", default=None, help="comma-separated environments")
    parser.add_argument("--still", action="store_true", help="still pictures only")
    parser.add_argument(
        "--flight-only", action="store_true", help="flight pictures only"
    )
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument(
        "--flight-frames",
        default=",".join(str(f) for f in FLIGHT_FRAMES),
        help="comma-separated flight frames with a picture",
    )
    parser.add_argument("--time", type=float, default=0.0, help="game time, s")
    parser.add_argument("--session", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.flight_frames = [int(f) for f in args.flight_frames.split(",")]
    if args.session is not None:
        flags = json.loads(args.session)
        args.still, args.flight = flags["still"], flags["flight"]
        run_level(args, flags["level"])
        return
    still = not args.flight_only
    flight = not args.still
    failed = 0
    for level in args.levels.split(","):
        print(f"{level}:", flush=True)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--out",
            args.out,
            "--frames",
            str(args.frames),
            "--flight-frames",
            ",".join(str(f) for f in args.flight_frames),
            "--time",
            str(args.time),
            "--session",
            json.dumps({"level": level, "still": still, "flight": flight}),
        ]
        if args.envs:
            command += ["--envs", args.envs]
        env = dict(os.environ)
        env["__GL_YIELD"] = "USLEEP"
        failed += subprocess.run(command, env=env).returncode != 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
