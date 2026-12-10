"""
What Panda's own frame costs, collector by collector (PStats), flying one of
the sweep's flight environments: where "panda render" (cull and draw) goes::

    python scripts/pstats_frames.py                     # low_veg, MID
    python scripts/pstats_frames.py --env skim --level low --depth 5

The world is drawn as ``scene_shots.py`` draws it (offscreen, 1920x1080,
Panda's clock stepping 1/60 s a frame, the game clock held); once it has
settled, the flight is flown ``--frames`` frames while Panda's ``text-stats``
server records every frame. Printed: each collector's mean milliseconds a
frame over those frames, per thread, down to ``--depth`` levels (``Draw``,
``Draw/Set State``, ...), and the mean counts (``Nodes``, ``State changes``,
...).
"""

from __future__ import annotations

import argparse
import collections
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

PORT = 5186
_HEADER = re.compile(r"^Thread (\S+) frame (\d+)")
_LINE = re.compile(r"^( *)(.+?) = ([\d.e+-]+) ?(ms)?\s*$")


def aggregate(path: Path, first: int, depth: int) -> tuple[int, dict, dict]:
    """:returns: the Main thread's frames from *first* on, and the sums of
    each (thread, collector path)'s milliseconds and of its counts"""
    times: dict = collections.defaultdict(float)
    counts: dict = collections.defaultdict(float)
    frames = 0
    frame = None
    thread = None
    stack: list[str] = []
    for line in path.open(errors="replace"):
        match = _HEADER.match(line)
        if match:
            thread, frame = match.group(1), int(match.group(2))
            if thread == "Main" and frame >= first:
                frames += 1
            stack = []
            continue
        if frame is None or frame < first:
            continue
        match = _LINE.match(line)
        if not match:
            continue
        level = len(match.group(1)) // 2
        stack = stack[: max(level - 1, 0)] + [match.group(2)]
        if level > depth:
            continue
        key = (thread, "/".join(stack))
        if match.group(4):
            times[key] += float(match.group(3))
        else:
            counts[key] += float(match.group(3))
    return frames, times, counts


def run(args) -> int:
    from panda3d.core import loadPrcFileData

    loadPrcFileData(
        "pstats_frames",
        f"want-pstats 1\npstats-port {args.port}\npstats-max-rate 1000\n"
        "pstats-python-profiler 0\n",
    )
    import scene_shots
    from panda3d.core import ClockObject, PStatClient
    from perf_flights import ENVIRONMENTS
    from perf_flights import Path as FlightPath

    import tools
    from demo_world import WorldDemo
    from world_builder.clock import RealTimeClock
    from world_builder.settings import WorldSettings
    from world_builder.world_file import WORLDS_PATH

    settings = WorldSettings.preset(args.level).with_value("display", "frame_cap", 0)
    size = f"{scene_shots.SIZE[0]} {scene_shots.SIZE[1]}"
    tools.window_config("pstats frames", size=size, offscreen=True, vsync=False)
    clock = RealTimeClock(start=args.time, scale=0.0)
    demo = WorldDemo(WORLDS_PATH / scene_shots.WORLD, settings=settings, clock=clock)
    frame_clock = ClockObject.get_global_clock()
    frame_clock.set_mode(ClockObject.M_non_real_time)
    frame_clock.set_frame_rate(1.0 / scene_shots.FRAME_S)
    demo.setFrameRateMeter(False)
    demo.hide_hud()
    demo._fly = lambda dt: None
    world = demo.world.world
    env = ENVIRONMENTS[args.env]
    path = FlightPath(demo, env)
    world.set_sun(path.sun(), about=env.body)
    path.place(0.0)
    scene_shots._settle(demo, scene_shots.READY_TIMEOUT_S)
    for _ in range(30):
        demo.taskMgr.step()
    first = frame_clock.get_frame_count() + 2
    steps = int(env.seconds / scene_shots.FRAME_S)
    for frame in range(args.frames):
        path.place((frame % steps) * scene_shots.FRAME_S)
        demo.taskMgr.step()
    PStatClient.disconnect()
    demo.destroy_world()
    return first


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--env", default="low_veg")
    parser.add_argument("--level", default="mid")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--time", type=float, default=0.0, help="game time, s")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--min-ms", type=float, default=0.02, help="hide less")
    parser.add_argument("--raw", default=None, help="keep text-stats' output here")
    args = parser.parse_args(argv)
    server = shutil.which("text-stats") or str(
        Path(sys.executable).parent / "text-stats"
    )
    raw = Path(args.raw) if args.raw else Path(tempfile.mkstemp(suffix=".txt")[1])
    stats = subprocess.Popen(
        [server, "-r", "-p", str(args.port), "-o", str(raw)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.5)
    try:
        first = run(args)
        time.sleep(1.0)
    finally:
        stats.send_signal(signal.SIGINT)
        try:
            stats.wait(timeout=10)
        except subprocess.TimeoutExpired:
            stats.kill()
    frames, times, counts = aggregate(raw, first, args.depth)
    print(f"{args.env} {args.level}: {frames} frames, mean ms (and counts) a frame")
    for (thread, name), total in sorted(
        times.items(), key=lambda kv: (kv[0][0], kv[0][1])
    ):
        mean = total / max(frames, 1)
        if mean >= args.min_ms:
            print(f"  {thread:8} {mean:8.3f}  {name}")
    for (thread, name), total in sorted(counts.items(), key=lambda kv: kv[0]):
        mean = total / max(frames, 1)
        if mean >= 1.0:
            print(f"  {thread:8} {mean:8.0f}  # {name}")
    if not args.raw:
        raw.unlink()


if __name__ == "__main__":
    main()
