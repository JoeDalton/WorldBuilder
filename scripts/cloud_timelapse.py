"""
Time-lapse frames of the clouds' motion (wind, morph, boiling) from fixed
views, to PNG: the clouds at game times t0, t0 + dt, ... (the world's clock
frozen and set for each), each frame settled so the resolve's history has
converged::

    python scripts/cloud_timelapse.py [WORLD.yaml] [--out DIR] [--view NAME ...]
        [--start LAT LON] [--cloud-time T0] [--step SECONDS] [--frames N]
        [--settle N] [--size "W H"] [--offscreen] [--quality ...]

    --view      the views (default all): low (1.3 km over the start, looking
                along the wind at the horizon's clouds), under (300 m,
                looking 35 degrees up into them), high (9 km, looking down
                across the field and its edges)
    --step      game seconds between two frames (default 30: a 12 minute
                sequence at 24 frames)
    --settle    frames drawn before each picture (default 48)

The views' sun is at azimuth 210, elevation 35. Step through a folder's
frames in an image viewer to see the motion; the frames are named by their
index and time.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from panda3d.core import Filename

sys.path.insert(0, str(Path(__file__).parent))

import tools  # noqa: E402
from demo_world import DEFAULT_WORLD, WorldDemo  # noqa: E402
from world_builder.clock import RealTimeClock  # noqa: E402

#: name -> (altitude above the ground, heading from the wind, pitch), metres
#: and degrees
VIEWS = {
    "low": (1300.0, 0.0, 4.0),
    "under": (300.0, 90.0, 35.0),
    "high": (9000.0, 90.0, -25.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("world", nargs="?", default=str(DEFAULT_WORLD))
    parser.add_argument("--out", type=Path, default=Path("cloud_timelapse"))
    parser.add_argument("--view", nargs="*", default=None, choices=list(VIEWS))
    parser.add_argument("--start", type=float, nargs=2, default=None)
    parser.add_argument("--cloud-time", type=float, default=0.0)
    parser.add_argument("--step", type=float, default=30.0)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--settle", type=int, default=48)
    parser.add_argument("--size", default="1280 720")
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    tools.add_quality_arguments(parser)
    args = parser.parse_args()
    tools.window_config("Cloud time-lapse", args.size, args.offscreen, vsync=False)
    clock = RealTimeClock(start=args.cloud_time, scale=0.0)
    demo = WorldDemo(args.world, settings=tools.settings_from_args(args), clock=clock)
    demo.setFrameRateMeter(False)
    demo.hide_hud()
    home = demo.home
    if home.clouds is None:
        print("the world's first body has no clouds")
        return
    lat, lon = (
        args.start if args.start is not None else (demo.start["lat"], demo.start["lon"])
    )
    ground = tools.ground_height(home.look.spec, lat, lon)
    winds = home.clouds.winds  # the weather's own
    toward = 90.0 if winds is None else winds.toward_deg
    for name in args.view or list(VIEWS):
        altitude, turn, pitch = VIEWS[name]
        # Panda's heading is counter-clockwise from north; the wind's
        # compass clockwise
        heading = -(toward + turn)
        clock.set_time(args.cloud_time)
        demo.place_camera(lat, lon, ground + altitude, heading, pitch, home)
        tools.set_local_sun(demo, 210.0, 35.0)
        settled = tools.settle(demo, args.timeout)
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        began = time.perf_counter()
        for k in range(args.frames):
            t = args.cloud_time + k * args.step
            clock.set_time(t)
            for _ in range(args.settle):
                demo.taskMgr.step()
            path = folder / f"f{k:03d}_t{int(round(t)):06d}.png"
            demo.win.save_screenshot(Filename.from_os_specific(str(path)))
        print(
            f"{name:<6} {'settled' if settled else 'TIMEOUT'}  {args.frames} frames, "
            f"{args.step:g} s apart, in {time.perf_counter() - began:.0f} s -> {folder}"
        )
    demo.destroy_world()


if __name__ == "__main__":
    main()
