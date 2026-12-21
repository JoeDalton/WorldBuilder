"""
The clouds' mottling, measured: the 3-15 px band of the image (where the
per-sample sunlight noise left by too short a history shows as an
"orange-peel" texture) against a reference of the same pose, over the cloud
pixels::

    python scripts/cloud_noise.py [WORLD.yaml] --at LAT LON ALT HEADING PITCH
        [--body B --start-lat .. --start-lon .. --start-alt ..
         --start-heading .. --start-pitch ..] [--time-scale S] [--quality L]
        [--out DIR] [--size "W H"] [--offscreen]

Prints one line per measure, in 8-bit levels:

- ``still_noise``: the last still frame against the mean of 240 still frames
  (same process, after a 300-frame settle);
- ``still_flicker``: the mean absolute frame-to-frame change over the cloud
  pixels, 30 frames;
- ``turn_noise``: the last frame of a 60-frame forward-and-yaw flight (keys
  up + A, a fixed 120 fps clock) against the same pose held 300 frames;
- ``mean_lum``: the mean luminance over the cloud pixels of the still mean.

Saves a 320 x 110 crop (x2) at x=1100, y=760 of each in --out: ``still.ppm``
(last frame | mean) and ``turn.ppm`` (moving | held). The cloud pixels are
where the shot with the clouds and the one without differ by more than 6
levels.

Made for the cloud light noise work (performance.md §49); the reference
pose is the user's, under
the start ``--body planet --start-lat 20.91 --start-lon 30.4 --start-alt
30000 --start-heading -120 --start-pitch -5``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from panda3d.core import LQuaternionf as LQuat

sys.path.insert(0, str(Path(__file__).parent))

from motion_shots import CLOUD_LEVELS, _FixedClock, _grab, _save  # noqa: E402

import tools  # noqa: E402
from demo_world import DEFAULT_WORLD, WorldDemo  # noqa: E402

#: The band's bounds: a 3 x 3 box (below: pixel noise, sharpening) less a
#: 15 x 15 box (above: the clouds' own shapes).
FINE, COARSE = 3, 15
SETTLE = 300  # still frames before the still measures
MEAN_FRAMES = 240  # still frames averaged into the still reference
FLICKER_FRAMES = 30
TURN_FRAMES = 60  # frames flown at TURN_FPS
TURN_FPS = 120.0
HOLD = 300  # frames the turn's last pose is held for its reference
CROP = (1100, 760, 320, 110)  # x, y, width, height
ZOOM = 2


def _box(image: np.ndarray, size: int) -> np.ndarray:
    """The mean over a size x size box around each pixel (edges padded), by
    cumulative sums."""
    r = size // 2
    pad = np.pad(image.astype(np.float64), r, mode="edge")
    c = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = image.shape
    s = (
        c[size : size + h, size : size + w]
        - c[:h, size : size + w]
        - c[size : size + h, :w]
        + c[:h, :w]
    )
    return s / (size * size)


def band(lum: np.ndarray) -> np.ndarray:
    """:returns: the luminance's 3-15 px band: its 3 x 3 box less its 15 x 15
    box (zero on flat and linear images)"""
    return _box(lum, FINE) - _box(lum, COARSE)


def band_noise(image: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    """:returns: the standard deviation over ``mask`` of the band of
    ``image`` less that of ``reference`` (luminance or RGB, 8-bit levels)"""
    lum = image.mean(-1) if image.ndim == 3 else image
    ref = reference.mean(-1) if reference.ndim == 3 else reference
    return float((band(lum) - band(ref))[mask].std())


def _crop(image: np.ndarray) -> np.ndarray:
    x, y, w, h = CROP
    part = image[y : y + h, x : x + w]
    return part.repeat(ZOOM, 0).repeat(ZOOM, 1)


def _cloud_mask(demo: WorldDemo, image: np.ndarray) -> np.ndarray:
    """The cloud pixels of ``image``, the frame just shot: against the same
    view without the clouds."""
    clouds = [b.clouds for b in demo.planets if b.clouds is not None]
    for layer in clouds:
        layer.set_visible(False)
    for _ in range(4):
        demo.taskMgr.step()
    bare = _grab(demo)
    for layer in clouds:
        layer.set_visible(True)
    return np.abs(image - bare).mean(-1) > CLOUD_LEVELS


def _start(args: argparse.Namespace) -> dict | None:
    if args.start_lat is None and args.start_lon is None:
        return None
    return {
        "body": args.body,
        "lat": args.start_lat or 0.0,
        "lon": args.start_lon or 0.0,
        "alt": args.start_alt if args.start_alt is not None else 800.0,
        "heading": args.start_heading or 0.0,
        "pitch": args.start_pitch or 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("world", nargs="?", default=str(DEFAULT_WORLD))
    tools.add_quality_arguments(parser)
    tools.add_clock_arguments(parser)  # frozen at 0 unless asked
    parser.set_defaults(frame_cap=0)
    parser.add_argument(
        "--at",
        nargs=5,
        type=float,
        required=True,
        metavar=("LAT", "LON", "ALT", "HEADING", "PITCH"),
    )
    parser.add_argument("--body", default=None, help="the body (default: home)")
    for name in ("lat", "lon", "alt", "heading", "pitch"):
        parser.add_argument(
            f"--start-{name}",
            type=float,
            default=None,
            help=f"the start's {name} (demo_world's --{name}: the towers follow it)",
        )
    parser.add_argument("--out", default="cloud_noise", help="crop directory")
    parser.add_argument("--size", default="2560 1440", help='"width height"')
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument(
        "--cloud-debug", type=int, default=0, help="PlanetClouds.set_debug bits"
    )
    args = parser.parse_args()
    tools.window_config("Cloud noise", args.size, args.offscreen, vsync=False)
    demo = WorldDemo(
        args.world,
        settings=tools.settings_from_args(args),
        clock=tools.clock_from_args(args),
        start=_start(args),
    )
    demo.setFrameRateMeter(False)
    demo.hide_hud()
    demo._update_hud = lambda: None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for planet in demo.planets:
        if planet.clouds is not None:
            planet.clouds.set_debug(args.cloud_debug)
    body = next((b for b in demo.planets if b.name == args.body), demo.home)
    demo.place_camera(*args.at, body)
    tools.settle(demo, 120.0)
    for _ in range(SETTLE):
        demo.taskMgr.step()

    # Still: the flicker, then the mean of MEAN_FRAMES frames.
    frames = []
    for _ in range(FLICKER_FRAMES):
        demo.taskMgr.step()
        frames.append(_grab(demo))
    total = np.zeros_like(frames[-1], dtype=np.float64)
    for _ in range(MEAN_FRAMES):
        demo.taskMgr.step()
        last = _grab(demo)
        total += last
    mean = (total / MEAN_FRAMES).astype(np.float32)
    mask = _cloud_mask(demo, mean)
    flicker = np.stack(
        [
            np.abs(frames[i] - frames[i - 1]).mean(-1)[mask]
            for i in range(1, len(frames))
        ]
    ).mean()
    still_noise = band_noise(last, mean, mask)
    mean_lum = float(mean.mean(-1)[mask].mean())
    _save(out / "still.ppm", [_crop(last), _crop(mean)])
    for _ in range(60):  # the history back after the cloudless frames
        demo.taskMgr.step()

    # Turn: forward and yaw on a fixed clock, then the same pose held.
    demo._keys["arrow_up"] = True
    demo._keys["a"] = True
    clock = demo._clock
    demo._clock = _FixedClock(TURN_FPS)
    for _ in range(TURN_FRAMES):
        demo.taskMgr.step()
    moving = _grab(demo)
    pos, orientation = demo.cam_world.copy(), LQuat(demo._orientation)
    demo._keys["arrow_up"] = False
    demo._keys["a"] = False
    demo._clock = clock
    demo.cam_world = pos
    demo._orientation = orientation
    for _ in range(HOLD):
        demo.taskMgr.step()
    held = _grab(demo)
    turn_mask = _cloud_mask(demo, held)
    turn_noise = band_noise(moving, held, turn_mask)
    _save(out / "turn.ppm", [_crop(moving), _crop(held)])

    print(f"still_noise {still_noise:.3f}")
    print(f"still_flicker {flicker:.3f}")
    print(f"turn_noise {turn_noise:.3f}")
    print(f"mean_lum {mean_lum:.2f}")
    print(f"cloud pixels: still {mask.mean():.1%}, turn {turn_mask.mean():.1%}")
    demo.destroy_world()


if __name__ == "__main__":
    main()
