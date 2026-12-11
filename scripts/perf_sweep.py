"""
What each quality knob costs, preset by preset, in five flight environments,
written to ONE file to carry from machine to machine.

    python scripts/perf_sweep.py                  # the full sweep (~1 h)
    python scripts/perf_sweep.py --quick          # presets only, 3 flights
    python scripts/perf_sweep.py --resume FILE    # carry on after a stop
    python scripts/perf_report.py FILE            # read it

The world is ``solar_system.yaml``, drawn offscreen at 1920x1080 with no
frame cap, the process held to 4 physical cores (``--cpus``: one logical CPU
each; a restriction, nothing else is loaded). Every measurement starts once
the world is ready (:attr:`World.ready`) and has settled where the flight
starts.

Sessions: a preset's RESTART knobs (texture sizes, workers, cloud genera)
only change at launch, so every preset, and every RESTART knob's value, is
flown by its own child process (``--session``). A session first records its
own loading, frame by frame, from launch to ready; then flies.

The plan (:func:`plan`):

1. every preset, every environment: the baselines (and the video memory);
2. from the MID preset (``--bases``), each knob set, one at a time, to each
   other value the presets give it, in the environments its section draws in
   (:data:`SECTION_ENVS`), and to :data:`EXTRA_VALUES` (choices the presets
   share: the upscaler).

Each measurement is one JSON line, appended as soon as it is made: a stop
loses at most the one under way, ``--resume`` skips what the file holds. The
first line is the header (the machine, the settings' schema, the flights).

Per frame: the time from the last frame (wall), the main thread's CPU time
(``thread_time``: waits for the GPU excluded, the NVIDIA driver told to sleep
in them, ``__GL_YIELD=USLEEP``), the world's parts (``world_builder.perf``
spans), Panda's render submission, Python's collections, the GPU's time per
pass (timestamps). Stored as median / p95 / p99 / max per series, and what
the slowest frames spent beyond typical ones.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

#: The file format's version (a report refuses others).
FORMAT = 1
#: The world flown.
WORLD = "solar_system.yaml"
#: The view size.
SIZE = (1920, 1080)
#: Physical cores used (one logical CPU each) unless --cpus says.
CPUS = 4
#: Bases the knobs are varied from.
BASES = ("mid",)
#: Every preset, cheapest first.
LEVELS = ("low", "mid", "high", "ultra")
#: The environments each section's knobs are flown in (a section absent is
#: not varied: display's frame cap, models' shading with no models here).
SECTION_ENVS = {
    "terrain": ("low_veg", "high", "skim", "volcano"),
    "vegetation": ("low_veg",),
    "atmosphere": ("low_veg", "high", "skim", "volcano"),
    "sky": ("low_veg", "high", "ring"),
    "star": ("high", "ring"),
    "clouds": ("low_veg", "high", "skim", "volcano"),
    "ocean": ("low_veg", "skim"),
    "asteroids": ("ring",),
    "shadows": ("low_veg", "high", "volcano", "ring"),
    "render": ("ring", "low_veg", "high", "skim", "volcano"),
}
#: Values a knob is also varied to, beyond the presets' (as saved: choices by
#: label): what FSR 1, the same at every preset, costs against a bilinear
#: stretch.
EXTRA_VALUES = {
    ("render", "upscaler"): ("Bilinear",),
}
#: Knobs not varied: the game's models' shadows (this world has none).
SKIP_KNOBS = {
    "shadows.object_shadows",
    "shadows.caster_map_size",
    "shadows.caster_soft_samples",
}
#: Environments of --quick.
QUICK_ENVS = ("low_veg", "skim", "ring")
#: Seconds to wait for the world to be ready / settled.
READY_TIMEOUT_S = 240.0
SETTLE_TIMEOUT_S = 60.0
#: Frames run after a flight, the camera at its end, to read the GPU's
#: timestamps of its last frames.
DRAIN_FRAMES = 8
#: A control (the base preset flown again) before every this many knob values
#: of a section, and after its last
CONTROL_EVERY = 4
#: Frames whose time stands this far above the median count as spikes,
#: times the median.
SPIKE_FACTOR = 1.5


# ── the plan ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Point:
    """One measurement.

    :ivar kind: "load" (a session's launch to ready) or "flight"
    :ivar level: the preset the session starts from
    :ivar knob: "section.name" changed from it; None = the preset itself
    :ivar value: its value (choices by label)
    :ivar env: the flight (None for "load")
    :ivar restart: the knob only changes at launch (its own session)
    :ivar repeat: a preset's flight flown again among the knobs' (a
        control: the report compares each knob with the controls round it,
        not with a flight made long before, so the session's drift cancels)
    """

    kind: str
    level: str
    knob: str | None = None
    value: Any = None
    env: str | None = None
    restart: bool = False
    repeat: int = 0

    @property
    def key(self) -> str:
        """The point's name in a result file."""
        change = "" if self.knob is None else f"{self.knob}={json.dumps(self.value)}"
        key = f"{self.kind}|{self.level}|{change}|{self.env or ''}"
        return f"{key}|#{self.repeat}" if self.repeat else key

    @property
    def session(self) -> tuple[str, str | None, str | None]:
        """The launch it is measured in: (level, restart knob, its value)."""
        if self.restart:
            return self.level, self.knob, json.dumps(self.value)
        return self.level, None, None


def _values(knob: dict, section: str, base: str, every: bool = False) -> list[Any]:
    """:returns: the values a knob is varied to from the *base* preset: the
    neighbouring presets' (a step cheaper, a step dearer), or with *every*
    each other preset's"""
    presets = knob["presets"]
    current = presets[base]
    index = LEVELS.index(base)
    levels = LEVELS if every else LEVELS[max(index - 1, 0) : index + 2]
    seen: list[Any] = []
    for level in levels:
        value = presets[level]
        if value != current and value not in seen:
            seen.append(value)
    for value in EXTRA_VALUES.get((section, knob["id"]), ()):
        if value != current and value not in seen:
            seen.append(value)
    return seen


def plan(
    schema: dict,
    envs: Iterable[str],
    levels: Iterable[str] = LEVELS,
    bases: Iterable[str] = BASES,
    knobs: bool = True,
    only: Iterable[str] = (),
    every: bool = False,
) -> list[Point]:
    """:param schema: ``WorldSettings.schema()``
    :param envs: the environments flown
    :param levels: the presets measured as they are
    :param bases: the presets the knobs are varied from
    :param knobs: vary the knobs (False: presets only)
    :param only: "section.knob" (or "section") to vary, none = every one
    :param every: vary each knob to every preset's value, not only the
        neighbouring presets'
    :returns: every point, in the order measured (by session)"""
    envs = list(envs)
    only = set(only)
    points: list[Point] = []
    for level in levels:
        points.append(Point("load", level))
        points += [Point("flight", level, env=env) for env in envs]
    if not knobs:
        return _by_session(points)
    repeats: dict[tuple[str, str], int] = defaultdict(int)

    def controls(base: str, flown: list[str]) -> list[Point]:
        out = []
        for env in flown:
            repeats[base, env] += 1
            out.append(Point("flight", base, env=env, repeat=repeats[base, env]))
        return out

    for base in bases:
        for section in schema["sections"]:
            name = section["id"]
            flown = [env for env in SECTION_ENVS.get(name, ()) if env in envs]
            if not flown:
                continue
            changes = []
            for knob in section["knobs"]:
                full = f"{name}.{knob['id']}"
                if full in SKIP_KNOBS:
                    continue
                if only and full not in only and name not in only:
                    continue
                restart = knob["apply"] == "restart"
                for value in _values(knob, name, base, every):
                    if restart:
                        points.append(Point("load", base, full, value, None, True))
                        points += [
                            Point("flight", base, full, value, env, True)
                            for env in flown
                        ]
                    else:
                        changes.append((full, value))
            for start in range(0, len(changes), CONTROL_EVERY):
                points += controls(base, flown)
                for full, value in changes[start : start + CONTROL_EVERY]:
                    points += [Point("flight", base, full, value, env) for env in flown]
            if changes:
                points += controls(base, flown)
    return _by_session(points)


def _by_session(points: list[Point]) -> list[Point]:
    """:returns: *points* grouped by session, in first-seen order"""
    order: dict[tuple, list[Point]] = {}
    for point in points:
        order.setdefault(point.session, []).append(point)
    return [p for group in order.values() for p in group]


def sessions(points: list[Point]) -> dict[tuple, list[Point]]:
    """:returns: session -> its points, in order"""
    out: dict[tuple, list[Point]] = {}
    for point in points:
        out.setdefault(point.session, []).append(point)
    return out


def done_keys(path: Path) -> set[str]:
    """:returns: the keys a result file holds (none if it does not exist)"""
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut by a stop
        if "key" in record:
            keys.add(record["key"])
    return keys


# ── statistics ──────────────────────────────────────────────────────────────


def stats(values: Iterable[float]) -> dict[str, float] | None:
    """:returns: median, mean, p95, p99 and max (ms), and the count"""
    a = np.asarray(list(values), dtype=np.float64)
    if a.size == 0:
        return None
    return {
        "n": int(a.size),
        "median": round(float(np.median(a)), 3),
        "mean": round(float(a.mean()), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "p99": round(float(np.percentile(a, 99)), 3),
        "max": round(float(a.max()), 3),
    }


@dataclass
class Frame:
    """One frame's measures (ms), its GPU's added when read."""

    number: int
    wall: float
    cpu: float
    step: float
    spans: dict[str, float]
    backlog: int = 0
    gpu: float | None = None
    passes: dict[str, float] = field(default_factory=dict)


def summarize(frames: list[Frame]) -> dict[str, Any]:
    """:returns: a run's frames as statistics, per series and per part,
    and what its slowest frames (wall time over :data:`SPIKE_FACTOR` times
    the median) spent beyond the median frame"""
    if not frames:
        return {"frames": 0}
    span_names = sorted({name for f in frames for name in f.spans})
    pass_names = sorted({name for f in frames for name in f.passes})
    timed = [f for f in frames if f.gpu is not None]
    out: dict[str, Any] = {
        "frames": len(frames),
        "wall": stats(f.wall for f in frames),
        "cpu": stats(f.cpu for f in frames),
        "step": stats(f.step for f in frames),
        "gpu": stats(f.gpu for f in timed),
        "gpu_busy": stats(sum(f.passes.values()) for f in timed),
        "backlog": stats(f.backlog for f in frames),
        "spans": {n: stats(f.spans.get(n, 0.0) for f in frames) for n in span_names},
        "passes": {n: stats(f.passes.get(n, 0.0) for f in timed) for n in pass_names},
    }
    median = out["wall"]["median"]
    slow = [f for f in frames if f.wall > SPIKE_FACTOR * median]
    out["spikes"] = {
        "count": len(slow),
        "threshold": round(SPIKE_FACTOR * median, 3),
        "worst": [_attribute(f, out) for f in sorted(slow, key=lambda f: -f.wall)[:8]],
    }
    return out


def _attribute(frame: Frame, summary: dict) -> dict[str, Any]:
    """:returns: a slow frame: its times, and the parts over their median"""
    over: dict[str, float] = {}
    for name, ms in frame.spans.items():
        typical = summary["spans"].get(name)
        excess = ms - (typical["median"] if typical else 0.0)
        if excess > 0.25:
            over[f"cpu {name}"] = round(excess, 2)
    for name, ms in frame.passes.items():
        typical = summary["passes"].get(name)
        excess = ms - (typical["median"] if typical else 0.0)
        if excess > 0.25:
            over[f"gpu {name}"] = round(excess, 2)
    top = dict(sorted(over.items(), key=lambda kv: -kv[1])[:6])
    return {
        "wall": round(frame.wall, 2),
        "cpu": round(frame.cpu, 2),
        "gpu": None if frame.gpu is None else round(frame.gpu, 2),
        "over": top,
    }


# ── the session (a child process) ───────────────────────────────────────────


class Recorder:
    """Steps the demo a frame at a time and records each frame."""

    def __init__(self, demo, timer):
        from world_builder.perf import SPANS

        self.demo = demo
        self.timer = timer
        self.spans = SPANS
        self.frames: list[Frame] = []
        self._last = time.perf_counter()

    def reset(self) -> None:
        self.frames = []
        self.timer.take()
        self.spans.end_frame()
        self._last = time.perf_counter()

    def restart_clock(self) -> None:
        """The next frame's wall time from now (after a pause)."""
        self._last = time.perf_counter()

    def step(self, keep: bool = True) -> Frame:
        cpu0 = time.thread_time()
        start = time.perf_counter()
        self.demo.taskMgr.step()
        end = time.perf_counter()
        cpu = (time.thread_time() - cpu0) * 1e3
        world = self.demo.world.world
        frame = Frame(
            number=self.timer.frame,
            wall=(end - self._last) * 1e3,
            cpu=cpu,
            step=(end - start) * 1e3,
            spans=self.spans.end_frame(),
            backlog=world.executor.pending,
        )
        self._last = end
        if keep:
            self.frames.append(frame)
        return frame

    def join_gpu(self) -> None:
        """Give the recorded frames the GPU times read since."""
        by_number = {f.number: f for f in self.frames}
        for gpu in self.timer.take():
            frame = by_number.get(gpu.frame)
            if frame is not None:
                frame.gpu = gpu.total_ms
                frame.passes = gpu.passes


def _settle(recorder: Recorder, timeout: float) -> bool:
    """Step until nothing loads or generates for 10 frames (the frames not
    kept). :returns: whether it did before *timeout*"""
    demo = recorder.demo
    world = demo.world.world
    start = time.perf_counter()
    quiet = 0
    while time.perf_counter() - start < timeout:
        recorder.step(keep=False)
        recorder.timer.attach()
        # The asteroid fields full too: past World.loading (90 % of their
        # ranges) a quarter of their rocks still comes in, and a ring flight
        # cost 1.3 ms more by the session's end than right after a launch
        # (and shrunk: a knob lowering their ranges frees their rocks over
        # frames)
        filling = any(
            not getattr(getattr(field, "population", None), "grown", True)
            or getattr(getattr(field, "population", None), "shrinking", False)
            for field in world.fields
        )
        busy = world.executor.pending or world.loading or filling
        quiet = 0 if busy else quiet + 1
        if quiet >= 10:
            return True
        if busy:
            time.sleep(0.002)  # the workers' results come back on a thread
    return False


class Session:
    """One launch: a world at some settings, its loading recorded, then the
    flights."""

    def __init__(self, args, points: list[Point]):
        self.args = args
        self.points = points
        self.out = Path(args.out)

    def write(self, record: dict) -> None:
        with self.out.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def settings(self, point: Point):
        from world_builder.settings import WorldSettings

        settings = WorldSettings.preset(point.level).with_value(
            "display", "frame_cap", 0
        )
        if point.knob is not None:
            section, name = point.knob.split(".")
            settings = settings.with_value(section, name, point.value)
        return settings

    def run(self) -> None:
        import tools
        from demo_world import WorldDemo
        from world_builder.perf import SPANS, machine
        from world_builder.perf.gpu_timer import GpuTimer
        from world_builder.world_file import WORLDS_PATH

        first = self.points[0]
        launch = self.settings(first if first.restart else Point("load", first.level))
        tools.window_config(
            "perf sweep", size=f"{SIZE[0]} {SIZE[1]}", offscreen=True, vsync=False
        )
        SPANS.enable()
        SPANS.wrap_panda()
        started = time.perf_counter()
        demo = WorldDemo(
            WORLDS_PATH / WORLD,
            settings=launch,
            clock=tools.clock_from_args(
                argparse.Namespace(cloud_time=0.0, time_scale=0.0)
            ),
        )
        built_s = time.perf_counter() - started
        demo.setFrameRateMeter(False)
        demo.hide_hud()
        demo._fly = lambda dt: None  # the flights place the camera
        timer = GpuTimer(demo.graphicsEngine)
        timer.attach()
        self.write(
            {
                "kind": "session",
                "time": datetime.datetime.now().isoformat(timespec="seconds"),
                "machine": machine.describe(demo.win.get_gsg()),
                "gpu_timer": timer.available,
                "settings": launch.to_dict(),
            }
        )
        recorder = Recorder(demo, timer)
        try:
            for point in self.points:
                if point.kind == "load":
                    self._load(point, recorder, built_s, started)
                else:
                    self._flight(point, recorder)
        finally:
            timer.detach()
            demo.destroy_world()

    def _record(self, point: Point, settings, **data) -> dict:
        return {
            "key": point.key,
            "kind": point.kind,
            "level": point.level,
            "knob": point.knob,
            "value": point.value,
            "env": point.env,
            "restart": point.restart,
            "repeat": point.repeat,
            "settings": settings.to_dict(),
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            **data,
        }

    def _load(
        self, point: Point, recorder: Recorder, built_s: float, started: float
    ) -> None:
        """From launch to ready, every frame (the first flight's start is
        where the world loads: the camera waits there)."""
        from perf_flights import ENVIRONMENTS
        from perf_flights import Path as FlightPath

        demo = recorder.demo
        world = demo.world.world
        env = next((p.env for p in self.points if p.env), "low_veg")
        path = FlightPath(demo, ENVIRONMENTS[env])
        world.set_sun(path.sun(), about=getattr(ENVIRONMENTS[env], "body", None))
        path.place(0.0)
        recorder.reset()
        while not world.ready and time.perf_counter() - started < READY_TIMEOUT_S:
            recorder.step()
            recorder.timer.attach()
            if world.loading:
                time.sleep(0.002)
        ready_s = time.perf_counter() - started
        for _ in range(DRAIN_FRAMES):
            recorder.step(keep=False)
        recorder.join_gpu()
        summary = summarize(recorder.frames)
        self.write(
            self._record(
                point,
                self.settings(point),
                ready=world.ready,
                built_s=round(built_s, 2),
                ready_s=round(ready_s, 2),
                summary=summary,
                long_frames=_long_frames(recorder.frames),
            )
        )
        print(
            f"  load {point.key}: built {built_s:.1f} s, ready {ready_s:.1f} s, "
            f"{len(recorder.frames)} frames, "
            f"worst {summary.get('wall', {}).get('max')} ms"
        )

    def _flight(self, point: Point, recorder: Recorder) -> None:
        from perf_flights import ENVIRONMENTS
        from perf_flights import Path as FlightPath

        demo = recorder.demo
        world = demo.world.world
        settings = self.settings(point)
        if settings != demo.settings:
            demo._set_settings(settings)
        recorder.timer.attach()
        env = ENVIRONMENTS[point.env]
        path = FlightPath(demo, env)
        world.set_sun(path.sun(), about=env.body)
        path.place(0.0)
        ready = _wait_ready(recorder, READY_TIMEOUT_S)
        settled = _settle(recorder, SETTLE_TIMEOUT_S)
        vram = None
        if point.knob is None and not point.repeat:
            recorder.timer.read_vram()
            recorder.step(keep=False)
            vram = recorder.timer.vram_kb
        shot = None
        recorder.reset()
        start = time.perf_counter()
        while (elapsed := time.perf_counter() - start) < env.seconds:
            path.place(elapsed)
            recorder.step()
            if (
                self.args.shots
                and point.knob is None
                and not point.repeat
                and shot is None
                and elapsed > env.seconds / 2
            ):
                shot = Path(self.args.shots) / f"{point.level}_{point.env}.png"
                shot.parent.mkdir(parents=True, exist_ok=True)
                from panda3d.core import Filename

                demo.win.save_screenshot(Filename.from_os_specific(str(shot)))
                recorder.restart_clock()
        for _ in range(DRAIN_FRAMES):
            recorder.step(keep=False)
        recorder.join_gpu()
        summary = summarize(recorder.frames)
        self.write(
            self._record(
                point,
                settings,
                ready=ready,
                settled=settled,
                vram_kb=vram,
                summary=summary,
            )
        )
        wall, gpu, cpu = summary["wall"], summary.get("gpu") or {}, summary["cpu"]
        print(
            f"  {point.key:60s} wall {wall['median']:6.2f} p99 {wall['p99']:6.2f}  "
            f"cpu {cpu['median']:5.2f}  gpu {gpu.get('median', float('nan')):5.2f}"
            f"{'' if settled else '  (not settled)'}"
        )


def _wait_ready(recorder: Recorder, timeout: float) -> bool:
    world = recorder.demo.world.world
    start = time.perf_counter()
    while not world.ready and time.perf_counter() - start < timeout:
        recorder.step(keep=False)
        recorder.timer.attach()
        time.sleep(0.002)
    return world.ready


def _long_frames(frames: list[Frame], top: int = 12) -> list[dict]:
    """:returns: a load's longest frames, what each spent (its top parts)"""
    out = []
    for f in sorted(frames, key=lambda f: -f.wall)[:top]:
        spans = dict(sorted(f.spans.items(), key=lambda kv: -kv[1])[:6])
        passes = dict(sorted(f.passes.items(), key=lambda kv: -kv[1])[:4])
        out.append(
            {
                "index": frames.index(f),
                "wall": round(f.wall, 2),
                "cpu": round(f.cpu, 2),
                "gpu": None if f.gpu is None else round(f.gpu, 2),
                "spans": {k: round(v, 2) for k, v in spans.items()},
                "passes": {k: round(v, 2) for k, v in passes.items()},
            }
        )
    return out


# ── the parent: header, plan, sessions ──────────────────────────────────────


def header(args) -> dict:
    """:returns: the result file's first line (the machine as the parent
    sees it; each session pins its own cores)"""
    import perf_flights

    from world_builder.perf import machine
    from world_builder.settings import WorldSettings

    return {
        "format": FORMAT,
        "kind": "header",
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": machine.describe(),
        "cpus": args.cpus,
        "size": SIZE,
        "world": WORLD,
        "args": vars(args),
        "schema": WorldSettings.schema(),
        "environments": perf_flights.describe(),
    }


def _child(args, points: list[Point]) -> int:
    """Run one session in its own process. :returns: its exit code"""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--out",
        str(args.out),
        "--session",
        json.dumps({"points": [asdict(point) for point in points]}),
        "--cpus",
        str(args.cpus),
    ]
    if args.shots:
        command += ["--shots", str(args.shots)]
    env = dict(os.environ)
    env["__GL_YIELD"] = "USLEEP"  # the driver sleeps while it waits
    return subprocess.run(command, env=env).returncode


def _estimate_s(points: list[Point]) -> float:
    """:returns: a rough duration of *points*, seconds"""
    from perf_flights import ENVIRONMENTS

    total = 0.0
    for point in points:
        if point.kind == "load":
            total += 45.0
        else:
            total += ENVIRONMENTS[point.env].seconds + 4.0
    return total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=None, help="the result file (.jsonl)")
    parser.add_argument("--resume", default=None, help="carry on in this file")
    parser.add_argument("--quick", action="store_true", help="presets only, 3 flights")
    parser.add_argument(
        "--cpus", type=int, default=CPUS, help="physical cores used (0: all)"
    )
    parser.add_argument("--envs", default=None, help="comma-separated environments")
    parser.add_argument("--levels", default=None, help="comma-separated presets")
    parser.add_argument(
        "--bases", default=",".join(BASES), help="presets knobs vary from"
    )
    parser.add_argument("--only", default=None, help="comma-separated section[.knob]")
    parser.add_argument("--no-knobs", action="store_true", help="presets only")
    parser.add_argument(
        "--every-value",
        action="store_true",
        help="vary each knob to every preset's value (default: the neighbours')",
    )
    parser.add_argument(
        "--shots", default=None, help="save a picture of each preset flight here"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan and stop"
    )
    parser.add_argument("--session", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.session is not None:
        _run_session(args)
        return

    import perf_flights

    from world_builder.settings import WorldSettings

    if args.resume:
        args.out = args.resume
    if args.out is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
        args.out = f"perf-{platform.node()}-{stamp}.jsonl"
    out = Path(args.out)
    envs = (
        args.envs.split(",")
        if args.envs
        else list(QUICK_ENVS if args.quick else perf_flights.ENVIRONMENTS)
    )
    points = plan(
        WorldSettings.schema(),
        envs,
        levels=args.levels.split(",") if args.levels else LEVELS,
        bases=args.bases.split(","),
        knobs=not (args.quick or args.no_knobs),
        only=args.only.split(",") if args.only else (),
        every=args.every_value,
    )
    done = done_keys(out)
    todo = [p for p in points if p.key not in done]
    print(
        f"{len(points)} points, {len(todo)} to measure in "
        f"{len(sessions(todo))} launches: about {_estimate_s(todo) / 60:.0f} min "
        f"-> {out}"
    )
    if args.dry_run:
        for point in todo:
            print("  ", point.key)
        return
    if not out.exists() or not done:
        with out.open("a") as stream:
            stream.write(json.dumps(header(args)) + "\n")
    failed = 0
    for session, group in sessions(todo).items():
        print(
            f"launch {session[0]}"
            + (f" {session[1]}={session[2]}" if session[1] else "")
        )
        code = _child(args, group)
        if code != 0:
            failed += 1
            print(f"  that launch failed (exit {code}): its points stay to do")
    left = len([p for p in points if p.key not in done_keys(out)])
    failures = f", {failed} launches failed" if failed else ""
    print(f"done: {out} ({left} points left{failures})")


def _run_session(args) -> None:
    """A child: measure the points it was given."""
    from world_builder.perf.affinity import pin_physical_cores

    if args.cpus:
        pin_physical_cores(args.cpus)
    points = [Point(**data) for data in json.loads(args.session)["points"]]
    if points:
        Session(args, points).run()


if __name__ == "__main__":
    main()
