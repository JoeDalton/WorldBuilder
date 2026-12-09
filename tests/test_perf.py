"""The performance sensors (world_builder.perf), the work spread over frames
(utils.Stages), the world's ready flag, and the sweep's plan and report
(scripts/perf_sweep.py, perf_report.py)."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from world_builder.perf.affinity import one_per_core
from world_builder.perf.cpu_spans import Spans
from world_builder.settings import WorldSettings
from world_builder.utils import Stages
from world_builder.world import World, _rebuilds

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import perf_report  # noqa: E402
import perf_sweep  # noqa: E402

# ── spans ───────────────────────────────────────────────────────────────────


def test_spans_off_record_nothing():
    spans = Spans()
    with spans.span("terrain"):
        time.sleep(0.001)
    spans.add("clouds", 3.0)
    assert spans.end_frame() == {}


def test_spans_add_up_per_frame_and_nest():
    spans = Spans()
    spans.enable()
    try:
        with spans.span("world"):
            with spans.span("terrain"):
                time.sleep(0.002)
            with spans.span("terrain"):
                time.sleep(0.002)
        spans.add("clouds", 1.5)
        frame = spans.end_frame()
        assert frame["terrain"] >= 4.0
        assert frame["world"] >= frame["terrain"]  # a parent counts its children
        assert frame["clouds"] == 1.5
        assert spans.end_frame() == {}  # the next frame starts empty
    finally:
        spans.disable()


def test_spans_time_the_garbage_collector():
    spans = Spans()
    spans.enable()
    try:
        gc.collect()
        assert "gc gen2" in spans.end_frame()
    finally:
        spans.disable()
    assert spans._gc not in gc.callbacks


def test_spans_wrap_a_method_until_disabled():
    class Part:
        def update(self):
            time.sleep(0.001)
            return 7

    original = Part.update
    spans = Spans()
    spans.enable()
    spans.wrap(Part, "update", "part")
    assert Part().update() == 7
    assert spans.end_frame()["part"] >= 1.0
    spans.disable()
    assert Part.update is original


# ── cores ───────────────────────────────────────────────────────────────────


def _sysfs(root: Path, places: dict[int, tuple[int, int]]) -> Path:
    for cpu, (package, core) in places.items():
        topology = root / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text(f"{package}\n")
        (topology / "core_id").write_text(f"{core}\n")
    return root


def test_one_logical_cpu_per_physical_core(tmp_path):
    # 4 cores, 2 threads each: siblings are N and N + 4 (as Linux numbers them)
    root = _sysfs(tmp_path, {cpu: (0, cpu % 4) for cpu in range(8)})
    assert one_per_core(range(8), 4, root) == [0, 1, 2, 3]
    assert one_per_core(range(8), 2, root) == [0, 1]
    assert one_per_core([1, 5, 6], 4, root) == [1, 6]  # only 2 cores to have


def test_unknown_topology_counts_each_cpu_as_a_core(tmp_path):
    assert one_per_core(range(6), 3, tmp_path) == [0, 1, 2]


# ── stages ──────────────────────────────────────────────────────────────────


def _work(log: list, waits: int = 0):
    for n in range(3):
        log.append(n)
        time.sleep(0.002)
        yield "part"
    for _ in range(waits):
        yield Stages.WAIT
    log.append("end")


def test_stages_run_a_budget_a_frame():
    log: list = []
    stages = Stages(_work(log), "test", budget_ms=0.0)  # one stage a frame
    assert not stages.step() and log == [0]
    assert not stages.step() and log == [0, 1]
    assert not stages.step() and log == [0, 1, 2]
    assert stages.step() and log == [0, 1, 2, "end"]
    assert stages.done


def test_a_waiting_stage_ends_the_frame():
    log: list = []
    stages = Stages(_work(log, waits=2), "test", budget_ms=1000.0)
    assert not stages.step() and log == [0, 1, 2]  # stopped at the wait
    assert not stages.step()  # still waiting
    assert stages.step() and log[-1] == "end"


def test_stages_finish_at_once():
    log: list = []
    stages = Stages(_work(log, waits=3), "test", budget_ms=0.0)
    stages.step()
    stages.finish()
    assert stages.done and log == [0, 1, 2, "end"]


# ── the ready flag ──────────────────────────────────────────────────────────


def _readiness(loading: bool) -> SimpleNamespace:
    return SimpleNamespace(
        loading=loading, _ready=False, _quiet_frames=0, _ready_callbacks=[]
    )


def test_ready_once_loading_stays_off():
    world = _readiness(loading=True)
    called = []
    world._ready_callbacks.append(lambda: called.append(True))
    for _ in range(20):
        World._update_ready(world)
    assert not world._ready
    world.loading = False
    for _ in range(9):
        World._update_ready(world)
    assert not world._ready  # 9 quiet frames: not yet
    World._update_ready(world)
    assert world._ready and called == [True]
    world.loading = True  # loading flickers in flight: still ready
    World._update_ready(world)
    assert world._ready and called == [True]


def test_a_rebuilding_settings_change_resets_ready():
    mid = WorldSettings.preset("mid")
    assert _rebuilds(mid, WorldSettings.preset("low"))  # shadow map sizes
    # A live knob alone (the march's steps): no rebuild
    assert not _rebuilds(mid, mid.with_value("clouds", "march_steps", 20))


# ── the sweep's plan ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def schema():
    return WorldSettings.schema()


def test_the_plan_flies_every_preset_and_varies_knobs_from_mid(schema):
    envs = ["low_veg", "ring"]
    points = perf_sweep.plan(schema, envs)
    keys = [p.key for p in points]
    assert len(keys) == len(set(keys))
    for level in perf_sweep.LEVELS:
        assert perf_sweep.Point("load", level).key in keys
        for env in envs:
            assert perf_sweep.Point("flight", level, env=env).key in keys
    varied = {p.knob for p in points if p.knob}
    # The same value at every preset: nothing to vary
    assert "terrain.workers" not in varied
    # No models in the world
    assert not varied & perf_sweep.SKIP_KNOBS
    # Asteroids flown in the ring only
    flown = {p.env for p in points if p.kind == "flight" and p.knob}
    asteroids = {
        p.env
        for p in points
        if p.kind == "flight" and str(p.knob).startswith("asteroids.")
    }
    assert asteroids == {"ring"} and flown == set(envs)


def test_knobs_go_to_the_neighbouring_presets_values(schema):
    clouds = next(s for s in schema["sections"] if s["id"] == "clouds")
    steps = next(k for k in clouds["knobs"] if k["id"] == "march_steps")
    near = perf_sweep._values(steps, "clouds", "mid")
    every = perf_sweep._values(steps, "clouds", "mid", every=True)
    presets = steps["presets"]
    assert near == [presets["low"], presets["high"]]
    assert set(every) == {presets["low"], presets["high"], presets["ultra"]}


def test_restart_knobs_get_their_own_launch(schema):
    points = perf_sweep.plan(schema, ["low_veg"], levels=["mid"], only=["terrain"])
    sessions = perf_sweep.sessions(points)
    restart = [s for s in sessions if s[1] == "terrain.texture_size"]
    assert restart
    for session in restart:
        group = sessions[session]
        assert group[0].kind == "load"  # its own loading first
        assert all(p.restart for p in group)


def test_controls_are_flown_between_the_knobs(schema):
    """The base preset is flown again before every CONTROL_EVERY knob
    values of a section and after its last, each a key of its own."""
    points = perf_sweep.plan(schema, ["low_veg"], levels=["mid"], only=["ocean"])
    flights = [p for p in points if p.kind == "flight" and not p.restart]
    keys = [p.key for p in flights]
    assert len(keys) == len(set(keys))
    controls = [i for i, p in enumerate(flights) if p.knob is None and p.repeat]
    changes = [i for i, p in enumerate(flights) if p.knob is not None]
    assert controls[0] < changes[0] and controls[-1] > changes[-1]
    gaps = [b - a - 1 for a, b in zip(controls, controls[1:])]
    assert gaps and max(gaps) <= perf_sweep.CONTROL_EVERY
    assert flights[controls[0]].key.endswith("|#1")


def test_resume_skips_what_the_file_holds(tmp_path):
    out = tmp_path / "perf.jsonl"
    out.write_text(
        json.dumps({"kind": "header"})
        + "\n"
        + json.dumps({"key": "flight|mid||ring"})
        + '\n{"key": "flight|mid||low_v'  # cut by a stop
    )
    assert perf_sweep.done_keys(out) == {"flight|mid||ring"}
    assert perf_sweep.done_keys(tmp_path / "none.jsonl") == set()


def test_a_flight_summary_names_its_spikes():
    frames = [
        perf_sweep.Frame(
            n, 10.0, 6.0, 9.0, {"terrain": 1.0}, gpu=8.0, passes={"scene": 7.0}
        )
        for n in range(99)
    ]
    frames.append(
        perf_sweep.Frame(
            99, 40.0, 30.0, 39.0, {"terrain": 25.0}, gpu=9.0, passes={"scene": 8.0}
        )
    )
    summary = perf_sweep.summarize(frames)
    assert summary["wall"]["median"] == 10.0
    assert summary["gpu_busy"]["median"] == 7.0
    assert summary["spikes"]["count"] == 1
    (worst,) = summary["spikes"]["worst"]
    assert worst["over"] == {"cpu terrain": 24.0, "gpu scene": 1.0}


# ── the report ──────────────────────────────────────────────────────────────


def _flight(level, env, gpu, cpu, knob=None, value=None, p99=None, repeat=0):
    stats = lambda m, p: {"median": m, "mean": m, "p95": p, "p99": p, "max": p}  # noqa: E731
    return {
        "key": f"flight|{level}|{knob}|{env}|#{repeat}",
        "kind": "flight",
        "level": level,
        "knob": knob,
        "value": value,
        "env": env,
        "repeat": repeat,
        "summary": {
            "frames": 100,
            "wall": stats(max(gpu, cpu), p99 or max(gpu, cpu) * 1.5),
            "cpu": stats(cpu, cpu * 1.1),
            "gpu": stats(gpu, gpu * 1.1),
            "gpu_busy": stats(gpu, gpu * 1.1),
            "spans": {"terrain": stats(1.0, 2.0)},
            "passes": {"scene:cam": stats(gpu, gpu)},
            "spikes": {
                "count": 2,
                "threshold": 9.0,
                "worst": [
                    {
                        "wall": 20.0,
                        "cpu": 15.0,
                        "gpu": 5.0,
                        "over": {"cpu terrain": 9.0},
                    }
                ],
            },
        },
    }


def _result(tmp_path, name, gpu_scale=1.0, renderer="NVIDIA GeForce RTX 3070"):
    records = [
        {"format": 1, "kind": "header", "size": [1920, 1080], "cpus": 4},
        {"kind": "session", "machine": {"cpu": "x", "gpu": {"renderer": renderer}}},
        _flight("mid", "ring", 5.0 * gpu_scale, 4.0),
        _flight("low", "ring", 3.0 * gpu_scale, 3.0),
        _flight("mid", "ring", 4.0 * gpu_scale, 4.0, "clouds.march_steps", 16),
        {
            "kind": "load",
            "level": "mid",
            "knob": None,
            "ready": True,
            "built_s": 20.0,
            "ready_s": 50.0,
            "summary": {"wall": {"max": 90.0}},
            "long_frames": [
                {
                    "index": 3,
                    "wall": 90.0,
                    "cpu": 80.0,
                    "gpu": 5.0,
                    "spans": {"clouds": 70.0},
                    "passes": {"scene:cam": 4.0},
                }
            ],
        },
    ]
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def test_the_report_ranks_the_knobs_and_judges_the_presets(tmp_path):
    run = perf_report.read(_result(tmp_path, "a.jsonl"))
    assert perf_report.guess_profile(run).name == "rtx3070"
    (change,) = perf_report.knob_deltas(run)
    assert change["knob"] == "clouds.march_steps"
    assert change["mean"]["gpu"] == pytest.approx(-1.0)
    text = perf_report.report([run], [perf_report.PROFILES["rtx3070"]])
    assert "## Presets" in text and "## Levers" in text and "## Loading" in text
    # 4.3 ms of GPU budget on a 3070 (16.7 / 3.9): MID's 5.5 p95 fails,
    # LOW's 3.3 holds
    rows = {
        line.split("|")[1].strip(): line
        for line in text.splitlines()
        if line.startswith("| mid | ring") or line.startswith("| low | ring")
    }
    assert rows["mid"].rstrip().endswith("✗ GPU |")
    assert rows["low"].rstrip().endswith("✓ |")


def test_a_knob_is_compared_with_the_controls_round_it(tmp_path):
    """Drift: the preset's flight got slower through the session; the knob
    is measured against the controls just before and after it."""
    records = [
        {"format": 1, "kind": "header"},
        _flight("mid", "ring", 5.0, 4.0),
        _flight("mid", "ring", 6.0, 4.0, repeat=1),
        _flight("mid", "ring", 6.5, 4.0, "clouds.march_steps", 16),
        _flight("mid", "ring", 7.0, 4.0, repeat=2),
    ]
    path = tmp_path / "drift.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    run = perf_report.read(path)
    (change,) = perf_report.knob_deltas(run)
    assert change["mean"]["gpu"] == pytest.approx(0.0)  # 6.5 against 6 and 7
    assert perf_report.noise(run)["ring"]["gpu"] == pytest.approx(2.0)
    assert "Noise" in perf_report.report([run], [perf_report.PROFILES["rtx3070"]])


def test_two_files_give_the_machines_ratio(tmp_path):
    a = perf_report.read(_result(tmp_path, "a.jsonl"))
    b = perf_report.read(
        _result(tmp_path, "b.jsonl", gpu_scale=2.5, renderer="NVIDIA GeForce GTX 1070")
    )
    profiles = [perf_report.guess_profile(a), perf_report.guess_profile(b)]
    assert profiles[1].name == "gtx1070"
    text = perf_report.report([a, b], profiles)
    assert "GPU ratio" in text and "| ring | 2.50 | 1.00 |" in text
    # The 1070 does 1.35x the target's work, the 3070 2.5x the 1070's
    assert "should be GPU 3.38" in text


# ── the GPU timer and the staged textures ───────────────────────────────────


@pytest.fixture
def window(showbase):
    """The session's ShowBase with an offscreen window; skipped where none
    can be opened."""
    if showbase.win is None:
        try:
            showbase.openMainWindow(type="offscreen", size=(64, 64))
        except Exception as error:  # no GL context here
            pytest.skip(f"no offscreen window: {error}")
    if showbase.win is None:
        pytest.skip("no offscreen window")
    return showbase


def test_the_gpu_timer_times_each_region(window):
    from world_builder.perf.gpu_timer import LATENCY, GpuTimer

    timer = GpuTimer(window.graphicsEngine)
    if not timer.available:
        pytest.skip("no OpenGL timer queries")
    assert timer.attach() > 0
    assert timer.attach() == 0  # already timed
    try:
        frames = []
        for _ in range(LATENCY + 60):  # results come back when the GPU is done
            window.graphicsEngine.render_frame()
            frames += timer.take()
            if len(frames) >= 2:
                break
        assert frames
        numbers = [f.frame for f in frames]
        assert numbers == sorted(numbers)
        for frame in frames:
            assert frame.passes and frame.total_ms >= 0.0
            assert all(ms >= 0.0 for ms in frame.passes.values())
    finally:
        timer.detach()
    region = window.win.get_display_regions()[0]
    assert region.get_draw_callback() is None


@pytest.mark.parametrize("band_bytes", [2 << 20, 3 * 8 * 4 * 4])
def test_page_at_a_time_textures_match_the_whole_builds(band_bytes, monkeypatch):
    """Written a band of rows at a time (a whole face, or 3 rows: the last
    band shorter), the textures hold the cube as one write would."""
    from world_builder.clouds import weather

    monkeypatch.setattr(weather, "FILL_BAND_BYTES", band_bytes)
    rng = np.random.default_rng(1)
    for channels in (2, 3, 4):
        cube = rng.random((6, 8, 8, channels), dtype=np.float32)
        texture = weather.build_weather_texture(cube)
        image = np.frombuffer(bytes(texture.get_ram_image()), np.float32)
        if channels == 2:
            assert np.array_equal(image.reshape(cube.shape), cube)
            continue
        rgba = np.zeros((6, 8, 8, 4), np.float32)
        rgba[..., :channels] = cube
        assert np.array_equal(image.reshape(6, 8, 8, 4), rgba[..., [2, 1, 0, 3]])
    cube = rng.random((6, 8, 8, 4), dtype=np.float32)
    for build in (weather.build_coverage_texture, weather.build_high_wind_texture):
        image = np.frombuffer(bytes(build(cube).get_ram_image()), np.float32)
        assert np.array_equal(image.reshape(cube.shape), cube[..., [2, 1, 0, 3]])
