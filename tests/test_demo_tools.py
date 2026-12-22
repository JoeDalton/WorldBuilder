"""frame_profile.py's bench scenes."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import frame_profile  # noqa: E402


def test_the_bench_scenes_are_the_world_simplified():
    """--scene bench-sea / bench-dry: the world's first planet with no
    vegetation and 600 m mountains, its sea kept or not; the rest as loaded."""
    from world_builder.world_file import parse_world

    path = frame_profile.DEFAULT_WORLD
    world = parse_world(path)
    for scene, ocean in frame_profile.BENCH_SCENES.items():
        bench_path = Path(frame_profile._bench_world(str(path), ocean))
        try:
            bench = parse_world(bench_path).bodies[0]
        finally:
            bench_path.unlink()
        spec = world.bodies[0].spec
        assert bench.spec.has_vegetation is False
        assert bench.spec.has_ocean is ocean
        assert (bench.ocean is not None) is ocean
        assert bench.spec.elevation.mountain_height_m == 600.0
        assert bench.spec.radius_m == spec.radius_m and bench.spec.seed == spec.seed
    assert set(frame_profile.BENCH_SCENES) == {"bench-sea", "bench-dry"}
    assert frame_profile.BENCH_POSES == ("ground", "bench_1500", "bench_10000")


def test_the_terrain_passes_are_the_cameras_bits():
    """--terrain-passes hides the terrain from one camera at a time: the
    view's camera (both its bits) and the sea's reflection."""
    from panda3d.core import BitMask32

    from world_builder import depth

    assert frame_profile.TERRAIN_PASSES == {
        "t_view": BitMask32.bit(depth.NEAR_BIT) | BitMask32.bit(depth.FAR_BIT),
        "t_refl": depth.REFLECTION_CAMERA_MASK,
    }


def test_the_pipelined_summary_is_median_and_p95_in_ms():
    """The pipelined frame: the median and 95th percentile of the free-running
    steps, seconds in, milliseconds out."""
    frame, p95 = frame_profile._summary([0.004] * 19 + [0.010])
    assert frame == 4.0
    assert abs(p95 - 4.3) < 1e-9


@pytest.mark.parametrize("platform, clip_control", [("linux", True), ("darwin", False)])
def test_the_window_asks_for_clip_control_but_on_macos(
    monkeypatch, platform, clip_control
):
    """The reversed camera's 0-1 depth (gl-depth-zero-to-one): every platform
    but macOS, whose OpenGL has none."""
    import tools

    loaded = []
    monkeypatch.setattr(tools, "loadPrcFileData", lambda _, text: loaded.append(text))
    monkeypatch.setattr(tools.sys, "platform", platform)
    tools.window_config("t", "64 64", True, vsync=False)
    assert ("gl-depth-zero-to-one #t" in loaded[0]) is clip_control


def test_set_overrides_one_knob_over_the_preset():
    import argparse

    import tools

    parser = argparse.ArgumentParser()
    tools.add_quality_arguments(parser)
    args = parser.parse_args(
        [
            "--quality",
            "ultra",
            "--set",
            "clouds.far_step_gain=2",
            "--set",
            "clouds.march_block=(4, 4)",
        ]
    )
    settings = tools.settings_from_args(args)
    assert settings.clouds.far_step_gain == 2.0
    assert settings.clouds.march_block == (4, 4)
    assert settings.clouds.march_steps == 128  # the preset's, untouched


def test_set_refuses_an_unknown_knob():
    import argparse

    import tools

    parser = argparse.ArgumentParser()
    tools.add_quality_arguments(parser)
    args = parser.parse_args(["--set", "clouds.no_such_knob=1"])
    with pytest.raises(SystemExit):
        tools.settings_from_args(args)


@pytest.mark.parametrize(
    "item",
    ["clouds.with_value=3", "clouds.march_steps=abc", "clouds.genera=nowhere"],
)
def test_set_refuses_what_it_would_not_apply(item):
    """A typo must not measure the preset as if it were the change."""
    import argparse

    import tools

    parser = argparse.ArgumentParser()
    tools.add_quality_arguments(parser)
    args = parser.parse_args(["--set", item])
    with pytest.raises(SystemExit):
        tools.settings_from_args(args)


def test_set_takes_a_choice_label():
    import argparse

    import tools

    parser = argparse.ArgumentParser()
    tools.add_quality_arguments(parser)
    args = parser.parse_args(["--set", "clouds.march_block=Half"])
    assert tools.settings_from_args(args).clouds.march_block == (2, 2)


def test_b_cycles_the_clouds_through_the_presets_and_those_before():
    import demo_world
    from world_builder.settings import WorldSettings

    names = [name for name, _, _ in demo_world.CLOUD_CANDIDATES]
    assert names == ["low", "mid", "high", "ultra", "low-", "mid-", "high-", "ultra-"]
    base = WorldSettings.preset("high")
    today = demo_world.cloud_candidate(base, names.index("ultra"))
    assert today.clouds == WorldSettings.preset("ultra").clouds
    before = demo_world.cloud_candidate(base, names.index("ultra-")).clouds
    assert (before.march_block, before.march_steps, before.march_scale) == (
        (2, 2),
        96,
        1.5,
    )
    assert before.genera == WorldSettings.preset("ultra").clouds.genera
    assert demo_world.cloud_candidate(base, 0).terrain == base.terrain


def test_the_presets_are_the_sweeps():
    """performance.md §51's proposals: (block, steps, lighting)."""
    from world_builder.settings import WorldSettings

    got = {
        level: (c.march_block, c.march_steps, c.march_scale)
        for level in ("low", "mid", "high", "ultra")
        for c in [WorldSettings.preset(level).clouds]
    }
    assert got == {
        "low": ((4, 4), 32, 1.0),
        "mid": ((4, 4), 64, 1.0),
        "high": ((4, 2), 96, 1.5),
        "ultra": ((4, 2), 128, 1.5),
    }


def test_terrain_shots_refuses_both_suns():
    """--sun and --world-sun both set the "at" pose's sun: one or the other."""
    script = Path(__file__).parent.parent / "scripts" / "terrain_shots.py"
    run = subprocess.run(
        [sys.executable, str(script), "--sun", "10", "20", "--world-sun"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 2
    assert "not allowed with argument" in run.stderr


def _stand_in_demo(names):
    """A demo with a cloudy body per name, the parts' hooks recorded."""
    from types import SimpleNamespace as NS

    calls = []

    def body(name):
        clouds = NS(
            volume=NS(
                high_genera=(),
                detach=lambda: calls.append(("detach", name)),
            ),
            set_visible=lambda v: calls.append(("visible", name, v)),
            set_genus_visible=lambda *a: None,
            _camera=("app", "depth"),
            use_depth_camera=lambda *a: calls.append(("attach", name)),
        )
        return NS(
            name=name,
            terrain=NS(root=NS(hide=lambda *a: None, show=lambda *a: None)),
            ocean=None,
            clouds=clouds,
            cloud_light=NS(set_tile=lambda n: calls.append(("tile", name, n))),
            cloud_maps=NS(set_size=lambda n: calls.append(("maps", name, n))),
        )

    shadows = NS(cloud_light_size=64, cloud_map_size=512)
    world = NS(
        fields=[],
        sky=None,
        atmospheres=NS(),
        settings=NS(shadows=shadows),
    )
    return NS(world=NS(world=world), planets=[body(n) for n in names]), calls


def test_parts_per_body():
    """Each cloudy body gets ``clouds:<name>`` (its clouds hidden) and
    ``free:<name>`` (its march, light volume and shadow maps freed, then put
    back)."""
    demo, calls = _stand_in_demo(["planet", "ice"])
    parts = frame_profile._parts(demo)
    for name in ("clouds:planet", "clouds:ice", "free:planet", "free:ice"):
        assert name in parts
    off, on = parts["free:ice"]
    off()
    assert calls == [("detach", "ice"), ("tile", "ice", 0), ("maps", "ice", 0)]
    calls.clear()
    on()
    assert calls == [("attach", "ice"), ("tile", "ice", 64), ("maps", "ice", 512)]
    calls.clear()
    parts["clouds:planet"][0]()
    assert calls == [("visible", "planet", False)]


def test_space_poses_name_bodies():
    """SPACE_POSES: (lat, lon, altitude, heading, pitch, body index) over the
    solar system's bodies."""
    from world_builder.world_file import parse_world

    bodies = parse_world(frame_profile.DEFAULT_WORLD).bodies
    count = sum(1 for b in bodies if b.spec is not None and not b.star)
    assert set(frame_profile.SPACE_POSES) >= {
        "moon_planet",
        "between",
        "ice_orbit",
        "planet_orbit",
    }
    for name, pose in frame_profile.SPACE_POSES.items():
        assert len(pose) == 6, name
        assert isinstance(pose[5], int) and 0 <= pose[5] < count, name


def test_look_at_is_the_direction_in_the_tangent_frame():
    """``tools.look_at``: heading counter-clockwise from north, pitch up."""
    from types import SimpleNamespace as NS

    import numpy as np

    import tools

    body = NS(position=np.zeros(3), radius=1000.0)
    # over (0, 0): up is +x, east +y, north +z
    eye = np.array([1000.0, 0.0, 0.0])
    heading, pitch = tools.look_at(body, 0.0, 0.0, 0.0, eye + [0.0, 0.0, 50.0])
    assert abs(heading) < 1e-6 and abs(pitch) < 1e-6
    heading, pitch = tools.look_at(body, 0.0, 0.0, 0.0, eye + [0.0, -50.0, 0.0])
    assert abs(heading - 90.0) < 1e-6 and abs(pitch) < 1e-6
    heading, pitch = tools.look_at(body, 0.0, 0.0, 0.0, np.zeros(3))
    assert abs(pitch + 90.0) < 1e-6


def test_terrain_shots_forces_a_cloud_tier():
    """--cloud-tier near|far forces the named body's clouds (default: the
    home planet's) through World.force_cloud_tier, by its index in the
    world's bodies; no flag forces nothing."""
    from types import SimpleNamespace as NS

    import terrain_shots

    calls = []
    planet, star, ice = NS(name="planet"), NS(name="sun"), NS(name="ice")
    world = NS(
        bodies=[star, planet, ice],
        force_cloud_tier=lambda i, near: calls.append((i, near)),
    )
    demo = NS(world=NS(world=world), home=planet, planets=[planet, ice])
    terrain_shots.force_cloud_tier(demo, None, None)
    assert calls == []
    terrain_shots.force_cloud_tier(demo, "far", None)
    terrain_shots.force_cloud_tier(demo, "near", "ice")
    assert calls == [(1, False), (2, True)]


def test_terrain_shots_cloud_tier_is_near_or_far():
    script = Path(__file__).parent.parent / "scripts" / "terrain_shots.py"
    run = subprocess.run(
        [sys.executable, str(script), "--cloud-tier", "middle"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 2
    assert "invalid choice" in run.stderr


def test_free_part_leaves_a_far_body_freed():
    """``free:<body>`` on a body the tiers made far (its decks drawn, its
    march, light volume and maps already freed): putting it back must not
    make its light volume and maps again (nor build its march: attach does
    not for a far body)."""
    demo, calls = _stand_in_demo(["planet", "ice"])
    demo.planets[1].clouds.tier = "far"
    off, on = frame_profile._parts(demo)["free:ice"]
    off()
    calls.clear()
    on()
    assert calls == [("attach", "ice")]


def test_transfer_flight_goes_to_the_other_body_and_back():
    """perf_flights' ``handover``: from over one body to over another along
    the line between them and back, the distance changing by a constant
    factor a second (the clouds' footprint too), looking at the first body
    all along (its clouds' handovers in view)."""
    from types import SimpleNamespace as NS

    import numpy as np
    import perf_flights

    env = perf_flights.ENVIRONMENTS["handover"]
    assert isinstance(env, perf_flights.TransferFlight)
    a = NS(name=env.body, position=np.zeros(3), radius=600e3)
    b = NS(name=env.to, position=np.array([0.0, 2.0e7, 0.0]), radius=200e3)
    bodies = {a.name: a, b.name: b}
    demo = NS(world=NS(world=NS(body=bodies.__getitem__)), cam_world=None)
    path = perf_flights.Path(demo, env)
    half = env.seconds / 2

    def at(t):
        path.place(t)
        return np.asarray(demo.cam_world, dtype=np.float64)

    start, turn, end = at(0.0), at(half), at(env.seconds)
    assert np.allclose(start, [0.0, a.radius + env.start_m, 0.0])
    assert np.allclose(turn, [0.0, 2.0e7 - b.radius - env.turn_m, 0.0])
    assert np.allclose(end, start)
    # out and back mirror each other; the distance a geometric ramp
    assert np.allclose(at(0.3 * half), at(env.seconds - 0.3 * half))
    d = [np.linalg.norm(at(t)) for t in (0.0, 0.25 * half, 0.5 * half)]
    assert d[1] / d[0] == pytest.approx(d[2] / d[1])
    # looking at the first body: the camera's forward (its +Y) toward it
    at(0.4 * half)
    from panda3d.core import LVector3f

    forward = np.array(demo._orientation.xform(LVector3f(0.0, 1.0, 0.0)))
    assert np.allclose(forward, [0.0, -1.0, 0.0], atol=1e-5)
    sun = perf_flights.Path(demo, env).sun()
    assert sun @ [0.0, 1.0, 0.0] == pytest.approx(np.sin(np.radians(env.sun[1])))


def test_vram_reading_lets_go_of_the_timed_regions_first():
    """``_vram_mb`` detaches the GPU timer before it reads: the timer's draw
    callbacks keep every region it timed alive, so a body the tiers freed
    since (its passes gone) would still count."""
    from types import SimpleNamespace as NS

    calls = []

    def frames(*args):  # the reading comes in a timed frame
        if "read" in calls:
            timer.vram_kb = (8 * 1024 * 1024, 6 * 1024 * 1024)

    timer = NS(
        detach=lambda: calls.append("detach"),
        attach=lambda: calls.append("attach"),
        read_vram=lambda: calls.append("read"),
        vram_kb=None,
    )
    used = frame_profile._vram_mb(None, timer, None, frames)
    assert calls.index("detach") < calls.index("attach")
    assert calls[0] == "detach"
    assert used == 2048.0
