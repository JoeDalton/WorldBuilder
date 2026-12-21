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
