"""
Rivers (world_builder.terrain.rivers): traced downhill once on the resolved
spec, their channels carved, their surface carried by the chunks' vertices
(native and numpy alike); lava rivers and lakes from a volcano's crater.
"""

import pickle
from dataclasses import replace

import numpy as np
import pytest

from world_builder.config import ConfigError, from_config, to_config
from world_builder.terrain.chart import dirs_from_latlon
from world_builder.terrain.planet import Planet
from world_builder.terrain.rivers import (
    DRY,
    PAINT_M,
    Liquids,
    River,
    carve,
    liquid_flow,
    liquid_surface,
)
from world_builder.terrain.volcanoes import VolcanoKind
from world_builder.world_file import load_planet

#: A water river high on the earthlike planet's land at its shipped start
RIVER = River(42.3, 10.2, 120.0, 6.0, 60000.0, 100.0, 1500.0)


@pytest.fixture(scope="module")
def wet() -> Planet:
    spec = replace(load_planet("earthlike"), rivers=(RIVER,))
    return Planet(spec)


@pytest.fixture(scope="module")
def volcanic() -> Planet:
    return Planet(load_planet("volcanic"))


def test_a_river_runs_downhill_and_never_rises(wet):
    (path,) = wet.spec.river_paths.rivers
    points, surface = path.arrays()
    assert len(points) > 10
    assert np.all(np.diff(surface) <= 0.0)
    # Each a step apart
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1) * wet.spec.radius_m
    assert np.allclose(steps, RIVER.step_m, rtol=0.02)
    assert (len(points) - 1) * RIVER.step_m <= RIVER.max_length_m


def test_the_trace_is_part_of_the_resolved_spec_and_pickles(wet):
    spec = wet.spec
    assert spec.river_paths
    again = pickle.loads(pickle.dumps(spec))
    assert again == spec
    a, _ = again.river_paths.rivers[0].arrays()
    b, _ = spec.river_paths.rivers[0].arrays()
    assert np.array_equal(a, b)
    # Not traced again: resolving a resolved spec is itself
    assert spec.resolved() is spec


def test_the_channel_is_carved_with_banks_above_its_surface(wet):
    (path,) = wet.spec.river_paths.rivers
    points, surface = path.arrays()
    k = len(points) // 2
    d, level = points[k], surface[k]
    ahead = points[k + 1] - d
    across = np.cross(d, ahead)
    across /= np.linalg.norm(across)
    offsets = np.linspace(-4.0, 4.0, 81) * 0.5 * path.width_m / wet.spec.radius_m
    dirs = d + offsets[:, None] * across
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    plain = Planet(replace(wet.spec, river_paths=Liquids()))
    before, _, _ = plain.sample_dirs(dirs)
    after, _, _ = wet.sample_dirs(dirs)
    centre = np.abs(offsets).argmin()
    assert after[centre] == pytest.approx(level - path.depth_m, abs=1.0)
    assert np.all(after <= before + 1e-6)  # only cut
    far = np.abs(offsets) * wet.spec.radius_m > 3.0 * 0.5 * path.width_m
    assert np.allclose(after[far], before[far])
    # The surface covers the bed, not the banks
    liquid = liquid_surface(wet.spec.river_paths, dirs, after, wet.spec.radius_m, None)
    inside = np.abs(offsets) * wet.spec.radius_m < 0.45 * path.width_m
    assert np.all(liquid[inside] >= after[inside])
    assert np.all(liquid[far] == DRY)
    # Its banks carry its level, under their ground: the mesh finds the
    # shore between a wet vertex and a dry one
    half = 0.5 * path.width_m
    across = np.abs(offsets) * wet.spec.radius_m
    bank = (across > 1.05 * half) & (across < 2.9 * half)
    assert bank.any()
    assert np.all(liquid[bank] > DRY)
    assert np.all(liquid[bank] < after[bank])
    assert np.all(liquid[bank] <= level + 1e-6)


def test_a_coarse_mesh_paints_the_river_it_cannot_carve(wet):
    (path,) = wet.spec.river_paths.rivers
    points, _ = path.arrays()
    d = points[len(points) // 2][None, :]
    coarse = 20.0 * path.width_m
    ground, _, _ = wet.sample_dirs(d, min_wavelength=coarse)
    plain = Planet(replace(wet.spec, river_paths=Liquids()))
    uncut, _, _ = plain.sample_dirs(d, min_wavelength=coarse)
    assert ground[0] == pytest.approx(uncut[0])  # no carve that coarse
    liquid = liquid_surface(wet.spec.river_paths, d, ground, wet.spec.radius_m, coarse)
    assert liquid[0] >= ground[0] + PAINT_M - 1e-9


def test_a_lava_river_volcano_has_a_lake_and_a_river(volcanic):
    """An active volcano's crater holds lava well under its rim (an inner
    wall of rock above it); a lava river volcano's river leaves by its flank,
    from under the lake's level (seeping out through the cone)."""
    liquids = volcanic.spec.river_paths
    kinds = (VolcanoKind.LAVA_RIVER, VolcanoKind.ERUPTING)
    active = [v for v in volcanic.spec.volcanoes if v.kind in kinds]
    sources = [v for v in active if v.kind is VolcanoKind.LAVA_RIVER]
    assert len(liquids.lakes) == len(active)
    assert len(liquids.rivers) == len(sources)
    for volcano, lake in zip(active, liquids.lakes, strict=True):
        index = volcanic.spec.volcanoes.index(volcano)
        floor = volcanic.volcano_base(index) + volcano.floor_height_m
        rim = volcanic.volcano_base(index) + volcano.rim_height_m
        assert floor < lake.surface_m < rim - 0.4 * volcano.crater_depth_m
    river_lakes = [liquids.lakes[active.index(v)] for v in sources]
    for volcano, lake, path in zip(sources, river_lakes, liquids.rivers, strict=True):
        points, surface = path.arrays()
        assert surface[0] < lake.surface_m
        out = np.degrees(np.arccos(np.clip(points[0] @ volcano.centre, -1, 1)))
        out *= np.pi / 180.0 * volcanic.spec.radius_m
        assert out > 1.05 * volcano.crater_radius_m  # the flank, not the rim
        assert np.all(np.diff(surface) <= 0.0)
    # One runs into the lava sea: its surface ends at sea level
    assert any(path.arrays()[1][-1] == 0.0 for path in liquids.rivers)
    # The lake fills its crater
    centre = np.array(liquids.lakes[0].centre)[None, :]
    ground, _, _ = volcanic.sample_dirs(centre)
    liquid = liquid_surface(liquids, centre, ground, volcanic.spec.radius_m, None)
    assert liquid[0] == liquids.lakes[0].surface_m


def test_rivers_are_optional_in_a_file_and_read_back():
    spec = replace(load_planet("earthlike"), rivers=(RIVER,))
    config = to_config(spec)
    assert config["rivers"][0]["width_m"] == RIVER.width_m
    assert "river_paths" not in config
    assert from_config(type(spec), config) == spec
    assert "rivers" not in to_config(load_planet("earthlike"))
    config["rivers"][0].pop("step_m")
    with pytest.raises(ConfigError, match="step_m: is required"):
        from_config(type(spec), config)
    config["rivers"][0]["step_m"] = 1.0
    config["rivers"][0]["river_paths"] = None
    with pytest.raises(ConfigError, match="unknown keys"):
        from_config(type(spec), config)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"width_m": 0.0}, "width_m"),
        ({"step_m": 1e6}, "step_m"),
        ({"max_cut_m": -1.0}, "max_cut_m"),
        ({"lat_deg": -95.0}, "lat_deg"),
    ],
)
def test_a_bad_river_says_what(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(RIVER, **changes)


def test_a_river_chunk_packs_the_same_natively(volcanic, monkeypatch):
    """chunk.c packs a river's surface and lifts the box as numpy does."""
    from world_builder.terrain import noise
    from world_builder.terrain.chunkgen import generate_chunk, planet_for

    if noise.native_library() is None:
        pytest.skip("the native library is not built")
    spec = volcanic.spec
    planet = planet_for(spec)
    points, _ = spec.river_paths.rivers[0].arrays()
    d = points[len(points) // 2]
    level = 2
    face, i, j, _, _ = planet.grid.locate(d[None, :], level)
    key = (level, int(face[0]), int(i[0]), int(j[0]))
    chunk = generate_chunk(spec, key)
    wet = chunk.vertices()["liquid"] > DRY
    assert wet.any()
    # The geometry in numpy (the noise stays native: the same heights)
    from world_builder.terrain import chunkgen

    monkeypatch.setattr(chunkgen, "native_library", lambda: None)
    expected = generate_chunk(spec, key)
    got, want = chunk.vertices(), expected.vertices()
    np.testing.assert_allclose(got["liquid"], want["liquid"], atol=1e-3)
    np.testing.assert_array_equal(got["flow"], want["flow"])
    assert (got["flow"][wet, :3] != 128).any()  # the river's current
    np.testing.assert_allclose(got["vertex"], want["vertex"], atol=1e-3)
    np.testing.assert_allclose(chunk.aabb_min, expected.aabb_min, atol=1e-3)
    np.testing.assert_allclose(chunk.aabb_max, expected.aabb_max, atol=1e-3)


def test_a_river_flows_down_its_path_and_is_still_at_its_ends(volcanic):
    """The flow runs down the path, tangent to the ground, at most 1; it
    fades in from the source and out to the mouth (where the still sea and
    the lakes take over without a seam)."""
    liquids = volcanic.spec.river_paths
    radius = volcanic.spec.radius_m
    path = max(liquids.rivers, key=lambda p: len(p.points))
    points, _ = path.arrays()
    ground, _, _ = volcanic.sample_dirs(points)
    flow = liquid_flow(liquids, points, ground, radius, None)
    speed = np.linalg.norm(flow, axis=1)
    assert np.all(speed <= 1.0 + 1e-9)
    assert np.allclose(np.einsum("ij,ij->i", flow, points), 0.0, atol=1e-9)
    middle = len(points) // 2
    down = points[middle + 1] - points[middle - 1]
    assert flow[middle] @ down > 0.0 and speed[middle] > 0.3
    assert speed[0] == pytest.approx(0.0, abs=1e-9)
    assert speed[-1] == pytest.approx(0.0, abs=1e-9)
    # Its lakes are still; and so is the dry ground
    for lake in liquids.lakes:
        centre = np.array(lake.centre)[None, :]
        here, _, _ = volcanic.sample_dirs(centre)
        assert not liquid_flow(liquids, centre, here, radius, None).any()
    far = dirs_from_latlon(60.0, -100.0)
    assert not liquid_flow(liquids, far, np.zeros(1), radius, None).any()


def test_rivers_cost_nothing_without_any():
    planet = Planet(load_planet("earthlike"))
    assert not planet.spec.river_paths
    grid = planet.grid
    sample = planet.sample_face_grid(2, np.arange(0, 64, 8), np.arange(0, 64, 8), 8)
    assert sample.liquid is None
    d = dirs_from_latlon(42.0, 10.0)
    assert np.array_equal(
        carve(planet.spec.river_paths, d, np.zeros(1), 6e5, None), np.zeros(1)
    )
    del grid
