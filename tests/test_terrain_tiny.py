"""The tiny test planet (load_planet("tiny"))."""

from __future__ import annotations

import numpy as np

from world_builder.config import load_yaml
from world_builder.terrain import biomes
from world_builder.terrain.chart import dirs_from_latlon
from world_builder.terrain.cubesphere import grid_for
from world_builder.terrain.planet import Planet
from world_builder.world_file import WORLDS_PATH, load_planet, shipped_start

#: The tiny planet over its test forest, grass and desert.
TINY = load_planet("tiny")


def test_tiny_is_a_cloudless_20_km_planet():
    """The test planet is small and drawn without clouds (its body's are
    null); the others keep theirs."""
    spec = TINY
    assert spec.name == "tiny" and spec.radius_m == 20e3
    assert load_yaml(WORLDS_PATH / "tiny.yaml")["climate"]["weather"] is None
    for name in ("planet", "earth", "desert", "forest"):
        climate = load_yaml(WORLDS_PATH / f"{name}.yaml")["climate"]
        assert climate["weather"]["clouds"] is not None
    assert grid_for(spec.radius_m).max_level == 8


def test_forest_grass_and_desert_meet_near_the_start():
    """Within ~1.5 km of the planet's start, all three biomes are dominant
    somewhere, on low, gentle land."""
    spec = TINY
    planet = Planet(spec)
    lat0, lon0 = shipped_start("tiny")
    lat, lon = np.meshgrid(
        lat0 + np.linspace(-4, 4, 41),
        lon0 + np.linspace(-4, 4, 41),
    )
    dirs = dirs_from_latlon(lat.ravel(), lon.ravel())
    e, t, h = planet.sample_dirs(dirs, None, apply_stamps=False)
    w = biomes.weights(t, h, e, np.zeros_like(e), spec.has_ocean)
    dom = biomes.dominant(w)
    for biome in (biomes.FOREST, biomes.GRASS, biomes.DESERT):
        assert (dom == biome).mean() > 0.1, biomes.BIOMES[biome]
    assert e.min() > 0.0 and e.max() < 300.0
