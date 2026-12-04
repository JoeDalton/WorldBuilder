"""
The lava's light on what is round it (world_builder.ocean.lava_light,
lava_light.glsl, cloud_shading.glsl's lavaUnderglow): the bake of the share
of lava round each direction, the light's colour, and the shaders that read
them.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from world_builder.clouds.weather import sample_cube
from world_builder.magma import LUMINANCE
from world_builder.ocean.lava_light import (
    LIGHT_LEVELS,
    LavaGlow,
    lava_light_colour,
    lava_share_cube,
    texel_m,
)
from world_builder.sky.starfield import cube_directions
from world_builder.terrain.rivers import Lake
from world_builder.terrain.volcanoes import VolcanoKind
from world_builder.world_file import WORLDS_PATH, load_planet, parse_world

SRC = Path(__file__).resolve().parents[1] / "src" / "world_builder"
SIZE = 64  # a coarse bake: quick, the same code


@pytest.fixture(scope="module")
def volcanic():
    return load_planet("volcanic").resolved()


@pytest.fixture(scope="module")
def shares(volcanic):
    return lava_share_cube(volcanic, SIZE)


def _solid_angles(size):
    """Each texel's share of the sphere (as the cube's texels are not equal)."""
    c = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    tc, sc = np.meshgrid(c, c, indexing="ij")
    area = (1.0 + sc**2 + tc**2) ** -1.5
    return np.broadcast_to(area / area.sum() / 6.0, (6, size, size))


def test_the_shares_are_the_sea_s_at_every_level(volcanic, shares):
    assert shares.shape == (6, SIZE, SIZE, LIGHT_LEVELS)
    assert shares.min() >= 0.0 and shares.max() <= 1.0
    weights = _solid_angles(SIZE)
    means = [(shares[..., k] * weights).sum() for k in range(LIGHT_LEVELS)]
    # The sea's share of the sphere (the rivers and lakes a speck), and the
    # blur keeps it level by level
    planet = volcanic.evaluator()
    dirs = cube_directions(SIZE).reshape(-1, 3)
    sea = (
        planet.sample_dirs(dirs, min_wavelength=texel_m(volcanic.radius_m, SIZE))[0]
        < 0.0
    )
    assert means[0] == pytest.approx((sea * weights.reshape(-1)).sum(), abs=0.02)
    assert np.ptp(means) < 0.01


def test_the_wider_levels_are_smoother(shares):
    rough = [
        np.abs(np.diff(shares[..., k], axis=2)).mean() for k in range(LIGHT_LEVELS)
    ]
    assert rough == sorted(rough, reverse=True)
    assert rough[-1] < 0.5 * rough[0]


def test_the_blur_has_no_seam_at_the_faces_edges(shares):
    """Just either side of an edge (+x's with +y) each level reads nearly
    the same: no more apart than neighbouring texels within a face."""
    t = np.linspace(-0.9, 0.9, 40)
    eps = 1e-3
    on_x = np.stack([np.ones_like(t), np.full_like(t, 1.0 - eps), t], -1)
    on_y = np.stack([np.full_like(t, 1.0 - eps), np.ones_like(t), t], -1)
    for k in range(LIGHT_LEVELS):
        level = shares[..., k]
        across = np.abs(sample_cube(level, on_x) - sample_cube(level, on_y)).max()
        within = np.abs(np.diff(level, axis=1)).max()
        assert across <= within + 1e-3


def test_a_crater_lake_lights_round_it(volcanic):
    """Each lake adds its area to the share round it; the erupting
    volcanoes' craters add nothing (their vent lights the pyrocumulus in
    the shader)."""
    lakes = volcanic.river_paths.lakes
    assert lakes
    none = replace(
        volcanic, river_paths=replace(volcanic.river_paths, lakes=(), rivers=())
    )
    big = Lake(lakes[0].centre, 3000.0, lakes[0].surface_m)
    one = replace(
        volcanic, river_paths=replace(volcanic.river_paths, lakes=(big,), rivers=())
    )
    at = np.asarray(big.centre)[None]
    added = sample_cube(lava_share_cube(one, SIZE), at) - sample_cube(
        lava_share_cube(none, SIZE), at
    )
    assert (added > 0.0).all()
    erupting = [v for v in volcanic.volcanoes if v.kind is VolcanoKind.ERUPTING]
    assert erupting
    at = np.asarray(erupting[0].centre)[None]
    assert sample_cube(lava_share_cube(none, SIZE), at)[0, 0] < 0.05


def test_the_light_is_the_lava_s_far_hue_at_its_gain():
    world = parse_world(WORLDS_PATH / "solar_system.yaml")
    body = next(b for b in world.bodies if b.lava is not None)
    colour = lava_light_colour(body.lava, body.spec.radius_m, body.exposure)
    assert colour @ LUMINANCE == pytest.approx(body.lava.emission_gain)
    r, g, b = colour
    assert r > g > b > 0.0  # orange, as the lava looks from afar
    assert body.lava.glow is not None


def test_a_bad_glow_says_what():
    for changes, name in (
        ({"cloud_gain": -1.0}, "cloud_gain"),
        ({"ground_gain": -0.5}, "ground_gain"),
    ):
        with pytest.raises(ValueError, match=name):
            replace(LavaGlow(0.5, 2.5), **changes)


def test_the_shaders_read_the_light():
    shading = (SRC / "clouds" / "shaders" / "cloud_shading.glsl").read_text()
    assert '#pragma include "../../shaders/lava_light.glsl"' in shading
    assert "+ lavaUnderglow(p, local)" in shading
    terrain = (SRC / "terrain" / "shaders" / "terrain_frag.glsl").read_text()
    lava_block = terrain.split("#ifdef LAVA", 1)[1].split("#endif", 1)[0]
    assert "lava_light.glsl" in lava_block
    assert "lavaShare(vPlanetPos" in terrain
