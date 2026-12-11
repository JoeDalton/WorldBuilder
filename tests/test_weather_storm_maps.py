"""The weather's maps round a tropical cyclone (evaluated at the genus maps'
resolution: weather.synoptic_channels) and the seamless climate grid
(utils.cube_map.sample_padded_cube)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from world_builder.climate import weather_spec
from world_builder.clouds.synoptic.presets import Preset, WeatherPin
from world_builder.clouds.weather import (
    SYNOPTIC_CHANNELS,
    _gridded_climate,
    genus_fields,
    storm_texels,
    synoptic_channels,
    synoptic_cube,
    texel_footprint,
)
from world_builder.utils.chart import dirs_from_latlon
from world_builder.utils.cube_map import (
    padded_cube_directions,
    sample_cube,
    sample_padded_cube,
)
from world_builder.world_file import WORLDS_PATH, parse_world

#: Open, warm sea on the shipped planet (planet.yaml): a hurricane may live
#: there.
STORM = (15.0, 51.0)


def _smooth(d: np.ndarray) -> np.ndarray:
    return np.sin(3.0 * d[..., 0]) + np.cos(2.0 * d[..., 1] * d[..., 2])


def test_padded_cube_is_seamless():
    """Moving a hair's breadth never jumps, across the faces' seams and
    corners too, and the lookup stays close to the field."""
    size = 8
    cube = _smooth(padded_cube_directions(size))
    rng = np.random.default_rng(1)
    p = rng.normal(size=(40000, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    # Half of them pushed onto the faces' edges.
    half = len(p) // 2
    on_face = p[:half] / np.abs(p[:half]).max(axis=1, keepdims=True)
    minor = (np.abs(on_face).argmax(axis=1) + 1) % 3
    rows = np.arange(half)
    on_face[rows, minor] = np.sign(on_face[rows, minor])
    p[:half] = on_face / np.linalg.norm(on_face, axis=1, keepdims=True)
    q = p + rng.normal(size=p.shape) * 1e-6
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    a, b = sample_padded_cube(cube, p), sample_padded_cube(cube, q)
    assert np.abs(a - b).max() < 1e-3
    assert np.abs(a - _smooth(p)).max() < 0.15


@pytest.fixture(scope="module")
def stormy():
    world = parse_world(WORLDS_PATH / "solar_system.yaml")
    look = next(b for b in world.bodies if b.name == "planet")
    spec = weather_spec(look.climate, look.spec)
    return replace(spec, pins=(WeatherPin(*STORM, Preset.HURRICANE),))


def test_storm_texels_evaluated_directly(stormy):
    """Round the storm the channels are the weather's own at each direction
    (finer than the cube's texels: the eye stays clear); elsewhere the cube's."""
    lat = STORM[0] + np.linspace(-12.0, 12.0, 121)  # 1 degree: 10.5 km
    dirs = dirs_from_latlon(lat, np.full_like(lat, STORM[1]))
    names = ("convective", "depth", "cirrostratus")
    got = synoptic_channels(stormy, dirs, names)
    idx = storm_texels(stormy, dirs)
    assert 0 < len(idx) < len(dirs)
    direct = genus_fields(stormy, dirs[idx], None, _gridded_climate(stormy))
    np.testing.assert_allclose(got[idx, 0], direct.convective)
    np.testing.assert_allclose(got[idx, 1], direct.depth)
    np.testing.assert_allclose(got[idx, 2], direct.layers["cirrostratus"])
    rest = np.setdiff1d(np.arange(len(dirs)), idx)
    picks = [SYNOPTIC_CHANNELS.index(n) for n in names]
    np.testing.assert_allclose(
        got[rest], sample_cube(synoptic_cube(stormy)[..., picks], dirs[rest]), atol=1e-6
    )
    eye = synoptic_channels(stormy, dirs_from_latlon(*STORM), ("convective",))
    assert eye[0, 0] < 0.1


def _texel_error(values: np.ndarray, per_texel: int) -> np.ndarray:
    """The most a lookup interpolating between texel-spaced samples of
    *values* (each column a channel along a line, *per_texel* samples a
    texel) misses them by, over the texel grid's every phase."""
    x = np.arange(len(values), dtype=np.float64)
    worst = np.zeros(values.shape[1])
    for phase in range(per_texel):
        knots = np.arange(phase, len(values), per_texel)
        span = slice(knots[0], knots[-1])
        for c in range(values.shape[1]):
            rebuilt = np.interp(x, x[knots], values[knots, c])
            worst[c] = max(worst[c], np.abs(rebuilt - values[:, c])[span].max())
    return worst


def test_storm_texels_are_prefiltered_to_the_maps_texels(stormy):
    """Evaluated for a cube of texels *footprint* wide, the storm's pattern
    is averaged over a texel's footprint first: interpolated between its
    texels it is what it is between them (no detail finer than they hold:
    a bilinear lookup draws an edge sharper than a texel as a staircase
    along them, the storm's edges from orbit); the eye stays clear."""
    from world_builder.clouds.genera import GENUS_SIZE

    radius = stormy.planet.radius_m
    texel = texel_footprint(GENUS_SIZE)
    centre = dirs_from_latlon(*STORM)[0]
    east = np.cross([0.0, 0.0, 1.0], centre)
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    s = np.arange(-60e3, 60e3, 0.1 * texel * radius) / radius
    names = ("convective", "depth", "cirrostratus")
    for axis in (east, north, (east + north) / np.sqrt(2.0)):
        d = centre + s[:, None] * axis
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        sharp = synoptic_channels(stormy, d, names)
        got = synoptic_channels(stormy, d, names, footprint=texel)
        assert np.all(_texel_error(got, 10) < 0.12), _texel_error(got, 10)
        assert _texel_error(sharp, 10)[0] > 0.3  # unfiltered: the staircase
        eye = np.abs(s) < 1e3 / radius
        assert got[eye, 0].max() < 0.1
