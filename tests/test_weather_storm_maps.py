"""The weather's maps round a tropical cyclone (evaluated at the genus maps'
resolution: weather.synoptic_channels) and the seamless climate grid
(weather.sample_padded_cube)."""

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
    sample_cube,
    sample_padded_cube,
    storm_texels,
    synoptic_channels,
    synoptic_cube,
)
from world_builder.sky.starfield import padded_cube_directions
from world_builder.terrain.chart import dirs_from_latlon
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
    world = parse_world(WORLDS_PATH / "three_planets.yaml")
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
