"""
Volcanoes pinned on a planet (world_builder.terrain.volcanoes): the cone,
its crater and rim, levelled ground, the levels of detail, the height
bounds, and the spec's volcanoes in a world file.
"""

from dataclasses import replace

import numpy as np
import pytest

from world_builder.config import ConfigError, from_config, to_config
from world_builder.terrain.planet import PLANET_HEIGHT_BOUNDS, Planet
from world_builder.terrain.volcanoes import (
    DETAIL_GAIN,
    Volcano,
    VolcanoKind,
    volcano_relief,
)
from world_builder.world_file import load_planet

VOLCANO = Volcano(10.0, 20.0, 9000.0, 2800.0, 700.0, 220.0, VolcanoKind.DORMANT)
RADIUS = 600e3


def _ray(volcano: Volcano, xs: np.ndarray, radius: float = RADIUS) -> np.ndarray:
    """Directions from the volcano's centre eastward, *xs* base radii out."""
    centre = volcano.centre
    east = np.cross((0.0, 0.0, 1.0), centre)
    east /= np.linalg.norm(east)
    angle = np.asarray(xs) * volcano.base_radius_m / radius
    return np.cos(angle)[:, None] * centre + np.sin(angle)[:, None] * east


@pytest.fixture(scope="module")
def planet() -> Planet:
    spec = replace(load_planet("earthlike"), volcanoes=(VOLCANO,))
    return Planet(spec)


def test_a_cone_on_flat_ground_has_its_crater_and_rim():
    xs = np.linspace(0.0, 1.2, 241)
    flat = np.full(len(xs), 100.0)
    h = volcano_relief(VOLCANO, _ray(VOLCANO, xs), flat, 100.0, RADIUS, 1, None)
    crater_x = VOLCANO.crater_radius_m / VOLCANO.base_radius_m
    inside = xs < 0.8 * crater_x
    # The floor at the centre, the crater's depth under the cone's edge
    assert h[0] == pytest.approx(100.0 + VOLCANO.floor_height_m, abs=1.0)
    assert h[inside].min() == pytest.approx(h[0], abs=1.0)
    # The rim is the highest point, about where the crater ends
    top = np.argmax(h)
    assert abs(xs[top] - crater_x) < 0.03
    assert h[top] == pytest.approx(100.0 + VOLCANO.rim_height_m, rel=0.05)
    # Down the flanks to the ground, which is untouched past the base
    flank = (xs > 1.5 * crater_x) & (xs < 1.0)
    assert np.all(np.diff(h[flank]) < 1.0)
    assert np.allclose(
        h[xs > 1.0 + VOLCANO.outline_irregularity], 100.0
    )  # its widest outline


def test_the_ground_under_it_is_levelled_to_its_centre_s():
    xs = np.linspace(0.0, 1.0, 50)
    rough = 100.0 + 500.0 * np.sin(40.0 * xs)
    h = volcano_relief(VOLCANO, _ray(VOLCANO, xs), rough, 100.0, RADIUS, 1, None)
    smooth = volcano_relief(
        VOLCANO, _ray(VOLCANO, xs), np.full(50, 100.0), 100.0, RADIUS, 1, None
    )
    inner = xs < 0.5
    assert np.allclose(h[inner], smooth[inner])


def test_a_crater_the_mesh_cannot_carry_fades_out():
    xs = np.linspace(0.0, 0.2, 41)
    flat = np.zeros(len(xs))
    fine = volcano_relief(VOLCANO, _ray(VOLCANO, xs), flat, 0.0, RADIUS, 1, 50.0)
    coarse = volcano_relief(VOLCANO, _ray(VOLCANO, xs), flat, 0.0, RADIUS, 1, 5000.0)
    assert fine[0] == pytest.approx(VOLCANO.floor_height_m, abs=1.0)
    assert coarse[0] == pytest.approx(VOLCANO.height_m, rel=0.01)  # the plain cone


def test_the_planet_carries_it_on_every_path(planet):
    """sample_dirs and the chunks' face grid see the same volcano: its base
    read at full detail, whatever the level."""
    centre = VOLCANO.centre[None, :]
    base = planet.volcano_base(0)
    plain, _, _ = Planet(replace(planet.spec, volcanoes=())).sample_dirs(centre)
    assert base == pytest.approx(plain[0])
    summit, _, _ = planet.sample_dirs(centre)
    assert summit[0] == pytest.approx(base + VOLCANO.floor_height_m, abs=5.0)
    coarse, _, _ = planet.sample_dirs(centre, min_wavelength=8000.0)
    assert coarse[0] > base + 0.9 * VOLCANO.height_m  # no crater that coarse
    # The face grid: a chunk round the volcano at a fine level
    face, ka0, kb0 = _nearest_index(planet, VOLCANO.centre)
    step = 16
    ka = ka0 // step * step + step * np.arange(-24, 25)
    kb = kb0 // step * step + step * np.arange(-24, 25)
    sample = planet.sample_face_grid(face, ka, kb, step)
    spacing = planet.grid.spacing0 * step
    direct, _, _ = planet.sample_dirs(sample.dirs, min_wavelength=4.0 * spacing)
    assert np.allclose(sample.elevation.ravel(), direct, atol=2.0)
    assert sample.elevation.max() > planet.volcano_base(0) + 0.5 * VOLCANO.height_m
    assert sample.elevation.max() > base + 0.8 * VOLCANO.height_m


def _nearest_index(planet: Planet, direction: np.ndarray) -> tuple[int, int, int]:
    """The face and level-0 indices of the grid point nearest *direction*."""
    from world_builder.terrain.cubesphere import dirs_to_face
    from world_builder.terrain.planet import face_grid

    grid = planet.grid
    face = int(dirs_to_face(direction[None, :])[0][0])
    lo, hi = np.array([0, 0]), np.array([grid.n0, grid.n0])
    for _ in range(40):  # shrink a window round the nearest point
        ks = [np.linspace(lo[i], hi[i], 9).round().astype(int) for i in range(2)]
        dirs = face_grid(face, grid.param(ks[0]), grid.param(ks[1]))
        best = int(np.argmax(dirs @ direction))
        row, col = divmod(best, len(ks[0]))
        width = (hi - lo) // 4 + 1
        centre = np.array([ks[0][col], ks[1][row]])
        lo, hi = np.maximum(centre - width, 0), np.minimum(centre + width, grid.n0)
        if (hi - lo).max() <= 8:
            break
    return face, int(centre[0]), int(centre[1])


def test_the_height_bounds_reach_its_peak(planet):
    assert planet.height_bounds[1] == pytest.approx(
        PLANET_HEIGHT_BOUNDS[1] + planet.spec.volcano_peak_m
    )
    # The cone's peak, and its rough ground's (the detail, if roughened on it)
    rough = max(DETAIL_GAIN - 1.0, 0.0) * 3.0 * planet.spec.elevation.detail_height_m
    assert planet.spec.volcano_peak_m == pytest.approx(VOLCANO.peak_m + rough)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"lat_deg": 91.0}, "lat_deg"),
        ({"base_radius_m": 0.0}, "base_radius_m"),
        ({"crater_radius_m": 5000.0}, "crater_radius_m"),
        ({"crater_depth_m": 3000.0}, "crater_depth_m"),
        ({"kind": "smoking"}, "smoking"),
    ],
)
def test_a_bad_volcano_says_what(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(VOLCANO, **changes)


def test_volcanoes_are_optional_in_a_file_and_read_back():
    spec = load_planet("volcanic")
    assert {v.kind for v in spec.volcanoes} == set(VolcanoKind)
    config = to_config(spec)
    assert config["volcanoes"][0]["kind"] in {k.value for k in VolcanoKind}
    assert from_config(type(spec), config) == spec
    assert "volcanoes" not in to_config(load_planet("earthlike"))
    config["volcanoes"][0].pop("crater_depth_m")
    with pytest.raises(ConfigError, match="crater_depth_m: is required"):
        from_config(type(spec), config)


def _ring(volcano: Volcano, x: float, count: int = 72) -> np.ndarray:
    """Directions round the volcano's centre, *x* base radii out."""
    centre = volcano.centre
    east = np.cross((0.0, 0.0, 1.0), centre)
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    angle = x * volcano.base_radius_m / RADIUS
    side = np.cos(theta)[:, None] * east + np.sin(theta)[:, None] * north
    return np.cos(angle) * centre + np.sin(angle) * side


def test_a_cone_is_not_quite_round_but_its_crater_is():
    """Its outline wanders round it (a few low harmonics), by up to its
    outline_irregularity of its radius, as tuned; its crater's rim stays a
    circle."""
    flat = np.full(72, 100.0)
    flank = volcano_relief(VOLCANO, _ring(VOLCANO, 0.6), flat, 100.0, RADIUS, 1, None)
    spread = flank.max() - flank.min()
    assert spread > 0.05 * VOLCANO.height_m  # not a circle down the flanks
    crater_x = VOLCANO.crater_radius_m / VOLCANO.base_radius_m
    rim = volcano_relief(
        VOLCANO, _ring(VOLCANO, crater_x), flat, 100.0, RADIUS, 1, None
    )
    assert rim.max() - rim.min() < 0.1 * spread  # the gullies' alone
    outline = VOLCANO.outline(np.linspace(0.0, 2.0 * np.pi, 360))
    most = VOLCANO.outline_irregularity
    assert 1.0 - most <= outline.min() < outline.max() <= 1.0 + most
    # Tuned: round without irregularity; more lobes, more bulges
    round_ = replace(VOLCANO, outline_irregularity=0.0)
    assert np.allclose(round_.outline(np.linspace(0.0, 6.0, 50)), 1.0)
    theta = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    for lobes in (2, 5):
        wavy = replace(VOLCANO, outline_irregularity=0.3, outline_lobes=lobes)
        r = wavy.outline(theta) - 1.0
        assert np.abs(r).max() <= 0.3
        crossings = np.count_nonzero(np.diff(np.sign(np.roll(r, 1) - r)))
        assert crossings >= 2 * lobes
    with pytest.raises(ValueError):
        replace(VOLCANO, outline_irregularity=0.6)
    with pytest.raises(ValueError):
        replace(VOLCANO, outline_lobes=0)
