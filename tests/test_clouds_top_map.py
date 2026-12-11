"""The march's cloud-top map (clouds.tops.cloud_top_cube; cloud_march.glsl's
``uCloudTops`` and ``emptySkip``): where the march may skip clear sky."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from world_builder.clouds.march import cloud_top_skip
from world_builder.clouds.tops import (
    CLOUD_TOP_SIZE,
    cloud_top_cube,
    cloud_top_job,
    dilate_cube_max,
    genus_tops,
    pool_cube_max,
)
from world_builder.utils.cube_map import directions_to_texels

RADIUS = 600e3


def _texel(dirs: np.ndarray, size: int) -> tuple[np.ndarray, ...]:
    face, row, column = directions_to_texels(dirs, size)
    return (
        face,
        np.clip(row.astype(np.int64), 0, size - 1),
        np.clip(column.astype(np.int64), 0, size - 1),
    )


def _random_dirs(rng: np.random.Generator, n: int) -> np.ndarray:
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _turned(
    rng: np.random.Generator, dirs: np.ndarray, angle: np.ndarray
) -> np.ndarray:
    """Each direction turned by *angle* radians toward a random side."""
    side = np.cross(dirs, rng.normal(size=dirs.shape))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    return dirs * np.cos(angle)[:, None] + side * np.sin(angle)[:, None]


@pytest.mark.parametrize("size", [8, CLOUD_TOP_SIZE])
def test_dilated_texel_holds_every_point_within_the_skip(size: int) -> None:
    """The skip is safe: any point within cloud_top_skip of a sample (along
    the ground) reads a value no higher than the sample's dilated texel,
    across the faces' seams and corners too."""
    rng = np.random.default_rng(3)
    cube = rng.random((6, size, size))
    dilated = dilate_cube_max(cube)
    p = _random_dirs(rng, 200_000)
    # Push half the samples onto the faces' edges (a quarter onto corners).
    half = len(p) // 2
    cube_point = p[:half] / np.abs(p[:half]).max(axis=1, keepdims=True)
    for share in (half, half // 2):
        rows = np.arange(share)
        minor = (np.abs(cube_point[rows]).argmax(axis=1) + 1 + (share < half)) % 3
        cube_point[rows, minor] = np.sign(cube_point[rows, minor]) * (
            1.0 - rng.random(share) / (4 * size)
        )
    p[:half] = cube_point / np.linalg.norm(cube_point, axis=1, keepdims=True)
    angle = rng.random(len(p)) * cloud_top_skip(1.0, size)
    q = _turned(rng, p, angle)
    assert np.all(dilated[_texel(p, size)] >= cube[_texel(q, size)])


def test_skip_is_shorter_than_a_texel() -> None:
    """The skip never spans more than the narrowest texel (a face's corner)."""
    size = CLOUD_TOP_SIZE
    corner = 2.0 / size * np.sqrt(2.0) / 3.0  # radians across a corner texel
    assert 0.0 < cloud_top_skip(RADIUS, size) < corner * RADIUS
    assert cloud_top_skip(2 * RADIUS) == pytest.approx(2 * cloud_top_skip(RADIUS))


def test_pool_keeps_each_texels_highest() -> None:
    rng = np.random.default_rng(5)
    fine = rng.random((6, 32, 32))
    pooled = pool_cube_max(fine, 8)
    assert pooled.shape == (6, 8, 8)
    assert pooled.max() == pytest.approx(fine.max())
    # Every coarse texel takes 4 x 4 fine ones: none is left empty, and each
    # holds the highest of its block.
    blocks = fine.reshape(6, 8, 4, 8, 4).max(axis=(2, 4))
    np.testing.assert_allclose(pooled, blocks)


def _field(min_top: float = 1.0, anvil: float = 0.0):
    return SimpleNamespace(slab=(2000.0, 8000.0), min_top=min_top, anvil=anvil)


def test_genus_tops_slab_top_and_no_cover() -> None:
    weather = np.zeros((6, 2, 2, 1))
    weather[0, 0, 0, 0] = 0.5
    tops = genus_tops(_field(), weather)
    assert tops[0, 0, 0] == pytest.approx(10000.0)
    assert np.count_nonzero(tops) == 1


def test_genus_tops_follow_the_convective_depth() -> None:
    weather = np.zeros((6, 2, 2, 4))
    weather[..., 0] = 1.0
    weather[0, 0, 0, 2] = 0.0  # shallow
    weather[0, 0, 1, 2] = 1.0  # deep
    weather[0, 1, 0, 2] = 0.2
    weather[0, 1, 0, 3] = 1.0  # an anvil's shelf: the slab's top
    tops = genus_tops(_field(min_top=0.25, anvil=1.0), weather)
    assert tops[0, 0, 0] == pytest.approx(2000.0 + 0.25 * 8000.0)
    assert tops[0, 0, 1] == pytest.approx(10000.0)
    assert tops[0, 1, 0] == pytest.approx(10000.0)
    # Without an anvil the shelf channel is ignored.
    plain = genus_tops(_field(min_top=0.25), weather)
    assert plain[0, 1, 0] == pytest.approx(2000.0 + (0.25 + 0.75 * 0.2) * 8000.0)
    # A genus whose weather holds no depth: the slab's top.
    assert genus_tops(_field(min_top=0.25), weather, full=True).min() == 10000.0


def test_genus_tops_hold_the_anvil_past_the_columns() -> None:
    """The anvil's shelf spreads where the columns have no coverage (a
    cumulonimbus's plume downwind): the slab's top there, not clear sky
    (it was skipped in blocks of the map's texels)."""
    weather = np.zeros((6, 2, 2, 4))
    weather[0, 0, 0, 3] = 0.3  # shelf, no coverage
    tops = genus_tops(_field(min_top=0.25, anvil=1.0), weather)
    assert tops[0, 0, 0] == pytest.approx(10000.0)
    assert np.count_nonzero(tops) == 1
    # Without an anvil, nothing
    assert np.count_nonzero(genus_tops(_field(min_top=0.25), weather)) == 0


def test_cloud_top_cube_splits_genera_by_band() -> None:
    low = np.zeros((6, 16, 16))
    high = np.zeros((6, 16, 16))
    low[2, 3, 3] = 1500.0
    high[4, 8, 8] = 9000.0
    cube = cloud_top_cube([low, high], [0b01, 0b10, 0b11], size=8)
    assert cube.shape == (6, 8, 8, 4)
    assert cube.dtype == np.float32
    assert cube[..., 0].max() == 1500.0
    assert cube[..., 1].max() == 9000.0
    assert cube[..., 2].max() == 9000.0
    assert not cube[..., 3].any()
    # Dilated: the neighbours hold it too, and nothing far away does.
    assert np.count_nonzero(cube[..., 0]) == 9
    assert not cube[4, ..., 0].any()


def test_the_pool_job_gives_the_march_s_cloud_tops() -> None:
    """cloud_top_job (the set-up's worker side) as the march made them on
    its own thread: genus 0's tops from its weather, the others' slab tops
    where they have coverage."""
    rng = np.random.default_rng(3)
    n = 16
    first = _field(min_top=0.4)
    weather = np.zeros((6, n, n, 3))
    weather[..., 0] = rng.random((6, n, n)) > 0.5
    weather[..., 2] = rng.random((6, n, n))
    other_slab = (6000.0, 3000.0)
    covered = rng.random((6, n, n)) > 0.7
    other = np.stack(
        [covered.astype(float), np.zeros((6, n, n)), np.zeros((6, n, n))], -1
    )
    masks = [0b01, 0b10]
    expected = cloud_top_cube(
        [
            genus_tops(first, weather),
            genus_tops(
                SimpleNamespace(slab=other_slab, min_top=1.0, anvil=0.0),
                other,
                full=True,
            ),
        ],
        masks,
    )
    got = cloud_top_job((first, weather), [(other_slab, covered)], masks)
    assert np.array_equal(got, expected)
