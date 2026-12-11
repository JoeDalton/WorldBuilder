"""
The march's cloud-top map (``uCloudTops``): how high each genus's clouds
reach over its weather, pooled and dilated onto a coarse cube map
(:data:`~world_builder.clouds.march.CLOUD_TOP_SIZE` texels a face).

Plain numpy, apart from Panda: the clouds' set-up runs it in the worker pool
(:func:`cloud_top_job`), as it took ~0.3 s a planet on the main thread.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from world_builder.clouds.noise import top_fraction
from world_builder.utils.cube_map import (
    CUBE_FACES,
    cube_directions,
    directions_to_texels,
)

#: The cloud-top map's texels a face (cloud_march.glsl's ``uCloudTops``):
#: about 14 km on a 600 km planet. Coarse: it only says where the march
#: need not look, so it is built once with the weather.
CLOUD_TOP_SIZE = 64


def genus_tops(field: Any, weather: np.ndarray, full: bool = False) -> np.ndarray:
    """The highest a genus's clouds reach over each of its weather's
    texels: its slab's top, or for a convective field (``min_top`` under 1)
    its clouds' local top at the convective depth (``noise.top_fraction``,
    the slab's top where an anvil's shelf spreads), the march's own
    (cloud_field.glsl's ``thresholdLift``); 0 where the genus has no
    coverage and no anvil shelf spreads (the march reads nothing there).

    :param field: its :class:`noise.DensityField` (``slab``, ``min_top``,
        ``anvil``)
    :param weather: (6, n, n, c) its weather: coverage, then the shift, the
        convective depth and the anvil's (channels 2 and 3, if any)
    :param full: the slab's top wherever it has coverage (a genus whose
        weather holds no depth)
    :returns: (6, n, n) metres above sea level
    """
    base, thickness = field.slab
    coverage = weather[..., 0]
    top = np.full(coverage.shape, base + thickness, dtype=np.float64)
    # The anvil's shelf spreads past the columns, over air without coverage
    # (a cumulonimbus's plume downwind): cloud there too, to the slab's top
    shelf = np.zeros(coverage.shape, dtype=bool)
    if field.anvil > 0.0 and weather.shape[-1] >= 4:
        shelf = weather[..., 3] > 0.0
    if not full and field.min_top < 1.0 and weather.shape[-1] >= 3:
        fraction = top_fraction(field, weather[..., 2])
        fraction = np.where(shelf, 1.0, fraction)
        top = base + thickness * fraction
    return np.where((coverage > 0.0) | shelf, top, 0.0)


def pool_cube_max(cube: np.ndarray, size: int) -> np.ndarray:
    """The highest value of a (6, n, n) cube's texels in each texel of a
    (6, size, size) one (each texel's centre falls in one)."""
    n = cube.shape[1]
    face, row, column = directions_to_texels(cube_directions(n).reshape(-1, 3), size)
    out = np.zeros((6, size, size), dtype=np.float64)
    at = (
        face,
        np.clip(row.astype(np.int64), 0, size - 1),
        np.clip(column.astype(np.int64), 0, size - 1),
    )
    np.maximum.at(out, at, cube.reshape(-1))
    return out


def dilate_cube_max(cube: np.ndarray, reach: int = 7) -> np.ndarray:
    """Each texel of a (6, size, size) cube the highest of its own and its
    neighbours' (a texel all round, across the faces' seams too): read on a
    *reach* x *reach* grid over the 3 x 3 texels around it, in its face's
    plane extended past its edges."""
    size = cube.shape[1]
    centre = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    offsets = np.linspace(-1.5, 1.5, reach) * 2.0 / size
    tc, sc, dt, ds = np.meshgrid(centre, centre, offsets, offsets, indexing="ij")
    out = np.empty_like(cube)
    for face, (major, s_axis, t_axis) in enumerate(CUBE_FACES):
        d = major + (sc + ds)[..., None] * s_axis + (tc + dt)[..., None] * t_axis
        f, row, column = directions_to_texels(d.reshape(-1, 3), size)
        values = cube[
            f,
            np.clip(row.astype(np.int64), 0, size - 1),
            np.clip(column.astype(np.int64), 0, size - 1),
        ]
        out[face] = values.reshape(size, size, -1).max(axis=-1)
    return out


def cloud_top_cube(
    tops: list[np.ndarray], masks: list[int], size: int = CLOUD_TOP_SIZE
) -> np.ndarray:
    """The march's cloud-top map (``uCloudTops``): for each sky band (a
    channel), the highest its genera's clouds reach over each texel and its
    neighbours, metres above sea level, 0 where none has coverage. A sample
    above it is in clear air, and so is all the sky within
    :func:`cloud_top_skip` of it at that height: the march skips it
    (cloud_march.glsl's ``emptySkip``).

    :param tops: each genus's :func:`genus_tops`
    :param masks: each band's genera (:func:`band_masks`)
    :returns: (6, size, size, 4) float32
    """
    pooled = [pool_cube_max(t, size) for t in tops]
    out = np.zeros((6, size, size, 4), dtype=np.float32)
    for band, mask in enumerate(masks[:4]):
        band_top = np.zeros((6, size, size))
        for g, top in enumerate(pooled):
            if (mask >> g) & 1:
                band_top = np.maximum(band_top, top)
        out[..., band] = dilate_cube_max(band_top)
    return out


def cloud_top_job(
    first: tuple[Any, np.ndarray],
    others: list[tuple[tuple[float, float], np.ndarray]],
    masks: list[int],
) -> np.ndarray:
    """The cloud-top map of a march's genera, in a worker.

    :param first: genus 0's field and weather (:func:`genus_tops`)
    :param others: each other genus's slab (base, thickness) and where it
        has coverage, (6, n, n) bool: their clouds reach the slab's top
    :param masks: each sky band's genera (:func:`cloud_top_cube`)
    :returns: (6, size, size, 4) float32
    """
    field, weather = first
    tops = [genus_tops(field, weather)]
    for (base, thickness), covered in others:
        tops.append(np.where(covered, base + thickness, 0.0))
    return cloud_top_cube(tops, masks)
