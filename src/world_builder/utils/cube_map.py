"""
Cube maps on the CPU: the directions of their texels (OpenGL's face order
and orientation, as the GPU reads them), the texel under a direction, and
the GPU's filters (bilinear in a face, across the seams of a padded map, a
cubic B-spline) to read them as the shaders do. Shared by the sky, the
clouds' weather, the terrain's shadows and the lava's light.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from world_builder.utils.maths import bilinear

#: (major axis, s axis, t axis) per face, OpenGL order +X -X +Y -Y +Z -Z:
#: direction = major + sc * s_axis + tc * t_axis, with sc, tc in [-1, 1].
_FACES = np.array(
    [
        [(1, 0, 0), (0, 0, -1), (0, -1, 0)],
        [(-1, 0, 0), (0, 0, 1), (0, -1, 0)],
        [(0, 1, 0), (1, 0, 0), (0, 0, 1)],
        [(0, -1, 0), (1, 0, 0), (0, 0, -1)],
        [(0, 0, 1), (1, 0, 0), (0, -1, 0)],
        [(0, 0, -1), (-1, 0, 0), (0, -1, 0)],
    ],
    dtype=np.float64,
)


#: The faces' axes (:data:`_FACES`), for the other cube maps' builders
CUBE_FACES = _FACES


def cube_directions(size: int) -> np.ndarray:
    """:returns: (6, size, size, 3) unit directions of every texel centre,
    [face, row (t), column (s)]"""
    c = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    tc, sc = np.meshgrid(c, c, indexing="ij")
    out = np.empty((6, size, size, 3))
    for face, (major, s_axis, t_axis) in enumerate(_FACES):
        d = major + sc[..., None] * s_axis + tc[..., None] * t_axis
        out[face] = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return out


def padded_cube_directions(
    size: int, offset: tuple[float, float] = (0.0, 0.0)
) -> np.ndarray:
    """:func:`cube_directions` with a texel all round each face, in its plane
    extended past its edges, so a bilinear lookup near an edge reads both
    sides of the seam instead of clamping to its own face.

    :param offset: texels (s, t) every direction is moved by (the lava
        light's half-texel shifted reads)
    :returns: (6, size + 2, size + 2, 3) unit directions; texel ``i`` of
        :func:`cube_directions` is ``i + 1`` here
    """
    s = (np.arange(-1, size + 1) + 0.5 + offset[0]) / size * 2.0 - 1.0
    t = (np.arange(-1, size + 1) + 0.5 + offset[1]) / size * 2.0 - 1.0
    tc, sc = np.meshgrid(t, s, indexing="ij")
    out = np.empty((6, size + 2, size + 2, 3))
    for face, (major, s_axis, t_axis) in enumerate(_FACES):
        d = major + sc[..., None] * s_axis + tc[..., None] * t_axis
        out[face] = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return out


def texel_directions(
    size: int, face: ArrayLike, row: ArrayLike, column: ArrayLike
) -> np.ndarray:
    """The unit directions of given texels' centres (:func:`cube_directions`
    at those indices only).

    :param face: (N,) faces
    :param row: (N,) rows (t), integers
    :param column: (N,) columns (s), integers
    :returns: (N, 3)
    """
    face = np.asarray(face, dtype=np.int64)
    sc = (np.asarray(column, dtype=np.float64) + 0.5) / size * 2.0 - 1.0
    tc = (np.asarray(row, dtype=np.float64) + 0.5) / size * 2.0 - 1.0
    d = _FACES[face, 0] + sc[:, None] * _FACES[face, 1] + tc[:, None] * _FACES[face, 2]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def directions_to_texels(
    dirs: ArrayLike, size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cube map texel under each direction (the inverse of
    :func:`cube_directions`).

    :param dirs: (N, 3) directions (any length)
    :param size: texels per face edge
    :returns: face (N,) int, row and column (N,) float (texel units,
        centres at .5)
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    axis = np.argmax(np.abs(dirs), axis=1)
    rows = np.arange(len(dirs))
    face = 2 * axis + (dirs[rows, axis] < 0.0)
    major = np.abs(dirs[rows, axis])
    s_axis = _FACES[face, 1]
    t_axis = _FACES[face, 2]
    sc = np.einsum("ij,ij->i", dirs, s_axis) / major
    tc = np.einsum("ij,ij->i", dirs, t_axis) / major
    return face, (tc + 1.0) * 0.5 * size, (sc + 1.0) * 0.5 * size


# ── lookups ─────────────────────────────────────────────────────────────────


def sample_cube(cube: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Bilinear lookup in a cube map, as the GPU filters within a face.

    Texel centres read their texel; at a face's edge it clamps (the GPU may
    blend across the seam there: only within half a texel of it).

    :param cube: (6, n, n, ...) [face, row (t), column (s)], the layout of
        :func:`cube_directions`
    :param dirs: (..., 3) directions (any length)
    :returns: (...) or (..., channels)
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    shape = dirs.shape[:-1]
    size = cube.shape[1]
    face, row, column = directions_to_texels(dirs.reshape(-1, 3), size)
    value = bilinear(cube, row - 0.5, column - 0.5, face)
    return value.reshape(shape + cube.shape[3:])


def _bspline_weights(t: np.ndarray) -> np.ndarray:
    """The cubic B-spline's four weights at fractions *t*: (..., 4)."""
    t2, t3 = t * t, t * t * t
    return np.stack(
        [
            (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0,
            (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
            (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
            t3 / 6.0,
        ],
        axis=-1,
    )


def sample_cube_smooth(cube: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """A cube map through a cubic B-spline over its texels, as
    cloud_field.glsl's ``cubeBSpline`` reads the convective weather: 4 x 4
    texels about each point, clamped to its face (the GPU's taps past its
    edge read the next face: they differ within two texels of a seam).

    :param cube: (6, n, n, ...) as :func:`sample_cube`'s
    :param dirs: (..., 3) directions (any length)
    :returns: (...) or (..., channels)
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    shape = dirs.shape[:-1]
    size = cube.shape[1]
    face, row, column = directions_to_texels(dirs.reshape(-1, 3), size)
    y, x = row - 0.5, column - 0.5
    y0, x0 = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    wy, wx = _bspline_weights(np.stack((y - y0, x - x0)))
    # The 4 x 4 texels at once (clamped to the face), each tap's weight the
    # product of its row's and its column's; summed tap by tap in the same
    # order (rows, then columns), so the same sums to the last bit
    rows = np.clip(y0[:, None] + _TAPS, 0, size - 1)
    columns = np.clip(x0[:, None] + _TAPS, 0, size - 1)
    taps = cube[face[:, None, None], rows[:, :, None], columns[:, None, :]]
    weights = wy[:, :, None] * wx[:, None, :]
    if cube.ndim == 4:
        weights = weights[..., None]
    terms = (weights * taps).reshape((len(face), 16) + cube.shape[3:])
    # 0 + t0 + t1 + ... one after the other (accumulate is sequential; a sum
    # would add pairwise, not to the same last bit)
    terms = np.concatenate((np.zeros_like(terms[:, :1]), terms), axis=1)
    value = np.add.accumulate(terms, axis=1)[:, -1]
    return value.reshape(shape + cube.shape[3:])


#: The B-spline's taps about a texel: one before, it, two after
_TAPS = np.arange(-1, 3)


def sample_padded_cube(cube: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Bilinear lookup in a padded cube map (built on
    :func:`padded_cube_directions`), continuous across the
    faces' seams: within a texel of an edge, the neighbouring face's own
    lookup (its border texels reach past the seam) is blended in, half and
    half at the edge itself. (Each face's grid interpolates the field a
    little differently: alone, the two sides disagreed at the edge, and a
    sharp threshold downstream drew the seam as a line.)

    :param cube: (6, n + 2, n + 2, ...)
    :param dirs: (..., 3) directions (any length)
    :returns: (...) or (..., channels)
    """
    dirs = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    shape = np.asarray(dirs).shape[:-1]
    size = cube.shape[1] - 2
    face, row, column = directions_to_texels(dirs, size)
    value = bilinear(cube, row + 0.5, column + 0.5, face)  # past the border texel
    # Texels from the nearest edge (0 on it).
    edge = np.minimum(np.minimum(row, size - row), np.minimum(column, size - column))
    near = edge < 1.0
    if np.any(near):
        d = dirs[near]
        magnitude = np.abs(d)
        major = np.argmax(magnitude, axis=1)
        rows = np.arange(len(d))
        magnitude[rows, major] = -1.0
        second = np.argmax(magnitude, axis=1)
        face2 = 2 * second + (d[rows, second] < 0.0)
        along = np.abs(d[rows, second])
        s_axis = CUBE_FACES[face2, 1]
        t_axis = CUBE_FACES[face2, 2]
        sc = np.einsum("ij,ij->i", d, s_axis) / along
        tc = np.einsum("ij,ij->i", d, t_axis) / along
        other = bilinear(
            cube, (tc + 1.0) * 0.5 * size + 0.5, (sc + 1.0) * 0.5 * size + 0.5, face2
        )
        weight = 0.5 * (1.0 - edge[near])
        if cube.ndim == 4:
            weight = weight[:, None]
        value[near] = value[near] + (other - value[near]) * weight
    return value.reshape(tuple(shape) + cube.shape[3:])
