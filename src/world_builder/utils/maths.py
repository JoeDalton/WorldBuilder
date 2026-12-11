"""Small numpy maths shared by the features: steps, Gaussians, rotations,
grid lookups, spreads of directions and local frames on the unit sphere.

Each helper reproduces the copies it replaced, to the last bit or to
float rounding (where the copies had ordered the same operations
differently)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, DTypeLike


def smoothstep(
    e0: float, e1: float, x: ArrayLike, dtype: DTypeLike = None
) -> np.ndarray:
    """GLSL smoothstep: 0 below *e0*, 1 above *e1*, cubic in between (a
    falling step when e0 > e1).

    :param dtype: what *x* is read as (None: its own type, float32 kept)
    """
    t = np.clip((np.asarray(x, dtype=dtype) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smoothstep64(e0: float, e1: float, x: ArrayLike) -> np.ndarray:
    """:func:`smoothstep` with *x* read as float64 (float32 promoted)"""
    return smoothstep(e0, e1, x, np.float64)


def smoothstep01(t: ArrayLike) -> np.ndarray:
    """:func:`smoothstep` from 0 to 1, *t* already its fraction"""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gauss(x: ArrayLike, x0: float, sigma: float) -> np.ndarray:
    """``exp(-((x - x0) / sigma)^2)``: 1 at *x0*"""
    return np.exp(-(((x - x0) / sigma) ** 2))


def cross_matrix(axis: np.ndarray) -> np.ndarray:
    """:returns: (3, 3) K, ``K @ v == axis x v`` (Rodrigues' cross matrix)"""
    x, y, z = axis
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def axis_angle_matrix(axis: ArrayLike, angle: float) -> np.ndarray:
    """:returns: (3, 3) the rotation by *angle* (radians) about *axis* (any
    length; Rodrigues: ``I + sin K + (1 - cos) K @ K``), float64"""
    k = np.asarray(axis, dtype=np.float64)
    cross = cross_matrix(k / np.linalg.norm(k))
    return (
        np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)
    )


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """:returns: (3, 3) a uniformly random rotation (QR of a Gaussian
    matrix, its signs fixed, never a reflection)"""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def rotate_about(v: ArrayLike, axis: np.ndarray, angle: ArrayLike) -> np.ndarray:
    """Rodrigues: *v* (3 or (N, 3)) turned by *angle* (radians: one, or one
    per vector) about the unit *axis*."""
    v = np.asarray(v, dtype=np.float64)
    angle = np.asarray(angle, dtype=np.float64)[..., None]
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + (v @ axis)[..., None] * axis * (1.0 - c)


def bilinear(
    grid: np.ndarray, y: ArrayLike, x: ArrayLike, layer: ArrayLike | None = None
) -> np.ndarray:
    """*grid* (rows, columns[, channels]) at fractional (row, column) node
    coordinates, clamped at its edges.

    :param layer: with one, *grid* is (layers, rows, columns[, channels])
        and each point reads its layer's (a cube map's face)
    """
    lead = () if layer is None else (layer,)
    rows, columns = grid.shape[len(lead) : len(lead) + 2]
    y = np.clip(y, 0.0, rows - 1.0)
    x = np.clip(x, 0.0, columns - 1.0)
    y0 = np.minimum(np.floor(y).astype(np.int64), rows - 2)
    x0 = np.minimum(np.floor(x).astype(np.int64), columns - 2)
    ty, tx = y - y0, x - x0
    if grid.ndim == len(lead) + 3:
        ty, tx = ty[..., None], tx[..., None]
    top = grid[(*lead, y0, x0)] * (1 - tx) + grid[(*lead, y0, x0 + 1)] * tx
    bottom = grid[(*lead, y0 + 1, x0)] * (1 - tx) + grid[(*lead, y0 + 1, x0 + 1)] * tx
    return top * (1 - ty) + bottom * ty


#: The golden angle, radians (a Fibonacci sphere's turn per point)
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
#: 2 pi minus it: the same spiral turned the other way
GOLDEN_ANGLE_MIRRORED = math.pi * (1.0 + math.sqrt(5.0))


def fibonacci_sphere(n: int, mirrored: bool = False) -> np.ndarray:
    """:returns: (n, 3) unit vectors spread evenly over the sphere (a
    Fibonacci lattice, z from top to bottom); *mirrored*: its spiral turned
    the other way (the same set mirrored in y)"""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    a = (GOLDEN_ANGLE_MIRRORED if mirrored else GOLDEN_ANGLE) * i
    return np.stack([r * np.cos(a), r * np.sin(a), z], axis=1)


def east_north(
    up: np.ndarray, pole_east: ArrayLike = (1.0, 0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """East and north unit vectors at the unit vector *up*.

    :param pole_east: east at a pole (where ``z x up`` vanishes): normalised
    :returns: (east, north)
    """
    east = np.cross((0.0, 0.0, 1.0), up)
    if np.linalg.norm(east) < 1e-9:
        east = np.array(pole_east, dtype=np.float64)
    east /= np.linalg.norm(east)
    return east, np.cross(up, east)


def east_north_many(
    dirs: np.ndarray, pole_east: ArrayLike = (1.0, 0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`east_north` at (N, 3) unit *dirs*: *pole_east* (unit) at the
    poles.

    :returns: (east, north), (N, 3) each
    """
    east = np.cross([0.0, 0.0, 1.0], dirs)
    norm = np.linalg.norm(east, axis=-1, keepdims=True)
    east = np.where(norm > 1e-9, east / np.maximum(norm, 1e-12), pole_east)
    return east, np.cross(dirs, east)


def horizon_dip(radius: ArrayLike, distance: ArrayLike) -> np.ndarray:
    """How far below the horizontal a sphere's (*radius*) horizon lies, seen
    from *distance* off its centre (0 at or under its surface), radians:
    ``arccos(radius / distance)``, in its stable form near the surface."""
    distance = np.asarray(distance)
    return np.arctan2(
        np.sqrt(np.maximum((distance - radius) * (distance + radius), 0.0)), radius
    )


def disc_above_edge(x: ArrayLike) -> np.ndarray:
    """The share of a disc (radius 1) left above a straight edge *x* radii
    over its centre, *x* in [-1, 1]: 1 at -1, 0.5 at 0, 0 at 1 (the sun's
    disc over a horizon or a limb)."""
    return 0.5 - (x * np.sqrt(1.0 - x * x) + np.arcsin(x)) / math.pi
