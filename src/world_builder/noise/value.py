"""
Lattice value noise: random values at integer cells, blended smoothly.

- :func:`value_noise`, :func:`fbm`: 3-D, pcg3d-hashed, quintic fade
  (``shaders/hash_noise.glsl``'s ``valueNoise``, ``valueFbm``: the sun's
  surface, the corona, the magma).
- :func:`value_noise_uv`: 2-D on a cube face's uv metres (the forest's
  clumps).
- :func:`swell_noise`: 3-D with the swell's own hash (``swell.h``'s twin).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from world_builder.noise.hashing import hash01, pcg3d_xyz, swell_lattice, unit24

__all__ = ["fbm", "swell_noise", "value_noise", "value_noise_uv"]


def value_noise(p: ArrayLike, seed: int) -> np.ndarray:
    """``valueNoise``: (..., 3) points to (...) in [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    c = np.floor(p)
    f = p - c
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)

    def at(dx, dy, dz):
        return hash01(c + np.array([dx, dy, dz], dtype=np.float64), seed)[..., 0]

    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    x00 = at(0, 0, 0) + (at(1, 0, 0) - at(0, 0, 0)) * ux
    x10 = at(0, 1, 0) + (at(1, 1, 0) - at(0, 1, 0)) * ux
    x01 = at(0, 0, 1) + (at(1, 0, 1) - at(0, 0, 1)) * ux
    x11 = at(0, 1, 1) + (at(1, 1, 1) - at(0, 1, 1)) * ux
    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


def fbm(p: ArrayLike, seed: int, octaves: int) -> np.ndarray:
    """``valueFbm``: octaves of value noise, normalised to [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    total = sum(0.5 ** (i + 1) for i in range(octaves))
    out = np.zeros(p.shape[:-1])
    for i in range(octaves):
        out += 0.5 ** (i + 1) * value_noise(p * 2.0**i, seed + i)
    return out / total


def value_noise_uv(
    u: np.ndarray, v: np.ndarray, scale: float, face: int, seed: int
) -> np.ndarray:
    """The forest's smooth 2-D value noise in [0, 1) on a lattice of *scale*
    uv metres (u, v: global uv metres on cube face *face*)."""
    x, y = u / scale, v / scale
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - i, y - j
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    z = np.full(i.shape, 977 + 16 * face + 4096 * seed, dtype=np.int64)

    def lattice(a, b):
        return unit24(pcg3d_xyz(a & 0xFFFFFFFF, b & 0xFFFFFFFF, z & 0xFFFFFFFF)[0])

    top = lattice(i, j) * (1 - fx) + lattice(i + 1, j) * fx
    bottom = lattice(i, j + 1) * (1 - fx) + lattice(i + 1, j + 1) * fx
    return top * (1 - fy) + bottom * fy


def swell_noise(q: np.ndarray) -> np.ndarray:
    """The swell's 3-D value noise (``swell.h``'s, ``swellNoise``'s):
    (N, 3) points to (N,) in [0, 1)."""
    i = np.floor(q)
    f = q - i
    u = f * f * (3.0 - 2.0 * f)
    x, y, z = (i[:, axis].astype(np.int64) for axis in range(3))
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]

    def lerp(a, b, t):
        return a + (b - a) * t

    x00 = lerp(swell_lattice(x, y, z), swell_lattice(x + 1, y, z), ux)
    x10 = lerp(swell_lattice(x, y + 1, z), swell_lattice(x + 1, y + 1, z), ux)
    x01 = lerp(swell_lattice(x, y, z + 1), swell_lattice(x + 1, y, z + 1), ux)
    x11 = lerp(swell_lattice(x, y + 1, z + 1), swell_lattice(x + 1, y + 1, z + 1), ux)
    return lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz)
