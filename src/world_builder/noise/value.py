"""
Lattice value noise: random values at integer cells, blended smoothly.

- :func:`value_noise`, :func:`value_fbm`: 3-D, pcg3d-hashed, quintic fade
  (``shaders/hash_noise.glsl``'s ``valueNoise``, ``valueFbm``: the sun's
  surface, the corona, the magma).
  :func:`value_noise` also takes 2-D points (the forest's clumps): the
  z = 0 slice of the same lattice, four corners, not eight.
- :func:`swell_noise`: 3-D with the swell's own hash and a smoothstep fade
  (``swell.h``'s and ``swellNoise``'s twin, bit for bit: kept apart, see
  :func:`world_builder.noise.hashing.swell_lattice`).

Not here, on purpose: the clouds' tileable volume
(:func:`world_builder.noise.volumes.value_noise_volume`, see why there) and
the simplex noise (:mod:`world_builder.noise.simplex`, a different noise).

All of them blend their cell's corners with :func:`lattice_blend`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from world_builder.noise.hashing import hash01, swell_lattice
from world_builder.utils.maths import smoothstep01

__all__ = [
    "lattice_blend",
    "quintic_fade",
    "swell_noise",
    "value_fbm",
    "value_noise",
]


def quintic_fade(f: np.ndarray) -> np.ndarray:
    """Perlin's quintic fade ``6f^5 - 15f^4 + 10f^3`` of a cell fraction in
    [0, 1): C2 across cells (smoothstep, :func:`smoothstep01`, is C1). Keeps
    *f*'s dtype."""
    return f * f * f * (f * (f * 6.0 - 15.0) + 10.0)


def lattice_blend(
    corner: Callable[..., np.ndarray], weights: Sequence[np.ndarray]
) -> np.ndarray:
    """A cell's corner values blended by their faded weights, one axis after
    the other (x, then y, then z): ``a + (b - a) t``, the GPU's ``mix``.

    :param corner: ``corner(dx, dy[, dz])``, each 0 or 1: the values at that
        corner of every point's cell
    :param weights: the faded fraction along each axis
    """
    axes = len(weights)
    values = [corner(*((i >> a) & 1 for a in range(axes))) for i in range(2**axes)]
    for t in weights:
        values = [a + (b - a) * t for a, b in zip(values[::2], values[1::2])]
    return values[0]


def value_noise(p: ArrayLike, seed: int) -> np.ndarray:
    """``valueNoise``: (..., 3) points to (...) in [0, 1]. (..., 2) points
    read the z = 0 slice of the same noise (no GPU twin: the forest's)."""
    p = np.asarray(p, dtype=np.float64)
    c = np.floor(p)
    u = quintic_fade(p - c)
    axes = p.shape[-1]
    if axes == 2:
        c = np.concatenate([c, np.zeros_like(c[..., :1])], axis=-1)

    def at(*corner):
        offset = np.array([*corner, 0][:3], dtype=np.float64)
        return hash01(c + offset, seed)[..., 0]

    return lattice_blend(at, tuple(u[..., a] for a in range(axes)))


def value_fbm(p: ArrayLike, seed: int, octaves: int) -> np.ndarray:
    """``valueFbm``: octaves of :func:`value_noise`, each twice the frequency
    and half the weight, normalised to [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    total = sum(0.5 ** (i + 1) for i in range(octaves))
    out = np.zeros(p.shape[:-1])
    for i in range(octaves):
        out += 0.5 ** (i + 1) * value_noise(p * 2.0**i, seed + i)
    return out / total


def swell_noise(q: np.ndarray) -> np.ndarray:
    """The swell's 3-D value noise (``swell.h``'s, ``swellNoise``'s):
    (N, 3) points to (N,) in [0, 1)."""
    i = np.floor(q)
    u = smoothstep01(q - i)
    x, y, z = (i[:, axis].astype(np.int64) for axis in range(3))

    def at(dx, dy, dz):
        return swell_lattice(x + dx, y + dy, z + dz)

    return lattice_blend(at, (u[:, 0], u[:, 1], u[:, 2]))
