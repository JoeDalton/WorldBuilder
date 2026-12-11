"""
1-D Perlin (gradient) noise: the plasma bolts' channel wiggle, the twins of
``shaders/noise_1d.glsl``'s ``boltNoise1D`` and ``boltFbm`` (float32, as
the GPU's), on :func:`~world_builder.noise.hashing.hash_float`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from world_builder.noise.hashing import hash_float
from world_builder.noise.value import quintic_fade

__all__ = ["bolt_fbm", "bolt_noise_1d"]


def _hash(i: np.ndarray) -> np.ndarray:
    """``hashFloat(vec3(i))``: the gradient's sign of lattice point *i*."""
    return hash_float(np.stack([i, i, i], axis=-1))


def bolt_noise_1d(p: ArrayLike) -> np.ndarray:
    """``boltNoise1D``: 1D Perlin noise, about [-1, 1]."""
    p = np.asarray(p, dtype=np.float32)
    i = np.floor(p)
    f = p - i
    w = quintic_fade(f)
    even0 = (np.float32(1e4) * _hash(i)).astype(np.int64) & 1
    even1 = (np.float32(1e4) * _hash(i + np.float32(1.0))).astype(np.int64) & 1
    g0 = np.where(even0 == 0, f, -f)
    g1 = np.where(even1 == 0, f - 1.0, 1.0 - f)
    return ((g0 + (g1 - g0) * w) * 2.0).astype(np.float32)


def bolt_fbm(p: ArrayLike, octaves: int, time: float = 0.0) -> np.ndarray:
    """``boltFbm``: *octaves* of :func:`bolt_noise_1d`, each twice the
    frequency and half the weight; the octaves past the third drift with
    *time*."""
    p = np.asarray(p, dtype=np.float32).copy()
    total = np.zeros_like(p)
    frequency, amplitude = 1.0, 1.0
    for i in range(octaves):
        if i > 2:
            p = p + np.float32(0.5 * time)
        total += bolt_noise_1d(p * np.float32(frequency)) * np.float32(amplitude)
        amplitude *= 0.5
        frequency *= 2.0
    return total
