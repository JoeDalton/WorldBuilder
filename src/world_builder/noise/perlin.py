"""
1-D Perlin (gradient) noise: the plasma bolts' channel wiggle, the twins of
``shaders/noise_1d.glsl``'s ``boltHash``, ``boltNoise1D`` and ``boltFbm``
(float32, as the GPU's).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["bolt_fbm", "bolt_hash", "bolt_noise_1d"]


def _fract(x: np.ndarray) -> np.ndarray:
    return x - np.floor(x)


def bolt_hash(p: ArrayLike) -> np.ndarray:
    """``boltHash``: numbers in [0, 1), float32 as the GPU's."""
    p = np.asarray(p, dtype=np.float32)
    p3 = _fract(p[..., None] * np.float32(0.1031) * np.ones(3, np.float32))
    p3 = p3 + np.sum(p3 * (p3[..., [1, 2, 0]] + np.float32(19.19)), -1)[..., None]
    return _fract((p3[..., 0] + p3[..., 1]) * p3[..., 2]).astype(np.float32)


def bolt_noise_1d(p: ArrayLike) -> np.ndarray:
    """``boltNoise1D``: 1D Perlin noise, about [-1, 1]."""
    p = np.asarray(p, dtype=np.float32)
    i = np.floor(p)
    f = p - i
    w = f * f * f * (f * (6.0 * f - 15.0) + 10.0)
    even0 = (np.float32(1e4) * bolt_hash(i)).astype(np.int64) & 1
    even1 = (np.float32(1e4) * bolt_hash(i + np.float32(1.0))).astype(np.int64) & 1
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
