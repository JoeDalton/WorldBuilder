"""
Hashes and value noise on the CPU: the twins of ``shaders/hash_noise.glsl``'s
functions (the GPU tests read the shader's back against them). The hash is
pcg3d on 32-bit integers, the shader's exactly; its numbers keep 24 bits, so a
float32 holds them exactly too.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["fbm", "hash01", "pcg3d", "value_noise"]

_U32 = np.uint32


def pcg3d(v: np.ndarray) -> np.ndarray:
    """``hashPcg3d``: (..., 3) uint32 to (..., 3) uint32."""
    with np.errstate(over="ignore"):
        v = v.astype(_U32) * _U32(1664525) + _U32(1013904223)
        x, y, z = v[..., 0].copy(), v[..., 1].copy(), v[..., 2].copy()
        x += y * z
        y += z * x
        z += x * y
        x ^= x >> _U32(16)
        y ^= y >> _U32(16)
        z ^= z >> _U32(16)
        x += y * z
        y += z * x
        z += x * y
    return np.stack([x, y, z], axis=-1)


def hash01(cell: ArrayLike, seed: int) -> np.ndarray:
    """``hash01``: (..., 3) integer cells to (..., 3) numbers in [0, 1)."""
    c = np.asarray(cell, dtype=np.int64).astype(np.int32).view(_U32)
    offset = np.array([1, 7919, 104729], dtype=np.uint64) * np.uint64(seed)
    with np.errstate(over="ignore"):
        v = c + (offset % np.uint64(2**32)).astype(_U32)
    return (pcg3d(v) >> _U32(8)).astype(np.float64) / 16777216.0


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
