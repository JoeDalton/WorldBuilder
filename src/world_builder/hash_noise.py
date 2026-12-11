"""
Hashes and value noise on the CPU: the twins of ``shaders/hash_noise.glsl``'s
functions (the GPU tests read the shader's back against them). The hash is
pcg3d on 32-bit integers, the shader's exactly; its numbers keep 24 bits, so a
float32 holds them exactly too.

Also the 64-bit hashes of the terrain's noise and the asteroids' scatter (the
twins of ``terrain/native``'s and ``scatter.c``'s): splitmix64's finaliser,
the lattice hash, a seed spread over 64 bits.
"""

from __future__ import annotations

import functools

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "fbm",
    "hash01",
    "lattice_hash",
    "mix64",
    "mix_seed",
    "pcg3d",
    "pcg3d_xyz",
    "unit24",
    "unit53",
    "value_noise",
]

_U32 = np.uint32


def pcg3d_xyz(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`pcg3d` on three integer arrays (wrapped to uint32): the three
    uint32 hashes."""
    m, c = _U32(1664525), _U32(1013904223)
    with np.errstate(over="ignore"):
        x = x.astype(_U32) * m + c
        y = y.astype(_U32) * m + c
        z = z.astype(_U32) * m + c
        x += y * z
        y += z * x
        z += x * y
        x ^= x >> _U32(16)
        y ^= y >> _U32(16)
        z ^= z >> _U32(16)
        x += y * z
        y += z * x
        z += x * y
    return x, y, z


def pcg3d(v: np.ndarray) -> np.ndarray:
    """``hashPcg3d``: (..., 3) uint32 to (..., 3) uint32."""
    return np.stack(pcg3d_xyz(v[..., 0], v[..., 1], v[..., 2]), axis=-1)


def unit24(h: np.ndarray) -> np.ndarray:
    """:returns: a uint32 hash's top 24 bits as a float64 in [0, 1)"""
    return (h >> _U32(8)).astype(np.float64) / 16777216.0


def hash01(cell: ArrayLike, seed: int) -> np.ndarray:
    """``hash01``: (..., 3) integer cells to (..., 3) numbers in [0, 1)."""
    c = np.asarray(cell, dtype=np.int64).astype(np.int32).view(_U32)
    offset = np.array([1, 7919, 104729], dtype=np.uint64) * np.uint64(seed)
    with np.errstate(over="ignore"):
        v = c + (offset % np.uint64(2**32)).astype(_U32)
    return unit24(pcg3d(v))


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


# ── 64-bit hashes ─────────────────────────────────────────────────────────────

_PRIME_I = np.uint64(0x9E3779B185EBCA87)
_PRIME_J = np.uint64(0xC2B2AE3D27D4EB4F)
_PRIME_K = np.uint64(0x165667B19E3779F9)
_MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_2 = np.uint64(0x94D049BB133111EB)


def mix64(h: np.ndarray) -> np.ndarray:
    """The splitmix64 finaliser (``wb_mix64``), on uint64 arrays (wrapping)."""
    h = h ^ (h >> np.uint64(30))
    h = h * _MIX_1
    h = h ^ (h >> np.uint64(27))
    h = h * _MIX_2
    return h ^ (h >> np.uint64(31))


def unit53(bits: np.ndarray) -> np.ndarray:
    """:returns: 64 random bits as a uniform double in [0, 1), exactly"""
    return (bits >> np.uint64(11)).astype(np.float64) * 2.0**-53


def lattice_hash(
    i: np.ndarray, j: np.ndarray, k: np.ndarray, seed: np.uint64
) -> np.ndarray:
    """Mix integer lattice coordinates and a seed into well-spread 64-bit
    values (the terrain noise's lattice hash).

    uint64 numpy arithmetic wraps silently, which is exactly what a hash wants.

    :param i: int64 lattice x
    :param j: int64 lattice y
    :param k: int64 lattice z
    :param seed: the noise seed, already mixed into a uint64 (:func:`mix_seed`)
    :returns: uint64 hash per point
    """
    h = (i.view(np.uint64) * _PRIME_I) ^ (j.view(np.uint64) * _PRIME_J)
    h ^= k.view(np.uint64) * _PRIME_K
    h ^= seed
    return mix64(h)


@functools.cache
def mix_seed(seed: int) -> np.uint64:
    """:returns: *seed* spread over 64 bits, so seeds 1 and 2 are unrelated"""
    s = np.array([seed], dtype=np.int64)
    return lattice_hash(s, s, s, np.uint64(0x5EED))[0]
