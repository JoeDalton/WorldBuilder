"""
The noises' hashes. pcg3d on 32-bit integers: the twin of
``shaders/hash_noise.glsl``'s (the GPU tests read the shader's back against
it); its numbers keep 24 bits, so a float32 holds them exactly too.

The 64-bit hashes of the terrain's noise and the asteroids' scatter (the
twins of ``terrain/native``'s and ``scatter.c``'s): splitmix64's finaliser,
the lattice hash, a seed spread over 64 bits.

The shaders' float hash (``hash_float.glsl``'s twin).

A float key hash (the lightning's slots), on the same splitmix64.

The swell's 32-bit lattice hash (``swell.h``'s and ``swell.glsl``'s twin).
"""

from __future__ import annotations

import functools

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "cell_hash",
    "hash01",
    "hash_float",
    "key_hash",
    "lattice_hash",
    "mix64",
    "mix_seed",
    "pcg3d",
    "pcg3d_xyz",
    "unit24",
    "unit53",
    "swell_lattice",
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


def hash_float(p3: ArrayLike) -> np.ndarray:
    """``hashFloat`` (``shaders/hash_float.glsl``, Dave Hoskins' hash13):
    (..., 3) float points to (...) numbers in [0, 1), float32 as the GPU's
    (the bolts' gradients, :mod:`world_builder.noise.perlin`)."""
    p3 = np.asarray(p3, dtype=np.float32) * np.float32(0.1031)
    p3 = p3 - np.floor(p3)
    p3 = p3 + np.sum(p3 * (p3[..., [1, 2, 0]] + np.float32(19.19)), -1)[..., None]
    h = (p3[..., 0] + p3[..., 1]) * p3[..., 2]
    return (h - np.floor(h)).astype(np.float32)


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


def swell_lattice(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The swell's lattice hash (``swell.h``'s ``wb_swell_lattice``), in
    uint32 arithmetic (wraps as C's does): [0, 1) per integer cell.

    Do not merge alone with :func:`pcg3d`: this, ``swell.h`` and
    ``noise_swell.glsl``'s ``swellLattice`` must give the same bits (the
    water drawn, and the water the CPU floats and collides with). Swapping
    the hash means changing the three together, rebuilding the native
    library and raising its ABI (``noise.native._NATIVE_ABI``).

    Considered and dropped (2026-12): the merge saves one small hash but is
    a hassle out of proportion. pcg3d has no C copy yet (one would be
    written into ``swell.h``), the three copies must land together, and a
    stale native build would float things on other waves than the ones
    drawn. Frame cost is no reason either way (the GPU runs it per sea
    vertex, 32 hashes each; the CPU at a few points a frame). Do not reopen
    it as a cleanup; only if the swell's pattern is to change anyway."""
    with np.errstate(over="ignore"):
        h = (
            (x.astype(np.int32).view(np.uint32) * np.uint32(0x8DA6B343))
            ^ (y.astype(np.int32).view(np.uint32) * np.uint32(0xD8163841))
            ^ (z.astype(np.int32).view(np.uint32) * np.uint32(0xCB1AB31F))
        )
        h ^= h >> np.uint32(16)
        h *= np.uint32(0x7FEB352D)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x846CA68B)
        h ^= h >> np.uint32(16)
    return (h >> np.uint32(8)).astype(np.float64) * (1.0 / 16777216.0)


def cell_hash(cells: np.ndarray, seed: np.uint64) -> np.ndarray:
    """A cell's 64-bit hash (``cell_hash`` in scatter.c): splitmix64 chained
    over its three indices.

    Do not merge with :func:`lattice_hash`: the lattice hash's xor of
    products collides on small coordinates (cells (-1, 1, 0) and (1, -1, 0)
    share one), harmless under a noise's blend, but here it would repeat
    whole cells of rocks. Both are bit-twinned in C, so either change also
    changes the native library."""
    with np.errstate(over="ignore"):
        h = mix64(seed + cells[:, 0].astype(np.int64).view(np.uint64))
        h = mix64(h + cells[:, 1].astype(np.int64).view(np.uint64))
        return mix64(h + cells[:, 2].astype(np.int64).view(np.uint64))


def key_hash(*keys: float) -> float:
    """A number in [0, 1) for *keys* (the lightning's slots): :func:`mix64`
    chained over each key's float64 bits, as :func:`cell_hash` over a cell's
    indices. Stable across runs (not Python's salted hash); ``1`` and ``1.0``
    hash alike."""
    bits = np.array(keys, dtype=np.float64).view(np.uint64)
    h = np.array([0x5EED], dtype=np.uint64)
    for b in bits:
        h = mix64(h + b)
    return float(unit53(h)[0])
