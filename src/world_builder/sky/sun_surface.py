"""
The sun's surface and what is above it, on the CPU: the twins of
``shaders/sun_surface.glsl``'s functions of the same names (the GPU tests read
the shader's back against them), and what the impostor's inputs are made of
(:func:`spot_threshold`, :func:`prominence_threshold`, :func:`corona_beta`).

Points are in the sun's own frame (turned with it), in its radii. The hash is
pcg3d on 32-bit integers, the shader's exactly; its numbers keep 24 bits, so
a float32 holds them exactly too.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "GRANULE_MEAN",
    "NETWORK_MEAN",
    "PROMINENCE_FREQUENCY",
    "SPOT_FREQUENCY",
    "cells",
    "chromosphere",
    "corona",
    "corona_beta",
    "fbm",
    "granule_shape",
    "hash01",
    "network_shape",
    "pcg3d",
    "prominence_threshold",
    "PROMINENCE_TOP",
    "prominences",
    "spot_band",
    "spot_threshold",
    "surface",
    "fade_in",
    "value_noise",
]

#: sunGranuleShape's and sunNetworkShape's means over the cells (the GLSL's
#: SUN_GRANULE_MEAN, SUN_NETWORK_MEAN; test_sun_surface measures them)
GRANULE_MEAN = 0.4970
NETWORK_MEAN = 0.5630
#: The GLSL's SUN_SPOT_FREQUENCY, SUN_SPOT_OCTAVES
SPOT_FREQUENCY = 9.0
SPOT_OCTAVES = 3
#: The GLSL's SUN_PROMINENCE_FREQUENCY
PROMINENCE_FREQUENCY = 14.0
#: The prominences' shell's top, radii (sun.frag's uProminence.w)
PROMINENCE_TOP = 1.3
#: The seeds' offsets per layer (the GLSL's seed + ...)
SPOT_SEED = 31
PROMINENCE_SEED = 71
CORONA_SEED = 53

_U32 = np.uint32


def pcg3d(v: np.ndarray) -> np.ndarray:
    """``sunHash``: (..., 3) uint32 to (..., 3) uint32."""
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
    """``sunHash01``: (..., 3) integer cells to (..., 3) numbers in [0, 1)."""
    c = np.asarray(cell, dtype=np.int64).astype(np.int32).view(_U32)
    offset = np.array([1, 7919, 104729], dtype=np.uint64) * np.uint64(seed)
    with np.errstate(over="ignore"):
        v = c + (offset % np.uint64(2**32)).astype(_U32)
    return (pcg3d(v) >> _U32(8)).astype(np.float64) / 16777216.0


def cells(p: ArrayLike, seed: int) -> np.ndarray:
    """``sunCells``: (..., 3) points to (..., 2): F1, F2 (feature points in
    their cells' middle half, the nearest 2 x 2 x 2 cells searched)."""
    p = np.asarray(p, dtype=np.float64)
    c = np.floor(p - 0.5)
    f = p - c
    best = np.full(p.shape[:-1] + (2,), 8.0)
    for z in (0, 1):
        for y in (0, 1):
            for x in (0, 1):
                o = np.array([x, y, z], dtype=np.float64)
                q = o + 0.25 + 0.5 * hash01(c + o, seed) - f
                d = np.sum(q * q, axis=-1)
                nearer = d < best[..., 0]
                second = ~nearer & (d < best[..., 1])
                best[..., 1] = np.where(nearer, best[..., 0], best[..., 1])
                best[..., 0] = np.where(nearer, d, best[..., 0])
                best[..., 1] = np.where(second, d, best[..., 1])
    return np.sqrt(best)


def value_noise(p: ArrayLike, seed: int) -> np.ndarray:
    """``sunValueNoise``: (..., 3) points to (...) in [0, 1]."""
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
    """``sunFbm``: octaves of value noise, normalised to [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    total = sum(0.5 ** (i + 1) for i in range(octaves))
    out = np.zeros(p.shape[:-1])
    for i in range(octaves):
        out += 0.5 ** (i + 1) * value_noise(p * 2.0**i, seed + i)
    return out / total


def granule_shape(c: np.ndarray) -> np.ndarray:
    """``sunGranuleShape``: bright centres, dark lanes, from (F1, F2)."""
    return np.clip((c[..., 1] - c[..., 0]) * 2.5, 0.0, 1.0)


def network_shape(c: np.ndarray) -> np.ndarray:
    """``sunNetworkShape``: the supergranules' edges, from (F1, F2)."""
    x = np.clip((c[..., 1] - c[..., 0]) / 0.45, 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def spot_band(p: ArrayLike) -> np.ndarray:
    """``sunSpotBand``: the spots' latitudes, 5 to 35 degrees."""
    z = np.abs(np.asarray(p, dtype=np.float64)[..., 2])
    return _smoothstep(0.06, 0.12, z) * (1.0 - _smoothstep(0.52, 0.62, z))


def chromosphere(h: ArrayLike, width: float, footprint: float) -> np.ndarray:
    """``sunChromosphere``: the shell's column at impact h, box-filtered over
    a pixel's footprint (radii); 1 at the limb."""
    h = np.asarray(h, dtype=np.float64)
    a = 1.0 + width
    peak = 2.0 * math.sqrt(a * a - 1.0)
    if footprint < width / 16.0:
        inside = (h >= 1.0) & (h <= a)
        return np.where(inside, 2.0 * np.sqrt(np.maximum(a * a - h * h, 0)) / peak, 0)
    lo = np.maximum(h - 0.5 * footprint, 1.0)
    hi = np.minimum(h + 0.5 * footprint, a)

    def integral(x):  # as the shader, stable near the shell's top
        u = np.maximum(a - x, 0.0)
        return x * np.sqrt(u * (a + x)) - 2.0 * a * a * np.arcsin(np.sqrt(u / (2 * a)))

    return np.where(hi > lo, (integral(hi) - integral(lo)) / (footprint * peak), 0.0)


@functools.cache
def corona_beta(k: float) -> float:
    """:returns: the integral of cos^(k - 2) over (-pi/2, pi/2): the
    corona's column at the limb seen from afar (its brightness's unit)"""
    return math.sqrt(math.pi) * math.gamma((k - 1.0) / 2.0) / math.gamma(k / 2.0)


def corona(
    o: np.ndarray,
    d: np.ndarray,
    h: float,
    tc: float,
    k: float,
    streamers: float,
    reach: float,
    steps: int,
    seed: int,
) -> float:
    """``sunCorona`` for one ray (o the camera from the sun's centre, d the
    ray, sun frame; h its impact, tc its closest approach from the camera)."""
    if (h <= 1.0 and tc > 0.0) or h >= reach or steps <= 0:
        return 0.0  # into the disc ahead (behind the camera: the corona)
    h = max(h, 1e-4)
    t0, t1 = math.atan2(-tc, h), 0.5 * math.pi
    span = (t1 - t0) / steps
    theta = t0 + (np.arange(steps) + 0.5) * span
    total = float(np.sum(np.cos(theta) ** (k - 2.0)))
    q = np.asarray(o, dtype=np.float64) + np.asarray(d) * max(tc, 0.0)
    length = float(np.linalg.norm(q))
    dirq = q / length
    n = float(
        fbm((dirq * 4.0 + [0.0, 0.0, 0.3 * length])[None], seed + CORONA_SEED, 2)[0]
    )
    equator = 1.0 - abs(dirq[2])
    streamer = max(1.0 + streamers * (2.0 * n - 1.0 + 0.5 * (equator - 0.5)), 0.0)
    light = h ** (1.0 - k) * total * span / corona_beta(k) * streamer
    return light * (1.0 - float(_smoothstep(0.7 * reach, reach, h)))


def prominences(
    o: np.ndarray,
    d: np.ndarray,
    h: float,
    tc: float,
    threshold: float,
    mean: float,
    top: float,
    footprint: float,
    steps: int,
    seed: int,
) -> float:
    """``sunProminences`` for one ray."""
    if h < 1.0 or h >= top or steps <= 0:
        return 0.0
    half = math.sqrt(top * top - h * h)
    ta, tb = max(tc - half, 0.0), tc + half
    if tb <= ta:
        return 0.0
    kept = float(_smoothstep(1.5, 4.0, 0.03 / max(footprint, 1e-9)))
    dt = (tb - ta) / steps
    t = ta + (np.arange(steps) + 0.5) * dt
    q = o + d * t[:, None]
    r = np.linalg.norm(q, axis=1)
    above = r - 1.0
    thinning = 1.0 - _smoothstep(0.0, top - 1.0, above)
    density = mean * thinning
    if kept > 0.0:
        n = fbm(q / r[:, None] * PROMINENCE_FREQUENCY, seed + PROMINENCE_SEED, 2)
        at = threshold + above * 0.5
        density = density + (_smoothstep(at, at + 0.1, n) - density) * kept
    return float(np.sum(density) * dt)


def fade_in(cell_radii: float, footprint: ArrayLike) -> np.ndarray:
    """``sunFadeIn``: a layer's share kept, its features against a pixel."""
    return _smoothstep(1.5, 4.0, cell_radii / np.maximum(footprint, 1e-9))


def surface(
    p: ArrayLike,
    mu: ArrayLike,
    footprint: float,
    detail: int,
    granules: tuple[float, float, float, float],
    time: tuple[float, float],
    spots: tuple[float, float, float],
    seed: int,
) -> np.ndarray:
    """``sunSurface``: the surface's light at points p ((..., 3), its frame,
    unit) against a smooth disc's."""
    p = np.asarray(p, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    wide = footprint / np.maximum(mu, 0.05)
    light = np.ones(p.shape[:-1])
    frequency, contrast, net_frequency, net_contrast = granules
    fade = fade_in(1.0 / frequency, wide)
    a = (int(time[0]) + seed * 131) % 2**32
    q = p * frequency
    g = granule_shape(cells(q, a))
    if time[1] > 0.0:
        g = g * (1 - time[1]) + granule_shape(cells(q, (a + 1) % 2**32)) * time[1]
    light *= 1.0 + contrast * fade * (g / GRANULE_MEAN - 1.0)
    if detail >= 3:
        fine = fade_in(0.5 / frequency, wide)
        h = granule_shape(cells(2 * q, (a + 7) % 2**32))
        if time[1] > 0.0:
            h = (
                h * (1 - time[1])
                + granule_shape(cells(2 * q, (a + 8) % 2**32)) * time[1]
            )
        light *= 1.0 + 0.5 * contrast * fine * (h / GRANULE_MEAN - 1.0)
    if detail >= 2:
        net = fade_in(1.0 / net_frequency, wide)
        n = network_shape(cells(p * net_frequency, seed + 17))
        light *= 1.0 + net_contrast * net * (n / NETWORK_MEAN - 1.0)
    threshold, faculae_gain, cover = spots
    band = spot_band(p)
    if cover > 0.0:
        n = fbm(p * SPOT_FREQUENCY, seed + SPOT_SEED, SPOT_OCTAVES)
        penumbra = _smoothstep(threshold, threshold + 0.015, n) * band
        umbra = _smoothstep(threshold + 0.03, threshold + 0.045, n) * band
        spotted = (1 + (0.6 - 1) * penumbra) * (1 + (0.35 - 1) * umbra)
        mean = 1.0 - band * cover * 0.5
        kept = fade_in(0.03, wide)
        light *= mean + (spotted - mean) * kept
        if detail >= 2:
            fac = _smoothstep(threshold - 0.08, threshold - 0.02, n) * band - penumbra
            fac = fac * (1.0 - mu) ** 2
            light += faculae_gain * kept * np.maximum(fac, 0.0)
    return light


@functools.cache
def spot_threshold(cover: float, seed: int, samples: int = 20000) -> float:
    """:returns: the spots' fbm threshold for a *cover* (their share of the
    band's area): the fbm's quantile over points of the band"""
    if cover <= 0.0:
        return 2.0  # past any fbm: none
    p = _band_points(samples, seed)
    n = fbm(p * SPOT_FREQUENCY, seed + SPOT_SEED, SPOT_OCTAVES)
    return float(np.quantile(n, 1.0 - min(cover, 1.0)))


@functools.cache
def prominence_threshold(cover: float, seed: int, samples: int = 20000) -> float:
    """:returns: the prominences' fbm threshold at the limb for a *cover*
    (their share of it: what a pixel too wide for them shows)"""
    if cover <= 0.0:
        return 2.0
    rng = np.random.default_rng(5)
    p = rng.normal(size=(samples, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    n = fbm(p * PROMINENCE_FREQUENCY, seed + PROMINENCE_SEED, 2)
    return float(np.quantile(n, 1.0 - min(cover, 1.0)))


def _band_points(samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.12, 0.52, samples) * rng.choice([-1.0, 1.0], samples)
    phi = rng.uniform(0.0, 2.0 * math.pi, samples)
    s = np.sqrt(1.0 - z * z)
    return np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)


def _smoothstep(e0: float, e1: float, x: ArrayLike) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
