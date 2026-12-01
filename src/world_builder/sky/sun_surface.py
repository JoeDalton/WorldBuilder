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

from world_builder import magma
from world_builder.hash_noise import fbm, hash01, pcg3d, value_noise
from world_builder.magma import MagmaInputs

__all__ = [
    "PROMINENCE_FREQUENCY",
    "SPOT_FREQUENCY",
    "chromosphere",
    "corona",
    "corona_beta",
    "fbm",
    "hash01",
    "pcg3d",
    "prominence_threshold",
    "PROMINENCE_TOP",
    "prominences",
    "relief",
    "spot_band",
    "spot_threshold",
    "surface",
    "fade_in",
    "value_noise",
]

#: The GLSL's SUN_SPOT_FREQUENCY, SUN_SPOT_OCTAVES
SPOT_FREQUENCY = 9.0
SPOT_OCTAVES = 3
#: The GLSL's SUN_PROMINENCE_FREQUENCY
PROMINENCE_FREQUENCY = 14.0
#: The prominences' shell's top, radii (sun.frag's uProminence.w)
PROMINENCE_TOP = 1.3
#: The GLSL's SUN_PENUMBRA_FROM, _EDGE, SUN_UMBRA_FROM, _EDGE: the spots'
#: soft edges, where each starts against their threshold and the fbm's rise
#: it comes in over
PENUMBRA_FROM = -0.03
PENUMBRA_EDGE = 0.08
UMBRA_FROM = 0.04
UMBRA_EDGE = 0.06
#: The GLSL's SUN_SPOT_COOLING: a spot's darkening's power per channel (red)
SPOT_COOLING = np.array([1.0, 1.8, 2.6])
#: The seeds' offsets per layer (the GLSL's seed + ...)
SPOT_SEED = 31
PROMINENCE_SEED = 71
CORONA_SEED = 53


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
    time: float,
    spots: tuple[float, float, float],
    seed: int,
    inputs: MagmaInputs,
) -> np.ndarray:
    """``sunSurface``: the surface's light at points p ((..., 3), its frame,
    unit) against a smooth disc's (..., 3): its magma (*inputs*: the look's,
    :func:`~world_builder.magma.magma_inputs`; its colours, 1 in brightness
    on average) at *time* (the shader's clock: the binding's
    ``set_time``) and its spots."""
    p = np.asarray(p, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    wide = footprint / np.maximum(mu, 0.05)
    light = magma.light(*magma.heat(p, p, wide, detail, time, inputs), detail, inputs)
    threshold, faculae_gain, cover = spots
    band = spot_band(p)
    if cover > 0.0:
        n = fbm(p * SPOT_FREQUENCY, seed + SPOT_SEED, SPOT_OCTAVES)
        penumbra_at = threshold + PENUMBRA_FROM
        penumbra = _smoothstep(penumbra_at, penumbra_at + PENUMBRA_EDGE, n) * band
        umbra_at = threshold + UMBRA_FROM
        umbra = _smoothstep(umbra_at, umbra_at + UMBRA_EDGE, n) * band
        spotted = (1 + (0.6 - 1) * penumbra) * (1 + (0.35 - 1) * umbra)
        mean = 1.0 - band * cover * 0.5
        kept = fade_in(0.03, wide)
        darkening = (mean + (spotted - mean) * kept)[..., None]
        light = light * darkening**SPOT_COOLING
        if detail >= 2:
            fac = _smoothstep(threshold - 0.08, threshold - 0.02, n) * band - penumbra
            fac = fac * (1.0 - mu) ** 2
            light = light + (faculae_gain * kept * np.maximum(fac, 0.0))[..., None]
    return light


#: sun.frag's SUN_RELIEF_EXPOSURE
RELIEF_EXPOSURE = 1.25


def relief(light: ArrayLike) -> np.ndarray:
    """``sunRelief`` (sun.frag): the surface's light (..., 3) as shown on a
    disc large on screen, through the tonemap per channel: the hottest past
    white, the rest at their own colour and brightness (display, [0, 1])."""
    from world_builder.ocean.ocean import aces_tonemap

    light = np.asarray(light, dtype=np.float64)
    flat = light.reshape(-1, 3).T
    return aces_tonemap(flat, RELIEF_EXPOSURE).T.reshape(light.shape)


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
