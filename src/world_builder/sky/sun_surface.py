"""
The sun's surface and what is above it, on the CPU: the twins of
``shaders/sun_surface.glsl``'s functions of the same names (the GPU tests read
the shader's back against them), and what the impostor's inputs are made of
(:func:`spot_threshold`, :func:`prominence_threshold`); the corona is
:mod:`world_builder.sky.corona`'s.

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
    "chromosphere",
    "PROMINENCE_FREQUENCY",
    "SPOT_FREQUENCY",
    "fbm",
    "hash01",
    "pcg3d",
    "prominence_noise",
    "prominence_noise_texture",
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


def spot_band(p: ArrayLike) -> np.ndarray:
    """``sunSpotBand``: the spots' latitudes, 5 to 35 degrees."""
    z = np.abs(np.asarray(p, dtype=np.float64)[..., 2])
    return _smoothstep(0.06, 0.12, z) * (1.0 - _smoothstep(0.52, 0.62, z))


#: The prominences' noise cube map's side, texels: its features (the fbm's
#: finer octave, 1/28 radian) 6 texels wide or more
PROMINENCE_CUBE_SIZE = 256


@functools.cache
def prominence_noise(seed: int, size: int = PROMINENCE_CUBE_SIZE) -> np.ndarray:
    """:returns: (6, size, size) float32, the prominences' fbm of direction
    (:func:`prominences`' ``n``) at every texel of a cube map, in OpenGL's
    face order and layout (:func:`world_builder.sky.starfield.cube_directions`)"""
    from world_builder.sky.starfield import cube_directions

    dirs = cube_directions(size)
    n = fbm(dirs * PROMINENCE_FREQUENCY, seed + PROMINENCE_SEED, 2)
    return n.astype(np.float32)


@functools.cache
def prominence_noise_texture(seed: int):
    """:returns: :func:`prominence_noise` as a float cube map (linear, no
    mipmaps): what the shader reads (``uProminenceNoise``), one fetch a step
    for the fbm's sixteen hashes"""
    from panda3d.core import SamplerState, Texture

    data = prominence_noise(seed)
    tex = Texture("sun_prominence_noise")
    tex.setup_cube_map(data.shape[1], Texture.T_float, Texture.F_r32)
    tex.set_ram_image(np.ascontiguousarray(data).tobytes())
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex


#: The GLSL's SUN_PROMINENCE_STEP_ANGLE, SUN_PROMINENCE_MAX_STEPS
PROMINENCE_STEP_ANGLE = 0.008
PROMINENCE_MAX_STEPS = 8


def prominence_steps(o, d, ta: float, tb: float, steps: int) -> int:
    """``sunProminenceSteps``: a ray's steps from ta to tb, following the
    angle it sweeps round the sun (one each PROMINENCE_STEP_ANGLE), from
    *steps* to PROMINENCE_MAX_STEPS times them."""
    a = np.asarray(o, dtype=np.float64) + np.asarray(d) * ta
    b = np.asarray(o, dtype=np.float64) + np.asarray(d) * tb
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    wanted = math.ceil(math.acos(min(max(cos, -1.0), 1.0)) / PROMINENCE_STEP_ANGLE)
    return min(max(wanted, steps), PROMINENCE_MAX_STEPS * steps)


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
    if (h < 1.0 and tc > 0.0) or h >= top or steps <= 0:
        return 0.0
    half = math.sqrt(top * top - h * h)
    ta, tb = max(tc - half, 0.0), tc + half
    if tb <= ta:
        return 0.0
    kept = float(_smoothstep(1.5, 4.0, 0.03 / max(footprint, 1e-9)))
    steps = prominence_steps(o, d, ta, tb, steps)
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


#: Abramowitz & Stegun 7.1.26: erfc(x) = P(x) exp(-x^2) for x >= 0, within
#: 1.5e-7 (the GLSL's sunErfcP)
_ERFC_P = 0.3275911
_ERFC_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def _erfc_p(x: np.ndarray) -> np.ndarray:
    t = 1.0 / (1.0 + _ERFC_P * x)
    a1, a2, a3, a4, a5 = _ERFC_A
    return t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))


def chromosphere(
    h: ArrayLike, tc: ArrayLike, height: float, footprint: float
) -> np.ndarray:
    """``sunChromosphere``: an exponential layer's column (its light falling
    by e every *height* up) along a ray of impact h whose closest approach
    is tc ahead of the camera, from the camera on, against the limb's seen
    from afar: ``sqrt(h) exp(-(h - 1) / height)`` whole (r ~ h + s^2 / 2h),
    times the share of it ahead of the camera, ``erfc(-tc / sqrt(2 h
    height)) / 2``; 0 into the disc ahead; box-filtered over a pixel's
    footprint (radii) where it is wide."""
    h = np.asarray(h, dtype=np.float64)
    tc = np.broadcast_to(np.asarray(tc, dtype=np.float64), h.shape)
    into_disc = (h < 1.0) & (tc > 0.0)
    hh = np.maximum(h, 1e-3)
    x = -tc / np.sqrt(2.0 * hh * height)
    ax = np.abs(x)
    with np.errstate(over="ignore"):
        # the share ahead, its exponent joined to the layer's (no overflow
        # under the limb, where exp(-(h - 1) / height) is huge)
        tail = (
            0.5 * _erfc_p(ax) * np.exp(np.minimum(-(hh - 1.0) / height - ax * ax, 80.0))
        )
        whole = np.exp(np.minimum(-(hh - 1.0) / height, 80.0))
    sharp = np.sqrt(hh) * np.where(x >= 0.0, tail, whole - tail)
    if footprint < height / 16.0:
        return np.where(into_disc, 0.0, sharp)
    # a wide pixel (seen from afar): the limb's profile box-filtered (its
    # part on the disc dark), times the share ahead at its centre
    lo = np.maximum(h - 0.5 * footprint, 1.0)
    hi = h + 0.5 * footprint
    column = height * (np.exp(-(lo - 1.0) / height) - np.exp(-(hi - 1.0) / height))
    boxed = np.where(hi > lo, np.sqrt(np.maximum(h, 1.0)) * column / footprint, 0.0)
    tail = 0.5 * _erfc_p(ax) * np.exp(-ax * ax)
    return boxed * np.where(x >= 0.0, tail, 1.0 - tail)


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
