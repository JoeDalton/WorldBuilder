"""
The display transform's CPU twin (``shaders/display.glsl``): the shaders'
ACES fit with its toe, the hue kept on bright colours, and their inverses
(how the sea decodes its reflection). Float64 numpy; the sky, the ocean, the
magma and the sun's surface read colours through it.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

#: Pre-tonemap exposure; the sky's and the terrain's default, which the
#: reflection's clear colour assumes.
DEFAULT_EXPOSURE = 0.9

# The shaders' ACES fit, as row-major matrices (GLSL's mat3 literals are
# column-major, so these are their transposes).
_ACES_M1 = np.array(
    [
        [0.59719, 0.35458, 0.04823],
        [0.07600, 0.90834, 0.01566],
        [0.02840, 0.13383, 0.83777],
    ]
)
_ACES_M2 = np.array(
    [
        [1.60475, -0.53108, -0.07367],
        [-0.10208, 1.10813, -0.00605],
        [-0.00327, -0.07276, 1.07602],
    ]
)


#: display.glsl's toe: under ACES_TOE (the input matrix's v) the curve is
#: ACES_TOE_VALUE * (v / ACES_TOE) ** ACES_TOE_POWER, the fit's value and
#: slope there (the fit alone crushed v < 0.00325 to black, with a hard edge)
ACES_TOE = 0.01
ACES_TOE_VALUE = 0.0010525346409898456
ACES_TOE_POWER = 1.7278107219872314


def aces_tonemap(colour: ArrayLike, exposure: float = DEFAULT_EXPOSURE) -> np.ndarray:
    """The shaders' ``aces_tonemap(colour * exposure)``: linear light to the
    display colour (gamma 1/2.2) that the sky and terrain write.

    :param colour: linear (r, g, b)
    :param exposure: pre-tonemap exposure
    :return: display (r, g, b) in [0, 1]
    """
    v = _ACES_M1 @ (np.asarray(colour, dtype=np.float64) * exposure)
    a = v * (v + 0.0245786) - 0.000090537
    b = v * (0.983729 * v + 0.4329510) + 0.238081
    toe = ACES_TOE_VALUE * (np.maximum(v, 0.0) / ACES_TOE) ** ACES_TOE_POWER
    f = np.where(v < ACES_TOE, toe, a / b)
    return np.clip(_ACES_M2 @ f, 0.0, 1.0) ** (1.0 / 2.2)


#: display.glsl's KEEP_HUE_FROM and KEEP_HUE_TO: where displayColour starts
#: keeping a colour's hue, and keeps it fully (its brightest channel, after
#: exposure).
KEEP_HUE_FROM = 0.4
KEEP_HUE_TO = 5.0

_ACES_M1_INV = np.linalg.inv(_ACES_M1)
_ACES_M2_INV = np.linalg.inv(_ACES_M2)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def display_colour(colour: ArrayLike) -> np.ndarray:
    """display.glsl's ``displayColour`` (after exposure): the tonemap per
    channel, fading to the colour's hue kept at its brightest channel's
    level between :data:`KEEP_HUE_FROM` and :data:`KEEP_HUE_TO`."""
    c = np.asarray(colour, dtype=np.float64)
    peak = max(float(c.max()), 1e-6)
    display = aces_tonemap(c, 1.0)
    keep = _smoothstep(KEEP_HUE_FROM, KEEP_HUE_TO, peak)
    if keep <= 0.0:
        return display
    kept = (c / peak) ** (1.0 / 2.2) * aces_tonemap(np.full(3, peak), 1.0)[1]
    return (1.0 - keep) * display + keep * kept


def aces_inverse(display: ArrayLike) -> np.ndarray:
    """sea.glsl's ``aces_inverse``: display colour to the linear light (after
    exposure) :func:`aces_tonemap` takes to it."""
    d = np.clip(np.asarray(display, dtype=np.float64), 0.0, 1.0)
    w = np.minimum(_ACES_M2_INV @ d**2.2, 1.0)
    qa = 1.0 - 0.983729 * w
    qb = 0.0245786 - 0.4329510 * w
    qc = -(0.000090537 + 0.238081 * w)
    v = (-qb + np.sqrt(np.maximum(qb * qb - 4.0 * qa * qc, 0.0))) / (2.0 * qa)
    toe = ACES_TOE * (np.maximum(w, 0.0) / ACES_TOE_VALUE) ** (1.0 / ACES_TOE_POWER)
    v = np.where(w < ACES_TOE_VALUE, toe, v)
    return np.maximum(_ACES_M1_INV @ v, 0.0)


def display_inverse(display: ArrayLike) -> np.ndarray:
    """sea.glsl's ``displayInverse``: a display colour written by
    :func:`display_colour` back to linear light (after exposure), as the sea
    decodes its reflection."""
    d = np.asarray(display, dtype=np.float64)
    linear = aces_inverse(d)
    top = float(d.max())
    if top <= 0.0:
        return linear
    peak = float(aces_inverse(np.full(3, top))[1])
    keep = _smoothstep(KEEP_HUE_FROM, KEEP_HUE_TO, peak)
    if keep <= 0.0:
        return linear
    linear = (1.0 - keep) * linear + keep * peak * (d / top) ** 2.2
    again = display_colour(linear)
    return linear * (np.maximum(d, 1e-4) / np.maximum(again, 1e-4)) ** 2.2
