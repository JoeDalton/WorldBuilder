"""
Lightning's light on the scene: the lit bolts as line lights and the storms'
flashes as a brightening of the sky's light, on the terrain, its trees and
the models (``shaders/lightning_light.glsl``).

One set of inputs for the whole scene, as the depth convention's
(``depth.depth_mode_input``): shared arrays written in place each frame
(:func:`set_lightning_light`), which every lit root reads
(:func:`bind_lightning_light`: the terrain's, the models'). Their positions
are relative to the camera (the shaders' ``relPos``), render frame, metres.
With no bolt and no flash the shaders take one uniform branch.

The NumPy twins of the shader's line light (:func:`segment_irradiance`,
:func:`segment_fluence`) are checked against the integrals they close.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import (
    LVecBase3f,
    LVecBase4f,
    NodePath,
    PTA_int,
    PTA_LVecBase3f,
    PTA_LVecBase4f,
)

from world_builder.utils import filled

__all__ = [
    "MAX_BOLT_LIGHTS",
    "BoltLight",
    "bind_lightning_light",
    "clear_lightning_light",
    "segment_fluence",
    "segment_irradiance",
    "set_lightning_light",
]

#: The most bolts lighting the scene at once (lightning_light.glsl's)
MAX_BOLT_LIGHTS = 2

_INPUTS: dict | None = None


def _inputs() -> dict:
    global _INPUTS
    if _INPUTS is None:
        _INPUTS = {
            "uLightningCount": filled(PTA_int, 1),
            "uLightningA": filled(PTA_LVecBase4f, MAX_BOLT_LIGHTS),
            "uLightningB": filled(PTA_LVecBase4f, MAX_BOLT_LIGHTS),
            "uLightningI": filled(PTA_LVecBase4f, MAX_BOLT_LIGHTS),
            "uLightningAmbient": filled(PTA_LVecBase3f, 1),
        }
    return _INPUTS


def bind_lightning_light(node: NodePath) -> None:
    """Give *node* (a lit root: its shaders include
    ``lightning_light.glsl``) the scene's lightning inputs (none lit until
    :func:`set_lightning_light`)."""
    node.set_shader_inputs(**_inputs())


class BoltLight:
    """A lit bolt as a line light.

    :ivar a: one end, relative to the camera, render frame, metres
    :ivar b: the other end
    :ivar light: linear rgb per metre of it, before exposure
    :ivar radius: its core's radius, metres (the light is held inside it)
    """

    __slots__ = ("a", "b", "light", "radius")

    def __init__(
        self, a: ArrayLike, b: ArrayLike, light: ArrayLike, radius: float = 5.0
    ) -> None:
        self.a = np.asarray(a, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)
        self.light = np.asarray(light, dtype=np.float64)
        self.radius = float(radius)


def set_lightning_light(
    bolts: Sequence[BoltLight], ambient: ArrayLike = (0.0, 0.0, 0.0)
) -> None:
    """This frame's lightning light: at most :data:`MAX_BOLT_LIGHTS` bolts
    (give the nearest first) and the flashes' sky light (linear rgb, before
    exposure)."""
    inputs = _inputs()
    used = list(bolts)[:MAX_BOLT_LIGHTS]
    for i, bolt in enumerate(used):
        inputs["uLightningA"][i] = LVecBase4f(*bolt.a, bolt.radius)
        inputs["uLightningB"][i] = LVecBase4f(*bolt.b, 0.0)
        inputs["uLightningI"][i] = LVecBase4f(*bolt.light, 0.0)
    inputs["uLightningCount"][0] = len(used)
    inputs["uLightningAmbient"][0] = LVecBase3f(*np.asarray(ambient, dtype=float))


def clear_lightning_light() -> None:
    """No lightning light."""
    set_lightning_light([])


def lightning_light_state() -> tuple[int, np.ndarray]:
    """:returns: (the bolts lit, the flashes' sky light) as now set"""
    inputs = _inputs()
    return int(inputs["uLightningCount"][0]), np.array(inputs["uLightningAmbient"][0])


# ── the shader's line light, twins ──────────────────────────────────────────


def segment_irradiance(
    x: ArrayLike, n: ArrayLike, a: ArrayLike, b: ArrayLike, radius: float = 0.0
) -> np.ndarray:
    """``segmentIrradiance``: the irradiance at *x* (..., 3) facing *n*
    from the line *a*-*b* of intensity 1 per metre, clamped at 0."""
    x = np.asarray(x, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-3:
        return np.zeros(x.shape[:-1])
    u = axis / length
    d = a - x
    along = d @ u
    h2 = np.maximum(np.sum(d * d, -1) - along**2, max(radius * radius, 1e-6))
    t0, t1 = along, along + length
    r0, r1 = np.sqrt(t0**2 + h2), np.sqrt(t1**2 + h2)
    nu = n @ u
    k = np.sum(n * d, -1) - along * nu
    e = k * (t1 / r1 - t0 / r0) / h2 - nu * (1.0 / r1 - 1.0 / r0)
    return np.maximum(e, 0.0)


def segment_fluence(
    x: ArrayLike, a: ArrayLike, b: ArrayLike, radius: float = 0.0
) -> np.ndarray:
    """``segmentFluence``: the integral of 1 / r^2 along *a*-*b* at *x*."""
    x = np.asarray(x, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-3:
        return np.zeros(x.shape[:-1])
    u = axis / length
    d = a - x
    along = d @ u
    h = np.sqrt(np.maximum(np.sum(d * d, -1) - along**2, max(radius * radius, 1e-6)))
    return (np.arctan((along + length) / h) - np.arctan(along / h)) / h
