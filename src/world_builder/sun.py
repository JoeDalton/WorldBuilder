"""
The sun's geometry: what a point sees of the sun.

The sun stays a *directional* light for every shader, but it is a sphere
(:class:`world_builder.world.SunLook` ``position`` and ``radius``) whose
direction, angular size and brightness are derived where they are used: per
body, per camera, per tracked node or per pixel (see ``SUN_PLAN.md``). A sun
with no position is the sun at infinity: one direction, one angular radius,
gain 1 everywhere.

Brightness: every tuned irradiance (the terrain's sun colour, the air's
``sun_intensity``, the clouds' ``sun_brightness``) holds at the reference
distance and is multiplied by::

    gain(d) = (d_ref / d)^2 * artist(d / R)

where ``artist`` is the look's ``gain_points``, interpolated in log-log and
clamped at both ends. The disc's radiance does not change with distance (only
its solid angle does), so ``sun_radiance`` is never scaled.

Usage::

    sun = SunGeometry(look, anchor=home_planet_position)
    sun.direction_at(points)        # (n, 3) unit vectors toward the centre
    sun.angular_radius_at(points)   # (n,) radians, asin(R / d)
    sun.colour_at(points)           # (n, 3) look.color * gain
    lut = sun.gain_lut()            # the artist curve, for the shaders
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from world_builder.world import SunLook

__all__ = [
    "GAIN_LUT_SIZE",
    "SOLAR_RADIUS_M",
    "GainLut",
    "SunGeometry",
    "representative_point",
    "sphere_light_cosine",
    "widened_a",
]

#: The Sun's radius, metres (IAU nominal): the shipped worlds' sun
SOLAR_RADIUS_M = 6.957e8
#: Texels of the gain table
GAIN_LUT_SIZE = 64


@dataclass(frozen=True)
class GainLut:
    """The artist's curve as a 1D table, for shaders that evaluate the gain
    per pixel: ``gain = (d_ref / d)^2 * table(u)``, with
    ``u = (log(d / R) - log_lo) / (log_hi - log_lo)`` clamped to [0, 1].
    Texel ``i`` holds ``u = i / (size - 1)``: a linearly filtered texture is
    read at ``(u * (size - 1) + 0.5) / size``.

    :ivar values: (size,) float32 factors
    :ivar log_lo: log of the first texel's distance, in sun radii
    :ivar log_hi: log of the last's
    """

    values: NDArray[np.float32]
    log_lo: float
    log_hi: float


class SunGeometry:
    """The sun of a :class:`SunLook`, seen from any point.

    :ivar look: the look it was made from
    :ivar positioned: whether the sun has a position (else it is at infinity)
    :ivar reference_distance_m: the distance the look's brightness holds at
        (None at infinity)
    """

    def __init__(self, look: SunLook, anchor: ArrayLike | None = None) -> None:
        """
        :param look: the sun
        :param anchor: where the reference distance is measured from when the
            look gives none (the world's first body)
        :raises ValueError: a positioned sun with no reference distance and no
            anchor
        """
        self.look = look
        self.positioned = look.position is not None
        self._color = np.asarray(look.color, dtype=np.float64)
        self.reference_distance_m: float | None = None
        if not self.positioned:
            direction = np.asarray(look.direction, dtype=np.float64)
            self._direction = direction / np.linalg.norm(direction)
            return
        self._position = np.asarray(look.position, dtype=np.float64)
        self._radius = float(look.radius)
        if look.reference_distance is not None:
            self.reference_distance_m = float(look.reference_distance)
        elif anchor is not None:
            offset = self._position - np.asarray(anchor, dtype=np.float64)
            self.reference_distance_m = float(np.linalg.norm(offset))
        else:
            raise ValueError(
                "a sun with a position needs a reference_distance when the "
                "world has no body"
            )
        pairs = np.asarray(look.gain_points, dtype=np.float64).reshape(-1, 2)
        self._log_d = np.log(pairs[:, 0])
        self._log_f = np.log(pairs[:, 1])

    # ── per point ───────────────────────────────────────────────────────────

    def _to_sun(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: sun centre - points, metres"""
        return self._position - np.asarray(points, dtype=np.float64)

    def direction_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the unit vector toward the sun's centre at *points*
        ((n, 3) or (3,)); any unit vector at the centre itself"""
        points = np.asarray(points, dtype=np.float64)
        if not self.positioned:
            return np.broadcast_to(self._direction, points.shape).copy()
        offset = self._to_sun(points)
        norm = np.linalg.norm(offset, axis=-1, keepdims=True)
        at_centre = norm == 0.0
        offset = np.where(at_centre, (0.0, 0.0, 1.0), offset)
        return offset / np.where(at_centre, 1.0, norm)

    def distance_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the distance to the sun's centre, metres (inf at
        infinity)"""
        points = np.asarray(points, dtype=np.float64)
        if not self.positioned:
            return np.full(points.shape[:-1], np.inf)
        return np.linalg.norm(self._to_sun(points), axis=-1)

    def angular_radius_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the disc's angular radius at *points*, radians: asin(R /
        d), half the sky (pi / 2) inside the sun"""
        points = np.asarray(points, dtype=np.float64)
        if not self.positioned:
            return np.full(points.shape[:-1], float(self.look.angular_radius))
        d = self.distance_at(points)
        with np.errstate(divide="ignore"):
            return np.arcsin(np.minimum(self._radius / d, 1.0))

    def _artist(self, d_radii: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._log_d.size == 0:
            return np.ones_like(d_radii)
        with np.errstate(divide="ignore"):
            log_d = np.log(d_radii)
        return np.exp(np.interp(log_d, self._log_d, self._log_f))

    def gain_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the brightness factor at *points*: (d_ref / d)^2 times the
        artist's curve; 1 at infinity"""
        points = np.asarray(points, dtype=np.float64)
        if not self.positioned:
            return np.ones(points.shape[:-1])
        d = self.distance_at(points)
        with np.errstate(divide="ignore"):
            inverse_square = (self.reference_distance_m / d) ** 2
        return inverse_square * self._artist(d / self._radius)

    def colour_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the sunlight above any air at *points*: the look's colour
        times :meth:`gain_at`"""
        return self.gain_at(points)[..., None] * self._color

    # ── for the shaders ─────────────────────────────────────────────────────

    def gain_lut(self, size: int = GAIN_LUT_SIZE) -> GainLut:
        """:returns: the artist's curve over its points' span (constant
        beyond); a table of ones without a curve"""
        if not self.positioned or self._log_d.size == 0:
            return GainLut(np.ones(size, dtype=np.float32), 0.0, 1.0)
        lo, hi = float(self._log_d[0]), float(self._log_d[-1])
        if hi == lo:  # one point: a constant
            hi = lo + 1.0
        log_d = np.linspace(lo, hi, size)
        values = self._artist(np.exp(log_d)).astype(np.float32)
        return GainLut(values, lo, hi)

    def __repr__(self) -> str:
        if not self.positioned:
            return f"SunGeometry(direction={tuple(self._direction)})"
        return (
            f"SunGeometry(position={tuple(self._position)}, "
            f"radius={self._radius:g}, d_ref={self.reference_distance_m:g})"
        )


# ── a surface lit by a sphere (shaders/sun_light.glsl's twins) ───────────────


def sphere_light_cosine(n_dot_l: ArrayLike, sin_radius: float) -> np.ndarray:
    """``sphereLightCosine``: a uniform sphere's light on a surface, against
    a point's at normal incidence (max(N.L, 0) while the disc is wholly up)."""
    c = np.asarray(n_dot_l, dtype=np.float64)
    s2 = float(sin_radius) ** 2
    if s2 <= 0.0:
        return np.maximum(c, 0.0)
    sin_theta = np.sqrt(np.maximum(1.0 - c * c, 1e-12))
    x = math.sqrt(1.0 / s2 - 1.0)
    y = -x * (c / sin_theta)
    sty = sin_theta * np.sqrt(np.maximum(1.0 - y * y, 0.0))
    e = (c * np.arccos(np.clip(y, -1.0, 1.0)) - x * sty) * s2 + np.arctan(sty / x)
    cut = np.maximum(e, 0.0) / (math.pi * s2)
    return np.where(c * c > s2, np.maximum(c, 0.0), cut)


def representative_point(
    r: ArrayLike, toward: ArrayLike, sin_radius: float
) -> np.ndarray:
    """``sunRepresentativeL``: toward the disc's point nearest the ray r, the
    disc's centre *toward*."""
    r = np.asarray(r, dtype=np.float64)
    centre = np.asarray(toward, dtype=np.float64)
    to_ray = np.sum(centre * r, axis=-1, keepdims=True) * r - centre
    length = np.linalg.norm(to_ray, axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(length > 0.0, np.clip(sin_radius / length, 0.0, 1.0), 0.0)
    p = centre + to_ray * share
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def widened_a(a: ArrayLike, sin_radius: float) -> np.ndarray:
    """``sunWidenedA``: the GGX a a sphere widens a lobe to."""
    return np.clip(np.asarray(a, dtype=np.float64) + 0.5 * sin_radius, 0.0, 1.0)
