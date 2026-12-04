"""
The sun's geometry: what a point sees of the sun.

The sun stays a *directional* light for every shader, but it is a sphere:
the world's star, a body (:class:`world_builder.world.BodyLook` with a
:class:`~world_builder.world.StarLook`), whose direction, angular size and
brightness are derived where they are used: per body, per camera, per
tracked node or per pixel (see ``SUN_PLAN.md``).

Brightness: every tuned irradiance (the terrain's sun colour, the air's
``scattered_sunlight_gain``, the clouds' ``sun_brightness``) holds at the reference
distance and is multiplied by::

    gain(d) = (d_ref / d)^2 * artist(d / R)

where ``artist`` is the look's ``brightness_curve_points``, interpolated in log-log and
clamped at both ends. The disc's radiance does not change with distance (only
its solid angle does), so ``sun_radiance`` is never scaled.

Usage::

    sun = StarGeometry(position, radius, star, anchor=home_planet_position)
    sun.direction_at(points)        # (n, 3) unit vectors toward the centre
    sun.angular_radius_at(points)   # (n,) radians, asin(R / d)
    sun.colour_at(points)           # (n, 3) star.colour * gain
    lut = sun.gain_lut()            # the artist curve, for the shaders
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from world_builder.world import StarLook

__all__ = [
    "GAIN_LUT_SIZE",
    "SOLAR_RADIUS_M",
    "GainLut",
    "StarGeometry",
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


class StarGeometry:
    """The world's star seen from any point: a sphere of *radius* at
    *position*, its light a :class:`StarLook`'s.

    :ivar star: its look (colour, brightness curve, surface)
    :ivar position: its centre, world frame, metres
    :ivar radius: metres
    :ivar reference_distance_m: the distance the star's colour (and every
        tuned brightness) holds at
    """

    def __init__(
        self,
        position: ArrayLike,
        radius: float,
        star: StarLook,
        anchor: ArrayLike | None = None,
    ) -> None:
        """
        :param position: its centre, world frame, metres
        :param radius: metres
        :param star: its light
        :param anchor: where the reference distance is measured from when the
            star gives none (the world's home body)
        :raises ValueError: no reference distance and no anchor
        """
        self.star = star
        self._colour = np.asarray(star.colour, dtype=np.float64)
        self._position = np.asarray(position, dtype=np.float64)
        self._radius = float(radius)
        if not self._radius > 0.0:
            raise ValueError(f"radius: {radius!r} is not a positive length")
        if star.reference_distance_m is not None:
            self.reference_distance_m = float(star.reference_distance_m)
        elif anchor is not None:
            offset = self._position - np.asarray(anchor, dtype=np.float64)
            self.reference_distance_m = float(np.linalg.norm(offset))
        else:
            raise ValueError(
                "a star needs a reference_distance_m when the world has no home body"
            )
        pairs = np.asarray(star.brightness_curve_points, dtype=np.float64).reshape(
            -1, 2
        )
        self._log_d = np.log(pairs[:, 0])
        self._log_f = np.log(pairs[:, 1])

    @property
    def position(self) -> NDArray[np.float64]:
        """Its centre, world frame, metres."""
        return self._position.copy()

    @property
    def radius(self) -> float:
        """Its radius, metres."""
        return self._radius

    # ── per point ───────────────────────────────────────────────────────────

    def _to_sun(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: sun centre - points, metres"""
        return self._position - np.asarray(points, dtype=np.float64)

    def direction_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the unit vector toward the sun's centre at *points*
        ((n, 3) or (3,)); any unit vector at the centre itself"""
        offset = self._to_sun(points)
        norm = np.linalg.norm(offset, axis=-1, keepdims=True)
        at_centre = norm == 0.0
        offset = np.where(at_centre, (0.0, 0.0, 1.0), offset)
        return offset / np.where(at_centre, 1.0, norm)

    def distance_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the distance to the sun's centre, metres"""
        return np.linalg.norm(self._to_sun(points), axis=-1)

    def angular_radius_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the disc's angular radius at *points*, radians: asin(R /
        d), half the sky (pi / 2) inside the sun"""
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
        artist's curve"""
        d = self.distance_at(points)
        with np.errstate(divide="ignore"):
            inverse_square = (self.reference_distance_m / d) ** 2
        return inverse_square * self._artist(d / self._radius)

    def colour_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """:returns: the sunlight above any air at *points*: the star's colour
        times :meth:`gain_at`"""
        return self.gain_at(points)[..., None] * self._colour

    # ── for the shaders ─────────────────────────────────────────────────────

    def gain_lut(self, size: int = GAIN_LUT_SIZE) -> GainLut:
        """:returns: the artist's curve over its points' span (constant
        beyond); a table of ones without a curve"""
        if self._log_d.size == 0:
            return GainLut(np.ones(size, dtype=np.float32), 0.0, 1.0)
        lo, hi = float(self._log_d[0]), float(self._log_d[-1])
        if hi == lo:  # one point: a constant
            hi = lo + 1.0
        log_d = np.linspace(lo, hi, size)
        values = self._artist(np.exp(log_d)).astype(np.float32)
        return GainLut(values, lo, hi)

    def __repr__(self) -> str:
        return (
            f"StarGeometry(position={tuple(self._position)}, "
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
