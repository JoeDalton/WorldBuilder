"""
The star's corona: its envelope, an emissive, optically thin shell of light
round it out to ``reach`` radii, seen against space and from inside it.

Its brightness falls as r^-k; its structure (:class:`CoronaField`) is either
the random rays of a noise of direction (``rays``) or the shape of a dipole
magnetic field (``dipole``): bright helmets over the closed loops under the
cusp, the streamer sheet past it round the magnetic equator (warped), dim
coronal holes over the poles with thin plumes along their open lines.

The light along a ray is summed by ``shaders/envelope.glsl``'s frame (the ray
in the body's frame, from the camera to the envelope's edge, in the angle
substitution s = h tan(theta) that makes r^-k smooth) and
``sky/shaders/corona.glsl``'s model. This module holds the look
(:class:`CoronaLook`, world file ``corona``, beside ``is_star: true``),
what the shader is given (:func:`shader_inputs`) and the NumPy twins (:func:`corona`,
:func:`dipole_field`).
"""

from __future__ import annotations

import enum
import functools
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from world_builder.hash_noise import fbm, value_noise

__all__ = [
    "CORONA_SEED",
    "PLUME_FREQUENCY",
    "CoronaField",
    "CoronaLook",
    "corona",
    "corona_beta",
    "dipole_field",
    "dipole_noises",
    "envelope_arc",
    "shader_inputs",
]

#: The noises' seed offsets (the GLSL's seed + ...)
CORONA_SEED = 53
WARP_SEED = 59
PLUME_SEED = 61
#: The plumes' noise frequency (over the unit sphere of directions): thin
PLUME_FREQUENCY = 24.0
#: The sheet's warp noise frequency: a few folds round the star
WARP_FREQUENCY = 1.5
#: The field line tops (shares of the cusp) over which the helmets fade out
#: (soft edges)
HELMET_FROM = 0.6
HELMET_TO = 1.4


class CoronaField(enum.Enum):
    """The corona's structure."""

    #: random rays: a noise of direction, brighter toward the equator
    RAYS = "rays"
    #: a dipole field's: helmets, the streamer sheet, holes and plumes
    DIPOLE = "dipole"


@dataclass(frozen=True)
class CoronaLook:
    """The star's corona (world file ``corona``, beside ``is_star: true``):
    its light, fall-off, reach and structure. Sizes in its radii; the gain a
    share of the disc's light.

    :ivar gain_light: its light just past the limb, seen from afar (the Sun's
        ~1e-6, shown in eclipses)
    :ivar falloff_exponent: k, its light falling as r^-k (over 2: finite)
    :ivar reach_radii: where it has faded out, radii from the centre
    :ivar colour: its tint over the star's light, linear
    :ivar magnetic_field_shape: its structure (:class:`CoronaField`)
    :ivar ray_contrast: the rays' contrast (``rays``)
    :ivar helmet_brightening: the closed loops' and the sheet's brightening (``dipole``:
        their light 1 + helmet_brightening)
    :ivar polar_hole_light: the open field's light over the poles (``dipole``)
    :ivar cusp_radii: where the loops open, radii from the centre (``dipole``;
        the Sun's ~2.5): the helmets' tips, the sheet's base
    :ivar streamer_sheet_half_width: the streamer sheet's half thickness, as the sine of
        the magnetic latitude (``dipole``)
    :ivar streamer_sheet_fold: how far the sheet folds off the magnetic
        equator, the same (``dipole``)
    :ivar polar_plume_contrast: the plumes' contrast over the holes (``dipole``)
    :ivar tilt_deg: the dipole's tilt off the star's pole, degrees (``dipole``)
    :ivar seed: its noises' seed
    """

    gain_light: float = 1e-4
    falloff_exponent: float = 4.0
    reach_radii: float = 6.0
    colour: tuple[float, float, float] = (1.0, 1.0, 1.0)
    magnetic_field_shape: CoronaField = CoronaField.DIPOLE
    ray_contrast: float = 0.5
    helmet_brightening: float = 1.5
    polar_hole_light: float = 0.35
    cusp_radii: float = 2.5
    streamer_sheet_half_width: float = 0.12
    streamer_sheet_fold: float = 0.15
    polar_plume_contrast: float = 0.6
    tilt_deg: float = 10.0
    seed: int = 7

    def __post_init__(self) -> None:
        for name in (
            "gain_light",
            "ray_contrast",
            "helmet_brightening",
            "polar_hole_light",
            "streamer_sheet_fold",
            "polar_plume_contrast",
        ):
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name}: must not be negative")
        if any(not c >= 0.0 for c in self.colour):
            raise ValueError("colour: must not be negative")
        if not self.falloff_exponent > 2.0:
            raise ValueError("falloff_exponent: must be over 2 (a finite corona)")
        if not self.reach_radii > 1.0:
            raise ValueError("reach_radii: must be past the surface (> 1)")
        if not 1.0 < self.cusp_radii:
            raise ValueError("cusp_radii: must be past the surface (> 1)")
        if not self.streamer_sheet_half_width > 0.0:
            raise ValueError("streamer_sheet_half_width: must be positive")
        if not isinstance(self.magnetic_field_shape, CoronaField):
            raise ValueError(
                f"magnetic_field_shape: {self.magnetic_field_shape!r} is not a "
                "CoronaField"
            )


@functools.cache
def corona_beta(k: float) -> float:
    """:returns: the integral of cos^(k - 2) over (-pi/2, pi/2): the
    corona's column at the limb seen from afar (its brightness's unit)"""
    return math.sqrt(math.pi) * math.gamma((k - 1.0) / 2.0) / math.gamma(k / 2.0)


def shader_inputs(look: CoronaLook) -> dict[str, tuple]:
    """:returns: ``corona.glsl``'s inputs for *look* (as plain tuples:
    ``uCorona``, ``uCoronaDipole``, ``uCoronaShape``, ``uCoronaColour``,
    ``uCoronaField``, ``uCoronaGain``)"""
    k = float(look.falloff_exponent)
    return {
        "uCorona": (
            k,
            corona_beta(k),
            float(look.ray_contrast),
            float(look.reach_radii),
        ),
        "uCoronaDipole": (
            float(look.helmet_brightening),
            float(look.polar_hole_light),
            float(look.cusp_radii),
            float(look.streamer_sheet_half_width),
        ),
        "uCoronaShape": (
            float(look.streamer_sheet_fold),
            float(look.polar_plume_contrast),
            math.radians(look.tilt_deg),
            0.0,
        ),
        "uCoronaColour": tuple(float(c) for c in look.colour),
        "uCoronaField": 1 if look.magnetic_field_shape is CoronaField.DIPOLE else 0,
        "uCoronaGain": float(look.gain_light),
    }


# ── the twins (shaders/envelope.glsl, sky/shaders/corona.glsl) ──────────────


def _smoothstep(e0: float, e1: float, x: ArrayLike) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def envelope_arc(h: float, tc: float, top: float) -> tuple[float, float]:
    """``envelopeArc``: the angles (theta, s = h tan(theta) from the ray's
    closest approach) of the ray from the camera (tc ahead of its closest
    approach) to where it leaves the sphere of radius *top*; empty (theta1
    <= theta0) when it does not reach it ahead."""
    h = max(h, 1e-4)
    if h >= top:
        return 0.0, 0.0
    t0 = math.atan2(-tc, h)
    t1 = math.atan2(math.sqrt(top * top - h * h), h)
    return t0, t1


def dipole_noises(n: ArrayLike, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``coronaNoises``: the sheet's folds and the plumes in directions *n*
    ((..., 3), unit, the star's frame), each in [0, 1]."""
    n = np.asarray(n, dtype=np.float64)
    folds = value_noise(n * WARP_FREQUENCY + 3.0, int(seed) + WARP_SEED)
    plume = value_noise(n * PLUME_FREQUENCY, int(seed) + PLUME_SEED)
    return folds, plume


def dipole_field(
    q: ArrayLike, look: CoronaLook, noises: tuple | None = None
) -> np.ndarray:
    """``coronaDipole``: the dipole structure's light at points *q* ((..., 3),
    the star's frame, radii) against a plain r^-k corona's: 1 + helmet_brightening over
    the loops that close under the cusp and in the sheet past it, the holes'
    (with their plumes) over the open field. *noises*: :func:`dipole_noises`'
    (None: read at q's own directions; the shader reads them once a ray)."""
    q = np.asarray(q, dtype=np.float64)
    r = np.linalg.norm(q, axis=-1)
    n = q / r[..., None]
    tilt = math.radians(look.tilt_deg)
    axis = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    folds, plume = dipole_noises(n, look.seed) if noises is None else noises
    mu = n @ axis - look.streamer_sheet_fold * (2.0 * folds - 1.0)
    apex = r / np.maximum(1.0 - mu * mu, 1e-4)  # its field line's top
    cusp = look.cusp_radii
    closed = 1.0 - _smoothstep(HELMET_FROM * cusp, HELMET_TO * cusp, apex)
    sheet = np.exp(-((mu / look.streamer_sheet_half_width) ** 2)) * _smoothstep(
        0.85 * cusp, cusp, r
    )
    open_ = look.polar_hole_light * np.maximum(
        1.0 + look.polar_plume_contrast * (2.0 * plume - 1.0), 0.0
    )
    bright = np.maximum(closed, sheet)
    return open_ + (1.0 + look.helmet_brightening - open_) * bright


def corona(
    o: ArrayLike,
    d: ArrayLike,
    h: float,
    tc: float,
    look: CoronaLook,
    steps: int,
) -> float:
    """``sunCorona`` for one ray (o the camera from the star's centre, d the
    ray, its frame, radii; h its impact, tc its closest approach from the
    camera): its light against the limb's seen from afar, structure and all."""
    k, reach = look.falloff_exponent, look.reach_radii
    if (h <= 1.0 and tc > 0.0) or h >= reach or steps <= 0:
        return 0.0  # into the disc ahead (behind the camera: the corona)
    h = max(h, 1e-4)
    t0, t1 = envelope_arc(h, tc, reach)
    if t1 <= t0:
        return 0.0
    span = (t1 - t0) / steps
    theta = t0 + (np.arange(steps) + 0.5) * span
    weight = np.cos(theta) ** (k - 2.0)
    o = np.asarray(o, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    nearest = o + d * max(tc, 0.0)  # where the ray passes nearest
    length = float(np.linalg.norm(nearest))
    dirq = nearest / length
    if look.magnetic_field_shape is CoronaField.DIPOLE:
        q = o + d * (tc + h * np.tan(theta))[:, None]
        noises = dipole_noises(dirq, look.seed)
        total = float(np.sum(weight * dipole_field(q, look, noises)))
    else:
        n = float(
            fbm(
                (dirq * 4.0 + [0.0, 0.0, 0.3 * length])[None],
                int(look.seed) + CORONA_SEED,
                2,
            )[0]
        )
        equator = 1.0 - abs(dirq[2])
        streamer = max(
            1.0 + look.ray_contrast * (2.0 * n - 1.0 + 0.5 * (equator - 0.5)), 0.0
        )
        total = float(np.sum(weight)) * streamer
    light = h ** (1.0 - k) * total * span / corona_beta(k)
    return light * (1.0 - float(_smoothstep(0.7 * reach, reach, h)))
