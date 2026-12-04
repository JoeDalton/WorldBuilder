"""
The light a planet's lava sends up, for the clouds over it and the ground
round it (``shaders/lava_light.glsl``'s ``lavaShare``, read by
``cloud_shading.glsl``'s ``lavaUnderglow`` and the lava variant of
``terrain_frag.glsl``).

A glowing plane lights a point at height z above it mostly from within
about z of the point under it: the light there is the lava's radiance times
the share of the ground within that radius that is lava. The bake holds that
share at four radii (:data:`LIGHT_LEVELS`: about 5, 9, 19 and 38 km on the
volcanic planet, at a face's centre), one channel each of an RGBA cube map;
the shaders pick between them by the height above the lava. The lava
counted:

* the sea (the ground under sea level, its share smooth across the coasts,
  :data:`COAST_BAND_M`);
* the rivers (each step of a traced path, its width times its step);
* the ``lava_river`` volcanoes' crater lakes (their area).

An erupting volcano's open vent lights its pyrocumulus from close by, far
brighter than a blur kilometres wide would hold: the cloud shader lights the
column from the vent itself (``cloud_shading.glsl``'s ``VENT_GLOW``), and
the bake leaves it out (the ground round the cone does not see into its
crater).

The small ones are splatted in by area with a Gaussian a texel wide. Each
coarser level is the one before averaged over its texels, on padded cube
grids, so the blur is seamless across the faces' edges
(:func:`clouds.weather.sample_padded_cube`).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from panda3d.core import Texture

    from world_builder.ocean.lava import LavaLook
    from world_builder.terrain.planet import PlanetSpec

__all__ = [
    "COAST_BAND_M",
    "LAVA_LIGHT_SIZE",
    "LIGHT_LEVELS",
    "LavaGlow",
    "LavaLight",
    "build_lava_light_texture",
    "lava_light_colour",
    "lava_share_cube",
    "no_lava_light_texture",
    "texel_m",
]

#: The bake's size, texels a face edge (4.7 km at a face's centre on the
#: volcanic planet)
LAVA_LIGHT_SIZE = 256
#: Its levels, one a channel: the bake's own texels, then each twice as wide
LIGHT_LEVELS = 4
#: The sea's share falls from 1 to 0 over this height about sea level, m (a
#: texel spans a coast smoothly, not as a step)
COAST_BAND_M = 150.0


@dataclass(frozen=True)
class LavaGlow:
    """The lava's light on what is round it (a lava look's ``glow``).

    :ivar cloud_gain: on the clouds' undersides, times the lava's radiance
        and the share of lava below (1: as a white cloud over a lava sea
        wholly lit by it)
    :ivar ground_gain: on the ground, likewise (well under 1: flat ground
        sees the lava only at a grazing angle; the light is mostly the air's
        and the clouds' over it)
    """

    cloud_gain: float
    ground_gain: float

    def __post_init__(self) -> None:
        for name in ("cloud_gain", "ground_gain"):
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is negative")


def texel_m(radius_m: float, size: int = LAVA_LIGHT_SIZE) -> float:
    """:returns: a texel's width at a face's centre, metres (the shaders'
    level 0)"""
    return 2.0 * radius_m / size


def _padded_dirs(size: int, offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """:func:`sky.starfield.padded_cube_directions` moved by *offset* texels
    (s, t)."""
    from world_builder.sky.starfield import CUBE_FACES

    s = (np.arange(-1, size + 1) + 0.5 + offset[0]) / size * 2.0 - 1.0
    t = (np.arange(-1, size + 1) + 0.5 + offset[1]) / size * 2.0 - 1.0
    tc, sc = np.meshgrid(t, s, indexing="ij")
    out = np.empty((6, size + 2, size + 2, 3))
    for face, (major, s_axis, t_axis) in enumerate(CUBE_FACES):
        d = major + sc[..., None] * s_axis + tc[..., None] * t_axis
        out[face] = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return out


def _features(spec: PlanetSpec) -> list[tuple[np.ndarray, float]]:
    """:returns: the small lava's [(direction, area m^2)]: the rivers' steps,
    the crater lakes"""
    out: list[tuple[np.ndarray, float]] = []
    liquids = spec.river_paths
    if liquids is not None:
        for river in liquids.rivers:
            points = np.asarray(river.points, dtype=np.float64)
            if len(points) < 2:
                continue
            steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
            lengths = np.concatenate([[0.0], steps]) + np.concatenate([steps, [0.0]])
            for point, length in zip(points, 0.5 * lengths, strict=True):
                out.append((point / np.linalg.norm(point), river.width_m * length))
        for lake in liquids.lakes:
            out.append((np.asarray(lake.centre), math.pi * lake.radius_m**2))
    return out


def _splat(level: np.ndarray, dirs: np.ndarray, spec: PlanetSpec, size: int) -> None:
    """Add the small lava (:func:`_features`) to *level* (a padded share
    grid on *dirs*), each a Gaussian a texel wide holding its area."""
    from scipy.spatial import cKDTree

    features = _features(spec)
    if not features:
        return
    radius = spec.radius_m
    sigma = texel_m(radius, size)
    flat = dirs.reshape(-1, 3)
    tree = cKDTree(flat)
    out = level.reshape(-1)
    reach = 3.0 * sigma / radius
    for centre, area in features:
        near = tree.query_ball_point(centre, reach)
        if not near:
            continue
        d = np.linalg.norm(flat[near] - centre, axis=1) * radius
        out[near] += area * np.exp(-0.5 * (d / sigma) ** 2) / (2.0 * math.pi * sigma**2)


@functools.cache
def lava_share_cube(spec: PlanetSpec, size: int = LAVA_LIGHT_SIZE) -> np.ndarray:
    """The share of the ground that is lava round each direction, at each
    of :data:`LIGHT_LEVELS` radii (cached per process).

    :param spec: the planet (resolved: its rivers traced)
    :returns: (6, size, size, LIGHT_LEVELS) float32 in [0, 1], the layout of
        :func:`sky.starfield.cube_directions`
    """
    from world_builder.clouds.weather import sample_padded_cube
    from world_builder.sky.starfield import cube_directions

    planet = spec.evaluator()
    dirs = _padded_dirs(size)
    elevation = planet.sample_dirs(
        dirs.reshape(-1, 3), min_wavelength=texel_m(spec.radius_m, size)
    )[0].reshape(dirs.shape[:-1])
    level = np.clip(0.5 - elevation / COAST_BAND_M, 0.0, 1.0)
    _splat(level, dirs, spec, size)
    level = np.minimum(level, 1.0)
    targets = cube_directions(size).reshape(-1, 3)
    channels = [sample_padded_cube(level, targets)]
    n = size
    for _ in range(1, LIGHT_LEVELS):
        n //= 2
        # Each coarse texel the mean of the finer level over its four
        # quarters
        level = np.mean(
            [
                sample_padded_cube(level, _padded_dirs(n, o).reshape(-1, 3))
                for o in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25))
            ],
            axis=0,
        ).reshape(6, n + 2, n + 2)
        channels.append(sample_padded_cube(level, targets))
    return (
        np.stack(channels, axis=-1)
        .reshape(6, size, size, LIGHT_LEVELS)
        .astype(np.float32)
    )


def lava_light_colour(look: LavaLook, radius_m: float, exposure: float) -> np.ndarray:
    """:returns: (3,) the lava's mean radiance, linear: its emission gain
    (its magma's light is 1 on average, luminance) in the hue its far look
    shows (``magmaLight`` over a footprint wider than every scale, matched
    to the display at *exposure*: :class:`magma.MagmaInputs`). The near
    mean's own hue is the dark crust's deep red: the screen shows the hot
    cracks' orange, saturated, and the light's colour is matched to that.
    """
    from world_builder.magma import LUMINANCE, heat, light, magma_inputs

    inputs = magma_inputs(look.magma, radius_m, look.emission_gain * exposure)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    k = np.arange(2048) + 0.5
    z = 1.0 - 2.0 * k / 2048
    r = np.sqrt(1.0 - z * z)
    normals = np.stack([r * np.cos(golden * k), r * np.sin(golden * k), z], axis=-1)
    scales = len(look.magma.scales)
    h, column = heat(normals * radius_m, normals, radius_m, scales, 0.0, inputs)
    hue = light(h, column, scales, inputs).mean(axis=0)
    return hue / max(float(hue @ LUMINANCE), 1e-9) * look.emission_gain


def build_lava_light_texture(cube: np.ndarray) -> Texture:
    """The (6, n, n, 4) shares (:func:`lava_share_cube`) as an RGBA16F cube
    map, linearly filtered."""
    from panda3d.core import SamplerState, Texture

    size = cube.shape[1]
    tex = Texture("lava_light")
    tex.setup_cube_map(size, Texture.T_float, Texture.F_rgba16)
    # Panda keeps an RGBA texture's RAM image as BGRA.
    data = np.ascontiguousarray(cube[..., [2, 1, 0, 3]], dtype=np.float32)
    tex.set_ram_image(data.tobytes())
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex


@functools.cache
def no_lava_light_texture() -> Texture:
    """A 1-texel black cube map: no lava (the inputs bound, the light 0)."""
    return build_lava_light_texture(np.zeros((6, 1, 1, LIGHT_LEVELS), np.float32))


@dataclass(frozen=True)
class LavaLight:
    """A lava planet's light, as its shaders take it.

    :ivar texture: :func:`build_lava_light_texture`'s
    :ivar colour: the lava's mean radiance (:func:`lava_light_colour`)
    :ivar texel_m: the bake's level 0 texel, metres (:func:`texel_m`)
    :ivar glow: the gains
    """

    texture: Texture
    colour: tuple[float, float, float]
    texel_m: float
    glow: LavaGlow

    @classmethod
    def of(cls, spec: PlanetSpec, look: LavaLook, exposure: float) -> LavaLight | None:
        """:returns: *spec*'s lava's light under *look*'s glow, its colour
        as seen at *exposure* (:func:`lava_light_colour`); None for a look
        without one"""
        if look.glow is None:
            return None
        return cls(
            build_lava_light_texture(lava_share_cube(spec)),
            tuple(float(c) for c in lava_light_colour(look, spec.radius_m, exposure)),
            texel_m(spec.radius_m),
            look.glow,
        )

    def inputs(self, gain: float) -> tuple[Texture, tuple[float, float, float, float]]:
        """:returns: the cube map and (the light's colour times *gain*, the
        level 0 texel, metres)"""
        r, g, b = (c * gain for c in self.colour)
        return self.texture, (r, g, b, self.texel_m)
