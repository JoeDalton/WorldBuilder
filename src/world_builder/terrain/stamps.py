"""
Hand-made terrain: heightmap stamps and biome paint masks.

A stamp is a 16-bit grayscale image laid on the planet at a latitude and
longitude, with its own size and rotation. It is defined in its own tangent
frame (an azimuthal-equidistant chart centred on it), so it keeps its shape
anywhere on the planet and does not depend on the game's chart. Blend modes:

``replace``  height = offset + scale * pixel
``add``      height += offset + scale * pixel
``max``      height = max(height, offset + scale * pixel)
``min``      height = min(height, offset + scale * pixel)
``flatten``  height = ground at the stamp's centre + offset + scale * pixel,
             i.e. a level pad (landing zone, base) carrying the image as relief

Each blend fades in over ``falloff`` metres inside the stamp's rectangle.
Images are box-filtered into a mip pyramid; a coarse chunk samples the level
matching its spacing, so it never aliases the stamp.

A paint mask is a colour image whose colours map to biomes (``colours``). It
forces those biomes where painted, blurred by ``falloff`` metres, blended by
``paint_opacity``. Pixels matching no colour leave the procedural biomes alone.

A density paint is a grayscale image of the vegetation density (black none,
white full: ``forest``'s trees, bushes and rocks, and the far forest),
Serious Sam 4's "spray-painting" of forests [SS4 s.22]: it replaces the
procedural density where painted, blurred by ``falloff`` metres, blended by
``paint_opacity`` and by the image's alpha if it has one.

Images load through Panda's PNMImage (in workers too) and are cached per
process by path and modification time.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from world_builder.terrain.biomes import BIOMES
from world_builder.terrain.chart import AzimuthalEquidistantChart, TangentFrame
from world_builder.terrain.noise import smoothstep
from world_builder.terrain.pngio import read_image

BLENDS = ("replace", "add", "max", "min", "flatten")


@dataclass(frozen=True)
class Placement:
    """Where an image lies on the planet.

    :ivar lat_deg: centre latitude, degrees
    :ivar lon_deg: centre longitude, degrees
    :ivar width_m: east-west extent before rotation, metres
    :ivar height_m: north-south extent before rotation, metres
    :ivar rotation_deg: counter-clockwise, degrees
    """

    lat_deg: float
    lon_deg: float
    width_m: float
    height_m: float
    rotation_deg: float = 0.0

    def local(self, dirs: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """:returns: (u, v) in metres in the image's rotated frame, u east, v north"""
        x, y = _chart(self.lat_deg, self.lon_deg, radius).from_dirs(dirs)
        theta = math.radians(self.rotation_deg)
        c, s = math.cos(theta), math.sin(theta)
        return x * c + y * s, -x * s + y * c

    def near(self, dirs: np.ndarray, radius: float) -> np.ndarray:
        """Indices of the directions within the image's bounding cap.

        Every chunk of the planet passes through the stamps, so this cheap
        test keeps the chart maths (singular at the antipode) to the few
        directions that can be inside.

        :returns: (M,) indices into dirs
        """
        up, cos_reach = _cap(
            self.lat_deg, self.lon_deg, self.width_m, self.height_m, radius
        )
        return np.nonzero(dirs @ up > cos_reach)[0]

    def inside(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """:returns: whether each (u, v) of :meth:`local` lies on the image"""
        return (np.abs(u) < self.width_m / 2.0) & (np.abs(v) < self.height_m / 2.0)

    def edge_weight(self, u: np.ndarray, v: np.ndarray, falloff: float) -> np.ndarray:
        """:returns: 1 deep inside, fading to 0 at the rectangle's edge"""
        depth = np.minimum(
            self.width_m / 2.0 - np.abs(u), self.height_m / 2.0 - np.abs(v)
        )
        if falloff <= 0.0:
            return (depth > 0.0).astype(np.float64)
        return smoothstep(0.0, falloff, depth)

    def pixel(
        self, u: np.ndarray, v: np.ndarray, shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """:returns: (row, column) fractional pixel coordinates, top row first"""
        rows, cols = shape
        col = (u / self.width_m + 0.5) * (cols - 1)
        row = (0.5 - v / self.height_m) * (rows - 1)
        return row, col


@dataclass(frozen=True)
class Stamp:
    """A heightmap stamp. See the module docstring for the blend modes.

    :ivar heightmap: image path (absolute, or relative to the working dir;
        world files resolve theirs against the world file's folder). Any image
        Panda reads; a 16-bit grayscale PNG keeps the full precision
    :ivar placement: where it lies
    :ivar height_scale_m: metres per full-white pixel
    :ivar height_offset_m: metres added to every pixel
    :ivar blend_mode: one of :data:`BLENDS`
    :ivar falloff_m: metres over which it fades in from its edges
    """

    heightmap: str
    placement: Placement
    height_scale_m: float = 1000.0
    height_offset_m: float = 0.0
    blend_mode: str = "add"
    falloff_m: float = 0.0

    def __post_init__(self):
        if self.blend_mode not in BLENDS:
            raise ValueError(
                f"unknown blend {self.blend_mode!r}, expected one of {BLENDS}"
            )

    def apply(
        self,
        dirs: np.ndarray,
        elevation: np.ndarray,
        spacing: float,
        radius: float,
        base: float = 0.0,
    ) -> np.ndarray:
        """Blend the stamp into sampled heights.

        :param dirs: (N, 3) sample directions
        :param elevation: (N,) heights so far, metres
        :param spacing: sample spacing, metres (picks the mip level)
        :param radius: planet radius, metres
        :param base: ground height at the stamp's centre, for ``flatten``
        :returns: new (N,) heights
        """
        near = self.placement.near(dirs, radius)
        if near.size == 0:
            return elevation
        u, v = self.placement.local(dirs[near], radius)
        within = self.placement.inside(u, v)
        if not np.any(within):
            return elevation
        inside = near[within]
        u, v = u[within], v[within]
        pyramid = _height_pyramid(self.heightmap, _mtime(self.heightmap))
        image = _pick_level(pyramid, self.placement.width_m, spacing)
        row, col = self.placement.pixel(u, v, image.shape)
        value = ndimage.map_coordinates(image, [row, col], order=1, mode="nearest")
        stamped = self.height_offset_m + self.height_scale_m * value
        current = elevation[inside]
        if self.blend_mode == "replace":
            target = stamped
        elif self.blend_mode == "add":
            target = current + stamped
        elif self.blend_mode == "max":
            target = np.maximum(current, stamped)
        elif self.blend_mode == "min":
            target = np.minimum(current, stamped)
        else:  # flatten
            target = base + stamped
        weight = self.placement.edge_weight(u, v, self.falloff_m)
        out = elevation.copy()
        out[inside] = current + weight * (target - current)
        return out


@dataclass(frozen=True)
class Paint:
    """A biome paint mask.

    :ivar mask: colour image path (as :attr:`Stamp.heightmap`)
    :ivar placement: where it lies
    :ivar colours: ((hex colour, biome name), ...)
    :ivar falloff_m: blur radius, metres, softening painted edges
    :ivar paint_opacity: 1 forces the painted biomes, less blends them in
    :ivar colour_match_tolerance: colour distance (0-1 per channel,
        Euclidean) that counts as a match, for JPEG-ish or anti-aliased masks
    """

    mask: str
    placement: Placement
    colours: tuple[tuple[str, str], ...]
    falloff_m: float = 0.0
    paint_opacity: float = 1.0
    colour_match_tolerance: float = 0.12

    def __post_init__(self):
        for _colour, biome in self.colours:
            if biome not in BIOMES:
                raise ValueError(f"unknown biome {biome!r}, expected one of {BIOMES}")

    def apply(self, dirs: np.ndarray, weights: np.ndarray, radius: float) -> np.ndarray:
        """Force the painted biomes into (N, 6) weights.

        :param dirs: (N, 3) sample directions
        :param weights: (N, 6) normalised biome weights
        :param radius: planet radius, metres
        :returns: new (N, 6) weights, still normalised
        """
        near = self.placement.near(dirs, radius)
        if near.size == 0:
            return weights
        u, v = self.placement.local(dirs[near], radius)
        within = self.placement.inside(u, v)
        if not np.any(within):
            return weights
        inside = near[within]
        u, v = u[within], v[within]
        channels = _paint_channels(
            self.mask,
            _mtime(self.mask),
            self.colours,
            self.colour_match_tolerance,
            self.falloff_m,
            self.placement.width_m,
        )
        row, col = self.placement.pixel(u, v, channels.shape[1:])
        paint = np.stack(
            [
                ndimage.map_coordinates(ch, [row, col], order=1, mode="constant")
                for ch in channels
            ],
            axis=1,
        )
        coverage = (
            np.clip(paint.sum(axis=1, keepdims=True), 0.0, 1.0) * self.paint_opacity
        )
        out = weights.astype(np.float64).copy()
        normalised = paint / np.maximum(paint.sum(axis=1, keepdims=True), 1e-6)
        out[inside] = out[inside] * (1.0 - coverage) + normalised * coverage
        return out.astype(np.float32)


@dataclass(frozen=True)
class DensityPaint:
    """A vegetation density paint mask (VEGETATION_PLAN.md, V1).

    :ivar mask: grayscale image path (as :attr:`Stamp.heightmap`); an alpha
        channel, if any, says where it paints
    :ivar placement: where it lies
    :ivar falloff_m: blur radius, metres, softening painted edges
    :ivar paint_opacity: 1 replaces the procedural density, less blends it in
    """

    mask: str
    placement: Placement
    falloff_m: float = 0.0
    paint_opacity: float = 1.0

    def apply(self, dirs: np.ndarray, density: np.ndarray, radius: float) -> np.ndarray:
        """Paint the density.

        :param dirs: (N, 3) sample directions
        :param density: (N,) the vegetation density in [0, 1]
        :param radius: planet radius, metres
        :returns: new (N,) density
        """
        near = self.placement.near(dirs, radius)
        if near.size == 0:
            return density
        u, v = self.placement.local(dirs[near], radius)
        within = self.placement.inside(u, v)
        if not np.any(within):
            return density
        inside = near[within]
        value, alpha = _density_channels(
            self.mask, _mtime(self.mask), self.falloff_m, self.placement.width_m
        )
        row, col = self.placement.pixel(u[within], v[within], value.shape)
        painted = ndimage.map_coordinates(value, [row, col], order=1, mode="nearest")
        cover = ndimage.map_coordinates(alpha, [row, col], order=1, mode="constant")
        cover = np.clip(cover, 0.0, 1.0) * self.paint_opacity
        out = np.asarray(density, dtype=np.float64).copy()
        out[inside] = out[inside] * (1.0 - cover) + np.clip(painted, 0.0, 1.0) * cover
        return out


# ── image caches (per process) ────────────────────────────────────────────────


@functools.lru_cache(maxsize=8)
def _chart(lat: float, lon: float, radius: float) -> AzimuthalEquidistantChart:
    return AzimuthalEquidistantChart(lat, lon, radius)


@functools.lru_cache(maxsize=64)
def _cap(lat: float, lon: float, width: float, height: float, radius: float):
    """:returns: (centre direction, cosine of a cap angle enclosing the image)"""
    # The half diagonal is a chart distance, i.e. an arc length; 1 % spare.
    angle = 1.01 * math.hypot(width, height) / 2.0 / radius + 1e-9
    return TangentFrame.at(lat, lon).up, math.cos(min(angle, math.pi))


def _mtime(path: str) -> float:
    return os.path.getmtime(path)


@functools.lru_cache(maxsize=32)
def _height_pyramid(path: str, _mtime_key: float) -> list[np.ndarray]:
    """:returns: the heightmap (gray, [0, 1]) and its 2x box-filtered mips"""
    image = read_image(path)[:, :, 0].astype(np.float64)
    pyramid = [image]
    while min(image.shape) >= 4:
        rows, cols = (image.shape[0] // 2) * 2, (image.shape[1] // 2) * 2
        image = 0.25 * (
            image[0:rows:2, 0:cols:2]
            + image[1:rows:2, 0:cols:2]
            + image[0:rows:2, 1:cols:2]
            + image[1:rows:2, 1:cols:2]
        )
        pyramid.append(image)
    return pyramid


def _pick_level(pyramid: list[np.ndarray], width: float, spacing: float) -> np.ndarray:
    """:returns: the finest mip whose texels are at least *spacing* apart"""
    texel = width / pyramid[0].shape[1]
    level = 0 if spacing <= texel else int(math.floor(math.log2(spacing / texel)))
    return pyramid[min(level, len(pyramid) - 1)]


@functools.lru_cache(maxsize=16)
def _paint_channels(path, _mtime_key, colours, tolerance, falloff, width) -> np.ndarray:
    """:returns: (6, rows, cols) per-biome coverage in [0, 1], blurred by falloff"""
    image = read_image(path)
    rgb = image[:, :, :3] if image.shape[2] >= 3 else np.repeat(image, 3, axis=2)
    channels = np.zeros((len(BIOMES), *rgb.shape[:2]))
    for colour, biome in colours:
        target = np.array(
            [int(colour.lstrip("#")[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        )
        match = np.linalg.norm(rgb - target, axis=2) < tolerance
        channels[BIOMES.index(biome)] = np.maximum(channels[BIOMES.index(biome)], match)
    if falloff > 0.0:
        sigma = falloff / (width / rgb.shape[1])
        # A paint fills one or two biomes: the others stay zero, blurred or not.
        channels = np.stack(
            [
                ndimage.gaussian_filter(ch, sigma, mode="constant") if ch.any() else ch
                for ch in channels
            ]
        )
    return channels


@functools.lru_cache(maxsize=16)
def _density_channels(
    path, _mtime_key, falloff, width
) -> tuple[np.ndarray, np.ndarray]:
    """:returns: (density, where painted), (rows, cols) in [0, 1], blurred by
    falloff"""
    image = read_image(path).astype(np.float64)
    value = image[:, :, 0]
    alpha = image[:, :, 3] if image.shape[2] in (2, 4) else np.ones_like(value)
    if image.shape[2] == 2:
        alpha = image[:, :, 1]
    if falloff > 0.0:
        sigma = falloff / (width / value.shape[1])
        # The value blurred over the painted part only, the cover with it.
        weight = ndimage.gaussian_filter(alpha, sigma, mode="constant")
        value = ndimage.gaussian_filter(
            value * alpha, sigma, mode="constant"
        ) / np.maximum(weight, 1e-6)
        alpha = weight
    return value, alpha
