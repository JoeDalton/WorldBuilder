"""
Magma: an animated, flowing emissive material (the sun's surface; lava
planets later). Inspired by al-ro's "Magma elemental"
(<https://www.shadertoy.com/view/sdBGWh>): a height field whose copies slide
along its own slope and crossfade, each patch switching at its own moment,
coloured by a blackbody table; rewritten here over this project's smooth
spectral noise, in 3D (no triplanar), at several scales of one noise.

This module holds the CPU side: the looks (:class:`MagmaLook`), the
blackbody table, the noise volume, what the shader is given
(:class:`MagmaInputs`) and the NumPy twins of ``shaders/magma.glsl``.
Design: ``docs/superpowers/specs/2026-12-01-magma-material-design.md``.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from world_builder.hash_noise import value_noise
from world_builder.utils import filled

if TYPE_CHECKING:  # Panda is imported where used: the twins need none
    from panda3d.core import NodePath, Texture

__all__ = [
    "CIE_1931",
    "MAGMA_MAX_SCALES",
    "MAGMA_VOLUME_SIZE",
    "MagmaInputs",
    "SHADER_PATH",
    "heat",
    "light",
    "magma_inputs",
    "MagmaLook",
    "MagmaScale",
    "blackbody_rgb",
    "blackbody_table",
    "magma_volume",
    "make_blackbody_texture",
    "make_volume_texture",
    "sample_volume",
]

#: The most scales a look may have (the shader's arrays)
MAGMA_MAX_SCALES = 4
#: The volume's side, texels
MAGMA_VOLUME_SIZE = 128
#: The volume's main band: 128 texels / its low cut of 16 cycles a tile
MAGMA_WAVELENGTH_TEXELS = 8.0
#: A scale's size is a feature's width (a bright or dark blob): half that
#: wavelength, so a period holds 32 features
MAGMA_FEATURE_TEXELS = 0.5 * MAGMA_WAVELENGTH_TEXELS
#: How much a steep flow lowers the height (al-ro: 1 - |slope|): steep
#: patches run hotter
MAGMA_SLOPE = 0.5
#: The repeat breakers of the coarsest scale drawn: the cell of the slow
#: noise blending its two reads and warping them, and the warp's reach (texels)
MAGMA_BLEND_TEXELS = 128.0
MAGMA_WARP_TEXELS = 4.0
#: The second of each pair of reads is this far off the first (texels)
MAGMA_PAIR_OFFSET = 37.0
MAGMA_SECOND_OFFSET = 61.0
#: Columns of the mean-brightness table (footprints, from every scale drawn
#: to every one faded); its rows are the count of scales drawn
MAGMA_MEAN_SIZE = 32
#: Rec. 709 luminance: a colour's brightness
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
#: How much the slow height staggers the flow's phase from patch to patch
#: (cycles a unit of height): enough that the patches never switch together
MAGMA_STAGGER = 8.0
#: The shaders' folder
SHADER_PATH = Path(__file__).parent / "shaders"


# ── the looks ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class MagmaScale:
    """One scale of a magma: the volume read at its own size and rotation.

    :ivar size_radii: its features' width, in the surface's units (the sun's
        radii; a planet's metres)
    :ivar weight: its share of the heat (0: drawn as its mean)
    :ivar period_s: one cycle of its flow, seconds: each patch slides
        ``flow`` texels along its slope and crossfades back in that time, so
        it sets how fast the scale moves (and boils)
    """

    size_radii: float
    weight: float
    period_s: float

    def __post_init__(self) -> None:
        if not self.size_radii > 0.0:
            raise ValueError(f"size_radii: {self.size_radii!r} is not positive")
        if not self.weight >= 0.0:
            raise ValueError(f"weight: {self.weight!r} is negative")
        if not self.period_s > 0.0:
            raise ValueError(f"period_s: {self.period_s!r} is not positive")


@dataclass(frozen=True)
class MagmaLook:
    """An animated, flowing emissive surface: its temperatures and how much
    brighter its hot parts are (there is no default: a physical sun is
    near-white over a few hundred kelvin, a fiery one red to white, a lava
    field a dark crust over a thousand), its scales and its flow.

    :ivar temperature_k: the coolest and the hottest points' temperatures,
        [coolest, hottest]
    :ivar contrast: the power of the blackbody's brightness against the
        hottest's, in (0, 1]: 1 physical (a lava field's crust dark), less
        the cool end brighter (the shipped sun's 0.1: red, not black); its
        hue is the blackbody's whatever it is
    :ivar scales: one to four, in priority order: the quality's ``detail``
        draws the first ones
    :ivar flow_texels: how far the flow slides the noise along its slope (al-ro's
        0.6), in the volume's texels
    :ivar steering_noise_scale: how many times larger than a scale the noise steering
        its flow is (al-ro's 10)
    :ivar seed: the scales' rotations' and repeat breakers' seed, in
        [0, 2^31)
    """

    temperature_k: tuple[float, float]
    contrast: float
    scales: tuple[MagmaScale, ...]
    flow_texels: float
    steering_noise_scale: float
    seed: int

    def __post_init__(self) -> None:
        t_min, t_max = self.temperature_k
        if not t_min > 0.0:
            raise ValueError(f"temperature_k: {t_min!r} K is not positive")
        if not t_max > t_min:
            raise ValueError(f"temperature_k: {t_min} K is not under {t_max} K")
        if not self.scales:
            raise ValueError("scales: needs at least one")
        if len(self.scales) > MAGMA_MAX_SCALES:
            raise ValueError(
                f"scales: at most {MAGMA_MAX_SCALES}, not {len(self.scales)}"
            )
        if not any(scale.weight > 0.0 for scale in self.scales):
            raise ValueError("scales: one weight at least must be positive")
        if not self.flow_texels >= 0.0:
            raise ValueError(f"flow_texels: {self.flow_texels!r} is negative")
        if not self.steering_noise_scale >= 1.0:
            raise ValueError(
                f"steering_noise_scale: {self.steering_noise_scale!r} is under 1"
            )
        if not 0.0 < self.contrast <= 1.0:
            raise ValueError(f"contrast: {self.contrast!r} is not in (0, 1]")
        seed = self.seed
        if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
            raise ValueError(f"seed: {seed!r} is not an integer")
        if not 0 <= seed < 2**31:
            raise ValueError(f"seed: {seed} is not in [0, 2^31)")


#: The CIE 1931 2-degree standard observer, x-bar, y-bar, z-bar, 380 to 780 nm
#: by 5 nm (<http://www.cie.co.at/technical-work/technical-resources>)
CIE_1931 = np.array(
    [
        (0.001368, 0.000039, 0.006450),  # 380 nm
        (0.002236, 0.000064, 0.010550),  # 385 nm
        (0.004243, 0.000120, 0.020050),  # 390 nm
        (0.007650, 0.000217, 0.036210),  # 395 nm
        (0.014310, 0.000396, 0.067850),  # 400 nm
        (0.023190, 0.000640, 0.110200),  # 405 nm
        (0.043510, 0.001210, 0.207400),  # 410 nm
        (0.077630, 0.002180, 0.371300),  # 415 nm
        (0.134380, 0.004000, 0.645600),  # 420 nm
        (0.214770, 0.007300, 1.039050),  # 425 nm
        (0.283900, 0.011600, 1.385600),  # 430 nm
        (0.328500, 0.016840, 1.622960),  # 435 nm
        (0.348280, 0.023000, 1.747060),  # 440 nm
        (0.348060, 0.029800, 1.782600),  # 445 nm
        (0.336200, 0.038000, 1.772110),  # 450 nm
        (0.318700, 0.048000, 1.744100),  # 455 nm
        (0.290800, 0.060000, 1.669200),  # 460 nm
        (0.251100, 0.073900, 1.528100),  # 465 nm
        (0.195360, 0.090980, 1.287640),  # 470 nm
        (0.142100, 0.112600, 1.041900),  # 475 nm
        (0.095640, 0.139020, 0.812950),  # 480 nm
        (0.057950, 0.169300, 0.616200),  # 485 nm
        (0.032010, 0.208020, 0.465180),  # 490 nm
        (0.014700, 0.258600, 0.353300),  # 495 nm
        (0.004900, 0.323000, 0.272000),  # 500 nm
        (0.002400, 0.407300, 0.212300),  # 505 nm
        (0.009300, 0.503000, 0.158200),  # 510 nm
        (0.029100, 0.608200, 0.111700),  # 515 nm
        (0.063270, 0.710000, 0.078250),  # 520 nm
        (0.109600, 0.793200, 0.057250),  # 525 nm
        (0.165500, 0.862000, 0.042160),  # 530 nm
        (0.225750, 0.914850, 0.029840),  # 535 nm
        (0.290400, 0.954000, 0.020300),  # 540 nm
        (0.359700, 0.980300, 0.013400),  # 545 nm
        (0.433450, 0.994950, 0.008750),  # 550 nm
        (0.512050, 1.000000, 0.005750),  # 555 nm
        (0.594500, 0.995000, 0.003900),  # 560 nm
        (0.678400, 0.978600, 0.002750),  # 565 nm
        (0.762100, 0.952000, 0.002100),  # 570 nm
        (0.842500, 0.915400, 0.001800),  # 575 nm
        (0.916300, 0.870000, 0.001650),  # 580 nm
        (0.978600, 0.816300, 0.001400),  # 585 nm
        (1.026300, 0.757000, 0.001100),  # 590 nm
        (1.056700, 0.694900, 0.001000),  # 595 nm
        (1.062200, 0.631000, 0.000800),  # 600 nm
        (1.045600, 0.566800, 0.000600),  # 605 nm
        (1.002600, 0.503000, 0.000340),  # 610 nm
        (0.938400, 0.441200, 0.000240),  # 615 nm
        (0.854450, 0.381000, 0.000190),  # 620 nm
        (0.751400, 0.321000, 0.000100),  # 625 nm
        (0.642400, 0.265000, 0.000050),  # 630 nm
        (0.541900, 0.217000, 0.000030),  # 635 nm
        (0.447900, 0.175000, 0.000020),  # 640 nm
        (0.360800, 0.138200, 0.000010),  # 645 nm
        (0.283500, 0.107000, 0.000000),  # 650 nm
        (0.218700, 0.081600, 0.000000),  # 655 nm
        (0.164900, 0.061000, 0.000000),  # 660 nm
        (0.121200, 0.044580, 0.000000),  # 665 nm
        (0.087400, 0.032000, 0.000000),  # 670 nm
        (0.063600, 0.023200, 0.000000),  # 675 nm
        (0.046770, 0.017000, 0.000000),  # 680 nm
        (0.032900, 0.011920, 0.000000),  # 685 nm
        (0.022700, 0.008210, 0.000000),  # 690 nm
        (0.015840, 0.005723, 0.000000),  # 695 nm
        (0.011359, 0.004102, 0.000000),  # 700 nm
        (0.008111, 0.002929, 0.000000),  # 705 nm
        (0.005790, 0.002091, 0.000000),  # 710 nm
        (0.004109, 0.001484, 0.000000),  # 715 nm
        (0.002899, 0.001047, 0.000000),  # 720 nm
        (0.002049, 0.000740, 0.000000),  # 725 nm
        (0.001440, 0.000520, 0.000000),  # 730 nm
        (0.001000, 0.000361, 0.000000),  # 735 nm
        (0.000690, 0.000249, 0.000000),  # 740 nm
        (0.000476, 0.000172, 0.000000),  # 745 nm
        (0.000332, 0.000120, 0.000000),  # 750 nm
        (0.000235, 0.000085, 0.000000),  # 755 nm
        (0.000166, 0.000060, 0.000000),  # 760 nm
        (0.000117, 0.000042, 0.000000),  # 765 nm
        (0.000083, 0.000030, 0.000000),  # 770 nm
        (0.000059, 0.000021, 0.000000),  # 775 nm
        (0.000042, 0.000015, 0.000000),  # 780 nm
    ]
)
_WAVELENGTHS_M = (380.0 + 5.0 * np.arange(81)) * 1e-9
#: XYZ to linear Rec. 709 (sRGB primaries, D65)
_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def blackbody_rgb(t_kelvin: ArrayLike) -> np.ndarray:
    """:returns: (..., 3) the linear Rec. 709 light of a black body at
    *t_kelvin*: Planck's law summed against the CIE 1931 observer, a negative
    channel lifted with the others (out of gamut: desaturated). Relative
    radiance, not normalised: hotter is whiter and brighter."""
    t = np.asarray(t_kelvin, dtype=np.float64)[..., None]
    wl = _WAVELENGTHS_M
    with np.errstate(over="ignore"):
        radiance = 3.74183e-16 / wl**5 / np.expm1(1.4388e-2 / (wl * t))
    rgb = (radiance @ CIE_1931) @ _XYZ_TO_RGB.T
    lift = np.maximum(-rgb.min(axis=-1, keepdims=True), 0.0)
    return rgb + lift


def blackbody_table(
    t_min: float, t_max: float, contrast: float, size: int = 256
) -> np.ndarray:
    """:returns: (size, 3) float32 :func:`blackbody_rgb`, texel i at
    ``t_min + i / (size - 1) * (t_max - t_min)``, its brightness against
    the hottest's to the power *contrast* (1: physical; its hue kept)"""
    rgb = blackbody_rgb(np.linspace(t_min, t_max, size))
    brightness = rgb @ LUMINANCE
    rgb *= ((brightness / brightness[-1]) ** (contrast - 1.0))[:, None]
    return rgb.astype(np.float32)


# ── the volume ───────────────────────────────────────────────────────────────


@functools.cache
def magma_volume(
    size: int = 128, beta: float = 3.0, low_cut: float = 16.0, seed: int = 11
) -> np.ndarray:
    """The noise every magma reads: 3D periodic 1/f^beta noise (white noise
    shaped in the frequency domain, frequencies under *low_cut* cycles a tile
    removed), and its gradient by spectral differentiation (exact, periodic).

    :returns: (size, size, size, 4) uint8, indexed [z, y, x]: RGB the
        gradient (x, y, z; scaled by its largest component to [-1, 1], stored
        as (g + 1) / 2), A the height in [0, 1]
    """
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(size, size, size))
    kz = np.fft.fftfreq(size) * size
    ky = np.fft.fftfreq(size) * size
    kx = np.fft.rfftfreq(size) * size
    f = np.sqrt(
        kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx[None, None, :] ** 2
    )
    shape = np.where(f >= low_cut, 1.0 / np.maximum(f, 1e-6) ** beta, 0.0)
    spectrum = np.fft.rfftn(white) * shape
    height = np.fft.irfftn(spectrum, s=white.shape, axes=(0, 1, 2))
    lo, hi = height.min(), height.max()
    gradient = [
        np.fft.irfftn(spectrum * (2j * np.pi / size) * k, s=white.shape, axes=(0, 1, 2))
        for k in (kx[None, None, :], ky[None, :, None], kz[:, None, None])
    ]
    g = np.stack(gradient, axis=-1) / (hi - lo)
    g /= np.abs(g).max()
    h = (height - lo) / (hi - lo)
    out = np.concatenate([(g + 1.0) * 0.5, h[..., None]], axis=-1)
    volume = np.round(out * 255.0).astype(np.uint8)
    volume.flags.writeable = False
    return volume


def sample_volume(volume: np.ndarray, coords: ArrayLike) -> np.ndarray:
    """The twin of ``texture(sampler3D, coords / size)`` (linear, repeat, no
    mipmaps): *coords* (..., 3) in texels (x, y, z), texel i's centre at
    i + 0.5.

    :returns: (..., 4) in [0, 1]
    """
    size = volume.shape[0]
    c = np.asarray(coords, dtype=np.float64) - 0.5
    base = np.floor(c)
    t = c - base
    i0 = base.astype(np.int64) % size
    i1 = (i0 + 1) % size
    out = 0.0
    for dz in (0, 1):
        z = i1[..., 2] if dz else i0[..., 2]
        wz = t[..., 2] if dz else 1.0 - t[..., 2]
        for dy in (0, 1):
            y = i1[..., 1] if dy else i0[..., 1]
            wy = t[..., 1] if dy else 1.0 - t[..., 1]
            for dx in (0, 1):
                x = i1[..., 0] if dx else i0[..., 0]
                wx = t[..., 0] if dx else 1.0 - t[..., 0]
                out = out + (wz * wy * wx)[..., None] * volume[z, y, x]
    return out / 255.0


# ── textures ─────────────────────────────────────────────────────────────────


@functools.cache
def make_volume_texture() -> Texture:
    """:returns: :func:`magma_volume` as a 3D texture, one shared by every
    magma (linear, repeating on its three axes; no mipmaps: each scale is
    faded to its mean before it would alias)"""
    from panda3d.core import SamplerState, Texture

    volume = magma_volume()
    size = volume.shape[0]
    tex = Texture("magma_volume")
    tex.setup_3d_texture(size, size, size, Texture.T_unsigned_byte, Texture.F_rgba8)
    tex.set_ram_image(np.ascontiguousarray(volume[..., [2, 1, 0, 3]]).tobytes())
    for set_wrap in (tex.set_wrap_u, tex.set_wrap_v, tex.set_wrap_w):
        set_wrap(SamplerState.WM_repeat)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    return tex


def make_blackbody_texture(t_min: float, t_max: float, contrast: float) -> Texture:
    """:returns: :func:`blackbody_table` over [t_min, t_max] as a 256 x 1
    float texture (linear, clamped, no mipmaps)"""
    from panda3d.core import SamplerState, Texture

    table = blackbody_table(t_min, t_max, contrast)
    tex = Texture("magma_blackbody")
    tex.setup_2d_texture(len(table), 1, Texture.T_float, Texture.F_rgb32)
    tex.set_ram_image(np.ascontiguousarray(table[:, ::-1]).tobytes())
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    return tex


# ── the material: shaders/magma.glsl's twins ─────────────────────────────────


def _rotation(axis: ArrayLike, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    x, y, z = a / np.linalg.norm(a)
    c, s = math.cos(angle), math.sin(angle)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) * c + s * k + (1.0 - c) * np.outer((x, y, z), (x, y, z))


#: The coarsest scale's second read is turned by this from the first
#: (the GLSL's MAGMA_TURN): a quarter turn about (1, 1, 1)
MAGMA_TURN = _rotation((1.0, 1.0, 1.0), math.pi / 2.0)


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _smoothstep(e0: float, e1: float, x: ArrayLike) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class MagmaInputs:
    """What ``shaders/magma.glsl`` is given for a look: the scales'
    rotations and frequencies, the heat's range, the blackbody and mean
    brightness tables, the volume. Measured once per look and shared
    (:func:`magma_inputs`); each node it is bound to gets its own
    :class:`MagmaBinding` (its read origins).

    :ivar look: the look
    :ivar radius: the surface's radius, in its units (1: the sun's, in
        radii; a planet's in metres): the sphere the heat's range and the
        mean brightness are measured over
    :ivar rotations: (4, 3, 3) each scale's frame (column vectors)
    :ivar scales: (4, 4) each scale's frequency (texels per surface unit),
        weight, 1 / period_s, mean height; zero rows past the look's
    :ivar breaker: the scale the repeat breakers are on (the heaviest)
    :ivar heat_range: the sum of the scales' heights mapped to heat 1 and 0
    :ivar footprint_range: the log footprints (surface units) from every
        scale drawn to every one faded: the mean table's columns
    :ivar table: (256, 3) float32, the blackbody table
    :ivar mean_table: (4, 32, 3) the blackbody colour's mean by the scales
        drawn (rows: 1 to 4) and the footprint (columns), over the near
        mean's hue (every scale drawn whole; luminance 1): what the light is
        divided by, per channel, so that it is that hue and 1 on average at
        every footprint (the mean of the colours, not the colour of the mean
        heat a faded field shows); with *shown*, further scaled so that what
        the screen emits is the same on average
    :ivar blue_table: (4, 32) the blue each footprint's light is given, a
        share of its luminance (0 without *shown*): the blue a faded lava
        lacks, which the screen showed in its hot cracks' white (the
        blackbody leaves its blue black, so no scale of it gives any); by
        luminance, so the black crust stays black where the field is drawn
    :ivar shown: the light's factor before the tonemap the table keeps the
        screen's mean for, or None
    """

    def __init__(
        self, look: MagmaLook, radius: float = 1.0, shown: float | None = None
    ) -> None:
        """:param shown: what the light is multiplied by before the display's
        tonemap (a lava's emission gain times its body's exposure): the
        table then keeps the light the screen emits on average, not the
        linear mean, the same at every footprint (:meth:`_match_display`);
        None (the sun's) the linear mean
        """
        if not radius > 0.0:
            raise ValueError(f"radius: {radius!r} is not positive")
        if shown is not None and not shown > 0.0:
            raise ValueError(f"shown: {shown!r} is not positive")
        self.look = look
        self.radius = float(radius)
        self.volume = magma_volume()
        rng = np.random.default_rng(look.seed)
        self.rotations = np.stack(
            [_random_rotation(rng) for _ in range(MAGMA_MAX_SCALES)]
        )
        self.scales = np.zeros((MAGMA_MAX_SCALES, 4))
        mean = _flowed_mean(look.flow_texels, look.steering_noise_scale)
        for i, scale in enumerate(look.scales):
            self.scales[i] = (
                MAGMA_FEATURE_TEXELS / scale.size_radii,
                scale.weight,
                1.0 / scale.period_s,
                mean,
            )
        self.breaker = int(np.argmax([scale.weight for scale in look.scales]))
        self.table = blackbody_table(*look.temperature_k, look.contrast)
        sizes = [scale.size_radii for scale in look.scales]
        # Fade-in: whole at a feature over 4 pixels, gone under 1.5
        self.footprint_range = (
            math.log(min(sizes) / 4.0),
            math.log(max(sizes) / 1.5) + 1e-6,
        )
        # The heat's range and the mean brightness: over the sphere and the
        # flow's phases, every scale's height drawn whole, then faded as a
        # footprint fades it, for each count of scales drawn
        # (on the surface's own sphere: a feature of a few metres varies
        # over a planet in metres, not over a unit sphere)
        normals = _fibonacci_sphere(20000)
        p = normals * self.radius
        times = np.random.default_rng(look.seed + 1).uniform(0.0, 1e4, len(p))
        heights = _scale_heights(p, normals, times, self)
        count = len(look.scales)
        weights = self.scales[:count, 1]
        full = np.tensordot(weights, heights, axes=1)
        self.heat_range = (
            float(np.percentile(full, 0.5)),
            float(np.percentile(full, 99.5)),
        )
        self.mean_table = np.zeros((MAGMA_MAX_SCALES, MAGMA_MEAN_SIZE, 3))
        lo, hi = self.footprint_range
        for drawn in range(1, MAGMA_MAX_SCALES + 1):
            for j in range(MAGMA_MEAN_SIZE):
                footprint = math.exp(lo + j / (MAGMA_MEAN_SIZE - 1) * (hi - lo))
                fades = _fades(footprint, min(drawn, count), self)
                s = sum(
                    w * (f * h + (1.0 - f) * mean)
                    for w, f, h in zip(weights, fades, heights, strict=True)
                )
                rgb = colour(_heat_of(s, self), self)
                self.mean_table[drawn - 1, j] = rgb.mean(axis=0)
        # Over the near mean's hue at luminance 1; a channel next to black
        # (a lava's blue) floored, so it is never 0 / 0
        near = self.mean_table[count - 1, 0].copy()
        floor = 1e-4 * (near @ LUMINANCE)
        self.mean_table = np.maximum(self.mean_table, floor) / (
            np.maximum(near, floor) / (near @ LUMINANCE)
        )
        self.shown = None if shown is None else float(shown)
        self.blue_table = np.zeros((MAGMA_MAX_SCALES, MAGMA_MEAN_SIZE))
        if shown is not None:
            self._match_display(heights[:, ::4], weights, mean, float(shown))
        self._shared: dict | None = None

    def _match_display(
        self, heights: np.ndarray, weights: np.ndarray, mean: float, shown: float
    ) -> None:
        """Scale each footprint's light, per channel, so that the light the
        screen emits there (the display's ACES, :func:`aces_tonemap`, back
        to linear) is on average the near field's. The tonemap is not linear:
        a faded field, its mean heat everywhere, is the tonemap of the mean,
        far brighter and yellower than the mean of a textured field's black
        crust and saturated hot cracks. (The air and the sunlit crust added
        before the tonemap are left out.)"""
        from world_builder.ocean.ocean import aces_tonemap

        count = self.count
        lo, hi = self.footprint_range

        def emitted(light: np.ndarray) -> np.ndarray:
            return aces_tonemap((shown * light).T, 1.0).T ** 2.2

        def light_at(drawn: int, j: int) -> np.ndarray:
            footprint = math.exp(lo + j / (MAGMA_MEAN_SIZE - 1) * (hi - lo))
            fades = _fades(footprint, min(drawn, count), self)
            s = sum(
                w * (f * h + (1.0 - f) * mean)
                for w, f, h in zip(weights, fades, heights, strict=True)
            )
            return colour(_heat_of(s, self), self) / self.mean_table[drawn - 1, j]

        def lit(light: np.ndarray, k: np.ndarray, blue: float) -> np.ndarray:
            out = k * light
            out[:, 2] += blue * (out @ LUMINANCE)
            return out

        target = np.maximum(emitted(light_at(count, 0)).mean(axis=0), 1e-9)
        for drawn in range(1, MAGMA_MAX_SCALES + 1):
            for j in range(MAGMA_MEAN_SIZE):
                light = light_at(drawn, j)
                k = np.ones(3)
                blue = 0.0
                for _ in range(24):  # a damped fixed point: 1e-3 in a few steps
                    got = np.maximum(emitted(lit(light, k, blue)).mean(axis=0), 1e-9)
                    ratio = (target / got) ** 0.8
                    k[:2] = np.clip(k[:2] * ratio[:2], 1e-3, 1e3)
                    if blue > 0.0 or ratio[2] > 1.0:  # blue only ever added
                        blue = min(max(blue, 1e-3) * ratio[2], 10.0)
                self.mean_table[drawn - 1, j] /= k
                self.blue_table[drawn - 1, j] = blue

    @property
    def count(self) -> int:
        """The look's scales."""
        return len(self.look.scales)

    def _inputs(self) -> dict:
        """The shader inputs every binding shares (made once)."""
        if self._shared is None:
            from panda3d.core import (
                LMatrix3f,
                LVecBase2f,
                LVecBase4f,
                PTA_LMatrix3f,
                PTA_LVecBase4f,
            )

            rotations = filled(PTA_LMatrix3f, MAGMA_MAX_SCALES)
            scales = filled(PTA_LVecBase4f, MAGMA_MAX_SCALES)
            for i in range(MAGMA_MAX_SCALES):
                # GLSL's M * v is Panda's v * M: the transpose
                rotations[i] = LMatrix3f(*self.rotations[i].T.ravel())
                scales[i] = LVecBase4f(*self.scales[i])
            look = self.look
            self._shared = {
                "uMagmaVolume": make_volume_texture(),
                "uBlackbody": make_blackbody_texture(
                    *look.temperature_k, look.contrast
                ),
                "uMagmaMean": _mean_texture(self.mean_table, self.blue_table),
                "uMagmaRotation": rotations,
                "uMagmaScale": scales,
                "uMagma": LVecBase4f(
                    look.flow_texels, look.steering_noise_scale, *self.heat_range
                ),
                "uMagmaFootprint": LVecBase2f(*self.footprint_range),
                "uMagmaCount": self.count,
                "uMagmaBreaker": self.breaker,
                "uMagmaSeed": int(look.seed),
            }
        return self._shared

    def phases(self, time: ArrayLike) -> np.ndarray:
        """(..., 4) each scale's flow phase at *time* (seconds), in [0, 1):
        ``fract(time / period_s)`` in float64, exact at any time (a float32
        time would step by 1/16 s eleven days in); zeros past the look's."""
        t = np.asarray(time, dtype=np.float64)[..., None]
        return np.mod(t * self.scales[:, 2], 1.0)

    def bind(self, node: NodePath) -> MagmaBinding:
        """Give *node*'s shader the look's inputs (``uMagma*``).

        :returns: the node's own clock and read origins (time 0; zeros: the
            sun's)
        """
        node.set_shader_inputs(**self._inputs())
        return MagmaBinding(node, self)


class MagmaBinding:
    """A node's magma clock (``uMagmaPhase``: each scale's phase, per frame)
    and read origins (``uMagmaOrigin``: a planet's camera-relative frame,
    each scale's wrapped to the volume's period in float64 by the caller).
    Written in place: the shader sees them at its next draw.

    :ivar origins: (4, 3) texels, a view of what the shader reads
    """

    def __init__(self, node: NodePath, inputs: MagmaInputs) -> None:
        from panda3d.core import PTA_LVecBase3f, PTA_LVecBase4f

        self._inputs = inputs
        self._array = filled(PTA_LVecBase3f, MAGMA_MAX_SCALES)
        node.set_shader_input("uMagmaOrigin", self._array)
        self._phase = filled(PTA_LVecBase4f, 1)
        node.set_shader_input("uMagmaPhase", self._phase)
        self.origins = np.zeros((MAGMA_MAX_SCALES, 3))

    def set_time(self, time: float) -> None:
        """The flow's clock, seconds (any: each phase is wrapped in float64)."""
        from panda3d.core import LVecBase4f

        self._phase[0] = LVecBase4f(*self._inputs.phases(time))

    def set_origins(self, origins: ArrayLike) -> None:
        """Each scale's read origin, texels."""
        from panda3d.core import LVecBase3f

        self.origins[:] = np.asarray(origins, dtype=np.float64)
        for i in range(MAGMA_MAX_SCALES):
            self._array[i] = LVecBase3f(*self.origins[i])


@functools.lru_cache(maxsize=8)
def magma_inputs(
    look: MagmaLook, radius: float = 1.0, shown: float | None = None
) -> MagmaInputs:
    """:returns: the look's :class:`MagmaInputs` on a surface of *radius*
    (its units: 1 the sun's radii, a planet's metres), its mean kept on
    screen for a light *shown* times (:class:`MagmaInputs`), measured once
    (0.4 s; a second more with *shown*)"""
    return MagmaInputs(look, radius, shown)


def _mean_texture(table: np.ndarray, blue: np.ndarray) -> Texture:
    """(rows, columns, 3) and (rows, columns) as a float RGBA texture (the
    divisor, the blue), row r at v = (r + 0.5) / rows"""
    from panda3d.core import SamplerState, Texture

    rows, columns, _ = table.shape
    tex = Texture("magma_mean")
    tex.setup_2d_texture(columns, rows, Texture.T_float, Texture.F_rgba32)
    # Panda's RGBA textures are stored BGRA
    rgba = np.concatenate([table, blue[..., None]], axis=-1)
    data = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]], dtype=np.float32)
    tex.set_ram_image(data.tobytes())
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    return tex


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    a = i * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([r * np.cos(a), r * np.sin(a), z], axis=1)


@functools.cache
def _flowed_mean(flow: float, steering_noise_scale: float) -> float:
    """The mean of a scale's flowed height (its value faded out), over the
    volume and the flow's phases, its steering read *steering_noise_scale* times
    larger (as :func:`_scale_heights`: the phase staggered by it)."""
    rng = np.random.default_rng(3)
    n = 200000
    q = rng.uniform(0.0, MAGMA_VOLUME_SIZE * steering_noise_scale, size=(n, 3))
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    slow = sample_volume(magma_volume(), q / steering_noise_scale)
    phase = np.mod(rng.uniform(0.0, 1.0, n) + MAGMA_STAGGER * slow[..., 3], 1.0)
    return float(_flowed(q, slow, normal, phase, flow).mean())


def _read(q: np.ndarray) -> np.ndarray:
    return sample_volume(magma_volume(), q)[..., 3]


def _flowed(q, slow, normal, phase, flow, turn=None, drift=None):
    """al-ro's texture distortion: two reads slid along the tangent slope
    (and *drift*, texels a cycle in the scale's frame, before *turn*), each
    restarting in turn, crossfaded so neither jump shows."""
    g = slow[..., :3] * 2.0 - 1.0
    tangent = g - np.sum(g * normal, axis=-1, keepdims=True) * normal
    v = flow * tangent
    if drift is not None:
        v = v + drift
    if turn is not None:
        v = v @ turn.T
    a = _read(q + phase[..., None] * v)
    b = _read(q + MAGMA_PAIR_OFFSET + np.mod(phase + 0.5, 1.0)[..., None] * v)
    h = a + (b - a) * np.abs(1.0 - 2.0 * phase)
    return h * (1.0 - MAGMA_SLOPE * np.linalg.norm(tangent, axis=-1))


def _scale_heights(
    p,
    normal,
    time,
    inputs: MagmaInputs,
    origins: ArrayLike | None = None,
    drift: ArrayLike | None = None,
) -> np.ndarray:
    """(count, ...) each of the look's scales' flowed height at *p*
    (unfaded), slid along *drift* too (texels a cycle, the surface's axes)."""
    p = np.asarray(p, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    time = np.broadcast_to(np.asarray(time, dtype=np.float64), p.shape[:-1])
    origins = np.zeros((MAGMA_MAX_SCALES, 3)) if origins is None else origins
    origins = np.asarray(origins, dtype=np.float64)
    look = inputs.look
    seed = int(look.seed)
    out = []
    for i in range(inputs.count):
        frequency, _, inverse, _ = inputs.scales[i]
        rotation = inputs.rotations[i]
        local = p * frequency
        warp = 0.0
        if i == inputs.breaker:  # the repeat breakers: a warp, a second read
            cell = local / MAGMA_BLEND_TEXELS
            noise = [value_noise(cell + offset, seed) for offset in (0.0, 17.0, 31.0)]
            warp = MAGMA_WARP_TEXELS * (2.0 * np.stack(noise, axis=-1) - 1.0)
        q = origins[i] + local @ rotation.T + warp
        slow = sample_volume(inputs.volume, q / look.steering_noise_scale)
        nr = normal @ rotation.T
        phase = np.mod(np.mod(time * inverse, 1.0) + MAGMA_STAGGER * slow[..., 3], 1.0)
        bias = None if drift is None else np.asarray(drift) @ rotation.T
        h = _flowed(q, slow, nr, phase, look.flow_texels, drift=bias)
        if i == inputs.breaker:
            turned = local @ (MAGMA_TURN @ rotation).T
            q2 = origins[i] + turned + MAGMA_SECOND_OFFSET + warp
            h2 = _flowed(q2, slow, nr, phase, look.flow_texels, MAGMA_TURN, bias)
            blend = _smoothstep(0.3, 0.7, value_noise(cell + 53.0, seed))
            h = h + (h2 - h) * blend
        out.append(h)
    return np.stack(out)


def _fades(footprint: ArrayLike, drawn: int, inputs: MagmaInputs) -> list:
    """Each of the look's scales' share kept at *footprint* (surface units):
    0 past the first *drawn*, and under 1.5 pixels a feature, all over 4."""
    wide = np.maximum(np.asarray(footprint, dtype=np.float64), 1e-9)
    fades = []
    for i in range(inputs.count):
        cell = MAGMA_FEATURE_TEXELS / inputs.scales[i, 0]  # a feature
        fades.append(_smoothstep(1.5, 4.0, cell / wide) if i < drawn else 0.0)
    return fades


def _heat_of(s: np.ndarray, inputs: MagmaInputs) -> np.ndarray:
    lo, hi = inputs.heat_range
    return 1.0 - np.clip((s - lo) / (hi - lo), 0.0, 1.0)


def _drawn(scales: int, inputs: MagmaInputs) -> int:
    return max(1, min(int(scales), inputs.count))


def heat(
    p: ArrayLike,
    normal: ArrayLike,
    footprint: ArrayLike,
    scales: int,
    time: ArrayLike,
    inputs: MagmaInputs,
    origins: ArrayLike | None = None,
    drift: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``magmaHeat`` (``magmaHeatDrifting`` with *drift*): at points *p*
    ((..., 3), surface units) of a surface of *normal*, a pixel *footprint*
    wide there, the first *scales* of the look drawn, at *time* seconds, each
    scale read from its *origins* (texels; None: zeros), its features slid
    along *drift* ((..., 3) texels a flow cycle, the surface's axes: a
    river's current) as well as their own slopes.

    :returns: (heat in [0, 1]: 1 the hottest, the mean table's column for
        the footprint in [0, 1])
    """
    p = np.asarray(p, dtype=np.float64)
    heights = _scale_heights(p, normal, time, inputs, origins, drift)
    fades = _fades(footprint, _drawn(scales, inputs), inputs)
    s = np.zeros(p.shape[:-1])
    for i in range(inputs.count):
        _, weight, _, mean = inputs.scales[i]
        s = s + weight * (fades[i] * heights[i] + (1.0 - fades[i]) * mean)
    lo, hi = inputs.footprint_range
    wide = np.maximum(np.asarray(footprint, dtype=np.float64), 1e-9)
    column = np.clip((np.log(wide) - lo) / (hi - lo), 0.0, 1.0)
    return _heat_of(s, inputs), np.broadcast_to(column, s.shape)


def colour(h: ArrayLike, inputs: MagmaInputs) -> np.ndarray:
    """``magmaColour``: the blackbody table at heat *h* (linear)."""
    x = np.clip(np.asarray(h, dtype=np.float64), 0.0, 1.0) * (len(inputs.table) - 1)
    grid = np.arange(len(inputs.table))
    return np.stack([np.interp(x, grid, inputs.table[:, c]) for c in range(3)], axis=-1)


def light(
    h: ArrayLike, column: ArrayLike, scales: int, inputs: MagmaInputs
) -> np.ndarray:
    """``magmaLight``: the colour at heat *h* against the mean brightness
    with the first *scales* drawn at the footprint's *column* (from
    :func:`heat`): 1 on average (luminance) and of one hue, near and far; its colours
    (white hot, red cool) and its mean hue are the look's."""
    x = np.clip(np.asarray(column, dtype=np.float64), 0.0, 1.0) * (MAGMA_MEAN_SIZE - 1)
    row = inputs.mean_table[_drawn(scales, inputs) - 1]
    grid = np.arange(MAGMA_MEAN_SIZE)
    mean = np.stack([np.interp(x, grid, row[:, c]) for c in range(3)], axis=-1)
    blue = np.interp(x, grid, inputs.blue_table[_drawn(scales, inputs) - 1])
    out = colour(h, inputs) / mean
    out[..., 2] += blue * (out @ LUMINANCE)
    return out
