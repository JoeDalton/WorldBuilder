"""
The sun impostor: the sun drawn as a sphere, over the sky.

A spherical cap of the sky sphere around the sun's direction, a few pixels
wider than its disc, a child of the sky's node (it takes the sky's inputs:
the air, the stars, the exposure), drawn just after the sky sphere and before
the stars (``shaders/sun.vert``, ``shaders/sun.frag``). Under its cap it
draws the sky again with the sun (``shaders/sun_surface.glsl``):

- the disc as a sphere seen from the camera (``sun_surface.glsl``'s
  ``sunDiscAlong``): a ray-sphere test in sun radii, antialiased by the
  pixel's footprint at the sun, the cosine ``mu`` where the ray meets it;
- limb darkening per channel, ``I = 1 - u (1 - mu) - v (1 - mu)^2``,
  normalised so the disc gives the light of a uniform one;
- the low sun's redder rim and glare (from the sky's former disc), and a
  lens glare in space too, as the disc's solid angle: the sky draws the
  glare over its own pixels (``sky.frag``, the same ``sunLightAlong``), so
  it costs a few operations a sky pixel and the cap stays small;
- the air in front, as the sky's (``sky_along.glsl``).

The disc writes the depth of its hit on the sphere (a sun with a position),
the rest of the cap the far plane's: a nearer planet hides the sun, a near
sun hides a farther planet, and its stars. Its glare cannot bleed over what
is in front (that needs an HDR pipeline, BACKLOG.md "Sun").

:class:`World <world_builder.world.World>` builds it with the sky and sets it
every frame (:meth:`SunImpostor.update`). The NumPy twins of the shaders'
disc and limb are :func:`disc_along` and :func:`limb_darkening`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LMatrix4f,
    LVecBase2f,
    LVecBase3f,
    LVecBase4f,
    OmniBoundingVolume,
    PTA_float,
    PTA_LMatrix4f,
    PTA_LVecBase2f,
    PTA_LVecBase4f,
    Shader,
)

from world_builder.quality import QualityLevel, QualitySettings, knob
from world_builder.sky import sun_surface

if TYPE_CHECKING:
    from world_builder.sky.sky import Sky

SHADER_PATH = Path(__file__).parent / "shaders"
#: The cap (the disc and a few pixels): rings from its centre out, segments
#: round
CAP_RINGS = 12
CAP_SEGMENTS = 48
#: The cap's angular radius is at least this many pixels past the disc
# (a disc of a pixel or so)
CAP_PIXELS = 8.0
#: The cap's widest angular radius (a camera at the sun's surface sees it
#: fill half the sky)
CAP_MAX = 3.0
#: The share of a granule's life its pattern is held (then crossfaded)
GRANULE_HOLD = 0.8
#: Its draw order in the sky's bin: after the sphere (0), before the stars
SUN_DRAW_ORDER = 1


@dataclass(frozen=True)
class SunSettings(QualitySettings):
    """What the sun's look costs (:mod:`world_builder.quality`): its surface
    over the disc's pixels (the impostor), what is above it (the corona's
    integral, the prominences' march) over the sky's pixels near it (the sky
    draws it, as the glare).

    :ivar glare: the lens glare round the disc. Live
    :ivar detail: the surface's layers: 1 granulation and spots, 2 with the
        supergranules' network and faculae, 3 with a finer granulation. Live
    :ivar prominence_steps: the prominences' march, samples a ray (0: none).
        Live
    :ivar corona_steps: the corona's integral, samples a ray (its
        streamers). Live
    """

    glare: bool = knob(
        True,
        "Sun glare",
        kept=True,
        help="A glow round the sun, in space too, as wide as its disc. "
        "It stops at what is in front of the sky.",
    )
    detail: int = knob(
        2,
        "Sun surface",
        choices={"Granules": 1, "Network": 2, "Fine": 3},
        help="The sun's surface seen near: granules and spots; with the "
        "supergranules' network and bright faculae; with finer granules.",
    )
    prominence_steps: int = knob(
        12,
        "Prominences",
        unit="samples",
        range=(0, 32),
        advanced=True,
        help="The flames over the sun's edge: samples a pixel (0: none).",
    )
    corona_steps: int = knob(
        12,
        "Corona",
        unit="samples",
        range=(2, 32),
        advanced=True,
        help="The sun's corona, seen in eclipses and near it: samples a "
        "pixel (its streamers).",
    )

    LABEL: ClassVar = "Sun"
    PRESETS: ClassVar = {
        QualityLevel.LOW: {"detail": 1, "prominence_steps": 0, "corona_steps": 4},
        QualityLevel.MID: {"prominence_steps": 8, "corona_steps": 8},
        QualityLevel.ULTRA: {"detail": 3, "prominence_steps": 16, "corona_steps": 16},
    }


@dataclass(frozen=True)
class SunSurfaceLook:
    """The sun's surface and what is above it, as the impostor draws them
    (world file ``sun.surface``). Sizes are shares of its radius; gains of
    the disc's light.

    :ivar limb_u: limb darkening's linear term, per channel (r, g, b)
    :ivar limb_v: its quadratic term: ``I = 1 - u (1 - mu) - v (1 - mu)^2``
        (the limb redder with u larger in blue), normalised to a uniform
        disc's light
    :ivar glare: the lens glare's radiance at the disc's edge, as a share of
        the disc's (its fall-off as the inverse square of the angle)
    :ivar pole: its rotation axis, world frame (any length)
    :ivar rotation_period_s: one turn, seconds (0: none)
    :ivar seed: its noises' seed
    :ivar granule_size: a granule's width (the Sun's: ~1 Mm, 0.0015)
    :ivar granulation: their contrast
    :ivar granule_lifetime_s: a granule's life (one pattern fades into the
        next over it)
    :ivar supergranule_size: the network's cells (~30 Mm, 0.045)
    :ivar supergranulation: the network's contrast
    :ivar spot_cover: the spots' share of their latitude bands (5 to 35
        degrees)
    :ivar faculae: the faculae's brightening at the limb
    :ivar chromosphere: the chromosphere's light at the limb
    :ivar chromosphere_height: its thickness
    :ivar prominences: the prominences' light, a radius of them through
    :ivar prominence_cover: their share of the limb
    :ivar corona: the corona's light just past the limb, seen from afar (the
        Sun's ~1e-6: shown in eclipses)
    :ivar corona_falloff: k, its light falling as r^-k
    :ivar streamers: their contrast
    :ivar corona_reach: where it has faded out, in radii from the centre
    """

    limb_u: tuple[float, float, float] = (0.45, 0.62, 0.78)
    limb_v: tuple[float, float, float] = (0.15, 0.13, 0.08)
    glare: float = 1e-4
    pole: tuple[float, float, float] = (0.0, 0.0, 1.0)
    rotation_period_s: float = 2.19e6
    seed: int = 7
    granule_size: float = 0.0015
    granulation: float = 0.15
    granule_lifetime_s: float = 600.0
    supergranule_size: float = 0.045
    supergranulation: float = 0.02
    spot_cover: float = 0.02
    faculae: float = 0.3
    chromosphere: float = 3e-4
    chromosphere_height: float = 0.01
    prominences: float = 3e-3
    prominence_cover: float = 0.04
    corona: float = 1e-4
    corona_falloff: float = 4.0
    streamers: float = 0.5
    corona_reach: float = 6.0

    def __post_init__(self) -> None:
        mean = self.limb_mean()
        if np.any(mean <= 0.0):
            raise ValueError("limb_u, limb_v: the disc would give no light")
        for name in (
            "glare",
            "rotation_period_s",
            "granulation",
            "supergranulation",
            "faculae",
            "chromosphere",
            "prominences",
            "corona",
            "streamers",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name}: must not be negative")
        for name in (
            "granule_size",
            "supergranule_size",
            "granule_lifetime_s",
            "chromosphere_height",
        ):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name}: must be positive")
        if not 0.0 <= self.spot_cover <= 1.0 or not 0.0 <= self.prominence_cover <= 1.0:
            raise ValueError("spot_cover, prominence_cover: shares in [0, 1]")
        if self.corona_falloff <= 2.0:
            raise ValueError("corona_falloff: must be over 2 (a finite corona)")
        if self.corona_reach <= 1.0:
            raise ValueError("corona_reach: must be past the surface (> 1)")
        if not np.linalg.norm(self.pole) > 0.0:
            raise ValueError("pole: cannot be the zero vector")

    def limb_mean(self) -> np.ndarray:
        """:returns: (3,) the limb-darkened disc's mean intensity against its
        centre's: 1 - u / 3 - v / 6 (the integral of I over the disc's area)"""
        u, v = np.asarray(self.limb_u), np.asarray(self.limb_v)
        return 1.0 - u / 3.0 - v / 6.0


def sun_frame(pole: ArrayLike, angle: float) -> np.ndarray:
    """:returns: (3, 3) world -> the sun's own frame: its pole to z, turned
    by *angle* (radians) about it (column vectors: ``frame @ v``)"""
    z = np.asarray(pole, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    base = np.stack([x, y, z])  # rows: world -> pole frame
    c, s = math.cos(angle), math.sin(angle)
    spin = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])  # turned by -angle
    return spin @ base


def disc_along(
    dirs: ArrayLike, toward: ArrayLike, distance_radii: float, pixel_angle: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``sun_surface.glsl``'s ``sunDiscAlong`` on the CPU.

    :param dirs: (..., 3) view rays, unit
    :param toward: toward the sun's centre, unit
    :param distance_radii: the camera's distance to its centre, in its radii
    :param pixel_angle: a pixel's angle, radians
    :returns: (coverage, mu, impact), (...) each
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    toward = np.asarray(toward, dtype=np.float64)
    if distance_radii <= 1.0:
        shape = dirs.shape[:-1]
        return np.ones(shape), np.ones(shape), np.zeros(shape)
    along = dirs @ toward
    h = distance_radii * np.linalg.norm(np.cross(dirs, toward), axis=-1)
    footprint = max(distance_radii * pixel_angle, 1e-6)
    coverage = np.where(along > 0.0, np.clip((1.0 - h) / footprint + 0.5, 0, 1), 0.0)
    hit = np.minimum(h, 1.0)
    return coverage, np.sqrt(np.maximum(1.0 - hit * hit, 0.0)), h


def limb_darkening(mu: ArrayLike, u: ArrayLike, v: ArrayLike) -> np.ndarray:
    """``sun_surface.glsl``'s ``limbDarkening``: (..., 3) per channel."""
    x = 1.0 - np.asarray(mu, dtype=np.float64)[..., None]
    return np.maximum(1.0 - np.asarray(u) * x - np.asarray(v) * x * x, 0.0)


def cap_radius(angular_radius: float, pixel_angle: float) -> float:
    """:returns: the cap's angular radius, radians: a few pixels past the
    disc (its antialiased edge; the sky draws the glare beyond)"""
    return min(angular_radius + CAP_PIXELS * pixel_angle, CAP_MAX)


def _cap_mesh() -> GeomNode:
    """The cap: vertices (share of its angular radius, azimuth), a fan of
    rings from its centre."""
    vdata = GeomVertexData("sun_cap", GeomVertexFormat.get_v3(), Geom.UH_static)
    writer = GeomVertexWriter(vdata, "vertex")
    writer.add_data3f(0.0, 0.0, 0.0)
    for ring in range(1, CAP_RINGS + 1):
        share = ring / CAP_RINGS
        for segment in range(CAP_SEGMENTS):
            writer.add_data3f(share, 2.0 * math.pi * segment / CAP_SEGMENTS, 0.0)
    triangles = GeomTriangles(Geom.UH_static)

    def index(ring: int, segment: int) -> int:
        return 1 + (ring - 1) * CAP_SEGMENTS + segment % CAP_SEGMENTS

    for segment in range(CAP_SEGMENTS):
        triangles.add_vertices(0, index(1, segment), index(1, segment + 1))
    for ring in range(1, CAP_RINGS):
        for segment in range(CAP_SEGMENTS):
            a, b = index(ring, segment), index(ring, segment + 1)
            c, d = index(ring + 1, segment), index(ring + 1, segment + 1)
            triangles.add_vertices(a, c, d)
            triangles.add_vertices(a, d, b)
    geom = Geom(vdata)
    geom.add_primitive(triangles)
    node = GeomNode("sun_impostor")
    node.add_geom(geom)
    node.set_bounds(OmniBoundingVolume())
    node.set_final(True)
    return node


class SunImpostor:
    """The sun drawn as a sphere over the sky (see the module).

    :ivar node: the cap, a child of the sky's node
    """

    #: The settings it takes (``WorldSettings.apply``, ``settings_for``).
    SETTINGS_TYPE: ClassVar = SunSettings

    def __init__(
        self,
        sky: Sky,
        surface: SunSurfaceLook | None = None,
        settings: SunSettings | None = None,
    ) -> None:
        """
        :param sky: the sky it is drawn over (its node's inputs, its bin)
        :param surface: its look; None = the default
        :param settings: what it costs; None = the HIGH preset
        """
        from world_builder.sky.sky import SKY_BIN

        self._sky = sky
        self.node = sky.node.attach_new_node(_cap_mesh())
        self.node.set_shader(
            Shader.load(
                Shader.SL_GLSL,
                vertex=SHADER_PATH / "sun.vert",
                fragment=SHADER_PATH / "sun.frag",
            )
        )
        self.node.set_bin(SKY_BIN, SUN_DRAW_ORDER)
        # The disc's depth hides the stars behind it, and what is beyond it.
        self.node.set_depth_write(True)
        self._disc = PTA_LVecBase4f.empty_array(1)
        self._disc[0] = LVecBase4f(0.0, 0.0, 1.0, 1e9)
        self._floats = {
            name: PTA_float.empty_array(1)
            for name in ("uSunCap", "uSunModelRadius", "uSunPixelAngle")
        }
        # The sky's too: it draws the glare (sun_surface.glsl's sunLightAlong).
        sky.node.set_shader_input("uSunDisc", self._disc)
        sky.node.set_shader_input("uSunPixelAngle", self._floats["uSunPixelAngle"])
        for name in ("uSunCap", "uSunModelRadius"):
            self.node.set_shader_input(name, self._floats[name])
        self._frame = PTA_LMatrix4f.empty_array(1)
        self._frame[0] = LMatrix4f.ident_mat()
        self._granule_time = PTA_LVecBase2f.empty_array(1)
        self.node.set_shader_input("uGranuleTime", self._granule_time)
        # The sky's: it draws what is above the surface (sunAboveAlong).
        sky.node.set_shader_input("uSunFrame", self._frame)
        self._floats["uSunPixelAngle"][0] = 1e-3
        self._settings = settings or SunSettings()
        self.set_surface(surface or SunSurfaceLook())

    @property
    def settings(self) -> SunSettings:
        """What it costs (:meth:`set_settings`)."""
        return self._settings

    def set_settings(self, settings: SunSettings) -> None:
        """Change what it costs (live)."""
        self._settings = settings
        self.set_surface(self.surface)

    def set_surface(self, surface: SunSurfaceLook) -> None:
        """Its look (live)."""
        self.surface = surface
        # Normalised: the darkened disc gives a uniform one's light.
        self.node.set_shader_inputs(
            uLimbU=LVecBase3f(*surface.limb_u),
            uLimbV=LVecBase3f(*surface.limb_v),
            uSunLimbScale=LVecBase3f(*(1.0 / surface.limb_mean())),
        )
        glare = float(surface.glare) if self._settings.glare else 0.0
        self._sky.node.set_shader_input("uSunGlare", glare)
        settings = self._settings
        k = float(surface.corona_falloff)
        prominence = sun_surface.prominence_threshold(
            surface.prominence_cover, surface.seed
        )
        # What is above the surface: the sky's node (it draws it too).
        self._sky.node.set_shader_inputs(
            uSunSeed=int(surface.seed),
            uCorona=LVecBase4f(
                k, sun_surface.corona_beta(k), surface.streamers, surface.corona_reach
            ),
            uCoronaGain=float(surface.corona),
            uCoronaSteps=int(settings.corona_steps),
            uChromosphere=LVecBase2f(surface.chromosphere, surface.chromosphere_height),
            uProminence=LVecBase4f(
                surface.prominences,
                prominence,
                surface.prominence_cover,
                sun_surface.PROMINENCE_TOP,
            ),
            uProminenceSteps=int(settings.prominence_steps),
        )
        self.node.set_shader_inputs(
            uSunDetail=int(settings.detail),
            uGranules=LVecBase4f(
                1.0 / surface.granule_size,
                surface.granulation,
                1.0 / surface.supergranule_size,
                surface.supergranulation,
            ),
            uSpots=LVecBase4f(
                sun_surface.spot_threshold(surface.spot_cover, surface.seed),
                surface.faculae,
                surface.spot_cover,
                0.0,
            ),
        )

    def update(
        self,
        toward: ArrayLike,
        distance_radii: float,
        radius_m: float | None,
        pixel_angle: float | None,
        time: float = 0.0,
    ) -> None:
        """Per frame, after the sky's :meth:`~Sky.update` (its node's scale).

        :param toward: toward the sun's centre from the camera, unit
        :param distance_radii: the camera's distance to it in its radii (a
            sun without a position: 1 / sin of its angular radius)
        :param radius_m: its radius, metres; None without a position (no
            depth of its own: on the far plane)
        :param pixel_angle: a pixel's angle, radians; None: unknown (no window)
        :param time: the clock, seconds: its turn and its granules' life
        """
        if pixel_angle is not None:
            self._floats["uSunPixelAngle"][0] = float(pixel_angle)
        pixel = float(self._floats["uSunPixelAngle"][0])
        self._disc[0] = LVecBase4f(*toward, float(distance_radii))
        angular = math.asin(min(1.0 / distance_radii, 1.0))
        self._floats["uSunCap"][0] = cap_radius(angular, pixel)
        surface = self.surface
        angle = 0.0
        if surface.rotation_period_s > 0.0:
            angle = 2.0 * math.pi * math.fmod(time / surface.rotation_period_s, 1.0)
        frame = sun_frame(surface.pole, angle)
        # A mat3 input is a 4x4's upper 3x3, and GLSL's M * v is Panda's
        # v * M: the transpose.
        m = np.eye(4)
        m[:3, :3] = frame.T
        self._frame[0] = LMatrix4f(*m.ravel())
        # A pattern held 80 % of a granule's life, crossfaded into the next
        # over the rest (sunSurface skips the second's cells while held).
        lives = time / surface.granule_lifetime_s
        first = math.floor(lives)
        crossfade = max((lives - first - GRANULE_HOLD) / (1.0 - GRANULE_HOLD), 0.0)
        self._granule_time[0] = LVecBase2f(float(first % 65536), crossfade)
        scale = self._sky.node.get_sx()
        model = 0.0 if radius_m is None else float(radius_m) / max(scale, 1e-9)
        self._floats["uSunModelRadius"][0] = model

    def remove(self) -> None:
        self.node.remove_node()
