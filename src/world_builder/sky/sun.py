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
every frame (:meth:`StarImpostor.update`). The NumPy twins of the shaders'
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
    PTA_LVecBase4f,
    Shader,
)

from world_builder.magma import MagmaLook, magma_inputs
from world_builder.quality import QualityLevel, QualitySettings, knob
from world_builder.sky import sun_surface
from world_builder.sky.corona import CoronaLook, shader_inputs
from world_builder.sky.prominences import ProminenceInputs, ProminenceLook, instances
from world_builder.utils import filled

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
#: Its draw order in the sky's bin: after the sphere (0), before the stars
SUN_DRAW_ORDER = 1


@dataclass(frozen=True)
class StarSettings(QualitySettings):
    """What the sun's look costs (:mod:`world_builder.quality`): its surface
    over the disc's pixels (the impostor), what is above it (the corona's
    integral, the prominences' march) over the sky's pixels near it (the sky
    draws it, as the glare).

    :ivar glare: the lens glare round the disc. Live
    :ivar detail: the surface's layers: the first n scales of its magma
        (the shipped sun's: 1 granules and spots, 2 with the supergranules
        and faculae, 3 with finer granules). Live
    :ivar prominence_steps: the prominences' march: its samples' density
        through one (12: half a tube apart; at most 8 times as many; 0:
        none). Live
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
        help="The sun's surface seen near: its granules and spots; with "
        "the supergranules and bright faculae; with finer granules.",
    )
    prominence_steps: int = knob(
        12,
        "Prominences",
        unit="samples",
        range=(0, 32),
        advanced=True,
        help="The loops of glowing gas over the sun: how finely they are "
        "sampled (0: none).",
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

    LABEL: ClassVar = "Star"
    PRESETS: ClassVar = {
        QualityLevel.LOW: {"detail": 1, "prominence_steps": 0, "corona_steps": 4},
        QualityLevel.MID: {"prominence_steps": 8, "corona_steps": 8},
        QualityLevel.ULTRA: {"detail": 3, "prominence_steps": 16, "corona_steps": 16},
    }


@dataclass(frozen=True)
class StarSurfaceLook:
    """The sun's surface and what is above it, as the impostor draws them
    (world file ``sun.surface``). Sizes are shares of its radius; gains of
    the disc's light.

    :ivar limb_darkening_linear: limb darkening's linear term, per channel (r, g, b)
    :ivar limb_darkening_quadratic: its quadratic term:
        ``I = 1 - u (1 - mu) - v (1 - mu)^2``
        (the limb redder with u larger in blue), normalised to a uniform
        disc's light
    :ivar gain_glare: the lens glare's radiance at the disc's edge, as a share of
        the disc's (its fall-off as the inverse square of the angle)
    :ivar pole: its rotation axis, world frame (any length)
    :ivar rotation_period_s: one turn, seconds (0: none)
    :ivar seed: its spots' noise seed
    :ivar magma: its surface: granules, supergranules, their flow and
        temperatures (:class:`~world_builder.magma.MagmaLook`, sizes in
        its radii; no default: a star states its temperatures)
    :ivar sunspot_coverage: the spots' share of their latitude bands (5 to 35
        degrees)
    :ivar gain_faculae: the faculae's brightening at the limb

    What is above it is the star's, not its surface's: its chromosphere
    (:class:`ChromosphereLook`), corona
    (:class:`~world_builder.sky.corona.CoronaLook`) and prominences
    (:class:`~world_builder.sky.prominences.ProminenceLook`).
    """

    magma: MagmaLook
    limb_darkening_linear: tuple[float, float, float] = (0.45, 0.62, 0.78)
    limb_darkening_quadratic: tuple[float, float, float] = (0.15, 0.13, 0.08)
    gain_glare: float = 1e-4
    pole: tuple[float, float, float] = (0.0, 0.0, 1.0)
    rotation_period_s: float = 2.19e6
    seed: int = 7
    sunspot_coverage: float = 0.02
    gain_faculae: float = 0.3

    def __post_init__(self) -> None:
        mean = self.limb_mean()
        if np.any(mean <= 0.0):
            raise ValueError(
                "limb_darkening_linear, limb_darkening_quadratic: the disc would "
                "give no light"
            )
        for name in (
            "gain_glare",
            "rotation_period_s",
            "gain_faculae",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name}: must not be negative")
        if not 0.0 <= self.sunspot_coverage <= 1.0:
            raise ValueError("sunspot_coverage: a share in [0, 1]")
        if not np.linalg.norm(self.pole) > 0.0:
            raise ValueError("pole: cannot be the zero vector")

    def limb_mean(self) -> np.ndarray:
        """:returns: (3,) the limb-darkened disc's mean intensity against its
        centre's: 1 - u / 3 - v / 6 (the integral of I over the disc's area)"""
        u, v = (
            np.asarray(self.limb_darkening_linear),
            np.asarray(self.limb_darkening_quadratic),
        )
        return 1.0 - u / 3.0 - v / 6.0


@dataclass(frozen=True)
class ChromosphereLook:
    """The star's chromosphere (world file ``chromosphere``, beside
    ``is_star: true``): a glowing layer over its surface, its light falling
    by e every *height* up (no top edge).

    :ivar gain_light: its light at the limb seen from afar, a share of the disc's
    :ivar height_radii: its scale height, in the star's radii
    :ivar colour: its glow, linear, against the disc's light
    """

    gain_light: float = 3e-4
    height_radii: float = 0.003
    colour: tuple[float, float, float] = (1.0, 0.15, 0.04)

    def __post_init__(self) -> None:
        if not self.gain_light >= 0.0:
            raise ValueError("gain_light: must not be negative")
        if not self.height_radii > 0.0:
            raise ValueError("height_radii: must be positive")
        if any(not c >= 0.0 for c in self.colour):
            raise ValueError("colour: must not be negative")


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


class StarImpostor:
    """The sun drawn as a sphere over the sky (see the module).

    :ivar node: the cap, a child of the sky's node
    """

    #: The settings it takes (``WorldSettings.apply``, ``settings_for``).
    SETTINGS_TYPE: ClassVar = StarSettings

    def __init__(
        self,
        sky: Sky,
        surface: StarSurfaceLook,
        settings: StarSettings | None = None,
        corona: CoronaLook | None = None,
        prominences: ProminenceLook | None = None,
        chromosphere: ChromosphereLook | None = None,
    ) -> None:
        """
        :param sky: the sky it is drawn over (its node's inputs, its bin)
        :param surface: its look
        :param settings: what it costs; None = the HIGH preset
        :param corona: its envelope; None: none
        :param prominences: its prominences; None: none
        :param chromosphere: its chromosphere; None: none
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
        self._disc = filled(PTA_LVecBase4f, 1)
        self._disc[0] = LVecBase4f(0.0, 0.0, 1.0, 1e9)
        self._floats = {
            name: filled(PTA_float, 1)
            for name in ("uSunCap", "uSunModelRadius", "uSunPixelAngle")
        }
        # The sky's too: it draws the glare (sun_surface.glsl's sunLightAlong).
        sky.node.set_shader_input("uSunDisc", self._disc)
        sky.node.set_shader_input("uSunPixelAngle", self._floats["uSunPixelAngle"])
        for name in ("uSunCap", "uSunModelRadius"):
            self.node.set_shader_input(name, self._floats[name])
        self._frame = filled(PTA_LMatrix4f, 1)
        self._frame[0] = LMatrix4f.ident_mat()
        self._time = 0.0
        #: world -> the sun's own frame now (``sun_frame``; turned with it)
        self.frame = np.eye(3)
        # The sky's: it draws what is above the surface (sunAboveAlong).
        sky.node.set_shader_input("uSunFrame", self._frame)
        self._floats["uSunPixelAngle"][0] = 1e-3
        self._settings = settings or StarSettings()
        self.corona = corona
        self.chromosphere = chromosphere
        # The prominences: the sky's node (the cap, its child, inherits)
        self._prominences = ProminenceInputs(sky.node)
        self.prominences = prominences
        self.set_surface(surface)

    def frame_at(self, time: float) -> np.ndarray:
        """:returns: (3, 3) world -> its own frame at *time* (seconds):
        turned about its pole (``sun_frame``)"""
        surface = self.surface
        angle = 0.0
        if surface.rotation_period_s > 0.0:
            angle = 2.0 * math.pi * math.fmod(time / surface.rotation_period_s, 1.0)
        return sun_frame(surface.pole, angle)

    @property
    def time(self) -> float:
        """Its clock, seconds (:meth:`update`'s)."""
        return self._time

    @property
    def settings(self) -> StarSettings:
        """What it costs (:meth:`set_settings`)."""
        return self._settings

    def set_settings(self, settings: StarSettings) -> None:
        """Change what it costs (live)."""
        self._settings = settings
        self.set_surface(self.surface)

    def set_corona(self, corona: CoronaLook | None) -> None:
        """Its envelope (live; None: none)."""
        self.corona = corona
        settings = self._settings
        if corona is None:
            self._sky.node.set_shader_inputs(uCoronaGain=0.0, uCoronaSteps=0)
            return
        inputs = shader_inputs(corona)
        self._sky.node.set_shader_inputs(
            uCorona=LVecBase4f(*inputs["uCorona"]),
            uCoronaDipole=LVecBase4f(*inputs["uCoronaDipole"]),
            uCoronaShape=LVecBase4f(*inputs["uCoronaShape"]),
            uCoronaColour=LVecBase3f(*inputs["uCoronaColour"]),
            uCoronaField=int(inputs["uCoronaField"]),
            uCoronaSeed=int(corona.seed),
            uCoronaGain=float(inputs["uCoronaGain"]),
            uCoronaSteps=int(settings.corona_steps),
        )

    def set_chromosphere(self, chromosphere: ChromosphereLook | None) -> None:
        """Its chromosphere (live; None: none)."""
        self.chromosphere = chromosphere
        look = chromosphere or ChromosphereLook(gain_light=0.0)
        self._sky.node.set_shader_inputs(
            uChromosphere=LVecBase2f(look.gain_light, look.height_radii),
            uChromosphereColour=LVecBase3f(*look.colour),
        )

    def set_prominences(self, prominences: ProminenceLook | None) -> None:
        """Its prominences (live; None: none)."""
        self.prominences = prominences
        look = prominences
        gain = (
            (0.0, 0.0, 0.0)
            if look is None
            else tuple(look.gain_display * c for c in look.colour)
        )
        self._sky.node.set_shader_inputs(
            uPromColour=LVecBase3f(*gain),
            uPromSteps=int(self._settings.prominence_steps) if look is not None else 0,
        )
        insts = [] if look is None else instances(look, self._time)
        self._prominences.set(look, insts)

    def set_surface(self, surface: StarSurfaceLook) -> None:
        """Its look (live)."""
        self.surface = surface
        # Normalised: the darkened disc gives a uniform one's light.
        self.node.set_shader_inputs(
            uLimbU=LVecBase3f(*surface.limb_darkening_linear),
            uLimbV=LVecBase3f(*surface.limb_darkening_quadratic),
            uSunLimbScale=LVecBase3f(*(1.0 / surface.limb_mean())),
        )
        glare = float(surface.gain_glare) if self._settings.glare else 0.0
        self._sky.node.set_shader_input("uSunGlare", glare)
        # What is above the surface: the sky's node (it draws it too).
        self._sky.node.set_shader_inputs(
            uSunSeed=int(surface.seed),
        )
        self.set_chromosphere(self.chromosphere)
        self.set_corona(self.corona)  # their steps are the settings'
        self.set_prominences(self.prominences)
        self._magma = magma_inputs(surface.magma).bind(self.node)
        self._magma.set_time(self._time)
        self.node.set_shader_inputs(
            uSunDetail=int(self._settings.detail),
            uSpots=LVecBase4f(
                sun_surface.spot_threshold(surface.sunspot_coverage, surface.seed),
                surface.gain_faculae,
                surface.sunspot_coverage,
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
        :param time: the clock, seconds: its turn and its surface's flow
        """
        if pixel_angle is not None:
            self._floats["uSunPixelAngle"][0] = float(pixel_angle)
        pixel = float(self._floats["uSunPixelAngle"][0])
        self._disc[0] = LVecBase4f(*toward, float(distance_radii))
        angular = math.asin(min(1.0 / distance_radii, 1.0))
        self._floats["uSunCap"][0] = cap_radius(angular, pixel)
        frame = self.frame_at(time)
        self.frame = frame
        # A mat3 input is a 4x4's upper 3x3, and GLSL's M * v is Panda's
        # v * M: the transpose.
        m = np.eye(4)
        m[:3, :3] = frame.T
        self._frame[0] = LMatrix4f(*m.ravel())
        # The flow's clock: its phases, wrapped in float64.
        self._time = float(time)
        self._magma.set_time(self._time)
        # The prominences alive now (their lifecycle and flow: the clock's)
        self._prominences.update(self.prominences, self._time)
        scale = self._sky.node.get_sx()
        model = 0.0 if radius_m is None else float(radius_m) / max(scale, 1e-9)
        self._floats["uSunModelRadius"][0] = model

    def remove(self) -> None:
        self.node.remove_node()
