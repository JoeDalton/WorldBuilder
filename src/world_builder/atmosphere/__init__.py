"""
Atmospheres: single scattering of sunlight by air (Rayleigh) and haze (Mie).

Every shader that draws something seen through air includes
``shaders/atmosphere.glsl`` and calls ``applyAtmospheres`` on its linear
colour; :class:`Atmospheres` feeds it the uniforms of every atmosphere in the
world, once per frame, through arrays shared by all those shaders. A body seen
through another's air (a moon from the ground) is dimmed and tinted by it.

The model, per view ray: march ``AtmosphereSettings.steps`` samples (the
shaders' ``ATMO_STEPS``) through each atmosphere crossed; at each, the
optical depth toward the sun is analytic (Chapman function, erfcx form,
~1.5 % from a numerical integral), and only the lit
share of the sample's stretch gets sun (the planet's shadow is found
analytically along the ray, so its edge moves smoothly). That gives the sky
colour, sunsets, the limb seen from space, aerial perspective and the
reddened sunlight on the ground. The sunlight's transmittance and the light
scattered more than once (Hillaire 2020's approximation) come from tables
precomputed per atmosphere (:mod:`.tables`).
:attr:`AtmosphereParams.sunlight_slant_radius_m` lengthens grazing sunlight's
path, so a small planet's sunsets are as red as Earth's.

The CPU side (:func:`depth_toward`, :meth:`Atmospheres.transmittance_to_sun`,
:meth:`Atmospheres.light_at`) evaluates the same formulas, to light what is
drawn without these shaders (Panda3D lights, the ocean).

Defaults are Earth's air (Bruneton 2017's constants) over a 60 km shell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import (
    LMatrix4f,
    LVecBase4f,
    NodePath,
    PTA_int,
    PTA_LMatrix4f,
    PTA_LVecBase4f,
    SamplerState,
    Texture,
)

from world_builder.atmosphere.tables import (
    MULTIPLE_SIZE,
    TRANSMITTANCE_SIZE,
    multiple_table,
    ozone_toward,
    table_texture,
    transmittance_table,
    write_rows,
)
from world_builder.quality import QualityLevel, QualitySettings, knob
from world_builder.utils import filled

SHADER_PATH = Path(__file__).parent / "shaders"
#: Atmospheres one shader can take (must match MAX_ATMOSPHERES in the GLSL):
#: a world's bodies with air. A ray missing one costs its shaders a sphere
#: test; its tables are a slice of the shared textures.
MAX_ATMOSPHERES = 10


@dataclass(frozen=True)
class AtmosphereSettings(QualitySettings):
    """What the air costs (:mod:`world_builder.quality`): every shader that
    sees through it marches its view rays, so these weigh on every pixel of
    terrain, sky, sea and cloud deck. Both live.

    :ivar steps: samples per atmosphere along a pixel's view ray
    :ivar vertex_steps: along a vertex's (the stars)
    """

    steps: int = knob(
        8,
        "Quality",
        unit="samples",
        range=(2, 16),
        help="Samples along a view ray where the air is marched per pixel "
        "(from space, far ground, the sea's reflection; the grids are baked "
        "at 16): fewer band the dusk sky and the haze there.",
    )
    vertex_steps: int = knob(
        4,
        "Quality on stars and clouds",
        unit="samples",
        range=(1, 8),
        advanced=True,
        help="The same, per vertex, for the stars.",
    )
    aerial: bool = knob(
        True,
        "Air from a grid",
        help="The air in front of the ground, sea and models from a grid "
        "baked once a frame instead of marched per pixel (cheaper).",
    )

    god_rays: bool = knob(
        True,
        "God rays",
        help="The clouds' and the mountains' shadows in the air in front of "
        "the ground, sea and models: shafts of light under broken cloud and "
        "down valleys at a low sun (with the air from a grid).",
    )

    LABEL: ClassVar = "Air"
    PRESETS: ClassVar = {
        QualityLevel.LOW: {"steps": 4, "vertex_steps": 2, "god_rays": False},
        QualityLevel.MID: {"steps": 6, "vertex_steps": 3, "god_rays": False},
        QualityLevel.ULTRA: {"steps": 12, "vertex_steps": 8},
    }


@dataclass(frozen=True)
class AtmosphereParams:
    """One planet's air. Lengths in metres, coefficients per metre at the ground.

    :ivar height_m: top of the atmosphere above the ground radius
    :ivar rayleigh_per_m: Rayleigh scattering (r, g, b): blue sky, red sunsets
    :ivar rayleigh_height_m: its scale height
    :ivar mie_per_m: Mie (aerosol) scattering: haze, the glow around the sun
    :ivar mie_extinction_per_m: Mie extinction (scattering plus absorption)
    :ivar mie_height_m: its scale height
    :ivar mie_anisotropy: Mie anisotropy (forward scattering, 0-1)
    :ivar scattered_sunlight_gain: radiance scale of the scattered sunlight, in the
        renderer's linear units (the terrain's sun is ~2.6)
    :ivar multiple_scattering_gain: scale of the light scattered more than once
        (:mod:`.tables`' multiple-scattering table, Hillaire's
        approximation): 1 physical; it lights air the sun does not (the
        planet's shadow at dusk is blue-grey, not black)
    :ivar ozone_per_m: the ozone layer's absorption (r, g, b) per metre at its peak:
        absorbs orange and green, so the twilight sky stays blue (Hillaire
        2020's Earth); (0, 0, 0) none
    :ivar ozone_altitude_m: its peak's altitude
    :ivar ozone_width_m: its half-width: a tent, 0 beyond the peak +- this
    :ivar ground_albedo: the ground's reflectance, bouncing sunlight back
        into the air (in the multiple scattering): brightens the low sky by
        day
    :ivar sunlight_slant_radius_m: sunlight's slant through the air is taken as over a
        planet of this radius, if larger than the real one: as red near the
        terminator as there (a 600 km planet's grazing sunlight crosses ~11
        air masses, Earth's ~38), the same overhead. None = physical
    """

    height_m: float = 60e3
    rayleigh_per_m: tuple[float, float, float] = (5.802e-6, 13.558e-6, 33.1e-6)
    rayleigh_height_m: float = 8000.0
    mie_per_m: float = 3.996e-6
    mie_extinction_per_m: float = 4.44e-6
    mie_height_m: float = 1200.0
    mie_anisotropy: float = 0.8
    scattered_sunlight_gain: float = 22.0
    multiple_scattering_gain: float = 1.0
    ground_albedo: float = 0.3
    ozone_per_m: tuple[float, float, float] = (0.650e-6, 1.881e-6, 0.085e-6)
    ozone_altitude_m: float = 25e3
    ozone_width_m: float = 15e3
    sunlight_slant_radius_m: float | None = 6371e3


#: The vec4 uniform arrays atmosphere.glsl reads, MAX_ATMOSPHERES each.
_ARRAYS = (
    "uAtmoCam",
    "uAtmoShape",
    "uAtmoScatter",
    "uAtmoMie",
    "uAtmoExtra",
    "uAtmoOzone",
)


class Atmospheres:
    """The atmospheres of a world, as shader inputs shared by every node bound.

    The inputs are uniform arrays (``MAX_ATMOSPHERES`` entries each) that
    :meth:`update` rewrites in place, so every bound node sees each frame's
    values without being touched again.

    Usage::

        atmospheres = Atmospheres()
        index = atmospheres.add(planet_radius, AtmosphereParams(), position)
        atmospheres.bind(terrain.root)        # and the sky, clouds...
        # every frame, camera in the world frame (float64):
        atmospheres.update(camera_world)
    """

    #: The settings it takes (``WorldSettings.apply``, ``settings_for``).
    SETTINGS_TYPE: ClassVar = AtmosphereSettings

    def __init__(self, settings: AtmosphereSettings | None = None) -> None:
        """
        :param settings: what the air costs; None = the HIGH preset
        """
        self._bodies: list[list] = []  # [radius, params, position]
        #: Per atmosphere, its sun's brightness gain (World: the sun's
        #: distance, StarGeometry.gain_at its centre): scattered_sunlight_gain's factor
        self._sun_gains: list[float] = []
        self._count = filled(PTA_int, 1)
        self._steps = filled(PTA_int, 1)
        self._vertex_steps = filled(PTA_int, 1)
        self._arrays = {
            name: filled(PTA_LVecBase4f, MAX_ATMOSPHERES) for name in _ARRAYS
        }
        #: The transmittance tables (:mod:`.tables`), every atmosphere's.
        self.transmittance = table_texture(
            "atmosphere_transmittance", TRANSMITTANCE_SIZE, MAX_ATMOSPHERES
        )
        #: The aerial-perspective cells' atlas (:mod:`.aerial`), baked by
        #: :meth:`attach_aerial`; read by applyAtmospheres while on.
        self.aerial_texture = Texture("aerial_perspective")
        self.aerial_texture.setup_2d_texture(
            256, 256, Texture.T_half_float, Texture.F_rgba16
        )
        self.aerial_texture.set_magfilter(SamplerState.FT_linear)
        self.aerial_texture.set_minfilter(SamplerState.FT_linear)
        self.aerial_texture.set_wrap_u(SamplerState.WM_clamp)
        self.aerial_texture.set_wrap_v(SamplerState.WM_clamp)
        self._aerial_on = filled(PTA_int, 1)
        self._aerial_to_clip = filled(PTA_LMatrix4f, 1)
        self._aerial_to_clip[0] = LMatrix4f.ident_mat()
        self._aerial_range = filled(PTA_LVecBase4f, 1)
        self._aerial_range[0] = LVecBase4f(0.0, 1.0, 0.0, 0.0)
        self.aerial = None
        #: The god rays' switch and the atmosphere they shade (-1: none), the
        #: aerial bake's (god_rays.glsl).
        self._god_rays = filled(PTA_int, 1)
        self._god_rays_atmo = filled(PTA_int, 1)
        self._god_rays_atmo[0] = -1
        self._god_ray_roots: list[NodePath] = []
        self._god_ray_binders: list = []
        #: The multiple-scattering tables, every atmosphere's.
        self.multiple = table_texture(
            "atmosphere_multiple", MULTIPLE_SIZE, MAX_ATMOSPHERES, fill=0.0
        )
        self.set_settings(settings or AtmosphereSettings())

    @property
    def settings(self) -> AtmosphereSettings:
        """What the air costs (:meth:`set_settings`)."""
        return self._settings

    def set_settings(self, settings: AtmosphereSettings) -> None:
        """Change what the air costs, live on every bound node (the step
        counts are arrays written in place)."""
        self._settings = settings
        self._steps[0] = settings.steps
        self._vertex_steps[0] = settings.vertex_steps
        self._god_rays[0] = int(settings.god_rays)

    def add(
        self, radius: float, params: AtmosphereParams, position: ArrayLike = (0, 0, 0)
    ) -> int:
        """Add a planet's atmosphere.

        :param radius: the planet's ground (sea-level) radius, metres
        :param params: the air
        :param position: the planet centre in the world frame (float64)
        :returns: its index (the GLSL's atmosphere index)
        :raises ValueError: past :data:`MAX_ATMOSPHERES`
        """
        if len(self._bodies) >= MAX_ATMOSPHERES:
            raise ValueError(f"at most {MAX_ATMOSPHERES} atmospheres")
        self._bodies.append([float(radius), params, np.asarray(position, float)])
        self._sun_gains.append(1.0)
        index = len(self._bodies) - 1
        p = params
        self._arrays["uAtmoShape"][index] = LVecBase4f(
            radius, radius + p.height_m, p.rayleigh_height_m, p.mie_height_m
        )
        self._arrays["uAtmoScatter"][index] = LVecBase4f(*p.rayleigh_per_m, p.mie_per_m)
        self._arrays["uAtmoExtra"][index] = LVecBase4f(
            p.multiple_scattering_gain,
            _curve(radius, p),
            p.ozone_altitude_m,
            p.ozone_width_m,
        )
        self._arrays["uAtmoOzone"][index] = LVecBase4f(*p.ozone_per_m, 0.0)
        write_rows(self.transmittance, index, transmittance_table(radius, params))
        write_rows(self.multiple, index, multiple_table(float(radius), params))
        self._count[0] = len(self._bodies)
        return index

    def set_position(self, index: int, position: ArrayLike) -> None:
        """Move a planet (orbits): its centre in the world frame, float64."""
        self._bodies[index][2] = np.asarray(position, float)

    def set_sun_gain(self, index: int, gain: float) -> None:
        """Scale atmosphere *index*'s scattered sunlight (its
        ``scattered_sunlight_gain``) by *gain*: the sun's brightness there against the
        reference distance's (:class:`world_builder.sun.StarGeometry`). The
        shaders see it at the next :meth:`update`."""
        self._sun_gains[index] = float(gain)

    def params(self, index: int) -> AtmosphereParams:
        """:returns: the air of atmosphere *index*"""
        return self._bodies[index][1]

    def __len__(self) -> int:
        return len(self._bodies)

    def bind(self, node: NodePath) -> None:
        """Give a node (and its subtree) the atmosphere uniforms."""
        node.set_shader_input("uAtmoCount", self._count)
        node.set_shader_input("uAtmoSteps", self._steps)
        node.set_shader_input("uAtmoVertexSteps", self._vertex_steps)
        node.set_shader_input("uAtmoTransmittance", self.transmittance)
        node.set_shader_input("uAtmoMultiple", self.multiple)
        node.set_shader_input("uAerial", self.aerial_texture)
        node.set_shader_input("uAerialOn", self._aerial_on)
        node.set_shader_input("uAerialToClip", self._aerial_to_clip)
        node.set_shader_input("uAerialRange", self._aerial_range)
        for name, array in self._arrays.items():
            node.set_shader_input(name, array)

    def update(self, camera_world: ArrayLike) -> None:
        """Per frame: the camera's place in each atmosphere (float64 maths).

        :param camera_world: the camera in the world frame, metres
        """
        camera = np.asarray(camera_world, dtype=np.float64)
        for index, (radius, params, position) in enumerate(self._bodies):
            gain = self._sun_gains[index]
            offset = camera - position
            rho2 = float(offset @ offset)
            top = radius + params.height_m
            self._arrays["uAtmoCam"][index] = LVecBase4f(*offset, (rho2 - top * top))
            self._arrays["uAtmoMie"][index] = LVecBase4f(
                params.mie_extinction_per_m,
                params.mie_anisotropy,
                params.scattered_sunlight_gain * gain,
                rho2 - radius * radius,
            )
        if self.aerial is not None:
            self.aerial.update(
                [
                    (camera - position, radius, radius + params.height_m)
                    for radius, params, position in self._bodies
                ],
                self._settings.aerial,
            )

    def attach_aerial(
        self, output: Any, camera: NodePath, lens: Any, sun: Any, shadows: Any = None
    ) -> None:
        """Bake the aerial-perspective cells each frame (:mod:`.aerial`) for
        applyAtmospheres to read instead of marching (while
        :attr:`AtmosphereSettings.aerial`).

        :param output: the window (its GSG bakes them)
        :param camera: the main camera (the grid's view)
        :param lens: its lens
        :param sun: the sky's ``uSunDir`` input (``Sky.sun_input``)
        :param shadows: the world's ``Shadows`` (eclipses, rings), None none
        """
        from world_builder.atmosphere.aerial import AerialPerspective

        if self.aerial is not None:
            return
        self.aerial = AerialPerspective(output, self, camera, lens, sun)
        if shadows is not None:
            shadows.bind(self.aerial.root)

    def god_ray_root(self, root: NodePath) -> None:
        """A bake that takes the god rays (god_rays.glsl: the aerial cells,
        the sky-view table): their switch and atmosphere now, and what
        :meth:`bind_god_rays` gives, now and later."""
        from world_builder.clouds.shadow_defaults import cloud_shadow_defaults

        cloud_shadow_defaults(root)  # no clouds until bind_god_rays
        root.set_shader_inputs(
            uGodRays=self._god_rays, uGodRaysAtmo=self._god_rays_atmo
        )
        self._god_ray_roots.append(root)
        for bind in self._god_ray_binders:
            bind(root)

    def bind_god_rays(self, atmosphere: int, binders: list) -> None:
        """Give the bakes that take the god rays (:meth:`god_ray_root`) what
        shades the air of one atmosphere's planet
        (:attr:`AtmosphereSettings.god_rays`): each of *binders* sets its
        inputs on a bake's root (the clouds' ``bind_shadow_inputs``, their
        shadow maps' and light volumes' ``bind``, the mountains'
        ``ShadowMap.bind``). Again with new clouds.

        :param atmosphere: the planet's atmosphere index
        """
        self._god_rays_atmo[0] = int(atmosphere)
        self._god_ray_binders.extend(binders)
        self._god_ray_roots = [r for r in self._god_ray_roots if not r.is_empty()]
        for root in self._god_ray_roots:
            for bind in binders:
                bind(root)

    def camera_inside(self) -> int:
        """:returns: the atmosphere the camera was in at the last
        :meth:`update` (atmosphere.glsl's test: below its top), -1 none"""
        for index in range(len(self._bodies)):
            if self._arrays["uAtmoCam"][index][3] < 0.0:
                return index
        return -1

    def transmittance_to_sun(
        self,
        index: int,
        point_world: ArrayLike,
        sun_direction: ArrayLike,
        sun_radius: float = 0.0,
    ) -> np.ndarray:
        """Sunlight reaching points through atmosphere *index*: the GLSL's
        atmoSunlight on the CPU (the same formula, :func:`depth_toward`, with
        the same ``sunlight_slant_radius_m`` scale; the ozone's depth from its table,
        :func:`.tables.ozone_toward`).

        :param point_world: (..., 3) points in the world frame, metres
        :param sun_direction: toward the sun, world frame (any length)
        :param sun_radius: the sun's angular radius, radians (the shaders'
            uSunAngularRadius): within it of the geometric horizon, the
            disc's share above, through the air along that part's middle;
            0 = a point
        :returns: (..., 3) factors in [0, 1]: 1 above the air, 0 in the
            planet's shadow
        """
        radius, params, position = self._bodies[index]
        p = np.asarray(point_world, float) - position
        d = np.asarray(sun_direction, float)
        d = d / np.sqrt(d @ d)
        if p.ndim == 1:
            if sun_radius <= 0.0:  # one point: in floats, 3x faster
                return self._transmittance_one(index, p, d)
            return self.transmittance_to_sun(index, p[None], d, sun_radius)[0] * 1.0
        rho = np.sqrt(np.sum(p * p, axis=-1))
        r = np.maximum(rho, radius)
        along = p @ d
        cos_sun = along / np.maximum(rho, 1e-9)
        share = np.ones_like(rho)
        if sun_radius > 0.0:
            # atmoSunlight's disc: its share over the geometric horizon, seen
            # along the middle of that part
            dip = np.arccos(np.minimum(radius / r, 1.0))
            above = np.arcsin(np.clip(along / np.maximum(r, 1e-9), -1.0, 1.0)) + dip
            low = above < sun_radius
            x = np.clip(-above / sun_radius, -1.0, 1.0)
            share = np.where(
                low, 0.5 - (x * np.sqrt(1.0 - x * x) + np.arcsin(x)) / math.pi, 1.0
            )
            cos_sun = np.where(low, np.sin(0.5 * (above + sun_radius) - dip), cos_sun)
        # Rayleigh and Mie at once: their scale heights on a last axis.
        heights = np.array([params.rayleigh_height_m, params.mie_height_m])
        depth = depth_toward(
            r[..., None], cos_sun[..., None], radius, heights, _curve(radius, params)
        )
        ozone = ozone_toward(r, cos_sun, radius, params)
        through = np.exp(
            -(
                np.asarray(params.rayleigh_per_m) * depth[..., :1]
                + params.mie_extinction_per_m * depth[..., 1:]
                + np.asarray(params.ozone_per_m) * ozone[..., None]
            )
        )
        through = np.where(depth[..., :1] >= 1e9, 0.0, through)  # planet in the way
        through = through * np.maximum(share, 0.0)[..., None]
        above = (r >= radius + params.height_m) & (along >= 0.0)
        return np.where(above[..., None], 1.0, through)  # above the air, sun ahead

    def _transmittance_one(self, index: int, p: np.ndarray, d: np.ndarray):
        """:meth:`transmittance_to_sun` at one point *p* (relative to the
        centre), toward a unit *d*."""
        radius, params, _ = self._bodies[index]
        rho = math.sqrt(float(p @ p))
        r = max(rho, radius)
        along = float(p @ d)
        if r >= radius + params.height_m and along >= 0.0:
            return np.ones(3)  # above the air, the sun not behind it
        cos_sun = along / max(rho, 1e-9)
        curve = _curve(radius, params)
        depth_r = depth_toward(r, cos_sun, radius, params.rayleigh_height_m, curve)
        depth_m = depth_toward(r, cos_sun, radius, params.mie_height_m, curve)
        if depth_r >= 1e9:
            return np.zeros(3)  # the planet is in the way
        ozone = float(ozone_toward(r, cos_sun, radius, params))
        return np.exp(
            -(
                np.asarray(params.rayleigh_per_m) * depth_r
                + params.mie_extinction_per_m * depth_m
                + np.asarray(params.ozone_per_m) * ozone
            )
        )

    def light_at(
        self,
        index: int,
        point_world: ArrayLike,
        sun_direction: ArrayLike,
        sun_colour: ArrayLike,
        sky_light: ArrayLike,
        sun_radius: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The light at points in atmosphere *index*, as the terrain's
        shader lights its ground: for lighting anything else there (Panda3D
        lights, the ocean...).

        :param point_world: (..., 3) points in the world frame, metres
        :param sun_direction: toward the sun, world frame
        :param sun_colour: sunlight above the air, linear RGB
        :param sky_light: the sky's light by day, linear RGB
        :param sun_radius: the sun's angular radius (:meth:`transmittance_to_sun`)
        :returns: (direct, ambient), (..., 3) each: the sunlight through the
            air (0 in the planet's shadow), and the sky light, fading through
            twilight (:func:`twilight`)
        """
        radius, _, position = self._bodies[index]
        p = np.asarray(point_world, float) - position
        d = np.asarray(sun_direction, float)
        d = d / np.sqrt(d @ d)
        direct = np.asarray(sun_colour, float) * self.transmittance_to_sun(
            index, point_world, d, sun_radius
        )
        cos_sun = (p @ d) / np.maximum(np.sqrt(np.sum(p * p, axis=-1)), 1e-9)
        ambient = (
            np.asarray(sky_light, float) * np.asarray(twilight(cos_sun))[..., None]
        )
        return direct, ambient


def twilight(cos_sun: ArrayLike) -> float | np.ndarray:
    """How much of the sky's light is left with the sun at *cos_sun* from
    the vertical: terrain.frag's ``smoothstep(-0.2, 0.2, dot(up, L))``. A
    float for a float, an array for an array."""
    t = np.clip((np.asarray(cos_sun, float) + 0.2) / 0.4, 0.0, 1.0)
    out = t * t * (3.0 - 2.0 * t)
    return float(out) if out.ndim == 0 else out


def in_shadow(
    point: ArrayLike, sun_direction: ArrayLike, radius: float
) -> bool | np.ndarray:
    """Whether a body of *radius* (centred at the origin) hides the sun from
    points ((..., 3)): for airless bodies, which :meth:`Atmospheres.light_at`
    does not cover. The shadow is the body's cylinder away from the sun (the
    sun is taken as a point at infinity: no penumbra). A bool for one point,
    an array for several."""
    p = np.asarray(point, float)
    d = np.asarray(sun_direction, float)
    d = d / np.linalg.norm(d)
    along = p @ d
    hidden = (along < 0.0) & (np.sum(p * p, axis=-1) - along * along < radius * radius)
    return bool(hidden) if hidden.ndim == 0 else hidden


def _curve(radius: float, params: AtmosphereParams) -> float:
    """atmosphere.glsl's slant curvature scale (uAtmoExtra.y)."""
    if params.sunlight_slant_radius_m is None:
        return 1.0
    return max(1.0, params.sunlight_slant_radius_m / radius)


def _chapman(x: ArrayLike, cos_chi: ArrayLike) -> np.ndarray:
    y = np.sqrt(0.5 * x) * cos_chi
    erfcx = 1.0 / (1.1635781 * y + np.sqrt(0.3707296 * y * y + 1.0))
    return np.sqrt(1.5707963 * x) * erfcx


def _chapman_one(x: float, cos_chi: float) -> float:
    y = math.sqrt(0.5 * x) * cos_chi
    erfcx = 1.0 / (1.1635781 * y + math.sqrt(0.3707296 * y * y + 1.0))
    return math.sqrt(1.5707963 * x) * erfcx


def _depth_toward_one(
    r: float, cos_chi: float, ground: float, height: float, curve: float
) -> float:
    """:func:`depth_toward` for floats, in floats."""
    density = math.exp(-(r - ground) / height)
    k = curve / height
    if cos_chi >= 0.0:
        return height * density * _chapman_one(r * k, cos_chi)
    tangent = r * math.sqrt(max(0.0, 1.0 - cos_chi * cos_chi))
    if tangent < ground:
        return 1e9
    return height * (
        2.0 * math.exp(-(tangent - ground) / height) * _chapman_one(tangent * k, 0.0)
        - density * _chapman_one(r * k, -cos_chi)
    )


def depth_toward(
    r: ArrayLike,
    cos_chi: ArrayLike,
    ground: float,
    height: float,
    curve: float = 1.0,
) -> float | np.ndarray:
    """atmosphere.glsl's atmoDepthToward: optical depth (density-weighted
    metres) from radius *r* toward a direction at *cos_chi* from the vertical,
    through a layer of scale height *height* over a ground of radius
    *ground*; 1e9 if the planet is in the way. A float for floats, an array
    for arrays (broadcast).

    *curve* (>= 1) takes the slant through the air as over a planet that many
    times larger (:attr:`AtmosphereParams.sunlight_slant_radius_m`): the same overhead,
    longer near the horizon.
    """
    if np.ndim(r) == 0 and np.ndim(cos_chi) == 0 and np.ndim(height) == 0:
        return _depth_toward_one(float(r), float(cos_chi), ground, height, curve)
    r = np.asarray(r, dtype=np.float64)
    cos_chi = np.asarray(cos_chi, dtype=np.float64)
    height = np.asarray(height, dtype=np.float64)
    k = curve / height
    # Toward the sky; below the horizon, the same from the far side: both
    # sides of the tangent point (horizontal there: Chapman is sqrt(pi x /
    # 2)), minus the side behind the start.
    away = height * np.exp(-(r - ground) / height) * _chapman(r * k, np.abs(cos_chi))
    tangent = r * np.sqrt(np.maximum(0.0, 1.0 - cos_chi * cos_chi))
    # Clamped: past it the planet is in the way, and the value is dropped.
    over = np.exp(np.minimum((ground - tangent) / height, 50.0))
    down = 2.0 * height * over * np.sqrt(1.5707963 * tangent * k) - away
    out = np.where(cos_chi >= 0.0, away, np.where(tangent < ground, 1e9, down))
    return float(out) if out.ndim == 0 else out


_DEFAULTS: dict | None = None


def bind_defaults(node: NodePath) -> None:
    """Give a node "no atmosphere" inputs, so shaders including
    atmosphere.glsl run unchanged until :meth:`Atmospheres.bind` overrides
    them (a GLSL uniform the shader reads must always be set)."""
    global _DEFAULTS
    if _DEFAULTS is None:
        count = filled(PTA_int, 1)
        count[0] = 0
        steps = filled(PTA_int, 1)
        steps[0] = AtmosphereSettings.steps
        vertex_steps = filled(PTA_int, 1)
        vertex_steps[0] = AtmosphereSettings.vertex_steps
        _DEFAULTS = {
            "uAtmoCount": count,
            "uAtmoSteps": steps,
            "uAtmoVertexSteps": vertex_steps,
            "uAtmoTransmittance": table_texture("no_atmosphere", (1, 1), 1),
            "uAtmoMultiple": table_texture("no_atmosphere", (1, 1), 1, fill=0.0),
            "uAerial": table_texture("no_atmosphere", (1, 1), 1, fill=0.0),
            "uAerialOn": count,  # 0
            "uAerialToClip": LMatrix4f.ident_mat(),
            "uAerialRange": LVecBase4f(0.0, 1.0, 0.0, 0.0),
        }
        for name in _ARRAYS:
            array = filled(PTA_LVecBase4f, MAX_ATMOSPHERES)
            for i in range(MAX_ATMOSPHERES):
                array[i] = LVecBase4f(0.0, 0.0, 1.0, 1.0)
            _DEFAULTS[name] = array
    for name, value in _DEFAULTS.items():
        node.set_shader_input(name, value)
