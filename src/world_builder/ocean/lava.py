"""
A planet's lava sea: its lowlands hold lava instead of water. The terrain
draws it (``terrain_lava.frag``: the seabed lifted to sea level, flat, its
crust lit like rock and the magma's blackbody light added,
:mod:`world_builder.magma`); :class:`LavaSurface` gives the terrain its look
and runs the magma's clock. No waves, foam or reflection: none of
:class:`~world_builder.ocean.Sea`'s near look.

Its ``lava_river`` volcanoes may glow with lava seeping down their upper
flanks from the crater (:class:`LavaSeep`, drawn by the same shader); its
active volcanoes (``lava_river`` and ``erupting``) throw incandescent
spatter from their crater (:class:`~world_builder.ocean.spatter.LavaSpatter`;
an erupting one holds no lake, its pyrocumulus rising from it).

The air over it may shimmer (:class:`HeatShimmer`): the lava shader writes
its heat into the view's alpha, fading with the distance, and the view's
post chain pushes the pixels about where it is hot
(:meth:`world_builder.post.PostChain.set_heat`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from world_builder.magma import MagmaBinding, MagmaLook, magma_inputs
from world_builder.ocean.lava_light import LavaGlow, LavaLight
from world_builder.ocean.spatter import LavaSpatter, SpatterNodes

if TYPE_CHECKING:
    from world_builder.terrain.terrain import Terrain

__all__ = ["LAVA", "MAX_SEEPING", "HeatShimmer", "LavaLook", "LavaSeep", "LavaSurface"]

#: The terrain's liquid name for lava (:meth:`Terrain.set_liquid`)
LAVA = "lava"
#: The most ``lava_river`` volcanoes a planet's seeping lava is drawn on
#: (the shader's MAX_SEEPING; the first ones of its spec)
MAX_SEEPING = 8


@dataclass(frozen=True)
class LavaSeep:
    """Lava seeping down a ``lava_river`` volcano's upper flanks: thin glowing
    rivulets from under its crater's rim, meandering down in lanes round the
    cone, pulsing downhill, each lane its own length (terrain_lava.frag's
    ``volcanoSeep``).

    :ivar lanes: the lanes round the cone (a rivulet's place in each)
    :ivar active_share: the share of the lanes that hold one, 0-1
    :ivar width_m: (narrowest, widest) a rivulet's width, metres
    :ivar reach: the longest runs down the flank, a share of it from the rim
        to the base (each lane's 35-100 % of it)
    :ivar gain: their light, times the lava's (:attr:`LavaLook.emission_gain`)
    :ivar speed_mps: how fast the pulses run down them, metres a second
    :ivar pulse_m: the pulses' spacing down a rivulet, metres
    """

    lanes: int
    active_share: float
    width_m: tuple[float, float]
    reach: float
    gain: float
    speed_mps: float
    pulse_m: float

    def __post_init__(self) -> None:
        if not self.lanes >= 1:
            raise ValueError(f"lanes: {self.lanes!r} is under 1")
        for name in ("active_share", "reach"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is not in [0, 1]")
        if not 0.0 < self.width_m[0] <= self.width_m[1]:
            raise ValueError(f"width_m: {self.width_m!r} is not (low, high), positive")
        if not self.gain >= 0.0:
            raise ValueError(f"gain: {self.gain!r} is negative")
        for name in ("speed_mps", "pulse_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is not positive")


@dataclass(frozen=True)
class HeatShimmer:
    """The air shimmering over lava.

    :ivar strength_px: the most a pixel moves, pixels of a 1440-line view
    :ivar max_distance_m: how far the heat is seen, metres (it fades out
        toward it)
    :ivar rise_px: how far above the hot ground the air still shimmers,
        pixels of a 1440-line view
    :ivar speed: the eddies' drift upward, their size a second
    """

    strength_px: float
    max_distance_m: float
    rise_px: float
    speed: float

    def __post_init__(self) -> None:
        for name in ("strength_px", "max_distance_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is not positive")
        for name in ("rise_px", "speed"):
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is negative")


@dataclass(frozen=True)
class LavaLook:
    """A body's lava sea (its lowlands under sea level hold lava).

    :ivar magma: the lava's flowing, glowing surface (its temperatures: a
        dark crust at the cool end, contrast 1; its scales in metres)
    :ivar emission_gain: the magma's light, times its mean (1: as bright on
        average as a white surface in the reference sunlight)
    :ivar crust_albedo: the cooled crust's albedo, linear (seen where the
        magma is cool: its blackbody is dark there)
    :ivar crust_roughness: the crust's roughness, 0-1
    :ivar shore_glow: the lava's red light on the shore's ground, linear,
        at the lava's level (an uplight times the ground's albedo)
    :ivar shore_glow_height_m: the height over which that light falls by e,
        metres
    :ivar river_current_texels: how far a river's crust slides down its path
        in a flow cycle at its fastest, texels of each scale (a feature is 4;
        :func:`terrain.rivers.liquid_flow`, slower where it is gentle, still
        at its source and its mouth); 0: no current
    :ivar heat_shimmer: the air shimmering over it; None = still air (the
        key left out of a world file)
    :ivar seep: lava seeping down the ``lava_river`` volcanoes' flanks; None = none
        (the key left out)
    :ivar spatter: incandescent spatter thrown from their craters; None =
        none (the key left out)
    :ivar glow: its light on the clouds over it and the ground round it
        (:mod:`ocean.lava_light`); None = none (the key left out: only the
        shore's uplight, :attr:`shore_glow`)
    """

    magma: MagmaLook
    emission_gain: float
    crust_albedo: tuple[float, float, float]
    crust_roughness: float
    shore_glow: tuple[float, float, float]
    shore_glow_height_m: float
    river_current_texels: float
    heat_shimmer: HeatShimmer | None = None
    seep: LavaSeep | None = None
    spatter: LavaSpatter | None = None
    glow: LavaGlow | None = None

    def __post_init__(self) -> None:
        if not self.emission_gain >= 0.0:
            raise ValueError(f"emission_gain: {self.emission_gain!r} is negative")
        if not 0.0 <= self.crust_roughness <= 1.0:
            raise ValueError(
                f"crust_roughness: {self.crust_roughness!r} is not in [0, 1]"
            )
        for name in ("crust_albedo", "shore_glow"):
            value = getattr(self, name)
            if len(value) != 3 or min(value) < 0.0:
                raise ValueError(f"{name}: an RGB colour, each >= 0 (got {value})")
        if not self.shore_glow_height_m > 0.0:
            raise ValueError(
                f"shore_glow_height_m: {self.shore_glow_height_m!r} is not positive"
            )
        if not self.river_current_texels >= 0.0:
            raise ValueError(
                f"river_current_texels: {self.river_current_texels!r} is negative"
            )


class LavaSurface:
    """A terrain's lava sea: its look on the terrain's shader, and the
    magma's clock each frame (:meth:`update`).

    :ivar look: the look
    :ivar binding: the magma's clock and read origins on the terrain
    :ivar light: its light on what is round it (:attr:`LavaLook.glow`), for
        the ground (bound here) and the clouds (:meth:`clouds.planet.
        PlanetClouds.set_lava_light`); None without a glow
    """

    def __init__(
        self,
        terrain: Terrain,
        look: LavaLook,
        clock: Callable[[], float],
        exposure: float,
    ) -> None:
        """:param terrain: the planet's terrain (its spec has a sea)
        :param look: the lava's look
        :param clock: the time the magma flows with, seconds
        :param exposure: its body's exposure: with the emission gain, the
            light's factor before the tonemap, which the magma's far, faded
            look is matched on screen for (:class:`MagmaInputs`)
        :raises ValueError: a terrain without a sea
        """
        if not terrain.spec.has_ocean:
            raise ValueError("lava needs a planet with a sea (spec.has_ocean)")
        from panda3d.core import LVecBase3f, LVecBase4f

        self.look = look
        self._terrain = terrain
        self._clock = clock
        root = terrain.root
        self.binding: MagmaBinding = magma_inputs(
            look.magma, terrain.spec.radius_m, look.emission_gain * exposure
        ).bind(root)
        root.set_shader_input(
            "uLava",
            LVecBase4f(
                look.emission_gain,
                look.crust_roughness,
                float(len(look.magma.scales)),
                look.shore_glow_height_m,
            ),
        )
        root.set_shader_input("uLavaCrust", LVecBase3f(*look.crust_albedo))
        root.set_shader_input("uLavaGlow", LVecBase3f(*look.shore_glow))
        root.set_shader_input("uRiverFlow", float(look.river_current_texels))
        self.light: LavaLight | None = LavaLight.of(terrain.spec, look, exposure)
        if self.light is None:
            from world_builder.ocean.lava_light import no_lava_light_texture

            root.set_shader_inputs(
                uLavaLightMap=no_lava_light_texture(),
                uLavaLight=LVecBase4f(0.0, 0.0, 0.0, 0.0),
            )
        else:
            texture, value = self.light.inputs(self.light.glow.ground_gain)
            root.set_shader_inputs(uLavaLightMap=texture, uLavaLight=LVecBase4f(*value))
        shimmer = look.heat_shimmer
        # The heat's reach (0: none written, the view's alpha left at 1)
        root.set_shader_input(
            "uHeatDistance", 0.0 if shimmer is None else shimmer.max_distance_m
        )
        from panda3d.core import PTA_float

        from world_builder.utils import filled

        self._seep_time = filled(PTA_float, 1)
        root.set_shader_input("uSeepTime", self._seep_time)
        self._bind_seep(root, terrain, look.seep)
        self.spatter: SpatterNodes | None = None
        if look.spatter is not None:
            self.spatter = SpatterNodes(terrain, look, exposure)
        terrain.set_liquid(LAVA)
        self.update()

    @staticmethod
    def _bind_seep(root, terrain: Terrain, seep: LavaSeep | None) -> None:
        """The seeping lava's inputs: its look, and the ``lava_river`` volcanoes
        (their centre and base radius; their crater's radius) it runs on."""
        from panda3d.core import LVecBase4f, PTA_LVecBase4f

        from world_builder.terrain.volcanoes import VolcanoKind
        from world_builder.utils import filled

        # The lava_river volcanoes': an erupting one holds no lava (its
        # pyrocumulus rises from its crater)
        volcanoes = [
            v for v in terrain.spec.volcanoes if v.kind is VolcanoKind.LAVA_RIVER
        ]
        volcanoes = volcanoes[:MAX_SEEPING] if seep is not None else []
        where = filled(PTA_LVecBase4f, MAX_SEEPING)
        crater = filled(PTA_LVecBase4f, MAX_SEEPING)
        for i, v in enumerate(volcanoes):
            where[i] = LVecBase4f(*map(float, v.centre), v.base_radius_m)
            crater[i] = LVecBase4f(v.crater_radius_m, float(i), 0.0, 0.0)
        s = seep or LavaSeep(1, 0.0, (1.0, 1.0), 0.0, 0.0, 1.0, 1.0)
        root.set_shader_inputs(
            uSeepCount=len(volcanoes),
            uSeepVolcano=where,
            uSeepCrater=crater,
            uSeep=LVecBase4f(float(s.lanes), s.active_share, s.reach, s.gain),
            uSeepRun=LVecBase4f(*s.width_m, s.speed_mps, s.pulse_m),
        )

    def update(self) -> None:
        """The magma's flow and the spatter at the clock's time (each frame;
        after the terrain's: the spatter is placed against its camera)."""
        time = float(self._clock())
        self.binding.set_time(time)
        # The seep's pulses: wrapped, so float32 keeps its fraction (their
        # phases repeat each 2 pi pulses; a jump once in 10^4 s)
        self._seep_time[0] = math.fmod(time, 1.0e4)
        if self.spatter is not None:
            self.spatter.update(time)

    @property
    def effects(self) -> list:
        """Its nodes over the view (the spatter): each with
        ``root``, ``attach``, ``set_exposure`` and ``set_depth_mode``."""
        return [e for e in (self.spatter,) if e is not None]

    @property
    def time(self) -> float:
        """The clock's time, seconds."""
        return float(self._clock())

    def heat_reach(self, altitude_m: float) -> float:
        """How much of its shimmer a camera *altitude_m* above the sea level
        sees: 1 up to the shimmer's distance, falling to 0 at twice it (the
        pass is off there; none without a shimmer)."""
        shimmer = self.look.heat_shimmer
        if shimmer is None:
            return 0.0
        x = max(altitude_m, 0.0) / shimmer.max_distance_m - 1.0
        if x <= 0.0:
            return 1.0
        return 0.0 if x >= 1.0 else 0.5 + 0.5 * math.cos(math.pi * x)

    def destroy(self) -> None:
        """Give the terrain its water back (the plain shader), take the
        spatter away."""
        for effect in self.effects:
            effect.destroy()
        self.spatter = None
        self._terrain.set_liquid(None)
