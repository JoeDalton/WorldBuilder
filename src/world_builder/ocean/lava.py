"""
A planet's lava sea: its lowlands hold lava instead of water. The terrain
draws it (``terrain_lava.frag``: the seabed lifted to sea level, flat, its
crust lit like rock and the magma's blackbody light added,
:mod:`world_builder.magma`); :class:`LavaSurface` gives the terrain its look
and runs the magma's clock. No waves, foam or reflection: none of
:class:`~world_builder.ocean.Sea`'s near look.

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

if TYPE_CHECKING:
    from world_builder.terrain.terrain import Terrain

__all__ = ["LAVA", "HeatShimmer", "LavaLook", "LavaSurface"]

#: The terrain's liquid name for lava (:meth:`Terrain.set_liquid`)
LAVA = "lava"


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
    :ivar heat_shimmer: the air shimmering over it; None = still air (the
        key left out of a world file)
    """

    magma: MagmaLook
    emission_gain: float
    crust_albedo: tuple[float, float, float]
    crust_roughness: float
    shore_glow: tuple[float, float, float]
    shore_glow_height_m: float
    heat_shimmer: HeatShimmer | None = None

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


class LavaSurface:
    """A terrain's lava sea: its look on the terrain's shader, and the
    magma's clock each frame (:meth:`update`).

    :ivar look: the look
    :ivar binding: the magma's clock and read origins on the terrain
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
        shimmer = look.heat_shimmer
        # The heat's reach (0: none written, the view's alpha left at 1)
        root.set_shader_input(
            "uHeatDistance", 0.0 if shimmer is None else shimmer.max_distance_m
        )
        terrain.set_liquid(LAVA)
        self.update()

    def update(self) -> None:
        """The magma's flow at the clock's time (each frame)."""
        self.binding.set_time(float(self._clock()))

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
        """Give the terrain its water back (the plain shader)."""
        self._terrain.set_liquid(None)
