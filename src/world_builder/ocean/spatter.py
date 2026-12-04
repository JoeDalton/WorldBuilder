"""
Incandescent spatter thrown from an active volcano's crater lake: lava bombs
on ballistic arcs, flung up in bursts (Strombolian), glowing bright orange at
launch and cooling to a dull red as they fly (:class:`LavaSpatter`, a lava
look's optional ``spatter``).

One node per active volcano (``lava_river`` and ``erupting``), each a quad
per bomb whose vertex shader (``shaders/spatter.vert``) places it where its
arc is at the clock's time: no state on the CPU or the GPU, a pure function
of the time (:func:`bomb_position` is its twin). A bomb is a streak along
its motion (a short exposure's blur), at least a pixel or so wide, its light
spread over that width when it is smaller. Its light is the magma's
blackbody at its heat, through the exposure and the tonemap, over the view
by the brighter of the two (as lightning's bolts: no double counting where
they cross); the scene in front hides it, the clouds in front fade it
(``World.track_translucent``).

The nodes sit in the render frame, each at its vent (:meth:`Terrain.to_render`,
float64 against the camera), its bombs in metres about it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from world_builder.ocean.lava import LavaLook
    from world_builder.terrain.terrain import Terrain

__all__ = [
    "BOMB_DTYPE",
    "SPATTER_RIVER_SHARE",
    "LavaSpatter",
    "SpatterNodes",
    "bomb_position",
    "bomb_records",
]

SHADER_PATH = Path(__file__).parent / "shaders"

#: A ``lava_river`` volcano throws this share of an erupting one's bombs (it
#: bubbles, it does not blast)
SPATTER_RIVER_SHARE = 0.3
#: The streak's exposure: a bomb is drawn along the path it covered in the
#: last this many seconds
STREAK_S = 0.15
#: A bomb's heat (the blackbody table's) at launch and once cooled: the
#: lava's hottest, then a dull red still seen against the sky (the table is
#: physical, its cool end black: 0.6 is 1/60 of the launch's light)
HEAT_LAUNCH = 1.0
HEAT_COOLED = 0.72

#: A bomb's four corners: the vertex's xy the corner (-1 or 1 along its
#: streak, -1 or 1 across); ``bomb`` its launch (azimuth, angle from the
#: vertical, both radians; speed m/s, size m); ``bomb_time`` its launch's
#: phase in the cycle (s), its vent's offset east and north of the crater's
#: centre (m), a spare
BOMB_DTYPE = np.dtype(
    [
        ("vertex", np.float32, 3),
        ("bomb", np.float32, 4),
        ("bomb_time", np.float32, 4),
    ]
)


@dataclass(frozen=True)
class LavaSpatter:
    """Lava bombs thrown from an active volcano's crater lake.

    :ivar bombs: an erupting volcano's bombs in a cycle (a ``lava_river``
        one's :data:`SPATTER_RIVER_SHARE` of them)
    :ivar launch_speed_mps: (slowest, fastest) a bomb's launch, metres a
        second
    :ivar spread_deg: the widest a bomb leaves the vertical, degrees
    :ivar gravity_mps2: what pulls them down, metres a second squared (the
        look's own: the planet's would do, a smaller world's makes slow,
        floating arcs)
    :ivar size_m: (smallest, largest) a bomb's size, metres
    :ivar bursts: the bursts a cycle throws them in
    :ivar cycle_s: the cycle, seconds (every bomb flies once in it)
    :ivar vent_share: how far from the crater's centre a bomb leaves, at
        most, a share of the lake's radius
    :ivar cooling_s: how long a bomb takes to cool from bright orange to
        dull red, seconds
    :ivar gain: their light, times the lava's (:attr:`LavaLook.emission_gain`)
    :ivar max_distance_m: they are drawn within this distance of their vent,
        metres
    """

    bombs: int
    launch_speed_mps: tuple[float, float]
    spread_deg: float
    gravity_mps2: float
    size_m: tuple[float, float]
    bursts: int
    cycle_s: float
    vent_share: float
    cooling_s: float
    gain: float
    max_distance_m: float

    def __post_init__(self) -> None:
        if not self.bombs >= 1:
            raise ValueError(f"bombs: {self.bombs!r} is under 1")
        if not self.bursts >= 1:
            raise ValueError(f"bursts: {self.bursts!r} is under 1")
        for name in ("launch_speed_mps", "size_m"):
            lo, hi = getattr(self, name)
            if not 0.0 < lo <= hi:
                raise ValueError(f"{name}: {(lo, hi)!r} is not (low, high), positive")
        if not 0.0 <= self.spread_deg < 90.0:
            raise ValueError(f"spread_deg: {self.spread_deg!r} is not in [0, 90)")
        if not 0.0 <= self.vent_share <= 1.0:
            raise ValueError(f"vent_share: {self.vent_share!r} is not in [0, 1]")
        for name in ("gravity_mps2", "cycle_s", "cooling_s", "max_distance_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is not positive")
        if not self.gain >= 0.0:
            raise ValueError(f"gain: {self.gain!r} is negative")
        flight = 2.0 * self.launch_speed_mps[1] / self.gravity_mps2
        if flight > self.cycle_s:
            raise ValueError(
                f"cycle_s: {self.cycle_s} is under the longest flight, {flight:.1f} s "
                "(2 x the fastest launch / gravity)"
            )


def bomb_records(look: LavaSpatter, count: int, vent_m: float, seed: int) -> np.ndarray:
    """*count* bombs' quads (:data:`BOMB_DTYPE`, four vertices each), drawn
    from *seed*: launched toward a random azimuth, up to the spread from the
    vertical, at a random speed and size, from a vent within *vent_m* of the
    crater's centre, in one of the look's bursts (a second's jitter about
    it)."""
    rng = np.random.default_rng(seed)
    azimuth = rng.uniform(0.0, 2.0 * math.pi, count)
    # Uniform over the cone's cap: more bombs near its edge than its axis
    cos_max = math.cos(math.radians(look.spread_deg))
    tilt = np.arccos(rng.uniform(cos_max, 1.0, count))
    speed = rng.uniform(*look.launch_speed_mps, count)
    size = look.size_m[0] * (look.size_m[1] / look.size_m[0]) ** rng.random(count)
    burst = rng.integers(0, look.bursts, count)
    phase = (burst + 0.5) * look.cycle_s / look.bursts + rng.normal(0.0, 0.4, count)
    phase = np.mod(phase, look.cycle_s)
    r = vent_m * np.sqrt(rng.random(count))
    turn = rng.uniform(0.0, 2.0 * math.pi, count)
    out = np.zeros(4 * count, dtype=BOMB_DTYPE)
    corners = np.array([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
    out["vertex"][:, :2] = np.tile(corners, (count, 1))
    out["bomb"] = np.repeat(np.stack([azimuth, tilt, speed, size], axis=1), 4, axis=0)
    out["bomb_time"][:, :3] = np.repeat(
        np.stack([phase, r * np.cos(turn), r * np.sin(turn)], axis=1), 4, axis=0
    )
    return out


def bomb_position(
    bomb: np.ndarray, bomb_time: np.ndarray, time: float, look: LavaSpatter
) -> tuple[np.ndarray, np.ndarray]:
    """``spatter.vert``'s twin: where bombs are at *time* (s), metres east,
    north and up from the crater's centre at the lake's level, and whether
    each is in flight (launched and not yet back down to the lake's level).

    :param bomb: (N, 4) their ``bomb`` (azimuth, tilt, speed, size)
    :param bomb_time: (N, 4) their ``bomb_time`` (phase, east, north, -)
    :returns: (N, 3) positions, (N,) in flight
    """
    azimuth, tilt, speed = bomb[:, 0], bomb[:, 1], bomb[:, 2]
    t = np.mod(time - bomb_time[:, 0], look.cycle_s)
    v = speed[:, None] * np.stack(
        [np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)],
        axis=1,
    )
    p = v * t[:, None]
    p[:, 0] += bomb_time[:, 1]
    p[:, 1] += bomb_time[:, 2]
    p[:, 2] -= 0.5 * look.gravity_mps2 * t**2
    flight = 2.0 * v[:, 2] / look.gravity_mps2
    return p, t < flight


def _bomb_format():
    from panda3d.core import Geom, GeomVertexArrayFormat, GeomVertexFormat, InternalName

    array = GeomVertexArrayFormat()
    array.add_column(InternalName.get_vertex(), 3, Geom.NT_float32, Geom.C_point)
    for name in ("bomb", "bomb_time"):
        array.add_column(InternalName.make(name), 4, Geom.NT_float32, Geom.C_other)
    if array.get_stride() != BOMB_DTYPE.itemsize:
        raise RuntimeError(f"stride {array.get_stride()} != {BOMB_DTYPE.itemsize}")
    return GeomVertexFormat.register_format(GeomVertexFormat(array))


def _bomb_geom(records: np.ndarray, name: str):
    from panda3d.core import Geom, GeomNode, GeomTriangles, GeomVertexData

    data = GeomVertexData(name, _bomb_format(), Geom.UH_static)
    data.unclean_set_num_rows(len(records))
    memoryview(data.modify_array(0)).cast("B")[:] = records.tobytes()
    quads = len(records) // 4
    base = 4 * np.arange(quads, dtype=np.uint32)[:, None]
    indices = (base + np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)).ravel()
    triangles = GeomTriangles(Geom.UH_static)
    triangles.set_index_type(Geom.NT_uint32)
    array = triangles.modify_vertices()
    array.unclean_set_num_rows(indices.size)
    memoryview(array).cast("B")[:] = indices.tobytes()
    geom = Geom(data)
    geom.add_primitive(triangles)
    node = GeomNode(name)
    node.add_geom(geom)
    return node


class SpatterNodes:
    """A planet's spatter: a node per active volcano under :attr:`root`
    (in the render frame), placed at its vent each frame (:meth:`update`).

    :ivar root: their parent (track it with ``World.track_translucent`` for
        the clouds in front to fade them)
    """

    def __init__(self, terrain: Terrain, look: LavaLook, exposure: float) -> None:
        """:param terrain: the planet's terrain (its spec's volcanoes and
            lakes; it places them against its camera)
        :param look: the lava's look, its ``spatter`` set
        :param exposure: its body's exposure
        """
        from panda3d.core import (
            BitMask32,
            ColorBlendAttrib,
            LVecBase4f,
            NodePath,
            OmniBoundingVolume,
            PTA_float,
            PTA_LVecBase3f,
            Shader,
            TransparencyAttrib,
        )

        from world_builder.clouds.cover import no_cover, use_glsl_dir
        from world_builder.depth import CASTER_BIT
        from world_builder.magma import LUMINANCE, magma_inputs, make_blackbody_texture
        from world_builder.terrain.volcanoes import VolcanoKind
        from world_builder.utils import filled

        spatter = look.spatter
        if spatter is None:
            raise ValueError("the lava look has no spatter")
        use_glsl_dir()  # cloud_cover.glsl
        self.look = spatter
        self._terrain = terrain
        self.root = NodePath("lava_spatter")
        self.root.set_shader(
            Shader.load(
                Shader.SL_GLSL,
                vertex=SHADER_PATH / "spatter.vert",
                fragment=SHADER_PATH / "spatter.frag",
            )
        )
        self.root.set_attrib(ColorBlendAttrib.make(ColorBlendAttrib.M_max))
        self.root.set_transparency(TransparencyAttrib.M_none)
        self.root.set_depth_write(False)
        self.root.set_two_sided(True)
        self.root.set_light_off()
        self.root.set_bin("fixed", 60)  # after the clouds, as the bolts
        self.root.hide(BitMask32.bit(CASTER_BIT))
        # The magma's light at a heat: its blackbody over the near field's
        # mean (as the lava's sharp end: 1 on average), times the gains
        inputs = magma_inputs(look.magma, terrain.spec.radius_m)
        near = float(inputs.mean_table[inputs.count - 1, 0] @ LUMINANCE)
        magma = look.magma
        self._exposure = filled(PTA_float, 1)
        self._exposure[0] = float(exposure)
        self._pixel_angle = filled(PTA_float, 1)
        self._pixel_angle[0] = 0.001
        self._time = filled(PTA_float, 1)
        self.root.set_shader_inputs(
            uBlackbody=make_blackbody_texture(*magma.temperature_k, magma.contrast),
            uSpatterLight=float(look.emission_gain * spatter.gain / max(near, 1e-30)),
            uSpatter=LVecBase4f(
                spatter.gravity_mps2, spatter.cycle_s, spatter.cooling_s, STREAK_S
            ),
            uSpatterHeat=LVecBase4f(HEAT_LAUNCH, HEAT_COOLED, 0.0, 0.0),
            uSpatterTime=self._time,
            uExposure=self._exposure,
            uPixelAngle=self._pixel_angle,
            uMinPixels=1.2,
        )
        no_cover(self.root)

        paths = terrain.spec.river_paths
        lakes = list(paths.lakes) if paths is not None else []
        radius = terrain.spec.radius_m
        self._vents: list[tuple[NodePath, np.ndarray, np.ndarray, object]] = []
        for index, volcano in enumerate(terrain.spec.volcanoes):
            if volcano.kind is VolcanoKind.DORMANT:
                continue
            share = 1.0 if volcano.kind is VolcanoKind.ERUPTING else SPATTER_RIVER_SHARE
            count = max(int(round(spatter.bombs * share)), 1)
            centre = volcano.centre
            lake = next(
                (k for k in lakes if np.allclose(k.centre, centre, atol=1e-9)), None
            )
            level = lake.surface_m if lake is not None else 0.0
            vent_m = spatter.vent_share * (
                lake.radius_m if lake is not None else volcano.crater_radius_m
            )
            records = bomb_records(spatter, count, vent_m, seed=1009 * index + 7)
            node = self.root.attach_new_node(_bomb_geom(records, f"spatter_{index}"))
            node.node().set_bounds(OmniBoundingVolume())
            node.node().set_final(True)
            origin = filled(PTA_LVecBase3f, 1)
            basis = filled(PTA_LVecBase3f, 3)
            node.set_shader_inputs(uOrigin=origin, uBasis=basis)
            vent = centre * (radius + level)
            east = np.cross((0.0, 0.0, 1.0), centre)
            if np.linalg.norm(east) < 1e-9:  # a pole
                east = np.array([1.0, 0.0, 0.0])
            east /= np.linalg.norm(east)
            frame = np.stack([east, np.cross(centre, east), centre])
            self._vents.append((node, vent, frame, (origin, basis)))

    def attach(self, parent) -> None:
        """Hang the nodes under *parent* (the render)."""
        self.root.reparent_to(parent)

    def set_exposure(self, exposure: float) -> None:
        """The view's pre-tonemap exposure."""
        self._exposure[0] = float(exposure)

    def set_pixel_angle(self, radians: float) -> None:
        """The angle one pixel of the view spans (its least width)."""
        self._pixel_angle[0] = float(radians)

    def set_depth_mode(self, mode: int) -> None:
        """The view's depth test (``depth.view_test`` of the camera's
        ``mode``): the scene in front hides a bomb."""
        from panda3d.core import DepthTestAttrib

        from world_builder.depth import view_test

        self.root.set_attrib(DepthTestAttrib.make(view_test(mode)))

    def update(self, time: float) -> None:
        """Per frame, after the terrain's update: each vent where it is
        against the camera (the far ones hidden), the bombs at *time*."""
        from panda3d.core import LVecBase3f

        # Wrapped on whole cycles: the bombs' phases unchanged, float32's
        # fraction kept
        self._time[0] = math.fmod(time, 100.0 * self.look.cycle_s)
        to_render = self._terrain.to_render
        camera = self._terrain.camera_planet
        for node, vent, frame, (origin, basis) in self._vents:
            if float(np.linalg.norm(vent - camera)) > self.look.max_distance_m:
                node.hide()
                continue
            node.show()
            at = to_render(vent)
            origin[0] = LVecBase3f(*at)
            for k in range(3):
                basis[k] = LVecBase3f(*(to_render(vent + frame[k]) - at))

    def destroy(self) -> None:
        self.root.remove_node()
        self._vents = []
