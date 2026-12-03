"""
Plasma bolts: electrical discharges drawn as glowing ribbons, for any effect
that needs one (the clouds' lightning, :mod:`world_builder.clouds.lightning`;
a game's arcs, beams and sparks).

After al-ro's "ray marched lightning with a volumetric cloud" (Shadertoy;
https://al-ro.github.io/projects/cloud/): a bolt is a channel displaced by 1D
Perlin FBM, which descends from its start to its end, flares wider the moment
it connects, then holds and fades; its light is a distance glow
``(radius / distance) ** power`` about the channel, a white core inside the
radius and an electric-blue halo about it. There each pixel marched the
channels' distance field 32 steps to gather the glow; here a channel is a
polyline made once per strike on the CPU (:func:`bolt_branches`), drawn as a
camera-facing ribbon as wide as the glow's reach (``shaders/plasma_bolt.vert``)
whose fragments read the glow at their distance from the axis
(``plasma_bolt.frag``): a bolt costs only the pixels it covers, and nothing
while none is struck.

The parts:

- the shader's maths and their NumPy twins (``shaders/plasma_bolt.glsl``:
  :func:`bolt_hash`, :func:`bolt_noise_1d`, :func:`bolt_fbm`,
  :func:`bolt_glow`, :func:`flash_glow`, :func:`plasma_colour`);
- a bolt's shape (:class:`BoltShape`, :func:`bolt_polyline`,
  :func:`bolt_branches`) and its timeline (:class:`BoltTimeline`);
- its look (:class:`BoltLook`);
- the renderable (:class:`PlasmaBolts`): strike, update per frame, exposure,
  pixel angle, the view's depth test; a world's clouds fade it
  (``World.track_translucent``, ``cloud_cover.glsl``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import (
    BitMask32,
    ColorBlendAttrib,
    DepthTestAttrib,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    LVecBase3f,
    NodePath,
    OmniBoundingVolume,
    PTA_float,
    PTA_LVecBase3f,
    Shader,
    TransparencyAttrib,
)

from world_builder.utils import filled

__all__ = [
    "PLASMA_TINT",
    "BoltBranch",
    "BoltLook",
    "BoltShape",
    "BoltTimeline",
    "PlasmaBolts",
    "bolt_branches",
    "bolt_fbm",
    "bolt_glow",
    "bolt_hash",
    "bolt_noise_1d",
    "bolt_polyline",
    "flash_glow",
    "plasma_colour",
    "ribbon_records",
]

#: The folder of ``plasma_bolt.glsl`` and its ribbon's shaders
SHADER_PATH = Path(__file__).resolve().parent / "shaders"
#: The reference's bolt tint (``PLASMA_TINT``)
PLASMA_TINT = (0.3, 0.6, 1.0)

# ── the shader's maths (plasma_bolt.glsl's twins) ──────────────────────────


def _fract(x: np.ndarray) -> np.ndarray:
    return x - np.floor(x)


def bolt_hash(p: ArrayLike) -> np.ndarray:
    """``boltHash``: numbers in [0, 1), float32 as the GPU's."""
    p = np.asarray(p, dtype=np.float32)
    p3 = _fract(p[..., None] * np.float32(0.1031) * np.ones(3, np.float32))
    p3 = p3 + np.sum(p3 * (p3[..., [1, 2, 0]] + np.float32(19.19)), -1)[..., None]
    return _fract((p3[..., 0] + p3[..., 1]) * p3[..., 2]).astype(np.float32)


def bolt_noise_1d(p: ArrayLike) -> np.ndarray:
    """``boltNoise1D``: 1D Perlin noise, about [-1, 1]."""
    p = np.asarray(p, dtype=np.float32)
    i = np.floor(p)
    f = p - i
    w = f * f * f * (f * (6.0 * f - 15.0) + 10.0)
    even0 = (np.float32(1e4) * bolt_hash(i)).astype(np.int64) & 1
    even1 = (np.float32(1e4) * bolt_hash(i + np.float32(1.0))).astype(np.int64) & 1
    g0 = np.where(even0 == 0, f, -f)
    g1 = np.where(even1 == 0, f - 1.0, 1.0 - f)
    return ((g0 + (g1 - g0) * w) * 2.0).astype(np.float32)


def bolt_fbm(p: ArrayLike, octaves: int, time: float = 0.0) -> np.ndarray:
    """``boltFbm``: *octaves* of :func:`bolt_noise_1d`, each twice the
    frequency and half the weight; the octaves past the third drift with
    *time*."""
    p = np.asarray(p, dtype=np.float32).copy()
    total = np.zeros_like(p)
    frequency, amplitude = 1.0, 1.0
    for i in range(octaves):
        if i > 2:
            p = p + np.float32(0.5 * time)
        total += bolt_noise_1d(p * np.float32(frequency)) * np.float32(amplitude)
        amplitude *= 0.5
        frequency *= 2.0
    return total


def bolt_glow(distance: ArrayLike, radius: float, power: float) -> np.ndarray:
    """``boltGlow``: (radius / distance) ** power."""
    d = np.maximum(np.asarray(distance, dtype=np.float64), 1e-6)
    return (radius / d) ** power


def _smoothstep(e0: float, e1: float, x: ArrayLike) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bolt_glow_within(
    distance: ArrayLike, radius: float, power: float, reach: float
) -> np.ndarray:
    """``boltGlowWithin``: :func:`bolt_glow` held inside a fifth of the
    radius, faded to 0 at *reach* from the axis out (squared: no slope at
    the ribbon's edge)."""
    d = np.asarray(distance, dtype=np.float64)
    glow = bolt_glow(np.maximum(d, 0.2 * radius), radius, power)
    fade = 1.0 - _smoothstep(0.0, reach, d)
    return glow * fade * fade


def flash_glow(
    distance: ArrayLike, size: float, power: float, reach: float
) -> np.ndarray:
    """``flashGlow``: a flash's light in a cloud at *distance* from it."""
    d = np.asarray(distance, dtype=np.float64)
    return bolt_glow(np.maximum(d, 0.5 * size), size, power) * np.exp(
        -d / (reach * size)
    )


def plasma_colour(
    distance: ArrayLike,
    radius: float,
    power: float,
    reach: float,
    tint: ArrayLike = PLASMA_TINT,
) -> np.ndarray:
    """``plasmaColour``: (..., 3) linear colour per unit of brightness."""
    d = np.asarray(distance, dtype=np.float64)
    core = np.exp2(-((d / radius) ** 2))
    glow = bolt_glow_within(d, radius, power, reach)
    return np.asarray(tint, dtype=np.float64) * glow[..., None] + core[..., None]


# ── a bolt's shape ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BoltShape:
    """How a bolt's channel wanders and forks.

    :ivar displacement: how far it strays from the straight line, as a share
        of its length (the FBM's amplitude: its sum reaches about twice this)
    :ivar wiggles: the FBM's base periods along it (the reference: about 1)
    :ivar octaves: the FBM's octaves (the reference: 4; more, finer kinks)
    :ivar segment_m: the channel's points' spacing, metres (at least
        :attr:`min_points`, at most :attr:`max_points` points)
    :ivar min_points: the fewest points on a channel
    :ivar max_points: the most points on a channel
    :ivar branches: the most branches off the trunk
    :ivar depth: how many generations of branches (1: off the trunk only)
    :ivar branch_length: a branch's length as a share of what is left of
        its parent below where it forks, (least, most)
    :ivar branch_spread: how far a branch turns from its parent's way, 0-1
    :ivar branch_width: a branch's width as a share of its parent's
    :ivar branch_brightness: its brightness as a share of its parent's
    """

    displacement: float = 0.06
    wiggles: float = 2.0
    octaves: int = 6
    segment_m: float = 15.0
    min_points: int = 24
    max_points: int = 400
    branches: int = 4
    depth: int = 2
    branch_length: tuple[float, float] = (0.15, 0.45)
    branch_spread: float = 0.6
    branch_width: float = 0.5
    branch_brightness: float = 0.35


@dataclass(frozen=True)
class BoltBranch:
    """One channel of a bolt.

    :ivar points: (N, 3) its points, the bolt's frame, metres
    :ivar arc: (N,) where along the strike each is reached: the trunk's
        length's share from its start (a branch's continue past where it
        forks)
    :ivar width: its width, a share of the trunk's
    :ivar brightness: its brightness, a share of the trunk's
    """

    points: np.ndarray
    arc: np.ndarray
    width: float = 1.0
    brightness: float = 1.0


def _perpendiculars(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """:returns: two unit vectors perpendicular to *axis* and each other"""
    u = axis / np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def bolt_polyline(
    start: ArrayLike, end: ArrayLike, shape: BoltShape, seed: float
) -> np.ndarray:
    """A channel from *start* to *end* (both kept exactly), displaced across
    its line by two FBMs of the distance along it, as the reference displaces
    its cylinders' x and z by ``fbm(offset + scale * y)`` and
    ``fbm(offset' - scale * y)``.

    :param seed: offsets the noise: a different number, a different channel
    :returns: (N, 3) points
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length <= 0.0:
        return np.stack([start, end])
    points = int(
        np.clip(math.ceil(length / shape.segment_m), shape.min_points, shape.max_points)
    )
    t = np.linspace(0.0, 1.0, points)
    e1, e2 = _perpendiculars(axis)
    # Offsets kept small and positive (the reference's fbm returns 0 for a
    # negative input), the two far apart (different shapes).
    s = (seed % 997.0) + 15.2
    x = bolt_fbm(s + shape.wiggles * t, shape.octaves).astype(np.float64)
    y = bolt_fbm(2.0 * s + 31.0 - shape.wiggles * t, shape.octaves).astype(np.float64)
    # Pinned at both ends: the line between the noise's ends taken off.
    x -= x[0] + (x[-1] - x[0]) * t
    y -= y[0] + (y[-1] - y[0]) * t
    across = shape.displacement * length
    return start + t[:, None] * axis + across * (x[:, None] * e1 + y[:, None] * e2)


def bolt_branches(
    start: ArrayLike, end: ArrayLike, shape: BoltShape, seed: int
) -> list[BoltBranch]:
    """A bolt: its trunk from *start* to *end* (:func:`bolt_polyline`) and
    up to :attr:`BoltShape.branches` branches forking from it (and theirs, to
    :attr:`BoltShape.depth`), each turned off its parent's way toward the
    trunk's (a stepped leader's forks head on down), shorter, thinner and
    dimmer.

    :param seed: the bolt's: the same seed, the same bolt
    :returns: the trunk first
    """
    rng = np.random.default_rng(seed)
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    trunk_length = float(np.linalg.norm(end - start))
    down = (end - start) / max(trunk_length, 1e-9)
    trunk = bolt_polyline(start, end, shape, float(seed))
    # Progress runs along the trunk's own path (longer than the line)
    trunk_length = float(np.sum(np.linalg.norm(np.diff(trunk, axis=0), axis=1)))
    out = [BoltBranch(trunk, _arc(trunk, 0.0, trunk_length))]
    parents = [out[0]]
    count = shape.branches
    for _ in range(shape.depth):
        children: list[BoltBranch] = []
        for parent in parents:
            n = int(rng.integers(0, count + 1)) if count > 0 else 0
            for _ in range(n):
                k = int(rng.integers(1, max(len(parent.points) - 2, 2)))
                k = min(k, len(parent.points) - 2)
                fork = parent.points[k]
                way = parent.points[k + 1] - parent.points[k - 1]
                way /= max(np.linalg.norm(way), 1e-9)
                e1, e2 = _perpendiculars(way)
                angle = rng.uniform(0.0, 2.0 * math.pi)
                sideways = math.cos(angle) * e1 + math.sin(angle) * e2
                heading = way + shape.branch_spread * sideways + 0.5 * down
                heading /= np.linalg.norm(heading)
                left = float(
                    np.sum(np.linalg.norm(np.diff(parent.points[k:], axis=0), axis=1))
                )
                length = left * rng.uniform(*shape.branch_length)
                if length < 2.0 * shape.segment_m:
                    continue
                points = bolt_polyline(
                    fork, fork + heading * length, shape, float(rng.uniform(0.0, 997.0))
                )
                child = BoltBranch(
                    points,
                    _arc(points, float(parent.arc[k]), trunk_length),
                    parent.width * shape.branch_width,
                    parent.brightness * shape.branch_brightness,
                )
                children.append(child)
        out.extend(children)
        parents = children
        count = max(count // 2, 0)
    return out


def _arc(points: np.ndarray, start: float, trunk_length: float) -> np.ndarray:
    """:returns: where along the strike each point is reached: *start* plus
    the length along *points* as a share of the trunk's"""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return start + np.concatenate([[0.0], np.cumsum(steps)]) / max(trunk_length, 1e-9)


# ── a bolt's timeline ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class BoltTimeline:
    """A strike in time (the reference's: a descent over half its period,
    a flare of the radius as it connects, then the channel held).

    :ivar descent: the leader's way down, seconds (a stepped leader: tens of
        milliseconds)
    :ivar flare: how long the channel is widened once it connects, seconds
        (the return stroke)
    :ivar flare_width: the channel's radius during the flare, a multiple
    :ivar strokes: the return strokes, the first included: the channel
        re-lit (a flash's flicker)
    :ivar stroke_gap: the time between strokes, seconds
    :ivar decay: how fast each stroke's light falls, seconds (e-folding)
    :ivar leader_brightness: the leader's brightness on its way down, a
        share of the strokes'
    """

    descent: float = 0.06
    flare: float = 0.03
    flare_width: float = 4.0
    strokes: int = 3
    stroke_gap: float = 0.07
    decay: float = 0.05
    leader_brightness: float = 0.25

    @property
    def duration(self) -> float:
        """Until the last stroke has faded (to under 1 %), seconds."""
        return self.descent + (self.strokes - 1) * self.stroke_gap + 4.6 * self.decay

    def at(self, age: float) -> tuple[float, float, float]:
        """The strike *age* seconds in.

        :returns: (progress 0-1 of the trunk reached, the radius's multiple,
            brightness 0-1); brightness 0 before it starts and once over
        """
        if age < 0.0 or age > self.duration:
            return 0.0, 1.0, 0.0
        if age < self.descent:
            return age / self.descent, 1.0, self.leader_brightness
        since = age - self.descent
        stroke = min(int(since / self.stroke_gap), self.strokes - 1)
        into = since - stroke * self.stroke_gap
        brightness = math.exp(-into / self.decay)
        width = self.flare_width if (stroke == 0 and into < self.flare) else 1.0
        return 1.0, width, max(brightness, 0.0)


# ── its look ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BoltLook:
    """How a bolt glows.

    :ivar radius_m: the channel's core radius, metres (drawn at least a
        pixel wide)
    :ivar reach_m: how far the glow reaches about it, metres (the ribbon's
        half-width; at least :attr:`min_pixels` pixels)
    :ivar glow_power: the glow's falloff (the reference's 0.8)
    :ivar intensity: the light at the core, before exposure
    :ivar tint: the glow's colour
    :ivar min_pixels: the ribbon's least half-width, pixels
    """

    radius_m: float = 2.5
    reach_m: float = 180.0
    glow_power: float = 0.8
    intensity: float = 12.0
    tint: tuple[float, float, float] = PLASMA_TINT
    min_pixels: float = 6.0


# ── the ribbons ─────────────────────────────────────────────────────────────

#: A ribbon vertex: the channel's point, its direction, (side, arc), and
#: (width, brightness) (plasma_bolt.vert's inputs)
RIBBON_DTYPE = np.dtype(
    [
        ("vertex", np.float32, 3),
        ("bolt_along", np.float32, 3),
        ("bolt_ribbon", np.float32, 2),
        ("bolt_branch", np.float32, 2),
    ]
)


def _ribbon_format() -> GeomVertexFormat:
    array = GeomVertexArrayFormat()
    array.add_column(InternalName.get_vertex(), 3, Geom.NT_float32, Geom.C_point)
    for name, size in (("bolt_along", 3), ("bolt_ribbon", 2), ("bolt_branch", 2)):
        array.add_column(InternalName.make(name), size, Geom.NT_float32, Geom.C_other)
    if array.get_stride() != RIBBON_DTYPE.itemsize:
        raise RuntimeError(f"stride {array.get_stride()} != {RIBBON_DTYPE.itemsize}")
    return GeomVertexFormat.register_format(GeomVertexFormat(array))


_FORMAT: list[GeomVertexFormat] = []


def ribbon_records(branches: list[BoltBranch]) -> tuple[np.ndarray, np.ndarray]:
    """The ribbons' vertices and triangles for a bolt's *branches*: each
    point twice (sides -1 and 1), two triangles between consecutive points.

    :returns: (vertices of :data:`RIBBON_DTYPE`, (M,) uint32 indices)
    """
    records = []
    indices = []
    base = 0
    for branch in branches:
        p = np.asarray(branch.points, dtype=np.float64)
        n = len(p)
        along = np.gradient(p, axis=0)
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
        r = np.empty(2 * n, dtype=RIBBON_DTYPE)
        r["vertex"] = np.repeat(p, 2, axis=0)
        r["bolt_along"] = np.repeat(along, 2, axis=0)
        r["bolt_ribbon"][:, 0] = np.tile([-1.0, 1.0], n)
        r["bolt_ribbon"][:, 1] = np.repeat(branch.arc, 2)
        r["bolt_branch"][:, 0] = branch.width
        r["bolt_branch"][:, 1] = branch.brightness
        records.append(r)
        k = base + 2 * np.arange(n - 1)[:, None]
        indices.append((k + np.array([0, 1, 2, 2, 1, 3])).ravel())
        base += 2 * n
    if not records:
        return np.empty(0, dtype=RIBBON_DTYPE), np.empty(0, dtype=np.uint32)
    return np.concatenate(records), np.concatenate(indices).astype(np.uint32)


def _ribbon_geom(branches: list[BoltBranch], name: str) -> GeomNode:
    if not _FORMAT:
        _FORMAT.append(_ribbon_format())
    records, indices = ribbon_records(branches)
    data = GeomVertexData(name, _FORMAT[0], Geom.UH_static)
    data.unclean_set_num_rows(len(records))
    memoryview(data.modify_array(0)).cast("B")[:] = records.tobytes()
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


@dataclass
class _Strike:
    node: NodePath
    anchor: np.ndarray  # the bolt's frame's origin, the bolts' frame (float64)
    start_s: float
    timeline: BoltTimeline
    progress: Any = field(default=None)
    radius: Any = field(default=None)
    brightness: Any = field(default=None)


class PlasmaBolts:
    """Plasma bolts drawn over a view: struck (:meth:`strike`), animated
    (:meth:`update`) and removed when over, each a ribbon node under
    :attr:`root`.

    The bolts are placed in a frame of the caller's (a planet's, for its
    lightning; the render frame for an effect in it): :meth:`update` takes
    where that frame's origin is in the render frame this frame, so a
    camera-relative scene keeps its bolts in float64 until the last step.

    :ivar root: their parent (track it with ``World.track_translucent`` for
        the clouds in front to fade them)
    """

    def __init__(
        self,
        parent: NodePath,
        look: BoltLook = BoltLook(),
        max_bolts: int = 8,
        name: str = "plasma_bolts",
    ) -> None:
        from world_builder.clouds.cover import no_cover, use_glsl_dir

        use_glsl_dir()  # cloud_cover.glsl
        self.look = look
        self.max_bolts = int(max_bolts)
        self.root = parent.attach_new_node(name)
        self.root.set_shader(
            Shader.load(
                Shader.SL_GLSL,
                vertex=SHADER_PATH / "plasma_bolt.vert",
                fragment=SHADER_PATH / "plasma_bolt.frag",
            )
        )
        # The brighter of the bolt and the view: a ribbon folding over itself
        # at a bend (its glow wider than its segments are long), or a branch
        # over the trunk, is not counted twice (additive blending drew
        # bright bands across the bolt there).
        self.root.set_attrib(ColorBlendAttrib.make(ColorBlendAttrib.M_max))
        self.root.set_transparency(TransparencyAttrib.M_none)
        self.root.set_depth_write(False)
        self.root.set_two_sided(True)
        self.root.set_light_off()
        self.root.set_bin("fixed", 60)  # after the clouds' bin (cloud_cover.glsl)
        # Not a shadow caster
        from world_builder.depth import CASTER_BIT

        self.root.hide(BitMask32.bit(CASTER_BIT))
        self._exposure = filled(PTA_float, 1)
        self._exposure[0] = 1.0
        self._pixel_angle = filled(PTA_float, 1)
        self._pixel_angle[0] = 0.001
        self._tint = filled(PTA_LVecBase3f, 1)
        self.set_look(look)
        self.root.set_shader_inputs(
            uExposure=self._exposure,
            uPixelAngle=self._pixel_angle,
            uTint=self._tint,
        )
        no_cover(self.root)
        self._strikes: list[_Strike] = []

    def set_look(self, look: BoltLook) -> None:
        """How the bolts glow from now on (struck ones too)."""
        self.look = look
        self._tint[0] = LVecBase3f(*look.tint)
        self.root.set_shader_inputs(
            uReach=float(look.reach_m),
            uGlowPower=float(look.glow_power),
            uIntensity=float(look.intensity),
            uMinPixels=float(look.min_pixels),
        )

    def set_exposure(self, exposure: float) -> None:
        """The view's pre-tonemap exposure."""
        self._exposure[0] = float(exposure)

    def set_pixel_angle(self, radians: float) -> None:
        """The angle one pixel of the view spans (its least width)."""
        self._pixel_angle[0] = float(radians)

    def set_depth_mode(self, mode: int) -> None:
        """The view's depth test (``depth.view_test`` of the camera's
        ``mode``): the scene in front hides a bolt."""
        from world_builder.depth import view_test

        self.root.set_attrib(DepthTestAttrib.make(view_test(mode)))

    @property
    def active(self) -> int:
        """The bolts struck and not yet over."""
        return len(self._strikes)

    def strike(
        self,
        branches: list[BoltBranch],
        time_s: float,
        anchor: ArrayLike = (0.0, 0.0, 0.0),
        timeline: BoltTimeline = BoltTimeline(),
    ) -> bool:
        """Strike a bolt (:func:`bolt_branches`) at *time_s*.

        :param branches: its channels, relative to *anchor*, metres
        :param anchor: where its points are relative to, in the bolts' frame
            (float64; keep the points small)
        :returns: False when :attr:`max_bolts` are already struck (the
            oldest stays: no bolt is cut short)
        """
        if len(self._strikes) >= self.max_bolts or not branches:
            return False
        node = self.root.attach_new_node(_ribbon_geom(branches, "plasma_bolt"))
        node.node().set_bounds(OmniBoundingVolume())
        node.node().set_final(True)
        strike = _Strike(
            node=node,
            anchor=np.asarray(anchor, dtype=np.float64),
            start_s=float(time_s),
            timeline=timeline,
            progress=filled(PTA_float, 1),
            radius=filled(PTA_float, 1),
            brightness=filled(PTA_float, 1),
        )
        node.set_shader_inputs(
            uProgress=strike.progress,
            uRadius=strike.radius,
            uBrightness=strike.brightness,
        )
        self._strikes.append(strike)
        self._animate(strike, float(time_s))
        return True

    def update(self, time_s: float, origin: ArrayLike = (0.0, 0.0, 0.0)) -> None:
        """Per frame: each bolt where its timeline is at *time_s*, placed
        with the bolts' frame's origin at *origin* (render frame); the ones
        over removed.

        :param origin: the bolts' frame's origin in the render frame, float64
        """
        origin = np.asarray(origin, dtype=np.float64)
        kept = []
        for strike in self._strikes:
            if time_s - strike.start_s > strike.timeline.duration:
                strike.node.remove_node()
                continue
            self._animate(strike, time_s)
            strike.node.set_pos(*(origin + strike.anchor))
            kept.append(strike)
        self._strikes = kept

    def _animate(self, strike: _Strike, time_s: float) -> None:
        progress, width, brightness = strike.timeline.at(time_s - strike.start_s)
        # The leader down the trunk (its arc 0-1, the branches' alongside);
        # once it connects, every branch to its tip.
        strike.progress[0] = progress if progress < 1.0 else 1e9
        strike.radius[0] = self.look.radius_m * width
        strike.brightness[0] = brightness

    def clear(self) -> None:
        """Remove every bolt."""
        for strike in self._strikes:
            strike.node.remove_node()
        self._strikes = []

    def destroy(self) -> None:
        """Remove the bolts and their root."""
        self.clear()
        self.root.remove_node()
