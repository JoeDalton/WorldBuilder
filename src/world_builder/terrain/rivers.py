"""
Rivers: a liquid running downhill from a pinned source (:class:`River`, or a
``lava_river`` volcano's crater, which also holds a lake), of the planet's
own liquid: water, or lava on a planet whose sea is lava. The same feature
for both.

A river is traced once, when the spec is resolved (:func:`trace_rivers`,
stored on the spec as :attr:`PlanetSpec.river_paths`, so the chunk workers
read the same path), over the ground without rivers at a fixed level of
detail: from its source it steps downhill, the lowest of a fan of headings
ahead (it keeps some momentum), and through a pit it keeps its heading and
cuts on, up to a limit. Its surface is the ground's running minimum along
it, so it never rises; it ends in the sea, in a crater's lake, or at its
length.

The ground then takes its channel (:func:`carve`, in ``Planet.evaluate``):
a bed ``depth_m`` under the surface across its width, banks blending back
to the ground. The vertices over the bed carry the surface's height
(:func:`liquid_surface`, the chunks' ``liquid``), and the vertex shader
lifts them to it, as the sea's are lifted to sea level. On a mesh too
coarse for its channel the carve fades out (as noise octaves do) and the
river is painted on the ground instead, at least a vertex spacing wide
either side, so it does not vanish far away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from world_builder.terrain.chart import dirs_from_latlon
from world_builder.terrain.noise import octave_weight, smoothstep

if TYPE_CHECKING:
    from world_builder.terrain.planet import Planet, PlanetSpec

__all__ = [
    "DRY",
    "Lake",
    "Liquids",
    "River",
    "RiverPath",
    "carve",
    "liquid_surface",
    "trace_rivers",
]

#: A vertex's ``liquid`` where no river or lake covers it (far under any
#: ground: the vertex shader never lifts it)
DRY = -1.0e9
#: The headings tried at each step, either side of the current one (a fan
#: of 2 * FAN + 1, FAN_STEP_DEG apart): a river turns no sharper
FAN = 4
FAN_STEP_DEG = 22.5
#: A heading's cost against its drop: metres of rise per radian turned
MOMENTUM_M = 2.0
#: The banks blend back to the ground from 1.2 to BANK_WIDTH half-widths
BANK_WIDTH = 3.0
#: The level of detail the rivers are traced on: the wavelength kept,
#: against the step
TRACE_WAVELENGTH_STEPS = 4.0
#: A lake's surface under its crater's lowest rim, metres
LAKE_FREEBOARD_M = 15.0
#: Where a river is painted on ground its mesh cannot carve (a coarse
#: mesh), its surface this far over the ground, metres
PAINT_M = 0.5
#: A river painted on a coarse mesh is at least this many vertex spacings
#: wide either side (a quarter of the wavelength kept is one)
PAINT_SPACINGS = 1.2
#: A lake's banks carry its level this far out, against its radius
LAKE_BANK = 1.25


@dataclass(frozen=True)
class River:
    """A river pinned at its source.

    :ivar lat_deg: its source's latitude, degrees north
    :ivar lon_deg: its source's longitude, degrees east
    :ivar width_m: its width, metres
    :ivar depth_m: its bed under its surface, metres
    :ivar max_length_m: where it stops if it reaches no sea first, metres
    :ivar step_m: its trace's step, metres (its path's detail)
    :ivar max_cut_m: how far it may cut on through rising ground before it
        stops (a pit it cannot leave), metres
    """

    lat_deg: float
    lon_deg: float
    width_m: float
    depth_m: float
    max_length_m: float
    step_m: float
    max_cut_m: float

    def __post_init__(self) -> None:
        if not -90.0 <= self.lat_deg <= 90.0:
            raise ValueError(f"lat_deg: {self.lat_deg!r} is not in [-90, 90]")
        for name in ("width_m", "depth_m", "max_length_m", "step_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is not positive")
        if not self.max_cut_m >= 0.0:
            raise ValueError(f"max_cut_m: {self.max_cut_m!r} is negative")
        if not self.step_m <= self.max_length_m:
            raise ValueError(f"step_m: {self.step_m} is over max_length_m")


@dataclass(frozen=True)
class Lake:
    """A liquid's disc at a level: a crater's lake.

    :ivar centre: its centre's direction (unit, planet axes)
    :ivar radius_m: its radius, metres
    :ivar surface_m: its surface above sea level, metres
    """

    centre: tuple[float, float, float]
    radius_m: float
    surface_m: float


@dataclass(frozen=True)
class RiverPath:
    """A traced river: points along it (unit directions, planet axes) and
    its surface there, each a step apart.

    :ivar points: ((x, y, z), ...) along it, source first
    :ivar surface_m: its surface's height above sea level at each, metres
        (never rising)
    :ivar width_m: its width, metres
    :ivar depth_m: its bed under its surface, metres
    """

    points: tuple[tuple[float, float, float], ...]
    surface_m: tuple[float, ...]
    width_m: float
    depth_m: float
    _cache: dict = field(default_factory=dict, compare=False, hash=False, repr=False)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """:returns: (K, 3) points and (K,) surfaces as arrays (made once)"""
        if "arrays" not in self._cache:
            self._cache["arrays"] = (
                np.array(self.points, dtype=np.float64),
                np.array(self.surface_m, dtype=np.float64),
            )
        return self._cache["arrays"]

    def tree(self, radius_m: float):
        """:returns: a KD-tree of its points, metres (made once)"""
        if "tree" not in self._cache:
            from scipy.spatial import cKDTree

            self._cache["tree"] = cKDTree(self.arrays()[0] * radius_m)
        return self._cache["tree"]

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_cache"] = {}  # rebuilt where it is used
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


@dataclass(frozen=True)
class Liquids:
    """A spec's traced rivers and its craters' lakes (a derived field).

    :ivar rivers: the traced rivers
    :ivar lakes: the crater lakes
    """

    rivers: tuple[RiverPath, ...] = ()
    lakes: tuple[Lake, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.rivers or self.lakes)


def _tangent_frame(d: np.ndarray, heading: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """:returns: *heading* made tangent and unit at *d*, and the side axis"""
    h = heading - d * (heading @ d)
    norm = np.linalg.norm(h)
    if norm < 1e-12:  # any tangent
        h = np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0))
        norm = np.linalg.norm(h)
    h = h / norm
    return h, np.cross(d, h)


def _step(d: np.ndarray, toward: np.ndarray, angle: float) -> np.ndarray:
    """:returns: the direction *angle* radians from *d* along tangent *toward*"""
    out = math.cos(angle) * d + math.sin(angle) * toward
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def trace(
    planet: Planet,
    source: np.ndarray,
    width_m: float,
    depth_m: float,
    max_length_m: float,
    step_m: float,
    max_cut_m: float,
    heading: np.ndarray | None = None,
    stop_in: tuple[Lake, ...] = (),
) -> RiverPath:
    """Trace a river downhill from *source* (see the module docstring).

    :param planet: the planet without rivers
    :param source: (3,) unit direction
    :param heading: its first heading (tangent at the source); None = the
        steepest way down
    :param stop_in: lakes it ends in on reaching (not the one it starts in)
    :returns: the path, each point a step apart
    """
    radius = planet.spec.radius_m
    wavelength = TRACE_WAVELENGTH_STEPS * step_m
    angle = step_m / radius

    def ground(dirs: np.ndarray) -> np.ndarray:
        return planet.sample_dirs(np.atleast_2d(dirs), min_wavelength=wavelength)[0]

    d = np.asarray(source, dtype=np.float64)
    d = d / np.linalg.norm(d)
    level = float(ground(d)[0])
    points, surface = [d.copy()], [level]
    fan = np.radians(FAN_STEP_DEG) * np.arange(-FAN, FAN + 1)
    if heading is None:
        # All round, the lowest first step
        turns = np.radians(np.arange(0.0, 360.0, FAN_STEP_DEG))
        h, side = _tangent_frame(d, np.array((1.0, 0.0, 0.0)))
        ahead = np.cos(turns)[:, None] * h + np.sin(turns)[:, None] * side
        heights = ground(_step(d, ahead, angle))
        heading = ahead[int(np.argmin(heights))]
    cut = 0.0
    length = 0.0
    lake_centres = [np.array(lake.centre) for lake in stop_in]
    while length < max_length_m:
        h, side = _tangent_frame(d, heading)
        ahead = np.cos(fan)[:, None] * h + np.sin(fan)[:, None] * side
        nexts = _step(d, ahead, angle)
        heights = ground(nexts)
        best = int(np.argmin(heights + MOMENTUM_M * np.abs(fan)))
        if heights[best] > level:  # a pit: straight on, cutting
            best = FAN
            cut += step_m
            if cut > max_cut_m:
                break
        else:
            cut = 0.0
        new = nexts[best]
        heading = new - d  # the step taken, for the next fan
        d = new
        length += step_m
        level = min(level, float(heights[best]))
        points.append(d.copy())
        surface.append(level)
        if planet.spec.has_ocean and level < 0.0:
            surface[-1] = 0.0  # into the sea
            break
        if any(
            math.acos(min(1.0, float(d @ c))) * radius < lake.radius_m
            and level <= lake.surface_m
            for c, lake in zip(lake_centres, stop_in, strict=True)
        ):
            break
    return RiverPath(
        tuple(tuple(map(float, p)) for p in points),
        tuple(surface),
        float(width_m),
        float(depth_m),
    )


def trace_rivers(spec: PlanetSpec) -> Liquids:
    """The spec's rivers traced (its pins, and one from each ``lava_river``
    volcano's crater, which holds a lake), on its ground without them.

    :param spec: the planet, its sea bias set
    """
    from dataclasses import replace

    from world_builder.terrain.planet import Planet
    from world_builder.terrain.volcanoes import VolcanoKind

    rivers = tuple(getattr(spec, "rivers", ()))
    sources = [v for v in spec.volcanoes if v.kind is VolcanoKind.LAVA_RIVER]
    if not rivers and not sources:
        return Liquids()
    planet = Planet(replace(spec, river_paths=Liquids()))
    radius = spec.radius_m
    lakes: list[Lake] = []
    paths: list[RiverPath] = []
    for volcano in sources:
        # The rim's lowest point: where the lake spills, and the river leaves
        centre = volcano.centre
        h, side = _tangent_frame(centre, np.array((0.0, 0.0, 1.0)))
        turns = np.radians(np.arange(0.0, 360.0, 10.0))
        out = np.cos(turns)[:, None] * h + np.sin(turns)[:, None] * side
        rim = _step(centre, out, volcano.crater_radius_m / radius)
        heights = planet.sample_dirs(rim)[0]
        low = int(np.argmin(heights))
        lake = Lake(
            tuple(map(float, centre)),
            volcano.crater_radius_m,
            float(heights[low]) - LAKE_FREEBOARD_M,
        )
        lakes.append(lake)
        width = max(0.25 * volcano.crater_radius_m, 60.0)
        spill = _step(centre, out[low], 1.15 * volcano.crater_radius_m / radius)
        paths.append(
            trace(
                planet,
                spill,
                width,
                0.08 * width,
                8.0 * volcano.base_radius_m,
                max(width, 50.0),
                0.3 * volcano.base_radius_m,
                heading=out[low],
            )
        )
    for river in rivers:
        source = dirs_from_latlon(river.lat_deg, river.lon_deg)[0]
        paths.append(
            trace(
                planet,
                source,
                river.width_m,
                river.depth_m,
                river.max_length_m,
                river.step_m,
                river.max_cut_m,
                stop_in=tuple(lakes),
            )
        )
    return Liquids(tuple(paths), tuple(lakes))


def _nearest(
    path: RiverPath, dirs: np.ndarray, radius_m: float, reach_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points of *dirs* within *reach_m* of the path: their indices, their
    distance to it (metres, to its nearest segment) and its surface there."""
    points, surface = path.arrays()
    tree = path.tree(radius_m)
    p = dirs * radius_m
    distance, k = tree.query(p, distance_upper_bound=reach_m)
    near = np.isfinite(distance)
    if not np.any(near):
        empty = np.zeros(0)
        return np.zeros(0, dtype=np.intp), empty, empty
    idx = np.nonzero(near)[0]
    k = k[near]
    q = p[near]
    best = distance[near]
    level = surface[k]
    # The segments either side of the nearest point: the distance to the
    # nearer one, and the surface interpolated along it
    for other in (k - 1, k + 1):
        ok = (other >= 0) & (other < len(points))
        if not np.any(ok):
            continue
        a = points[k[ok]] * radius_m
        b = points[other[ok]] * radius_m
        ab = b - a
        along = np.einsum("ij,ij->i", q[ok] - a, ab)
        t = np.clip(along / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
        foot = a + t[:, None] * ab
        dist = np.linalg.norm(q[ok] - foot, axis=1)
        closer = dist < best[ok]
        sel = np.nonzero(ok)[0][closer]
        best[sel] = dist[closer]
        start, end = surface[k[ok]][closer], surface[other[ok]][closer]
        level[sel] = start * (1.0 - t[closer]) + end * t[closer]
    return idx, best, level


def _carved(path: RiverPath, min_wavelength: float | None) -> float:
    """The share of a river's channel a mesh carries (1 whole, 0 none): its
    width against the shortest wavelength kept, as a crater's."""
    return octave_weight(
        1.0 / (2.0 * path.width_m),
        None if min_wavelength is None else 2.0 / min_wavelength,
    )


def _painted_half(path: RiverPath, min_wavelength: float | None) -> float:
    """A river's half-width as a mesh shows it: its own, or a few vertex
    spacings on a coarse mesh."""
    half = 0.5 * path.width_m
    if min_wavelength is None:
        return half
    return max(half, PAINT_SPACINGS * 0.25 * min_wavelength)


def carve(
    liquids: Liquids,
    dirs: np.ndarray,
    elevation: np.ndarray,
    radius_m: float,
    min_wavelength: float | None,
) -> np.ndarray:
    """*elevation* with the rivers' channels cut in (lakes are not cut: their
    crater is their bowl).

    :param dirs: (N, 3) unit vectors
    :param elevation: (N,) the ground, metres above sea level
    :param min_wavelength: the shortest wavelength the mesh carries, metres
    :returns: (N,) the new elevation
    """
    out = np.array(elevation, dtype=np.float64, copy=True)
    for path in liquids.rivers:
        weight = _carved(path, min_wavelength)
        if weight <= 0.0:
            continue
        half, depth = 0.5 * path.width_m, path.depth_m
        idx, distance, level = _nearest(path, dirs, radius_m, BANK_WIDTH * half)
        if len(idx) == 0:
            continue
        t = distance / half
        inner = 1.0 - smoothstep(0.8, 1.2, t)
        channel = level - depth * inner
        ground = out[idx]
        cut = np.minimum(ground, channel)
        blend = weight * (1.0 - smoothstep(1.2, BANK_WIDTH, t))
        out[idx] = ground + (cut - ground) * blend
    return out


def liquid_surface(
    liquids: Liquids,
    dirs: np.ndarray,
    elevation: np.ndarray,
    radius_m: float,
    min_wavelength: float | None,
) -> np.ndarray:
    """The level of the liquid at each point near a river or lake, metres
    above sea level: over the ground where it covers it, under the ground on
    its banks (so a mesh finds its shore between a wet vertex and a dry one
    from their heights against the liquid, as the sea's from theirs against
    sea level); :data:`DRY` farther. A river whose channel the mesh cannot
    carve is painted just over the ground, a few vertex spacings wide.

    :param dirs: (N, 3) unit vectors
    :param elevation: (N,) the ground (carved), metres above sea level
    """
    out = np.full(len(dirs), DRY)
    for path in liquids.rivers:
        half = _painted_half(path, min_wavelength)
        idx, distance, level = _nearest(path, dirs, radius_m, BANK_WIDTH * half)
        ground = elevation[idx]
        wet = distance <= half
        # In the strip: the river's surface, or just over the ground; on its
        # banks: its level, kept under the ground (a bank stays dry)
        value = np.where(
            wet,
            np.maximum(level, ground + PAINT_M),
            np.minimum(level, ground - PAINT_M),
        )
        out[idx] = np.maximum(out[idx], value)
    for lake in liquids.lakes:
        centre = np.array(lake.centre)
        cosine = dirs @ centre
        near = cosine > math.cos(LAKE_BANK * lake.radius_m / radius_m)
        inside = near & (cosine > math.cos(lake.radius_m / radius_m))
        inside &= elevation < lake.surface_m
        bank = near & ~inside
        out[inside] = np.maximum(out[inside], lake.surface_m)
        banked = np.minimum(lake.surface_m, elevation[bank] - PAINT_M)
        out[bank] = np.maximum(out[bank], banked)
    return out
