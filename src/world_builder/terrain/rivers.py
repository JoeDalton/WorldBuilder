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
    "liquid_flow",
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
#: A crater lake's surface under its crater's edge, a share of the crater's
#: depth: the lava sits well down in its bowl, an inner wall of rock above it
LAKE_DROP = 0.45
#: A lava river leaves its crater by a vent in the flank: the nearest point,
#: every way round, whose ground is this far under the lake (the lava
#: seeping out through the cone), searched out to SEEP_REACH crater radii
#: (else that far down the rim's lowest side)
SEEP_DROP_M = 10.0
SEEP_REACH = 3.0
#: A river's flow (:func:`liquid_flow`): full where its surface falls this
#: steeply (rise over run), slower on gentler ground down to FLOW_MIN; it
#: fades in from its source and out to its mouth over FLOW_TAPER widths, so
#: it meets its lake, its crater and the still sea without a seam
FLOW_FULL_SLOPE = 0.08
FLOW_MIN = 0.35
FLOW_TAPER = 4.0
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


def crater_lake(planet: Planet, index: int) -> Lake:
    """The lake in volcano *index*'s crater (of *planet*'s spec): well down
    its bowl (:data:`LAKE_DROP`), over its crater's radius.

    :param planet: the planet, on its ground without rivers
    """
    volcano = planet.spec.volcanoes[index]
    floor = planet.volcano_base(index) + volcano.floor_height_m
    surface = floor + (1.0 - LAKE_DROP) * volcano.crater_depth_m
    return Lake(tuple(map(float, volcano.centre)), volcano.crater_radius_m, surface)


def find_lake(spec: PlanetSpec, index: int) -> Lake:
    """The lake in volcano *index*'s crater: the traced one
    (:attr:`PlanetSpec.river_paths`), else :func:`crater_lake`."""
    from dataclasses import replace

    from world_builder.terrain.planet import Planet

    centre = spec.volcanoes[index].centre
    paths = spec.river_paths
    for lake in paths.lakes if paths is not None else ():
        if np.allclose(lake.centre, centre, atol=1e-9):
            return lake
    return crater_lake(Planet(replace(spec, river_paths=Liquids())), index)


def trace_rivers(spec: PlanetSpec) -> Liquids:
    """The spec's rivers traced (its pins, and one from each ``lava_river``
    volcano's flank, fed by its crater's lake), on its ground without them;
    a lake in each ``lava_river`` and ``erupting`` volcano's crater, well
    down its bowl (:data:`LAKE_DROP`).

    :param spec: the planet, its sea bias set
    """
    from dataclasses import replace

    from world_builder.terrain.planet import Planet
    from world_builder.terrain.volcanoes import VolcanoKind

    rivers = tuple(getattr(spec, "rivers", ()))
    active = (VolcanoKind.LAVA_RIVER, VolcanoKind.ERUPTING)
    sources = [v for v in spec.volcanoes if v.kind in active]
    if not rivers and not sources:
        return Liquids()
    planet = Planet(replace(spec, river_paths=Liquids()))
    radius = spec.radius_m
    lakes: list[Lake] = []
    paths: list[RiverPath] = []
    for volcano in sources:
        # The lake, well down the crater's bowl; for a river, the rim's
        # lowest side: the river leaves by the flank below it
        centre = volcano.centre
        h, side = _tangent_frame(centre, np.array((0.0, 0.0, 1.0)))
        turns = np.radians(np.arange(0.0, 360.0, 10.0))
        out = np.cos(turns)[:, None] * h + np.sin(turns)[:, None] * side
        rim = _step(centre, out, volcano.crater_radius_m / radius)
        heights = planet.sample_dirs(rim)[0]
        low = int(np.argmin(heights))
        lake = crater_lake(planet, spec.volcanoes.index(volcano))
        surface = lake.surface_m
        lakes.append(lake)
        if volcano.kind is not VolcanoKind.LAVA_RIVER:
            continue
        width = max(0.25 * volcano.crater_radius_m, 60.0)
        step = max(width, 50.0)
        # The vent: the nearest point of the flank under the lake, every way
        # round (its rough ground may dip under it anywhere), the rim's
        # lowest side if none; on the ground the river is traced on
        steps = 40
        reach = np.linspace(1.05, SEEP_REACH, steps) * volcano.crater_radius_m / radius
        down = (
            np.cos(reach)[None, :, None] * centre
            + np.sin(reach)[None, :, None] * out[:, None, :]
        )
        flank = planet.sample_dirs(
            down.reshape(-1, 3), min_wavelength=TRACE_WAVELENGTH_STEPS * step
        )[0].reshape(len(out), steps)
        under = flank < surface - SEEP_DROP_M
        first = np.where(under.any(axis=1), under.argmax(axis=1), steps)
        if first.min() < steps:
            low = int(np.argmin(first + 1e-6 * flank[:, -1]))
            spill = down[low, first[low]]
        else:
            spill = down[low, -1]
        paths.append(
            trace(
                planet,
                spill,
                width,
                0.08 * width,
                8.0 * volcano.base_radius_m,
                step,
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
    path: RiverPath,
    dirs: np.ndarray,
    radius_m: float,
    reach_m: float,
    points_too: bool = False,
) -> tuple[np.ndarray, ...]:
    """The points of *dirs* within *reach_m* of the path: their indices, their
    distance to it (metres, to its nearest segment) and its surface there;
    with *points_too*, the path's point nearest each too."""
    points, surface = path.arrays()
    tree = path.tree(radius_m)
    p = dirs * radius_m
    distance, k = tree.query(p, distance_upper_bound=reach_m)
    near = np.isfinite(distance)
    if not np.any(near):
        empty = np.zeros(0)
        none = np.zeros(0, dtype=np.intp)
        return (none, empty, empty, none) if points_too else (none, empty, empty)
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
    return (idx, best, level, k) if points_too else (idx, best, level)


def liquid_flow(
    liquids: Liquids,
    dirs: np.ndarray,
    elevation: np.ndarray,
    radius_m: float,
    min_wavelength: float | None,
) -> np.ndarray:
    """Which way and how fast a river's liquid runs at each point where
    :func:`liquid_surface` gives it a level: down its path, tangent to the
    ground, 1 at its fastest (:data:`FLOW_FULL_SLOPE`), faded in from its
    source and out to its mouth (:data:`FLOW_TAPER`); 0 on a lake, the sea
    and dry ground. Where rivers meet, the one whose level is taken.

    :param dirs: (N, 3) unit vectors
    :param elevation: (N,) the ground (carved), metres above sea level
    :returns: (N, 3) planet axes
    """
    out = np.zeros((len(dirs), 3))
    taken = np.full(len(dirs), DRY)
    for path in liquids.rivers:
        half = _painted_half(path, min_wavelength)
        idx, distance, level, k = _nearest(
            path, dirs, radius_m, BANK_WIDTH * half, points_too=True
        )
        if not len(idx):
            continue
        ground = elevation[idx]
        value = np.where(
            distance <= half,
            np.maximum(level, ground + PAINT_M),
            np.minimum(level, ground - PAINT_M),
        )
        mine = value > taken[idx]
        idx, k = idx[mine], k[mine]
        taken[idx] = value[mine]
        points, surface = path.arrays()
        last = len(points) - 1
        before, after = np.maximum(k - 1, 0), np.minimum(k + 1, last)
        along = points[after] - points[before]
        d = dirs[idx]
        along -= d * np.einsum("ij,ij->i", along, d)[:, None]
        length = np.linalg.norm(along, axis=1)
        run = np.maximum(length * radius_m, 1e-9)
        slope = (surface[before] - surface[after]) / run
        speed = np.clip(slope / FLOW_FULL_SLOPE, FLOW_MIN, 1.0)
        # Each point a step apart: the distance from the source and the mouth
        step = run / np.maximum(after - before, 1)
        taper = FLOW_TAPER * path.width_m
        fade = smoothstep(0.0, taper, k * step) * smoothstep(
            0.0, taper, (last - k) * step
        )
        unit = along / np.maximum(length, 1e-12)[:, None]
        out[idx] = unit * (speed * fade)[:, None]
    for lake in liquids.lakes:  # a lake's level taken: still
        still = (dirs @ np.array(lake.centre)) > math.cos(
            LAKE_BANK * lake.radius_m / radius_m
        )
        out[still & (lake.surface_m >= taken)] = 0.0
    return out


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
