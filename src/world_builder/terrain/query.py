"""
Terrain queries for collision, sensors and gameplay (numpy; a single point,
an altimeter's or a game's altitude every frame, in plain floats: the same
chunk and triangle, ~13 µs against ~170).

Positions are float64 metres in the planet frame (centre at the origin, no
rotation). Heights are measured along the radial line through the query
point: ``height_at(p)`` is the surface's height above sea level straight
below (or above) p, ``altitude(p)`` how far p is above that surface.

The physical surface is the chunk grid at :attr:`TerrainQuery.level`, the
finest level the renderer draws: a radial ray is intersected with the very
triangle on screen (same vertices, same diagonal), so collisions match what
is seen exactly. Over the sea that triangle's seabed corners are raised to the
water, as terrain.vert raises them: sea level, plus the swell when
:attr:`TerrainQuery.swell` is set.

Query results are shaped for the game's collision code when it is wired in:
:meth:`TerrainQuery.sphere_contact` returns the (hit point, surface normal)
pair that ``CollisionSystem.sensor_into_obstacle`` and
``ship_into_terrain_pushback`` read from a Panda collision entry.

Chunks come from the store the renderer fills. A missing chunk is generated
on the spot (about 20 ms) when ``generate=True``, else the finest stored
ancestor answers, which is cheaper and fine for distant bots. With no
ancestor stored either, the planet is evaluated directly at the point (no
triangles: the radial direction stands in for the normal).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, MutableMapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from world_builder.terrain.biomes import BIOMES
from world_builder.terrain.chunkgen import (
    QUADS,
    VERTEX_DTYPE,
    VERTS,
    ChunkData,
    generate_chunk,
)
from world_builder.terrain.cubesphere import (
    FACE_FRAMES,
    CubeGrid,
    dirs_to_face,
    face_dirs,
)
from world_builder.terrain.planet import Planet

if TYPE_CHECKING:
    from world_builder.ocean.swell import Swell

#: Face-parameter margin of the sphere_contact sample window: cells near a
#: face's corners are down to 0.71x the nominal spacing.
_WINDOW_MARGIN = 1.5

#: FACE_FRAMES as plain floats (normal, u, v per face), for one point's query
_FRAMES = [
    tuple(tuple(float(c) for c in axis) for axis in frame) for frame in FACE_FRAMES
]
#: A vertex record's size and its position's offset in it (VERTEX_DTYPE)
_STRIDE = VERTEX_DTYPE.itemsize
_POSITION = VERTEX_DTYPE.fields["vertex"][1]
_FLOAT3 = struct.Struct("<3f")


class TerrainQuery:
    """Height, normal and contact queries against one planet's terrain."""

    def __init__(
        self,
        planet: Planet,
        store: MutableMapping[tuple, ChunkData] | None = None,
        version: int = 0,
        include_ocean: bool | None = None,
        level: int = 0,
        store_chunk: Callable[[ChunkData], None] | None = None,
    ):
        """
        :param planet: the planet
        :param store: shared chunk cache (the renderer's); a private one if None
        :param version: spec version stamped on chunks generated here
        :param include_ocean: treat the sea surface (the water as drawn) as
            solid; defaults to whether the planet has an ocean
        :param level: grid level queries read by default; keep it equal to
            the finest level drawn, so the physical ground is the visible one
        :param store_chunk: called with each chunk generated here, to put it
            in *store*; the store's owner passes its own (the renderer keeps
            bookkeeping per chunk). None puts it in *store* directly.
        """
        self.level = level
        self.planet = planet
        self.grid: CubeGrid = planet.grid
        self.radius = planet.spec.radius_m
        self.store = store if store is not None else {}
        self._store_chunk = store_chunk or self._put
        self.version = version
        self.include_ocean = (
            planet.spec.has_ocean if include_ocean is None else include_ocean
        )
        #: The sea's swell (``Terrain.set_swell`` sets it every frame); None
        #: = calm water at sea level
        self.swell: Swell | None = None

    # ── point queries ──────────────────────────────────────────────────────────

    def height_at(
        self, points: ArrayLike, level: int | None = None, generate: bool = True
    ) -> np.ndarray:
        """Surface height above sea level under (or over) each point.

        The sea surface counts if :attr:`include_ocean`.

        :param points: (..., 3) planet-frame positions, metres
        :param level: grid level to query; None = :attr:`level`
        :param generate: generate missing chunks rather than fall back to
            coarser stored ones
        :returns: heights, metres, shaped (...)
        """
        heights, _ = self._surface(points, self._level(level), generate)
        return heights

    def ground_height_at(
        self, points: ArrayLike, level: int | None = None, generate: bool = True
    ) -> np.ndarray:
        """Like :meth:`height_at`, but ignoring the sea surface."""
        dirs, shape = _directions(points)
        h, _ = self._interpolate(dirs, self._level(level), generate)
        return h.reshape(shape)

    def normal_at(
        self, points: ArrayLike, level: int | None = None, generate: bool = True
    ) -> np.ndarray:
        """Outward normal of the surface triangle under each point (the local
        vertical over the sea, if :attr:`include_ocean`).

        :param points: (..., 3) planet-frame positions, metres
        :param level: see :meth:`height_at`
        :param generate: see :meth:`height_at`
        :returns: (..., 3) unit normals, planet frame
        """
        _, normals = self._surface(points, self._level(level), generate)
        return normals

    def altitude(
        self, points: ArrayLike, level: int | None = None, generate: bool = True
    ) -> np.ndarray:
        """:returns: metres from each point down to the surface below it
        (negative inside the ground), shaped (...)"""
        p = np.asarray(points, dtype=np.float64)
        return (
            np.linalg.norm(p, axis=-1)
            - self.radius
            - self.height_at(p, level, generate)
        )

    def surface_point(
        self, points: ArrayLike, level: int | None = None, generate: bool = True
    ) -> np.ndarray:
        """:returns: (..., 3) the surface point on each point's radial line"""
        dirs, shape = _directions(points)
        heights, _ = self._surface(dirs, self._level(level), generate)
        return (dirs * (self.radius + heights.reshape(-1))[:, None]).reshape(*shape, 3)

    def biome_weights_at(self, point: ArrayLike, generate: bool = True) -> np.ndarray:
        """:returns: (6,) biome weights in [0, 1] at the nearest vertex of the
        query grid (a stored ancestor's if the chunk is missing; zeros if
        none is stored and *generate* is off)"""
        dirs, _ = _directions(point)
        chunk = self._chunk(self._key_of(dirs, self.level), generate)
        if chunk is None:
            return np.zeros(len(BIOMES))
        fu, fv = self._in_chunk(chunk, dirs)
        col = int(np.clip(np.rint(fu[0]), 0, QUADS))
        row = int(np.clip(np.rint(fv[0]), 0, QUADS))
        return chunk.weights[row * VERTS + col] / 255.0

    def material_at(self, point: ArrayLike, generate: bool = True) -> str:
        """:returns: "water" over the sea, else the dominant biome's name"""
        if (
            self.include_ocean
            and float(self.ground_height_at(point, generate=generate)) < 0.0
        ):
            return "water"
        return BIOMES[int(np.argmax(self.biome_weights_at(point, generate)))]

    # ── shape queries ──────────────────────────────────────────────────────────

    def sphere_contact(
        self, center: ArrayLike, radius: float, generate: bool = True
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Contact between a sphere and the surface.

        The grid is read at the level whose spacing is about radius / 4 (and
        never finer than :attr:`level`), so a 100 m sensor sphere costs about
        as much as a 2 m one. Works across face seams and corners.

        :param center: (3,) planet-frame position, metres
        :param radius: metres
        :param generate: see :meth:`height_at`
        :returns: (hit_point (3,), normal (3,)) if the sphere touches or
            penetrates the surface, else None. The hit point is the surface
            point nearest the centre; the normal points out of the ground.
        """
        c = np.asarray(center, dtype=np.float64)
        grid = self.grid
        level = int(
            np.clip(
                math.floor(math.log2(max(radius / 4.0, 1e-6) / grid.spacing0)),
                self.level,
                grid.max_level,
            )
        )
        step = 1 << level
        # Grid samples inside the sphere's footprint, plus one ring, laid on
        # the centre's face (extended past its edges if need be); each sample
        # then finds its own face and chunk.
        dirs_c, _ = _directions(c)
        face, a, b = dirs_to_face(dirs_c)
        reach = (radius + grid.spacing(level)) / self.radius
        half = reach * (4.0 / math.pi) * _WINDOW_MARGIN * grid.n0 / 2.0
        ka_c, kb_c = (a[0] + 1.0) * grid.n0 / 2.0, (b[0] + 1.0) * grid.n0 / 2.0
        ka = step * np.arange(
            math.floor((ka_c - half) / step), math.ceil((ka_c + half) / step) + 1
        )
        kb = step * np.arange(
            math.floor((kb_c - half) / step), math.ceil((kb_c + half) / step) + 1
        )
        ga, gb = np.meshgrid(grid.param(ka), grid.param(kb))
        # Past 1.5 the extended face folds away from the sphere: clip.
        dirs = face_dirs(int(face[0]), np.clip(ga, -1.5, 1.5), np.clip(gb, -1.5, 1.5))
        heights, normals = self._surface(dirs, level, generate)
        if np.linalg.norm(c) - radius > self.radius + heights.max():
            return None
        points = dirs * (self.radius + heights)[:, None]
        nearest = int(np.argmin(np.sum((points - c) ** 2, axis=1)))
        # Refine on the plane of the triangle under the centre.
        h_c, n_c = self._surface(dirs_c, level, generate)
        normal = n_c[0]
        on_surface = dirs_c[0] * (self.radius + h_c[0])
        distance = float(normal @ (c - on_surface))
        if distance >= radius:
            # The plane under the centre is clear; a steeper neighbour may not be.
            p = points[nearest]
            if np.linalg.norm(c - p) >= radius:
                return None
            normal = normals[nearest]
            distance = float(normal @ (c - p))
            if distance >= radius:
                return None
        hit = c - normal * distance
        return hit, normal

    def segment_intersect(
        self, p0: ArrayLike, p1: ArrayLike, generate: bool = False
    ) -> tuple[float, np.ndarray, np.ndarray] | None:
        """First crossing of a segment (e.g. a laser) into the surface.

        :param p0: (3,) start, planet frame, metres
        :param p1: (3,) end
        :param generate: see :meth:`height_at`; off by default, since a long
            laser crosses many chunks
        :returns: (t in [0, 1], point (3,), normal (3,)), or None
        """
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        steps = max(2, math.ceil(length / self.grid.spacing(self.level)))
        t = np.linspace(0.0, 1.0, steps + 1)
        pts = a + t[:, None] * (b - a)
        below = np.nonzero(self.altitude(pts, generate=generate) <= 0.0)[0]
        if below.size == 0:
            return None
        k = int(below[0])
        if k == 0:
            return 0.0, a.copy(), self.normal_at(a, generate=generate)
        lo, hi = t[k - 1], t[k]
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if float(self.altitude(a + mid * (b - a), generate=generate)) > 0.0:
                lo = mid
            else:
                hi = mid
        point = self.surface_point(a + hi * (b - a), generate=generate)
        return hi, point, self.normal_at(point, generate=generate)

    # ── internals ──────────────────────────────────────────────────────────────

    def _level(self, level: int | None) -> int:
        return self.level if level is None else level

    def _surface(self, points, level, generate):
        dirs, shape = _directions(points)
        h, n = self._interpolate(dirs, level, generate, sea=self.include_ocean)
        return h.reshape(shape), n.reshape(*shape, 3)

    def _key_of(self, dirs: np.ndarray, level: int):
        face, i, j, _, _ = self.grid.locate(dirs[:1], level)
        return level, int(face[0]), int(i[0]), int(j[0])

    def _interpolate(
        self, dirs: np.ndarray, level: int, generate: bool, sea: bool = False
    ):
        """Height and triangle normal at (N, 3) directions: of the ground, or
        with *sea* of the surface drawn (the water over the sea)."""
        heights = np.zeros(len(dirs))
        normals = np.zeros((len(dirs), 3))
        if len(dirs) == 0:
            return heights, normals
        if len(dirs) == 1:  # the common case (an altimeter): plain floats
            one = self._interpolate_one(dirs[0], level, generate, sea)
            if one is not None:
                heights[0], normals[0] = one
                return heights, normals
        face, i, j, _, _ = self.grid.locate(dirs, level)
        if len(dirs) == 1:
            groups = [((int(face[0]), int(i[0]), int(j[0])), np.zeros(1, np.intp))]
        else:
            # One int64 key per chunk, sorted once and split: for many points
            # (the ocean's seabed) far cheaper than unique rows and a scan of
            # all points per chunk.
            side = self.grid.side(level)
            key = (np.asarray(face, np.int64) * side + i) * side + j
            order = np.argsort(key, kind="stable")
            sorted_key = key[order]
            starts = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])
            groups = [
                (
                    (int(k // (side * side)), int(k // side % side), int(k % side)),
                    sel,
                )
                for k, sel in zip(sorted_key[starts], np.split(order, starts[1:]))
            ]
        for (f, ki, kj), sel in groups:
            chunk = self._chunk((level, f, ki, kj), generate)
            if chunk is None:
                ground = self.planet.sample_dirs(dirs[sel], apply_stamps=True)[0]
                if sea:
                    water = self._water(dirs[sel], -ground, level)
                    ground = np.where(ground < 0.0, water, ground)
                heights[sel] = ground
                normals[sel] = dirs[sel]
                continue
            heights[sel], normals[sel] = self._triangle_intersect(chunk, dirs[sel], sea)
        return heights, normals

    def _interpolate_one(
        self, direction: np.ndarray, level: int, generate: bool, sea: bool
    ) -> tuple[float, tuple[float, float, float]] | None:
        """:meth:`_interpolate` for one unit direction in plain floats (a
        hundred numpy calls on small arrays were most of an altimeter's
        query): the same chunk, the same triangle, the same intersection.

        :returns: (height, normal), or None where no chunk is stored (the
            planet is evaluated then, by the arrays' path)
        """
        x, y, z = (float(c) for c in direction)
        ax, ay, az = abs(x), abs(y), abs(z)
        # dirs_to_face: the largest component's axis (the first on a tie)
        axis = 0 if ax >= ay and ax >= az else (1 if ay >= az else 2)
        face = 2 * axis + ((x, y, z)[axis] < 0.0)
        fn, fu_axis, fv_axis = _FRAMES[face]
        along_n = x * fn[0] + y * fn[1] + z * fn[2]
        along_u = x * fu_axis[0] + y * fu_axis[1] + z * fu_axis[2]
        along_v = x * fv_axis[0] + y * fv_axis[1] + z * fv_axis[2]
        a = min(max(math.atan(along_u / along_n) * (4.0 / math.pi), -1.0), 1.0)
        b = min(max(math.atan(along_v / along_n) * (4.0 / math.pi), -1.0), 1.0)
        half = self.grid.n0 / 2.0
        per_chunk = QUADS << level
        last = self.grid.side(level) - 1
        i = min(max(math.floor((a + 1.0) * half / per_chunk), 0), last)
        j = min(max(math.floor((b + 1.0) * half / per_chunk), 0), last)
        chunk = self._chunk((level, face, i, j), generate)
        if chunk is None:
            return None
        # _in_chunk: on the chunk's own face (an ancestor's is the same)
        chunk_level, chunk_face, ci, cj = chunk.key
        fn, fu_axis, fv_axis = _FRAMES[chunk_face]
        along_n = x * fn[0] + y * fn[1] + z * fn[2]
        along_u = x * fu_axis[0] + y * fu_axis[1] + z * fu_axis[2]
        along_v = x * fv_axis[0] + y * fv_axis[1] + z * fv_axis[2]
        scale = float(1 << chunk_level)
        fu = (math.atan2(along_u, along_n) * (4.0 / math.pi) + 1.0) * half / scale
        fv = (math.atan2(along_v, along_n) * (4.0 / math.pi) + 1.0) * half / scale
        fu -= ci * QUADS
        fv -= cj * QUADS
        col = min(max(math.floor(fu), 0), QUADS - 1)
        row = min(max(math.floor(fv), 0), QUADS - 1)
        base = row * VERTS + col
        cx, cy, cz = (float(c) for c in chunk.centre)
        data = chunk.vertex_bytes
        corners = []
        for index in (base, base + 1, base + VERTS, base + VERTS + 1):
            vx, vy, vz = _FLOAT3.unpack_from(data, index * _STRIDE + _POSITION)
            corners.append([vx + cx, vy + cy, vz + cz])
        if sea:
            wet = []
            for k, (vx, vy, vz) in enumerate(corners):
                r = math.sqrt(vx * vx + vy * vy + vz * vz)
                if r - self.radius < 0.0:
                    wet.append((k, r))
            if wet:
                ups = np.array([[c / r for c in corners[k]] for k, r in wet])
                depths = np.array([self.radius - r for _, r in wet])
                water = self._water(ups, depths, chunk_level)
                for (k, _), up, w in zip(wet, ups, water, strict=True):
                    corners[k] = [float(c) * (self.radius + float(w)) for c in up]
        v00, v01, v10, v11 = corners
        if (fu - col) >= (fv - row):  # triangle (00, 01, 11), else (00, 11, 10)
            e1 = [v01[k] - v00[k] for k in range(3)]
            e2 = [v11[k] - v00[k] for k in range(3)]
        else:
            e1 = [v11[k] - v00[k] for k in range(3)]
            e2 = [v10[k] - v00[k] for k in range(3)]
        n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ]
        length = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        n = [c / length for c in n]
        t = (n[0] * v00[0] + n[1] * v00[1] + n[2] * v00[2]) / (
            n[0] * x + n[1] * y + n[2] * z
        )
        return t - self.radius, (n[0], n[1], n[2])

    def _water(self, dirs: np.ndarray, depths: np.ndarray, level: int) -> np.ndarray:
        """The water's height over unit directions with seabed this deep, as a
        chunk of *level* draws it (its swell band-limited by its spacing)."""
        if self.swell is None:
            return np.zeros(len(dirs))
        max_freq = 0.25 / self.grid.spacing(level)
        return self.swell.heights(dirs * self.radius, depths, max_freq)

    def _chunk(self, key, generate: bool) -> ChunkData | None:
        """The chunk at *key*, generated, or its finest stored ancestor."""
        level, face, i, j = key
        for up in range(self.grid.max_level - level + 1):
            ancestor = (level + up, face, i >> up, j >> up)
            chunk = self.store.get(ancestor)
            if chunk is not None:
                return chunk
            if generate and up == 0:
                chunk = generate_chunk(self.planet.spec, key, self.version)
                self._store_chunk(chunk)
                return chunk
        return None

    def _put(self, chunk: ChunkData) -> None:
        self.store[chunk.key] = chunk

    def _in_chunk(self, chunk: ChunkData, dirs: np.ndarray):
        """:returns: fu, fv, position of *dirs* inside *chunk* in quads, on the
        chunk's own face (extended past its edges if need be)"""
        level, face, i, j = chunk.key
        frame_n, frame_u, frame_v = FACE_FRAMES[face]
        along_n = dirs @ frame_n
        a = np.arctan2(dirs @ frame_u, along_n) * (4.0 / math.pi)
        b = np.arctan2(dirs @ frame_v, along_n) * (4.0 / math.pi)
        scale = float(1 << level)
        fu = (a + 1.0) * (self.grid.n0 / 2.0) / scale - i * QUADS
        fv = (b + 1.0) * (self.grid.n0 / 2.0) / scale - j * QUADS
        return fu, fv

    def _triangle_intersect(
        self, chunk: ChunkData, dirs: np.ndarray, sea: bool = False
    ):
        """Radial rays against the chunk's own triangles (diagonal (i, j)-(i+1, j+1)),
        with *sea* their seabed corners raised to the water (terrain.vert's).

        :returns: heights (N,) and triangle normals (N, 3)
        """
        fu, fv = self._in_chunk(chunk, dirs)
        col = np.clip(np.floor(fu).astype(np.int64), 0, QUADS - 1)
        row = np.clip(np.floor(fv).astype(np.int64), 0, QUADS - 1)
        grid_vertices = chunk.vertices()["vertex"]
        base = row * VERTS + col

        def corner(index):  # only the needed vertices go to float64
            v = grid_vertices[index].astype(np.float64) + chunk.centre
            if not sea:
                return v
            r = np.linalg.norm(v, axis=1)
            ground = r - self.radius
            wet = ground < 0.0
            if np.any(wet):
                up = v[wet] / r[wet, None]
                water = self._water(up, -ground[wet], chunk.key[0])
                v[wet] = up * (self.radius + water)[:, None]
            return v

        v00 = corner(base)
        v01 = corner(base + 1)  # +u
        v10 = corner(base + VERTS)  # +v
        v11 = corner(base + VERTS + 1)
        lower = (fu - col) >= (fv - row)  # triangle (00, 01, 11), else (00, 11, 10)
        e1 = np.where(lower[:, None], v01 - v00, v11 - v00)
        e2 = np.where(lower[:, None], v11 - v00, v10 - v00)
        n = np.cross(e1, e2)  # counter-clockwise from outside: outward
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        t = np.einsum("ij,ij->i", n, v00) / np.einsum("ij,ij->i", n, dirs)
        return t - self.radius, n


def _directions(points) -> tuple[np.ndarray, tuple]:
    """:returns: (N, 3) unit directions of (..., 3) points, and the (...) shape"""
    p = np.asarray(points, dtype=np.float64)
    shape = p.shape[:-1]
    flat = p.reshape(-1, 3)
    return flat / np.linalg.norm(flat, axis=1, keepdims=True), shape
