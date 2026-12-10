"""
Asteroid field collision through Panda's own collision traverser.

:meth:`AsteroidField.enable_collision` gives the field one into-only
``CollisionNode`` holding a native ``CollisionAsteroids`` solid
(``terrain/native/asteroid_collision.cpp``) that answers for the rocks within
``max_distance`` of the camera. Those rocks are the collision's own: per size
class a window of the cells within ``max_distance`` (and the class's largest
radius) of the camera, moved by its difference as the population's windows
are, their rocks from the same scatter (the drawn ones, exactly). A frame
costs the cells entering and leaving, not a pass over every rock held (about
10 ms a frame over a ring's 290,000), and nothing outside the field.

A game's ``CollisionTraverser`` over render then sees the rocks like any
other into-solid: spheres (ships, ordnance, sensors) and segments (lasers)
get ordinary ``CollisionEntry`` objects, one per collider per frame, with
the surface point and the normal of the very triangle of the finest mesh,
each rock turned to the time it was drawn at.

The node hangs beside the field's root, in the field's axes, at a snapped
origin near the camera, so its float32 coordinates stay small at any distance
from the field's centre.

The node's owner tag is an :class:`AsteroidSurface`: ``material_at`` names
what a hit point is made of ("snow" for an icy rock, else "rock") and
``velocity_at`` how fast the surface moves there (rocks turn).
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import (
    BitMask32,
    CollisionNode,
    LPoint3,
    LQuaternionf,
    LVector3,
    NodePath,
)

from world_builder.asteroids.motion import angular_velocity, orientation, rotate
from world_builder.asteroids.population import (
    MOVE_LAG_CELLS,
    MOVES_PER_FRAME,
    _Ball,
    _difference,
    _toward,
    home_cell,
    unchanged,
)
from world_builder.asteroids.scatter import ROCK_DTYPE
from world_builder.asteroids.shape import ice_patches, ice_weight
from world_builder.terrain.native import NativeAsteroids

if TYPE_CHECKING:
    from world_builder.asteroids.field import AsteroidField

#: The node's origin snaps to this grid (metres) around the camera.
ORIGIN_SNAP = 4096.0
#: A hit point is snow past this much of ice (the patches' edges ramp).
ICE_MATERIAL = 0.5
#: New cells the windows take a frame at most, over the classes: a camera put
#: down inside a field fills them over a few frames, not in one.
CELLS_PER_FRAME = 30_000


class AsteroidSurface:
    """The owner of a field's collision node (its python tag), for the
    game's handlers."""

    #: No single material: ask :meth:`material_at` with the hit point.
    material = None

    def __init__(self, collision: AsteroidCollision):
        self._collision = weakref.ref(collision)

    @property
    def field(self) -> AsteroidField | None:
        collision = self._collision()
        return None if collision is None else collision.field

    def material_at(
        self, point: ArrayLike, relative_to: NodePath | None = None
    ) -> str | None:
        """What the rock at a hit point is made of.

        :param point: a point on a rock, in *relative_to*'s frame
        :param relative_to: the frame of *point*; None = render
        :returns: "snow" on the rock's ice patches, "rock" elsewhere, None
            where no rock is
        """
        collision = self._collision()
        return None if collision is None else collision.material_at(point, relative_to)

    def velocity_at(
        self, point: ArrayLike, relative_to: NodePath | None = None
    ) -> np.ndarray:
        """How fast the surface moves at a hit point: the rock's angular
        velocity crossed with the point's offset from its centre.

        :param point: a point on a rock, in *relative_to*'s frame
        :param relative_to: its frame, and the result's; None = render
        :returns: (3,) metres per second (zero where no rock is)
        """
        collision = self._collision()
        if collision is None:
            return np.zeros(3)
        return collision.velocity_at(point, relative_to)


class AsteroidCollision:
    """A field's collision node and the rocks registered with it.

    :ivar node: the CollisionNode's path (into-only)
    :ivar surface: its owner (:class:`AsteroidSurface`)
    :ivar max_distance: rocks farther than this from the camera are not
        solid
    """

    def __init__(
        self,
        field: AsteroidField,
        into_mask: BitMask32,
        name: str,
        owner_tag: str,
        max_distance: float,
        samples: int,
    ):
        self._field = weakref.ref(field)
        classes = field.scatter.classes
        self.native = NativeAsteroids(
            [c.cell for c in classes], [c.hi for c in classes]
        )
        node = CollisionNode(name)
        node.set_from_collide_mask(BitMask32.all_off())
        node.set_into_collide_mask(into_mask)
        self.native.attach(node, samples)
        self.node = field.root.get_parent().attach_new_node(node)
        self.surface = AsteroidSurface(self)
        self.node.set_python_tag(owner_tag, self.surface)
        self.max_distance = float(max_distance)
        # The rocks in the windows, by id (the native solid's keys): their
        # records, cells, whether held and whether solid (held, not drawn
        # as terrain); ids are reused
        self._rocks = np.zeros(0, dtype=ROCK_DTYPE)
        self._cells = np.zeros((0, 3), dtype=np.int64)
        self._held = np.zeros(0, dtype=bool)
        self._solid = np.zeros(0, dtype=bool)
        self._free: list[int] = []
        self._windows: list[_Ball | None] = [None] * len(classes)
        self._excluded: tuple = ()  # the population slots drawn as terrain
        self._exclude: np.ndarray | None = None  # ... as the field gave them
        self._origin = None
        self._time = 0.0

    @property
    def field(self) -> AsteroidField | None:
        return self._field()

    def set_prototypes(self, prototypes) -> None:
        """Register each prototype's finest mesh: the triangles collided."""
        for prototype in prototypes:
            self.set_prototype(prototype)

    def set_prototype(self, prototype) -> None:
        """Register one prototype's finest mesh (a few ms each at ULTRA: the
        field registers one a frame)."""
        mesh = prototype.meshes[-1]
        self.native.set_prototype(prototype.key, mesh.quads, mesh.vertices)

    def update(
        self,
        camera: np.ndarray,
        camera_render: ArrayLike,
        time: float,
        exclude: np.ndarray | None = None,
    ) -> None:
        """Per frame, after the field's: the rocks within reach, the field's
        time, and the node at the camera.

        :param camera: (3,) the camera, field frame
        :param camera_render: the camera in render
        :param time: the time the rocks were drawn at
        :param exclude: per slot, rocks solid otherwise (drawn as terrain)
        """
        field = self._field()
        changed = self._move_windows(field, camera)
        # The slots drawn as terrain listed only when they changed (a pass
        # over every slot a frame)
        same = (
            np.array_equal(exclude, self._exclude)
            if exclude is not None and self._exclude is not None
            else exclude is None and self._exclude is None
        )
        if same:
            promoted = self._excluded
        else:
            self._exclude = None if exclude is None else exclude.copy()
            promoted = (
                () if exclude is None else tuple(np.flatnonzero(exclude).tolist())
            )
        if changed or promoted != self._excluded:
            self._excluded = promoted
            wanted = self._held.copy()
            wanted[self._ids_of(field.population.rocks[list(promoted)])] = False
            gone = np.flatnonzero(self._solid & ~wanted)
            new = np.flatnonzero(wanted & ~self._solid)
            if len(gone):
                self.native.remove(gone)
            if len(new):
                self.native.add(new, _rows(self._rocks[new]))
            self._solid = wanted
        self._time = float(time)
        self.native.set_time(self._time)
        origin = np.round(camera / ORIGIN_SNAP) * ORIGIN_SNAP
        if self._origin is None or np.any(origin != self._origin):
            self._origin = origin
            self.native.set_origin(origin)
        # The node: the field's axes, its origin where `origin` is.
        rotation = field.rotation
        offset = rotation @ (origin - camera)
        quat = field.orientation / np.linalg.norm(field.orientation)
        self.node.set_pos_quat(
            LPoint3(*(np.asarray(camera_render, dtype=np.float64) + offset)),
            LQuaternionf(*quat),
        )

    def _move_windows(self, field: AsteroidField, camera: np.ndarray) -> bool:
        """Each class's window to the cells within reach of the camera:
        the rocks of the cells leaving it dropped, of those entering it
        scattered (at most :data:`CELLS_PER_FRAME` new cells a frame beyond
        a move's own, as the population grows its windows).

        :returns: whether any window changed"""
        scatter = field.scatter
        classes = scatter.classes
        b_lo, b_hi = scatter.spec.shape.bounds()
        changed = False
        left = CELLS_PER_FRAME
        moves = 0
        for cls, c in enumerate(classes):
            old = self._windows[cls]
            # A cell more: a window waiting a frame (below) is a cell behind
            reach = self.max_distance + c.hi + c.cell
            key = home_cell(camera, c.cell)
            if unchanged(old, reach, key):
                continue
            quota = max(1, left // (len(classes) - cls))
            first = np.floor(b_lo / c.cell).astype(np.int64)
            last = np.floor(b_hi / c.cell).astype(np.int64)
            home = np.array(key, dtype=np.int64)
            window = _toward(old, reach, home, c.cell, first, last, quota)
            if window == old:
                continue  # (counting its cells cost 0.8 ms a frame for nothing)
            if old is not None and window.radius == old.radius:
                # Only following the camera: one class a frame, the smallest
                # first, as the population's (their cells nest: a big class
                # crossing a cell moved every smaller one, up to 5 ms)
                lag = int(np.max(np.abs(window.home - old.home)))
                if moves >= MOVES_PER_FRAME and lag < MOVE_LAG_CELLS:
                    continue
                moves += 1
            new = _difference(window, old)  # its length the count
            left -= min(len(new), quota)
            changed = True
            self._windows[cls] = window
            held = np.flatnonzero(self._held & (self._rocks["cls"] == cls))
            if len(held):
                self._drop(held[~window.contains(self._cells[held])])
            if len(new):
                rocks = scatter.rocks_in_cells(cls, new)
                ids = self._allocate(len(rocks))
                self._rocks[ids] = rocks
                self._cells[ids] = np.floor(rocks["centre"] / c.cell).astype(np.int64)
                self._held[ids] = True
        return changed

    def _allocate(self, count: int) -> np.ndarray:
        """:returns: *count* free ids, the arrays grown if need be"""
        if len(self._free) < count:
            old = len(self._held)
            size = max(2 * old, old + count - len(self._free), 1024)
            self._rocks = np.concatenate(
                (self._rocks, np.zeros(size - old, dtype=ROCK_DTYPE))
            )
            self._cells = np.concatenate(
                (self._cells, np.zeros((size - old, 3), dtype=np.int64))
            )
            self._held = np.concatenate((self._held, np.zeros(size - old, bool)))
            self._solid = np.concatenate((self._solid, np.zeros(size - old, bool)))
            self._free.extend(range(size - 1, old - 1, -1))
        ids = (
            np.array(self._free[-count:][::-1], dtype=np.int64)
            if count
            else (np.zeros(0, dtype=np.int64))
        )
        del self._free[len(self._free) - count :]
        return ids

    def _drop(self, ids: np.ndarray) -> None:
        """Forget the rocks *ids* (unregistered if solid)."""
        if len(ids) == 0:
            return
        solid = ids[self._solid[ids]]
        if len(solid):
            self.native.remove(solid)
        self._held[ids] = False
        self._solid[ids] = False
        self._free.extend(ids.tolist())

    def _ids_of(self, rocks: np.ndarray) -> np.ndarray:
        """:returns: the ids of the held rocks that are *rocks* (records of
        the same scatter: matched by class and centre, exactly)"""
        found = []
        held = np.flatnonzero(self._held)
        for rock in np.atleast_1d(rocks):
            same = held[
                (self._rocks["cls"][held] == rock["cls"])
                & np.all(self._rocks["centre"][held] == rock["centre"], axis=1)
            ]
            found.extend(same.tolist())
        return np.array(found, dtype=np.int64)

    @property
    def registered(self) -> np.ndarray:
        """The rocks registered with the solid (records)."""
        return self._rocks[self._solid]

    def holds(self, rock) -> bool:
        """:returns: whether *rock* (a record of the field's scatter, a
        population's) is solid here (within reach, not drawn as terrain)"""
        ids = self._ids_of(rock)
        return bool(len(ids)) and bool(np.any(self._solid[ids]))

    def _field_point(
        self, point: ArrayLike, relative_to: NodePath | None
    ) -> np.ndarray:
        frame = relative_to if relative_to is not None else self.node.get_top()
        local = self.node.get_relative_point(frame, LPoint3(*point))
        return self._origin + np.array(local, dtype=np.float64)

    def _rock_at(self, point: np.ndarray) -> int | None:
        """:returns: the slot of the registered rock nearest *point* that
        could hold it, or None"""
        slots = np.flatnonzero(self._solid)
        if len(slots) == 0:
            return None
        rocks = self._rocks[slots]
        d = np.linalg.norm(rocks["centre"] - point, axis=1) / rocks["radius"]
        best = int(np.argmin(d))
        return int(slots[best]) if d[best] <= 1.05 else None

    def material_at(self, point: ArrayLike, relative_to: NodePath | None) -> str | None:
        if self._origin is None:
            return None
        p = self._field_point(point, relative_to)
        slot = self._rock_at(p)
        if slot is None:
            return None
        field = self._field()
        rock = self._rocks[slot]
        # The point's direction in the rock's body frame, at the frame's time
        q = orientation(
            rock["q0"], rock["axis"], rock["precession"], rock["spin"], self._time
        )
        inverse = q * np.array([1.0, -1.0, -1.0, -1.0])
        body = rotate(inverse, p - rock["centre"])
        patches = ice_patches(
            field.spec.seed, int(rock["proto"]), field.spec.material.patch_scale_radii
        )
        snow = ice_weight(patches.rank(body / np.linalg.norm(body)), rock["ice"])
        return "snow" if float(snow[0]) > ICE_MATERIAL else "rock"

    def velocity_at(self, point: ArrayLike, relative_to: NodePath | None) -> np.ndarray:
        if self._origin is None:
            return np.zeros(3)
        p = self._field_point(point, relative_to)
        slot = self._rock_at(p)
        if slot is None:
            return np.zeros(3)
        rock = self._rocks[slot]
        omega = angular_velocity(
            rock["q0"], rock["axis"], rock["precession"], rock["spin"], self._time
        )
        v = np.cross(omega, p - rock["centre"])
        frame = relative_to if relative_to is not None else self.node.get_top()
        out = frame.get_relative_vector(self.node, LVector3(*v))
        return np.array(out, dtype=np.float64)

    def destroy(self) -> None:
        self.node.remove_node()
        self.native.close()


def _rows(rocks: np.ndarray) -> np.ndarray:
    """:returns: (n, 15) the native solid's rows for rock records"""
    rows = np.empty((len(rocks), NativeAsteroids.ROW))
    rows[:, 0:3] = rocks["centre"]
    rows[:, 3] = rocks["radius"]
    rows[:, 4:8] = rocks["q0"]
    rows[:, 8:11] = rocks["axis"]
    rows[:, 11] = rocks["precession"]
    rows[:, 12] = rocks["spin"]
    rows[:, 13] = rocks["proto"]
    rows[:, 14] = rocks["cls"]
    return rows
