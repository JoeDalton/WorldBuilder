"""
The rocks around a camera: which are in range, kept in slots, and which are
drawn this frame at which level of detail. Pure numpy (the Panda side is
:mod:`world_builder.asteroids.field`).

- **Ranges.** A rock of radius r is drawn while its diameter covers at least
  ``min_pixels`` on screen: out to ``2 r * pixels_per_radian / min_pixels``.
  Each size class keeps the cells within its largest rock's range: a ball of
  cells around the camera (its **window**: every cell within the range of
  some point of the camera's cell), clipped to the field. Small rocks are
  kept near, big ones far.
- **Windows move by their difference.** A window is its centre cell and its
  radius: each row of cells (along x) is one interval, worked out from them.
  When the camera crosses a cell, only the cells entering the window are
  scattered, and the rocks of the cells leaving it are freed (found in the
  class's cell index: its slots sorted by cell key). A window grows
  toward its range by as many new cells a frame (over all classes) as
  :data:`GROW_MS` milliseconds scatter, at the cost per cell measured so
  far (at most :data:`CELLS_PER_FRAME`; a class whose least step is more
  waits while another grows, and goes first the next frame), so a first
  frame in a ring 20,000 km wide, or a budget's step, is spread over frames.
  A window lowered (the held budget) shrinks the same way, its cells freed
  within the frame's, before any window grows; its least step either way is
  a shell :data:`MIN_STEP_CELLS` of a cell thick. Windows that only follow the
  camera move :data:`MOVES_PER_FRAME` a frame, the smallest classes first (the
  cells nest: a big class crossing a cell would move every smaller one on
  that frame), a window :data:`MOVE_LAG_CELLS` cells behind at once.
  :attr:`Population.settled` tells when every window has reached its range.
- **Slots.** Each rock of those cells holds a slot (a row of the instance
  table) until its cell leaves the window. Slots are reused; the table only
  grows.
- **Visible pass.** Per frame, over the rocks in slots: big enough on
  screen, inside some camera's view (the main one, a rear-view mirror), and
  at the coarsest level of detail whose error stays under
  ``lod_error_px`` pixels (with 15 % hysteresis against flicker). The result
  is the slots grouped by (prototype, level): one draw each.
"""

from __future__ import annotations

import ctypes
import functools
import math
import time
from dataclasses import dataclass

import numpy as np

from world_builder.asteroids.motion import orientation
from world_builder.asteroids.scatter import ROCK_DTYPE, Scatter
from world_builder.noise.native import native_library

#: A window this near its range counts as settled (its last cells come in
#: over the next frames, the haze standing in for their rocks meanwhile).
SETTLED = 0.9
#: New cells scattered per frame to grow the windows, shared by the classes,
#: at most (about 7 ms of native scatter on a Ryzen 5600X)...
CELLS_PER_FRAME = 30_000
#: ... and as many as this many milliseconds scatter, at the cost per cell
#: measured (:attr:`Population.ms_per_cell`): 30,000 took 45-55 ms a frame
#: with four cores busy loading a world (over 150 ms at ULTRA's ranges)
GROW_MS = 4.0
#: The fewest new cells a growing frame takes (the windows still fill)
MIN_CELLS_PER_FRAME = 500
#: The least step a window grows or shrinks by, in its cells' widths: a
#: shell this thin (a whole cell's width was thousands of cells for a wide
#: window: 2,000-10,000 at ULTRA's ranges, 15-65 ms a frame on a 6700K)
MIN_STEP_CELLS = 0.125
#: Windows that only follow the camera (no growth, no jump) moved a frame,
#: the smallest classes first: the cells nest (each class's twice the last),
#: so a big class crossing a cell moved every smaller one on that frame too,
#: their new cells' scatter and freeing added up (5-11 ms flying a ring). A
#: window waiting is a cell behind at most at its range's edge, where rocks
#: are a few pixels wide and fade into the haze.
MOVES_PER_FRAME = 1
#: A window this many of its cells behind the camera moves whatever the
#: frame's moves.
MOVE_LAG_CELLS = 2
#: Rocks fade out over the last this share of the field's ``far``, into its
#: haze (asteroid.vert, haze.frag).
FAR_FADE = 0.2
#: A coarser level needs its error this much under the limit to be taken.
LOD_HYSTERESIS = 1.15
#: What the visible pass reads of each slot (``WbSlot`` in visible.c): the
#: rock's centre, radius, class and prototype, 40 bytes against its record's
#: 128 (the pass reads every slot every frame).
SLOT_DTYPE = np.dtype(
    [("centre", "<f8", 3), ("radius", "<f8"), ("cls", "<i4"), ("proto", "<i4")]
)
#: The table's floats per slot: 4 RGBA texels.
SLOT_FLOATS = 16
#: The cell index's blocks, cells a side (visible.c's BLOCK_CELLS): a
#: block's cells have consecutive keys (:func:`_cell_keys`)
KEY_BLOCK = 8
_BLOCK_BITS = 3


@dataclass
class Visible:
    """One frame's visible pass.

    :ivar slots: the drawn slots, grouped by bucket (prototype * levels +
        level), in bucket order
    :ivar counts: (prototypes * levels,) slots per bucket
    :ivar in_range: rocks within their drawing distance (any direction)
    :ivar near: the slots held (drawn or not) of big rocks near the camera:
        radius at least the pass's ``near_radius``, closer than
        ``near_factor`` radii (those that may be drawn as terrain)
    """

    slots: np.ndarray
    counts: np.ndarray
    in_range: int
    near: np.ndarray


class Population:
    """The rocks of a field around a camera, in slots.

    :ivar scatter: the field's rocks
    :ivar capacity: slots allocated (the instance table's rows)
    """

    def __init__(self, scatter: Scatter, capacity: int = 1024):
        self.scatter = scatter
        self.capacity = 0
        self.live = np.zeros(0, dtype=bool)
        self.rocks = np.zeros(0, dtype=ROCK_DTYPE)
        #: per slot, what the visible pass reads (:data:`SLOT_DTYPE`)
        self.compact = np.zeros(0, dtype=SLOT_DTYPE)
        #: per slot, its size class (contiguous: scanned when a window moves)
        self.slot_cls = np.zeros(0, dtype=np.int8)
        self.cells = np.zeros((0, 3), dtype=np.int64)
        self.lod = np.zeros(0, dtype=np.int8)
        self._free: list[int] = []
        self._grow(capacity)
        classes = len(scatter.classes)
        #: per class: the cells held; None = none yet
        self._windows: list[_Ball | None] = [None] * classes
        #: per class: its live slots sorted by their cell's key (_cell_keys),
        #: and the keys: a leaving cell's rocks found by a binary search,
        #: not a pass over the class's slots (1.1-1.3 ms a class that moved,
        #: added up over the classes moving on one frame)
        self._keys = [np.zeros(0, dtype=np.int64) for _ in range(classes)]
        self._keyed = [np.zeros(0, dtype=np.int64) for _ in range(classes)]
        self._boxes: tuple[np.ndarray, np.ndarray] | None = None
        #: whether every window has reached its range
        self.settled = False
        #: whether every window has reached its whole range (settled is
        #: 90 % of it: a quarter of the rocks still to come)
        self.grown = False
        #: whether some window is still wider than its range (shrunk over
        #: frames, within the frame's cells: its rocks still held)
        self.shrinking = False
        #: the class whose step waited first last frame: it steps this frame
        #: whatever the others took (or the smaller classes, changing every
        #: frame, kept a big one waiting for good)
        self._waiting: int | None = None
        #: milliseconds a new cell costs (scatter, slots, index), measured
        #: on the frames that grow the windows (first guess: 7 ms / 30,000)
        self.ms_per_cell = 7.0 / CELLS_PER_FRAME

    # ── slots ─────────────────────────────────────────────────────────────

    def _grow(self, capacity: int) -> None:
        old = self.capacity
        self.live = np.concatenate((self.live, np.zeros(capacity - old, dtype=bool)))
        self.rocks = np.concatenate(
            (self.rocks, np.zeros(capacity - old, dtype=ROCK_DTYPE))
        )
        self.compact = np.concatenate(
            (self.compact, np.zeros(capacity - old, dtype=SLOT_DTYPE))
        )
        self.slot_cls = np.concatenate(
            (self.slot_cls, np.zeros(capacity - old, dtype=np.int8))
        )
        self.cells = np.concatenate(
            (self.cells, np.zeros((capacity - old, 3), dtype=np.int64))
        )
        self.lod = np.concatenate(
            (self.lod, np.full(capacity - old, -1, dtype=np.int8))
        )
        self._free.extend(range(capacity - 1, old - 1, -1))
        self.capacity = capacity

    def _allocate(self, count: int) -> np.ndarray:
        if count > len(self._free):
            self._grow(max(2 * self.capacity, self.capacity + count))
        slots = (
            np.array(self._free[-count:][::-1], dtype=np.int64)
            if count
            else np.zeros(0, np.int64)
        )
        del self._free[len(self._free) - count :]
        return slots

    @property
    def count(self) -> int:
        """Slots in use."""
        return int(np.count_nonzero(self.live))

    # ── ranges ────────────────────────────────────────────────────────────

    def ranges(
        self, pixels_per_radian: float, min_pixels: float, far: float
    ) -> np.ndarray:
        """:returns: (classes,) how far each class's cells are kept: its
        largest rock's drawing distance (and its own size), at most *far*"""
        hi = np.array([c.hi for c in self.scatter.classes])
        reach = 2.0 * hi * pixels_per_radian / max(min_pixels, 1e-6)
        return np.minimum(reach, far) + hi

    def update(
        self,
        camera: np.ndarray,
        ranges: np.ndarray,
        cells_per_frame: int | None = None,
        moves_per_frame: int = MOVES_PER_FRAME,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Move each class's window toward the cells within its range of the
        camera.

        :param camera: (3,) the camera, field frame
        :param ranges: (classes,) from :meth:`ranges`; 0 releases a class
            (all its rocks freed, no window: the haze stands in)
        :param cells_per_frame: new cells to grow the windows, at most,
            shared by the classes (moving with the camera is always done);
            None: :data:`GROW_MS` worth, at :attr:`ms_per_cell`
        :param moves_per_frame: windows that only follow the camera moved,
            at most, the smallest classes first (the others wait, at most
            :data:`MOVE_LAG_CELLS` cells behind)
        :returns: the slots filled and the slots freed
        """
        camera = np.asarray(camera, dtype=np.float64)
        b_lo, b_hi = self.scatter.spec.shape.bounds()
        added, removed = [], []
        settled = grown = True
        shrinking = False
        waiting = None
        start = time.perf_counter()
        if cells_per_frame is None:
            cells_per_frame = int(
                np.clip(
                    GROW_MS / self.ms_per_cell, MIN_CELLS_PER_FRAME, CELLS_PER_FRAME
                )
            )
        scattered = 0
        left = cells_per_frame  # what a class leaves goes to the next
        moves = 0  # windows that followed the camera this frame
        classes = len(self.scatter.classes)
        for cls, c in enumerate(self.scatter.classes):
            old = self._windows[cls]
            target = float(ranges[cls])
            key = home_cell(camera, c.cell)
            if unchanged(old, target, key):
                continue  # settled and grown, not shrinking: as it is
            quota = max(1, left // (classes - cls))
            first = np.floor(b_lo / c.cell).astype(np.int64)
            last = np.floor(b_hi / c.cell).astype(np.int64)
            home = np.array(key, dtype=np.int64)
            jumped = (
                old is not None
                and float(np.max(np.abs(home - old.home))) * c.cell
                > old.radius + target + c.cell
            )
            if target <= 0.0 or jumped:
                # Released (a range of 0: the field's fast flight), or the
                # camera jumped so far no cell of the window stays: every
                # rock of the class freed from its index at once, no window
                # (its cells listed as leaving were up to millions; ~30 ms a
                # class freed cell by cell)
                if old is not None:
                    free = self._row_order(cls, self._keyed[cls])
                    if len(free):
                        self.live[free] = False
                        self.lod[free] = -1
                        self._free.extend(free.tolist())
                        removed.append(free)
                    self._keys[cls] = np.zeros(0, dtype=np.int64)
                    self._keyed[cls] = np.zeros(0, dtype=np.int64)
                    self._windows[cls] = None
                if target <= 0.0:
                    continue
                old = None
            window = _toward(old, target, home, c.cell, first, last, quota)
            settled &= window.radius >= SETTLED * target
            grown &= window.radius >= target
            shrinking |= window.radius > target
            if window == old:
                continue  # (its cells counted first cost 1 ms every frame)
            if old is not None and window.radius == old.radius:
                # Only following the camera: one class a frame, unless behind
                lag = int(np.max(np.abs(window.home - old.home)))
                if moves >= moves_per_frame and lag < MOVE_LAG_CELLS:
                    continue
                moves += 1
            new = _difference(window, old)  # its length the count
            # Only a window that lost cells frees rocks: the cells leaving,
            # those of the old window not in the new
            grew = (
                old is not None
                and np.array_equal(old.home, window.home)
                and window.radius >= old.radius
            )
            gone = _difference(old, window) if old is not None and not grew else None
            # Cells handled: scattered in, or freed (a range lowered by the
            # held budget shrank a window at once: a shell of thousands of
            # cells freed, 55-65 ms a frame at ULTRA)
            cost = len(new) + (0 if gone is None else len(gone))
            resized = old is None or window.radius != old.radius
            if self.shrinking and (old is None or window.radius > old.radius):
                # Some window shrinks: its rocks freed first, before any
                # grows (the rocks of both held at once outgrew the slots:
                # every array copied, 100-150 ms a frame at ULTRA)
                settled = grown = False
                continue
            if resized and scattered and cost > max(left, 0) and cls != self._waiting:
                # Its least step is more than the frame has left, and a class
                # changed already: next frame. (Every class's step on one
                # frame took 15-30 ms.)
                if old is None or window.radius > old.radius:
                    settled = grown = False
                else:
                    shrinking = True
                if waiting is None:
                    waiting = cls
                continue
            # Its whole step, not the quota alone: a step over the quota
            # left room for the next classes' (3,500 cells and 16 ms a
            # frame against a quota of 800)
            left -= cost
            scattered += cost
            self._windows[cls] = window
            if gone is not None:
                free = self._take(cls, _cell_keys(gone, first, last))
                if len(free):
                    self.live[free] = False
                    self.lod[free] = -1
                    self._free.extend(free.tolist())
                    removed.append(free)
            if len(new):
                rocks = self.scatter.rocks_in_cells(cls, new)
                slots = self._allocate(len(rocks))
                self.rocks[slots] = rocks
                for name in ("centre", "radius", "cls", "proto"):
                    self.compact[name][slots] = rocks[name]
                self.slot_cls[slots] = cls
                cells = np.floor(rocks["centre"] / c.cell).astype(np.int64)
                self.cells[slots] = cells
                self.live[slots] = True
                self.lod[slots] = -1
                self._put(cls, _cell_keys(cells, first, last), slots)
                added.append(slots)
        self.settled = settled
        self.grown = grown
        self.shrinking = shrinking
        self._waiting = waiting
        if scattered >= MIN_CELLS_PER_FRAME:
            # Slower: at once; faster: by degrees (one quick frame is luck)
            sample = (time.perf_counter() - start) * 1e3 / scattered
            if sample > self.ms_per_cell:
                self.ms_per_cell = sample
            else:
                self.ms_per_cell += 0.25 * (sample - self.ms_per_cell)
        empty = np.zeros(0, dtype=np.int64)
        return (
            np.concatenate(added) if added else empty,
            np.concatenate(removed) if removed else empty,
        )

    # ── the GPU's table ───────────────────────────────────────────────────

    def cell_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:returns: each class's cell index for the native visible pass: the
        addresses of its keys and of its slots (uintp, (classes,)), and
        their lengths"""
        keys = np.array([k.ctypes.data for k in self._keys], dtype=np.uintp)
        keyed = np.array([k.ctypes.data for k in self._keyed], dtype=np.uintp)
        lengths = np.array([len(k) for k in self._keys], dtype=np.int64)
        return keys, keyed, lengths

    def class_boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """:returns: per class, its first cell and its blocks' count along x,
        y, z ((classes, 6) int64: what its cell keys count in), and its
        cells' edge, least and greatest radius ((classes, 3))"""
        if self._boxes is None:
            b_lo, b_hi = self.scatter.spec.shape.bounds()
            boxes, sizes = [], []
            self._firsts, self._lasts = [], []
            for c in self.scatter.classes:
                first = np.floor(b_lo / c.cell).astype(np.int64)
                last = np.floor(b_hi / c.cell).astype(np.int64)
                self._firsts.append(first)
                self._lasts.append(last)
                boxes.append(np.concatenate((first, _blocks(first, last))))
                sizes.append((c.cell, c.lo, c.hi))
            self._boxes = (
                np.ascontiguousarray(boxes, dtype=np.int64),
                np.ascontiguousarray(sizes, dtype=np.float64),
            )
        return self._boxes

    def _put(self, cls: int, keys: np.ndarray, slots: np.ndarray) -> None:
        """Index *slots* of class *cls* under their cells' *keys*."""
        if len(keys) == 0:
            return
        order = np.argsort(keys, kind="stable")
        keys, slots = keys[order], slots[order]
        at = np.searchsorted(self._keys[cls], keys)
        self._keys[cls] = np.insert(self._keys[cls], at, keys)
        self._keyed[cls] = np.insert(self._keyed[cls], at, slots)

    def _take(self, cls: int, keys: np.ndarray) -> np.ndarray:
        """:returns: the slots of class *cls* in the cells of *keys*,
        dropped from the index"""
        index = self._keys[cls]
        if len(keys) == 0 or len(index) == 0:
            return np.zeros(0, dtype=np.int64)
        keys = np.sort(keys)
        lo = np.searchsorted(index, keys, side="left")
        hi = np.searchsorted(index, keys, side="right")
        length = hi - lo
        keep = length > 0
        lo, length = lo[keep], length[keep]
        if len(lo) == 0:
            return np.zeros(0, dtype=np.int64)
        start = np.repeat(np.cumsum(length) - length, length)
        at = np.repeat(lo, length) + (np.arange(int(length.sum())) - start)
        slots = self._keyed[cls][at]
        self._keys[cls] = np.delete(index, at)
        self._keyed[cls] = np.delete(self._keyed[cls], at)
        return self._row_order(cls, slots)

    def _row_order(self, cls: int, slots: np.ndarray) -> np.ndarray:
        """:returns: *slots* of class *cls* (a cell's together, in the order
        they were put) ordered by their cells row-major, as the index once
        kept them: they are freed in that order, so a new rock takes the
        slot it took then"""
        if len(slots) < 2:
            return slots
        first, last = self._class_first_last(cls)
        order = np.argsort(_row_keys(self.cells[slots], first, last), kind="stable")
        return slots[order]

    def _class_first_last(self, cls: int) -> tuple[np.ndarray, np.ndarray]:
        """:returns: the first and the last cell of class *cls* in the field"""
        self.class_boxes()
        return self._firsts[cls], self._lasts[cls]

    def table_rows(self, slots: np.ndarray, epoch: float) -> np.ndarray:
        """The instance table's rows for *slots*: per slot, 4 RGBA texels
        (``asteroid.vert``):

        - the centre relative to its cell's corner, the radius;
        - the orientation at *epoch*;
        - the precession (axis times rate), the spin;
        - the cell's indices, then class, prototype and ice packed in one
          float (class << 18 | prototype << 6 | ice in 64ths).

        :returns: (n, 16) float32
        """
        rocks = self.rocks[slots]
        cell = np.array([c.cell for c in self.scatter.classes])[rocks["cls"]]
        own = np.floor(rocks["centre"] / cell[:, None])
        local = rocks["centre"] - own * cell[:, None]
        q = orientation(
            rocks["q0"], rocks["axis"], rocks["precession"], rocks["spin"], epoch
        )
        ice = np.rint(np.clip(rocks["ice"], 0.0, 1.0) * 63.0).astype(np.int64)
        packed = (
            (rocks["cls"].astype(np.int64) << 18)
            | (rocks["proto"].astype(np.int64) << 6)
            | ice
        )
        rows = np.empty((len(slots), SLOT_FLOATS), dtype=np.float32)
        rows[:, 0:3] = local
        rows[:, 3] = rocks["radius"]
        rows[:, 4:8] = q
        rows[:, 8:11] = rocks["axis"] * rocks["precession"][:, None]
        rows[:, 11] = rocks["spin"]
        rows[:, 12:15] = own
        rows[:, 15] = packed
        return rows

    # ── the visible pass ──────────────────────────────────────────────────

    def limits(self, far: float = math.inf) -> np.ndarray:
        """:returns: (classes,) how far each class's rocks are all held (its
        window's radius, while it grows), at most *far*: none farther is
        drawn, and they fade out over the last :data:`FAR_FADE` of it"""
        return np.array(
            [min(0.0 if w is None else w.radius, far) for w in self._windows]
        )

    def visible(
        self,
        camera: np.ndarray,
        planes: np.ndarray,
        pixels_per_radian: float,
        min_pixels: float,
        lod_error_px: float,
        errors: np.ndarray,
        ready: np.ndarray | None = None,
        far: float = math.inf,
        native: bool | None = None,
        near_radius: float = math.inf,
        near_factor: float = 0.0,
        hidden: np.ndarray | None = None,
        count_range: bool = True,
    ) -> Visible:
        """The rocks drawn this frame (``native/visible.c``, or numpy).

        :param camera: (3,) the camera, field frame
        :param planes: (cameras, 4, 3) each view's side planes' inward unit
            normals, field frame, through the camera
        :param pixels_per_radian: the main view's
        :param min_pixels: the smallest diameter drawn
        :param lod_error_px: the error allowed for a coarser level
        :param errors: (prototypes, levels) each level's error to the finest,
            in units of the radius, coarse to fine (the finest 0)
        :param ready: (n,) slots whose table rows are on the GPU; None = all
        :param far: no rock farther is drawn (see :meth:`limits`)
        :param native: True / False to force the native or the numpy pass;
            None = native when the library is built
        :param near_radius: list the rocks held at least this big ...
        :param near_factor: ... closer than this many radii
            (:attr:`Visible.near`)
        :param hidden: (n,) slots not drawn (drawn as terrain); None = none
        :param count_range: count the rocks in range (:attr:`Visible.in_range`,
            None otherwise: the native pass then passes over the cells out of
            every view without testing their rocks)
        """
        limits = self.limits(far)
        lib = _native_visible() if native is not False else None
        if native and lib is None:
            raise RuntimeError("the native visible pass is not built")
        if lib is not None:
            return lib(
                self,
                ready,
                hidden,
                camera,
                planes,
                (pixels_per_radian, min_pixels, lod_error_px),
                errors,
                limits,
                (near_radius, near_factor),
                count_range,
            )
        usable = self.live if ready is None else self.live & ready[: self.capacity]
        if hidden is not None:
            usable = usable & ~hidden[: self.capacity]
        prototypes, levels = errors.shape
        held = np.flatnonzero(self.live)
        centre = self.compact["centre"][held]
        x, y, z = (centre[:, i] - camera[i] for i in range(3))
        dist = np.sqrt(x * x + y * y + z * z)  # visible.c's order
        radius = self.compact["radius"][held]
        near = held[(radius >= near_radius) & (dist < near_factor * radius)]
        on = usable[held]
        slots, x, y, z, dist, radius = (a[on] for a in (held, x, y, z, dist, radius))
        scale = (
            radius * pixels_per_radian / np.maximum(dist, 1e-6)
        )  # px per unit radius
        cls = self.compact["cls"][slots]
        big = (2.0 * scale >= min_pixels) & (dist <= limits[cls])
        in_range = int(np.count_nonzero(big))
        # inside some view: no side plane has the whole rock behind it
        inside = np.zeros(len(slots), dtype=bool)
        for view in planes:
            ahead = np.ones(len(slots), dtype=bool)
            for n in view:
                ahead &= x * n[0] + y * n[1] + z * n[2] >= -radius
            inside |= ahead
        keep = big & inside
        slots, scale = slots[keep], scale[keep]
        proto = self.compact["proto"][slots]
        pixels = errors[proto] * scale[:, None]  # (n, levels)
        fits = pixels <= lod_error_px
        previous = self.lod[slots].astype(np.int64)
        coarser = np.arange(levels)[None, :] < previous[:, None]
        fits &= ~coarser | (pixels * LOD_HYSTERESIS <= lod_error_px)
        fits[:, -1] = True
        lod = np.argmax(fits, axis=1)
        self.lod[slots] = lod
        bucket = proto * levels + lod
        order = np.argsort(bucket, kind="stable")
        counts = np.bincount(bucket, minlength=prototypes * levels)
        return Visible(
            slots=slots[order],
            counts=counts,
            in_range=in_range if count_range else None,
            near=near,
        )


# ── the native pass ─────────────────────────────────────────────────────────


class _NativeVisible:
    """ctypes binding of ``native/visible.c``, with its buffers kept from
    frame to frame (no capacity-sized array made per frame)."""

    def __init__(self, lib: ctypes.CDLL):
        self._call = lib.wb_asteroid_visible
        self._call.restype = ctypes.c_int64
        p, f8, i32, i64 = (
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int64,
        )
        # slots ready hidden n lod camera planes views ppr min_px lod_error
        # hysteresis errors prototypes levels limits near_radius near_factor
        # classes keys keyed lengths boxes sizes count_range drawn_bits
        # bucket_of next near near_count out counts in_range
        self._call.argtypes = [p, p, p, i64, p, p, p, i32, f8, f8, f8, f8, p, i32,
                               i32, p, f8, f8, i32, p, p, p, p, p, i32, p, p, p,
                               p, p, p, p, p]  # fmt: skip
        self._size = -1
        self._buckets = -1

    def _buffers(self, n: int, buckets: int) -> None:
        if n != self._size:
            self._size = n
            self._bits = np.zeros((n + 63) // 64, dtype=np.uint64)
            self._bucket_of = np.empty(n, dtype=np.int32)
            self._out = np.empty(n, dtype=np.int64)
            self._near = np.empty(n, dtype=np.int64)
        if buckets != self._buckets:
            self._buckets = buckets
            self._next = np.empty(buckets, dtype=np.int64)

    def __call__(
        self,
        pop,
        ready,
        hidden,
        camera,
        planes,
        scales,
        errors,
        limits,
        near_args,
        count_range,
    ) -> Visible:
        ppr, min_pixels, lod_error_px = scales
        near_radius, near_factor = near_args
        prototypes, levels = errors.shape
        n = pop.capacity
        self._buffers(n, prototypes * levels)
        if ready is None:
            ready = np.ones(n, dtype=bool)
        ready = np.ascontiguousarray(ready[:n], dtype=bool).view(np.uint8)
        hidden_at = None
        if hidden is not None:
            hidden = np.ascontiguousarray(hidden[:n], dtype=bool).view(np.uint8)
            hidden_at = hidden.ctypes.data
        camera = np.ascontiguousarray(camera, dtype=np.float64)
        planes = np.ascontiguousarray(planes, dtype=np.float64).reshape(-1, 4, 3)
        errors = np.ascontiguousarray(errors, dtype=np.float64)
        limits = np.ascontiguousarray(limits, dtype=np.float64)
        keys, keyed, lengths = pop.cell_index()
        boxes, sizes = pop.class_boxes()
        counts = np.empty(prototypes * levels, dtype=np.int64)
        in_range, near_count = ctypes.c_int64(), ctypes.c_int64()
        drawn = self._call(
            pop.compact.ctypes.data, ready.ctypes.data, hidden_at, n,
            pop.lod.ctypes.data, camera.ctypes.data, planes.ctypes.data,
            len(planes), ppr, min_pixels, lod_error_px, LOD_HYSTERESIS,
            errors.ctypes.data, prototypes, levels, limits.ctypes.data,
            near_radius, near_factor, len(lengths), keys.ctypes.data,
            keyed.ctypes.data, lengths.ctypes.data, boxes.ctypes.data,
            sizes.ctypes.data, int(count_range), self._bits.ctypes.data,
            self._bucket_of.ctypes.data, self._next.ctypes.data,
            self._near.ctypes.data, ctypes.byref(near_count),
            self._out.ctypes.data, counts.ctypes.data, ctypes.byref(in_range),
        )  # fmt: skip
        return Visible(
            slots=self._out[:drawn].copy(),
            counts=counts,
            in_range=in_range.value if count_range else None,
            near=self._near[: near_count.value].copy(),
        )


@functools.cache
def _native_visible() -> _NativeVisible | None:
    """:returns: the native visible pass, or None (numpy runs)"""
    library = native_library()
    return None if library is None else _NativeVisible(library.lib)


# ── windows ─────────────────────────────────────────────────────────────────


class _Ball:
    """The cells (of edge *cell*) within *radius* of some point of the cell
    *home*, clipped to the cells *first* to *last*: a cell at index offset o
    from home is in if sum((max(|o| - 1, 0) * cell)^2) <= radius^2. Each row
    of cells along x is one interval."""

    __slots__ = ("home", "home_key", "radius", "cell", "first", "last")

    def __init__(self, home, radius: float, cell: float, first, last):
        self.home = np.asarray(home, dtype=np.int64)
        #: the home cell as a tuple (an unchanged window found per frame
        #: without numpy: :func:`unchanged`)
        self.home_key = tuple(self.home.tolist())
        self.radius = float(radius)
        self.cell = float(cell)
        self.first = np.asarray(first, dtype=np.int64)
        self.last = np.asarray(last, dtype=np.int64)

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, _Ball)
            and self.radius == other.radius
            and np.array_equal(self.home, other.home)
        )

    def span(self, j: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """:returns: the first and last x index of the rows (j, k) in the
        ball (first > last for none)"""
        dy = np.maximum(np.abs(j - self.home[1]) - 1, 0) * self.cell
        dz = np.maximum(np.abs(k - self.home[2]) - 1, 0) * self.cell
        rest = self.radius * self.radius - dy * dy - dz * dz
        reach = np.floor(np.sqrt(np.maximum(rest, 0.0)) / self.cell).astype(np.int64)
        a = np.maximum(self.home[0] - reach - 1, self.first[0])
        b = np.minimum(self.home[0] + reach + 1, self.last[0])
        out = (
            (rest < 0.0)
            | (j < self.first[1])
            | (j > self.last[1])
            | (k < self.first[2])
            | (k > self.last[2])
        )
        return np.where(out, 1, a), np.where(out, 0, b)

    def rows(self) -> tuple[np.ndarray, ...]:
        """:returns: (j, k, first, last) of its non-empty rows"""
        reach = int(self.radius // self.cell) + 1
        js = np.arange(
            max(self.home[1] - reach, self.first[1]),
            min(self.home[1] + reach, self.last[1]) + 1,
        )
        ks = np.arange(
            max(self.home[2] - reach, self.first[2]),
            min(self.home[2] + reach, self.last[2]) + 1,
        )
        j, k = (g.ravel() for g in np.meshgrid(js, ks, indexing="ij"))
        a, b = self.span(j, k)
        keep = a <= b
        return j[keep], k[keep], a[keep], b[keep]

    def contains(self, cells: np.ndarray) -> np.ndarray:
        """:returns: (n,) whether each of *cells* (n, 3) is in it"""
        cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
        a, b = self.span(cells[:, 1], cells[:, 2])
        return (cells[:, 0] >= a) & (cells[:, 0] <= b)

    def grid(self) -> np.ndarray:
        """:returns: (n, 3) its cells"""
        return _difference(self, None)


def _cell_keys(cells: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """:returns: (n,) one int64 per cell of *cells* (n, 3), in the field's
    cells *first* to *last* (the class's): its block's index in that box
    (blocks :data:`KEY_BLOCK` cells a side, row-major), then its index in
    the block (row-major): a block's cells have consecutive keys, so the
    native visible pass passes over a block's rocks at once"""
    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
    blocks = _blocks(first, last)
    rel = cells - first
    block = rel >> _BLOCK_BITS
    local = rel & (KEY_BLOCK - 1)
    index = (block[:, 0] * blocks[1] + block[:, 1]) * blocks[2] + block[:, 2]
    within = (local[:, 0] * KEY_BLOCK + local[:, 1]) * KEY_BLOCK + local[:, 2]
    return (index << (3 * _BLOCK_BITS)) | within


def _blocks(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """:returns: (3,) the blocks of :data:`KEY_BLOCK` cells along x, y, z
    over the cells *first* to *last*"""
    return (last - first + KEY_BLOCK) >> _BLOCK_BITS


def _row_keys(cells: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """:returns: (n,) each cell's index in the box *first* to *last*,
    row-major: the order freed slots go back to the free list in (which
    slot a new rock takes)"""
    size = last - first + 1
    rel = np.asarray(cells, dtype=np.int64).reshape(-1, 3) - first
    return (rel[:, 0] * size[1] + rel[:, 1]) * size[2] + rel[:, 2]


def _pieces(new: _Ball, old: _Ball | None) -> tuple[np.ndarray, ...]:
    """:returns: (j, k, first, last): the intervals of *new* not in *old*"""
    j, k, a, b = new.rows()
    if old is None:
        return j, k, a, b
    a_old, b_old = old.span(j, k)
    none = a_old > b_old
    # left of the old interval (or all of the row), and right of it
    left_b = np.where(none, b, np.minimum(b, a_old - 1))
    right_a = np.where(none, b + 1, np.maximum(a, b_old + 1))
    return (
        np.concatenate((j, j)),
        np.concatenate((k, k)),
        np.concatenate((a, right_a)),
        np.concatenate((left_b, b)),
    )


def _count(new: _Ball, old: _Ball | None) -> int:
    """:returns: how many cells of *new* are not in *old*"""
    _, _, a, b = _pieces(new, old)
    return int(np.maximum(b - a + 1, 0).sum())


def _difference(new: _Ball, old: _Ball | None) -> np.ndarray:
    """:returns: (n, 3) the cells of *new* not in *old*"""
    j, k, a, b = _pieces(new, old)
    length = np.maximum(b - a + 1, 0)
    keep = length > 0
    j, k, a, length = j[keep], k[keep], a[keep], length[keep]
    row = np.repeat(np.arange(len(length)), length)
    start = np.repeat(np.cumsum(length) - length, length)
    i = a[row] + (np.arange(int(length.sum())) - start)
    return np.stack((i, j[row], k[row]), axis=1)


def home_cell(camera: np.ndarray, cell: float) -> tuple[int, int, int]:
    """:returns: the cell of edge *cell* the point *camera* is in (numpy's
    ``floor(camera / cell)``, in Python: per class per frame)"""
    return (
        math.floor(camera[0] / cell),
        math.floor(camera[1] / cell),
        math.floor(camera[2] / cell),
    )


def unchanged(old: _Ball | None, target: float, home: tuple) -> bool:
    """:returns: whether the window *old* stays as it is this frame: it has
    reached *target* (over 0) and the camera is still in its home cell
    (what :func:`_toward` would give is *old* again)"""
    return old is not None and 0.0 < target == old.radius and home == old.home_key


def _toward(
    old: _Ball | None,
    target: float,
    home: np.ndarray,
    cell: float,
    first: np.ndarray,
    last: np.ndarray,
    budget: int,
) -> _Ball:
    """The window this frame: around the camera's cell (*home*), as wide as
    *old* was, grown or shrunk toward *target* (the range) while its cells
    coming in or leaving stay within *budget* (beyond those of the move
    itself), by :data:`MIN_STEP_CELLS` at least. Starts again from the
    camera's cell where it jumped farther than *old*'s radius (the camera's
    cell may lie outside the field: above a ring)."""
    radius = 0.0
    if old is not None:
        jump = float(np.max(np.abs(home - old.home))) * cell
        if jump <= old.radius:
            radius = old.radius
    moved = _Ball(home, radius, cell, first, last)
    if radius == target:
        return moved
    least = MIN_STEP_CELLS * cell
    if old is None or np.array_equal(old.home, home):
        # Not moved: the balls nest, so the cells in or out are differences
        # of their sizes (cached: the window's own and its target's are
        # known from the frames before). The step is guessed from the
        # shell's area and narrowed: a count or two a frame (twelve, each
        # over every row of a wide window, took most of the growth's time)
        key = (tuple(home.tolist()), cell, tuple(first.tolist()), tuple(last.tolist()))
        base = _size(*key, radius) if old is not None else 0
        far = target
        for _ in range(8):
            changed = abs(_size(*key, far) - base)
            if changed <= budget:
                return _Ball(home, far, cell, first, last)
            if abs(far - radius) <= least:
                break
            # Cells about even over the radius squared (a ring's disc; a
            # sphere's shell over-guessed, then narrowed)
            share = 0.9 * budget / changed
            r2 = radius * radius + share * (far * far - radius * radius)
            guess = math.sqrt(max(r2, 0.0))
            if abs(guess - radius) < least:
                guess = radius + math.copysign(least, target - radius)
            far = guess
        return _Ball(home, far, cell, first, last)
    steps = [target]
    while abs(steps[-1] - radius) > least:
        steps.append(radius + 0.5 * (steps[-1] - radius))
    if radius > target:
        # Shrunk by the cells leaving (*old*'s not in the window)
        allowed = max(budget, _count(old, moved))
        for shrunk in steps:
            window = _Ball(home, shrunk, cell, first, last)
            if _count(old, window) <= allowed:
                return window
        return window
    allowed = max(budget, _count(moved, old))
    for grown in steps:
        window = _Ball(home, grown, cell, first, last)
        if _count(window, old) <= allowed:
            return window
    return window


@functools.lru_cache(maxsize=512)
def _size(
    home: tuple[int, ...],
    cell: float,
    first: tuple[int, ...],
    last: tuple[int, ...],
    radius: float,
) -> int:
    """:returns: how many cells the ball of *radius* around *home* holds
    (:class:`_Ball`), cached (a window's size is asked again frame after
    frame as it grows)"""
    ball = _Ball(np.array(home), radius, cell, np.array(first), np.array(last))
    return _count(ball, None)
