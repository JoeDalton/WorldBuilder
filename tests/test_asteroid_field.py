"""Drawing a field (asteroids.population, asteroids.field): the rocks held
around the camera, the visible pass, the instance table, and the field
rendered offscreen."""

import math
import os
from dataclasses import replace

import numpy as np
import pytest

from world_builder.asteroids.distributions import Distribution
from world_builder.asteroids.motion import orientation
from world_builder.asteroids.population import (
    LOD_HYSTERESIS,
    Population,
)
from world_builder.asteroids.scatter import Scatter
from world_builder.asteroids.spec import (
    Box,
    Density,
    FieldSpec,
    MaterialSpec,
    ShapeSpec,
    SpinSpec,
    Tumble,
)
from world_builder.world_file import load_field

PPR = 900 / math.radians(40.0)  # a 900-pixel-high view, 40 degrees


def _forward_view(heading: float = 0.0) -> np.ndarray:
    """(4, 3) side-plane normals of a view along +y (turned by heading,
    degrees, about z), 60 x 40 degrees."""
    h, v = math.radians(30.0), math.radians(20.0)
    local = np.array(
        [
            (math.cos(h), math.sin(h), 0.0),
            (-math.cos(h), math.sin(h), 0.0),
            (0.0, math.sin(v), math.cos(v)),
            (0.0, math.sin(v), -math.cos(v)),
        ]
    )
    a = math.radians(heading)
    turn = np.array(
        [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    )
    return local @ turn.T


def _small_field(**kwargs) -> FieldSpec:
    return FieldSpec(
        shape=Box((3000.0, 3000.0, 3000.0)),
        density=Density(20.0),
        sizes_m=Distribution.power_law(3.0, 50.0, 400.0),
        **kwargs,
    )


def _brute_ball(ball):
    """The ball's cells by its definition, cell by cell."""
    reach = int(ball.radius // ball.cell) + 2
    offsets = np.stack(
        np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1
    ).reshape(-1, 3)
    gap = np.maximum(np.abs(offsets) - 1, 0) * ball.cell
    cells = ball.home + offsets[np.sum(gap * gap, axis=1) <= ball.radius**2]
    inside = np.all((cells >= ball.first) & (cells <= ball.last), axis=1)
    return {tuple(c) for c in cells[inside].tolist()}


def test_a_window_is_the_ball_of_its_range_and_adds_only_new_cells():
    from world_builder.asteroids.population import _Ball, _difference

    first, last = np.array([-30, -30, -3]), np.array([30, 30, 3])
    old = _Ball([0, 0, 0], 950.0, 100.0, first, last)
    assert {tuple(c) for c in old.grid().tolist()} == _brute_ball(old)
    for new in (
        _Ball([1, 0, -1], 950.0, 100.0, first, last),  # moved a cell
        _Ball([0, 0, 0], 1700.0, 100.0, first, last),  # grown
        _Ball([25, 28, 2], 600.0, 100.0, first, last),  # elsewhere, clipped
        _Ball([0, 0, 0], 400.0, 100.0, first, last),  # shrunk: nothing new
    ):
        cells = _difference(new, old)
        assert {tuple(c) for c in cells.tolist()} == _brute_ball(new) - _brute_ball(old)
        assert len({tuple(c) for c in cells.tolist()}) == len(cells)  # each once
        held = _brute_ball(new)
        probe = np.array(sorted(held | _brute_ball(old)))
        np.testing.assert_array_equal(
            new.contains(probe), [tuple(c) in held for c in probe.tolist()]
        )


def test_windows_grow_within_the_quota():
    from world_builder.asteroids.population import _Ball, _count, _toward

    first, last = np.array([-60, -60, -2]), np.array([60, 60, 2])
    home = np.array([3, -4, 0])
    window, frames = None, 0
    while window is None or window.radius < 5000.0:
        before = window
        window = _toward(window, 5000.0, home, 100.0, first, last, 2000)
        frames += 1
        assert _count(window, before) <= max(2000, 27 * 5)
        assert window.contains(home[None, :])[0]
    assert frames > 3
    # moved a cell: the window follows at once, whatever it costs
    moved = _toward(window, 5000.0, home + [1, 0, 0], 100.0, first, last, 10)
    assert moved.radius == 5000.0
    # teleported: it restarts around the camera
    restart = _toward(window, 5000.0, np.array([55, 55, 0]), 100.0, first, last, 50)
    assert restart.radius < 5000.0
    assert restart.contains(np.array([[55, 55, 0]]))[0]
    # every point within the range of the camera's cell is in a cell held
    ball = _Ball(home, 777.0, 100.0, first, last)
    rng = np.random.default_rng(1)
    camera = (home + rng.uniform(0.0, 1.0, (200, 3))) * 100.0
    points = camera + rng.normal(size=(200, 3)) * 300.0
    near = np.linalg.norm(points - camera, axis=1) <= 777.0
    cells = np.floor(points[near] / 100.0).astype(np.int64)
    inside = np.all((cells >= first) & (cells <= last), axis=1)
    assert np.all(ball.contains(cells[inside]))


def test_windows_shrink_within_the_quota_by_thin_steps():
    """A range lowered (the held budget) frees its shell over frames, within
    the budget; a wide window's least step is a thin shell, not a cell's
    width all round (thousands of cells)."""
    from world_builder.asteroids.population import (
        MIN_STEP_CELLS,
        _Ball,
        _count,
        _toward,
    )

    first, last = np.array([-80, -80, -2]), np.array([80, 80, 2])
    home = np.array([0, 0, 0])
    window = _Ball(home, 7000.0, 100.0, first, last)
    frames = 0
    while window.radius > 5000.0:
        before = window
        window = _toward(before, 5000.0, home, 100.0, first, last, 300)
        frames += 1
        assert window.radius < before.radius
        assert _count(before, window) <= 300 or (
            before.radius - window.radius <= MIN_STEP_CELLS * 100.0
        )
    assert window.radius == 5000.0 and frames > 3
    # growing again by the least step only: far fewer than a cell's width
    thin = _toward(window, 9000.0, home, 100.0, first, last, 1)
    whole = _Ball(home, window.radius + 100.0, 100.0, first, last)
    assert 0 < _count(thin, window) < _count(whole, window) / 4


def test_a_window_that_stays_put_steps_within_the_quota():
    """Not moved, the step is guessed from the balls' sizes: within the
    budget, toward the range, a least step if nothing fits."""
    from world_builder.asteroids.population import (
        MIN_STEP_CELLS,
        _Ball,
        _count,
        _toward,
    )

    first, last = np.array([-80, -80, -6]), np.array([80, 80, 6])
    home = np.array([2, -3, 0])
    for budget in (50, 700, 5000):
        window = _Ball(home, 900.0, 100.0, first, last)
        for target in (6000.0, 300.0):
            steps = 0
            while window.radius != target:
                before = window
                window = _toward(before, target, home, 100.0, first, last, budget)
                steps += 1
                moved = abs(window.radius - before.radius)
                assert moved > 0.0
                assert (window.radius - before.radius) * (target - before.radius) > 0
                changed = _count(window, before) + _count(before, window)
                assert changed <= budget or moved <= MIN_STEP_CELLS * 100.0 + 1e-9
                assert steps < 2000


def test_a_step_over_the_quota_uses_the_frames_cells():
    """A class's step counts whole against the frame's cells: the next
    classes wait rather than each stepping on the same frame."""
    scatter = Scatter(_small_field())
    camera = np.array([100.0, -200.0, 50.0])
    ranges = np.full(len(scatter.classes), 1500.0)
    pop = Population(scatter)
    budget = 40
    while not pop.grown:
        before = [None if w is None else w.radius for w in pop._windows]
        added, removed = pop.update(camera, ranges, cells_per_frame=budget)
        after = [None if w is None else w.radius for w in pop._windows]
        stepped = sum(b != a for b, a in zip(before, after))
        # one class over the budget, or several within it
        cells = len(np.unique(pop.cells[added], axis=0)) if len(added) else 0
        assert stepped <= 1 or cells <= budget


def test_the_fill_takes_what_a_few_milliseconds_scatter(monkeypatch):
    """Unbounded, a frame grows the windows by what GROW_MS scatters at the
    cost per cell measured: a slow machine takes fewer cells a frame."""
    from world_builder.asteroids import population as population_module

    monkeypatch.setattr(population_module, "MIN_CELLS_PER_FRAME", 1)
    scatter = Scatter(_small_field())
    camera = np.array([100.0, -200.0, 50.0])
    ranges = np.full(len(scatter.classes), 1500.0)
    pop = Population(scatter)
    pop.ms_per_cell = population_module.GROW_MS  # a cell a frame, as guessed
    pop.update(camera, ranges)
    assert not pop.settled  # one cell per class at most
    assert pop.ms_per_cell < population_module.GROW_MS  # measured: cheaper
    frames = 1
    while not pop.settled:
        pop.update(camera, ranges)
        frames += 1
        assert frames < 1000
    assert frames > 2


def test_a_gradual_fill_holds_the_same_rocks():
    scatter = Scatter(_small_field())
    camera = np.array([100.0, -200.0, 50.0])
    ranges = np.full(len(scatter.classes), 1500.0)
    whole = Population(scatter)
    whole.update(camera, ranges, cells_per_frame=10**9)
    assert whole.settled
    gradual = Population(scatter)
    frames = 0
    while not np.array_equal(gradual.limits(), ranges):
        gradual.update(camera, ranges, cells_per_frame=len(scatter.classes) * 30)
        frames += 1
        # settled (loaded) once each window is within 10 % of its range,
        # grown once it is at it
        assert gradual.settled == bool(np.all(gradual.limits() >= 0.9 * ranges))
        assert gradual.grown == bool(np.all(gradual.limits() >= ranges))
    assert frames > 2 and gradual.grown
    assert sorted(gradual.rocks[gradual.live]["id"]) == sorted(
        whole.rocks[whole.live]["id"]
    )


def test_the_population_holds_the_rocks_in_range():
    scatter = Scatter(_small_field())
    pop = Population(scatter, capacity=16)
    camera = np.array([0.0, 0.0, 0.0])
    ranges = np.full(len(scatter.classes), 1500.0)
    added, removed = pop.update(camera, ranges)
    assert len(removed) == 0 and len(added) == pop.count > 0
    held = pop.rocks[pop.live]
    assert len(np.unique(held["id"])) == len(held)  # never twice
    # every rock within range of the camera is held
    near = scatter.rocks_near(camera, 1000.0)
    assert set(near["id"].tolist()) <= set(held["id"].tolist())
    # moving away frees the cells left behind and fills new ones (the
    # windows that only follow the camera one a frame, those that start
    # again regrown within the frame's budget: a few frames)
    camera2 = np.array([2500.0, 0.0, 0.0])
    moves = [pop.update(camera2, ranges) for _ in range(len(scatter.classes))]
    while not pop.grown:
        moves.append(pop.update(camera2, ranges))
        assert len(moves) < 100
    added2 = np.concatenate([a for a, _ in moves])
    removed2 = np.concatenate([r for _, r in moves])
    assert len(added2) and len(removed2)
    held2 = pop.rocks[pop.live]
    assert len(np.unique(held2["id"])) == len(held2)
    assert set(scatter.rocks_near(camera2, 1000.0)["id"].tolist()) <= set(
        held2["id"].tolist()
    )
    # freed slots are reused
    assert set(added2.tolist()) & set(removed2.tolist())
    # the same window again: nothing to do
    assert all(len(x) == 0 for x in pop.update(camera2, ranges))


def test_the_cell_index_follows_every_window_move():
    """Each class's index (its live slots sorted by their cell's key): the
    rocks of a leaving cell found by a binary search, not by testing every
    held rock of the class against the window (1.1-1.3 ms a class that
    moved, flying through a ring). Through steps, jumps, a growing and a
    shrinking range, a filling quota: the index is the class's live slots,
    each under its own cell's key, and every live rock's cell is in its
    class's window (what the test of every rock kept)."""
    from world_builder.asteroids.population import _cell_keys

    scatter = Scatter(_small_field())
    pop = Population(scatter, capacity=16)
    b_lo, b_hi = scatter.spec.shape.bounds()
    rng = np.random.default_rng(4)
    camera = np.zeros(3)
    ranges = np.full(len(scatter.classes), 1200.0)
    for step in range(60):
        if step % 17 == 16:
            camera = rng.uniform(-2000.0, 2000.0, 3)  # a jump
        else:
            camera = camera + rng.normal(0.0, 150.0, 3)
        if step == 30:
            ranges = ranges * 1.5
        if step == 45:
            ranges = ranges * 0.5
        pop.update(camera, ranges, cells_per_frame=2000 if step < 5 else 10**9)
        for cls, c in enumerate(scatter.classes):
            live = np.flatnonzero(pop.live & (pop.slot_cls == cls))
            keyed = pop._keyed[cls]
            assert sorted(keyed.tolist()) == live.tolist()
            first = np.floor(b_lo / c.cell).astype(np.int64)
            last = np.floor(b_hi / c.cell).astype(np.int64)
            keys = pop._keys[cls]
            assert np.all(np.diff(keys) >= 0)
            np.testing.assert_array_equal(
                keys, _cell_keys(pop.cells[keyed], first, last)
            )
            window = pop._windows[cls]
            if window is not None and len(live):
                assert np.all(window.contains(pop.cells[live]))


def test_the_block_index_frees_slots_as_the_row_index_did(monkeypatch):
    """The cell index runs block by block (the native visible pass passes
    over a block at once), but the slots of the cells leaving are freed in
    the order the row-major index freed them: a new rock takes the slot it
    took before, so the table and the draws are the same. Through steps,
    jumps, a growing and a shrinking range, a released class: the same
    slots filled and freed, frame after frame."""
    from world_builder.asteroids import population as module

    def fly(pop):
        rng = np.random.default_rng(7)
        camera = np.zeros(3)
        ranges = np.full(len(pop.scatter.classes), 1200.0)
        frames = []
        for step in range(50):
            if step % 13 == 12:
                camera = rng.uniform(-2000.0, 2000.0, 3)  # a jump
            else:
                camera = camera + rng.normal(0.0, 200.0, 3)
            if step == 20:
                ranges = ranges * 1.5
            if step == 30:
                ranges = ranges * 0.5
            if step == 40:
                ranges[0] = 0.0  # released
            added, removed = pop.update(camera, ranges, cells_per_frame=10**9)
            frames.append((added.copy(), removed.copy()))
        return frames, pop.live.copy(), pop.rocks.copy()

    scatter = Scatter(_small_field())
    new = fly(Population(scatter, capacity=16))
    monkeypatch.setattr(module, "_cell_keys", module._row_keys)
    old = fly(Population(scatter, capacity=16))
    assert sum(len(removed) for _, removed in old[0]) > 100
    for (a_add, a_rem), (b_add, b_rem) in zip(new[0], old[0]):
        np.testing.assert_array_equal(a_add, b_add)
        np.testing.assert_array_equal(a_rem, b_rem)
    np.testing.assert_array_equal(new[1], old[1])
    np.testing.assert_array_equal(new[2], old[2])


def test_windows_following_the_camera_move_one_a_frame():
    """The cells nest (each class's twice the last), so a big class crossing
    a cell moved every smaller one on that frame: their scatter and freeing
    added up (5-11 ms flying a ring). Windows only following the camera move
    one a frame, the smallest first; one MOVE_LAG_CELLS of its cells behind
    moves anyway, and growing (or a jump) is not held back."""
    from world_builder.asteroids.population import MOVE_LAG_CELLS

    scatter = Scatter(_small_field())
    classes = scatter.classes
    assert len(classes) >= 3
    pop = Population(scatter)
    ranges = np.full(len(classes), 1500.0)
    # just before a boundary of every class's cells (they nest), then one
    # metre past it: every class crosses one cell at once
    big = max(c.cell for c in classes)
    pop.update(np.array([big - 1.0, 0.0, 0.0]), ranges, cells_per_frame=10**9)
    camera = np.array([big + 1.0, 0.0, 0.0])
    homes = [w.home.copy() for w in pop._windows]
    pop.update(camera, ranges)
    moved = [not np.array_equal(w.home, h) for w, h in zip(pop._windows, homes)]
    assert moved[0] and sum(moved) == 1  # the smallest class alone
    for _ in range(len(classes)):
        pop.update(camera, ranges)
    for c, w in zip(classes, pop._windows):
        np.testing.assert_array_equal(w.home, np.floor(camera / c.cell))
    # far behind: every class moves at once
    homes = [w.home.copy() for w in pop._windows]
    pop.update(camera + [MOVE_LAG_CELLS * big + 1.0, 0.0, 0.0], ranges)
    assert all(not np.array_equal(w.home, h) for w, h in zip(pop._windows, homes))


def test_a_class_given_no_range_is_let_go_and_comes_back():
    """A range of 0 releases a class (the field's fast flight): every rock of
    it freed from its cell index at once, no window (listing a big window's
    cells as leaving was up to millions), settled, its limit 0 (the haze
    stands in); given its range again, it grows back."""
    scatter = Scatter(_small_field())
    pop = Population(scatter)
    ranges = np.full(len(scatter.classes), 1500.0)
    pop.update(np.zeros(3), ranges, cells_per_frame=10**9)
    held = int(np.count_nonzero(pop.live & (pop.slot_cls == 0)))
    assert held > 0
    let_go = ranges.copy()
    let_go[0] = 0.0
    _, removed = pop.update(np.zeros(3), let_go)
    assert len(removed) == held
    assert not np.any(pop.live & (pop.slot_cls == 0))
    assert pop._windows[0] is None and len(pop._keyed[0]) == 0
    assert pop.limits()[0] == 0.0 and pop.settled
    assert np.any(pop.live & (pop.slot_cls == 1))  # the others kept
    pop.update(np.zeros(3), ranges, cells_per_frame=10**9)
    assert int(np.count_nonzero(pop.live & (pop.slot_cls == 0))) == held


def test_a_jump_frees_a_class_at_once_and_fills_as_a_new_start():
    """The camera jumping so far that no cell of a window stays frees its
    rocks at once (not cell by cell: ~30 ms a class); the windows then fill
    with the rocks a population started there holds."""
    scatter = Scatter(_small_field())
    small = scatter.classes[0]
    ranges = np.full(len(scatter.classes), 500.0)
    pop = Population(scatter)
    start, end = np.array([-1400.0, 0.0, 0.0]), np.array([1400.0, 0.0, 0.0])
    pop.update(start, ranges, cells_per_frame=10**9)
    held = int(np.count_nonzero(pop.live & (pop.slot_cls == 0)))
    _, removed = pop.update(end, ranges, cells_per_frame=10**9)
    assert held and np.count_nonzero(pop.slot_cls[removed] == 0) == held
    assert pop._windows[0].home[0] == np.floor(end[0] / small.cell)
    fresh = Population(scatter)
    fresh.update(end, ranges, cells_per_frame=10**9)

    def ids(p):
        return sorted(p.rocks["id"][p.live].tolist())

    assert ids(pop) == ids(fresh)


def test_classes_crossed_too_fast_are_let_go_after_a_few_frames():
    """The field lets a class go while the camera crosses more than
    FAST_TURNOVER of its range a frame, TURNOVER_FRAMES frames in a row
    (flying at 145 km/s at a ring, every held rock was replaced each frame:
    47 of 78 ms, none drawn); a jump (one frame) does not; slow again,
    held again after as many frames under SLOW_TURNOVER."""
    from types import SimpleNamespace

    from world_builder.asteroids.field import (
        FAST_TURNOVER,
        SLOW_TURNOVER,
        TURNOVER_FRAMES,
        AsteroidField,
    )

    ranges = np.array([1e5, 1e6])  # a small class and a big one
    field = SimpleNamespace(
        _last_camera=None,
        _pace=0.0,
        _released=np.zeros(2, dtype=bool),
        _turning=np.zeros(2, dtype=np.int64),
    )

    def frame(camera):
        return AsteroidField._held_ranges(field, np.asarray(camera, float), ranges)

    frame([0.0, 0.0, 0.0])
    # a jump: one frame far, then still
    held = frame([5e4, 0.0, 0.0])
    assert np.all(held == ranges)
    for _ in range(TURNOVER_FRAMES):
        held = frame([5e4, 0.0, 0.0])
    assert np.all(held == ranges)
    # fast: 3 % of the small class's range a frame (0.3 % of the big one's)
    step = 1.5 * FAST_TURNOVER * ranges[0]
    x = 5e4
    for i in range(TURNOVER_FRAMES):
        x += step
        held = frame([x, 0.0, 0.0])
        assert held[0] == (0.0 if i == TURNOVER_FRAMES - 1 else ranges[0])
    assert held[1] == ranges[1]
    # slow again: held again after TURNOVER_FRAMES frames under SLOW_TURNOVER
    slow = 0.5 * SLOW_TURNOVER * ranges[0]
    for i in range(TURNOVER_FRAMES):
        x += slow
        held = frame([x, 0.0, 0.0])
        assert held[0] == (ranges[0] if i == TURNOVER_FRAMES - 1 else 0.0)


def test_ranges_follow_the_pixel_size():
    pop = Population(Scatter(load_field("asteroid_cube")))
    ranges = pop.ranges(PPR, 2.0, 1e9)
    hi = np.array([c.hi for c in pop.scatter.classes])
    np.testing.assert_allclose(ranges, 2.0 * hi * PPR / 2.0 + hi)
    assert np.all(np.diff(ranges) > 0)
    assert np.all(pop.ranges(PPR, 2.0, 5000.0) <= 5000.0 + hi)


def _one_class_population(radius: float = 100.0) -> Population:
    spec = FieldSpec(
        shape=Box((4000.0, 4000.0, 4000.0)),
        density=Density(4.0),
        sizes_m=Distribution.constant(radius),
        shapes=ShapeSpec(prototype_count=1),
    )
    pop = Population(Scatter(spec))
    pop.update(np.zeros(3), np.full(1, 10_000.0))
    return pop


def test_the_visible_pass_culls_behind_and_small():
    pop = _one_class_population()
    errors = np.array([[0.1, 0.05, 0.0]])
    rel = pop.rocks["centre"]
    lateral = np.maximum(np.abs(rel[:, 0]), np.abs(rel[:, 2]))
    ahead = pop.live & (rel[:, 1] > 300.0) & (lateral < 0.3 * rel[:, 1])
    behind = pop.live & (rel[:, 1] < -300.0) & (lateral < 0.3 * -rel[:, 1])
    visible = pop.visible(np.zeros(3), _forward_view()[None], PPR, 2.0, 1.0, errors)
    shown = set(visible.slots.tolist())
    assert np.flatnonzero(ahead).tolist() and set(np.flatnonzero(ahead)) <= shown
    assert not set(np.flatnonzero(behind)) & shown
    assert visible.counts.sum() == len(visible.slots)
    # a rear view (a mirror) shows those behind too
    both = np.stack((_forward_view(), _forward_view(180.0)))
    visible = pop.visible(np.zeros(3), both, PPR, 2.0, 1.0, errors)
    assert set(np.flatnonzero(behind)) <= set(visible.slots.tolist())
    # too small on screen: not drawn (diameter 200 m, 2 px at 1.6 km per
    # 160 px/rad... so at 1 px per rad nothing is)
    visible = pop.visible(np.zeros(3), both, 1.0, 2.0, 1.0, errors)
    assert len(visible.slots) == 0
    # rows not on the GPU yet are never drawn
    ready = np.zeros(pop.capacity, dtype=bool)
    assert len(pop.visible(np.zeros(3), both, PPR, 2.0, 1.0, errors, ready).slots) == 0


def test_no_rock_is_drawn_past_far():
    """The visible pass draws nothing past far (a sphere, whatever the
    window's shape) nor counts it against the budget."""
    pop = _one_class_population()
    camera = np.zeros(3)
    planes = np.zeros((0, 4, 3))  # no view: check the counts only
    errors = np.zeros((1, 1))
    every = pop.visible(camera, planes, PPR, 0.5, 1.0, errors)
    held = pop.rocks[pop.live]
    dist = np.linalg.norm(held["centre"], axis=1)
    near = pop.visible(camera, planes, PPR, 0.5, 1.0, errors, far=3000.0)
    assert every.in_range == len(held)
    assert near.in_range == int(np.count_nonzero(dist <= 3000.0)) < every.in_range


def test_the_native_visible_pass_is_numpys():
    """visible.c against the numpy pass: the same slots, buckets, counts,
    levels, rocks in range and big rocks near, frame after frame (the levels' hysteresis
    carried over), with two views, a far and a window still growing."""
    from world_builder.noise.native import native_library

    if native_library() is None:
        if os.environ.get("WORLD_BUILDER_REQUIRE_NATIVE"):
            pytest.fail("the native library is required but not built")
        pytest.skip("native library not built")
    scatter = Scatter(_small_field(shapes=ShapeSpec(prototype_count=3)))
    pops = [Population(scatter), Population(scatter)]
    ranges = np.full(len(scatter.classes), 2500.0)
    rng = np.random.default_rng(4)
    errors = np.sort(rng.uniform(0.0, 0.2, (3, 4)), axis=1)[:, ::-1].copy()
    errors[:, -1] = 0.0
    for frame in range(6):
        camera = np.array([100.0 * frame, -50.0 * frame, 20.0])
        for pop in pops:
            pop.update(camera, ranges, cells_per_frame=200 if frame < 3 else 10**9)
        ready = rng.uniform(size=pops[0].capacity) < 0.9
        planes = np.array(
            [
                [[0.8, 0.6, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.6, 0.8], [0.0, 0.6, -0.8]],
                [
                    [0.6, -0.8, 0.0],
                    [-0.6, -0.8, 0.0],
                    [0.0, -0.8, 0.6],
                    [0.0, -0.8, -0.6],
                ],
            ]
        )
        args = (camera, planes, PPR, 1.5, 0.4 + 0.3 * frame, errors, ready, 2200.0)
        near = {"near_radius": 100.0, "near_factor": 8.0}
        hidden = rng.uniform(size=pops[0].capacity) < 0.05
        # (the native pass without the count passes over the blocks of
        # cells out of every view: the same rocks drawn)
        lod = pops[0].lod.copy()
        c = pops[0].visible(
            *args, native=True, hidden=hidden, count_range=False, **near
        )
        pops[0].lod[:] = lod
        a = pops[0].visible(*args, native=True, hidden=hidden, **near)
        b = pops[1].visible(*args, native=False, hidden=hidden, **near)
        np.testing.assert_array_equal(a.near, b.near)
        np.testing.assert_array_equal(a.slots, b.slots)
        np.testing.assert_array_equal(a.counts, b.counts)
        assert a.in_range == b.in_range > 0
        np.testing.assert_array_equal(pops[0].lod, pops[1].lod)
        np.testing.assert_array_equal(c.slots, a.slots)
        np.testing.assert_array_equal(c.counts, a.counts)
        np.testing.assert_array_equal(c.near, a.near)
        assert c.in_range is None


def test_nearer_rocks_get_finer_levels_with_hysteresis():
    pop = _one_class_population()
    errors = np.array([[0.1, 0.05, 0.0]])
    view = np.stack((_forward_view(), _forward_view(180.0)))
    ppr = 100.0  # a coarse view: the three levels within the 4 km held
    visible = pop.visible(np.zeros(3), view, ppr, 2.0, 1.0, errors)
    slots = visible.slots
    level = pop.lod[slots]
    dist = np.linalg.norm(pop.rocks["centre"][slots], axis=1)
    order = np.argsort(dist)
    # never coarser when nearer
    assert np.all(np.diff(level[order].astype(int)) <= 0)
    assert level.min() < level.max()
    # each level is the coarsest whose error fits
    scale = 100.0 * ppr / dist
    for s, lv, k in zip(slots, level, scale):
        assert errors[0, lv] * k <= 1.0
        assert lv == 0 or errors[0, lv - 1] * k > 1.0
    # a rock just past where it would coarsen keeps its level
    s, k = slots[0], scale[0]
    lv = pop.lod[s]
    if lv > 0:
        threshold = 1.0 / errors[0, lv - 1]  # where lv - 1 fits
        just_coarse = threshold / (0.5 * (1.0 + LOD_HYSTERESIS))
        pop.rocks["centre"][s] *= k / just_coarse
        pop.visible(np.zeros(3), view, ppr, 2.0, 1.0, errors)
        assert pop.lod[s] == lv


def test_buckets_group_the_slots():
    spec = _small_field(shapes=ShapeSpec(prototype_count=3))
    pop = Population(Scatter(spec))
    pop.update(np.zeros(3), np.full(len(pop.scatter.classes), 10_000.0))
    errors = np.tile([0.1, 0.0], (3, 1))
    view = np.stack((_forward_view(), _forward_view(180.0)))
    visible = pop.visible(np.zeros(3), view, PPR, 2.0, 1.0, errors)
    start = 0
    for bucket, n in enumerate(visible.counts):
        group = visible.slots[start : start + n]
        assert np.all(pop.rocks["proto"][group] * 2 + pop.lod[group] == bucket)
        start += n


def _shader_orientation(rows: np.ndarray, t: np.float32) -> np.ndarray:
    """asteroid.vert's orientation, in float32 as the GPU computes it."""

    def turn(w, t):
        rate = np.linalg.norm(w, axis=1).astype(np.float32)
        half = np.float32(0.5) * rate * t
        axis = w / np.maximum(rate, np.float32(1e-12))[:, None]
        q = np.concatenate((np.cos(half)[:, None], axis * np.sin(half)[:, None]), 1)
        return np.where(rate[:, None] < 1e-12, [1, 0, 0, 0], q).astype(np.float32)

    def mul(a, b):
        w = a[:, 0] * b[:, 0] - np.sum(a[:, 1:] * b[:, 1:], 1)
        v = a[:, :1] * b[:, 1:] + b[:, :1] * a[:, 1:] + np.cross(a[:, 1:], b[:, 1:])
        return np.concatenate((w[:, None], v), 1)

    spin = np.zeros((len(rows), 3), np.float32)
    spin[:, 2] = rows[:, 11]
    return mul(mul(turn(rows[:, 8:11], t), rows[:, 4:8]), turn(spin, t))


def test_table_rows_rebuild_each_rock():
    tumble = Tumble(0.5, Distribution.uniform(0.2, 0.8), Distribution.uniform(0.5, 1.5))
    spec = _small_field(spin=SpinSpec(Distribution.uniform(0.01, 0.2), tumble=tumble))
    pop = Population(Scatter(spec))
    pop.update(
        np.array([100.0, -200.0, 50.0]), np.full(len(pop.scatter.classes), 2500.0)
    )
    slots = np.flatnonzero(pop.live)
    rocks = pop.rocks[slots]
    for epoch in (0.0, 3072.0):
        rows = pop.table_rows(slots, epoch)
        bits = rows[:, 15].astype(np.int64)
        np.testing.assert_array_equal(bits >> 18, rocks["cls"])
        np.testing.assert_array_equal((bits >> 6) & 4095, rocks["proto"])
        np.testing.assert_allclose((bits & 63) / 63.0, rocks["ice"], atol=1 / 126)
        cell = np.array([c.cell for c in pop.scatter.classes])[rocks["cls"]]
        centre = rows[:, 12:15].astype(np.float64) * cell[:, None] + rows[:, 0:3]
        np.testing.assert_allclose(centre, rocks["centre"], atol=1e-3)
        np.testing.assert_allclose(rows[:, 3], rocks["radius"], rtol=1e-6)
        # the shader's turn from the epoch: the closed form at epoch + t,
        # in float32, a second before the next epoch too
        for t in (0.0, 1.5, 1023.0):
            expected = orientation(
                rocks["q0"],
                rocks["axis"],
                rocks["precession"],
                rocks["spin"],
                epoch + t,
            )
            got = _shader_orientation(rows, np.float32(t))
            same = np.abs(np.sum(got * expected, axis=1))
            assert np.all(same > 1.0 - 1e-5)


# ── on the GPU ──────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def window(showbase):
    """The session's ShowBase with an offscreen window; skipped where none
    can be opened."""
    if showbase.win is None:
        try:
            showbase.openMainWindow(type="offscreen", size=(64, 64))
        except Exception as error:  # no GL context here
            pytest.skip(f"no offscreen window: {error}")
    if showbase.win is None:
        pytest.skip("no offscreen window")
    return showbase


@pytest.fixture(scope="module")
def built_field(window):
    from world_builder.asteroids.field import AsteroidField
    from world_builder.asteroids.settings import AsteroidSettings
    from world_builder.terrain.workers import ChunkExecutor

    executor = ChunkExecutor(backend="inline", inline_budget=4)
    clock = {"t": 0.0}
    spec = FieldSpec(
        shape=Box((3000.0, 3000.0, 3000.0)),
        density=Density(10.0),
        sizes_m=Distribution.uniform(80.0, 150.0),
        shapes=ShapeSpec(prototype_count=2),
        spin=SpinSpec(Distribution.constant(0.3), spin_size_exponent=0.0),
        material=MaterialSpec(Distribution.constant(0.1)),
    )
    field = AsteroidField(
        window,
        spec,
        clock=lambda: clock["t"],
        settings=AsteroidSettings(max_lod=16, normal_size=64, texture_size=256),
        executor=executor,
    )
    for _ in range(10):
        field.update((0.0, 0.0, 0.0))
        if not field.loading:
            break
    assert not field.loading
    yield field, clock
    field.destroy()
    executor.shutdown()


def test_a_field_holds_its_budget_from_the_start_and_a_grown_table_keeps_its_rows(
    built_field,
):
    """Its slots are allocated for the held budget when built (each doubling
    copied the table: ~400 ms in one frame at ULTRA); a table made bigger
    later keeps the rows written, in the texture's BGRA order."""
    from world_builder.asteroids.field import _BGRA, initial_capacity

    field, _ = built_field
    budget = field.settings.held_budget
    assert field.population.capacity >= initial_capacity(budget) >= budget
    values = field._table_values.copy()
    rows = len(values)
    field._make_table(2 * field.population.capacity)
    assert np.array_equal(field._table_values[:rows], values)
    ram = np.frombuffer(bytes(field._table.get_ram_image()), np.float32)
    ram = ram.reshape(-1, values.shape[1])
    assert np.array_equal(ram[:rows], values[:, _BGRA])
    assert not ram[rows:].any()


def _look_at_rock(window, field):
    """Put the camera 4 radii in front of a rock, looking at it.

    :returns: the camera's position"""
    pop = field.population
    slot = int(np.flatnonzero(pop.live)[0])
    rock = pop.rocks[slot]
    camera = rock["centre"] - np.array([0.0, 4.0 * rock["radius"], 0.0])
    window.camera.set_pos(*camera)
    window.camera.look_at(*rock["centre"])
    return camera


def _frame(window, field, camera) -> np.ndarray:
    for _ in range(UPLOAD_FRAMES):
        field.update(camera, camera)
        window.graphicsEngine.render_frame()
    shot = window.win.get_screenshot()
    data = np.frombuffer(shot.get_ram_image_as("RGB"), dtype=np.uint8)
    return data.reshape(shot.get_y_size(), shot.get_x_size(), 3).astype(int)


UPLOAD_FRAMES = 5


def test_the_field_draws_its_rocks(window, built_field):
    field, _ = built_field
    window.set_background_color(0, 0, 0, 1)
    field.set_sun((0.0, -1.0, 0.3), (2.4, 2.25, 2.0), (0.03, 0.03, 0.035))
    camera = _look_at_rock(window, field)
    image = _frame(window, field, camera)
    centre = image[24:40, 24:40]
    assert centre.mean() > 10  # the rock, lit
    assert field.stats["drawn"] >= 1
    # its row on the GPU is the population's
    slot = int(np.flatnonzero(field.population.live)[0])
    np.testing.assert_allclose(
        field._table_values[slot], field.population.table_rows(np.array([slot]), 0.0)[0]
    )


def test_the_rocks_turn_with_the_given_clock_only(window, built_field):
    field, clock = built_field
    camera = _look_at_rock(window, field)
    clock["t"] = 0.0
    a = _frame(window, field, camera)
    b = _frame(window, field, camera)  # Panda's own clock moved on
    assert np.array_equal(a, b)
    clock["t"] = 3.0  # 0.9 rad later
    c = _frame(window, field, camera)
    assert not np.array_equal(a, c)
    clock["t"] = 0.0


def test_far_rocks_keep_their_textured_colour(window, built_field):
    """Past the texture distance a rock is drawn in its textures' mean
    colour: the colour its textures average to, not paler by its ice (the
    mean colours mixed by weight made rocks of 10 % ice 1.5 times brighter
    and grey)."""
    field, _ = built_field
    window.set_background_color(0, 0, 0, 1)
    field.set_sun((0.0, -1.0, 0.3), (2.4, 2.25, 2.0), (0.03, 0.03, 0.035))
    camera = _look_at_rock(window, field)
    try:
        field.root.set_shader_input("uDetailFar", 1.0e7)
        textured = _frame(window, field, camera)
        field.root.set_shader_input("uDetailFar", 1.0)
        flat = _frame(window, field, camera)
    finally:
        field.root.set_shader_input("uDetailFar", float(field.settings.detail_far))
    rock = (textured.sum(axis=2) > 0) & (flat.sum(axis=2) > 0)
    assert rock.sum() > 50
    a, b = textured[rock].mean(axis=0), flat[rock].mean(axis=0)
    np.testing.assert_allclose(b, a, rtol=0.15)
    assert b.std() > 3  # brown, not grey


def test_the_rocks_held_keep_to_their_budget(showbase):
    """Past the held budget, the windows keep only bigger rocks: the rocks
    held come down under it, the class limits with them (headless)."""
    from world_builder.asteroids.field import AsteroidField
    from world_builder.asteroids.settings import AsteroidSettings
    from world_builder.terrain.workers import ChunkExecutor

    executor = ChunkExecutor(backend="inline", inline_budget=8)
    spec = _small_field(shapes=ShapeSpec(prototype_count=2))
    settings = AsteroidSettings(
        max_lod=16, normal_size=64, texture_size=256, held_budget=20_000
    )
    field = AsteroidField(
        showbase, spec, clock=lambda: 0.0, settings=settings, executor=executor
    )
    try:
        for _ in range(10):
            field.update(np.zeros(3), cameras=[])
        unbounded = field.population.count
        limits = field.population.limits().copy()
        budget = unbounded // 3
        field.set_settings(replace(settings, held_budget=budget))
        # Each step as far as the count needs (the ranges' cube): a few
        # frames, not a 3 % step per shrink (hundreds); never far under it
        frames = 0
        while field.population.count > budget or field.population.shrinking:
            field.update(np.zeros(3), cameras=[])
            frames += 1
            assert frames < 60
        assert field.population.count > 0.4 * budget
        assert field.stats["held_pixels"] > settings.min_pixels
        assert np.all(field.population.limits() <= limits)
    finally:
        field.destroy()
        executor.shutdown()


def test_pbr_rocks_are_as_bright_as_the_gloss_lit_ones(window, built_field):
    """AsteroidSettings.pbr swaps the rocks' light for the ground's PBR BRDF
    (live, uPbr), in the same units: a rough rock keeps its brightness and
    colour, the specular aside."""
    field, _ = built_field
    window.set_background_color(0, 0, 0, 1)
    field.set_sun((0.0, -1.0, 0.3), (2.4, 2.25, 2.0), (0.03, 0.03, 0.035))
    camera = _look_at_rock(window, field)
    kept = field.settings
    try:
        field.set_settings(replace(kept, pbr=True))
        pbr = _frame(window, field, camera)
        field.set_settings(replace(kept, pbr=False))
        gloss = _frame(window, field, camera)
    finally:
        field.set_settings(kept)
    rock = (pbr.sum(axis=2) > 0) & (gloss.sum(axis=2) > 0)
    assert rock.sum() > 50
    a, b = pbr[rock].mean(axis=0), gloss[rock].mean(axis=0)
    np.testing.assert_allclose(a, b, rtol=0.1)
    assert not np.array_equal(pbr, gloss)  # the specular differs


def test_the_reach_is_the_largest_rock_at_the_smallest_size(showbase):
    """How far a field's rocks are drawn (the far plane reaches it): its
    largest rock at the settings' smallest size, but no farther than the
    field's far side (headless: 900 pixels over 40 degrees)."""
    from world_builder.asteroids.field import HEADLESS_PIXELS_PER_RADIAN, AsteroidField
    from world_builder.asteroids.settings import AsteroidSettings
    from world_builder.terrain.workers import ChunkExecutor

    executor = ChunkExecutor(backend="inline", inline_budget=8)
    settings = AsteroidSettings(min_pixels=2.0)
    field = AsteroidField(
        showbase,
        _small_field(),
        clock=lambda: 0.0,
        settings=settings,
        executor=executor,
    )
    try:
        cam = showbase.cam
        showbase.cam = None  # headless: the default scale
        try:
            drawn = 2.0 * 400.0 * HEADLESS_PIXELS_PER_RADIAN / 2.0
            far_away = np.array([1.0e9, 0.0, 0.0])
            assert field.reach(far_away) == pytest.approx(drawn)
            # Inside the 3 km box: its farthest corner, and the rock's size
            corner = np.linalg.norm([3000.0, 3000.0, 3000.0])
            assert field.reach(np.zeros(3)) == pytest.approx(corner + 400.0)
        finally:
            showbase.cam = cam
    finally:
        field.destroy()
        executor.shutdown()


# ── a field out of reach ────────────────────────────────────────────────────

#: Far outside the 3 km box: no rock can be in range from here.
FAR_AWAY = (1.0e7, 0.0, 0.0)


@pytest.fixture
def far_field(window):
    """A field of its own (the tests move its camera far away and back)."""
    from world_builder.asteroids.field import AsteroidField
    from world_builder.asteroids.settings import AsteroidSettings
    from world_builder.terrain.workers import ChunkExecutor

    executor = ChunkExecutor(backend="inline", inline_budget=4)
    spec = FieldSpec(
        shape=Box((3000.0, 3000.0, 3000.0)),
        density=Density(10.0),
        sizes_m=Distribution.uniform(80.0, 150.0),
        shapes=ShapeSpec(prototype_count=2),
        spin=SpinSpec(Distribution.constant(0.3), spin_size_exponent=0.0),
        material=MaterialSpec(Distribution.constant(0.1)),
    )
    field = AsteroidField(
        window,
        spec,
        clock=lambda: 0.0,
        settings=AsteroidSettings(max_lod=16, normal_size=64, texture_size=256),
        executor=executor,
    )
    for _ in range(10):
        field.update((0.0, 0.0, 0.0))
        if not field.loading:
            break
    assert not field.loading and field.population.count > 0
    yield field
    field.destroy()
    executor.shutdown()


def _leave(field, frames: int = 20) -> None:
    for _ in range(frames):
        field.update(FAR_AWAY, FAR_AWAY)


def test_a_far_field_skips_its_population(far_field, monkeypatch):
    """From far outside its reach, once its rocks are let go, a field's
    update does not walk its population (it cost ~1 ms a frame from the home
    planet for a ring 60,000 km away)."""
    _leave(far_field)
    assert far_field.population.count == 0
    assert far_field.out_of_reach and not far_field.loading
    calls = []

    def update(*args, **kwargs):
        calls.append(1)
        return np.empty(0, np.int64), np.empty(0, np.int64)

    monkeypatch.setattr(far_field.population, "update", update)
    far_field.update(FAR_AWAY, FAR_AWAY)
    assert calls == []
    assert far_field.stats["out_of_reach"]
    assert far_field.stats["drawn"] == 0


def test_a_field_out_of_reach_fills_again_on_return(far_field):
    """Coming back, the rocks are held again as from a cold start."""
    _leave(far_field)
    assert far_field.out_of_reach
    for _ in range(10):
        far_field.update((0.0, 0.0, 0.0))
        if not far_field.loading:
            break
    assert not far_field.out_of_reach
    assert far_field.population.count > 0 and not far_field.loading


def test_the_haze_still_updates_out_of_reach(far_field, monkeypatch):
    """The haze can be seen from afar: it follows the camera even while the
    rocks are skipped."""
    _leave(far_field)
    calls = []
    real = far_field.haze.update

    def update(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(far_field.haze, "update", update)
    far_field.update(FAR_AWAY, FAR_AWAY)
    assert calls == [1]


def test_the_rocks_get_the_materials_far_roughness_and_occlusion(built_field):
    """asteroid.frag shares terrain_material.glsl: its layers' mean
    roughness and occlusion (uMeanRoughAO) are bound on the field's root."""
    field, _ = built_field
    bound = field.root.get_shader_input("uMeanRoughAO")
    assert bound is not None and bound.get_name().get_name() == "uMeanRoughAO"


def test_the_haze_takes_every_rock_out_of_reach(far_field, monkeypatch):
    """While the rocks are skipped none is held: the haze is given no class
    limit (all of the field is haze), not the population's last windows,
    which stop following the pixel scale while skipped."""
    _leave(far_field)
    seen = []
    real = far_field.haze.update

    def update(camera, limits, *args, **kwargs):
        seen.append(np.array(limits, dtype=float))
        return real(camera, limits, *args, **kwargs)

    monkeypatch.setattr(far_field.haze, "update", update)
    far_field.update(FAR_AWAY, FAR_AWAY)
    assert far_field.stats["out_of_reach"]
    assert len(seen) == 1 and np.all(seen[0] == 0.0)
