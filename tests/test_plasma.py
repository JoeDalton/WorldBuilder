"""
Plasma bolts (world_builder.plasma, shaders/plasma_bolt.glsl): the noise and
glow twins, a bolt's shape and timeline, its ribbons, and the renderable's
lifetime.
"""

from pathlib import Path

import numpy as np
import pytest
from panda3d.core import NodePath

from world_builder.noise.hashing import hash_float
from world_builder.noise.perlin import bolt_fbm, bolt_noise_1d
from world_builder.plasma import (
    SHADER_PATH,
    BoltShape,
    BoltTimeline,
    PlasmaBolts,
    bolt_branches,
    bolt_glow,
    bolt_polyline,
    flash_glow,
    plasma_colour,
    ribbon_records,
)

SRC = Path(__file__).resolve().parent.parent / "src" / "world_builder"


def test_hash_in_unit_interval_and_stable():
    p = np.repeat(np.linspace(-500.0, 500.0, 2001)[:, None], 3, axis=1)
    h = hash_float(p)
    assert h.dtype == np.float32
    assert np.all((h >= 0.0) & (h < 1.0))
    np.testing.assert_array_equal(h, hash_float(p))
    # Not constant
    assert h.std() > 0.2


def test_noise_is_zero_on_the_lattice_and_bounded():
    lattice = np.arange(-20.0, 20.0)
    np.testing.assert_allclose(bolt_noise_1d(lattice), 0.0, atol=1e-6)
    x = np.linspace(-20.0, 20.0, 4001)
    n = bolt_noise_1d(x)
    assert np.all(np.abs(n) <= 1.0 + 1e-5)
    assert n.std() > 0.1


def test_fbm_time_moves_only_the_fine_octaves():
    x = np.linspace(0.0, 4.0, 200)
    still = bolt_fbm(x, 3, time=0.0)
    np.testing.assert_array_equal(
        still, bolt_fbm(x, 3, time=5.0)
    )  # three octaves: none drift
    assert not np.allclose(bolt_fbm(x, 6, time=0.0), bolt_fbm(x, 6, time=5.0))


def test_polyline_keeps_its_ends_and_strays_across():
    start, end = np.array([0.0, 0.0, 3000.0]), np.array([200.0, 0.0, 0.0])
    shape = BoltShape()
    points = bolt_polyline(start, end, shape, seed=3.0)
    np.testing.assert_allclose(points[0], start, atol=1e-9)
    np.testing.assert_allclose(points[-1], end, atol=1e-9)
    assert shape.min_points <= len(points) <= shape.max_points
    # Off the straight line, but not by more than a few displacements
    axis = (end - start) / np.linalg.norm(end - start)
    rel = points - start
    off = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    length = np.linalg.norm(end - start)
    assert off.max() > 0.005 * length
    assert off.max() < 6.0 * shape.displacement * length
    # A different seed, a different channel
    assert not np.allclose(points, bolt_polyline(start, end, shape, seed=4.0))


def test_branches_are_repeatable_and_fork_from_their_parent():
    start, end = np.zeros(3), np.array([0.0, 0.0, -3000.0])
    shape = BoltShape(branches=4, depth=2)
    a = bolt_branches(start, end, shape, seed=12)
    b = bolt_branches(start, end, shape, seed=12)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.points, y.points)
    trunk = a[0]
    assert trunk.width == 1.0 and trunk.brightness == 1.0
    np.testing.assert_allclose(trunk.arc[[0, -1]], [0.0, 1.0], atol=1e-9)
    for branch in a[1:]:
        assert branch.width < 1.0 and branch.brightness < 1.0
        assert np.all(np.diff(branch.arc) >= 0.0)
        # It starts on a point of some channel
        forks = np.concatenate([c.points for c in a if c is not branch])
        assert np.min(np.linalg.norm(forks - branch.points[0], axis=1)) < 1e-6


def test_timeline_descends_flares_and_fades():
    t = BoltTimeline()
    assert t.at(-0.01)[2] == 0.0
    assert t.at(t.duration + 0.01)[2] == 0.0
    progress = [t.at(a)[0] for a in np.linspace(0.0, 0.999 * t.descent, 20)]
    assert np.all(np.diff(progress) > 0.0) and progress[-1] < 1.0
    assert t.at(0.5 * t.descent)[2] == pytest.approx(t.leader_brightness)
    progress, width, brightness = t.at(t.descent + 0.5 * t.flare)
    assert progress == 1.0 and width == t.flare_width and brightness > 0.5
    # Each return stroke re-lights the channel
    for k in range(t.strokes):
        assert t.at(t.descent + k * t.stroke_gap + 1e-4)[2] > 0.95
    assert t.at(t.descent + t.stroke_gap - 1e-3)[2] < 0.5


def test_glows():
    assert bolt_glow(2.0, 2.0, 0.8) == pytest.approx(1.0)
    d = np.linspace(1.0, 100.0, 50)
    assert np.all(np.diff(bolt_glow(d, 1.0, 0.8)) < 0.0)
    assert np.all(np.diff(flash_glow(d * 100.0, 500.0, 3.2, 2.0)) <= 0.0)
    colour = plasma_colour(np.array([0.0, 50.0, 120.0]), 1.5, 0.8, 120.0)
    assert np.all(colour[0] >= 1.0)  # the white core
    np.testing.assert_allclose(colour[2], 0.0, atol=1e-12)  # nothing at reach
    assert colour[1, 2] > colour[1, 0]  # the halo is blue


def test_ribbons():
    branches = bolt_branches(
        np.zeros(3), np.array([0.0, 0.0, -2000.0]), BoltShape(), seed=1
    )
    records, indices = ribbon_records(branches)
    assert len(records) == 2 * sum(len(b.points) for b in branches)
    assert len(indices) == 6 * sum(len(b.points) - 1 for b in branches)
    assert indices.max() < len(records)
    np.testing.assert_array_equal(np.unique(records["bolt_ribbon"][:, 0]), [-1.0, 1.0])
    np.testing.assert_allclose(
        np.linalg.norm(records["bolt_along"], axis=1), 1.0, atol=1e-5
    )


def test_bolts_live_their_timeline():
    bolts = PlasmaBolts(NodePath("scene"), max_bolts=2)
    branches = bolt_branches(
        np.zeros(3), np.array([0.0, 0.0, -1000.0]), BoltShape(), seed=2
    )
    timeline = BoltTimeline()
    assert bolts.strike(branches, 10.0, timeline=timeline)
    assert bolts.strike(branches, 10.0, timeline=timeline)
    assert not bolts.strike(branches, 10.0, timeline=timeline)  # max_bolts
    bolts.update(10.0 + 0.5 * timeline.duration, origin=(1.0, 2.0, 3.0))
    assert bolts.active == 2
    bolts.update(10.0 + timeline.duration + 0.01)
    assert bolts.active == 0
    bolts.destroy()


def test_shader_sources():
    glsl = (SHADER_PATH / "plasma_bolt.glsl").read_text()
    assert "#ifndef PLASMA_BOLT_GLSL" in glsl
    assert '#pragma include "noise_1d.glsl"' in glsl
    glsl += (SHADER_PATH / "noise_1d.glsl").read_text()
    assert '#pragma include "hash_float.glsl"' in glsl
    glsl += (SHADER_PATH / "hash_float.glsl").read_text()
    for name in (
        "hashFloat",
        "boltNoise1D",
        "boltFbm",
        "boltGlow",
        "flashGlow",
        "plasmaColour",
    ):
        assert f" {name}(" in glsl
    frag = (SHADER_PATH / "plasma_bolt.frag").read_text()
    assert '#pragma include "cloud_cover.glsl"' in frag
    vert = (SHADER_PATH / "plasma_bolt.vert").read_text()
    for column in ("bolt_along", "bolt_ribbon", "bolt_branch"):
        assert f"in vec{3 if column == 'bolt_along' else 2} {column};" in vert
    # aces_inverse moved to display.glsl (displayAddLight uses it)
    display = (SRC / "shaders" / "display.glsl").read_text()
    sea = (SRC / "ocean" / "shaders" / "sea.glsl").read_text()
    assert "vec3 aces_inverse(vec3 display)" in display
    assert "vec3 aces_inverse(vec3 display)" not in sea
    assert "vec3 displayAddLight(" in display
