"""The star's prominences (world_builder.sky.prominences,
sky/shaders/prominences.glsl): their look, their lifecycle (each slot's
prominence rising, living, fading and replaced), their geometry (arches,
arcades, hedgerows, eruptions), their threads' density and the march along a
ray, each GLSL function read back against its NumPy twin."""

import math
from dataclasses import replace

import numpy as np
import pytest

from world_builder.config import from_config, to_config
from world_builder.sky import prominences as prom
from world_builder.sky.prominences import (
    PROMINENCE_MAX,
    ProminenceKind,
    ProminenceLook,
)

LOOK = ProminenceLook()


# ── the look ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"alive_count": PROMINENCE_MAX + 1}, "alive_count"),
        ({"alive_count": -1}, "alive_count"),
        ({"gain_display": -1.0}, "gain_display"),
        ({"colour": (1.0, -0.1, 0.0)}, "colour"),
        (
            {"single_loop_share": 0.0, "arcade_share": 0.0, "hedgerow_share": 0.0},
            "cannot all be 0",
        ),
        ({"eruption_share": 1.5}, "eruption_share"),
        ({"height_radii": (0.1, 0.05)}, "height_radii"),
        ({"span_heights": (0.0, 0.1)}, "span_heights"),
        ({"lifetime_s": (0.0, 10.0)}, "lifetime_s"),
        ({"arcade_loops": (0, 3)}, "arcade_loops"),
        ({"tube_radius_ratio": 0.0}, "tube_radius_ratio"),
        ({"seed": -1}, "seed"),
    ],
)
def test_a_bad_look_is_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        replace(LOOK, **kwargs)


def test_a_look_is_read_from_a_file():
    look = replace(
        LOOK, alive_count=4, height_radii=(0.02, 0.05), colour=(1.0, 0.3, 0.1)
    )
    assert from_config(ProminenceLook, to_config(look)) == look


# ── the lifecycle ────────────────────────────────────────────────────────────


def _feet(inst):
    """The arch's two feet: the arc's ends, its frame's points at +-phiF."""
    out = []
    for sign in (-1.0, 1.0):
        phi = sign * inst.foot_angle
        point = inst.centre + inst.radius * (
            math.sin(phi) * inst.axis + math.cos(phi) * inst.up
        )
        out.append(point)
    return out


def test_instances_are_as_many_as_the_count_and_deterministic():
    a = prom.instances(LOOK, 1234.5)
    b = prom.instances(LOOK, 1234.5)
    assert len(a) == LOOK.alive_count
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.pack(), y.pack())


def test_the_feet_are_on_the_surface_in_the_spot_latitudes():
    for t in np.linspace(0.0, 5e5, 40):
        for inst in prom.instances(LOOK, t):
            if inst.erupting:
                continue
            for foot in _feet(inst):
                assert np.linalg.norm(foot) == pytest.approx(1.0, abs=1e-6)
            latitude = math.degrees(math.asin(abs(inst.middle[2])))
            assert 5.0 - 1e-6 <= latitude <= 35.0 + 1e-6


def test_the_apex_is_at_its_height_once_grown():
    """Past its growth (30 % of its life), the arc's top is its drawn height
    over the surface, along its middle (its lean aside)."""
    look = replace(LOOK, eruption_share=0.0)
    seen = 0
    for t in np.linspace(0.0, 5e5, 60):
        for inst in prom.instances(look, t):
            if not 0.35 < inst.phase < 0.8:
                continue
            apex = inst.centre + inst.radius * inst.up
            top = np.linalg.norm(apex) - 1.0
            assert top == pytest.approx(inst.height * math.cos(inst.lean), rel=0.05)
            assert look.height_radii[0] * 0.9 <= inst.height <= look.height_radii[1]
            seen += 1
    assert seen > 20


def test_a_life_is_smooth_and_its_end_is_invisible():
    """Within a life the arc moves smoothly; its envelope is 0 where a slot
    changes to its next prominence (no pop)."""
    look = replace(LOOK, alive_count=3, lifetime_s=(600.0, 900.0))
    times = np.arange(0.0, 4000.0, 2.0)
    for slot in range(look.alive_count):
        rows = [prom.instances(look, t)[slot] for t in times]
        for a, b in zip(rows, rows[1:], strict=False):
            if a.generation != b.generation:
                assert a.envelope < 0.02 and b.envelope < 0.02
            else:
                assert abs(a.envelope - b.envelope) < 0.05
                apex_a = a.centre + a.radius * a.up
                apex_b = b.centre + b.radius * b.up
                assert np.linalg.norm(apex_a - apex_b) < 2e-3
        assert len({r.generation for r in rows}) >= 4


def test_the_kinds_follow_their_shares():
    look = replace(
        LOOK,
        alive_count=12,
        single_loop_share=0.5,
        arcade_share=0.3,
        hedgerow_share=0.2,
        eruption_share=0.0,
    )
    kinds = [
        inst.kind
        for t in np.linspace(0.0, 2e6, 400)
        for inst in prom.instances(look, t)
    ]
    shares = {k: kinds.count(k) / len(kinds) for k in ProminenceKind}
    assert shares[ProminenceKind.ARCH] == pytest.approx(0.5, abs=0.06)
    assert shares[ProminenceKind.ARCADE] == pytest.approx(0.3, abs=0.06)
    assert shares[ProminenceKind.HEDGEROW] == pytest.approx(0.2, abs=0.06)


def test_an_eruption_rises_swells_twists_and_fades():
    look = replace(
        LOOK,
        alive_count=1,
        single_loop_share=1.0,
        arcade_share=0.0,
        hedgerow_share=0.0,
        eruption_share=1.0,
    )
    life = prom.instances(look, 0.0)[0].lifetime_s
    start = prom.instances(look, 0.0)[0].start_s
    at = [prom.instances(look, start + p * life)[0] for p in (0.45, 0.6, 0.75, 0.9)]
    assert all(i.erupting for i in at)
    tops = [np.linalg.norm(i.centre + i.radius * i.up) for i in at]
    assert np.all(np.diff(tops) > 0.0)
    widths = [i.tube for i in at]
    assert np.all(np.diff(widths) > 0.0)
    assert at[0].twist == 0.0 and at[-1].twist > at[1].twist > 0.0
    assert at[-1].envelope < at[1].envelope


def test_the_packing_is_what_the_shader_reads():
    insts = prom.instances(LOOK, 100.0)
    packed = prom.pack(insts)
    assert packed.shape == (PROMINENCE_MAX * prom.PROMINENCE_VEC4S, 4)
    np.testing.assert_allclose(packed[0, :3], insts[0].centre)
    assert packed[0, 3] == pytest.approx(insts[0].radius)
    assert np.all(packed[len(insts) * prom.PROMINENCE_VEC4S :] == 0.0)


# ── the density ──────────────────────────────────────────────────────────────


def _one(kind, time=None, **kwargs):
    """A look of one prominence of *kind* (no eruption) and its instance in
    the middle of its life."""
    shares = {"single_loop_share": 0.0, "arcade_share": 0.0, "hedgerow_share": 0.0}
    shares[kind] = 1.0
    look = replace(LOOK, alive_count=1, eruption_share=0.0, **shares, **kwargs)
    first = prom.instances(look, 0.0)[0]
    t = first.start_s + 0.5 * first.lifetime_s if time is None else time
    return look, prom.instances(look, t)[0]


def _arc_point(inst, u, offset=(0.0, 0.0)):
    """The point at arc parameter u (0, 1: the feet), off the arc by
    (radially out, along the normal)."""
    phi = (2.0 * u - 1.0) * inst.foot_angle
    radial = math.sin(phi) * inst.axis + math.cos(phi) * inst.up
    return inst.centre + (inst.radius + offset[0]) * radial + offset[1] * inst.normal


def test_an_arch_is_a_tube_between_its_feet():
    look, inst = _one(
        "single_loop_share", thread_contrast=0.0
    )  # the tube, not its threads
    packed = inst.pack()
    on = np.array([_arc_point(inst, u) for u in (0.2, 0.5, 0.8)])
    dens, glow = prom.density(on, packed, 1e-7, look)
    assert np.all(dens > 0.0)
    off = np.array(
        [
            _arc_point(inst, 0.5, (3 * inst.tube, 0.0)),
            _arc_point(inst, 0.5, (0.0, 3 * inst.tube)),
        ]
    )
    assert np.all(prom.density(off, packed, 1e-7, look)[0] == 0.0)
    # brighter at the feet than at the top
    assert glow[0] > glow[1] and glow[2] > glow[1]


def test_an_arcade_has_its_loops_side_by_side():
    look, inst = _one("arcade_share", arcade_loops=(4, 4), thread_contrast=0.0)
    assert inst.loops == 4
    side = np.linspace(-4.0, 4.0, 801) * inst.spacing
    points = np.array([_arc_point(inst, 0.5, (0.0, s)) for s in side])
    dens = prom.density(points, inst.pack(), 1e-7, look)[0]
    inside = dens > 0.5 * dens.max()
    rises = np.count_nonzero(np.diff(inside.astype(int)) == 1)
    assert rises == 4


def test_a_hedgerow_fills_under_its_arc_only():
    look, inst = _one("hedgerow_share", thread_contrast=0.0)
    packed = inst.pack()
    top = _arc_point(inst, 0.5)
    under = 0.5 * (top + inst.middle)  # half way up, under the arc
    over = _arc_point(inst, 0.5, (2.0 * inst.tube, 0.0))
    aside = under + 3.0 * inst.tube * inst.normal
    dens = prom.density(np.array([under, over, aside]), packed, 1e-7, look)[0]
    assert dens[0] > 0.0 and dens[1] == 0.0 and dens[2] == 0.0


def test_threads_are_long_along_the_arc_and_thin_across():
    look, inst = _one("single_loop_share", thread_contrast=1.0)
    packed = inst.pack()
    step = 0.02 * inst.tube  # radii
    n = 200
    arc_length = 2.0 * inst.foot_angle * inst.radius
    u = 0.3 + np.arange(n) * step / arc_length
    along = prom.density(
        np.array([_arc_point(inst, x) for x in u]), packed, 1e-7, look
    )[0]
    across = prom.density(
        np.array(
            [_arc_point(inst, 0.3, (0.0, (i - n / 2) * step / 4)) for i in range(n)]
        ),
        packed,
        1e-7,
        look,
    )[0]
    rate_along = np.abs(np.diff(along)).mean() / step
    rate_across = np.abs(np.diff(across)).mean() / (step / 4)
    assert rate_across > 4.0 * rate_along


def test_the_flow_runs_down_toward_the_feet():
    """Later, the pattern along a leg is the earlier one moved toward the
    foot (its arc parameter smaller on the first leg)."""
    look, first = _one("single_loop_share", thread_contrast=1.0)
    t = first.start_s + 0.5 * first.lifetime_s
    a = prom.instances(look, t)[0]
    b = prom.instances(look, t + 10.0)[0]  # ~16 samples on
    u = np.linspace(0.05, 0.4, 400)
    pa = prom.density(np.array([_arc_point(a, x) for x in u]), a.pack(), 1e-7, look)[0]
    pb = prom.density(np.array([_arc_point(a, x) for x in u]), b.pack(), 1e-7, look)[0]
    pa, pb = pa - pa.mean(), pb - pb.mean()
    lags = range(-60, 61)
    corr = [float(np.dot(pa[60 + k : 340 + k], pb[60:340])) for k in lags]
    best = list(lags)[int(np.argmax(corr))]
    assert best > 0  # what was at u is now at u - lag: toward the foot


def test_a_wide_pixel_keeps_the_tube_s_column():
    """Far away (a pixel wider than the tube) the tube is widened to it and
    thinned as much: its column kept (no shimmer); and its threads fade to
    their mean (none left to alias)."""
    smooth, inst = _one("single_loop_share", thread_contrast=0.0)
    packed = inst.pack()
    through = np.linspace(-4.0, 4.0, 4001) * inst.tube
    dx = through[1] - through[0]
    for u in (0.3, 0.5):
        points = np.array([_arc_point(inst, u, (r, 0.0)) for r in through])
        near = prom.density(points, packed, 1e-7, smooth)[0].sum() * dx
        far = prom.density(points, packed, 2.0 * inst.tube, smooth)[0].sum() * dx
        assert far == pytest.approx(near, rel=0.05)
    look = replace(smooth, thread_contrast=1.0)
    along = np.array([_arc_point(inst, u) for u in np.linspace(0.2, 0.8, 200)])
    near = prom.density(along, packed, 1e-7, look)[0]
    far = prom.density(along, packed, 2.0 * inst.tube, look)[0]
    assert near.std() > 0.2 * near.mean()  # threads near
    assert far.std() < 0.05 * far.mean()  # their mean far away


# ── the march ────────────────────────────────────────────────────────────────


def _through(inst, u=0.5, distance=3.0, off=(0.0, 0.0)):
    """A ray from *distance* radii away along the normal, through the arc at
    u (or off it): (o, d)."""
    target = _arc_point(inst, u, off)
    o = target + distance * inst.normal
    return o, -inst.normal


def test_a_ray_through_an_arch_gathers_light_and_is_dimmed():
    look, inst = _one("single_loop_share")
    packed = prom.pack([inst])
    o, d = _through(inst)
    light, transmittance = prom.along(o, d, 1e9, 1e-4, packed, 1, look, 12)
    assert light > 0.0 and transmittance < 1.0
    o, d = _through(inst, off=(5.0 * inst.tube, 0.0))
    assert prom.along(o, d, 1e9, 1e-4, packed, 1, look, 12) == (0.0, 1.0)
    # no steps (the LOW quality): none
    o, d = _through(inst)
    assert prom.along(o, d, 1e9, 1e-4, packed, 1, look, 0) == (0.0, 1.0)


def test_a_camera_inside_an_arch_sees_it_and_the_surface_stops_rays():
    look, inst = _one(
        "single_loop_share", thread_contrast=0.0
    )  # not between two threads
    packed = prom.pack([inst])
    o = _arc_point(inst, 0.5)  # inside the tube
    d = inst.normal
    light, _ = prom.along(o, d, 1e9, 1e-4, packed, 1, look, 12)
    assert light > 0.0
    # a ray from far, through the arch toward the star, stopped before it
    o, d = _through(inst, distance=3.0)
    t_arch = 3.0
    full = prom.along(o, d, 1e9, 1e-4, packed, 1, look, 12)[0]
    stopped = prom.along(o, d, t_arch - 3.0 * inst.tube, 1e-4, packed, 1, look, 12)[0]
    assert stopped == 0.0 and full > 0.0


# ── the shader against its twins ─────────────────────────────────────────────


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


def _gpu(window, tmp_path, expression, rows, look, insts, prelude=""):
    from test_atmosphere_tables import _evaluate

    from world_builder.atmosphere import Atmospheres
    from world_builder.sky.sun import SHADER_PATH

    def bind(node):
        prom.ProminenceInputs(node).set(look, insts)

    text = f'#pragma include "{SHADER_PATH}/prominences.glsl"\n' + prelude
    return _evaluate(window, tmp_path, Atmospheres(), expression, rows, text, bind)


@pytest.mark.parametrize(
    "kind", ["single_loop_share", "arcade_share", "hedgerow_share"]
)
def test_the_shader_s_density_is_the_twin(window, tmp_path, kind):
    look, inst = _one(kind)
    rng = np.random.default_rng(3)
    points = []
    for _ in range(256):
        u = rng.uniform(0.05, 0.95)
        off = rng.normal(size=2) * inst.tube
        if kind == "hedgerow_share":
            off = (-rng.uniform(0.0, 0.5) * inst.sagitta, rng.normal() * inst.tube)
        points.append(_arc_point(inst, u, off))
    points = np.array(points)
    footprint = rng.choice([1e-7, 0.3 * inst.tube, 3.0 * inst.tube], size=256)
    rows = np.concatenate([points, footprint[:, None]], axis=1)
    got = _gpu(
        window,
        tmp_path,
        "vec3(prominenceDensity(0, q.xyz, q.w), 0.0)",
        rows,
        look,
        [inst],
    )
    dens, glow = (
        np.array(v)
        for v in zip(
            *(
                prom.density(p, inst.pack(), f, look)
                for p, f in zip(points, footprint, strict=True)
            ),
            strict=True,
        )
    )
    assert dens.max() > 0.1
    # the 8-bit noise filtered on the GPU, through the threads' step
    np.testing.assert_allclose(got[:, 0], dens, atol=0.06)
    assert np.mean(np.abs(got[:, 0] - dens) < 0.01) > 0.9
    np.testing.assert_allclose(got[:, 1], glow, atol=1e-4)


def test_the_shader_s_march_is_the_twin(window, tmp_path):
    look = replace(LOOK, alive_count=6)
    first = prom.instances(look, 0.0)[0]
    insts = prom.instances(look, first.start_s + 0.5 * first.lifetime_s)
    packed = prom.pack(insts)
    rays = []
    for inst in insts:
        if inst.envelope <= 0.0:
            continue
        for u, off in ((0.5, (0.0, 0.0)), (0.25, (0.5 * inst.tube, 0.0))):
            rays.append(_through(inst, u, 2.0, off))
        rays.append((_arc_point(inst, 0.5), inst.normal))  # from inside
    rows = np.array([[*o, 0.0] for o, _ in rays])
    got = []
    for (o, d), row in zip(rays, rows, strict=True):
        x, y, z = (float(v) for v in d)
        prelude = f"const vec3 D = vec3({x!r}, {y!r}, {z!r});\n"
        value = _gpu(
            window,
            tmp_path,
            "vec3(prominencesAlong(q.xyz, D, 1e9, 2e-4, 12), 0.0)",
            row[None],
            look,
            insts,
            prelude,
        )
        got.append(value[0, :2])
    got = np.array(got)
    want = np.array(
        [prom.along(o, d, 1e9, 2e-4, packed, len(insts), look, 12) for o, d in rays]
    )
    assert want[:, 0].max() > 0.0
    np.testing.assert_allclose(got[:, 0], want[:, 0], rtol=0.08, atol=2e-4)
    np.testing.assert_allclose(got[:, 1], want[:, 1], rtol=0.03, atol=1e-3)


def test_the_sun_sees_them_in_front_of_its_disc_and_not_behind(window, tmp_path):
    """sunProminencesAlong (sun_surface.glsl): a ray to the disc meets a
    loop in front of the surface, and stops at the surface before one behind
    it (the twin along the same ray, stopped where it hits)."""
    from panda3d.core import LMatrix4f, LVecBase3f, LVecBase4f

    from world_builder.sky.sun import SHADER_PATH

    look, inst = _one("single_loop_share")
    top = _arc_point(inst, 0.5)
    distance = 4.0
    rows, rays = [], []
    for side in (1.0, -1.0):  # the camera over the loop, then behind the star
        camera = side * distance * inst.middle
        d = top - camera
        d /= np.linalg.norm(d)
        toward = -camera / distance
        rows.append([*d, 0.0])
        rays.append((camera, d, toward))

    def check(row, ray):
        camera, d, toward = ray

        def bind(node):
            prom.ProminenceInputs(node).set(look, [inst])
            node.set_shader_inputs(
                uSunDisc=LVecBase4f(*toward, distance),
                uSunFrame=LMatrix4f.ident_mat(),
                uSunPixelAngle=1e-4,
                uPromColour=LVecBase3f(1.0, 1.0, 1.0),
                uPromSteps=12,
            )

        from test_atmosphere_tables import _evaluate

        from world_builder.atmosphere import Atmospheres

        prelude = f'#pragma include "{SHADER_PATH}/sun_surface.glsl"\n'
        expression = (
            "sunProminencesAlong(q.xyz, sunDiscAlong(q.xyz, uSunDisc.xyz, uSunDisc.w, "
            "uSunPixelAngle)).xyw"
        )
        return _evaluate(
            window, tmp_path, Atmospheres(), expression, np.array([row]), prelude, bind
        )[0]

    front = check(rows[0], rays[0])
    behind = check(rows[1], rays[1])
    camera, d, _ = rays[0]
    tc = float(-(camera @ d))
    h = float(np.linalg.norm(camera + d * tc))
    hit = tc - math.sqrt(1.0 - h * h)  # the surface, where the ray stops
    want = prom.along(camera, d, hit, 1e-4, prom.pack([inst]), 1, look, 12)
    assert front[0] == pytest.approx(want[0], rel=0.08) and front[0] > 0.0
    assert front[2] == pytest.approx(want[1], abs=0.02)
    assert behind[0] == 0.0 and behind[2] == 1.0


def test_the_inputs_move_the_flow_each_frame_and_remake_the_rest_seldom():
    from panda3d.core import NodePath

    look, inst = _one("single_loop_share")
    t = inst.start_s + 0.5 * inst.lifetime_s
    inputs = prom.ProminenceInputs(NodePath("x"))
    inputs.update(look, t)
    inputs.update(look, t + 0.1)  # a frame later: the flow only
    want = prom.instances(look, t + 0.1)[0]
    flow = inputs._array[6]
    assert flow[0] == pytest.approx(want.flow, abs=1e-4)
    assert inputs._array[0][3] == pytest.approx(prom.instances(look, t)[0].radius)
    inputs.update(look, t + 0.5)  # past the refresh: made again
    assert inputs._array[0][3] == pytest.approx(
        prom.instances(look, t + 0.5)[0].radius, rel=1e-6
    )
