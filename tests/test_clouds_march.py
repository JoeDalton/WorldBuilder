"""
Unit tests for the raymarched clouds (world_builder.clouds.march): the
NumPy mirror of the shader's geometry (the slab's segments, the steps and
their compositing), the constants the shader shares with Python, and the
march as PlanetClouds' volume. The shader itself needs a window (see
scripts/cloud_bench.py).
"""

import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from cloud_fixtures import TEST_FIELD, convective_only

from world_builder.clouds.cloud import PRESETS, CloudSettings, CloudType
from world_builder.clouds.field_setup import _noise
from world_builder.clouds.march import (
    BLOCKS,
    DEPTH_SHARPNESS,
    MIN_STEP_FEATURE,
    MIN_WEIGHT,
    MOVING_WEIGHTS,
    OPAQUE,
    SEGMENT_SAMPLES,
    STEP_GROWTH,
    VIEW_EXTINCTION_SCALE,
    CloudMarch,
    bayer_offset,
    block_of,
    block_order,
    depth_weight,
    far_gain,
    march_ray,
    march_steps,
    march_transmittance,
    min_step,
    opaque_residual,
    slab_segments,
    sphere_interval,
    step_scale,
    step_scales,
    visit_of,
)
from world_builder.clouds.noise import (
    DETAIL_LEVELS,
    NOISE_FEATURE,
    density_on_sphere,
    fbm_sigma,
    sphere_column_peaks,
    with_threshold,
)
from world_builder.clouds.planet import PlanetClouds
from world_builder.clouds.weather import WeatherSpec, coverage_to_shift, shift_table
from world_builder.quality import QualityLevel
from world_builder.terrain.workers import ChunkExecutor
from world_builder.world_file import load_planet

R = 600e3
SLAB = (2200.0, 1000.0)
SHADER = (
    Path(__file__).parent.parent / "src/world_builder/clouds/shaders/cloud_march.glsl"
)
UP = np.array([0.0, 0.0, 1.0])


def _ray(altitude: float, elevation: float) -> tuple[np.ndarray, np.ndarray]:
    """A camera *altitude* above the north pole looking *elevation* degrees
    above its horizon."""
    e = math.radians(elevation)
    return UP * (R + altitude), np.array([math.cos(e), 0.0, math.sin(e)])


def _length(segments: np.ndarray) -> float:
    return float(np.clip(segments[:, 1] - segments[:, 0], 0.0, None).sum())


def _nonempty(segments: np.ndarray) -> np.ndarray:
    return np.array([s for s in segments if s[1] > s[0]])


# ── The slab's segments ──────────────────────────────────────────────────────


def test_sphere_interval_bounds_the_points_inside():
    rng = np.random.default_rng(1)
    origin = UP * (R + 3000.0)
    for _ in range(50):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        t0, t1 = sphere_interval(origin, d, R + 2500.0)
        ts = np.linspace(-1e5, 1e5, 20001)
        inside = np.linalg.norm(origin + ts[:, None] * d, axis=1) < R + 2500.0
        if t0 >= t1:
            assert not inside.any()
        else:
            assert inside[(ts > t0 + 20) & (ts < t1 - 20)].all()
            assert not inside[(ts < t0 - 20) | (ts > t1 + 20)].any()


def test_a_ray_from_below_crosses_the_slab_once():
    origin, d = _ray(300.0, 90.0)
    segments = _nonempty(slab_segments(origin, d, R, SLAB))
    assert len(segments) == 1
    assert segments[0] == pytest.approx([1900.0, 2900.0], abs=0.01)


def test_a_ray_from_inside_starts_at_the_camera():
    origin, d = _ray(2700.0, 0.0)
    segments = _nonempty(slab_segments(origin, d, R, SLAB))
    # Out through the top, at the horizontal distance to a sphere 500 m up
    top = math.sqrt((R + 3200.0) ** 2 - (R + 2700.0) ** 2)
    assert segments == pytest.approx(np.array([[0.0, top]]), rel=1e-6)


def test_a_ray_from_above_stops_at_the_base_looking_down():
    origin, d = _ray(5000.0, -90.0)
    segments = _nonempty(slab_segments(origin, d, R, SLAB))
    # It meets the planet: nothing behind the slab's underside
    assert segments == pytest.approx(np.array([[1800.0, 2800.0]]), abs=0.01)


def test_a_ray_skimming_under_the_slab_comes_back_into_it():
    # From inside the slab, a little down: it leaves through the base, passes
    # above the ground, and climbs back in far away.
    origin, d = _ray(2700.0, -3.0)
    (a0, a1), (b0, b1) = _nonempty(slab_segments(origin, d, R, SLAB))
    assert a0 == 0.0
    assert 0.0 < a1 < b0 < b1


def test_the_scene_clips_the_segments():
    origin, d = _ray(300.0, 90.0)
    assert _length(slab_segments(origin, d, R, SLAB, t_end=2400.0)) == pytest.approx(
        500.0, abs=0.01
    )
    assert _length(slab_segments(origin, d, R, SLAB, t_end=1000.0)) == 0.0
    # The far range starts at its near plane
    assert _length(slab_segments(origin, d, R, SLAB, t_start=2500.0)) == pytest.approx(
        400.0, abs=0.01
    )


# ── The steps ────────────────────────────────────────────────────────────────


def test_the_shortest_step_is_a_share_of_the_finest_feature():
    field = TEST_FIELD
    finest = NOISE_FEATURE / (field.noise_scale[0] * field.octave_scales[-1])
    assert min_step(field) == pytest.approx(MIN_STEP_FEATURE * finest)


def test_every_sample_reads_the_weather_with_or_without_genera():
    """Read once a kilometre (the fair-weather march's), each read of the
    weather was a step in the clouds' sun depth and sky reach: horizontal
    bands across every cloud seen level. The stretch is shorter than any
    step, and the same with or without genera."""
    import world_builder.clouds.march as march

    for cloud_type in CloudType:
        assert march.WEATHER_STRETCH < min_step(PRESETS[cloud_type].field)
    assert not hasattr(march, "WEATHER_STRETCH_GENERA")
    source = Path(march.__file__).read_text()
    assert '"uWeatherStretch": WEATHER_STRETCH,' in source


@pytest.mark.parametrize(
    "altitude,elevation", [(300, 90), (300, 3), (2700, 0), (5000, -20)]
)
def test_the_steps_cover_the_segments_within_the_budget(altitude, elevation):
    origin, d = _ray(altitude, elevation)
    segments = slab_segments(origin, d, R, SLAB)
    for budget in (24, 64, 96):
        t, dt = march_steps(segments, 50.0, STEP_GROWTH, budget)
        assert len(t) <= budget + 8
        assert dt.sum() == pytest.approx(_length(segments), rel=1e-6)


def test_the_steps_lengthen_with_distance_only_beyond_the_knee():
    t, dt = march_steps(np.array([[0.0, 200e3], [1.0, -1.0]]), 50.0, 0.01, 10**6)
    assert dt[t < 4000.0] == pytest.approx(50.0)
    far = t > 10e3
    far[-1] = False  # the last step ends with the segment
    assert np.all(dt[far] >= 0.01 * (t[far] - dt[far]) * 0.999)


def test_a_ray_that_fits_is_not_stretched():
    segments = np.array([[0.0, 1000.0], [1.0, -1.0]])
    assert step_scale(segments, 50.0, 0.01, 64) == 1.0
    assert step_scale(segments, 50.0, 0.01, 10) > 1.0


def test_each_depth_range_has_the_budget():
    """One march over both ranges: a long far stretch does not lengthen the
    near range's steps (each range fits its own budget, as when each had a
    march of its own)."""
    split = 2000.0
    segments = np.array([[0.0, 150e3], [1.0, -1.0]])
    near, far = step_scales(segments, 50.0, 0.01, 64, split)
    assert near == 1.0  # 2 km of 50 m steps fit 64
    assert far > 1.0
    # One budget for the whole ray would stretch the near steps too
    assert step_scale(segments, 50.0, 0.01, 64) > 1.0
    t, dt = march_steps(segments, 50.0, 0.01, 64, split=split)
    assert dt[t < split - 50.0] == pytest.approx(50.0)
    assert np.sum(t < split) <= 64 + 1
    assert np.sum(t >= split) <= 64 + 8
    assert len(t) <= 2 * 64 + 8


def test_a_short_segment_still_takes_its_fewest_samples():
    # From orbit, the slab is a sliver of a ray thousands of km long
    origin, d = _ray(2 * R, -90.0)
    segments = slab_segments(origin, d, R, SLAB)
    t, dt = march_steps(segments, 50.0, 0.5, 64)
    assert len(t) >= SEGMENT_SAMPLES
    assert dt.max() <= (segments[0, 1] - segments[0, 0]) / SEGMENT_SAMPLES + 1e-6


# ── Compositing ──────────────────────────────────────────────────────────────


def test_an_empty_ray_lets_everything_through():
    transmittance, weights = march_transmittance(np.zeros(5), np.full(5, 10.0))
    assert transmittance == 1.0
    assert weights.sum() == 0.0


def test_the_weights_and_the_transmittance_share_the_pixel():
    rng = np.random.default_rng(2)
    extinction = rng.uniform(0.0, 0.02, 40)
    transmittance, weights = march_transmittance(extinction, np.full(40, 50.0))
    assert weights.sum() + transmittance == pytest.approx(1.0)


def test_a_uniform_medium_is_exact_at_any_step():
    # exp2 of the summed depth, whatever the steps: the integration is
    # energy-conserving (each step's alpha, not depth times length)
    for n in (3, 17, 200):
        transmittance, _ = march_transmittance(np.full(n, 0.004), np.full(n, 600.0 / n))
        assert transmittance == pytest.approx(2.0**-2.4)


def test_a_dense_cloud_stops_the_march_early_and_counts_opaque():
    segments = np.array([[0.0, 6000.0]])
    thin, thin_samples = march_ray(segments, 50.0, STEP_GROWTH, 64, lambda t: 0.0002)
    dense, dense_samples = march_ray(segments, 50.0, STEP_GROWTH, 64, lambda t: 0.05)
    assert dense == 0.0  # opaque: the pixel takes the cloud's alpha as 1
    assert dense_samples < thin_samples / 3
    assert 0.0 < thin < 1.0
    # Clear air takes every step and lets everything through
    clear, _ = march_ray(segments, 50.0, STEP_GROWTH, 64, lambda t: 0.0)
    assert clear == 1.0


def test_stopping_at_opaque_and_the_longer_steps_keep_the_integral():
    # The shader's early stop and its deepening steps against the fine
    # integral of media from thin to dense: the pixel's alpha within a few %
    segments = np.array([[500.0, 3500.0]])
    for sigma in (0.0002, 0.0006, 0.002, 0.01):
        t, dt = march_steps(segments, 50.0, STEP_GROWTH, 4096)
        reference = march_transmittance(np.full(len(t), sigma), dt)[0]
        mean = np.mean(
            [
                march_ray(segments, 50.0, STEP_GROWTH, 64, lambda t: sigma, j)[0]
                for j in (0.125, 0.375, 0.625, 0.875)
            ]
        )
        assert abs((1.0 - mean) - (1.0 - reference)) < 0.06


def test_the_shader_shares_the_opaque_cutoff():
    text = SHADER.read_text()
    assert float(re.search(r"OPAQUE = ([\d.]+);", text).group(1)) == OPAQUE
    assert "transmittance > OPAQUE" in text


def test_the_opaque_cutoff_leaves_no_step_in_a_thin_sheets_alpha():
    # A thin sheet seen at a grazing angle crosses the cutoff gradually
    # across the view: snapped from 1 - OPAQUE to 1 there, its alpha drew a
    # contour across the altostratus (clouds.md, "The recipe genera"). The
    # residual eases to 0 over [OPAQUE, 2 OPAQUE], value and slope matching.
    assert opaque_residual(OPAQUE) == 0.0
    assert opaque_residual(OPAQUE / 2) == 0.0
    for t in (2 * OPAQUE, 0.1, 0.5, 1.0):
        assert opaque_residual(t) == pytest.approx(t)
    eps = 1e-6
    slope = (opaque_residual(2 * OPAQUE + eps) - opaque_residual(2 * OPAQUE - eps)) / (
        2 * eps
    )
    assert slope == pytest.approx(1.0, abs=1e-3)
    # A sheet thickening across the view: its alpha has no jump at the cutoff
    t = np.linspace(0.02, 0.12, 2001)
    alpha = 1.0 - np.array([opaque_residual(v) for v in t])
    assert np.all(np.diff(alpha) <= 1e-12)  # monotonic in the light let through
    assert np.max(np.abs(np.diff(alpha))) < 2e-4  # no step (the snap was 0.04)


def test_the_shader_eases_the_opaque_cutoff():
    text = SHADER.read_text()
    assert "opaqueResidual(transmittance)" in text
    assert "transmittance <= OPAQUE ? 1.0" not in text


def test_a_ray_reports_the_eased_residual():
    segments = np.array([[0.0, 3000.0]])
    # Optical depth (log2) 4.32: transmittance ~ 0.05, inside the ease
    left, _ = march_ray(segments, 50.0, STEP_GROWTH, 4096, lambda t: 4.32 / 3000.0)
    assert 0.0 < left < 0.05
    assert left == pytest.approx(opaque_residual(2.0**-4.32), rel=0.05)


def test_the_steps_do_not_lengthen_as_the_light_is_spent():
    # A step's length from the light already spent made the steps' grid
    # depend on what the samples found: the visits' jitter no longer averaged
    # its contours away (bands on a tower's face, behind a veil most).
    text = SHADER.read_text()
    step = re.search(r"float dt = (.*);", text).group(1)
    assert "transmittance" not in step
    # The CPU twin: a medium that thickens past 2 km takes the same steps
    # up to there as clear air (a step's length is its distance's alone).
    segments = np.array([[0.0, 6000.0]])
    taken = {}
    for name, sigma in (("clear", 0.0), ("veil", 0.0003)):
        seen = []

        def extinction(t, sigma=sigma, seen=seen):
            seen.append(t)
            return sigma if t < 2000.0 else 0.0

        march_ray(segments, 50.0, STEP_GROWTH, 64, extinction)
        taken[name] = [t for t in seen if t < 2000.0]
    assert taken["veil"] == taken["clear"]


@pytest.mark.parametrize(
    "name",
    [
        "cloud_march.glsl",
        "cloud.frag",
        "cloud_deck.vert",
    ],
)
def test_no_cloud_draws_air_in_front_of_itself(name):
    # The air's extinction and in-scatter turned clouds yellow at grazing
    # angles, at the horizon and in the reflection, even at noon (#50)
    text = (SHADER.parent / name).read_text()
    assert "atmosphereAlong(" not in text
    assert "applyAtmospheres(" not in text
    assert "vAtmo" not in text


def test_the_billows_share_the_columns_noise_in_one_evaluation():
    # marchDensity reads the field once (cloudColumnAt) and then only the
    # billows' own noise, not the whole density again per threshold
    text = SHADER.read_text()
    start = text.index("float marchDensity(")
    body = text[start : text.index("\n}\n", start)]
    assert body.count("cloudColumnAt(") == 1
    assert "cloudDensityAt(" not in body


def test_the_resolve_leaves_clear_sky_alone():
    # The resolve returns early where the samples of its window around and the
    # history hold no cloud: over the whole window (the four nearest alone
    # flipped a cloud's edge between this and the full resolve as the offset
    # moved), on the samples' alpha alone, before their distances, the depth
    # weights, the history's reprojection and the clamp (most of the pass's
    # cost on clear pixels).
    text = (SHADER.parent / "cloud_resolve.frag").read_text()
    main = text[text.index("void main") :]
    clear = main.index("if (anyCloud <= 0.0")
    assert "return;" in main[clear : clear + 500]
    assert main.index("dot(d, d) < STATS_REACH * STATS_REACH") < clear
    assert clear < main.index("sceneDistance(pixel)") < main.index("tapKm")
    assert clear < main.index("vec4 sigma")


def test_the_resolve_depth_weight_has_no_transcendental():
    # exp(-6 |ln(a / b)|) is (min / max)^6: the same weight, 12 exp and log a
    # pixel fewer.
    text = (SHADER.parent / "cloud_resolve.frag").read_text()
    body = text[text.index("float depthWeight") :]
    body = body[: body.index("\n}\n")]
    assert "exp(" not in body and "log(" not in body
    for a, b in ((1.0, 1.1), (5.0, 3.5), (0.05, 2.0), (1e9, 30.0)):
        a, b = max(a, 0.1), max(b, 0.1)
        assert (min(a, b) / max(a, b)) ** 6 == pytest.approx(
            math.exp(-6.0 * abs(math.log(a / b)))
        )


def test_the_history_distance_keeps_within_the_fresh_samples():
    # Mixed like the colour, the distance lagged the samples: flying forward
    # it moved the history from too far (small clouds lost in a descent).
    text = (SHADER.parent / "cloud_resolve.frag").read_text()
    assert text.count("historyKm.r = clamp(historyKm.r, kmLo, kmHi)") == 2


def test_the_composite_is_no_farther_than_the_scene():
    # The march stops at the scene: the composite's depth is cut there, not
    # left at the lagging resolved distance (flying forward it put the clouds
    # behind the ground under them, and the depth test cut them).
    text = (SHADER.parent / "cloud_composite.frag").read_text()
    assert "depth = depthNoFartherThan(depth, scene);" in text


@pytest.fixture(scope="module")
def field():
    raw = replace(TEST_FIELD, slab=SLAB)
    peaks = sphere_column_peaks(_noise(7), raw, R)
    return with_threshold(raw, peaks, fbm_sigma(_noise(7), raw)), peaks


def test_the_march_converges_on_the_fine_integral(field):
    field, peaks = field
    table = shift_table(peaks, field.threshold[0])
    cube = np.full((6, 4, 4), coverage_to_shift(0.5, table), dtype=np.float32)
    rng = np.random.default_rng(3)
    errors = []
    for _ in range(40):
        lon = rng.uniform(0, 2 * math.pi)
        origin = np.array([math.cos(lon), math.sin(lon), 0.0]) * (R + 1300.0)
        up = origin / np.linalg.norm(origin)
        side = np.cross(up, [0.0, 0.0, 1.0])
        e = math.radians(rng.uniform(20.0, 90.0))
        d = math.cos(e) * side / np.linalg.norm(side) + math.sin(e) * up
        segments = slab_segments(origin, d, R, SLAB)

        def transmittance(budget, jitter=0.5):
            t, dt = march_steps(segments, 50.0, STEP_GROWTH, budget, jitter)
            points = origin + t[:, None] * d
            density = density_on_sphere(_noise(7), cube, field, points, R)
            return march_transmittance(field.density * density, dt)[0]

        reference = transmittance(4096)
        # The shader's jitter: a pixel's estimate is unbiased over it
        mean = np.mean([transmittance(64, j) for j in (0.125, 0.375, 0.625, 0.875)])
        errors.append(abs(mean - reference))
    assert np.mean(errors) < 0.03
    assert np.max(errors) < 0.15


# ── The shader and Python agree ──────────────────────────────────────────────


def test_the_shader_shares_the_layer_count_and_the_feature_size():
    text = SHADER.read_text()
    assert "const int MAX_MARCH_LAYERS = DETAIL_LEVELS;" in text
    field = (SHADER.parent / "cloud_field.glsl").read_text()
    levels = int(re.search(r"DETAIL_LEVELS = (\d+);", field).group(1))
    assert levels == DETAIL_LEVELS
    units = float(re.search(r"NOISE_FEATURE_UNITS = ([\d.]+);", text).group(1))
    assert units == NOISE_FEATURE
    fewest = float(re.search(r"SEGMENT_SAMPLES = ([\d.]+);", text).group(1))
    assert fewest == SEGMENT_SAMPLES


# ── Settings and the volume ──────────────────────────────────────────────────


def test_the_presets_trade_steps_and_resolution():
    levels = [CloudSettings.preset(level) for level in QualityLevel]
    steps = [s.march_steps for s in levels]
    assert steps == sorted(steps)


@pytest.fixture
def executor():
    made = ChunkExecutor(backend="inline", inline_budget=64)
    yield made
    made.shutdown()


def _clouds(showbase, executor):
    return PlanetClouds(
        showbase.render,
        R,
        executor,
        altitude_m=2200.0,
        settings=CloudSettings(octave_bands=2),
        genera=convective_only(WeatherSpec(load_planet("forest"), seed=11)),
    )


def test_the_volume_is_a_march(showbase, executor):
    clouds = _clouds(showbase, executor)
    try:
        assert isinstance(clouds.volume, CloudMarch)
        assert clouds.volume.root.get_parent() == clouds.root
    finally:
        clouds.remove()


def test_the_clouds_state_reaches_the_march(showbase, executor):
    clouds = _clouds(showbase, executor)
    try:
        clouds.set_sun((0.0, 2.0, 0.0))
        clouds.set_sky_light(0.2)
        clouds.set_debug(1)
        assert tuple(clouds.volume._sun[0]) == pytest.approx((0.0, 1.0, 0.0))
        assert clouds.volume._inputs["skyStrength"] == 0.2
        assert clouds.volume._inputs["uCloudDebug"] == 1
    finally:
        clouds.remove()


def test_the_march_packs_a_layer_per_shell_and_the_far_one(showbase, executor):
    clouds = _clouds(showbase, executor)
    try:
        march = clouds.volume
        assert march._layers_used == 3
        # The deck's own entry, after the genera's
        from world_builder.clouds.noise import DECK_LAYER, MAX_GENERA

        assert march._inputs["uDeckLayer"] == DECK_LAYER
        far = [march._layer_far[i] for i in range(2)]
        assert 0.0 < far[0] < far[1]
        # A level's octaves and offset: the far level's are the deck's
        levels = [march._level_octaves[0][i] for i in range(3)]
        assert all(2 <= o <= 4 for o in levels)
        deck = MAX_GENERA * 16  # its rows' start (GENUS_VEC4S each)
        assert march._layer_params[deck + 9][2] == levels[2]
        offset = march._level_offsets[0][2]
        assert march._layer_params[deck][3] == pytest.approx(
            march._layer_params[0][3] + offset
        )
        # The steps are live
        clouds.set_settings(replace(clouds.settings, march_steps=17))
        assert march._steps[0] == 17
        assert clouds.volume is march
    finally:
        clouds.remove()


def test_the_march_casts_a_shadow_and_reads_the_maps_for_its_own_light(
    showbase, executor
):
    """A raymarched volume is a shadow caster (its far layer's field, the
    layer bound once the set-up is done) and takes the shadow maps' inputs
    on its passes' nodes; the shader's maps path is compiled in for the
    march alone."""
    clouds = _clouds(showbase, executor)
    try:
        march = clouds.volume
        assert clouds.shadow_caster() is march.shadow_caster()
        assert march.genera_count == 1
        assert march.shadow_caster().sky_bands == [march.field.slab]
        assert march.shadow_field.slab == march.field.slab
        node = showbase.render.attach_new_node("receiver")
        clouds.bind_shadow_inputs(node)
        clouds.update((0.0, 0.0, 2000.0 + 600e3))
        for _ in range(200):  # the set-up, in the pool
            if clouds.volume.weather is not None:
                break
            clouds.update((0.0, 0.0, 2000.0 + 600e3))
        assert march.shadow_layer == march._layers_used - 1
        assert clouds.shadow_layer == march.shadow_layer
        bound = []
        clouds.bind_maps(lambda n: bound.append(n))
        assert bound == march._nodes
    finally:
        clouds.remove()
    shaders = Path(__file__).parents[1] / "src/world_builder/clouds/shaders"
    assert "#define CLOUD_MAP_LIGHTING" in (shaders / "cloud_march.glsl").read_text()
    for name in ("cloud.frag", "cloud_deck.frag"):
        path = shaders / name
        if path.exists():
            assert "CLOUD_MAP_LIGHTING" not in path.read_text()


def test_two_sky_bands_make_up_to_four_sorted_stretches():
    """The genera's stratus under the convective clouds, two bands of sky: a
    ray from the ground crosses the stratus's band then the convective one;
    from above, the convective one then the stratus's, then (the planet not
    in the way) nothing; a ray skimming under both leaves and re-enters
    each."""
    from world_builder.clouds.march import band_segments

    radius = 600e3
    slabs = [(2200.0, 10500.0), (900.0, 1000.0)]  # convective, stratus
    up = np.array([0.0, 0.0, 1.0])
    below = band_segments(up * (radius + 100.0), up, radius, slabs)
    assert [b for _, _, b in below] == [0, 1]  # the bands lowest first
    assert below[0][0] == pytest.approx(800.0) and below[0][1] == pytest.approx(1800.0)
    assert below[1][0] == pytest.approx(2100.0)
    assert below[1][1] == pytest.approx(12600.0)
    above = band_segments(up * (radius + 20e3), -up, radius, slabs)
    assert [b for _, _, b in above] == [1, 0]
    assert above[0][1] <= above[1][0]
    # A ray passing under the base of both (its closest approach 500 m up):
    # each band twice, four stretches in order along it, the stratus's
    # outside the convective ones' (it is lower)
    side = np.array([1.0, 0.0, 0.0])
    skimming = band_segments(
        np.array([-200e3, 0.0, radius + 500.0]), side, radius, slabs
    )
    assert [b for _, _, b in skimming] == [1, 0, 0, 1]
    starts = [t0 for t0, _, _ in skimming]
    assert starts == sorted(starts)
    # The planet cuts the far side, and the view's range the near
    clipped = band_segments(
        up * (radius + 20e3), -up, radius, slabs, t_start=9e3, t_end=15e3
    )
    assert all(9e3 <= t0 < t1 <= 15e3 for t0, t1, _ in clipped)


def test_the_jitters_blue_noise_has_every_rank_once_and_no_low_frequencies():
    """The steps' jitter reads a tileable blue noise (void and cluster): each
    value once, almost no power at low frequencies (white noise has a few
    per cent of it in the lowest tenth of the band), the same pattern wrapped."""
    from world_builder.noise.spectral import BLUE_NOISE_SIZE, blue_noise

    noise = blue_noise()
    assert noise.shape == (BLUE_NOISE_SIZE, BLUE_NOISE_SIZE)
    assert len(np.unique(noise)) == BLUE_NOISE_SIZE**2
    assert 0.0 <= noise.min() and noise.max() < 1.0
    power = np.abs(np.fft.fft2(noise - noise.mean())) ** 2
    freq = np.fft.fftfreq(BLUE_NOISE_SIZE)
    low = (freq[:, None] ** 2 + freq[None, :] ** 2) < 0.01
    assert power[low].sum() / power.sum() < 1e-3


def test_the_view_pixel_alone_decides_the_far_detail():
    """No fade by the step's length (uStepFade, removed): it cost far clouds
    their lumps, and they shimmer less without it (cloud_bench --jitter)."""
    import world_builder.clouds.march as march

    text = SHADER.read_text()
    assert "uniform float uStepFade" not in text
    assert "float pixel = t * uPixelAngle / sqrt(float(uBlock.x * uBlock.y));" in text
    assert not hasattr(march, "STEP_FADES")


def test_the_resolve_smooths_more_the_fewer_pixels_a_frame_is_traced():
    from world_builder.clouds.march import smoothing_of

    smooth = [smoothing_of(b) for b in ((4, 2), (3, 3), (4, 4))]
    assert 0.0 < smooth[0] <= smooth[1] < smooth[2] == 1.0
    # All or a quarter of the pixels a frame: the smooth mean in full (in
    # motion or with the history lost), or each pixel's own noisy sample
    # showed as grain.
    assert smoothing_of((1, 1)) == smoothing_of((2, 2)) == 1.0


def test_in_motion_the_history_spans_about_a_cycle_of_the_block():
    # ~33 frames of history lagged the view of a cloud whose look changes fast
    # as the camera flies, and the clamp cut the lag into grain: in motion
    # each frame takes at least a cycle's share (each pixel's own sample
    # once), a sixteenth at 1 x 1 and 2 x 2 (their samples alone are raw
    # noise: grain over the whole cloud in motion at a quarter).
    from world_builder.clouds.march import (
        BLOCKS,
        MIN_WEIGHT,
        moving_weight_of,
        pixels_of,
    )

    assert moving_weight_of((1, 1)) == pytest.approx(1.0 / 16.0)
    assert moving_weight_of((2, 2)) == pytest.approx(1.0 / 16.0)
    for block in BLOCKS:
        if block in ((1, 1), (2, 2)):
            continue
        cycle = min(1.0 / pixels_of(block), 0.25)
        assert moving_weight_of(block) == pytest.approx(cycle)
        assert MIN_WEIGHT < moving_weight_of(block) <= 0.25
    text = (SHADER.parent / "cloud_resolve.frag").read_text()
    # Mixed by the stillness in motion; wholly still, the full count's
    # uMinWeight (test_motion_keeps_its_weights_with_the_longer_still_history).
    mixed = "mix(max(uMovingWeight, MOVING_MIN_WEIGHT), MOVING_MIN_WEIGHT, uStill)"
    assert mixed in text


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("edge", [3.0, 3.5])
def test_the_resolve_statistics_run_on_unbroken_across_the_cells(axis, edge):
    # The 3 x 3 samples about the nearest one jumped at each cell's edge (a
    # quarter of the weight swapped in motion), and where the clamp cut the
    # history, its box printed the jumps: a mosaic of the block's cells.
    # Either side of where the window moves on (a whole sample) or the
    # nearest sample changed (half), each sample weighs the same.
    from world_builder.clouds.march import stats_window

    before, after = [1.3, 1.3], [1.3, 1.3]
    before[axis], after[axis] = edge - 1e-6, edge + 1e-6
    a, b = stats_window(tuple(before)), stats_window(tuple(after))
    for tap in set(a) | set(b):
        assert a.get(tap, 0.0) == pytest.approx(b.get(tap, 0.0), abs=1e-4)
    # Nothing from beyond the reach; the shader weighs the same.
    assert all(0.0 < w <= 1.0 for w in a.values())
    text = (SHADER.parent / "cloud_resolve.frag").read_text()
    assert "float bump = 1.0 - dot(d, d) / (STATS_REACH * STATS_REACH);" in text
    assert "for (int y = -1; y <= 2; ++y)" in text
    assert "for (int x = -1; x <= 2; ++x)" in text


# ── Gathering over the frames ────────────────────────────────────────────────


def test_the_settings_name_a_block():
    assert block_of((4, 2)) == (4, 2)
    assert block_of([3, 3]) == (3, 3)
    assert block_of("4x2") == (4, 2)
    with pytest.raises(ValueError):
        block_of((5, 2))
    assert set(BLOCKS) == {(1, 1), (2, 2), (4, 2), (3, 3), (4, 4)}
    choices = dict(CloudSettings.knobs())["march_block"].choices
    assert set(choices.values()) == set(BLOCKS)


def test_the_presets_blocks():
    assert CloudSettings.preset(QualityLevel.LOW).march_block == (4, 4)
    # HIGH and ULTRA trace an eighth (4 x 2: a quarter cost 1.1 ms more for
    # little, performance.md §51), MID a sixteenth
    assert CloudSettings().march_block == (4, 2)
    assert CloudSettings.preset(QualityLevel.ULTRA).march_block == (4, 2)
    assert CloudSettings.preset(QualityLevel.MID).march_block == (4, 4)


@pytest.mark.parametrize("block", BLOCKS)
def test_each_frame_traces_one_pixel_of_a_block_and_a_cycle_all(block):
    bx, by = block
    cycle = [bayer_offset(block, frame) for frame in range(bx * by)]
    assert sorted(cycle) == sorted((x, y) for x in range(bx) for y in range(by))
    # And then again, in the same order
    assert bayer_offset(block, bx * by) == cycle[0]


@pytest.mark.parametrize("block", BLOCKS)
def test_each_visit_moves_the_jitter_on_once(block):
    """A pixel traced once a cycle of the block's frames runs through the
    jitter's sequence one step a visit, not one a frame (it would skip
    through it, its visits half a step apart and never stratified)."""
    cycle = block[0] * block[1]
    traced = [f for f in range(8 * cycle) if bayer_offset(block, f) == (0, 0)]
    assert [visit_of(block, f) for f in traced] == list(range(8))
    golden = 0.618034
    seen = sorted((visit * golden) % 1.0 for visit in range(8))
    assert max(np.diff(seen)) < 0.25  # eight visits spread over the step
    assert visit_of(block, 7, gather=False) == 7


def _torus(a, b, block):
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return math.hypot(min(dx, block[0] - dx), min(dy, block[1] - dy))


def test_neighbours_come_far_apart_in_time():
    cycle = [bayer_offset((4, 4), frame) for frame in range(16)]
    for a, b in zip(cycle, cycle[1:]):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 1
        assert a != b
    # Consecutive frames never trace side by side within one row
    assert all(
        abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1 for a, b in zip(cycle, cycle[1:])
    )


@pytest.mark.parametrize("block", [(4, 2), (3, 3)])
def test_the_eighth_and_the_ninth_never_trace_touching_pixels_in_turn(block):
    """Consecutive frames trace pixels at least a diagonal apart, even across
    the blocks' edges (the blocks tile the view), the cycle's last to its
    first too; the cycle's first frames spread over the block."""
    order = block_order(block)
    n = len(order)
    assert all(
        _torus(order[k], order[(k + 1) % n], block) >= math.sqrt(2) - 1e-9
        for k in range(n)
    )
    # A row's worth of the cycle's first frames: no two of them touch side by
    # side (4 x 2: a checkerboard; 3 x 3: a diagonal)
    first = order[: block[0]]
    for i, p in enumerate(first):
        for q in first[i + 1 :]:
            assert _torus(p, q, block) > 1.0


@pytest.fixture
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


def test_one_march_covers_the_view(window, executor):
    """One march over the reversed camera's view (#57): a depth pass of the
    scene at half resolution through the camera's lens, reversed (float
    depth, cleared to 0, "greater"); one march and one resolve pair; one
    composite card, testing "greater", cutting at the scene's depth; the
    history goes on."""
    from panda3d.core import DepthTestAttrib

    from world_builder.depth import FAR_CAMERA_MASK, ReversedDepthCamera

    clouds = _clouds(window, executor)
    depth = ReversedDepthCamera(window, near=1.0)
    try:
        clouds.use_depth_camera(window, depth)
        march = clouds.volume
        (layer,) = march._layers
        (card,) = layer.composites
        assert layer.lens is depth.lens
        # No depth pass of its own: the view's depth, copied after each
        # frame, at the view's resolution.
        assert layer.scene_depth is depth.depth_texture
        for reader in (layer.card, card, *(r.card for r in layer.resolves)):
            assert reader.get_shader_input("uSceneDepth").get_texture() == (
                depth.depth_texture
            )
        march._finish()  # the weather in: the passes run
        for _ in range(2):
            depth.update(5.0e6)
            march.update((0.0, 0.0, R + 3000.0))
            window.graphicsEngine.render_frame()
        assert layer.active and not card.is_hidden(FAR_CAMERA_MASK)
        assert layer._previous is not None  # the history runs
        greater = DepthTestAttrib.M_greater
        assert card.get_attrib(DepthTestAttrib).get_mode() == greater
        # The history survives a jump that is small against the clouds'
        # distance (a fast descent from orbit), not one that is not.
        from world_builder.clouds.march import HISTORY_JUMP, HISTORY_JUMP_SHARE

        here = np.array([0.0, 0.0, R + 3000.0])
        step = 3.0 * HISTORY_JUMP
        frame = march._frame[0]
        far_off = step / HISTORY_JUMP_SHARE * 2.0
        layer.update(window, frame + 1, here + [0.0, 0.0, step], far_off)
        assert layer._resolve_inputs[(frame + 1) % 2].valid[0] == 1
        layer.update(window, frame + 2, here + [0.0, 0.0, 2 * step], 1000.0)
        assert layer._resolve_inputs[(frame + 2) % 2].valid[0] == 0
        layer.set_active(False)
        assert card.is_hidden()
    finally:
        clouds.remove()
        depth.destroy()


def test_the_march_ends_at_the_scene_or_the_far_end():
    """The scene's surface where the depth pass drew one, else the view's far
    end (depth_convention.glsl decides which and where)."""
    march = SHADER.read_text()
    assert "bool drawn = depthDrawn(sceneDepth);" in march
    end = (
        "vec3 end = drawn ? depthUnproject(uClipToRender, "
        "vec3(ndc, depthNdc(sceneDepth))) : farPoint;"
    )
    assert end in march
    for gone in ("uSceneDepthNear", "uNearDepthOn", "unprojectFar", "uClipToRenderFar"):
        assert gone not in march


def test_the_view_ray_takes_its_own_extinction(showbase, executor):
    clouds = _clouds(showbase, executor)
    try:
        march = clouds.volume
        # layerParams row 5: (view extinction, the field's own, ...)
        view, field = march._layer_params[5][0], march._layer_params[5][1]
        assert view == pytest.approx(field * VIEW_EXTINCTION_SCALE)
    finally:
        clouds.remove()


def test_the_ground_reads_the_clouds_shadow_from_a_pass(window, executor):
    """The clouds' shadow on the view's ground from the march's pass at the
    depth passes' resolution (performance.md §33): its readers bind one
    texture, on while the passes draw; its card takes the clouds' inputs and
    the binders given, again on a rebuild."""
    from panda3d.core import NodePath

    from world_builder.clouds.march import depth_size
    from world_builder.depth import ReversedDepthCamera, planet_far

    clouds = _clouds(window, executor)
    depth = ReversedDepthCamera(window, near=1.0)
    ground = NodePath("ground")
    bound = []
    try:
        clouds.bind_ground_shadow(ground, [bound.append])
        march = clouds.volume
        assert march._ground_on[0] == 0  # no passes yet: per pixel
        texture = ground.get_shader_input("uGroundShadow").get_texture()
        clouds.use_depth_camera(window, depth)
        (layer,) = march._layers
        assert layer.ground.texture == texture
        assert bound == [layer.ground.card]
        buffer = layer.ground.buffer
        assert (buffer.get_x_size(), buffer.get_y_size()) == depth_size(march._size)
        card = layer.ground.card
        assert card.get_shader_input("uSceneDepth").get_texture() == (
            depth.depth_texture
        )
        march._finish()
        depth.update(planet_far(R, R + 3000.0))
        march.update((0.0, 0.0, R + 3000.0))
        window.graphicsEngine.render_frame()
        assert march._ground_on[0] == 1 and buffer.is_active()
        march.set_visible(False)
        assert march._ground_on[0] == 0 and not buffer.is_active()
        march.set_visible(True)
        # A rebuild (the march's resolution): a new card, the same texture
        clouds.set_settings(replace(clouds.settings, march_block=(2, 2)))
        (layer,) = march._layers
        assert layer.ground.texture == texture and bound[-1] == layer.ground.card
    finally:
        clouds.remove()
        depth.destroy()


def test_the_ground_takes_the_pass_where_its_distance_agrees():
    """terrain_light.glsl: the pass's four texels around a pixel, bilinear,
    those at another distance (a silhouette's far side, a model in front)
    left out; per pixel where none agrees, and in the sea's reflection
    (terrain.vert's vMirror, from its clip plane)."""
    terrain = Path(__file__).parent.parent / "src/world_builder/terrain/shaders"
    light = (terrain / "terrain_light.glsl").read_text()  # terrain_frag.glsl's light
    assert "const float GROUND_SHADOW_AGREE = 0.08;" in light
    assert "abs(texel.g - km) <= GROUND_SHADOW_AGREE * km" in light
    assert (
        "uGroundShadowOn != 0 && !mirror && groundShadowAt(length(relPos), shade)"
        in light
    )
    frag = (terrain / "terrain_frag.glsl").read_text()
    assert "cloudShade(L, footprint, vRelPos, vMirror != 0)" in frag
    assert "vMirror = int(mirror);" in (terrain / "terrain.vert").read_text()
    shadow = (SHADER.parent / "ground_shadow.frag").read_text()
    # The same shadow as the ground's per pixel, at the scene the march stops at
    assert "planetCloudShadow(planet, normalize(sunDir), uCloudShadowSteps," in shadow
    assert "fragColour = vec4(1.0, -1.0, 0.0, 1.0);  // the sky" in shadow


def test_a_genus_can_be_hidden_live(showbase, executor):
    """set_genus_visible flips the genus's bit of uGenusMask (the showcase's
    toggles), by index or name, and nothing else."""
    clouds = _clouds(showbase, executor)
    try:
        march = clouds.volume
        assert clouds.genus_names == ["convective"]
        everything = march._genus_mask[0]
        assert clouds.genus_visible(0)
        clouds.set_genus_visible("convective", False)
        assert not clouds.genus_visible(0)
        assert march._genus_mask[0] == everything & ~1
        assert march._inputs["uGenusMask"] is march._genus_mask
        clouds.set_genus_visible(0, True)
        assert march._genus_mask[0] == everything
    finally:
        clouds.remove()


def test_the_sky_under_deep_cloud_is_grey_and_a_towers_sides_see_open_sky():
    """cloudRadianceFrom (cloud_shading.glsl): the sky's light reaching a
    sample under a deep column loses its blue (light diffused through cloud
    is neutral; kept blue, thick sheets' bases came out navy), and a
    cumulonimbus's tower (convective depth past 0.6) takes half its sky as
    under open sky (its sides see the sky around it, under its anvil); the
    sheets' optics scale their sunward depth as the cumulus's do."""
    from world_builder.clouds.cloud import PRESETS, CloudType

    text = (SHADER.parent / "cloud_shading.glsl").read_text()
    body = text[text.index("vec3 cloudRadianceFrom(") :]
    body = body[: body.index("\n}\n")]
    assert "straight = mix(1.0, exp2(-cloudSkyDepth), cloudSkyHeld);" in body
    grey = "vec3(dot(skylight, LUMINANCE_709))"
    assert f"skylight = mix({grey}, skylight, straight);" in body
    assert "smoothstep(0.6, 0.9, weather.y)" in body
    stratus = PRESETS[CloudType.STRATUS].optics.shadow_strength
    convective = PRESETS[CloudType.CONVECTIVE].optics.shadow_strength
    assert stratus < 0.5 and abs(stratus - convective) < 0.1


def test_the_light_volumes_window_is_read_straight_above_its_near_end():
    """cloudLightSunDepth (cloud_field.glsl): the window's far read is at the
    near read's place in the chart (only its height the window's end's), so
    the two reads' interpolation errors cancel in their difference; read on
    the sun ray, a texel or two aside, they drew streaks along the sun. With
    that, the volume is read without a jitter (it only turned the streaks
    into shimmer)."""
    field = (SHADER.parent / "cloud_field.glsl").read_text()
    body = field[field.index("float cloudLightSunDepth(") :]
    body = body[: body.index("\n}\n")]
    # straight above (at least LIGHT_WINDOW_SLICES up: test_cloud_light_volume)
    assert "vec3 farAt = nearAt / r * (r + used);" in body
    assert "cloudLightAt(atlas, chart, farAt, keepFar)" in body
    march = (SHADER.parent / "cloud_march.glsl").read_text()
    for text in (field, march):
        assert "cloudLightJitter" not in text
        assert "LIGHT_JITTER" not in text


def test_the_light_volume_is_read_with_a_cubic_across_its_slices():
    """cloudLightAt (cloud_field.glsl): a cubic B-spline over four slices,
    kept inside the point's sky band. The window's two reads differ only by
    their slice; read linearly, the kinks at every slice drew bands along
    the heights on an anvil's underside."""
    field = (SHADER.parent / "cloud_field.glsl").read_text()
    body = field[field.index("vec2 cloudLightAt(") :]
    body = body[: body.index("\n}\n")]
    assert "for (int i = 0; i < 4; i++)" in body
    assert "clamp(k + float(i - 1), first, first + per - 1.0)" in body
    assert "mix(lower, upper" not in body


@pytest.mark.parametrize("distance", [10.0, 1.0e4, 1.0e6])
def test_the_passes_read_the_scenes_distance_back(window, executor, distance):
    """A wall at a known distance: the ground pass (its g: the scene's
    distance, km) finds it from the depth pass, in the reversed camera's
    convention (depth_convention.glsl)."""
    from panda3d.core import CardMaker

    from world_builder.depth import ReversedDepthCamera

    window.camera.set_pos_hpr(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    maker = CardMaker("wall")
    maker.set_frame(-distance, distance, -distance, distance)
    wall = window.render.attach_new_node(maker.generate())
    wall.set_pos(0.0, distance, 0.0)
    clouds = _clouds(window, executor)
    depth = ReversedDepthCamera(window, near=1.0)
    try:
        clouds.use_depth_camera(window, depth)
        march = clouds.volume
        (layer,) = march._layers
        march._finish()
        for _ in range(3):
            depth.update(far=1.0e7)
            march.update((0.0, 0.0, R + 300.0))
            window.graphicsEngine.render_frame()
        texture = layer.ground.texture
        window.graphicsEngine.extract_texture_data(texture, window.win.get_gsg())
        width, height = texture.get_x_size(), texture.get_y_size()
        size = depth_size_of(march)
        data = np.frombuffer(texture.get_ram_image_as("RG"), dtype=np.uint16)
        if texture.get_component_type() == texture.T_half_float:
            values = data.view(np.float16).astype(float)
        else:
            values = np.frombuffer(texture.get_ram_image_as("RG"), dtype=np.float32)
        image = values.reshape(height, width, 2)
        km = image[size[1] // 2, size[0] // 2, 1]
        from world_builder.depth import DEPTH_REVERSED_11

        # [-1, 1] reversed depth (macOS) keeps about a 24-bit range's
        # precision: ~6e-8 d / near, 6 % at 1000 km with a 1 m near plane.
        coarse = depth.mode == DEPTH_REVERSED_11
        tolerance = max(0.01, 6e-8 * distance / 1.0) if coarse else 0.01
        assert km == pytest.approx(distance / 1000.0, rel=tolerance)
    finally:
        clouds.remove()
        depth.destroy()
        wall.remove_node()


def depth_size_of(march):
    from world_builder.clouds.march import depth_size

    return depth_size(march._size)


def test_the_clouds_take_another_planets_air_not_their_own():
    """The march and the far deck: no air of their own planet in front of a
    cloud (atmosphere.md, "Clouds at the horizon"), but another's (the
    camera's, this planet seen from its ground): otherAtmospheresAlong past
    uOwnAtmosphere, before the display transform."""
    march = SHADER.read_text()
    deck = (SHADER.parent / "cloud.frag").read_text()
    for text in (march, deck):
        assert "otherAtmospheresAlong(uOwnAtmosphere," in text
        assert "applyAtmospheres(" not in text
    assert "displayColour((colour * airT + airS) * exposure)" in march
    assert "colour = colour * airT + airS;" in deck


def test_the_set_up_is_staged_over_frames_and_matches_the_whole(
    window, executor, monkeypatch
):
    """The march's last set-up (textures, cloud tops, inputs, shaders) runs a
    few stages a frame (``FINISH_MS``): hidden and pending until the last,
    then the same textures as made all at once."""
    from world_builder.clouds import march as march_module

    monkeypatch.setattr(march_module, "FINISH_MS", 0.0)  # a stage a frame
    staged = _clouds(window, executor)
    whole = _clouds(window, executor)
    try:
        march = staged.volume
        frames = 0
        while march.stats.get("pending", 1):
            assert march.root.is_stashed()
            march.update((0.0, 0.0, R + 3000.0))
            window.graphicsEngine.render_frame()
            frames += 1
            assert frames < 500
        assert frames >= 8  # spread over frames, not one
        assert not march.root.is_stashed()
        whole.volume._finish()
        assert set(march._textures) == set(whole.volume._textures)
        for name, texture in march._textures.items():
            other = whole.volume._textures[name]
            assert bytes(texture.get_ram_image()) == bytes(other.get_ram_image()), name
    finally:
        staged.remove()
        whole.remove()


def test_depth_weight_without_an_opaque_point_is_todays():
    assert depth_weight(9000.0, 10000.0, 0.0) == pytest.approx(0.9**6)


def test_depth_weight_behind_the_opaque_point_is_whole():
    # a deck opaque at 40 km over terrain at 50 and 80 km: the ridge behind
    # does not split it
    assert depth_weight(80e3, 50e3, 40e3) == 1.0


def test_depth_weight_applies_in_front_of_the_opaque_point():
    # a tree at 300 m in front of a cloud opaque at 2 km: still sharp-edged
    assert depth_weight(300.0, 2500.0, 2000.0) == pytest.approx((300.0 / 2500.0) ** 6)


def test_the_resolve_shares_the_depth_rule():
    text = (SHADER.parent / "cloud_resolve.frag").read_text()
    assert "float depthWeight(float other, float own, float opaqueM)" in text
    sharpness = re.search(r"DEPTH_SHARPNESS = ([\d.]+);", text)
    assert float(sharpness.group(1)) == DEPTH_SHARPNESS


def test_motion_keeps_its_weights_with_the_longer_still_history():
    # The longer history only when wholly still: any motion (a slow pan, a
    # slow flight, uStill under 1) keeps the shorter floor it had.
    from world_builder.clouds.march import MOVING_MIN_WEIGHT

    assert MIN_WEIGHT == 0.01
    assert MOVING_MIN_WEIGHT == 0.03
    assert all(w >= 1.0 / 16.0 for w in MOVING_WEIGHTS.values())
    text = (SHADER.parent / "cloud_resolve.frag").read_text()
    shader = re.search(r"const float MOVING_MIN_WEIGHT = ([\d.]+);", text)
    assert float(shader.group(1)) == MOVING_MIN_WEIGHT
    assert "uStill >= 1.0 ? uMinWeight" in text


def test_the_resolve_keeps_its_history_in_full_float():
    # a 1 % update of a half-float history rounds away: the deck 2-6 levels dark
    import inspect

    from world_builder.clouds import march

    assert "colour_bits=32" in inspect.getsource(march._Resolve.__init__)
    assert "colour_bits: int = 16" in inspect.getsource(march._buffer)


def test_far_gain_leaves_the_near_range():
    t0, dt0 = march_steps([(500.0, 1.5e4)], 50.0, 0.01, 64)
    t1, dt1 = march_steps([(500.0, 1.5e4)], 50.0, 0.01, 64, reach=2e4, gain=3.0)
    assert np.array_equal(t0, t1) and np.array_equal(dt0, dt1)


def test_the_far_gain_never_adds_samples():
    for segments in ([(500.0, 1.2e5)], [(1e5, 4e5)], [(2e3, 8e3), (3e4, 9e4)]):
        t0, _ = march_steps(segments, 50.0, 0.01, 64)
        t1, _ = march_steps(segments, 50.0, 0.01, 64, reach=2e4, gain=3.0)
        assert len(t1) <= len(t0)


def test_a_grazing_ray_takes_fewer_samples():
    t0, _ = march_steps([(1e5, 4e5)], 50.0, 0.01, 64)
    t1, _ = march_steps([(1e5, 4e5)], 50.0, 0.01, 64, reach=2e4, gain=3.0)
    # 65 samples today (the budget, stretched); the far steps 3 times longer
    assert len(t1) <= 0.75 * len(t0)


def test_far_steps_are_continuous_at_the_reach():
    _, dt = march_steps([(1.5e4, 2.5e4)], 50.0, 0.01, 4096, reach=2e4, gain=3.0)
    ratios = dt[1:-1] / dt[:-2]
    assert ratios.max() < 1.05


def test_the_shader_grows_the_far_steps():
    text = SHADER.read_text()
    assert "uniform float uFarStepGain;" in text
    assert "float farGain(float t, float reach)" in text
    # one divide, no (t - reach) / reach: NaN for an infinite reach
    assert "clamp(t / reach - 1.0, 0.0, 1.0)" in text
    assert text.count("farGain(a, skipReach * uFarStepStart)") == 2  # both loops
    assert CloudSettings().far_step_gain == 3.0


def test_far_gain_is_one_for_an_endless_reach():
    assert far_gain(1e7, math.inf, 3.0) == 1.0
    assert far_gain(3e4, 2e4, 3.0) == pytest.approx(2.0)
    assert far_gain(5e4, 2e4, 3.0) == 3.0


def test_a_ray_through_clear_air_takes_fewer_samples_with_the_far_gain():
    """march_ray takes march_steps' grid: with nothing opaque on the way,
    the far gain only removes samples."""
    clear = lambda t: 0.0  # noqa: E731
    _, before = march_ray([(500.0, 1.2e5)], 50.0, 0.01, 64, clear)
    _, after = march_ray([(500.0, 1.2e5)], 50.0, 0.01, 64, clear, reach=2e4, gain=3.0)
    assert after < before


def test_debug_bit_2_drops_the_local_sun_steps():
    text = (SHADER.parent / "cloud_field.glsl").read_text()
    sun_depth = text[text.index("float cloudSunDepth(Field f") :]
    sun_depth = sun_depth[: sun_depth.index("\n}\n")]
    assert "(uCloudDebug & 2) != 0" in sun_depth
    assert "Bit 2 is free" not in text


def _body(text: str, start: str) -> str:
    """The braces' contents of the first block opening at *start*."""
    i = text.index(start)
    i = text.index("{", i)
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i : j + 1]
    raise ValueError(start)


def test_the_phase_is_taken_once_per_ray():
    shading = (SHADER.parent / "cloud_shading.glsl").read_text()
    assert "phaseFunction(" not in _body(shading, "vec3 cloudRadianceFrom(")
    march = SHADER.read_text()
    for loop in ("while (alone && a < seg.y", "while (!alone && a < seg.y"):
        body = _body(march, loop)
        # only where the field changes (a new genus or level): an array of a
        # phase per genus cost 0.3 ms at the ground (local memory)
        changed = _body(body, "if (layer != current)")
        assert body.count("phaseFunction(") == changed.count("phaseFunction(") == 1


def test_the_sky_rides_on_the_near_read():
    field = (SHADER.parent / "cloud_field.glsl").read_text()
    sun_depth = _body(field, "float cloudSunDepth(Field f, vec3 p, vec3 weather)")
    sky = sun_depth.index("cloudSkyDepth = cloudLightAt(")
    assert "localSteps > 0" in sun_depth[max(0, sky - 200) : sky]
    near = _body(field, "float cloudLightSunDepth(")
    assert "cloudSkyDepth" in near  # taken from the near read when nearAt == p


def test_the_sky_globals_are_declared_before_the_sun_read_sets_them():
    """GLSL needs a global declared above its first use: every shader that
    includes cloud_field.glsl (the sky's bakes too) failed to compile."""
    field = (SHADER.parent / "cloud_field.glsl").read_text()
    first_use = field.index("float cloudLightSunDepth(")
    # and outside CLOUD_MAP_LIGHTING: cloud_shading.glsl reads them always
    guard = field.rfind("#ifdef CLOUD_MAP_LIGHTING", 0, first_use)
    assert field.index("float cloudSkyDepth = 0.0;") < guard
    assert field.index("float cloudSkyDepth = 0.0;") < first_use
    assert field.index("float cloudSkyHeld = 0.0;") < first_use


def test_the_far_steps_can_start_earlier():
    text = SHADER.read_text()
    assert CloudSettings().far_step_start == 1.0
    assert "uniform float uFarStepStart;" in text


def test_past_the_fades_middle_the_far_table_lights_alone():
    shading = (SHADER.parent / "cloud_shading.glsl").read_text()
    at = _body(shading, "vec3 cloudRadianceAt(")
    # no sun depth read: the table's light; the march's alone (the deck's
    # shading has its own ramp) and not the sheets', whose sun terms are the
    # table's anyway and whose sky terms the read still sets
    cut = "#ifdef CLOUD_MAP_LIGHTING\n    if (shading < 0.5 && f.recipe == 0) {"
    assert cut in at
    assert "65536" not in shading and "131072" not in shading


def test_the_local_sun_steps_reach_is_a_preset():
    """LOW and MID take no local sun steps anywhere, HIGH and ULTRA as far as
    the shapes go (footprint 0.6), live."""
    from world_builder.quality import QualityLevel

    assert CloudSettings().light_local_footprint == 0.6
    for level, reach in (
        (QualityLevel.LOW, 0.0),
        (QualityLevel.MID, 0.0),
        (QualityLevel.HIGH, 0.6),
        (QualityLevel.ULTRA, 0.6),
    ):
        assert CloudSettings.preset(level).light_local_footprint == reach
    source = (SHADER.parents[1] / "march.py").read_text()
    live = source[source.index("def _apply_live") :]
    assert "light_local_footprint" in live[: live.index("\n    def ")]
    assert "LIGHT_LOCAL_FOOTPRINT" not in source


def test_the_local_sun_steps_count_is_a_preset():
    """HIGH takes one local sun step, ULTRA two (LOW and MID none: their
    reach is 0), live: the march sets cloud_field's count from its uniform."""
    from world_builder.quality import QualityLevel

    assert CloudSettings().light_local_steps == 1
    assert CloudSettings.preset(QualityLevel.ULTRA).light_local_steps == 2
    field = (SHADER.parent / "cloud_field.glsl").read_text()
    assert "min(f.sunSteps, cloudLocalSteps)" in field
    assert "MAP_LOCAL_STEPS" not in field
    assert "cloudLocalSteps = uLightLocalSteps;" in SHADER.read_text()
    source = (SHADER.parents[1] / "march.py").read_text()
    live = source[source.index("def _apply_live") :]
    assert "light_local_steps" in live[: live.index("\n    def ")]


# ── tiers: the march fading to its decks, built over frames ─────────────────


def _attached(window, executor):
    from world_builder.depth import ReversedDepthCamera

    clouds = _clouds(window, executor)
    depth = ReversedDepthCamera(window, near=1.0)
    clouds.use_depth_camera(window, depth)
    return clouds, depth


def test_fade_weights_sum_to_one(window, executor):
    """The composite's march weight and the view decks' weight share the
    clouds: ``uMarchFade + uDeckFade == 1`` at every fade; the march's
    passes stop at the deck alone."""
    from panda3d.core import ShaderInput

    clouds, depth = _attached(window, executor)
    try:
        march = clouds.volume
        march._finish()
        (layer,) = march._layers
        (card,) = layer.composites
        numeric = ShaderInput.M_numeric
        assert card.get_shader_input("uMarchFade").get_value_type() == numeric
        assert march.view_root.get_shader_input("uDeckFade").get_value_type() == (
            numeric
        )
        assert all(
            deck.get_parent() == march.view_root for deck in march.view_decks[:1]
        )
        # The reflection's decks draw whole, whatever the fade (a constant 1)
        assert march.root.get_shader_input("uDeckFade").get_value_type() != 0
        for fade in (0.0, 0.25, 0.5, 0.75, 1.0):
            march.set_deck_fade(fade)
            assert march._march_fade[0] == pytest.approx(1.0 - fade)
            assert march._deck_fade[0] == pytest.approx(fade)
            assert march._march_fade[0] + march._deck_fade[0] == pytest.approx(1.0)
            assert march.deck_fade == pytest.approx(fade)
            assert layer.active == (fade < 1.0)
        march.set_deck_fade(0.0)
        assert layer.active
    finally:
        clouds.remove()
        depth.destroy()


def test_warm_builds_the_passes_over_frames(window, executor, monkeypatch):
    """``warm`` builds the passes a stage a frame: inactive until built,
    then reports them ready; ``detach`` mid-way drops the half-built one."""
    from world_builder.clouds import march as march_module

    monkeypatch.setattr(march_module, "FINISH_MS", 0.0)  # a stage a frame
    clouds, depth = _attached(window, executor)
    try:
        march = clouds.volume
        march._finish()
        march.detach()
        march.set_deck_fade(1.0)
        assert march._layers == []
        assert not march.warm()  # the buffers, inactive
        march.detach()  # dropped half-built
        assert march._layers == [] and march._warming is None
        frames = 0
        while not march.warm():
            window.graphicsEngine.render_frame()
            if march._warming is not None:
                assert not march._warming.active
            frames += 1
            assert frames < 100
        assert frames >= 2  # spread over frames, not one
        (layer,) = march._layers
        assert not layer.active  # the deck alone until the fade lets it in
        march.set_deck_fade(0.0)
        assert layer.active
        assert march.warm()  # built: nothing more to do
    finally:
        clouds.remove()
        depth.destroy()
