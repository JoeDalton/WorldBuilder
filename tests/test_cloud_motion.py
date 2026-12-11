"""The clouds' motion (world_builder.clouds.motion): wind, morph, boiling, a
pure function of the game time."""

import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from world_builder.clouds.motion import (
    BILLOW_PERIOD,
    BILLOW_TURN,
    BOIL_MPS,
    MOTION_ROWS,
    STILL,
    CloudWind,
    Winds,
    genus_motion_rows,
    motion_at,
    turn_chart_rows,
    turned_since,
    wind_frame,
)
from world_builder.clouds.noise import DensityField, field_coords, octave_offsets
from world_builder.noise.volumes import NOISE_SIZE
from world_builder.utils.chart import TangentFrame

RADIUS = 600e3
SHADERS = Path(__file__).parents[1] / "src/world_builder/clouds/shaders"
FRAME = TangentFrame.at(20.0, 30.0)
FIELD = DensityField(noise_scale=(0.002, 0.002, 0.002), threshold=(0.5, 0.6))


WINDS = Winds(8.0, 90.0, 25.0, 90.0)


def _motion(t, wind=WINDS):
    return motion_at(wind, t, FRAME, RADIUS)


def test_time_zero_is_the_static_field():
    motion = _motion(0.0)
    assert np.array_equal(motion.spin, np.eye(3))
    assert not np.any(motion.offsets(FIELD, "convective", 24.0))
    moved = motion.moved(FIELD, "convective")
    p = np.array([[1.0, 2.0, 3.0]]) * 1e5
    assert np.allclose(field_coords(p, moved), field_coords(p, FIELD))


def test_a_pure_function_of_time():
    a, b = _motion(1234.5), _motion(1234.5)
    assert np.array_equal(a.spin, b.spin)
    assert np.array_equal(
        a.offsets(FIELD, "convective", 24.0), b.offsets(FIELD, "convective", 24.0)
    )


def test_the_wind_carries_the_clouds_downwind_at_its_speed_keeping_heights():
    wind = Winds(10.0, 90.0, 25.0, 90.0)
    later, now = _motion(600.0, wind), _motion(0.0, wind)
    p = FRAME.up * (RADIUS + 2000.0)
    q = later.carried(now, p)
    assert np.linalg.norm(q) == pytest.approx(np.linalg.norm(p), rel=1e-12)
    moved = q - p
    assert np.dot(moved, FRAME.east) == pytest.approx(6000.0, rel=1e-3)  # toward east
    assert abs(np.dot(moved, FRAME.north)) < 1.0


def test_toward_north_blows_north():
    wind = Winds(5.0, 0.0, 25.0, 90.0)
    q = _motion(100.0, wind).carried(_motion(0.0, wind), FRAME.up * (RADIUS + 2000.0))
    assert np.dot(q, FRAME.north) == pytest.approx(500.0, rel=1e-3)


def test_offsets_stay_wrapped_over_hours():
    offsets = _motion(36_000.0).offsets(FIELD, "cumulonimbus", 24.0)
    assert np.all((offsets[:3] >= 0.0) & (offsets[:3] < NOISE_SIZE))
    assert np.all((offsets[3] >= 0.0) & (offsets[3] < BILLOW_PERIOD))


def test_the_wrap_never_shows():
    """Wrapping moves each octave by whole noise tiles (the billows' finer
    sample, at 2.3 times, too): the same noise."""
    assert (BILLOW_PERIOD * 2.3 / NOISE_SIZE) == pytest.approx(
        round(BILLOW_PERIOD * 2.3 / NOISE_SIZE)
    )
    assert BILLOW_PERIOD % NOISE_SIZE == 0


def test_stratus_is_calm_and_cumulus_boils():
    motion = _motion(300.0, replace(WINDS, morph=0.0))
    assert BOIL_MPS["stratus"] == 0.0
    assert not np.any(motion.offsets(FIELD, "stratus", 24.0))
    assert np.any(motion.offsets(FIELD, "convective", 24.0)[1:])


def test_still_moves_nothing():
    motion = motion_at(STILL, 5000.0, FRAME, RADIUS)
    assert np.allclose(motion.spin, np.eye(3))
    assert not np.any(motion.offsets(FIELD, "convective", 24.0))


def test_moved_field_offsets_the_fine_octaves():
    moved = _motion(120.0).moved(FIELD, "convective")
    base, now = octave_offsets(FIELD), octave_offsets(moved)
    assert now[0] == base[0]
    assert all(now[k] != base[k] for k in (1, 2, 3))


def test_a_chart_turned_with_the_clouds_finds_them_where_they_were_baked():
    baked, now = _motion(0.0), _motion(900.0)
    rows = np.array(
        [[*FRAME.up, 1.0], [*FRAME.east, 2.0], [*FRAME.north, 3.0], [4, 5, 6, 7]]
    )
    turned = turn_chart_rows(rows, baked.spin, now.spin)
    p = FRAME.up * (RADIUS + 1500.0) + 3000.0 * FRAME.north
    q = now.carried(baked, p)  # the cloud baked at p is at q now
    for k in range(3):
        assert np.dot(q, turned[k, :3]) == pytest.approx(
            np.dot(p, rows[k, :3]), abs=1e-6
        )
    assert np.array_equal(turned[:, 3], rows[:, 3])
    assert np.array_equal(turned[3], rows[3])


def test_turned_since_is_the_spin_angle():
    wind = Winds(10.0, 90.0, 25.0, 90.0)
    angle = turned_since(_motion(0.0, wind).spin, _motion(1000.0, wind).spin)
    assert angle == pytest.approx(10.0 * 1000.0 / (RADIUS + 2000.0), rel=1e-6)


def test_genus_rows_fill_each_slot_and_the_deck_with_the_first():
    motion = _motion(60.0)
    other = replace(FIELD, noise_scale=(0.001, 0.001, 0.001))
    rows = genus_motion_rows(
        motion, [(FIELD, "convective"), (other, "stratus")], 11, 24.0
    )
    assert rows.shape == (11 * MOTION_ROWS, 4)
    first = rows[:MOTION_ROWS]
    assert np.array_equal(rows[10 * MOTION_ROWS :], first)
    assert not np.any(rows[2 * MOTION_ROWS : 10 * MOTION_ROWS])


def test_wind_frame_is_at_the_reference():
    assert np.allclose(wind_frame((20.0, 30.0)).up, FRAME.up)
    assert np.allclose(wind_frame((0.0, 0.0)).up, [1, 0, 0])


def test_negative_speed_is_refused():
    with pytest.raises(ValueError):
        Winds(-1.0, 90.0, 0.0, 90.0)
    with pytest.raises(ValueError):
        CloudWind(boiling_rate_factor=-1.0)


def test_billow_turn_matches_the_shader():
    text = (SHADERS / "cloud_march.glsl").read_text()
    match = re.search(r"const mat3 BILLOW_TURN = mat3\(([^)]*)\)", text)
    values = [float(v) for v in match.group(1).split(",")]
    assert np.allclose(values, np.ravel(BILLOW_TURN))


def test_a_cloud_moves_with_the_wind_on_the_cpu():
    """The CPU density of a moved field at the carried point is the static
    field's at the point (no morph or boil: the rigid wind alone)."""
    from world_builder.clouds.field_setup import _noise
    from world_builder.clouds.noise import volume_fbm

    volume = _noise(7)
    wind = Winds(10.0, 90.0, 25.0, 90.0, boil=0.0, morph=0.0)
    then, now = _motion(0.0, wind), _motion(1800.0, wind)
    p = (
        FRAME.up[None] * (RADIUS + 1500.0)
        + np.linspace(-5e3, 5e3, 50)[:, None] * FRAME.east
    )
    q = np.array([now.carried(then, x) for x in p])
    a = volume_fbm(volume, field_coords(p, then.moved(FIELD, None)), FIELD)
    b = volume_fbm(volume, field_coords(q, now.moved(FIELD, None)), FIELD)
    assert np.allclose(a, b, atol=1e-5)
    # ... and it did move: the static field differs at the carried points
    assert np.abs(b - volume_fbm(volume, field_coords(q, FIELD), FIELD)).max() > 0.01


def test_shadow_defaults_rows_match_the_motion():
    from world_builder.clouds import shadow_defaults

    assert shadow_defaults.MOTION_ROWS == MOTION_ROWS
    text = (SHADERS / "cloud_field.glsl").read_text()
    size = int(re.search(r"uniform vec4  uGenusMotion\[(\d+)\]", text).group(1))
    from world_builder.clouds.noise import MAX_GENERA

    assert size == (MAX_GENERA + 1) * MOTION_ROWS
    assert (
        int(re.search(r"const int MOTION_ROWS = (\d+);", text).group(1)) == MOTION_ROWS
    )


def test_a_bake_goes_stale_past_the_tolerances():
    from world_builder.clouds.motion import DRIFT_TOLERANCE, SPIN_TOLERANCE, stale

    wind = Winds(10.0, 90.0, 25.0, 90.0)
    baked = _motion(0.0, wind)
    assert not stale(baked, _motion(1.0, wind))
    turn_time = SPIN_TOLERANCE * (RADIUS + 2000.0) / 10.0  # about 52 s
    assert stale(baked, _motion(turn_time * 1.05, wind))
    assert not stale(baked, _motion(turn_time * 0.9, wind))
    morph_only = Winds(10.0, 90.0, 25.0, 90.0, morph=1.0)
    drift_time = DRIFT_TOLERANCE / (10.0 * 0.1)
    assert drift_time > turn_time  # the turn decides first at the defaults
    assert stale(baked, _motion(0.0, replace(wind, boil=0.5)))  # another wind
    assert not stale(None, None)
    assert stale(None, _motion(5.0, morph_only))
    assert not stale(None, _motion(0.0, morph_only))


def test_the_winds_are_the_weathers_own():
    """The low wind is the weather's geostrophic wind aloft at the point, the
    high one its upper wind at the fastest jet's speed."""
    from world_builder.clouds.genera import upper_wind_at
    from world_builder.clouds.motion import weather_winds
    from world_builder.clouds.synoptic.fields import wind
    from world_builder.clouds.synoptic.state import synoptic_state
    from world_builder.clouds.weather import WeatherSpec
    from world_builder.world_file import load_planet

    weather = WeatherSpec(load_planet("earthlike"), seed=11)
    state = synoptic_state(weather)
    for lat, lon in ((42.0, 10.0), (-30.0, 120.0), (60.0, -40.0)):
        frame = TangentFrame.at(lat, lon)
        winds = weather_winds(
            CloudWind(boiling_rate_factor=0.5, morphing_rate_factor=2.0), weather, frame
        )
        east, north = wind(frame.up[None], state.systems, state.scales, state.t, False)[
            0
        ]
        assert winds.speed_mps == pytest.approx(math.hypot(east, north))
        toward = np.radians(winds.toward_deg)
        assert east == pytest.approx(winds.speed_mps * math.sin(toward), abs=1e-9)
        assert north == pytest.approx(winds.speed_mps * math.cos(toward), abs=1e-9)
        jet = max(j.speed for j in state.jets)
        high = upper_wind_at(weather, frame.up) * jet
        assert winds.high_speed_mps == pytest.approx(float(np.hypot(*high)))
        assert 0.0 <= winds.high_speed_mps <= 1.5 * jet
        assert (winds.boil, winds.morph) == (0.5, 2.0)
