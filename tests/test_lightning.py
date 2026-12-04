"""
Lightning in the thunderstorms (world_builder.clouds.lightning,
cloud_flash_pass.glsl, cloud_flash.glsl): the storms found, the scheduler's
bolts and flashes as a pure function of the time, and the flash pass's
shaders and modes.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from world_builder.clouds import march
from world_builder.clouds.genera import Feature, GeneraSpec
from world_builder.clouds.lightning import (
    LIGHTNING_REACH_M,
    MAX_FLASHES,
    LightningRates,
    LightningScheduler,
    StormSite,
    storm_sites,
)
from world_builder.clouds.synoptic.presets import Preset, WeatherPin
from world_builder.clouds.weather import WeatherSpec
from world_builder.plasma import BoltShape
from world_builder.world_file import load_planet

PLANET = load_planet("earthlike")
SHADERS = Path(march.__file__).resolve().parent / "shaders"
RADIUS = 6.0e6


def _site(index=0, radius=6e3):
    return StormSite(np.array([0.0, 0.0, 1.0]), radius, 1500.0, 12e3, index)


def test_sites_of_the_default_features():
    genera = GeneraSpec(WeatherSpec(PLANET))
    sites = storm_sites(genera, 1500.0, 12e3)
    storms = [f for f in genera.features if f.genus == "cumulonimbus"]
    assert len(sites) == len(storms) >= 1
    for site in sites:
        assert np.linalg.norm(site.centre) == pytest.approx(1.0)
        assert site.base_m < site.top_m
    assert [s.index for s in sites] == list(range(len(sites)))


def test_no_sites_without_storms():
    genera = GeneraSpec(
        WeatherSpec(PLANET), features=(Feature(0.0, 0.0, 5e3, "stratus", 0.8),)
    )
    assert storm_sites(genera, 1500.0, 12e3) == []


def test_a_thunderstorm_pin_is_a_site():
    weather = WeatherSpec(PLANET, pins=(WeatherPin(5.0, 10.0, Preset.THUNDERSTORMS),))
    genera = GeneraSpec(weather, features=())
    sites = storm_sites(genera, 1500.0, 12e3)
    assert len(sites) == 1
    lat = np.degrees(np.arcsin(sites[0].centre[2]))
    assert lat == pytest.approx(5.0, abs=1e-6)


def test_scheduler_is_a_function_of_the_time():
    a = LightningScheduler([_site(0), _site(1)], RADIUS)
    b = LightningScheduler([_site(0), _site(1)], RADIUS)
    for t in np.linspace(0.0, 60.0, 37):
        assert [s.key for s in a.strikes(t)] == [s.key for s in b.strikes(t)]
        fa, fb = a.flashes(t), b.flashes(t)
        assert len(fa) == len(fb)
        for x, y in zip(fa, fb):
            np.testing.assert_array_equal(x.position, y.position)


def test_strike_rate_matches_its_chance():
    rates = LightningRates(strike_period=1.0, strike_chance=0.2, channels=3)
    scheduler = LightningScheduler([_site(0)], RADIUS, rates)
    keys = set()
    # Every 0.1 s: shorter than a strike's life, none missed
    assert scheduler.timeline.duration > 0.1
    for t in np.arange(0.0, 1000.0, 0.1):
        keys |= {s.key for s in scheduler.strikes(float(t))}
    per_second = len(keys) / 1000.0
    assert per_second == pytest.approx(rates.channels * rates.strike_chance, rel=0.2)


def test_strikes_run_from_the_cloud_base_to_the_ground():
    rates = LightningRates(strike_chance=1.0)
    scheduler = LightningScheduler([_site(0)], RADIUS, rates)
    strikes = []
    for t in np.arange(5.0, 10.0, 0.05):  # a moment a strike is lit
        strikes = scheduler.strikes(float(t))
        if strikes:
            break
    assert strikes
    for strike in strikes:
        assert np.linalg.norm(strike.top) - RADIUS == pytest.approx(
            0.9 * 1500.0, abs=100.0
        )
        assert np.linalg.norm(strike.bottom) == pytest.approx(RADIUS)
        branches = strike.branches(BoltShape())
        np.testing.assert_allclose(
            branches[0].points[-1], strike.bottom - strike.top, atol=1e-6
        )


def test_flashes_capped_and_nearest_first():
    rates = LightningRates(strike_chance=1.0, internal_chance=1.0)
    sites = [_site(i) for i in range(6)]
    scheduler = LightningScheduler(sites, RADIUS, rates)
    camera = np.array([0.0, 0.0, RADIUS + 1000.0])
    found = False
    for t in np.linspace(1.0, 20.0, 50):
        flashes = scheduler.flashes(float(t), camera)
        assert len(flashes) <= MAX_FLASHES
        distances = [np.linalg.norm(f.position - camera) for f in flashes]
        assert distances == sorted(distances)
        found |= len(flashes) == MAX_FLASHES
    assert found


def test_far_storms_do_not_flash():
    rates = LightningRates(strike_chance=1.0, internal_chance=1.0)
    scheduler = LightningScheduler([_site(0)], RADIUS, rates)
    near = np.array([0.0, 0.0, RADIUS + 0.9 * LIGHTNING_REACH_M])
    far = np.array([0.0, 0.0, RADIUS + 1.1 * LIGHTNING_REACH_M])
    times = np.linspace(1.0, 20.0, 50)
    assert any(scheduler.flashes(float(t), near) for t in times)
    assert not any(scheduler.flashes(float(t), far) for t in times)
    assert scheduler.flashes(1.0)  # no camera: every storm


def test_flashes_carried_by_the_wind():
    rates = LightningRates(internal_chance=1.0, strike_chance=0.0)
    scheduler = LightningScheduler([_site(0)], RADIUS, rates)
    shift = np.array([100.0, 0.0, 0.0])
    still = scheduler.flashes(3.3)
    moved = scheduler.flashes(3.3, carry=lambda p: p + shift)
    np.testing.assert_allclose(moved[0].position, still[0].position + shift)


def test_max_flashes_agree():
    glsl = (SHADERS / "cloud_flash_pass.glsl").read_text()
    shader = int(re.search(r"const int MAX_FLASHES = (\d+);", glsl).group(1))
    assert shader == MAX_FLASHES == march.MAX_FLASHES


def test_composite_lights_the_cloud_with_the_flash_pass():
    composite = (SHADERS / "cloud_composite.frag").read_text()
    assert '#pragma include "cloud_flash.glsl"' in composite
    assert "cloudFlashed(cloud, distance / 1000.0)" in composite
    flash = (SHADERS / "cloud_flash.glsl").read_text()
    assert "uFlashCount <= 0" in flash  # no flash, no cost
    assert "uniform sampler2D uFlash;" in flash


@pytest.mark.parametrize("recipes", [False, True])
def test_flash_pass_is_the_march_without_its_main(recipes):
    fragment = (SHADERS / march.flash_fragment(recipes)).read_text()
    assert "#define CLOUD_FLASH_PASS" in fragment
    assert ("#define CLOUD_RECIPES" in fragment) == recipes
    assert fragment.index('"cloud_march.glsl"') < fragment.index(
        '"cloud_flash_pass.glsl"'
    )
    glsl = (SHADERS / "cloud_march.glsl").read_text()
    guard = glsl.index("#ifndef CLOUD_FLASH_PASS")
    assert guard < glsl.index("void main()") and glsl.rstrip().endswith(
        "#endif  // CLOUD_FLASH_PASS"
    )


def test_a_pyrocumulus_is_a_storm_over_its_funnel():
    """An erupting volcano's pyrocumulus holds a thunderstorm, from where its
    funnel reaches its full radius up to the slab's top."""
    from world_builder.clouds.genera import PYRO_SHELF_SHARE, PYROCUMULUS

    pyro = Feature(0.0, 0.0, 6e3, PYROCUMULUS, 1.0, base_m=4000.0, vent_radius_m=900.0)
    genera = GeneraSpec(WeatherSpec(PLANET), features=(pyro,))
    sites = storm_sites(genera, 1500.0, 12e3)
    assert len(sites) == 1
    assert sites[0].radius_m == pytest.approx(6e3)
    assert sites[0].base_m == pytest.approx(4000.0 + PYRO_SHELF_SHARE * 8000.0)
    assert sites[0].top_m == pytest.approx(12e3)
