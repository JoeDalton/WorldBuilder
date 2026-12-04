"""A body's climate as the world file writes it (world_builder.climate): every
knob reaches the engine's weather and genera, towers land at their lat/lon,
the settings cap the genera, the temperatures and humidity are the
terrain's."""

from dataclasses import fields, replace

import numpy as np
import pytest

from world_builder.climate import (
    GENERA_CAPS,
    CirrusFamilyLook,
    ClimateLook,
    CloudCoverLook,
    CloudsLook,
    SystemPin,
    TowerPin,
    UpperWindLook,
    WeatherLook,
    clouds_seed,
    eruption_features,
    genera_spec,
    tower_feature,
    weather_spec,
)
from world_builder.clouds.cloud import CloudSettings
from world_builder.clouds.genera import _feature_dirs
from world_builder.clouds.synoptic.presets import Preset
from world_builder.clouds.weather import WeatherSpec, derived_seed
from world_builder.config import Context, build, dump_yaml, parse_yaml, to_config
from world_builder.quality import QualityLevel
from world_builder.terrain.chart import TangentFrame
from world_builder.terrain.planet import HumidityParams, Planet, TemperatureParams
from world_builder.world_file import load_planet

PLANET = load_planet("earthlike")

#: Every knob away from its default
CLIMATE = ClimateLook(
    temperature=TemperatureParams(5.0, 4.0, 30.0, 0.005, 100e3, 3),
    humidity=HumidityParams(0.4, 0.2, 90e3, 3),
    weather=WeatherLook(
        seed=5,
        snapshot_time_s=60.0,
        pressure_systems=False,
        thermal_equator_lat_deg=3.0,
        pins=(
            SystemPin(15.0, 150.0, Preset.HURRICANE, 30.0),
            TowerPin(42.3, 10.0, "cumulonimbus", 6000.0, 1.0),
        ),
        upper_wind=UpperWindLook(
            jet_stream_by_latitude=((30.0, 1.0),), pressure_system_wind_ratio=0.5
        ),
        clouds=CloudsLook(
            noise_seed=9,
            convective_base_altitude_m=2000.0,
            stratus_base_altitude_m=800.0,
            cover=CloudCoverLook(
                background_by_latitude=((0.0, 0.5), (90.0, 0.2)),
                background_bias=0.05,
                edge_softness=0.2,
                dry_air_factor=0.2,
                hot_desert_loss=0.5,
                over_sea_gain=0.1,
                windward_slope_gain=0.2,
                windward_slope_scale=0.05,
                terrain_smoothing_wavelength_m=50e3,
                mesoscale_wavelength_m=100e3,
                mesoscale_strength=0.3,
            ),
            cirrus_family=CirrusFamilyLook(
                base_altitude_m=10000.0,
                thickness_m=1200.0,
                background_by_latitude=((0.0, 0.3),),
                background_bias=-0.1,
                pressure_system_share=0.8,
                mesoscale_strength=0.2,
            ),
        ),
    ),
)


def test_weather_spec_takes_every_weather_and_cover_knob():
    spec = weather_spec(CLIMATE, PLANET)
    expected = {
        "planet": PLANET,
        "seed": 5,
        "time_s": 60.0,
        "systems": False,
        "zonal": ((0.0, 0.5), (90.0, 0.2)),
        "season_deg": 3.0,
        "meso_wavelength_m": 100e3,
        "meso_strength": 0.3,
        "dry_floor": 0.2,
        "desert_clearing": 0.5,
        "maritime": 0.1,
        "orographic": 0.2,
        "orographic_slope": 0.05,
        "climate_wavelength_m": 50e3,
        "jets": ((30.0, 1.0),),
        "jet_vortex": 0.5,
        "cirrus_zonal": ((0.0, 0.3),),
        "cirrus_shield": 0.8,
        "cirrus_meso": 0.2,
        "cloud_amount": 0.05,
        "cloud_contrast": 0.2,
        "cirrus_amount": -0.1,
    }
    # Every field of the engine's weather is set from the climate
    assert set(expected) | {"pins"} == {f.name for f in fields(WeatherSpec)}
    for name, value in expected.items():
        assert getattr(spec, name) == value, name
    (pin,) = spec.pins  # the system pin; the tower is the genera's
    assert (pin.lat_deg, pin.lon_deg, pin.preset, pin.heading_deg) == (
        15.0,
        150.0,
        Preset.HURRICANE,
        30.0,
    )


def test_the_temperatures_and_humidity_are_the_terrain_s():
    assert CLIMATE.terrain_climate.temperature == CLIMATE.temperature
    assert CLIMATE.terrain_climate.humidity == CLIMATE.humidity
    own = ClimateLook.of(PLANET, None)
    assert own.terrain_climate == PLANET.climate and own.weather is None


def test_a_climate_without_weather_has_no_weather_spec():
    with pytest.raises(ValueError, match="without weather"):
        weather_spec(replace(CLIMATE, weather=None), PLANET)


def test_null_seeds_are_the_planet_s():
    climate = ClimateLook()
    assert weather_spec(climate, PLANET).seed == derived_seed(PLANET.seed, "weather")
    assert clouds_seed(CloudsLook(), PLANET) == derived_seed(PLANET.seed, "clouds")
    assert clouds_seed(CloudsLook(noise_seed=3), PLANET) == 3


ALL = CloudSettings(genera="all")


@pytest.mark.parametrize(("lat", "lon"), [(42.3, 10.0), (-60.0, -150.0), (0.0, 0.0)])
def test_tower_pins_land_at_their_lat_lon(lat, lon):
    pin = TowerPin(lat, lon, "cumulonimbus", 6000.0, 1.0)
    climate = replace(CLIMATE, weather=replace(CLIMATE.weather, pins=(pin,)))
    spec = genera_spec(climate, weather_spec(climate, PLANET), ALL)
    ((feature, centre, angle),) = _feature_dirs(spec)
    target = np.asarray(TangentFrame.at(lat, lon).up)
    assert np.linalg.norm(centre - target) * PLANET.radius_m < 1.0
    assert feature == tower_feature(pin, PLANET.radius_m)
    assert angle == pytest.approx(6000.0 / PLANET.radius_m)


def test_genera_spec_takes_the_clouds_knobs():
    spec = genera_spec(CLIMATE, weather_spec(CLIMATE, PLANET), ALL)
    assert spec.focus_deg == (0.0, 0.0)
    assert spec.stratus_altitude_m == 800.0
    assert spec.high_slab_m == (10000.0, 1200.0)
    assert spec.cirrus_weather and spec.background
    assert [f.genus for f in spec.features] == ["cumulonimbus"]


@pytest.mark.parametrize(
    ("level", "cap"),
    [
        (QualityLevel.LOW, "convective"),
        (QualityLevel.MID, "convective"),
        (QualityLevel.HIGH, "stratiform"),
        (QualityLevel.ULTRA, "all"),
    ],
)
def test_genera_cap_sets_the_drawn_genera(level, cap):
    settings = CloudSettings.preset(level)
    assert settings.genera == cap
    spec = genera_spec(CLIMATE, weather_spec(CLIMATE, PLANET), settings)
    assert spec.genera == GENERA_CAPS[cap]
    assert spec.genera[0] == "convective"
    assert spec.cirrus_weather


def test_a_climate_without_clouds_has_no_genera():
    climate = replace(CLIMATE, weather=replace(CLIMATE.weather, clouds=None))
    with pytest.raises(ValueError, match="without clouds"):
        genera_spec(climate, weather_spec(climate, PLANET), CloudSettings())


def test_climate_round_trips_with_both_pins():
    text = dump_yaml(to_config(CLIMATE))
    data = parse_yaml(text)
    assert [p["type"] for p in data["weather"]["pins"]] == ["system_pin", "tower_pin"]
    assert build(ClimateLook, data, Context(), "climate") == CLIMATE


def test_each_erupting_volcano_stands_a_pyrocumulus_in_its_crater():
    """A pyrocumulus over each erupting volcano: at its lat/lon, its base in
    its crater at the level a lava_river volcano's lake holds (an erupting
    one holds no lake), from a vent well narrower than the crater."""
    from world_builder.clouds.genera import PYROCUMULUS
    from world_builder.terrain.rivers import LAKE_DROP
    from world_builder.terrain.volcanoes import VolcanoKind

    planet = load_planet("volcanic").resolved()
    erupting = [v for v in planet.volcanoes if v.kind is VolcanoKind.ERUPTING]
    features = eruption_features(planet)
    assert len(features) == len(erupting) >= 1
    climate = ClimateLook.of(planet, CLIMATE.weather)
    spec = genera_spec(climate, weather_spec(climate, planet), CloudSettings())
    placed = [(f, c) for f, c, _ in _feature_dirs(spec) if f.genus == PYROCUMULUS]
    assert [f for f, _ in placed] == list(features)
    for index, volcano in enumerate(planet.volcanoes):
        if volcano.kind is not VolcanoKind.ERUPTING:
            continue
        feature, centre = placed[erupting.index(volcano)]
        assert centre == pytest.approx(np.asarray(volcano.centre), abs=1e-9)
        # No lake in its crater
        assert not any(
            np.allclose(k.centre, volcano.centre, atol=1e-9)
            for k in planet.river_paths.lakes
        )
        ground = Planet(planet)
        floor = ground.volcano_base(index) + volcano.floor_height_m
        level = floor + (1.0 - LAKE_DROP) * volcano.crater_depth_m
        assert feature.base_m == pytest.approx(level)
        assert 0.4 * volcano.crater_radius_m < feature.vent_radius_m
        assert feature.vent_radius_m < 0.8 * volcano.crater_radius_m
        assert feature.radius_m > volcano.crater_radius_m
        assert feature.coverage == 1.0


def test_an_untraced_planets_pyrocumulus_stands_at_the_same_level():
    planet = load_planet("volcanic")
    assert eruption_features(planet) == eruption_features(planet.resolved())


def test_no_pyrocumulus_without_erupting_volcanoes():
    assert eruption_features(PLANET) == ()
