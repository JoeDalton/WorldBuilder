"""
A body's climate, weather, winds and clouds as a world file writes them::

    climate:                    # ClimateLook
      temperature: {...}        # terrain.planet.TemperatureParams
      humidity: {...}           # terrain.planet.HumidityParams
      weather:                  # WeatherLook, or null: none (no clouds)
        seed, snapshot_time_s, pressure_systems, thermal_equator_lat_deg
        pins: [...]             # SystemPin / TowerPin, at lat/lon
        upper_wind: {...}       # UpperWindLook
        clouds:                 # CloudsLook, or null: a clear sky
          noise_seed, convective_base_altitude_m, stratus_base_altitude_m
          cover: {...}          # CloudCoverLook: how much, where
          cirrus_family: {...}  # CirrusFamilyLook
          motion: {...}         # motion.CloudWind
          lighting: {...}       # CloudLightingLook

The temperature and humidity are the terrain's (its biomes, its snow, its
deserts: :class:`terrain.planet.ClimateParams`); the body gives them to it.
The engine takes the weather apart (:func:`weather_spec`,
:func:`genera_spec`): the weather is a :class:`clouds.weather.WeatherSpec`,
the clouds by genus a :class:`clouds.genera.GeneraSpec` whose genera the
weather decides and the quality settings cap (:data:`GENERA_CAPS`; the
lowest the convective clouds alone). Positions are latitude and
longitude: a planet's origin is lat 0, lon 0; angles are compass bearings
(degrees clockwise from north).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from world_builder.clouds.cloud import CloudSettings
from world_builder.clouds.genera import HIGH_SLAB, PYROCUMULUS, Feature, GeneraSpec
from world_builder.clouds.motion import CloudWind
from world_builder.clouds.synoptic.presets import Preset, WeatherPin
from world_builder.clouds.weather import WeatherSpec, derived_seed
from world_builder.terrain.chart import TangentFrame, dirs_from_latlon
from world_builder.terrain.planet import (
    ClimateParams,
    HumidityParams,
    PlanetSpec,
    TemperatureParams,
)

__all__ = [
    "GENERA_CAPS",
    "CirrusFamilyLook",
    "ClimateLook",
    "CloudCoverLook",
    "CloudLightingLook",
    "CloudsLook",
    "SystemPin",
    "TowerPin",
    "UpperWindLook",
    "WeatherLook",
    "clouds_seed",
    "genera_spec",
    "tower_feature",
    "eruption_features",
    "weather_spec",
]

#: (|latitude| degrees, value) control points
Pairs = tuple[tuple[float, float], ...]

#: The genera drawn under each value of ``CloudSettings.genera`` (the
#: weather decides where each is), the cirrus family above each: the
#: convective clouds alone (the cheapest); with the stratus family; all.
GENERA_CAPS: dict[str, tuple[str, ...]] = {
    "convective": ("convective",),
    "stratiform": ("convective", "stratus", "stratocumulus", "nimbostratus"),
    "all": GeneraSpec.__dataclass_fields__["genera"].default,
}


@dataclass(frozen=True)
class SystemPin:
    """A synoptic preset pinned at a place, at the weather's snapshot time:
    the weather's systems form round it
    (:class:`synoptic.presets.WeatherPin`).

    :ivar lat_deg: its latitude, degrees
    :ivar lon_deg: its longitude, degrees
    :ivar preset: what is there (fair_high, cold_front, thunderstorms,
        hurricane, ...)
    :ivar long_axis_heading_deg: the compass bearing of its long axis (a
        front's line, a squall line), degrees clockwise from north; None: 90
        (east), the westerlies'
    """

    lat_deg: float
    lon_deg: float
    preset: Preset
    long_axis_heading_deg: float | None = None


@dataclass(frozen=True)
class TowerPin:
    """A disc of one genus at a place (a cumulonimbus, a congestus, a patch of
    stratus...), painted into the genera's maps over the weather's.

    :ivar lat_deg: its centre's latitude, degrees
    :ivar lon_deg: its longitude, degrees
    :ivar genus: its genus (:class:`clouds.genera.Feature`'s)
    :ivar radius_m: its radius, metres; it fades out over its outer third
    :ivar core_coverage: the share of its columns holding cloud at its core
    """

    lat_deg: float
    lon_deg: float
    genus: str
    radius_m: float
    core_coverage: float = 0.6


@dataclass(frozen=True)
class UpperWindLook:
    """The weather's upper wind, near the tropopause: it blows the cirrus and
    the anvils.

    :ivar jet_stream_by_latitude: (|latitude| degrees, eastward wind, the
        fastest 1) control points of a steady zonal wind replacing the
        meandering jet streams; None: the planet's own jets
    :ivar pressure_system_wind_ratio: the lows' and highs' upper wind at its
        fastest, relative to the fastest jet's
    """

    jet_stream_by_latitude: Pairs | None = None
    pressure_system_wind_ratio: float = 0.8


@dataclass(frozen=True)
class CloudCoverLook:
    """How much of the sky the low and middle clouds cover, and where: a
    fair-weather background by latitude, moved by the climate and the
    terrain, under the systems' own cover.

    :ivar background_by_latitude: (|latitude| degrees, coverage) control
        points of the fair-weather background, measured from the thermal
        equator; None: the planet's own (from its rotation and size)
    :ivar background_bias: added to the background: positive cloudier,
        negative clearer (+-0.1 moves the cover about +-10 points)
    :ivar edge_softness: the half-width of the cover's threshold: small,
        clear skies and decks with sharp edges; large, a softer cover
    :ivar dry_air_factor: what the background is multiplied by where the
        humidity is 0 (1 where it is 1)
    :ivar hot_desert_loss: the share of the cover hot, dry land loses
    :ivar over_sea_gain: the cover added over the sea
    :ivar windward_slope_gain: the cover added on a steep windward slope of
        humid land (and taken in its lee)
    :ivar windward_slope_scale: the slope along the wind (rise over run) that
        gives 76 % of that gain (tanh 1)
    :ivar terrain_smoothing_wavelength_m: the smallest relief and climate
        features the cover follows, metres
    :ivar mesoscale_wavelength_m: the largest feature of the cover's
        mesoscale texture (the cloud streets and clusters between the
        systems), metres
    :ivar mesoscale_strength: that texture's amplitude, in coverage
    """

    background_by_latitude: Pairs | None = None
    background_bias: float = 0.0
    edge_softness: float = 0.10
    dry_air_factor: float = 0.12
    hot_desert_loss: float = 0.6
    over_sea_gain: float = 0.08
    windward_slope_gain: float = 0.3
    windward_slope_scale: float = 0.03
    terrain_smoothing_wavelength_m: float = 60e3
    mesoscale_wavelength_m: float = 160e3
    mesoscale_strength: float = 0.4


@dataclass(frozen=True)
class CirrusFamilyLook:
    """The cirrus, cirrostratus and cirrocumulus: set here only, the weather
    deciding where each is.

    :ivar base_altitude_m: their slab's base above sea level, metres (above
        the convective clouds' top, inside the air)
    :ivar thickness_m: their slab's thickness, metres
    :ivar background_by_latitude: (|latitude| degrees, cover) control points
        of their fair-weather background; None: the planet's own
    :ivar background_bias: added to that background (as the cover's
        :attr:`CloudCoverLook.background_bias`)
    :ivar pressure_system_share: the share of the systems' own cirrus (the
        fronts' shields, the cyclones' outflow) kept
    :ivar mesoscale_strength: the amplitude of their cover's mesoscale texture
    """

    base_altitude_m: float = HIGH_SLAB[0]
    thickness_m: float = HIGH_SLAB[1]
    background_by_latitude: Pairs | None = None
    background_bias: float = 0.0
    pressure_system_share: float = 1.0
    mesoscale_strength: float = 0.3

    @property
    def slab_m(self) -> tuple[float, float]:
        """:returns: (base, thickness) above sea level, metres"""
        return (self.base_altitude_m, self.thickness_m)


@dataclass(frozen=True)
class CloudLightingLook:
    """How the clouds are lit (the clouds', not the air's).

    :ivar cloud_sunlight_gain: the clouds' direct sunlight gain
    :ivar cloud_skylight_gain: the clouds' ambient sky light weight
    :ivar cloud_base_skylight: the share of sky light reaching the clouds'
        base
    :ivar cloud_albedo: the clouds' colour, linear: every light they send
        back is multiplied by it (1, 1, 1: white water clouds; a volcanic
        world's ash grey); it does not change how much light they let
        through
    """

    cloud_sunlight_gain: float = 2.8
    cloud_skylight_gain: float = 0.35
    cloud_base_skylight: float = 0.55
    cloud_albedo: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        albedo = self.cloud_albedo
        if len(albedo) != 3 or not all(0.0 <= c <= 1.0 for c in albedo):
            raise ValueError(f"cloud_albedo: an RGB colour in [0, 1] (got {albedo})")


@dataclass(frozen=True)
class CloudsLook:
    """A planet's clouds: the weather decides their genera (capped by
    ``CloudSettings.genera``) and where they are.

    :ivar noise_seed: the seed of the noise shaping them; None: from the
        planet's (:func:`clouds_seed`)
    :ivar convective_base_altitude_m: the convective clouds' base above sea
        level, metres
    :ivar stratus_base_altitude_m: the stratiform clouds' base above sea
        level, metres
    :ivar cover: how much of the sky they cover, and where
    :ivar cirrus_family: the high clouds
    :ivar motion: how they move with the game time; None: they stand
    :ivar lighting: how they are lit
    """

    noise_seed: int | None = None
    convective_base_altitude_m: float = 2200.0
    stratus_base_altitude_m: float = 900.0
    cover: CloudCoverLook = field(default_factory=CloudCoverLook)
    cirrus_family: CirrusFamilyLook = field(default_factory=CirrusFamilyLook)
    motion: CloudWind | None = field(default_factory=CloudWind)
    lighting: CloudLightingLook = field(default_factory=CloudLightingLook)


@dataclass(frozen=True)
class WeatherLook:
    """What moves: the pressure systems, the pins, the upper wind, the
    clouds.

    :ivar seed: the jets', the systems' and the cover texture's seed; None:
        from the planet's (:func:`clouds.weather.derived_seed`)
    :ivar snapshot_time_s: the moment the weather is taken at, seconds (the
        systems do not move with the game's clock: only the clouds drift
        through them)
    :ivar pressure_systems: False for a weather without systems (no lows,
        highs or tropical cyclones): the background cover alone
    :ivar thermal_equator_lat_deg: the latitude the weather's belts (the
        tropical rain belt, the subtropical deserts, the jets) are centred
        on, degrees, positive north: 0 at the equinoxes, toward the summer
        hemisphere otherwise (about +-5 to 10 on Earth)
    :ivar pins: presets and towers placed at lat/lon, the systems formed
        round them
    :ivar upper_wind: the upper wind
    :ivar clouds: the clouds; None: a clear sky
    """

    seed: int | None = None
    snapshot_time_s: float = 0.0
    pressure_systems: bool = True
    thermal_equator_lat_deg: float = 0.0
    pins: tuple[SystemPin | TowerPin, ...] = ()
    upper_wind: UpperWindLook = field(default_factory=UpperWindLook)
    clouds: CloudsLook | None = field(default_factory=CloudsLook)


@dataclass(frozen=True)
class ClimateLook:
    """A body's climate: its temperatures and humidity (its terrain's), and
    its weather.

    :ivar temperature: the temperatures (the terrain's biomes and snow, the
        weather's deserts)
    :ivar humidity: the humidity (the same, and the cover over land)
    :ivar weather: the weather; None: none (no clouds, no air needed)
    """

    temperature: TemperatureParams = field(default_factory=TemperatureParams)
    humidity: HumidityParams = field(default_factory=HumidityParams)
    weather: WeatherLook | None = field(default_factory=WeatherLook)

    @property
    def terrain_climate(self) -> ClimateParams:
        """:returns: the terrain's part (:attr:`PlanetSpec.climate`)"""
        return ClimateParams(self.temperature, self.humidity)

    @classmethod
    def of(cls, spec: PlanetSpec, weather: WeatherLook | None = None) -> ClimateLook:
        """:returns: *spec*'s own temperatures and humidity, with *weather*"""
        return cls(spec.climate.temperature, spec.climate.humidity, weather)


def weather_spec(climate: ClimateLook, planet: PlanetSpec) -> WeatherSpec:
    """:returns: the engine's weather for *climate* on *planet* (a null seed
    the planet's own)

    :raises ValueError: a climate without weather
    """
    weather = climate.weather
    if weather is None:
        raise ValueError("a climate without weather has no weather spec")
    clouds = weather.clouds or CloudsLook()
    cover = clouds.cover
    cirrus = clouds.cirrus_family
    seed = (
        derived_seed(planet.seed, "weather") if weather.seed is None else weather.seed
    )
    return WeatherSpec(
        planet,
        seed=seed,
        time_s=weather.snapshot_time_s,
        systems=weather.pressure_systems,
        pins=tuple(
            WeatherPin(p.lat_deg, p.lon_deg, p.preset, p.long_axis_heading_deg)
            for p in weather.pins
            if isinstance(p, SystemPin)
        ),
        zonal=cover.background_by_latitude,
        season_deg=weather.thermal_equator_lat_deg,
        meso_wavelength_m=cover.mesoscale_wavelength_m,
        meso_strength=cover.mesoscale_strength,
        dry_floor=cover.dry_air_factor,
        desert_clearing=cover.hot_desert_loss,
        maritime=cover.over_sea_gain,
        orographic=cover.windward_slope_gain,
        orographic_slope=cover.windward_slope_scale,
        climate_wavelength_m=cover.terrain_smoothing_wavelength_m,
        jets=weather.upper_wind.jet_stream_by_latitude,
        jet_vortex=weather.upper_wind.pressure_system_wind_ratio,
        cirrus_zonal=cirrus.background_by_latitude,
        cirrus_shield=cirrus.pressure_system_share,
        cirrus_meso=cirrus.mesoscale_strength,
        cloud_amount=cover.background_bias,
        cloud_contrast=cover.edge_softness,
        cirrus_amount=cirrus.background_bias,
    )


def clouds_seed(clouds: CloudsLook, planet: PlanetSpec) -> int:
    """:returns: the clouds' noise seed (a null one the planet's own)"""
    if clouds.noise_seed is None:
        return derived_seed(planet.seed, "clouds")
    return clouds.noise_seed


#: The origin the engine places towers from (east and north metres)
_ORIGIN = TangentFrame.at(0.0, 0.0)


#: An erupting volcano's pyrocumulus: its radius against its crater's, and
#: at least; its vent's radius against its crater's
PYRO_RADIUS_SHARE = 5.0
PYRO_MIN_RADIUS_M = 6000.0
PYRO_VENT_SHARE = 0.6


def _ground_offset(
    lat_deg: float, lon_deg: float, radius_m: float
) -> tuple[float, float]:
    """:returns: east and north metres from lat 0, lon 0 to the point along
    the ground (the genera place features by that offset's great circle:
    exact anywhere but the antipode)"""
    d = dirs_from_latlon(lat_deg, lon_deg)[0]
    up = np.asarray(_ORIGIN.up)
    cos = float(np.clip(d @ up, -1.0, 1.0))
    offset = math.acos(cos)
    side = d - cos * up
    norm = float(np.linalg.norm(side))
    if norm < 1e-12:  # the origin, or its antipode (any heading reaches it)
        east, north = (0.0 if cos > 0.0 else math.pi * radius_m), 0.0
    else:
        side /= norm
        east = offset * radius_m * float(side @ np.asarray(_ORIGIN.east))
        north = offset * radius_m * float(side @ np.asarray(_ORIGIN.north))
    return east, north


def tower_feature(pin: TowerPin, radius_m: float) -> Feature:
    """:returns: *pin* as the genera's feature, east and north metres from lat
    0, lon 0 along the ground (:func:`_ground_offset`)"""
    east, north = _ground_offset(pin.lat_deg, pin.lon_deg, radius_m)
    return Feature(east, north, pin.radius_m, pin.genus, pin.core_coverage)


def eruption_features(planet: PlanetSpec) -> tuple[Feature, ...]:
    """:returns: a pyrocumulus over each of *planet*'s erupting volcanoes
    (:class:`terrain.volcanoes.Volcano`): a cumulonimbus, wholly covered,
    its base in its crater, at the level a lava_river volcano's lake holds
    (:func:`terrain.rivers.find_lake`; an erupting one holds none), from a
    vent well narrower than the crater (:data:`genera.PYROCUMULUS`)"""
    from world_builder.terrain.rivers import find_lake
    from world_builder.terrain.volcanoes import VolcanoKind

    out = []
    for index, v in enumerate(getattr(planet, "volcanoes", ())):
        if v.kind is not VolcanoKind.ERUPTING:
            continue
        level = find_lake(planet, index).surface_m
        east, north = _ground_offset(v.lat_deg, v.lon_deg, planet.radius_m)
        out.append(
            Feature(
                east,
                north,
                max(PYRO_RADIUS_SHARE * v.crater_radius_m, PYRO_MIN_RADIUS_M),
                PYROCUMULUS,
                1.0,
                base_m=level,
                vent_radius_m=PYRO_VENT_SHARE * v.crater_radius_m,
            )
        )
    return tuple(out)


def genera_spec(
    climate: ClimateLook, weather: WeatherSpec, settings: CloudSettings
) -> GeneraSpec:
    """:returns: the engine's clouds by genus for *climate*: the genera
    *settings* allow (:data:`GENERA_CAPS`), its towers and the erupting
    volcanoes' pyrocumulus (:func:`eruption_features`), its slabs

    :raises ValueError: a climate without clouds
    """
    clouds = None if climate.weather is None else climate.weather.clouds
    if clouds is None:
        raise ValueError("a climate without clouds has no genera")
    genera = GENERA_CAPS[settings.genera]
    radius = weather.planet.radius_m
    towers = [p for p in climate.weather.pins if isinstance(p, TowerPin)]
    return GeneraSpec(
        weather,
        focus_deg=(0.0, 0.0),
        features=(
            *(tower_feature(p, radius) for p in towers),
            *eruption_features(weather.planet),
        ),
        stratus_altitude_m=clouds.stratus_base_altitude_m,
        genera=genera,
        high_slab_m=clouds.cirrus_family.slab_m,
        cirrus_weather=True,
    )
