"""
Rewrite world files (and the body files they link) from the old weather
syntax to the new one, in place::

    python scripts/migrate_world.py FILE.yaml [FILE.yaml ...] [--dry-run]

What changes (docs/superpowers/specs/2026-12-02-world-file-climate-design.md):

- a body's ``clouds`` block and its terrain's ``climate`` block become one
  ``climate`` block, every key with an explicit name: the terrain's
  temperatures and humidity under ``climate.temperature`` and
  ``climate.humidity``, the weather under ``climate.weather`` (null without
  clouds), its upper wind under ``weather.upper_wind``, the clouds under
  ``weather.clouds`` with the genera's keys, their cover's knobs under
  ``clouds.cover``, the cirrus knobs under ``clouds.cirrus_family``, the
  motion under ``clouds.motion``, the lighting under ``clouds.lighting``;
- the weather's pins and the genera's features become one list of
  ``system_pin`` and ``tower_pin`` entries at lat/lon (a pin's heading turned
  into a compass bearing, a feature's east/north metres from ``focus_deg``
  into its lat/lon);
- ``terrain.has_ocean`` and ``terrain.reference_lat_deg`` /
  ``reference_lon_deg`` are dropped (a body has a sea when it has an
  ``ocean``; the origin is lat 0, lon 0);
- the weather's seed 11 and the clouds' seed 7 (the old defaults) become
  null: derived from the planet's seed.

Every line outside the replaced blocks keeps its text and comment; every key
of the new block gets a comment. What changed meaning is reported: a cloud
type other than cumulus, cirrus off, a genera list, the anvils' wind, a
clouds exposure other than the body's, seeds dropped. Positions given in
chart metres by a game's levels are not in these files: they move with the
chart's new origin.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from world_builder.clouds.cloud import PRESETS, CloudType
from world_builder.terrain.chart import TangentFrame, latlon

#: The old defaults the shipped files wrote: dropped for the derived seeds
OLD_WEATHER_SEED = 11
OLD_CLOUDS_SEED = 7
#: Where a key's comment starts (the shipped files' column)
COMMENT_COLUMN = 34

#: The new keys' comments (by key, or by its parent's key and itself)
COMMENTS = {
    "climate": (
        "its temperatures, humidity and weather (ClimateLook); null: none (no terrain)"
    ),
    "temperature": "the terrain's temperatures, degrees C (TemperatureParams)",
    "sea_level_mean_c": "the planet's mean temperature at sea level",
    "regional_variation_c": "the amplitude of its regional patches, plus or minus",
    "equator_to_pole_difference_c": "how much colder the poles are than the equator",
    "altitude_cooling_c_per_m": (
        "cooling per metre of altitude (6.5 C/km on Earth): what puts snow on peaks"
    ),
    "temperature.regional_wavelength_m": (
        "the regional patches' size, metres (scaled with the radius)"
    ),
    "temperature.regional_octaves": "their fractal detail (fbm octaves)",
    "humidity": "the terrain's humidity, in [0, 1] (HumidityParams)",
    "planet_mean": "the planet's mean humidity (0: airless, no weather)",
    "regional_variation": "the amplitude of its regional patches, plus or minus",
    "humidity.regional_wavelength_m": (
        "the regional patches' size, metres (scaled with the radius)"
    ),
    "humidity.regional_octaves": "their fractal detail (fbm octaves)",
    "weather": "what moves (WeatherLook); null: no weather (and no clouds)",
    "weather.seed": (
        "the jets', the systems' and the cover texture's seed; null: from the "
        "planet's seed"
    ),
    "snapshot_time_s": (
        "the moment the weather is taken at, seconds (the systems stand; the "
        "clouds drift)"
    ),
    "pressure_systems": (
        "false for a weather without lows, highs or tropical cyclones"
    ),
    "thermal_equator_lat_deg": (
        "latitude the weather's belts are centred on, degrees north (0: "
        "equinox; the seasons move it)"
    ),
    "pins": "presets and towers placed at lat/lon, the systems formed round them",
    "pin.type": "system_pin: a synoptic preset; tower_pin: one genus's disc",
    "pin.lat_deg": "its latitude, degrees",
    "pin.lon_deg": "its longitude, degrees",
    "pin.preset": (
        "fair_high, warm_front_approach, cold_front, thunderstorms, squall_line, "
        "hurricane, overcast_drizzle"
    ),
    "pin.long_axis_heading_deg": (
        "its long axis, compass degrees clockwise from north; null: 90, the westerlies'"
    ),
    "pin.genus": "its genus (cumulonimbus, congestus, stratus, ...)",
    "pin.radius_m": "its radius, metres; it fades out over its outer third",
    "pin.core_coverage": "the share of its columns holding cloud at its core",
    "upper_wind": (
        "the wind near the tropopause, blowing the cirrus and the anvils "
        "(UpperWindLook)"
    ),
    "jet_stream_by_latitude": (
        "(|latitude| degrees, eastward wind) control points of a steady wind "
        "replacing the jets; null: the planet's own"
    ),
    "pressure_system_wind_ratio": (
        "the lows' and highs' upper wind at its fastest, relative to the fastest jet's"
    ),
    "clouds": (
        "its clouds, the weather deciding their genera (CloudsLook); null: a clear "
        "sky (needs air)"
    ),
    "noise_seed": "the seed of the noise shaping them; null: from the planet's",
    "convective_base_altitude_m": "the convective clouds' base above sea level, metres",
    "stratus_base_altitude_m": "the stratiform clouds' base above sea level, metres",
    "cover": (
        "how much of the sky the low and middle clouds cover, and where "
        "(CloudCoverLook)"
    ),
    "cover.background_by_latitude": (
        "(|latitude| degrees, coverage) control points of the fair-weather "
        "background; null: the planet's own"
    ),
    "cover.background_bias": (
        "added to the background: + cloudier, - clearer (0.1: about 10 points)"
    ),
    "edge_softness": (
        "the half-width of the cover's threshold: small, sharp-edged decks; "
        "large, a softer cover"
    ),
    "dry_air_factor": "what the background is multiplied by where the air is dry",
    "hot_desert_loss": "the share of the cover hot, dry land loses",
    "over_sea_gain": "the cover added over the sea",
    "windward_slope_gain": (
        "the cover added on a steep windward slope of humid land (taken in the lee)"
    ),
    "windward_slope_scale": "the slope along the wind (rise / run) giving 76 % of it",
    "terrain_smoothing_wavelength_m": (
        "the smallest relief and climate features the cover follows, metres"
    ),
    "mesoscale_wavelength_m": (
        "the largest feature of the cover's mesoscale texture (cloud streets, "
        "clusters), metres"
    ),
    "cover.mesoscale_strength": "that texture's amplitude, in coverage",
    "cirrus_family": (
        "the cirrus, cirrostratus and cirrocumulus, set here only (CirrusFamilyLook)"
    ),
    "base_altitude_m": (
        "their slab's base above sea level, metres (above the convective clouds)"
    ),
    "thickness_m": "their slab's thickness, metres",
    "cirrus_family.background_by_latitude": (
        "(|latitude| degrees, cover) control points of their background; null: "
        "the planet's own"
    ),
    "cirrus_family.background_bias": "added to their background, as the cover's",
    "pressure_system_share": (
        "the share of the systems' own cirrus (fronts' shields, cyclones' outflow) kept"
    ),
    "cirrus_family.mesoscale_strength": (
        "the amplitude of their cover's mesoscale texture"
    ),
    "motion": "how they move with the game time (CloudWind); null: they stand",
    "boiling_rate_factor": "a factor on every genus's boiling rate (0: none)",
    "morphing_rate_factor": (
        "a factor on the slow drift that morphs their shapes (0: none)"
    ),
    "lighting": "how the clouds are lit, not the air (CloudLightingLook)",
    "cloud_sunlight_gain": "the clouds' direct sunlight gain",
    "cloud_skylight_gain": "the clouds' ambient sky light weight",
    "cloud_base_skylight": "the share of sky light reaching the clouds' base",
}

#: The old terrain climate's keys, and their new block and name
TERRAIN_CLIMATE = {
    "temperature_mean_c": ("temperature", "sea_level_mean_c"),
    "temperature_spread_c": ("temperature", "regional_variation_c"),
    "temperature_latitude_c": ("temperature", "equator_to_pole_difference_c"),
    "lapse_rate_c_per_m": ("temperature", "altitude_cooling_c_per_m"),
    "temperature_wavelength_m": ("temperature", "regional_wavelength_m"),
    "temperature_octaves": ("temperature", "regional_octaves"),
    "humidity_mean": ("humidity", "planet_mean"),
    "humidity_spread": ("humidity", "regional_variation"),
    "humidity_wavelength_m": ("humidity", "regional_wavelength_m"),
    "humidity_octaves": ("humidity", "regional_octaves"),
}
#: The old terrain climate's defaults (a body whose terrain had none)
TERRAIN_CLIMATE_DEFAULTS = {
    "temperature_mean_c": 14.0,
    "temperature_spread_c": 9.0,
    "temperature_latitude_c": 40.0,
    "lapse_rate_c_per_m": 0.0065,
    "temperature_wavelength_m": 140000.0,
    "temperature_octaves": 4,
    "humidity_mean": 0.5,
    "humidity_spread": 0.35,
    "humidity_wavelength_m": 105000.0,
    "humidity_octaves": 4,
}

#: The old weather's defaults (a file with ``weather: null``)
WEATHER_DEFAULTS = {
    "seed": OLD_WEATHER_SEED,
    "time_s": 0.0,
    "systems": True,
    "pins": [],
    "zonal": None,
    "season_deg": 0.0,
    "meso_wavelength_m": 160000.0,
    "meso_strength": 0.4,
    "dry_floor": 0.12,
    "desert_clearing": 0.6,
    "maritime": 0.08,
    "orographic": 0.3,
    "orographic_slope": 0.03,
    "climate_wavelength_m": 60000.0,
    "jets": None,
    "jet_vortex": 0.8,
    "cirrus_zonal": None,
    "cirrus_shield": 1.0,
    "cirrus_meso": 0.3,
    "cloud_amount": 0.0,
    "cloud_contrast": 0.1,
    "cirrus_amount": 0.0,
}
#: The old genera's defaults the new clouds take
GENERA_DEFAULTS = {"stratus_altitude_m": 900.0, "high_slab_m": [11000.0, 1500.0]}
#: The old CloudLook's defaults
CLOUD_DEFAULTS = {
    "altitude_m": None,
    "cloud_type": "cumulus",
    "seed": OLD_CLOUDS_SEED,
    "sun_brightness": 2.8,
    "sky_strength": 0.35,
    "sky_occlusion": 0.55,
    "exposure": 0.9,
    "wind": {"boil": 1.0, "morph": 1.0},
}
#: How far above the convective clouds' top a raised cirrus slab starts, metres
CIRRUS_CLEARANCE_M = 500.0
#: The convective clouds' base when the old file left it to the cloud type
CONVECTIVE_BASE_M = 2200.0

_DROPPED = re.compile(r"^\s*(has_ocean|reference_lat_deg|reference_lon_deg):")
_KEY = re.compile(r"^(\s*)(- )?([A-Za-z_][A-Za-z0-9_]*):(.*)$")


# ── the new block ────────────────────────────────────────────────────────────


def compass(heading_deg: float | None) -> float | None:
    """:returns: an old pin heading (from east toward north) as a compass
    bearing (clockwise from north); None stays None (90 either way)"""
    if heading_deg is None:
        return None
    return float((90.0 - heading_deg) % 360.0)


def feature_lat_lon(
    focus_deg: tuple[float, float], east_m: float, north_m: float, radius_m: float
) -> tuple[float, float]:
    """:returns: where the genera placed a feature *east_m*, *north_m* from
    *focus_deg* (the great circle of that length and heading,
    ``genera._feature_dirs``)"""
    frame = TangentFrame.at(*focus_deg)
    distance = math.hypot(east_m, north_m)
    offset = distance / radius_m
    heading = (
        east_m * np.asarray(frame.east) + north_m * np.asarray(frame.north)
    ) / max(distance, 1e-9)
    centre = math.cos(offset) * np.asarray(frame.up) + math.sin(offset) * heading
    lat, lon = latlon(centre[None])
    return round(float(lat[0]), 6), round(float(lon[0]), 6)


def climate_of(
    old: dict | None,
    body_exposure: Any,
    radius_m: float | None,
    report: list[str],
    terrain_climate: dict | None = None,
) -> dict | None:
    """:returns: the new ``climate`` mapping for an old ``clouds`` mapping
    and an old terrain's ``climate`` (None for neither); what changed
    meaning appended to *report*"""
    if old is None and terrain_climate is None:
        return None
    if terrain_climate is None:
        report.append("the terrain had no climate: its temperatures are the defaults")
    climate = {**TERRAIN_CLIMATE_DEFAULTS, **(terrain_climate or {})}
    out: dict[str, Any] = {"temperature": {}, "humidity": {}}
    for key, (block, name) in TERRAIN_CLIMATE.items():
        out[block][name] = climate[key]
    out["weather"] = (
        None if old is None else _weather_of(old, body_exposure, radius_m, report)
    )
    return out


def _weather_of(
    old: dict, body_exposure: Any, radius_m: float | None, report: list[str]
) -> dict:
    """:returns: the new ``weather`` mapping for an old ``clouds`` mapping"""
    clouds = {**CLOUD_DEFAULTS, **old}
    weather = {**WEATHER_DEFAULTS, **(clouds.get("weather") or {})}
    genera = clouds.get("genera")
    if clouds["cloud_type"] != "cumulus":
        report.append(
            f"cloud_type {clouds['cloud_type']!r} dropped: the weather decides "
            "the genera"
        )
    if not clouds.get("cirrus", False):
        report.append("cirrus was off: the weather's cirrus is now always drawn")
    if clouds["exposure"] != body_exposure:
        report.append(
            f"the clouds' exposure {clouds['exposure']} dropped: they take the "
            f"body's ({body_exposure})"
        )
    pins: list[dict] = [
        {
            "type": "system_pin",
            "lat_deg": p["lat_deg"],
            "lon_deg": p["lon_deg"],
            "preset": p["preset"],
            "long_axis_heading_deg": compass(p.get("heading_deg")),
        }
        for p in weather["pins"] or []
    ]
    stratus = GENERA_DEFAULTS["stratus_altitude_m"]
    slab = GENERA_DEFAULTS["high_slab_m"]
    if genera is not None:
        stratus = genera.get("stratus_altitude_m", stratus)
        slab = list(genera.get("high_slab_m", slab))
        focus = tuple(genera.get("focus_deg", (0.0, 0.0)))
        features = genera.get("features")
        if features is None:
            report.append(
                "genera.features was the code's default: give tower pins by hand"
            )
        for f in features or []:
            if radius_m is None:
                raise ValueError("a feature needs the body's radius_m")
            lat, lon = feature_lat_lon(focus, f["east_m"], f["north_m"], radius_m)
            pins.append(
                {
                    "type": "tower_pin",
                    "lat_deg": lat,
                    "lon_deg": lon,
                    "genus": f["genus"],
                    "radius_m": f["radius_m"],
                    "core_coverage": f.get("coverage", 0.6),
                }
            )
        for key, what in (
            ("genera", "the genera list (CloudSettings.genera caps them now)"),
            ("wind", "the anvils' wind (the weather's upper wind blows them)"),
            ("background", "background (the weather's cumulus are always there)"),
            ("high", "the high genera list (the weather decides)"),
            ("cirrus_weather", "cirrus_weather (always on)"),
            ("weather_nimbostratus", "weather_nimbostratus (CloudSettings' knob)"),
        ):
            if key in genera:
                report.append(f"genera.{key} dropped: {what}")
    weather_seed = weather["seed"]
    if weather_seed == OLD_WEATHER_SEED:
        report.append("weather seed 11 -> null (derived from the planet's)")
        weather_seed = None
    clouds_seed = clouds["seed"]
    if clouds_seed == OLD_CLOUDS_SEED:
        report.append("clouds seed 7 -> null (derived from the planet's)")
        clouds_seed = None
    wind = clouds["wind"]
    motion = None
    if wind is not None:
        if wind.get("at_deg") is not None:
            report.append("wind.at_deg dropped: the winds are read at lat 0, lon 0")
        motion = {
            "boiling_rate_factor": wind.get("boil", 1.0),
            "morphing_rate_factor": wind.get("morph", 1.0),
        }
    altitude = clouds["altitude_m"]
    if altitude is None:
        altitude = CONVECTIVE_BASE_M
        report.append(f"altitude_m null -> convective_base_altitude_m {altitude}")
    thickness = PRESETS[CloudType.CONVECTIVE].field.slab[1]
    top = altitude + thickness
    if top > slab[0]:
        raised = float(math.ceil((top + CIRRUS_CLEARANCE_M) / 500.0) * 500.0)
        report.append(
            f"the convective clouds ({altitude:g} m + {thickness:g} m) reached above "
            f"the cirrus family's base ({slab[0]:g} m): cirrus_family.base_altitude_m "
            f"raised to {raised:g} m (check it stays under the air's top)"
        )
        slab = [raised, slab[1]]
    return {
        "seed": weather_seed,
        "snapshot_time_s": weather["time_s"],
        "pressure_systems": weather["systems"],
        "thermal_equator_lat_deg": weather["season_deg"],
        "pins": pins,
        "upper_wind": {
            "jet_stream_by_latitude": weather["jets"],
            "pressure_system_wind_ratio": weather["jet_vortex"],
        },
        "clouds": {
            "noise_seed": clouds_seed,
            "convective_base_altitude_m": altitude,
            "stratus_base_altitude_m": stratus,
            "cover": {
                "background_by_latitude": weather["zonal"],
                "background_bias": weather["cloud_amount"],
                "edge_softness": weather["cloud_contrast"],
                "dry_air_factor": weather["dry_floor"],
                "hot_desert_loss": weather["desert_clearing"],
                "over_sea_gain": weather["maritime"],
                "windward_slope_gain": weather["orographic"],
                "windward_slope_scale": weather["orographic_slope"],
                "terrain_smoothing_wavelength_m": weather["climate_wavelength_m"],
                "mesoscale_wavelength_m": weather["meso_wavelength_m"],
                "mesoscale_strength": weather["meso_strength"],
            },
            "cirrus_family": {
                "base_altitude_m": slab[0],
                "thickness_m": slab[1],
                "background_by_latitude": weather["cirrus_zonal"],
                "background_bias": weather["cirrus_amount"],
                "pressure_system_share": weather["cirrus_shield"],
                "mesoscale_strength": weather["cirrus_meso"],
            },
            "motion": motion,
            "lighting": {
                "cloud_sunlight_gain": clouds["sun_brightness"],
                "cloud_skylight_gain": clouds["sky_strength"],
                "cloud_base_skylight": clouds["sky_occlusion"],
            },
        },
    }


def _scalar(value: Any) -> str:
    text = yaml.safe_dump(value, default_flow_style=True, width=10**6).strip()
    return text.removesuffix("\n...").removesuffix("...").strip()


def _line(indent: str, key: str, value: str, comment: str) -> str:
    text = f"{indent}{key}:{' ' + value if value else ''}"
    pad = max(COMMENT_COLUMN - len(text), 2)
    return f"{text}{' ' * pad}# {comment}"


def _comment(key: str, parent: str) -> str:
    return COMMENTS.get(f"{parent}.{key}", COMMENTS.get(key, ""))


def render(key: str, value: Any, indent: str, parent: str = "") -> list[str]:
    """:returns: *key*: *value* as commented YAML lines at *indent*"""
    comment = _comment(key, parent)
    if isinstance(value, dict):
        lines = [_line(indent, key, "", comment)]
        for k, v in value.items():
            lines += render(k, v, indent + "  ", key)
        return lines
    if key == "pins" and value:
        lines = [_line(indent, key, "", comment)]
        for pin in value:
            first = True
            for k, v in pin.items():
                prefix = indent + ("- " if first else "  ")
                lines.append(_line(prefix, k, _scalar(v), _comment(k, "pin")))
                first = False
        return lines
    return [_line(indent, key, _scalar(value), comment)]


# ── the file ─────────────────────────────────────────────────────────────────


#: Old comments whose meaning changed: the new text
COMMENT_FIXES = {
    "# its sea's near look; null = the terrain draws its sea as flat water only": (
        "# its sea's near look; null: no sea (none at sea level)"
    ),
    "# its terrain's exposure (shared tonemap)": (
        "# its terrain's, sea's and clouds' exposure (shared tonemap)"
    ),
}


def migrate_text(text: str) -> tuple[str, list[str]]:
    """:returns: *text* in the new syntax, and what changed meaning"""
    report: list[str] = []
    for old, new in COMMENT_FIXES.items():
        text = text.replace(old, new)
    report += _flat_seas(text)
    lines = [line for line in text.splitlines() if not _DROPPED.match(line)]
    if len(lines) != len(text.splitlines()):
        report.append("dropped has_ocean / reference_lat_deg / reference_lon_deg")
    terrain_indents = {
        _column(m)
        for line in lines
        if (m := _KEY.match(line)) and m.group(3) == "terrain"
    }
    out: list[str] = []
    #: The open terrain block's key column (its climate is one deeper)
    terrain_col: int | None = None
    #: The terrain's climate read, for the body's clouds that follow, and the
    #: comment lines inside it (kept, above the new temperature block)
    pending: dict | None = None
    notes: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _KEY.match(line)
        column = _column(m) if m else -1
        stripped = line.strip()
        if (
            terrain_col is not None
            and stripped
            and not stripped.startswith("#")
            and len(line) - len(line.lstrip()) <= terrain_col
        ):
            terrain_col = None
        if m and m.group(3) == "terrain" and not m.group(4).split("#")[0].strip():
            terrain_col = column
        elif (
            m
            and m.group(3) == "climate"
            and terrain_col is not None
            and column == terrain_col + 2
        ):
            end = _block_end(lines, i, column)
            block = "\n".join(text[column:] for text in lines[i:end])
            if pending is not None:
                raise ValueError("two terrains' climates before a body's clouds")
            pending = yaml.safe_load(block)["climate"] or {}
            notes = [
                text.strip()
                for text in lines[i + 1 : end]
                if text.strip().startswith("#")
            ]
            report.append(
                "terrain.climate moved to the body's climate.temperature and "
                "climate.humidity"
            )
            i = end
            continue
        if not (m and m.group(3) == "clouds" and column in terrain_indents):
            out.append(line)
            i += 1
            continue
        if m.group(2):
            raise ValueError("a body whose first key is clouds: move it after terrain")
        start = i
        i = _block_end(lines, i, column)
        block = "\n".join(text[column:] for text in lines[start:i])
        old = yaml.safe_load(block)["clouds"]
        body = _body_around(lines, start, column)
        climate = climate_of(
            old, body.get("exposure", 0.9), body.get("radius_m"), report, pending
        )
        pending = None
        pad = " " * column
        if climate is None:
            out.append(_line(pad, "climate", "null", COMMENTS["climate"]))
        else:
            rendered = render("climate", climate, pad)
            out += rendered[:1] + [f"{pad}  {note}" for note in notes] + rendered[1:]
        notes = []
    if pending is not None:
        raise ValueError("a terrain's climate without its body's clouds key after it")
    renamed, more = rename_keys("\n".join(out) + ("\n" if text.endswith("\n") else ""))
    return renamed, report + more


#: The keys renamed to say what they are, by the key of the block holding
#: them ("" a file's top level, "bodies" / "fields" a world file's list
#: items); "*" holds the names no other block has
RENAMES: dict[str, dict[str, str]] = {
    "*": {
        "gain_points": "brightness_curve_points",
        "sun_intensity": "scattered_sunlight_gain",
        "mie_g": "mie_anisotropy",
        "sunset_radius_m": "sunlight_slant_radius_m",
        "ripple_strength": "reflection_ripple_strength",
        "swell_scale_per_m": "swell_frequency_per_m",
        "fm_depth_rad": "swell_phase_modulation_rad",
        "foam_strength": "foam_opacity",
        "near_band_m": "near_look_fade_altitudes_m",
        "anchor_range_m": "wave_reanchor_distance_m",
        "stratification_mps": "buoyancy_height_product_mps",
        "plate_crust": "plate_coast_pull",
        "plate_uplift": "convergent_edge_uplift",
        "belt_width_m": "mountain_belt_half_width_m",
        "character_wavelength_m": "roughness_region_wavelength_m",
        "coast_wavelength_m": "coast_style_wavelength_m",
        "mountain_coverage": "mountain_coverage_bias",
        "dune_scale": "dune_size_factor",
        "stage_wavelength_m": "erosion_stage_wavelength_m",
        "table_cell_m": "table_spacing_m",
        "spire_cell_m": "spire_spacing_m",
        "stack_height_m": "table_height_range_m",
        "feature_scale": "planetary_feature_scale",
        "limb_u": "limb_darkening_linear",
        "limb_v": "limb_darkening_quadratic",
        "spot_cover": "sunspot_coverage",
        "flow_scale": "steering_noise_scale",
        "star_intensity": "painted_map_radiance",
        "star_brightness": "procedural_star_flux",
        "star_adaptation": "star_dimming_by_sky",
        "round_prototypes": "round_prototype_share",
        "round_share": "round_chance_by_size",
        "crooked_shares": "crooked_kind_shares",
        "cell_factor": "scatter_cell_factor",
    },
    "body": {"ambient": "ground_ambient_light"},
    "field": {"ambient": "rock_ambient_light", "haze": "draw_far_rocks_as_haze"},
    "atmosphere": {"multiple_scattering": "multiple_scattering_gain"},
    "ocean": {
        "wind_dir": "wave_wind_direction",
        "wind_strength": "wave_wind_alignment",
    },
    "elevation": {
        "plates": "tectonic_plate_count",
        "dunes": "has_dunes",
        "tablelands": "has_tablelands",
    },
    "stamps": {"blend": "blend_mode"},
    "paints": {"strength": "paint_opacity", "tolerance": "colour_match_tolerance"},
    "density_paints": {"strength": "paint_opacity"},
    "corona": {
        "falloff": "falloff_exponent",
        "helmet": "helmet_brightening",
        "holes": "polar_hole_light",
        "plumes": "polar_plume_contrast",
        "sheet_width": "streamer_sheet_half_width",
        "warp": "streamer_sheet_fold",
    },
    "prominences": {
        "count": "alive_count",
        "arch": "single_loop_share",
        "arcade": "arcade_share",
        "hedgerow": "hedgerow_share",
        "erupt": "eruption_share",
        "thickness": "tube_radius_ratio",
        "threads": "threads_per_tube",
        "foot_glow": "foot_brightening",
    },
    "stars": {
        "stars": "star_count",
        "red": "red_star_share",
        "blue": "blue_star_share",
    },
    "shapes": {
        "prototypes": "prototype_count",
        "lumps": "lump_amplitude",
        "ridges": "ridge_amplitude",
        "bulges": "bulge_amplitude",
        "bend": "bend_amount",
        "warp": "direction_twist",
        "facets": "fragment_facet_count",
    },
    "spin": {"size_exponent": "spin_size_exponent"},
    "axis": {"kappa": "axis_concentration"},
    "tumble": {"fraction": "tumbling_share", "ratio": "precession_ratio"},
    "clumping": {"softness": "cluster_edge_softness"},
}
#: Keys gone from their block (by its key, as RENAMES): dropped, and why
GONE: dict[str, tuple[frozenset[str], str]] = {
    "corona": (
        frozenset({"field", "streamers", "magnetic_field_shape", "ray_contrast"}),
        "dropped the corona's field and rays (the dipole field alone now)",
    ),
}
#: The renamed keys' comments that were wrong: the new text
RENAMED_COMMENTS = {
    "red_star_share": "the share of stars tinted slightly red",
    "blue_star_share": "the share of stars tinted slightly blue; the rest are white",
    "spin_size_exponent": (
        "rate ~ (radius / smallest)^-spin_size_exponent: big rocks turn slower"
    ),
    "falloff_exponent": "its light falls as r^-falloff_exponent",
    "tectonic_plate_count": (
        "tectonic plates; 0 = none, the ranges then come from the noise mask alone"
    ),
}


def rename_keys(text: str) -> tuple[str, list[str]]:
    """:returns: *text* with the keys of :data:`RENAMES` renamed (their
    values and comments kept, the comments at their column) and those of
    :data:`GONE` dropped, and a report line for each kind of change"""
    lines = text.splitlines()
    top = {m.group(3) for line in lines if (m := _KEY.match(line)) and not m.group(1)}
    #: A file's top level: a field's (it has a spec) or a body's
    top_kind = "field" if "spec" in top else "body"
    stack: list[tuple[int, str]] = []  # the open blocks: (key column, key)
    renamed = 0
    gone: list[int] = []
    why: list[str] = []
    for i, line in enumerate(lines):
        m = _KEY.match(line)
        if m is None:
            continue
        column = _column(m)
        while stack and stack[-1][0] >= column:
            stack.pop()
        parent = stack[-1][1] if stack else ""
        block = {"": top_kind, "bodies": "body", "fields": "field"}.get(parent, parent)
        key = m.group(3)
        stack.append((column, key))
        if block in GONE and key in GONE[block][0]:
            gone.append(i)
            if GONE[block][1] not in why:
                why.append(GONE[block][1])
            continue
        new = RENAMES.get(block, {}).get(key) or RENAMES["*"].get(key)
        if new is None:
            continue
        stack[-1] = (column, new)
        head = f"{m.group(1)}{m.group(2) or ''}"
        rest = m.group(4)
        value, hash_, comment = rest.partition(" #")
        if new in RENAMED_COMMENTS and hash_:
            comment = " " + RENAMED_COMMENTS[new]
        text_ = f"{head}{new}:{value.rstrip()}"
        if hash_:
            where = len(head) + len(key) + 1 + len(value) + 1  # the old column
            text_ += " " * max(where - len(text_), 2) + "#" + comment
        lines[i] = text_
        renamed += 1
    report = [f"renamed {renamed} keys to explicit names"] if renamed else []
    report += why
    lines = [line for i, line in enumerate(lines) if i not in set(gone)]
    return "\n".join(lines) + ("\n" if text.endswith("\n") else ""), report


def _column(m: re.Match) -> int:
    """:returns: the column of the key *m* matched (past a list's ``- ``)"""
    return len(m.group(1)) + (2 if m.group(2) else 0)


def _block_end(lines: list[str], start: int, column: int) -> int:
    """:returns: the line after the block of the key at *start* (its lines
    deeper than *column*; trailing blank lines stay outside)"""
    i = start + 1
    while i < len(lines) and (
        not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > column
    ):
        i += 1
    while i > start + 1 and not lines[i - 1].strip():
        i -= 1
    return i


def _flat_seas(text: str) -> list[str]:
    """:returns: a report line for each body whose sea was the terrain's flat
    water (``has_ocean: true``, ``ocean: null``): without an ``ocean`` it has
    none now"""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        return []
    if not isinstance(data, dict):
        return []
    bodies = data.get("bodies") if "bodies" in data else [data]
    out = []
    for body in bodies or []:
        terrain = body.get("terrain") if isinstance(body, dict) else None
        if (
            isinstance(terrain, dict)
            and terrain.get("has_ocean") is True
            and "ocean" in body
            and body["ocean"] is None
        ):
            name = body.get("name", "the body")
            out.append(
                f"{name}: has_ocean true with ocean null (a flat sea) has no sea "
                "now: give it an ocean block to keep one"
            )
    return out


def migrate_file(
    path: Path, dry_run: bool = False, done: set | None = None
) -> list[Path]:
    """Migrate *path* and the files it links (its bodies', fields' and sky's
    ``file``), each once, reporting what changed.

    :returns: the files migrated (or that would be, with *dry_run*)
    """
    done = set() if done is None else done
    path = path.resolve()
    if path in done:
        return []
    done.add(path)
    text = path.read_text()
    new, report = migrate_text(text)
    changed = []
    if new == text:
        print(f"{path}: nothing to change")
    else:
        if not dry_run:
            path.write_text(new)
        print(f"{path}: {'would be ' if dry_run else ''}migrated")
        for line in report:
            print(f"  - {line}")
        changed.append(path)
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        return changed
    links = [*(data.get("bodies") or []), *(data.get("fields") or []), data.get("sky")]
    for part in links:
        if isinstance(part, dict) and isinstance(part.get("file"), str):
            changed += migrate_file(path.parent / part["file"], dry_run, done)
    return changed


def _body_around(lines: list[str], at: int, indent: int) -> dict:
    """:returns: the scalar keys (exposure, radius_m) of the mapping holding
    line *at* (its lines at *indent*, between the lines less indented)"""

    def depth(line: str) -> int:
        m = _KEY.match(line)
        if m is None:
            return len(line) - len(line.lstrip())
        return len(m.group(1)) + (2 if m.group(2) else 0)

    def outside(k: int) -> bool:
        line = lines[k]
        if not line.strip() or line.lstrip().startswith("#"):
            return False
        return len(line) - len(line.lstrip()) < indent or (
            depth(line) == indent and line.lstrip().startswith("- ")
        )

    first = at
    while first > 0 and not outside(first - 1):
        first -= 1
    if first > 0 and lines[first - 1].lstrip().startswith("- "):
        first -= 1  # the list item's own line holds its first key
    last = at + 1
    while last < len(lines) and not outside(last):
        last += 1
    found: dict[str, Any] = {}
    for line in lines[first:last]:
        m = _KEY.match(line)
        if m and depth(line) == indent and m.group(3) in ("exposure", "radius_m"):
            found.setdefault(
                m.group(3), yaml.safe_load(m.group(4).split("#")[0] or "null")
            )
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="report only")
    args = parser.parse_args()
    done: set = set()
    for path in args.files:
        migrate_file(path, args.dry_run, done)
    return 0


if __name__ == "__main__":
    sys.exit(main())
