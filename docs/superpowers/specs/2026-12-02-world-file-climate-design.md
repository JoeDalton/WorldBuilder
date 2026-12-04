# World file: climate, weather and clouds — design

2026-12-02. From the user's review of the world file after the clouds' motion
(BACKLOG, "World file and weather").

## Intent

The weather and cloud keys of a body grew in layers: a single cloud type, then
the weather, then the genera as a placeholder, then the motion. The file now
reads as that history, not as a definition:
- `cloud_type` and `cirrus` override what the weather should decide;
- `genera` is a block of its own;
- two ways place weather (pins and features);
- a "reference point" is an origin that no one asked for;
- the cirrus is set in four places;
- three angle conventions;
- three seeds;
- rendering knobs with names that read as atmosphere knobs.

The goal is a body layout that a world author can read top-down: the climate,
the weather inside it, the wind and clouds inside that. Each fact is set once.

**Non-goals (this pass):**
- the clouds following the local wind (`wind_at`, cyclone swirl);
- the hurricane's cover structure;
- the ocean's waves following the weather;
- the weather's `time_s` following the clock, and `season_deg` following the
  sun;
- cloud heights set in two places.

All of these stay logged in BACKLOG.

**Anti-goals:**
- breaking SpaceFlight silently: an old file must fail loudly, with what to
  do;
- raising the default frame time without saying by how much.

## Decisions (the user's)

1. **`climate` holds `weather`, which holds `wind` and `clouds`.**
   `cloud_type` and `cirrus` go: the weather decides the genera and the cirrus.
   `genera` goes too; its children move into `clouds`.
2. **Genera always, capped by quality settings.** The weather decides which
   genera a place has, and a `CloudSettings` knob limits which genera are
   drawn at all. So a low preset costs about what today's single cumulus path
   costs.
3. **No reference point anywhere: the origin is lat 0, lon 0.**
   - `PlanetSpec.reference_lat_deg` / `reference_lon_deg` go.
   - `BodyChart` is charted from (0, 0).
   - `GeneraSpec.focus_deg` and `CloudWind.at_deg` go.
   - This moves SpaceFlight's level content (placed in chart metres) until
     SpaceFlight is updated. That is accepted; SpaceFlight is not touched here.
4. **Pins and features: one list now, presets later.**
   - `weather.pins` holds both kinds of entry, both at lat/lon:
     - a synoptic preset (as today's pins);
     - a tower: a genus disc with a radius and a coverage (today's features).
   - Making the presets place their own towers (`thunderstorms`, its
     cumulonimbus) is logged for later.
5. **Also fixed in this pass:**
   - **The cirrus is set in one place**: a `clouds.cirrus_family` block. The weather
     decides the high genera.
   - **One angle convention**: compass bearings (degrees clockwise from north)
     everywhere. A pin's `heading_deg` changes meaning.
   - **Fewer seeds and winds:**
     - the weather's and the clouds' seeds derive from the planet's, with an
       optional override;
     - `genera.wind` (the anvils' override) goes: the weather's upper wind
       blows them.
   - **Render knobs in a sub-block**, with explicit names. The duplicate
     exposure goes: the clouds use the body's.

6. **Second review (2026-12-03).**
   - **The genera's cost: the cheapest cap draws the old path.** With the
     same weather, the genera cost 1.2-2.9 ms more than the one cumulus
     field at 2560 x 1440, and capping them at the convective genus barely
     helps. `CloudSettings.genera` is now `cumulus` (LOW and MID: no genera,
     one cumulus field on the weather's cover, the weather's cirrus above at
     the climate's slab; tower pins are not drawn), `stratiform` (HIGH) or
     `all` (ULTRA). The genera march's cost is a BACKLOG task.
   - **One `climate` key.** The terrain's `climate` (its temperatures and
     humidity) moves into the body's: `climate: {temperature, humidity,
     weather}`. The body gives them to its terrain (`PlanetSpec.climate` is
     injected, as `has_ocean`); a body with terrain needs a climate, and
     `weather: null` is no weather. The weather's cover knobs, which were
     the climate's, go under `clouds.cover` (they only move the clouds'
     cover); the thermal equator goes into the weather (it moves the
     weather's belts only, not the terrain's temperatures).
   - **Explicit names** for every key of the block (below). The user asked
     for all the file's vague names; the ones outside `climate` are listed
     at the end as a proposal for the user to choose from before the sweep.

## Approaches considered

- **Translation layer only.** The file gets the new layout and maps onto
  today's `CloudLook` / `WeatherSpec` / `GeneraSpec` at load.
  - Least code churn.
  - But `config.build` builds dataclasses by reflection: the file layout *is*
    the dataclass layout. A translation layer means hand-written parsing,
    dumping (`world_to_yaml`) and documentation, all drifting apart.
- **New file-facing dataclasses, engine types kept (chosen).**
  - `ClimateLook` ⊃ `WeatherLook` ⊃ (`WindLook`, `CloudsLook`), built by
    reflection like the rest of the file.
  - `World._make_clouds` turns them into the engine's `WeatherSpec`,
    `GeneraSpec` and `PlanetClouds` arguments.
  - The engine types lose only what the decisions remove: `focus_deg`,
    `wind`, the reference point, east-based headings.
  - The many tests and benches that build the engine types in code keep
    working with small edits.
- **Reshape the engine types to the file.**
  - `WeatherSpec` would be split into climate and weather.
  - This touches the workers, the caches' keys and about 40 test files, for no
    behaviour change. Rejected.

## The layout

A body (keys unchanged elsewhere; the full comments are in the shipped
files):

```yaml
- name: planet
  radius_m: 600000.0
  density_kg_m3: 5514.0
  terrain:                      # PlanetSpec: no radius_m, has_ocean, climate or reference_*_deg
    ...
  atmosphere: {...}             # null: airless
  climate:                      # ClimateLook; null: none (a body without terrain)
    temperature:                # TemperatureParams (was terrain.climate.temperature_*)
      sea_level_mean_c: 14.0              # was temperature_mean_c
      regional_variation_c: 9.0           # was temperature_spread_c
      equator_to_pole_difference_c: 40.0  # was temperature_latitude_c
      altitude_cooling_c_per_m: 0.0065    # was lapse_rate_c_per_m
      regional_wavelength_m: 140000.0     # was temperature_wavelength_m
      regional_octaves: 4                 # was temperature_octaves
    humidity:                   # HumidityParams
      planet_mean: 0.5                    # was humidity_mean
      regional_variation: 0.35            # was humidity_spread
      regional_wavelength_m: 105000.0
      regional_octaves: 4
    weather:                    # WeatherLook; null: no weather (and no clouds)
      seed: null
      snapshot_time_s: 0.0                # was time_s
      pressure_systems: true              # was systems
      thermal_equator_lat_deg: 0.0        # was season_deg
      pins:
      - type: system_pin
        lat_deg: 15.0
        lon_deg: 150.0
        preset: hurricane
        long_axis_heading_deg: null       # was heading_deg; compass
      - type: tower_pin
        lat_deg: 42.3
        lon_deg: 10.0
        genus: cumulonimbus
        radius_m: 6000.0
        core_coverage: 1.0                # was coverage
      upper_wind:               # UpperWindLook (was wind)
        jet_stream_by_latitude: null      # was jets
        pressure_system_wind_ratio: 0.8   # was jet_vortex
      clouds:                   # CloudsLook; null: a clear sky
        noise_seed: null                  # was seed
        convective_base_altitude_m: 2200.0
        stratus_base_altitude_m: 900.0
        cover:                  # CloudCoverLook (was spread over climate and clouds)
          background_by_latitude: null    # was zonal
          background_bias: 0.0            # was amount
          edge_softness: 0.1              # was contrast
          dry_air_factor: 0.12            # was dry_floor
          hot_desert_loss: 0.6            # was desert_clearing
          over_sea_gain: 0.08             # was maritime
          windward_slope_gain: 0.3        # was orographic
          windward_slope_scale: 0.03      # was orographic_slope
          terrain_smoothing_wavelength_m: 60000.0  # was climate_wavelength_m
          mesoscale_wavelength_m: 160000.0         # was meso_wavelength_m
          mesoscale_strength: 0.4                  # was meso_strength
        cirrus_family:          # CirrusFamilyLook
          base_altitude_m: 11000.0        # was slab_m[0]
          thickness_m: 1500.0             # was slab_m[1]
          background_by_latitude: null    # was zonal
          background_bias: 0.0            # was amount
          pressure_system_share: 1.0      # was shield
          mesoscale_strength: 0.3         # was meso
        motion:                 # CloudWind; null: they stand
          boiling_rate_factor: 1.0        # was boil
          morphing_rate_factor: 1.0       # was morph
        lighting:               # CloudLightingLook (was look)
          cloud_sunlight_gain: 2.8
          cloud_skylight_gain: 0.35
          cloud_base_skylight: 0.55
  ocean: {...}                  # null: no sea (replaces terrain.has_ocean)
  ambient: [...]
  exposure: 0.9                 # the clouds' too (shared tonemap)
```

Every key of every shipped file keeps a comment beside it saying what it is,
its unit and what null means (the existing style, kept for the new keys).

**Removed, each with the error that names its new home:**
- `clouds` at the body level (now under `climate.weather`);
- `cloud_type`, `cirrus`, `genera` (and its `focus_deg`, `features`, `wind`,
  `genera`, `background`, `high`, `cirrus_weather` and `weather_nimbostratus`;
  the last is already a `CloudSettings` knob);
- `terrain.climate`, `terrain.has_ocean`, `terrain.reference_lat_deg`,
  `terrain.reference_lon_deg`;
- the clouds' `exposure`.

## Behaviour changes

- **The shipped worlds draw genera.** Their fair-weather clouds become the
  convective genus (`CloudType.CONVECTIVE`), not the cumulus type. The look
  changes, and `terrain_shots` baselines change.
- **The genera cap** is a new `CloudSettings` knob, `genera`, with choices:
  - convective + cirrus;
  - + the stratus family;
  - all.

  The presets' values are set after measuring. The starting point:
  - LOW and MID: convective + cirrus;
  - HIGH: + the stratus family;
  - ULTRA: all.

  `cloud_bench` is run before and after at `start` and the `--genera` poses,
  and the deltas are reported.
- **Derived seeds.** `seed: null` derives from the planet's seed with a fixed
  hash. The shipped files drop their 11 and 7, so their random weather systems
  move once. Pins are at lat/lon and do not move.
- **The origin moves.**
  - Until the local wind lands, the clouds' single motion wind and the high
    layer's jet axis (`high_jet`) are read at lat 0, lon 0.
  - Towers are placed by lat/lon.
  - The demo's default start uses a table of the shipped worlds' old reference
    points, so the usual views stay. Any other world starts at (0, 0), and
    `--start` still overrides.
- **Pin headings are compass bearings.** null stays "the westerlies'"
  (90°).
- **No sea without `ocean`.** `has_ocean` is set on the `PlanetSpec` by the
  body loader from `ocean` being given: the terrain workers still read it.
  Today every file has them in agreement, so nothing changes.

## Migration

- `scripts/migrate_world.py OLD.yaml [...]` rewrites old files in place, links
  included:
  - it moves every key to its new home;
  - it converts pin headings;
  - it turns features at `focus_deg` + east/north metres into tower pins at
    lat/lon;
  - it drops what is removed;
  - it reports what changed meaning (cloud_type ≠ cumulus, genera lists,
    seeds).
- The loader rejects every removed key with the new key and a pointer to the
  script, as it already does for `sun:`.
- The user runs the script on SpaceFlight's nine world files when they choose.
  SpaceFlight's levels will still be offset by the chart's new origin.

## Left to the builder

- the derived-seed hash;
- the exact error wording;
- the `CloudSettings.genera` knob's labels;
- whether the engine's `WeatherSpec` keeps `cirrus_*` names internally (yes,
  unless it is simpler not to);
- the docs: `world_file.md`, `clouds.md`, `atmosphere.md` and the module
  docstrings;
- the CHANGELOG.

## Verification

- `pytest -n auto` and `invoke quality` green, plus `pre-commit run --files`
  on untracked files.
- Every shipped world loads, round-trips through `world_to_yaml`, and has no
  default left implicit (the existing tests).
- `migrate_world.py` on a copy of every pre-change shipped file and of
  SpaceFlight's files (copied to the scratchpad, never edited in place) gives
  files that load.
- `cloud_bench` before and after, reported.
- A few `terrain_shots` for the user to judge the genera look.

## Renames outside `climate` (done, 2026-12-03)

The rest of the world file's keys that did not say what they are on their
own. The user approved the proposed names ("do all the other keys"); they
are applied to the files, the code's fields and arguments of the same
names, the docs and `scripts/migrate_world.py` (`RENAMES`, by the block
holding the key). `config.RENAMED` refuses an old key with its new name.
Shader uniforms keep their names.

Where the result differs from the table below:

- the starfield's `red` / `blue` are the shares of point stars tinted red
  and blue (`make_stars`), not the nebula's: `red_star_share` /
  `blue_star_share` (the files' comments were wrong too, and are fixed);
- the field's `ambient` (the sky light on its rocks) is renamed too:
  `rock_ambient_light`;
- `DensityPaint.strength` gets the same name as `Paint`'s: `paint_opacity`.

| Block | Was | Now |
|---|---|---|
| body | `ambient` | `ground_ambient_light` |
| star | `gain_points` | `brightness_curve_points` |
| atmosphere | `sun_intensity` | `scattered_sunlight_gain` |
| atmosphere | `multiple_scattering` | `multiple_scattering_gain` |
| atmosphere | `mie_g` | `mie_anisotropy` |
| atmosphere | `sunset_radius_m` | `sunlight_slant_radius_m` |
| ocean | `ripple_strength` | `reflection_ripple_strength` |
| ocean | `wind_dir`, `wind_strength` | `wave_wind_direction`, `wave_wind_alignment` (until the weather's wind drives them) |
| ocean | `swell_scale_per_m` | `swell_frequency_per_m` |
| ocean | `fm_depth_rad` | `swell_phase_modulation_rad` |
| ocean | `foam_strength` | `foam_opacity` |
| ocean | `near_band_m` | `near_look_fade_altitudes_m` |
| ocean | `anchor_range_m` | `wave_reanchor_distance_m` |
| terrain | `stratification_mps` | `buoyancy_height_product_mps` |
| elevation | `plates` | `tectonic_plate_count` |
| elevation | `plate_crust` | `plate_coast_pull` |
| elevation | `plate_uplift` | `convergent_edge_uplift` |
| elevation | `belt_width_m` | `mountain_belt_half_width_m` |
| elevation | `character_wavelength_m` | `roughness_region_wavelength_m` |
| elevation | `coast_wavelength_m` | `coast_style_wavelength_m` |
| elevation | `mountain_coverage` | `mountain_coverage_bias` |
| elevation | `dunes`, `tablelands` | `has_dunes`, `has_tablelands` |
| elevation | `dune_scale` | `dune_size_factor` |
| elevation | `stage_wavelength_m` | `erosion_stage_wavelength_m` |
| elevation | `table_cell_m`, `spire_cell_m` | `table_spacing_m`, `spire_spacing_m` |
| elevation | `stack_height_m` | `table_height_range_m` |
| elevation | `feature_scale` | `planetary_feature_scale` |
| stamps, paints | `blend`, `strength`, `tolerance` | `blend_mode`, `paint_opacity`, `colour_match_tolerance` |
| star surface | `limb_u`, `limb_v` | `limb_darkening_linear`, `limb_darkening_quadratic` |
| star surface | `spot_cover` | `sunspot_coverage` |
| magma | `flow_scale` | `steering_noise_scale` |
| corona | `falloff` | `falloff_exponent` |
| corona | `field` | `magnetic_field_shape` |
| corona | `streamers`, `helmet`, `holes`, `plumes` | `ray_contrast`, `helmet_brightening`, `polar_hole_light`, `polar_plume_contrast` |
| corona | `sheet_width`, `warp` | `streamer_sheet_half_width`, `streamer_sheet_fold` |
| prominences | `count` | `alive_count` |
| prominences | `arch`, `arcade`, `hedgerow`, `erupt` | `single_loop_share`, `arcade_share`, `hedgerow_share`, `eruption_share` |
| prominences | `thickness`, `threads`, `foot_glow` | `tube_radius_ratio`, `threads_per_tube`, `foot_brightening` |
| sky stars | `stars`, `red`, `blue` | `star_count`, `red_star_share`, `blue_star_share` |
| sky | `star_intensity`, `star_brightness`, `star_adaptation` | `painted_map_radiance`, `procedural_star_flux`, `star_dimming_by_sky` |
| field | `ambient`, `haze` | `rock_ambient_light`, `draw_far_rocks_as_haze` |
| asteroid shapes | `lumps`, `ridges`, `bulges`, `warp`, `bend` | `lump_amplitude`, `ridge_amplitude`, `bulge_amplitude`, `direction_twist`, `bend_amount` |
| asteroid shapes | `prototypes`, `round_prototypes`, `round_share`, `crooked_shares`, `facets` | `prototype_count`, `round_prototype_share`, `round_chance_by_size`, `crooked_kind_shares`, `fragment_facet_count` |
| asteroid spin | `kappa`, `size_exponent`, `tumble.fraction`, `tumble.ratio` | `axis_concentration`, `spin_size_exponent`, `tumbling_share`, `precession_ratio` |
| asteroid density | `clumping.softness`, `cell_factor` | `cluster_edge_softness`, `scatter_cell_factor` |

