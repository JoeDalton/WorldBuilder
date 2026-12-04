# World file climate refactor — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the world file's body a `climate → weather → (pins, wind, clouds)`
layout and remove the keys the review found illogical. The engine's own types
stay, with small changes.

**Architecture:**
- New file-facing frozen dataclasses in `src/world_builder/climate.py`, built
  by `config.build` through reflection like every other look.
- `World._make_clouds` turns them into the engine's `WeatherSpec`,
  `GeneraSpec` and `PlanetClouds` arguments.
- Removed keys are refused by the loader, which names their new home.
- `scripts/migrate_world.py` rewrites old files. It edits the text and keeps
  every comment outside the replaced block.

**Tech stack:** Python 3.14, PyYAML, Panda3D. Run with
`../SpaceFlight/.venv/bin/python` and `PYTHONPATH=src`.

**Spec:** `docs/superpowers/specs/2026-12-02-world-file-climate-design.md`

## Global constraints

- Never commit (the user commits).
- At the end of every task, update CHANGELOG `[Unreleased]`.
- Run `pytest -n auto` and `invoke quality` green before reporting, plus
  `pre-commit run --files` on untracked files.
- Never edit SpaceFlight. Its files may be **copied** to the scratchpad for
  testing.
- Every key of every shipped YAML has a trailing comment: what it is, its
  unit, what null means.
- Key names, verbatim from the spec:
  - `climate`, `weather`, `pins`, `wind`, `clouds`;
  - `convective_base_altitude_m`, `stratus_base_altitude_m`;
  - `cirrus_family`, `motion`, `look`;
  - `cloud_sunlight_gain`, `cloud_skylight_gain`, `cloud_base_skylight`.
- Compass bearings: degrees clockwise from north. A null heading is 90.

## Deviation from the spec (decided while planning)

- The engine's `GeneraSpec.focus_deg`, `Feature.east_m` / `north_m` and
  `GeneraSpec.wind` stay as **code-level** knobs. 54 test and bench sites use
  them.
- The file has none of them. The world builds the `GeneraSpec` with
  `focus_deg=(0, 0)` and converts each tower pin's lat/lon into east and north
  metres from (0, 0). The conversion is exact: features are placed by the
  azimuthal-equidistant offset, `genera.py:714-720`.

## Review focus

1. **An old file** (SpaceFlight's) must fail at load with the key, its new
   home and `scripts/migrate_world.py`. Test: `test_old_keys_name_their_new_home`.
2. **A tower pin far from (0, 0)** (42 N 10 E) must land where its lat/lon
   says. Test: `test_tower_pins_land_at_their_lat_lon`.
3. **`ocean: null` on a planet with sea level** means no sea: no beaches, no
   water. Test: `test_has_ocean_follows_the_ocean_key`.
4. **Migrating a linked body file** (`{name, file}`) and a world with
   `clouds: null`. Test: `test_migrate_keeps_comments_and_loads` on every
   pre-change shipped file.
5. **Changing the genera cap live** (a Restart knob) rebuilds with the new
   list. Test: `test_genera_cap_sets_the_drawn_genera`.

---

### Task 1: The reference point and `has_ocean` leave the file

**Files:** `terrain/planet.py`, `config.py`, `world_file.py`, `terrain/chart.py`
callers (`world_file.WorldSpec.chart`, `ocean/sea.py:236`,
`terrain/preview.py:95,147`, `clouds/planet.py:266-269`),
`scripts/demo_world.py:291`, `scripts/tools.py`, the tests that set
`reference_*`.

- [ ] **Remove the fields.** Drop `PlanetSpec.reference_lat_deg` and
  `reference_lon_deg`.
  - `WorldSpec.chart` returns `BodyChart(0.0, 0.0, radius, position)`.
  - The sea's first anchor is (0, 0).
  - The preview loses its marker.
  - The clouds' `_reference` becomes (0, 0).
- [ ] **The demo's default start.** In `scripts/tools.py`, add
  `DEFAULT_STARTS: dict[str, tuple[float, float]]`, keyed by world-file stem:
  `planet` (20.91, 30.4), `earthlike`/`earth`/`forest`/`desert`/`ice` (42.0,
  10.0), `three_planets` (20.91, 30.4).
  - **Check each shipped file's old value before writing it.**
  - Add `default_start(world_path) -> tuple[float, float]`, which returns
    (0, 0) when the stem is not in the table.
  - `demo_world` and the scripts that read the reference point use it.
- [ ] **`has_ocean` comes from the body.** Add `("PlanetSpec", "has_ocean")`
  to `config._INJECTED`, with `Context.has_ocean: bool | None`.
  - `world_file._body` and `_planet` set it to `data.get("ocean") is not
    None`.
  - Dumping skips it.
  - Code-built `PlanetSpec`s keep the field.
- [ ] **Test:**
  - `test_has_ocean_follows_the_ocean_key`: a body with `ocean: null` gives
    `spec.has_ocean is False`; with an ocean block it gives `True`; a terrain
    giving `has_ocean` raises a `ConfigError` that names `ocean`.
  - `test_body_chart_is_from_lat_0_lon_0`.
- [ ] **Update the shipped YAMLs.** Delete the three keys from them by hand.
- [ ] **Run** `pytest -n auto`; fix the tests that set `reference_*`.
- [ ] **CHANGELOG.**

### Task 2: Compass pin headings, derived seeds

**Files:** `clouds/synoptic/presets.py` (`WeatherPin.heading_deg` and where
it is consumed), `clouds/weather.py`, `clouds/planet.py`, `tests/test_weather_*`.

- [ ] **Pin headings become compass bearings.** `WeatherPin.heading_deg` is a
  compass bearing; None means 90.
  - Convert it at the one place it is consumed:
    `math_angle = 90 - heading`.
  - Test `test_pin_heading_is_a_compass_bearing`: a pin at heading 0 lies
    with the old one at 90.
- [ ] **Add `derived_seed(planet_seed: int, part: str) -> int`** in
  `clouds/weather.py`: `zlib.crc32(f"{planet_seed}:{part}".encode()) & 0x7FFFFFFF`.
  - Test: it is deterministic, `"weather"` ≠ `"clouds"`, and it depends on
    the seed.
- [ ] **CHANGELOG.**

### Task 3: The climate looks, wired into the world

**Files:**
- create `src/world_builder/climate.py`;
- modify `world.py` (`CloudLook` removed, `BodyLook.clouds` → `climate`,
  `_make_clouds`, the `__init__` checks at 630-646, exposure at 1675);
- `config.py` (`_FIELD_TYPES`, the injection rules of `CloudLook`, which go);
- `clouds/cloud.py` (`CloudSettings.genera`);
- `world.py` docstring example;
- create `tests/test_climate.py`.

**Interfaces (produced):**

```python
@dataclass(frozen=True)
class SystemPin:   # tag system_pin
    lat_deg: float
    lon_deg: float
    preset: Preset
    heading_deg: float | None = None

@dataclass(frozen=True)
class TowerPin:    # tag tower_pin
    lat_deg: float
    lon_deg: float
    genus: str
    radius_m: float
    coverage: float = 0.6

@dataclass(frozen=True)
class WindLook:          # jets: pairs | None = None, jet_vortex: float = 0.8
@dataclass(frozen=True)
class CirrusFamilyLook:  # zonal=None, shield=1.0, meso=0.3, amount=0.0, slab_m=HIGH_SLAB
@dataclass(frozen=True)
class CloudMotionLook:   # boil=1.0, morph=1.0
@dataclass(frozen=True)
class CloudLightLook:    # cloud_sunlight_gain=2.8, cloud_skylight_gain=0.35, cloud_base_skylight=0.55
@dataclass(frozen=True)
class CloudsLook:        # seed: int|None=None, convective_base_altitude_m=2200.0,
                         # stratus_base_altitude_m=900.0, amount=0.0, contrast=0.1,
                         # cirrus_family, motion: CloudMotionLook|None, look
@dataclass(frozen=True)
class WeatherLook:       # seed: int|None=None, time_s=0.0, systems=True,
                         # meso_wavelength_m=160e3, meso_strength=0.4,
                         # pins: tuple[SystemPin | TowerPin, ...] = (),
                         # wind: WindLook, clouds: CloudsLook | None = CloudsLook()
@dataclass(frozen=True)
class ClimateLook:       # season_deg, zonal, dry_floor, desert_clearing, maritime,
                         # orographic, orographic_slope, climate_wavelength_m
                         # (WeatherSpec's defaults), weather: WeatherLook

def weather_spec(climate: ClimateLook, planet: PlanetSpec) -> WeatherSpec
def genera_spec(climate: ClimateLook, weather: WeatherSpec, settings: CloudSettings) -> GeneraSpec
def tower_feature(pin: TowerPin, radius_m: float) -> Feature   # east/north from (0, 0)
```

The defaults are WeatherSpec's and the old CloudLook's. A pin of each kind
needs the union's `type:` tag (`system_pin` / `tower_pin`), as
`config._build_union` reads it.

- [ ] **Write `tests/test_climate.py`:**
  - `test_weather_spec_takes_every_climate_and_weather_knob`: each
    non-default value is found in the WeatherSpec; the `cirrus_family`
    values land on `cirrus_*`; the seed is `derived_seed(planet.seed,
    "weather")` when null.
  - `test_tower_pins_land_at_their_lat_lon`: a tower at (42, 10), through
    `tower_feature` and genera's placement (`genera.py:714`), lands within
    1 m of `TangentFrame.at(42, 10).up * R`.
  - `test_genera_cap_sets_the_drawn_genera`: the knob's three values give
    the three tuples below.
  - `test_climate_round_trips` through `to_config` and `build`.
- [ ] **Implement `climate.py`.** `CloudSettings.genera: str` is a Restart
  knob. Its choices map to `GeneraSpec.genera`:
  - `"convective"`: `("convective",)`;
  - `"stratiform"`: `("convective", "stratus", "stratocumulus", "nimbostratus")`;
  - `"all"`: the current default tuple.

  Presets:
  - LOW and MID: `"convective"`;
  - HIGH: `"stratiform"`;
  - ULTRA: `"all"`.

  `genera_spec` uses:
  - `focus_deg=(0, 0)`;
  - `features` from the tower pins;
  - `stratus_altitude_m` from the clouds look;
  - `high_slab_m` from `cirrus_family.slab_m`;
  - `cirrus_weather=True`;
  - `weather_nimbostratus` from the settings.

  `WeatherSpec.pins` take the system pins as `WeatherPin`s.
- [ ] **Wire it into `world.py`.** `BodyLook.climate: ClimateLook | None`.
  - Clouds need `climate.weather.clouds` and an atmosphere.
  - `_make_clouds` passes:
    - `genera=genera_spec(...)`;
    - `altitude_m` from the convective base;
    - `cirrus=True`;
    - the clouds' seed, derived when null;
    - the light gains;
    - `exposure=look.exposure`;
    - `wind=CloudWind(boil, morph)`, or None when `motion` is null.
  - The auto-exposure uses `look.exposure`.
  - `check_layers` is called with the same values.
- [ ] **Remove `CloudWind.at_deg`** and its use in `wind_frame`; the
  reference is (0, 0).
- [ ] **Run** `pytest -n auto`. Then fix `test_world.py`, `test_config.py`
  and `test_world_file.py`, and the scripts that build `CloudLook`.
- [ ] **CHANGELOG.**

### Task 4: Old keys refused, the migration script, the shipped files

**Files:** `world_file.py` / `config.py` (the moved-key table),
`scripts/migrate_world.py` (create), every `src/world_builder/worlds/*.yaml`,
`tests/test_world_file.py`, `tests/test_migrate_world.py` (create).

- [ ] **Add `_MOVED: dict[tuple[str, str], str]`** to `config.py`, checked in
  `_build_dataclass` before the unknown-keys error. It covers:
  - `BodyLook.clouds` → `climate.weather.clouds`;
  - `PlanetSpec.has_ocean` → "the body's ocean";
  - `reference_lat_deg` / `reference_lon_deg` → "gone: lat 0 lon 0";
  - the old `CloudLook` keys and `WeatherSpec`'s `cirrus_*` /
    `cloud_amount` / `cloud_contrast`.

  Every message ends with "(scripts/migrate_world.py converts old files)".
  Test: `test_old_keys_name_their_new_home`, parametrised over 4 keys.
- [ ] **Write `scripts/migrate_world.py FILE...`.** It edits in place and
  prints a report.
  - Delete the `has_ocean` and `reference_*` lines of a `terrain:` block.
    Before deleting the reference lines, convert any feature at `focus_deg` +
    east/north into tower pins.
  - Replace the body's `clouds:` block (same indent as `terrain:`) with a
    `climate:` block made by `climate_block(old: dict, indent: str) -> str`.
    Every key of that block gets the comment from a `COMMENTS` table, whose
    text is the spec's.
  - `clouds: null` becomes `climate: null`.
  - Convert pin headings: `90 - h`, then mod 360.
  - Report what changed meaning:
    - a `cloud_type` that is not cumulus;
    - a given `genera` list;
    - seeds dropped (11 / 7 are dropped silently, as they are the shipped
      ones);
    - the clouds' exposure ≠ the body's.
- [ ] **Test `test_migrate_keeps_comments_and_loads`:**
  - copy each pre-change shipped file (from `git show HEAD:...`) to `tmp_path`;
  - migrate;
  - `parse_world` / `load_planet` load it;
  - every non-blank line under `climate:` has a `#` comment;
  - a comment outside the block survives.
- [ ] **Migrate the shipped files** with the script. Read the diff.
- [ ] **Run the script on scratchpad copies of SpaceFlight's
  `datafiles/worlds/**/*.yaml`.** Each must load, with `parse_world` or
  `load_planet`. Never touch the originals.
- [ ] **CHANGELOG.**

### Task 5: Docs, measurement, report

- [ ] **Docs.** Update:
  - `docs/source/world_file.md`: the layout, every key, the migration
    script;
  - `clouds.md`: the genera cap, the motion keys;
  - `atmosphere.md` if it names old keys;
  - the module docstrings of `world_file.py` and `world.py`.
- [ ] **BACKLOG.** Mark the done items of "World file and weather".
  - Keep: local wind, waves, time and season following the clock and the
    sun, and cloud heights in two places.
  - Add "presets place their own towers".
- [ ] **Measure.** Run `cloud_bench` at `start` and `--genera` against the
  pre-change numbers (`run1/run2 scale0` above: start 4.26 ms), under HIGH.
  Defer it if another agent holds the GPU.
- [ ] **Run** `pytest -n auto`, `invoke quality`, and `pre-commit run --files`
  on the new files.

## Revision (2026-12-03): the user's second review

Done in one pass (no commits; the user commits):

1. `CloudSettings.genera`: `cumulus` replaces `convective` (LOW, MID): no
   genera, one cumulus field (`CloudType.CUMULUS`) under the weather's cirrus
   at the climate's slab (`PlanetClouds` / `CloudMarch(high_slab_m=)`,
   `weather_cirrus(weather, high_slab_m)`, `check_layers(..., high_slab_m)`).
   `World`'s own layer check is made at the `all` cap, so a file runs at
   every quality. BACKLOG: the genera march's cost.
2. `terrain.planet.ClimateParams` is `TemperatureParams` + `HumidityParams`
   with explicit names; the body's `climate` holds them and its terrain gets
   them (`config._INJECTED` / `_BODY_GIVES`, `Context.climate`,
   `world_file._read_climate`; `BodyLook.__post_init__` replaces
   `spec.climate`; `ClimateLook.of(spec, weather)`). `ClimateLook.weather`
   is optional.
3. Every key of the climate block renamed (design, "The layout"); the
   cover's knobs in `clouds.cover` (`CloudCoverLook`), the cirrus slab as
   `base_altitude_m` / `thickness_m`, `CloudWind.boiling_rate_factor` /
   `morphing_rate_factor`.
4. `migrate_world.py` lifts the terrain's `climate` into the body's (its
   comment lines kept) and writes the new names; the shipped files are
   regenerated from `ff13faf` with it, their hand-fixed headers kept.
5. Tests, docs, CHANGELOG; the vague names outside `climate` proposed in the
   design's last section for the user.
