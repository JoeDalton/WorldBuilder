# World files

A whole world, in one line of a game:

```python
from world_builder import load_world

world = load_world(app, "my_world.yaml")      # once: lens, bodies, fields, sky, sun, lights
...
world.update(camera_in_the_world)             # every frame, once the camera is placed
...
world.destroy()
```

[`world_builder.world_file`](../../src/world_builder/world_file.py) reads the
file, builds the [`World`](world.md) it describes, puts its depth
camera on it and returns a `GameWorld`: `.world` (the `World`), `.depth`,
`.spec` (what the file defined), `.body(name)`, `.field(name)`, `update` and
`destroy`. The camera stays the game's: it sits at render's origin, and the
game gives `update` its position in the world frame (float64, metres).
`GameWorld.views` is a list of more cameras (a rear-view mirror's camera
NodePath): while one is in it, the asteroid fields and rings are drawn for it
too (their rocks are held and drawn for every view), with no second update.
The terrain, sea, trees and clouds are the main camera's alone. Add the
camera when the mirror is shown, remove it when it is not.
`GameWorld.load_steps(step, quiet_s=0.5, timeout_s=60.0)` is a game's loading
phase: a generator that calls `step()` (a frame of the paused game) until
`world.loading` has stayed False for `quiet_s`, yielding once per step for the
game's loading animation, and returns True, or False if `timeout_s` ran out
(logged). It sleeps a few milliseconds after a step that still loads, so the
workers' results get through.
`GameWorld.chart(name)` (`WorldSpec.chart(name)` reads it from a file, no window)
is the body's `BodyChart`: levels write positions in chart metres (x east, y
north of the planet's origin, lat 0 lon 0, z above sea level), and
`position(x, y, z)` turns them into world positions on the sphere, wherever the
file puts the planet (a planet is never rotated: its east, north and up are not
the world's axes); `vector`, `up_at` and `orientation(position, toward)` (a
level orientation facing a point) go with it.
An app without a window (`window-type none`: a game's headless runs) gets
no depth camera (`.depth` is None) and no seas, which both draw through the
window; the rest is built and updated as usual.

`load_world(app, source, *, keep_outs=None, settings=None, backend="process",
clock=None, collision_mask=...)` takes the file, or a `WorldSpec` (what `parse_world` returns: a
game can change it and load it, no file in between), and what is about running
the world, not defining it: the room a level keeps clear in some fields
(`keep_outs={"field name": [KeepOut, ...]}`, added to the file's; an unknown
field name is a `ConfigError`), every terrain's into mask for collisions (`collision_mask`: bodies' ground and
fields' rocks are all solid from the start, nothing to enable), the quality
(`WorldSettings`), where chunks are generated, the game's clock (the clouds move with it;
`world_builder.clock.RealTimeClock` is one for an app without its own), and any other
`World` argument that is the game's (`lights`, `light_scale`, `light_period`).
`parse_world(path)` reads a file without a window (to check it, or to read what
a world is made of); `world_to_yaml(spec)` writes one back.

**A world file is a definition, nothing else.** It has every knob of every
object (no presets), and none of what is about running it: no quality level, no
camera, no clock. A game keeps its worlds wherever it likes; the shipped ones
are in `src/world_builder/worlds/`:

```
python scripts/demo_world.py                                  # solar_system.yaml
python scripts/demo_world.py src/world_builder/worlds/deep_space.yaml
python scripts/demo_world.py my_world.yaml --body planet --lat 12 --lon 40 --alt 900
```

## Keys

Each key is a field of the same name of a look or a spec of the library, so
every knob is there, and a field added to one later is a key with no change to
the loader ([`config.py`](../../src/world_builder/config.py)). Inside a
block every key is required: an unknown key, a missing one, a wrong type or a
value the library refuses is a `ValueError` naming where it is
(`bodies[1].terrain.elevation.tectonic_plate_count: 4.5 is not a whole number`).
A few keys are optional features: left out, the feature is off and nothing
else changes (`terrain.biome_tints`, `terrain.volcanoes`, `terrain.rivers`, a
body's `lava` and its `lava.heat_shimmer`; see [Lava, volcanoes and
rivers](#lava-volcanoes-and-rivers)). A feature that is off is not written
back.

**Units are in the names.** Every dimensional field ends in its unit, short
and SI-style: `_m`, `_kg`, `_kg_m3`, `_s`, `_deg`, `_rad`, `_c` (Celsius),
`_k` (kelvin), `_mps`, `_per_m`, `_per_s`, `_per_km`, `_per_km3`, `_rad_per_s`, `_c_per_m`, and
the scaled ones `_radii` (the body's or the rock's radii), `_heights`,
`_diameters`, `_texels`, `_radii_per_s`, `_per_radius`. A field without a suffix is
dimensionless (a share, a factor, an exponent, a count) or a colour:
`radius_m`, `altitude_m`, `tilt_deg`, `rate_rad_per_s`, `temperature_k`, but
`falloff_exponent` (an exponent) and `alive_count`.

**Ranges are two-element lists** `[low, high]`, the bounds named in the
field's comment: `factor_range: [0.01, 100]`, `temperature_k: [800, 5500]`,
`near_look_fade_altitudes_m: [12000, 18000]`, an annulus's `radius_m: [inner, outer]`, a
distribution's `range: [lo, hi]`.

```yaml
home: planet                        # the body the star's brightness is tuned at (and
                                    # the demo starts at); absent or null = the first
                                    # body with terrain
auto_exposure: {compensation: 0.8, adaptation_s: 0.5, factor_range: [0.01, 100.0]}
                                    # AutoExposureLook: every part's
                                    # exposure times gain(d_camera)^-compensation, clamped
                                    # to factor_range, eased; absent or null = none
sky: {stars: {...}, painted_map_radiance, procedural_star_flux, nebula: {...}, sun_radiance,
      exposure, star_hpr_deg, star_dimming_by_sky}    # SkyLook; absent or null = no skybox
space_ambient: [r, g, b]                          # sky light away from every body
bodies:
  - name: planet                    # what GameWorld.body(name) finds it by
    position_m: [x, y, z]           # world frame
    mass_kg: 5.97e24                # or density_kg_m3 (the mass of that sphere);
                                    # exactly one. The gravity constant is the game's
    radius_m: 6.0e5                 # the body's, its terrain's too (given once: not
                                    # inside terrain)
    terrain: {...}                  # PlanetSpec: every field but its radius
                                    # and climate: elevation, stamps, ...
    atmosphere: {...}               # AtmosphereParams (composition, heights), or null: airless
    climate: {...}                  # ClimateLook: its temperatures, humidity
                                    # and weather (needs air), winds and clouds;
                                    # needed with terrain: see "Climate" below
    ocean: {...}                    # OceanLook, or null: no sea
    lava: {...}                     # LavaLook: a sea of lava instead (not with
                                    # ocean); leave out for none
    ambient: [r, g, b]
    exposure: 0.9
                                    # is_star: false by default: a planet says nothing of it
  - name: sun                       # the star: a body without terrain
    position_m: [x, y, z]           # its centre, world frame
    density_kg_m3: 1408.0           # it pulls, it has an altitude, it is solid
    terrain: null                   # no terrain: no atmosphere, clouds nor ocean
    radius_m: 6.957e8               # its disc is asin(radius / distance)
    atmosphere: null
    climate: null
    ocean: null
    ambient: [0, 0, 0]
    exposure: 0.9
    is_star: true                   # the world's star (one at most): StarLook's keys
                                    # flat beside the body's, below
    colour: [r, g, b]                # sunlight above the air, at reference_distance_m
    reference_distance_m: null      # where colour holds; null = the home body's distance
    brightness_curve_points: [[2, 0.5], [10, 1]]  # (distance in its radii, factor) over the 1/d^2
                                    # fall-off, log-log, clamped; [] = none
    surface:                        # StarSurfaceLook: the disc the sky draws
      limb_darkening_linear: [0.45, 0.62, 0.78]    # limb darkening, per channel:
      limb_darkening_quadratic: [0.15, 0.13, 0.08]    #   I = 1 - u (1 - mu) - v (1 - mu)^2
      gain_glare: 1e-4              # lens glare at the disc's edge, share of its light
      pole: [0, 0, 1]               # its rotation axis
      rotation_period_s: 2.19e6     # 0: none
      seed: 7                       # its spots' noise
      magma:                        # MagmaLook, every key required (docs: sun.md)
        temperature_k: [800.0, 5500.0]  # [coolest, hottest]: the lanes (red), the
                                    # granules (white)
        contrast: 0.12              # in (0, 1]: the brightness's power, 1 physical
                                    # (the cool end black), less the cool end brighter
        scales:                     # 1 to 4, in priority order (detail draws the first n)
          - {size_radii: 0.0015, weight: 1.0, period_s: 20.0}  # size_radii: a feature's width;
                                                                # weight: its share (contrast)
          - {size_radii: 0.045, weight: 0.6, period_s: 600.0}  # period_s: one cycle of its
          - {size_radii: 0.0007, weight: 0.4, period_s: 10.0}  #   flow, shorter: faster
        flow_texels: 2.0            # how far a cycle slides it along its slope (a
                                    # feature is 4 texels)
        steering_noise_scale: 10.0            # its steering noise this many times larger
        seed: 7                     # the scales' rotations, in [0, 2^31)
      sunspot_coverage: 0.02              # share of the 5-35 degree bands
      gain_faculae: 0.3             # brightening near the limb, round the spots
    chromosphere:                   # ChromosphereLook: a glowing layer over the
                                    # surface; null: none
      gain_light: 3e-4              # its light at the limb, share of the disc's (0: none)
      height_radii: 0.003           # its scale height: no top edge
      colour: [1.0, 0.15, 0.04]      # its glow, linear
    prominences:                    # ProminenceLook, magnetic loops; null: none
      count: 6                      # alive at once (0 to 12)
      gain_display: 60.0            # brightness as shown (over ~1: yellow to white)
      colour: [1.0, 0.15, 0.04]      # their glow, linear
      opacity_per_radius: 30.0      # how much they hide what is behind
      arch: 0.45                    # the kinds' shares: single loops,
      arcade: 0.35                  #   loops side by side,
      hedgerow: 0.2                 #   sheets of near-vertical threads
      erupt: 0.3                    # the share of arches that erupt
      height_radii: [0.04, 0.15]    # their tops over the surface
      span_heights: [1.6, 3.0]      # feet apart (2: a half circle)
      thickness: 0.2                # tube radius against the height
      arcade_loops: [3, 6]
      arcade_spacing_diameters: 1.6 # in tube diameters
      threads: 6.0                  # across a tube
      thread_contrast: 1.0
      foot_glow: 1.5                # brighter at the feet
      flow_speed_radii_per_s: 3e-4  # gas down the threads
      lifetime_s: [1800.0, 7200.0]
      eruption_speed_radii_per_s: 3e-4
      seed: 7
    corona:                         # CoronaLook, the star's envelope; null: none
      gain_light: 1e-4              # just past the limb (the Sun's ~1e-6)
      falloff: 4.0                  # light as r^-falloff
      reach_radii: 6.0              # where it has faded out
      colour: [1, 1, 1]              # its tint, linear
      field: dipole                 # dipole or rays (demo_world: C cycles them)
      streamers: 0.5                # rays: their contrast
      helmet: 1.5                   # dipole: the helmets' and the sheet's brightening
      holes: 0.35                   # dipole: the open field's light over the poles
      cusp_radii: 2.5               # dipole: where the loops open
      sheet_width: 0.12             # dipole: the streamer sheet's half thickness
      warp: 0.15                    # dipole: how far the sheet folds
      plumes: 0.6                   # dipole: the polar plumes' contrast
      tilt_deg: 10.0                # dipole: off the star's pole
      seed: 7
fields:
  - name: ring
    position_m: [x, y, z]
    axis: [x, y, z]                 # which way the field's z axis (a ring's normal)
                                    # points; or orientation: [w, x, y, z]
    spec: {...}                     # FieldSpec: shape, density, sizes_m, spin, shapes, ...
    ambient, exposure, far_m, haze, keep_outs
```

**The sun is a body.** The star is an entry of `bodies` like any other: it
has a position, a radius, a mass and an altitude, it pulls and it is solid. It
has no terrain (`terrain: null`), so no air, clouds or sea, and `is_star:
true` with its keys makes it the world's light (one at most). A body without terrain and
without a star is a plain solid sphere. A world without a star has no
sunlight. A top-level `sun:` key is refused with a pointer here.

Conventions of the few types that are not plain mappings of fields:

- **Union**: a field's `shape` and a spin's `axis` say which with `type`
  (`box`, `sphere`, `annulus`; `isotropic`, `around_axis`).
- **Distribution**: `{kind: power_law, q: 3.0, range: [50, 2000]}`, the
  factory of that name with its arguments (its `lo` and `hi` as `range`) (`uniform`, `normal`, `lognormal`,
  `power_law`, `u_shaped`, `table`).
- **Enums** are their values (a pin's `preset: hurricane`).
- **Places and angles**: a planet's origin is lat 0, lon 0 (no reference
  point); everything weather-like is placed by latitude and longitude, and
  every angle is a compass bearing (degrees clockwise from north).
- **A sea** is there when the body has an `ocean` or a `lava` (the
  terrain's `has_ocean` is the body's, not a file key).
- **Stamps and paints** (`terrain.stamps`, `paints`, `density_paints`) place
  an image by latitude, longitude and size in metres (`placement: {lat_deg,
  lon_deg, width_m, height_m, rotation_deg}`); image paths are relative to the world file's
  folder.
- **Stars**: `sky.stars` is a `Starfield`'s arguments (`seed`, `star_count`,
  `galactic_pole`, ...); null is the default one. `nebula.palette` is a list of
  colours or a palette name (`violet`, `emerald`, ...).
- Numbers: PyYAML reads `1e6` as text (it wants `1.0e+6`); the loader accepts
  both. Quote hex colours (`"#808080"`).

### Climate

A body's `climate` holds its temperatures and humidity (its terrain's: they
put the snow, the deserts and the forests where they are, so a body with
terrain needs a climate) and its `weather`; in the weather its `pins`, its
`upper_wind` and its `clouds` (`world_builder.climate`). Every key says what
it is, and every key of the shipped files has a comment:

```yaml
climate:                          # ClimateLook; null: none (a body without terrain)
  temperature:                    # TemperatureParams, degrees C
    sea_level_mean_c: 14.0        # the planet's mean at sea level
    regional_variation_c: 9.0     # its regional patches, plus or minus
    equator_to_pole_difference_c: 40.0
    altitude_cooling_c_per_m: 0.0065  # the lapse rate: snow on the peaks
    regional_wavelength_m: 140000.0   # the patches' size (scaled with the radius)
    regional_octaves: 4
  humidity:                       # HumidityParams, in [0, 1]
    planet_mean: 0.5              # 0: airless, no weather
    regional_variation: 0.35
    regional_wavelength_m: 105000.0
    regional_octaves: 4
  weather:                        # WeatherLook; null: no weather (and no clouds)
    seed: null                    # null: from the planet's seed
    snapshot_time_s: 0.0          # the moment the systems are taken at
    pressure_systems: true        # false: no lows, highs or tropical cyclones
    thermal_equator_lat_deg: 0.0  # where the belts are centred: the seasons move it
    pins:                         # one list, at lat/lon
    - type: system_pin            # a synoptic preset: the systems form round it
      lat_deg: 15.0
      lon_deg: 150.0
      preset: hurricane
      long_axis_heading_deg: null # compass; null: 90, the westerlies'
    - type: tower_pin             # one genus's disc, painted over the weather
      lat_deg: 42.3
      lon_deg: 10.0
      genus: cumulonimbus
      radius_m: 6000.0
      core_coverage: 1.0
    upper_wind:                   # UpperWindLook: blows the cirrus and the anvils
      jet_stream_by_latitude: null      # null: the planet's own jets
      pressure_system_wind_ratio: 0.8
    clouds:                       # CloudsLook; null: a clear sky
      noise_seed: null            # null: from the planet's
      convective_base_altitude_m: 2200.0
      stratus_base_altitude_m: 900.0
      cover:                      # CloudCoverLook: how much, and where
        background_by_latitude, background_bias, edge_softness,
        dry_air_factor, hot_desert_loss, over_sea_gain,
        windward_slope_gain, windward_slope_scale,
        terrain_smoothing_wavelength_m, mesoscale_wavelength_m, mesoscale_strength
      cirrus_family:              # CirrusFamilyLook
        base_altitude_m, thickness_m, background_by_latitude,
        background_bias, pressure_system_share, mesoscale_strength
      motion: {boiling_rate_factor, morphing_rate_factor}  # null: they stand
      lighting: {cloud_sunlight_gain, cloud_skylight_gain, cloud_base_skylight, cloud_albedo}
```

The weather decides the genera (stratus to cumulonimbus, the cirrus family
above) and where each is; `CloudSettings.genera` caps which are drawn at all:
`convective` (the low and mid presets: the convective clouds alone, tower
pins included, the cheapest), `stratiform` (high: the
convective clouds and the stratus family), `all` (ultra). The weather's
cirrus is drawn under every cap, at `cirrus_family`'s slab. The clouds take
the body's `exposure`, and move with the game's clock ([Motion](clouds.md#motion)),
on the weather's winds read at lat 0, lon 0.

### Lava, volcanoes and rivers

Optional features, each off when its key is left out (`volcanic.yaml` has
them all):

```yaml
bodies:
  - name: volcanic
    terrain:
      ...
      biome_tints:                # BiomeTints: each biome's albedo times an RGB
        snow: [1, 1, 1]           # (all six required; 1s: as drawn without)
        rock: [0.066, 0.074, 0.085] # basalt
        grass: [1, 1, 1]
        forest: [1, 1, 1]
        desert: [0.023, 0.04, 0.14] # ash: the orange sand made dark grey
        beach: [0.019, 0.024, 0.052] # black sand
      volcanoes:                  # Volcano, pinned
        - {lat_deg: -6.4, lon_deg: 33.4, base_radius_m: 14000.0, height_m: 2500.0,
           crater_radius_m: 1200.0, crater_depth_m: 450.0, kind: erupting,
           outline_irregularity: 0.25, outline_lobes: 2}  # its outline: a share of its radius, bulges
      rivers:                     # River: a source traced downhill
        - {lat_deg: 42.3, lon_deg: 10.2, width_m: 120.0, depth_m: 6.0,
           max_length_m: 60000.0, step_m: 100.0, max_cut_m: 1500.0}
    lava:                         # LavaLook: the lowlands hold lava (not with ocean)
      magma: {...}                # MagmaLook, as the star's; scales' size in metres
      emission_gain: 1.8          # the magma's light, times its mean
      crust_albedo: [0.05, 0.045, 0.04]  # the cooled crust, linear
      crust_roughness: 0.7
      shore_glow: [1.2, 0.25, 0.05]      # its red light on the shore, linear
      shore_glow_height_m: 40.0   # over which that light falls by e
      river_current_texels: 3.0   # a river's crust down its path, a flow cycle
      heat_shimmer:               # HeatShimmer; leave out for still air
        strength_px: 2.5          # the most a pixel moves (of a 1440-line view)
        max_distance_m: 3000.0    # how far the heat is seen
        rise_px: 60.0             # how far above the hot ground it shimmers
        speed: 1.5                # the eddies' drift up, their size a second
      seep:                       # LavaSeep; leave out for none
        lanes: 48                 # the lanes round each active cone
        active_share: 0.3         # the share holding a rivulet
        width_m: [6.0, 20.0]      # a rivulet's width
        reach: 0.5                # the longest, a share of the flank
        gain: 1.5                 # times emission_gain
        speed_mps: 4.0            # the pulses running down
        pulse_m: 60.0             # their spacing
      spatter:                    # LavaSpatter; leave out for none
        bombs: 1200               # an erupting volcano's a cycle
        launch_speed_mps: [80.0, 220.0]
        spread_deg: 20.0          # the widest from the vertical
        gravity_mps2: 39.24       # 4 g: quicker arcs, as high
        size_m: [1.5, 6.0]
        bursts: 6                 # the bursts a cycle
        cycle_s: 12.0             # at least 2 x the fastest launch / gravity
        vent_share: 0.25          # vents within this share of the lake's radius
        cooling_s: 7.5            # bright orange to dull red
        gain: 6.0                 # times emission_gain
        max_distance_m: 60000.0   # drawn within this of the vent
      glow:                       # LavaGlow; leave out for none
        cloud_gain: 0.5           # on the clouds' undersides
        ground_gain: 2.5          # on the ground round it
```

- **Biome tints** multiply the shared ground materials per biome, so a
  planet can have black rock without textures of its own. The terrain
  preview is tinted the same way.
- **A volcano** is a concave cone with gullies, laid on the ground at its
  centre, with a crater and a rim at its summit. The ground's ranges and
  hills are levelled under it; its small relief is kept, softened on the cone,
  none in the crater. Its outline is not round: it wanders by up to
  `outline_irregularity` of its base radius in `outline_lobes` main bulges
  (and smaller ones, `outline_lobes` + 1 and 2 x `outline_lobes` + 1), at
  phases of its own; its crater and rim stay round. Its
  `kind` says what else it does: `dormant` nothing, `lava_river` holds a
  lake low in its crater (under half its depth from the rim) and sends a
  river down from a vent on its flank, `erupting` holds no lake or river
  but, on a planet with clouds, stands a pyrocumulus over it: a convective
  tower rooted in its crater, loosely a funnel widening upward, leaning
  downwind, its anvil over its top, with a thunderstorm inside. On a lava
  planet a `lava_river` one may glow with rivulets down its upper flanks
  (`seep`), and both throw spatter from their crater (`spatter`; an
  erupting one all its `bombs`, a `lava_river` one 30 %).
- **A river** is traced once, downhill from its source, when the planet is
  built: it never rises, cuts through a pit up to `max_cut_m`, and ends in
  the sea, in a crater's lake or at `max_length_m`. Its channel is carved
  `depth_m` under its surface. Its liquid is the planet's: water, or lava on
  a planet with `lava`. Keep it a few vertices wide (100 m and more): a
  coarser mesh paints it on the ground instead.
- **Lava** takes the sea's place: no waves, foam or reflection, a dark crust
  under the magma's glow, the shore lit red from below. Far away its
  features fade to their mean (a feature under 1.5 pixels of the pixel's
  area, so a grazing view keeps them a few times further than its longer
  axis would), and that flat lava shows on screen what the textured lava
  does on average (the magma's table is matched through the tonemap at
  `emission_gain` times the body's `exposure`). A lava river flows: its
  crust slides down its path (`river_current_texels`), faster where it is
  steep, still at its source, in a lake and where it meets the sea. Its
  `glow` lights what is round it: the clouds' undersides over it and the
  ground near it, each by the share of lava within the height above it
  (about 5 km wide near the ground, up to 38 km under high clouds, on the
  volcanic planet), at the
  lava's far colour times `cloud_gain` or `ground_gain` (the ground's
  basalt is dark: its gain is the larger), and an erupting volcano's vent
  lights its pyrocumulus's foot orange. Left out, only the shore's
  `shore_glow` uplight is lit. The heat shimmer
  is a post pass, so it is off on a view drawn straight into the window,
  and the `render` settings' `heat_shimmer` turns it off.

## Links between files

Any block may be `{file: other.yaml}`: the content of that file, in its place.
The file must be **in the same folder as the world file** (a plain file name;
a path is an error), wherever that is, so a game's folder of worlds moves as a
whole. Keys beside `file` replace the file's own, so one body definition serves
many places:

```yaml
bodies:
  - {name: planet, file: planet.yaml, position_m: [0, 0, 0]}
  - {name: moon,   file: moon.yaml,   position_m: [-1.9e6, -1.1e6, 2.09e7]}
fields:
  - {name: ring, file: ring.yaml, position_m: [6.0e7, 1.5e7, 0], axis: [0.25, 0.1, 1.0]}
```

Links nest; a circle is an error.

## The shipped worlds

- `sky.yaml` (the sky, linked by both worlds), `stamps/` (the images
  `planet.yaml` places).
- `solar_system.yaml`: `planet.yaml` (a 600 km earthlike planet: air, the
  weather's genera and cirrus family, a sea, four hand-made stamps and three paints), `moon.yaml` (an airless 200 km
  moon 21,000 km away), `ice.yaml` (a cold dry planet 3000 km across, with air
  and clouds), `ring.yaml` (a ring of ice rocks, ringlets and a gap, from 5,000
  to 10,000 km, tilted, around the ice planet), `volcanic.yaml` (a 600 km
  volcanic planet: rugged black basalt and dark grey ash, a lava sea, smoky air, dark ash
  clouds) and the Sun, 1 AU away.
- `deep_space.yaml`: `asteroid_cube.yaml`, a 15 km cube of rocks in open space,
  with a clear corridor to fly through, and the Sun 1 AU away.
- `near_sun.yaml`: the home planet, its moon and a field of rocks 7.25e10 m from the Sun
  (0.55 degrees of radius), for flying to it.

They are written out in full (the library keeps no presets: every planet and
field is defined in a file), and
`earth.yaml`, `desert.yaml` and `forest.yaml` are further planets to link from
a world of your own. `world_builder.load_planet("desert")` reads one planet and
`load_field("ring")` one field (a name of this folder, or a path; each file is
read once). The tests read these files too: `earthlike.yaml` is the plain
default planet, `tiny.yaml` the 20 km one (`tiny_world.yaml` is it alone under
the sun, for the tree scripts).

## Where the code is

- `config.py`: the reader and writer of the looks (`from_config`,
  `to_config`, `dump_yaml`), strict, with the links.
- `world_file.py`: the world file's keys, `load_world` and `GameWorld`.
- `World` and the looks (`BodyLook`, `FieldLook`, ...) are what a world file
  builds; a script that varies a planet by its command line may still build
  them directly.
