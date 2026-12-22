# Backlog

> **A note on the command lines below.** They are the ones used when each
> measurement was made. The hand-built terrain demo and its flags (`--genera`,
> `--showcase`, `--ring`, `--start`, `--planet`, `--cirrus`, the test balls and
> their poses) have since been replaced by world files (`scripts/demo_world.py`,
> [World files](docs/source/world_file.md)), so some of these commands no longer run as
> written; the measurements and what they showed stand.

Features found missing but not made, so the work could move on. Each item
says where it came from. Performance work has its own ranked list,
[docs/source/performance_backlog.md](docs/source/performance_backlog.md);
the asteroid fields', [docs/source/asteroids_backlog.md](docs/source/asteroids_backlog.md).

## World file and weather (the user's review, 2026-12-02)

Raised after the clouds' motion
([design](docs/superpowers/specs/2026-12-02-cloud-motion-design.md)).

- **The clouds should follow the local wind** (`World.wind_at`, the
  weather's own at each place), not one wind read at a point for the whole
  planet (`motion.weather_winds`). **Done round tropical cyclones**
  (2026-12-03, [design](docs/superpowers/specs/2026-12-03-hurricane-look-design.md)):
  per-system swirls, two phases with a histogram-preserving blend
  (`motion.weather_swirls`, `cloud_swirl.glsl`). Left:
  - **the general local wind**: two-phase advection by a low-resolution
    velocity cube map (the weather's winds, 64-128 texels a face; Neyret
    2003, Heitz and Neyret 2018). Cost: twice the advected octaves' fetches
    everywhere (the swirls' fades cost +0.6 ms from orbit and +1.1 ms in a
    hurricane's eye at 1600 x 900, inside their reach only), one more cube
    fetch a sample; the bakes re-baked about once a period. Straight-line
    advection smears inside a vortex (the CPU spike: read 100+ km upstream
    across the flow's curve), so the swirls stay for the cyclones;
  - **the swirls' fades** (now 10 % of the time, 30 s each) cost twice the
    noise inside a storm. Cheaper ways, to weigh on the look: the fine
    octaves and the billows from one phase picked per pixel (the resolve
    blending them), the coarse two blended; every read from one phase
    picked per pixel (no extra cost, an image cross-fade instead of the
    histogram-preserving blend). Done (2026-12-03): the swirls' variant
    only over the storm's screen rectangle, no swirl in the high layer and
    the far masses, fades from 30 % to 10 % of the time;
  - **the resolve** reprojects with the planet's one rotation; inside a
    swirl its variance clamp takes the rest (not measured with the clock
    running);
  - **the weather's wind outside a cyclone's core**: `synoptic.fields.wind`
    turns geostrophic past four radii of maximum wind, about 130 m/s at
    40 km from the eye at 15 N on the 600 km planet (f floored at 5
    degrees); the swirls take the cyclone's gradient wind over its reach
    instead. The eyewall's gradient wind, 42 m/s at 9 km on the shipped
    planet (193 m/s in the earlier spike's), to check against
    `TC_MAX_WIND`;
  - the storm stands at the weather's snapshot (no track motion).
- **The clouds' motion has no quality setting**: the wind's drift, the
  boil, the morph and the swirls (`climate.CloudWind`) can only be switched
  off in a world file (`clouds.motion: null`), where they stand still. A
  `CloudSettings` knob (e.g. "Cloud motion": off / wind only / full) would
  let a player trade them for frame time: off, the march's `CLOUD_SWIRL`
  variant never draws and the bakes are never stale (`motion.stale`), and
  the billows' boil and the morph's reads could be compiled out (their
  cost not measured yet: `frame_profile` with `motion` None against the
  default).
- **The demo's ocean waves** take a fixed `ocean.wave_wind_direction` / `wave_wind_alignment`;
  the local wind should drive them too.
- **Done (2026-12-02, [design](docs/superpowers/specs/2026-12-02-world-file-climate-design.md))**:
  `has_ocean` gone from the file, the `climate` / `weather` / `pins` /
  `wind` / `clouds` layout, `cloud_type`, `cirrus` and `genera` gone (the
  weather decides, `CloudSettings.genera` caps), pins and features one list,
  no reference point (lat 0, lon 0), the cirrus in one place
  (`cirrus_family`), compass headings, seeds derived from the planet's, the
  anvils' wind override gone, the light knobs in `clouds.look` with explicit
  names, one exposure. Then (2026-12-03): one `climate` key (the terrain's
  temperatures and humidity moved into the body's), every key of the block
  renamed to say what it is, and the `cumulus` cap (LOW, MID). Left:
  - **the genera's remaining cost**: profiled and mostly fixed on
    2026-12-03 (clouds.md, "Empty-space skipping"): the march stepped
    through the convective band's 8.3 km of clear air above fair-weather
    cumulus and under no cover (95 % of its steps), and the ground's
    shadow marched for ground above the stratus's 600 m base. At 2560 x 1440
    (three_planets, HIGH, 120 frames, median ms, genera / cumulus cap) the
    frames are now ground 10.00 / 9.59, in_clouds 8.77 / 8.40, clouds_low
    10.28 / 10.84, high 8.15 / 7.58 (were +0.5, +0.5, +1.3, +2.2 ms). Left,
    0.2-0.5 ms: the march from 20 km up (1.95 / 1.48: the skip stops where
    the far mean starts), the per-genus loops of the ground's shadow (four
    genera against two), and the sea's reflection's terrain shading the
    clouds' shadow per pixel over the four (0.05-0.14 ms). frame_profile
    (120 frames) puts the rest in the clouds' part (+0.17 to +0.36 ms), the
    CPU's step equal; the parts' remainder is the runs' noise;
  - **what is left to cut in the clouds at the same image** (profiled
    2026-12-03, HIGH, the weather's genera, three_planets, 2560 x 1440,
    120 frames, median ms, ground / in_clouds / clouds_low / high; the
    scratch probe toggled each pass or `uCloudDebug` bit against the frame):
    the march 1.74 / 0.98 / 2.05 / 1.96 (its lighting 0.27 / 0.34 / 0.68 /
    0.45, the sun depth 0.11-0.29 of that, the billows 0.07-0.25), the
    ground-shadow pass 0.55 / 0.47 / 0.88 / 0.67, the bakes (shadow maps,
    light volume) 0.10-0.13, the resolve and composite about 0.2-0.3.
    - **The ground-shadow pass is the one exact saving left** (0.5-0.9 ms
      for a half-resolution pass that mostly reads a map texel):
      `planetCloudShadow` loops over every genus (four on HIGH: a chord, a
      weather read, the far fade, the far table) before it reads the map.
      Profile inside it, then read the map first and make the per-genus
      work conditional: perhaps 0.3-0.6 ms.
    - **The march's stepping** (about 1.3-1.5 ms less its lighting) has
      little exact headroom: each sample already stops early where the
      octaves to come cannot reach the threshold, the empty-space skip takes
      the sky the weather proves empty, and the steps left in clear air are
      the noise's gaps inside covered areas (no bound proves them clear:
      "No longer steps in clear air"); a finer top map would not help, the
      coverage being positive across a broken cumulus field.
    - **Savings that change the look slightly**: skipping the far mean's
      haze (an analytic integral of it, past where the skip stops, which
      costs the view from 20 km up 0.5 ms against the cumulus cap), the
      light refreshed less often along a ray, fewer sun-depth steps;
  - **presets that place their own towers** (`thunderstorms` its
    cumulonimbus, `squall_line` its line, `cold_front` its towers): today a
    tower is a `tower_pin` placed by hand beside the preset;
  - **SpaceFlight's levels** are placed in chart metres from the old
    reference point (20.91 N, 30.4 E): they must be moved by that offset,
    and its world files rewritten in the new syntax by hand (the migration
    script is gone; six of its files also still use `color` / `colors`,
    renamed `colour` earlier);
  - two winds that never meet: `ocean.wave_wind_direction` / `wave_wind_alignment` (the
    waves) and the weather's own (see the waves above);
  - two times: the weather is frozen at `weather.snapshot_time_s` while the
    clouds move with the game's clock; `thermal_equator_lat_deg` is set by
    hand rather than following the sun (and moves only the weather's belts,
    not the terrain's temperatures);
  - cloud heights in two places: the clouds' `convective_base_altitude_m` /
    `stratus_base_altitude_m`, the other genera's slabs in code presets.

## Volcanic planet (#82)

From the lava planet ([world files](docs/source/world_file.md#lava-volcanoes-and-rivers)).

- **The lava's light is a share, not a direction.** The clouds' bases and
  the ground round it take its light from a baked share of lava within a
  radius (`ocean.lava_light`): the ground is lit as much on a slope turned
  away from the lava as on one facing it, nothing is shadowed (a ridge
  between the lava and a valley), the sun's and shadows' marches, the high
  layer and the CPU's mirrors do not see it, and the spatter and the seep
  add nothing. There is no bloom, so its brightness is still tuned by hand
  to the exposure (`emission_gain`); the HDR pipeline (Sun, below) would
  give it.
- **Narrow rivers at coarse LODs.** A river or its lake narrower than about
  three vertices of a chunk vanishes or pops as the LOD changes (the plan's
  risk; the banks' level, `BANK_WIDTH`, fixed the beading at fine levels).
  Not checked since: fly along the volcanic planet's lava rivers from
  orbit down; widen the liquid mask to two vertex spacings at coarse levels
  if they pop.
- **The pyrocumulus's funnel is the GPU's alone.** The CPU's density
  (`noise`'s slab density, `sun_visibility`, the weather's cover queries)
  sees a plain cumulonimbus over an erupting volcano, its foot down to the
  slab's base round the cone. Its lean is the jets' at the tower, not the
  winds' with height.

## Sun (#61)

From the sun plan ([SUN_PLAN.md](SUN_PLAN.md)): the sun is a sphere with a
position and a radius, its direction, size and brightness derived per body,
per camera or per pixel. Left out:

- **HDR pipeline.** A float16 scene buffer, one tonemap + exposure pass before
  FXAA/FSR in `post/chain.py`, shaders writing linear light. Today each shader
  turns its linear light into display values itself (exposure x
  `aces_tonemap`, gamma) and writes 8 bits per channel, so anything brighter
  than white is lost at once. HDR would give:
  1. *Real bloom*: the bright pixels survive the scene, so light bleeds over
     everything: the sun over a ridge, a hull or a cloud edge, emissive ship
     parts, glints on the sea. Without it the sun's glare is painted
     analytically where the sky shows and stops at foreground edges.
  2. *Eye adaptation to what is on screen*: measure the image's luminance (a
     mip chain or a histogram) and set exposure from it: a planet's shadow, a
     total eclipse, a cave looking out, a night side, a near sun. Without it
     exposure follows values the CPU knows (the sun's distance gain).
  3. *One exposure, one tonemap*: five copies of exposure exist, every part
     must apply the same curve (the sea un-tonemaps its 8-bit reflection,
     the stars add after the tonemap). With HDR the parts add light, and the
     look is changed in one place.
  4. *Linear blending of bright layers*: clouds, haze and air over a bright
     sun keep the highlights' brightness and colour.

  Cost: a float16 scene buffer (twice the memory and bandwidth), one more full
  screen pass (+ bloom mips, ~0.3-0.6 ms at 1440p). Affects: the scene buffer
  (`depth.py`), `aces_tonemap` in about 6 shader families (terrain, models,
  clouds, asteroids, sky, stars), the sea's `displayInverse` reflection
  decode, the stars' after-tonemap add, the cloud march buffers, every
  per-part exposure, the NumPy twins (`ocean.py` `aces_tonemap`).
- **One physical sun brightness.** Derive the terrain colour,
  `scattered_sunlight_gain`, `sun_brightness` and `sun_radiance` from one surface
  radiance, E = L_sun * pi * (R/d)^2. Re-tunes every look.
- **Limb-darkened eclipse coverage**; a terrain-bake penumbra from several
  occluders (the bake stores the centre ray's only); cloud and ring shadows
  softened by the sun's size (one ray today).
- **Sun glint on the sea** (`sea.glsl` has no sun direction today).

## Models (shadows' part G, #13)

The model shader (`world_builder.objects`, [Lighting on
objects](docs/source/object_lighting.md)) lights a model's colour, normal
and roughness, and at the PBR tiers (`ModelSettings.shading`) its
metalness, normal map and emission; at the full tier its glTF occlusion
map, the sky blurred by its roughness and the ground's bounce. Left out:

- **Occlusion without a map.** Only a model with a glTF occlusion map has
  any (3 of SpaceFlight's 15 ships). A per-vertex bake on the GPU when a
  model is tracked, or a screen-space pass, would cover the others.
- **An occlusion map in a .glb, or embedded in a buffer.**
  `objects.gltf_occlusion` reads .gltf files and their image files only.
- **The ground under a model.** Its bounce takes one albedo per body
  (`GROUND_ALBEDO`, 0.2): the biome or the sea under the model, and its
  height above the ground (the bounce fades with it), would refine it.
- **The blurred sky's horizon.** The sky-view table is warped (crowded at
  the horizon and toward the sun), so its mipmaps blur unevenly, and below
  the horizon a reflection takes the even sky and the ground's light.
- **Emission's scale.** glTF's emissive colour is added as linear light
  as it is (1 is a white surface's light under a dim sun): no exposure of
  its own, no bloom.
- **The clouds' half-resolution pass.** There a shaded model is drawn whole
  as an occluder (only its depth is kept), where the terrain swaps in a
  depth-only fragment stage (the `PASS_TAG` tag state). A tag and a
  depth-only model stage would do the same.
- **The asteroids.** Their rocks and haze take the bodies' shadows (part
  I: a planet's across its ring), but not the world's other terms (the
  objects' shadows, a ring's own).

## Objects' shadows (shadows' part H, #13)

The casters' map (`world_builder.shadows.casters`) works as planned; left
out:

- **On the CPU.** `World.lights_at` (Panda3D's lights at the camera, a
  tracked node's own) does not see the objects' shadows: a model drawn by
  Panda3D's lighting under a ship stays lit. A read-back of the map at a
  few points, or rays against the casters' spheres, would do it.
- **Casters far apart.** One map spans every caster: two ships kilometres
  apart share its texels (a ship's shadow goes soft). Splitting the
  casters into clusters (a map each, or an atlas) would keep them sharp.
- **The clouds and the sky** do not receive them: a ship over the deck
  casts nothing on it. A fetch per billboard vertex (as the mountains')
  would do it.
- **Cut-outs.** The depth-only stage ignores textures: a model whose alpha
  cuts holes (a lattice) casts a solid shadow.
- **The rocks.** An asteroid neither casts nor receives them (see Models).
- **Casters behind the camera.** A caster whose shadow is too small to see
  is left out, but one near the camera whose shadow falls behind it still
  costs the pass. Testing its shadow's cylinder against the view's
  frustum would save it.

## Rings (shadows' part I, #13)

- **A ring's own shadow on itself.** Its rocks and haze are not shaded by
  the ring between them and the sun (at a low sun across it, its far side
  should be dimmer).
- **The sun through the planet's air.** On its way to the ring, the sun
  grazing the planet's limb is not reddened: the planet's shadow on the
  ring has a penumbra but no red edge.

## Sky

- **A black band at the horizon from low over ground below the base
  radius** (found 2026-11-27 during the #57 spike; the same with the split
  cameras and with one reversed-Z camera: 91,248 black pixels, rows 795-912 of
  2560 x 1440, in both). On the ice planet at `--at -64.8560 -160.1385 7 -152
  2` (`ice`, the world file's sun, a low one), 7 m above the base radius and
  2,878 m above the ground around: between the sky and the terrain's horizon a
  black strip. Likely the sky's ground test (`atmoHitsGround`) takes rays that
  dip under the base sphere's horizon as hitting the ground, while the real
  ground there is lower and those rays reach a farther, lower horizon: nothing
  draws them. Not looked into further.

## Clouds (shadows' part F, #11)

- **The far cloud deck's rim.** The billboards at the deck's distant rim
  show their rectangular edges; the long shadows (`cloudFarDepth`, one value
  per billboard) darken some of them, which makes them stand out a little
  more at dusk (`dusk_in_clouds`).

- **A translucent volume in front of a cloud** (`World.track_translucent`,
  `cloud_cover.glsl`): the cloud behind a shield is not dimmed where the shield
  overlaps it (`(1 - cover * a)` on the cloud's term); one distance per pixel
  (the cloud's representative one, not its front), so a shield inside a cloud
  is all in front or all behind; cirrus decks (`deck.py`, their own bins) not
  covered.

## The raymarch (MARCH_PLAN)

The raymarch (`CloudSettings.renderer = "march"`, `clouds/march.py`) draws
the low clouds, with genera (two families in one pass), casts their shadows
on the ground, sea and models, and lights itself from the cloud shadow maps
where they hold it. Phases 0-3 are done (MARCH_PLAN.md); Phase 4 (speed,
then the default) is measured, not built. What is left:

### Steadiness

- **Salvage the TXAA of the `cloud_2` reference shader (its Buffer D)**
  (user's request, 2026-12-02, while planning the clouds' motion:
  [design](docs/superpowers/specs/2026-12-02-cloud-motion-design.md)). It is a
  full-resolution pass after the clouds are drawn: the 3 x 3 neighbourhood's
  mean and spread (Salvi's variance clipping, as written up by Wyman), the
  history clamped to mean +- 0.75 sigma, then 95 % history, 5 % current. Our
  resolve (`cloud_resolve.frag`) already clamps its history the same way, but
  wider (1.25 sigma over a 4 x 4 bump) and on the reconstruction of the 1-in-N
  samples. So what is worth taking is a *second*, full-resolution
  temporal pass after the resolve, which would hide the block's noise and the
  ghosting of moving clouds, and whose cost (one full-screen pass, 9 reads)
  must be measured against the budget. To be tried once the clouds move.

- **Horizontal lines across the deck seen edge-on from just above it**
  (reported 2026-11-27 in `demo_world.py` at rest; there with the split
  cameras already, `a9297a6`, as with the reversed camera and with Task 7's
  view depth: not the depth work). Reproduce:
  `terrain_shots.py --offscreen --size "2493 1408" --at 0.8057 30.4001 2956 0 -4
  --pose at` (the camera 2,957 m up, pitch -4, the cumulus deck's top just
  under it): thin bright and dark rows through the deck's grazing far side,
  steady in a still view. Suspects, not checked: the march's 4 x 2 block at
  HIGH (rows traced two at a time) or the resolve's history at grazing
  angles. Not looked into further. Likely the same cause as the contour
  lines fixed on 2026-12-20 (performance.md §49: the resolve's depth weights
  reacting to the terrain hidden behind an opaque deck), not re-checked at
  this pose.

- **The light volume re-baked mid-flight lights the clouds anew at once**
  (found 2026-11-08, performance.md §30). A bake is started when the camera
  has moved 3 % of the volume's reach or the reach has changed by as much,
  and a descent of ~130 m from 2.3 km changes the reach that much
  (`light_reach` follows the camera's height above the slab's base). The new
  volume, its texels laid out anew, is swapped in whole: the shaded base of
  an anvil 30 km off changed by ~25 levels in one frame (bakes frozen, none).
  The history then takes ~33 frames, now ~8 in motion, to follow. Ideas: a
  reach that changes in steps or with hysteresis; blending the old volume
  into the new over a few frames (the readers read both); measuring the pop
  in motion with the bakes not frozen.
- **The step budget spent in clear air from inside the slab** (measured
  2026-11-08 at the user's tower pose): flying inside the convective slab,
  the rays toward an anvil 30 km off take ~125 steps, 89-95 % in clear air,
  5-13 in the cloud. Few samples in the cloud make each one noisy on its
  shaded side, which the resolve's clamp then reads as change. The
  weather-aware skipping (RENDERING_PLAN.md, the bands' item) was measured
  (performance.md §31): it clears 18-29 % of those clear steps there and saves
  no time (the fair-weather weather allows cloud almost everywhere; only the
  noise says clear); 89 % and -1.3 ms above the cumulus tops (4.9 km).
- **A `motion_shots` run at the stratus pose once read 26 % extra cloud**
  (error 10.6 against 1.4 when run again, 2026-11-08): not reproduced, maybe a
  light-volume swap during the flight or the converged twin's settle. Worth a
  look if it comes back.

- **The "orange-peel" mottle on a deck (the sun term's noise, at rest):
  settled** 2026-12-20 (performance.md §49): a three times longer still
  history (`MIN_WEIGHT` 0.01) halves it, the history in full float. In motion
  it stays the moving weights' (each sample's sunlight noise, then the smooth
  mean); the local sun steps are its source (none: flicker 1.05 to 0.58),
  but fading them with the footprint did not reach the near deck. Ideas: a
  smoother local read (fewer octaves, a wider step); see the review
  (`docs/literature/cloud-rendering-review.tex` §2, §6).
- **A per-pixel or per-genus wind in the reprojection** (review §6, Nubis
  Evolved and RDR2 reproject with the wind): the resolve carries the history
  by the camera's move less the clouds' (`CloudMarch.cloud_move`: one wind
  vector, the low clouds' at the camera's column and the slab's mean
  height). Other heights, genera, the high sheet's spin and far clouds under
  another wind are carried by the camera alone. With the live clock the
  still noise at the user's pose was 1.55 against 1.25 frozen before the
  longer history, 0.99 against 0.59 after, and no ghosting at the deck's
  holes over 600 frames. Worth it if a fast wind or a time-lapse (`]`)
  ghosts.
- **The RCAS default and its denoise** (review §7): `FSR_RCAS_DENOISE`
  scales the sharpening by the local noise. Sharpening is a separate
  one-pixel effect, not the mottle (review §2); to look at if the user finds
  the clouds' edges crunchy at the default sharpness.
- **A far-cloud impostor** (review §8, Harris 2003): clouds past a radius
  drawn as cached sprites. Only if the far slab's cost shows up again; the
  mid range measured not worth it (performance.md §48).
- **Jitter is mostly gone** (Phase 4.1: still p99 under 2.5 levels at HIGH and
  ULTRA, moving grid under 0.05); what is left is the genera at LOW (24 steps
  over a 10 km slab: still p99 6-7) and a softer cumulus at LOW. Before 4.1 it
  was, at the 20 km pose, 1.6 mean / 9 at p99. It sits on thin edges and holes in the
  cloud, where a ray's jittered steps land on or miss the cloud, and in the
  lighting's noise (the flat colour, `--cloud-debug 8`, is clean; the sun
  march and the powder term, which follows the billowy density, are the
  suspects). Ideas, none tried: the powder term from the density without
  billows; the lighting evaluated at the segment's mean position per
  pixel, or only where alpha x transmittance matters (also a speed idea,
  below); a per-pixel blue-noise offset instead of the interleaved gradient
  noise; a lower `MIN_WEIGHT` for far pixels; more samples per segment far
  off (`SEGMENT_SAMPLES`, +0.4-0.9 ms). Measure with `cloud_bench.py
  --stability 30` (still) and the `--turn` / `--move` runs; the
  performance.md §23 "Steadier" tables are the baseline. Tried since and
  dropped (performance.md §24, "Tried and dropped"): a space-time blue
  noise for the jitter (no change), EVE-Redux's exact-pixel reconstruction
  (a grid, steadiness halved), a Catmull-Rom history read (softer, more
  flicker).
- **Sky occlusion from a zenith map: not built** (the EVE salvage plan's
  Phase 4 item 2). The cloud shadow maps' bake marched straight up would
  give each march sample the optical depth above it. But the CPU twin puts
  the genera's convective towers optically *thinner* than an overcast
  cumulus deck (median vertical depth at the base 0.8 against 4.9; p90 3.0
  against 6.9), so one depth-to-sky-light scale that keeps a cumulus base
  as today lightens tower bases; the height ramp (`skyReach`) already follows
  each column's own top. Its gain would be the stratus under an anvil and
  holes in a deck. **Done by the light volume's sky channel** (RENDERING_PLAN.md C.3): the march's sky
  reach is `mix(skyOcclusion, 1, exp2(-depth up))` where the volume holds the sample, the ramp elsewhere
  (`--cloud-debug 512`: the ramp). Watch the tower bases against a cumulus deck's (the twin's warning above)
  in the user's flight checks.
- **Softer in motion at an eighth (4 x 2, HIGH)**: sharpness 0.92-0.94
  plain, 0.75-0.85 in towers, against 0.95-0.97 and 0.84-0.94 at a half.
  Not the jitter, the bilinear mix of the fresh samples or the history's
  filter (all three measured, §24). Ideas, not tried: the history's lag in
  motion (`MIN_WEIGHT`, the clamp's width without `uStill`); tracing more
  pixels a frame while the view moves (a half while turning, an eighth when
  still: the march's cost is in its traced pixels).

### Look

- **The deck's lighting does not match across the mid range near the
  terminator** (the user's screenshot, 2026-12-20, 1600 x 900, HIGH, game
  time 3.7 min at x1). Launched with `demo_world.py --body planet --lat 20.91
  --lon 30.4 --alt 30000 --heading -120 --pitch -5`, then flown to the ice
  body: `--body ice --lat 2.24106 --lon -91.57041 --alt 12036 --heading
  -106.2 --pitch -7.4` (the start fixes the towers: reproduce with both, a
  `WorldDemo(start=...)` over the planet then `place_camera` over the ice;
  `cloud_noise.py`'s one `--body` cannot start and look over two bodies).
  The near deck is grey with
  orange-pink tops, the band beyond it up to the horizon a flat, saturated,
  brighter orange, and the horizon itself pale pink: three lightings of one
  deck. **Investigated 2026-12-21** (`terrain_shots.py --start 20.91 30.4
  --at-body ice --at ... --cloud-time 222 --world-sun`, 1600 x 900, HIGH;
  every lighting debug bit): the sun is 5 degrees below the camera's
  horizon, 11 degrees off the view. (1) The near-to-far brightening is the
  terminator itself: the ice body's radius is 1500 km, so the sun rises 3.8
  degrees per 100 km toward it and the sunlight's slant through the air
  shortens fast. The far tables light the near deck like the volume does
  (bit 1: 133/78/77 against 124/86/84). (2) The edge is where the cumulus
  shapes fade to their mean (footprint 0.15-0.6, from about 98 km at
  1600 x 900): beyond it, an even orange with no shaded sides; near the
  horizon the whole fade fits in a few rows, so it reads as a line. Bits
  1024, 512, 16384, 8192 and 2048 move no edge. A fix is a far relief (the
  "Shaped far tops" entry below) or a wider fade: a look call. The
  suspects first listed, in the order they were checked: the march's hand
  over to the far tables (`detail` and `shading` fading over footprints
  0.15-0.6, the far averages by the sun's cosine, `deckLightCosMin`) against
  the near clouds' light volume, which disagree most where the sun's cosine
  changes fast across the view (the terminator); the local sun steps' hard
  switch at footprint 0.04 (`LIGHT_LOCAL_FOOTPRINT`); the twilight term.
  Start with the debug bits that take the lighting apart (`--cloud-debug`
  1024, 512, 16384; clouds.md's list) at that pose, then a crop across the
  band.
  **Arcs fixed 2026-12-21** (performance.md §54): the user's second pose,
  `--body ice --lat 2.09023 --lon -93.24110 --alt 56937 --heading -50.2
  --pitch -26.9` (no `--start`), showed the terminator at a different place
  near and far, worst at LOW, its circle wider at HIGH and ULTRA. The cause
  was the march reusing a ray's light (`cloudSunAndSky`) from where it
  entered the clouds up to `light_refresh_growth` times farther; it is now
  taken again across the terminator (`lightStale`). What stays open in this
  entry is the band where the cumulus shapes fade to their mean (point 2
  above), a look call.
- **The demo's HUD gives the sun's elevation over the home planet** wherever
  the camera is (`demo_world.py`'s `_sun_frame`/`sun_azimuth_elevation`:
  the tangent frame at the camera's latitude and longitude around the home
  planet, the sun's direction at the home planet). Over another body (the
  ice body) the numbers, and the I/U and J/L keys that turn the sun by them,
  are not that body's. Found while checking the terminator arcs
  (2026-12-21): read the light at a cloud sample instead.
- **Shaped far tops** (the user's review of the far-clouds prompt,
  2026-12-20; not made: the user kept today's far look). Past a footprint of
  0.6 of a genus's feature (`genusDensity`'s `detail` 0, beyond about a
  planet's radius at 2560 x 1440), the march draws each genus as a slab of
  uniform density from its base to its top, `-log2(1 - 0.92 cover) /
  (extinction * thickness)` with `cover = macroCover * macroThickness`, lit
  by its far table (`genusFarTable`). Seen from afar it has no relief: the
  height where the optical depth from above reaches 1 only moves with the
  coverage, over the macro cover's 14-40 km, and below a coverage of about
  0.69 the column is a veil (its whole optical depth under 1). The idea, to
  weigh on the look and the cost:
  - **a vertical profile**: extinction rising linearly over a ramp below a
    soft top, constant down to the base, the top raised by the coverage (and
    for a convective genus by `tops.top_fraction` of its depth, as
    `tops.genus_tops` bakes the empty-space skip's bound). The height of
    optical depth 1 is then in closed form, the gas giant trial's
    `layerTau1`: with `k = sigma cover / ramp`, `tau_ramp = sigma cover ramp
    / 2`, it is `top - sqrt(2 / k)` inside the ramp, `top - ramp - (1 -
    tau_ramp) / (sigma cover)` below it, and a veil (no surface; blended by
    its optical depth, the trial's `overlay`) when the whole column holds
    less than 1. Several genera stack from the bottom up the same way;
  - **the same profile in the march's far branch and in any surface** drawn
    from it (a height-field trace, or the decks of the solar-system tiers,
    `plan_solar_system.txt`), so a handoff between them does not jump;
  - **normals** from central differences of that height, the stencil at
    least a noise texel wide (trilinear interpolation's slope kinks show as
    a fine grid otherwise), and the far table or a few cheap taps toward the
    sun for the shadows, not a sun march;
  - **risks**: periodic relief reads as a pattern at once, and pits read as
    sand (the trial's lesson): irregular, patchy noise, rounded tops and
    creased lanes read as cloud. It changes the far look (decks and ground
    shadows, `planetCloudShadow`'s far mean, would have to follow), and the
    trace with bisection costs 8-25 field reads a pixel unless the far field
    stays the cheap macro cover.

- **The gas giant's clouds past 100 km** (measured 2026-12-20,
  [performance.md §48](docs/source/performance.md)): at the trial's start
  pose (55 km up, the horizon 2 770 km away) the full raymarch takes 81 ms of
  GPU at 2560 x 1440. Past 100 km, lighting once a ray saves 2 ms and an
  opaque blob 4 ms; drawing nothing there saves 32 ms. The cost is the
  stepping through the deck, not the light, so a gas giant needs fewer
  samples out there: the far-tops surface the trial had, or a coarser
  march.

- **A baked light volume for the gas giant** (proposed 2026-12-21; the next
  lever after the trial's half-resolution trace, performance.md §49). At half
  resolution the trial takes 22.7 ms, 11.7 of them its light march: each lit
  sample takes 5 taps toward the sun (0.9 to 14 km long, doubling: ~28 km of
  sun ray), each a full `cloud()`-like read. The game does not pay this: its
  `light_volume.py` bakes, for every voxel of the sky bands around the
  camera, the optical depth toward the sun (a warped chart, 256 x 256 texels
  a tile, 32 slices, 64 bake steps a voxel), a few slices a frame and only
  again when the sun turns, the camera moves 3 % of the reach or the clouds
  change; a march sample then takes its sun depth from one read, plus two
  short local steps near the camera. Nubis³ reports the same trade (voxel
  lighting, 10 to 2.2 ms with its distance field).
  - **For the trial**: keep the first two taps (~2.7 km: the local shading
    and the shadows of the 12 km octave) and read the rest of the sun ray
    from a volume. Its coarse texels far away fit, as those taps already read
    a coarser detail (`fp + ls`). Expected: about 60 % of the light, 5-8 ms of
    22.7; the ceiling is 11.7 (no light at all: 11.0 ms).
  - **Why it should pay**: a full bake is 256² x 32 voxels x 64 steps, ~134 M
    density reads, spread over ~30 frames (~4.5 M a frame), against ~0.9 M
    pixels x their lit samples x 5 taps for the taps today (tens of millions
    a frame).
  - **What is different from the game**:
    - **the reach**: the game's is 40-200 km (`REACH_MIN`/`REACH_MAX`), but
      at the start pose the deck lies 400 km off and the horizon 2 770 km.
      The chart must reach the horizon; with its radial warp a texel at
      400 km is ~16 km across;
    - **the clouds flow**: the trial's deck moves with time (`FLOW_T`), so
      the volume must be re-baked continuously, a slice batch a frame, and is
      always a few frames stale. That is stale light, not a stale image: no
      ghosting in motion (Red Dead Redemption 2 re-bakes its light volume
      with no temporal blending, review §5).
  - **Risks**: light seams where the local taps hand over to the volume
    (the game's fade question, performance.md §49); light lagging a fast
    time-lapse; the bake's cost if the trial's density stays as costly
    (tracers plus three noise reads) when it moves into the game.
  - **Not in the far-steps work** (performance.md §50):
    that work is the game's march, which has the volume already. The trial
    is on branch 96-gas-giants. This needs its own design (chart, reach,
    continuous re-bake), and the same reach question arises when gas giants
    move into the game.

- **The gas giant's two flow layers double its noise reads** (measured
  2026-12-21, the trial's start pose, `--scale 0.5`, 2560 x 1440). The noise
  is advected by the wind as a flow map: two layers half a cycle apart
  (`FLOW_T`), each displaced by the wind, crossfaded by a triangle weight to
  hide each layer's reset. Every view sample reads each octave twice. With
  one layer the frame is 19.5 ms against 22.7 (3.2 ms). The wind and tracer
  lookups themselves are cheap (re-read every half texel: -0.6 ms) and the
  palette costs nothing. Options:
  - **read the second layer only while its weight matters** (above ~0.1):
    the image unchanged within that threshold, ~0.6 ms on average (one layer
    is near-alone ~20 % of the cycle);
  - **no reset at all**: advect the noise by the zonal wind alone, an exact
    rotation about the pole by each latitude's angular speed, with one
    layer. Jets shear it without bound, though: streaks after a long
    time-lapse, so a reset (or a slow re-seed) is still needed somewhere,
    and the vortices' own motion is lost from the noise (the tracers keep
    it). A look decision;
  - **a single layer for the finest octave only** (12 km), which the eye
    reads as texture, not motion: part of the 3.2 ms, its flow less smooth.

- **Far cloud detail against shimmer** (the shapes lost in Phase 4.1 are back,
  partly): `STEP_FADE` (features finer than a share of the step fade to their
  means) was 0.4 everywhere and the steps are long (the budget lengthens them,
  and 1 % of the distance farther out), so the lumps and the 125 m octave
  faded almost everywhere: soft white lumps even at ULTRA (confirmed by
  rendering with the fade off). It is now `march.STEP_FADES`: 0 at full
  resolution, 0.1 at a half (HIGH, ULTRA), 0.25 at a quarter (LOW). At HIGH the
  20 km shimmer is p99 4.8 levels (9.1 before 4.1, 2.4 with the fade at 0.4);
  the far clouds are crisp again. LOW is softer by design (24 steps at a
  quarter). A better trade may exist: fade by the distance-driven part of the
  step only (done 2026-11-07: the step deepened in a cloud and cut at a
  segment's end drew contours on towers), or only beyond about 5 km, or a
  variance-driven fade in the resolve.

- **Low sun (about 4 degrees):** the stratus under the convective clouds is
  shaded by the ones sunward (`cloudSunDepthOther`) with hard-looking
  edges (`terrain_shots.py --pose at --at 24.48163 33.77925 5019 -49.1 8.3
  --sun 270 4 --genera`). Not investigated.

- **With genera the march keeps at most 3 distance bands per family**
  (`MAX_LAYERS` is shared by the two); HIGH asks for more. An octaves-per-band
  table in a small uniform would free layers.
- `noise.sun_depth_from_map`'s local part ignores the convective depth and
  the shelf (the cumulus-only test covers it); optional and never done: the
  billboards' `cloudFarDepth` from the maps.

- **Light volume: a chart sheared along the sun** (2026-11-21, from the
  shimmer hunt on branch 49). *What is there now.* A march sample's light
  from the volume (`cloudLightSunDepth`, cloud_field.glsl) is the difference
  of two depth-to-top reads: `near`, where the local sun steps end, and
  `far`, a window farther toward the sun. The far read is taken **straight
  above** the near one (`farAt = normalize(nearAt) * length(nearAt + dir *
  window)`): only its height is the window end's, not its place. That
  window's depth is a parallel ray's, a texel or two beside the true one, so
  a tower's face is a little flatter than the exact sun march
  (`--cloud-debug 64`) gives it: some of the billows' self-shadowing is
  lost.

  *Why it is not read on the ray.* On the ray, the two reads land at
  different places in the chart and blend different texels, whose own sun
  rays crossed the clouds above differently (an anvil's billows, a
  tower's top). Their interpolation errors cancel only when both reads sit
  at the same fraction of a texel; otherwise the difference carries them, as
  streaks along the sun on an anvil's underside and a tower's face
  (`terrain_shots.py --pose genera_cb --start 29.7159 29.8232`, crop of the
  anvil about x 1750-2230, y 480-780 at 2560x1440). Tested, none removed
  them: the volume at 128, 256 or 512 texels, a 5-texel binomial smoothing
  in the bake, a cubic B-spline read between texels, 32-bit floats. A read
  jitter (a texel and a slice either way, per pixel and visit) hid them but
  made the clouds shimmer at rest and in motion; it was removed with this
  change.

  *The exact fix.* Make every point of one sun ray fall on the same texel,
  so the near and far reads share their texel weights and differ only by
  their slice: the errors from the clouds above then cancel exactly, and
  the window's depth is the true ray's.
  1. **Chart (reader side).** `lightChartCoords(chart, p, t, s)`: the slice
     coordinate `s` stays `lightSliceAt(|p| - base)`. The tile coordinate `t`
     becomes the chart's coordinate of the ray's foot `q`: from `p`, go
     *away* from the sun (`q = p - lambda * sun`, `lambda >= 0`) down to the
     reference sphere `|q| = base` (the lowest band's base, `chart[0].w`;
     or the point's own band's base, step 4). That is a ray-sphere
     intersection (the nearer root), a few ALU per read.
  2. **Inverse (bake side).** `lightVoxelAt(chart, pixel, slice)`: `q` from
     `t` as today (the radial warp on the base sphere), then `p = q + lambda
     * sun` with `|p| = base + lightSliceHeight(slice)` (the quadratic's
     positive root). `light_volume.voxel_positions` on the CPU does the same,
     so `light_depth_union` and the GPU/CPU bake tests keep agreeing.
  3. **The chart's sun.** The shear must use the *bake's* sun, not the live
     `sunDir`: the volume is rebaked only past `utils.SUN_TOLERANCE`, and a
     reader shearing by the live sun would drift off its texels. `chart[3]`
     is full (thickness, slices, columns, bands), so add a fifth vec4
     (`cloudLightChart[5]`, the sun's direction) and pass it through every
     reader and the bake: cloud_field.glsl (`cloudLightAt`,
     `cloudLightSunDepth`, the sky read), god_rays.glsl (it reads `.r` at a
     point), `cloud_light_bake.frag`, and the chart's packing and binding in
     `light_volume.py` (`light_chart`, the `want` key) and `march.py`.
  4. **Low suns.** The shear's horizontal offset is `h / tan(elevation)`:
     for a 10 km convective band at 5 degrees, about 115 km, more than the
     reach, so the top slices would cover ground far from the camera. Cap
     it: shear relative to each band's own base (halves it or better), and
     below an elevation threshold (to be measured, about 10-15 degrees) fade
     the shear out to the current straight-above read. Below the horizon the
     sun's light is gone anyway.
  5. **What stays.** The smoothing's tent across slices now runs along the
     sun ray (neighbouring slices share `t`): consistent, keep it. So does
     the cubic B-spline across slices in `cloudLightAt` (the two reads still
     differ by their slice; linear, its kinks band an anvil's underside).
     The `g` channel (the depth straight up, read at the sample alone for
     the sky's reach) needs no change. Then `cloudLightSunDepth` reads `far` back on
     the ray (`p + dir * (reach + window)`).
  6. **Tests.** A round trip (`lightChartCoords(lightVoxelAt(...))` gives the
     texel back) on the CPU mirror, two points of one sun ray give the same
     `t`, the existing GPU/CPU bake comparisons
     (tests/test_cloud_light_volume.py), and the source test
     `test_the_light_volumes_window_is_read_straight_above_its_near_end`
     (tests/test_clouds_march.py) rewritten for the ray read.
  7. **Check.** The anvil and tower-face crops above, and the anvil seen
     from below where the slice bands showed (`--at 23.08764 29.27759 3139
     -62.9 22.3`, no `--start`), with no streaks or bands; the
     face's self-shadow against `--cloud-debug 64` (the exact march), closer
     than today's; a low sun (`--sun 270 4`, the stratus-under-towers pose
     in the item above); the burst capture (`B` in the demo) at rest on the
     stratus and in motion on the cumulonimbus, with no new shimmer. Cost:
     a ray-sphere intersection per read, nothing in the bake.

### Speed (Phase 4.2: measured, partly built)

On the RTX 3070 at 2560 x 1440, HIGH (march at half resolution, 64 steps),
the frame is GPU-bound (the CPU's `step()` is 3.7 ms). Pipelined, with no
clouds 2.7-4.0 ms; the march 6.2-9.2 ms, with genera 8.8-12.8 ms; the
budget is 6.25 ms (160 fps), so the clouds should take about half of what
they do. The cloud time:

- the march pass 75-80 % (the far range's layer is nearly all of it; the near
  layer adds about 0.7 ms of fixed cost even over mostly empty sky);
- the resolve 0.3-0.5 ms, the depth pre-passes 0.1-0.5 ms (and 0.4-0.5 ms of
  CPU: the terrain is drawn again per range), the composite 0.05-0.4, the
  cirrus 0.15-0.5, the ground shadows 0.3-1.5;
- inside the march pass (start pose, half resolution): fixed passes 1.26 ms,
  per-pixel set-up 0.7, lighting 0.57, billows 0.7, the steps the rest.
  **88-98 % of the steps are in empty air.** The weather read per sample
  with genera costs 0.3-0.8 ms. The atmosphere and the flat colour cost
  nothing measurable, and the clouds' Python is nothing.

Built in 4.2 (small): the billows share one density evaluation with the
column (`cloudColumnAt`: 0.1 ms), the resolve early-outs in clear sky (0.1-0.2 ms),
the march stops at 4 % transmittance and its steps grow in dense cloud
(0.1-1.2 ms inside clouds: `inside` 5.1 -> 4.7, `model_in_cloud` 5.5 -> 4.3 at
half resolution, same look). **Tried and dropped:**

- **Skipping clear air by a bound** (the first octave, the others at their
  greatest, the slope of the lattice): the bound holds in 0-7 % of the steps with
  margins under a step; slower than not skipping.
- **An occupancy map** (a column map around the camera, baked on the GPU, per
  column the heights where the field may hold cloud; steps outside it skipped by
  a ray-DDA): it cleared 38-81 % of the steps and cut the loop's iterations by
  26-30 %, but the time by only 5-8 % (0.1-0.4 ms). The cost is not the iterations:
  a GPU warp (32 pixels) runs as long as its busiest lane, so a clear pixel next
  to a cloudy one gains nothing, and cloudy steps (lighting, billows, four
  octaves) cost several empty ones. Not worth its bake, its chart and the risk of
  clipped wisps; the code is in the history of this session only.

So the remaining time is in the cloudy pixels' work and the passes, not in the
empty air. Ideas below are re-ranked by that: (the first of them is the one the
measurements no longer support.)

Ideas, by expected gain (status after 4.2 and 4.3):

1. ~~Skip empty air~~ (tried, 0.1-0.4 ms). Work per *cloudy* step and per
   warp is what is left: billows only at the edge, a cheaper sun depth, and
   tracing at a lower resolution where the view is all sky (a coarse pre-pass
   to find the pixels that see cloud). Not tried.
2. ~~Fewer fixed passes~~: measured small (`--passes` at HIGH: depth 0.08,
   resolve 0.3, composite 0.14 ms), so a half-resolution depth pass or the
   composite folded into the resolve would save about 0.1 ms each. The near
   layer already stops when the slab is out of range. A compute-shader
   resolve: not tried (only if the resolve grows). **Since then** (performance.md §24): one
   march over both ranges, and the depth passes at half resolution, which
   saves 0.45-0.55 ms in a game's scene (Mission 3) though cloud_bench saw
   0.08.
3. **Cheaper set-up per pixel** (0.2-0.4 ms, measured in 4.0): the slabs'
   constants as uniforms, not repeated `getField` unpacks. Not done.
4. ~~Billows~~ done (shared column, 0.1 ms).
5. ~~Lighting reuse~~ tried: every other cloudy step reuses the last's
   radiance, 0.1 ms or less (start 3.78 -> 3.78, inside 4.91 -> 4.78):
   dropped.
6. **Resolution policy (open decision):** a quarter meets the targets
   (plain 2.1-2.3 ms, genera 2.5-3.1 ms at 64 steps, 1440p) and a half does
   not (3.8-4.9, genera 6.8-8.1 ms), at HIGH's price: error against the
   reference about 3x, moving flicker 2-3x, edges softer. MID went to a
   quarter in 4.3; HIGH and ULTRA are at a half. Not tried: a quarter in
   the far range and a half in the near; a denoise (an edge-aware blend in
   the resolve, MARCH_PLAN 4.1.5, and a variance-aware history, 4.1.4:
   neither was built, the smoothing and the Gaussian statistics replaced
   them) to make a quarter look like a half; and a HIGH that is a quarter
   only when the frame is over budget. A game at 160 fps needs one of them.
7. **Ground shadows** (0.3-1.5 ms): re-bake the maps less often
   (`CloudShadowMaps.RECENTRE`, the sun's steps), drop the far map's blend.
   A weather read every 100 m with genera saves 0.3-0.5 ms (check for
   bands). Neither done.

8. **The near range's step budget** (performance.md §35, 2026-11-09): from
   inside the slab the first 2 km cost twice the 28 beyond (64 steps each;
   the near range needs 100-170). Halved: -1.1 to -1.25 ms at the tower,
   veil and in_clouds poses, stills within two shots' noise, but in motion
   error 2.36 -> 2.41, grain 1.23 -> 1.27, specks 3.79 -> 3.95 %: a trade
   left to the user (48 not measured). Exact trims of the loop's body bought
   nothing (billows and fine octaves skipped in whole cores, one light-volume
   read instead of two): the time follows the iterations.

Billboards stay faster over a distant sky (genera `cb_far` 1.35 against
3.7 ms at half resolution). `CloudSettings.renderer` now defaults to
`"march"` at every preset (4.3); billboards are selectable.

The jitter that remains: slightly visible at LOW and MID (a quarter), the
genera at LOW most (p99 6-8 levels still); the user judged it acceptable.

**Far march without history (performance.md §50): what is left.** The far step gain saved 5-14 % of the march at HIGH's
far poses; a clear-air skip past `nearReach` saved nothing. Both start at
`nearReach` (157 km cumulus, 784 km stratus at HIGH), past the grazing
views' rays. What remains, and why it was not in the plan:
- **The light, 15-40 % of the march**: measured part by part (performance.md
  §52): the light volume's reads are 0.7 of its 0.8 ms at HIGH's grazing
  poses, the arithmetic 0.1. Done: the phase once per ray and genus, the
  sky's depth from the sun's read, the far table alone past half the
  shapes' fade (0.08-0.15 ms at the grazing poses, 0.46 at ULTRA's limb).
  Tried and dropped: reusing a sun depth over half a light volume texel (no
  gain, a visible change). Left: fewer reads near, i.e. a coarser light
  volume far away or a second, far one; the next plan if wanted.
- **Far steps from an earlier distance** (`far_step_start`, measured §52):
  0.5-0.27 of `nearReach` is 21-31 % cheaper at HIGH's grazing poses, but
  the near deck's bright tops go greyer and softer (6-20 % of the pixels at
  30 km up), so the presets keep 1. A start that follows the deck's
  thickness (the tops' lit skin), or shorter steps where a ray enters
  cloud, might keep the saving without that.
- **Lower trace resolution, or a longer block in motion**: both lean on
  history or blur (the review, §5-6).
- **A far-cloud panorama impostor** (Harris): history at a coarse scale, a
  seam risk.
- **Air from tables**: the game's air already is; the gas giant's per-step
  air is 1 ms of 81.
- **The gas giant trial's larger levers**: its baked light volume and its
  two flow layers (entries above).
- **Static far jitter** (Nubis³): a steadiness change, not a cost change.

### The frame at 1440p (performance.md §32-35, 2026-11-09)

- **The terrain's own geometry** in the view (0.4-0.9 ms at `ground`): its
  LOD splits by distance alone, so flat ground and the seabed get as many
  triangles as mountains; a split by each chunk's roughness (its height
  range against its parent's interpolation) would keep them coarse. Python
  selector and `lod.c` both. `split_factor` 1.25 took 0.9 ms, by detail.
- **The terrain's textures** (1.1 ms over land at `ground`,
  `layeredMaterial`: 6-11 filtered reads where biomes meet): the normal map
  past 600 m (faded out), the two strongest biomes only, anisotropy 4 at
  HIGH, the textures' fade (`detail_far`) sooner. None measured.
- **A step in the clouds' shadow along chunk borders near the coast**
  (terrain debug view 6, the veil pose `31.60402 28.72949 2438 -24.5 6.3`):
  darker inside a staircase of chunks, with the ground shadow pass or
  without. Not looked into.
- **The sea's reflection still shades the clouds' shadow per pixel** (no
  ground shadow pass from the mirrored camera): ~0.1 ms.
- **The CPU** (3.5-4.5 ms a frame) is the floor once the GPU nears 4.5 ms;
  a threaded `Cull/Draw` pipeline took it to 1.9 ms offscreen, unchecked for
  correctness (per-frame inputs written in place from Python).

### Far planets' cloud tiers (plan 2026-12-21-far-planet-cloud-tiers)

Only the near cloudy body runs the march, its light volume and its cloud
shadow maps; the others draw their decks (clouds.md, "Far planets: the deck
tier"; performance.md §55). Left over:

- **The seam's look gap** (the user's decision, 2026-12-22: accepted as is).
  Across the footprint fade (0.6-1.0, the handover since task 6), at
  footprint 0.55 / 0.8 / 1.05 the
  march and the decks differ by 14.6 / 7.86 / 5.0 % of the pixels (more
  than 4 levels, 1600 x 900, HIGH, the home planet): the decks are
  sharper-edged, bluer at the limb, pinker and duller at the terminator.
  Ideas: match the decks' edge softness, limb colour and terminator tint to
  the march's far branch.
- **The decks seen from below during a teleport's warm-up** (the user's
  decision, 2026-12-22: accepted for teleports). For about 30 frames after
  a teleport to a far body's ground, its decks draw before the march is
  ready: from below they read as broken cloud with big blue holes where the
  march shows overcast (the decks drawn lowest genus first), and the
  terrain shades the clouds' shadow per pixel meanwhile (+2.9 ms a frame at
  HIGH). Idea: the far table's mean as the ground-shadow fallback while the
  ground pass is off.
- **The lightning cut before the fade ends.** `PlanetClouds._quiet_lightning`
  gates on the tier, not on the fade: a body set far by a teleport or by
  `force_cloud_tier` loses its flashes and bolts at once, a few frames
  before its march has faded out (a flight releases a body with its decks
  already alone: unseen there). Gate on `deck_fade` reaching 1.
- **The near planet's clouds in a secondary camera** (the sea's
  reflection, any other view): the decks only today, even for the near
  body.
- **Gas giants joining the tiers.** They are still a trial (fully
  volumetric); once they are a body type, their clouds should go far the
  same way.
- **The terrain's mountain shadow map for far bodies.** Every body with
  terrain (the moon too) keeps its cube map (half-float, 6 faces) wherever
  the camera is: LOW 256 px, 1.5 MB; MID 512 px, 6 MB; HIGH 1024 px, 24 MB;
  ULTRA 2048 px, 96 MB a body (four bodies at HIGH: 96 MB, at ULTRA 384
  MB). A far body could free it, or keep a smaller one.
- **An impostor for far decks** if the decks' own cost shows. Today
  hiding a far body's clouds (`frame_profile` `clouds:<body>`, 2560 x 1440)
  saves 0.0-0.1 ms, 0.25-0.4 ms for the ice body filling the view from
  3,000 km (`ice_orbit`, LOW to HIGH).
- **Python's collector at a handover.** The warm-up's allocations trip a
  generation-1 collection a few frames after a body comes near (4.1-6.7 ms
  on the `handover` flight; once it fell on the warm-up's build frame:
  12.8 ms against a p95 of 5 ms at HIGH). The flight's other collection,
  with no handover, costs 8-9 ms. A frame-wide policy (`gc.freeze()` after
  loading, higher thresholds, collecting in quiet frames) would cover both.

### Docs and wiring

- No test runs the march's GLSL: the shaders are checked as text (the constants
  they share with Python, `marchDensity`'s single field read, the resolve's
  clear-sky early-out) and through the NumPy mirror (`march.march_ray`: the
  opaque stop and the deepening steps against the fine integral). A small
  offscreen harness that renders a march pass on a fixed weather and reads it
  back (clear sky -> alpha 0, a dense cloud -> alpha 1, the billows' column
  equal to `cloudDensityAt`) would close it.
