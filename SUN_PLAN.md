# A real sun: a sphere you can fly to (issue #61)

## Context

Issue #61 ("Better sun") asks for more than a flat-colour disc: texture, bloom, and a
sun that does not "break the whole lighting system". We agreed that the sun stays a
*directional* light for every shader, but becomes a real sphere (position, radius)
whose direction, angular size and brightness are **derived** per body, per camera, or
per pixel. The game must allow flying down to a few sun radii, with planets, moons,
asteroid fields and ships that close.

What the code does today (after the shadows work, #47 and later):

- The sun is one world-wide direction + colour + angular radius, fixed at build
  (`SunLook`, `world.py:142-155`; `SUN_ANGULAR_RADIUS` = 0.55°, `shadows/__init__.py:78`).
  `World.set_sun` (`world.py:1140`) fans the direction out to the shadows, the sky
  (one `uSunDir` PTA shared with `sky_view.py` and `aerial.py`), each `Terrain`,
  `PlanetClouds`/`CloudMarch`, `ShadowMap`, `ModelLighting`, `AsteroidField`.
- Four unrelated brightness knobs: terrain/model `SunLook.color` 2.6, air
  `AtmosphereParams.sun_intensity` 22, clouds `CloudLook.sun_brightness` 2.8, disc
  `SkyLook.sun_radiance` 4000.
- No HDR. Every shader tonemaps itself (`atmosphere/shaders/display.glsl`
  `aces_tonemap`) into 8-bit buffers. Five copies of `exposure` (sky, body, clouds,
  field, sea CPU twin), all 0.9, none live.
- The disc is drawn by `sky.frag` (smoothstep on `uSunCos`, low-sun glare hack) on a
  sky sphere at the far plane, behind everything.
- Shadows: one sun-visibility product (`shadows/shaders/shadows.glsl`). Sun size
  enters eclipses (`discCoverage`, flat-angle approximation), `ownShadow`, terrain
  penumbra smoothsteps. Casters: ortho map, plain 3x3 PCF, no sun-size softness.
- Bodies do not move. `Shadows.set_position` / `Atmospheres.set_position` exist,
  unused.

## Decisions (agreed)

| Topic | Decision |
|---|---|
| HDR | Not in this plan. Shared live exposure instead; analytic glare in the sun shader. HDR goes to the backlog (see "What HDR would give" below). |
| Brightness | Every *irradiance* knob keeps its tuned value at a reference distance and is multiplied at runtime by `gain(d) = (d_ref/d)² · artist(d)`. Physical unification goes to the backlog. |
| Size | `SunLook.radius` in metres. Angular radius = asin(R/d) everywhere. Shipped worlds pick R so the home planet still sees 0.55°. |
| Near sun | Planets/moons, asteroid fields and ships can all be at a few R☉. |
| Compatibility | A `SunLook` with no position is today's sun at infinity, and gives identical images. |
| Shipped worlds | They get a positioned sun (decided 2026-11-30): R = R☉ (6.957e8 m), at d = R/sin(0.55°) ≈ 7.25e10 m from the first body along today's direction, so the home planet sees today's disc. `deep_space.yaml` (no body) anchors at the origin and gives `reference_distance`. Part A writes them; until part B each world uses the direction and angular radius at its anchor, so images are unchanged. |

### What HDR would give (and why this plan can do without it)

Today each shader turns its linear light into display values itself (exposure ×
`aces_tonemap`, gamma) and writes 8 bits per channel. Anything brighter than white is
lost at that moment. HDR means: shaders write **linear light** (sun disc ~4000, ground
~1, night sky ~0.001) into a float16 buffer, and **one** pass at the end applies
exposure and the tonemap for the whole image. That gives:

1. **Real bloom.** The bright pixels still exist after the scene is drawn, so a blur of
   what is over a threshold makes light bleed over everything: around the sun *over*
   a mountain ridge, a ship hull or a cloud edge, emissive ship parts, sun glints on
   the sea. Without HDR, the glare can only be painted analytically by the sun's own
   shader where the sky shows, and it stops at foreground edges.
2. **Eye adaptation to what is on screen.** One pass can measure the image's average
   luminance (a mip chain or a histogram) and set exposure from it: entering a
   planet's shadow, a total eclipse, looking from a dark cave to the day outside, a
   night side, or staring at a near sun. Without HDR, exposure can only follow values
   computed on the CPU (here: the sun's distance gain), not the actual image.
3. **One exposure, one tonemap.** Today five copies of exposure exist, and every part
   must apply the same curve or the image breaks (the sea un-tonemaps its 8-bit
   reflection; stars add after the tonemap). With HDR the parts just add light, and
   the look is changed in one place.
4. **Correct blending of bright layers.** Clouds, haze and air over a bright sun are
   blended in linear light, not in tonemapped values, so highlights through
   translucent layers keep their brightness and colour.

Cost: a float16 scene buffer (twice the memory and bandwidth of 8-bit), one more full
screen pass (+ bloom mips, ~0.3-0.6 ms at 1440p), and touching every shader family's
output. It is not needed to fly to the sun: the auto-exposure below covers the 10,000×
brightness range because the CPU knows the sun's distance.

Key physics points the design relies on:

- Direction error of one direction over size L is L/d. That is under the sun's own
  angular radius by L/R☉. So: one direction per body for LUTs and bakes, per pixel
  where it is cheap (asteroids, models, shadows).
- The disc's **radiance** does not change with distance; only its solid angle does.
  So `sun_radiance` is never scaled by `gain`; terrain colour, `sun_intensity`,
  `sun_brightness`, model/asteroid/sea/Panda light colours are.
- A uniform sphere fully above a surface's horizon lights it exactly like a point at
  its centre. Partly below, a closed-form sphere-light term replaces max(N·L, 0).

## Design

### Sun geometry (CPU, `src/world_builder/sun.py`, new)

`SunGeometry` built from `SunLook`:
- `position` (world frame, float64) or `direction` only (infinite sun).
- `radius_m`; `reference_distance_m` (default: distance from the sun to the first
  body; required with a position and no bodies); `gain_points`: list of
  (distance in R☉, factor), interpolated in log-log, clamped at both ends,
  empty → 1.
- Vectorised: `direction_at(points)`, `angular_radius_at(points)`, `gain_at(points)`,
  `colour_at(points)` = `SunLook.color · gain`. Infinite sun: constant direction,
  `angular_radius` from `SunLook.angular_radius`, gain 1.
- `gain_lut()` → a 1D float texture (64 texels over log distance) for shaders that
  evaluate per pixel.

### GLSL (`src/world_builder/shaders/sun.glsl`, new, included by `shadows.glsl`)

- `uniform vec4 uSun` = (sun centre − camera, metres, 1) or (direction, 0);
  `uniform float uSunRadius` (metres, or sin α for an infinite sun);
  `uniform sampler1D uSunGain`.
- `SunAt sunAt(vec3 rel)` → `L`, `sinRadius`, `gain`. Bound once through
  `Shadows.bind_defaults/bind` (every shader that sees air already includes
  `shadows.glsl`), PTAs rewritten in place each frame.
- Float32 is enough: 1.5e11 m positions give ~1e-7 rad direction error.

### Who gets which sun

| Consumer | Direction | Angular radius | Gain |
|---|---|---|---|
| Body: terrain, its air tables input, clouds, light volume, cloud/terrain shadow maps | from the body centre (static bodies → no rebakes) | per pixel via `sunAt` | from the body centre |
| Sky, sky-view, aerial, sun impostor, exposure | at the camera, every frame | at the camera | at the camera |
| Asteroids (rocks + haze), models | per pixel `sunAt` | per pixel | per pixel (LUT) |
| Panda fixed-function lights, `TrackedLights` | at each tracked node | — | at each node |
| Shadows: eclipse, ownShadow, terrain/ring smoothsteps | caller's L | per pixel | — |

`World.set_sun(direction)` keeps its meaning for scripts: a positioned sun is moved
along `direction` from an anchor body (the nearest to the camera, or `about=`),
keeping its distance. New `World.set_sun_position(position)`.

### Exposure (no HDR)

- Each part gets `set_exposure(value)`, writing its existing exposure uniform in place
  (`Sky` `uExposure`, `Terrain`, `ModelLighting`, `CloudMarch` `exposure`,
  `AsteroidField` `uExposure`, `Sea` + its CPU twin `ocean.py` `DEFAULT_EXPOSURE` path).
  The per-part look values stay as artistic biases.
- `World` owns one auto-exposure: `exposure = base · gain(d_cam)^(−k)`, smoothed over
  `adaptation_s`, clamped to [min, max]. With k = 1 the distance gain is fully
  compensated, with k < 1 "it gets brighter near the sun" stays. Today's look is
  unchanged at d_ref. Scene-luminance eye adaptation needs HDR (backlog).
- New `ExposureLook` (world file `exposure:`): `compensation` k (default 0.8),
  `adaptation_s`, `min`, `max`.

### The sun impostor (`src/world_builder/sky/sun.py`, `sky/shaders/sun.vert|sun.frag|sun_surface.glsl`)

- Its own node: a camera-facing quad covering the cone of the disc + corona + glare,
  drawn right after the sky bin, depth-tested, writing `gl_FragDepth` at the hit
  distance (reversed infinite depth). So a planet behind a near sun is hidden, and a
  near one hides the sun. The disc and the low-sun hack move out of `sky.frag`.
- Ray–sphere in R☉ units: the CPU passes (camera − sun)/R in float64-computed
  float32; the closest-approach form h² = |oc|² − (oc·d)². Gives the disc mask with
  analytic anti-aliasing by pixel footprint (`World._pixel_angle()`), μ for limb
  darkening, the surface point on the unit sphere (turned by the sun's rotation).
- Air in front: transmittance from `skyViewAlong` / `atmosphereAlong`, as the disc
  today; the low-sun rim reddening and glare kept.
- Layers, each with its own artist value and a fade-in when its feature exceeds a
  pixel:
  1. Limb darkening, per channel (redder limb): I = 1 − u(1 − μ) − v(1 − μ)².
  2. Supergranulation (~30 Mm) and granulation (~1 Mm): animated 3D cellular noise on
     the sphere, time-evolved by crossfading two seeds.
  3. Spots (umbra/penumbra, latitude bands) and faculae (bright near the limb).
  4. Chromosphere: a thin emissive rim just outside the limb.
  5. Prominences: a short ray-march (8–16 steps, quality knob) through a 1.0–1.3 R
     shell, only for rays that cross it.
  6. Corona: line-of-sight integral of n(r) ∝ r^−k with streamer noise, 8–16 steps,
     valid from far away and from inside it. Physical brightness ~1e-6 of the disc
     (shows in eclipses); an artist gain is given.
  7. Analytic glare/bloom, ∝ the disc's solid angle, also in space (no air). It
     cannot bleed over foreground edges (a real bloom needs HDR: backlog).
- Included in the sea reflection camera's mask, so the reflected sun stays.
- `SunSurfaceLook` (world file `sun.surface:`): limb coefficients, granule scale,
  spot cover, rotation period, corona/prominence/glare gains.
- `SunSettings` quality section (`quality.py` pattern, added to `settings.py`
  `SECTIONS`): detail level (layers on/off, noise octaves), prominence and corona
  steps. All LIVE.

### Receivers under a big sun

- `sun_light.glsl` (new): `sphereLightCosine(NdotL, sinRadius)` (closed-form horizon
  cut, Snyder / Frostbite), equal to max(N·L, 0) when the disc is wholly above the
  horizon; `representativePointL(R, L, sinRadius)` (Karis 2013) plus roughness
  widening for the specular.
  - Used in `terrain/shaders/pbr_light.glsl` (models PBR tiers), `object_light.glsl`
    (SIMPLE), `terrain_frag.glsl`, `asteroid.frag`, `haze.glsl`. Trees keep their
    wrap Lambert.
- Planet's own shadow for bodies with air: `atmoSunlight` (`atmosphere.glsl:545`) gets
  the share of the disc above the geometric horizon (`ownShadow`'s straight-limb
  formula, which already handles a half-sky disc).
- Eclipses: `discCoverage` replaced by the exact overlap of two spherical caps (CPU
  twin `disc_coverage` too). Must equal today's values to 1e-4 at 0.55°.
  `Shadows._cull` uses the true cone from the sun's position (umbra apex), not
  parallel rays.
- Casters (`shadows/casters.py`, `casterShadow`): PCSS-lite. A blocker search, then a
  penumbra (d_receiver − d_blocker)·tan α converted to texels and clamped, plus a fade
  beyond the umbra length. `ShadowSettings` gets a knob for the blocker and filter
  sample counts. The ortho lens stays valid: a caster map spans hundreds of metres,
  far under d.
- Accepted approximations, written into docs and the backlog: the terrain shadow bake
  stores only the centre ray's occluder (penumbra is a ±α smoothstep); cloud and ring
  shadows use one ray.

## Where this plan lives

This file (`SUN_PLAN.md`, repo root), as `SHADOWS_PLAN.md` was for the shadows
work. Each part can be run from another terminal with "do part X of SUN_PLAN.md".

## Parts (each a sub-issue for a fresh session, in this order)

Status:
- **A done** (2026-11-30). `SunLook` gives `direction` + `angular_radius` (at
  infinity) or `position` + `radius` (the other pair null; checked in
  `__post_init__`). `SunGeometry(look, anchor)`; `gain_lut()` holds the
  *artist curve only* (`GainLut.values`, `log_lo`, `log_hi` in log sun radii,
  texel i at u = i/(size-1)): the shader multiplies by (d_ref/d)² itself, so
  the clamped ends stay exact. Bridge for part B to replace: `World.__init__`
  builds `self.sun_geometry` and takes direction, colour and angular radius at
  its anchor (first body, else the origin); `World.set_sun` still only turns
  the direction (the geometry is not moved yet). *(Replaced in part B.)*
- **B done** (2026-11-30). The GLSL uniform is `uSunCentre` (not `uSun`: test
  harnesses and the shadow bakes already use `uSun`). `sun.glsl` is included
  by `shadows.glsl`; test harnesses that paste `shadows.glsl` as text paste
  `sun.glsl` in place of its include (`SUN_INCLUDE`/`SUN_GLSL` in the
  tests). Per body: `Body.sun_direction`, `Body.sun_gain` (terrain, air via
  `Atmospheres.set_sun_gain`, clouds' `sunColor`, shadow maps, model
  lighting's direction). Per pixel: models and asteroid rocks take `sunAt`'s
  direction and gain only for a positioned sun (`uSunCentre.w != 0`); at
  infinity they keep their own `uSunDir` (bit-exact). The asteroid haze and
  big rocks take the field centre's (`AsteroidField.set_sun(..., gain=)`,
  `uFieldSunGain`). The terrain-bake penumbra smoothsteps use the camera's
  `uSunAngularRadius`. `World` keeps `_sun` for the infinite sun (tests
  drive it); `_sun_toward`, `_sun_gain`, `_body_sun` pick. Parity: the
  infinite-sun copy of three_planets matches the baseline on every
  deterministic pose (the rest move run to run: clouds, sea, temporal
  passes, so `compare_shots` cannot prove the others).
- **C done.** `ExposureLook` fields are `compensation`, `adaptation_s`,
  `minimum`, `maximum` (bounds of the *factor*; every part keeps its look's
  exposure as a bias). A factor within 0.1 % of 1 is 1, and the parts are
  only given a new one when it moved by 0.1 % (`EXPOSURE_STEP`): no render
  state churn flying round the home planet.
- **D done.** `world_builder.sky.sun`: `SunImpostor` (a cap mesh of the disc
  and 8 pixels, child of the sky node: it inherits the sky's inputs; bin
  order sky 0, sun 1, stars 2; the glare is drawn by `sky.frag` on its own
  pixels with the same `sunLightAlong`, the impostor sets `uSunDisc`,
  `uSunGlare`, `uSunPixelAngle` on the sky node), `SunSettings` (`glare`, a
  kept choice, `LEVELLED = False` until E adds detail levels), `SunSurfaceLook` (`limb_u`, `limb_v`, `glare`; `SunLook.surface`),
  twins `disc_along`, `limb_darkening`. The sky's colour is shared as
  `sky_along.glsl` (`skyAlong`) and `skyDisplay` in `sky_common.glsl`.
  The cap draws the sky again with the sun and writes the far plane's depth
  outside the disc. `sun_surface.glsl` is where E adds the surface layers.
- **E done.** `sunSurface` (granulation crossfaded between seeds
  `floor(t / lifetime)` and the next, a finer octave at detail 3, the
  network at 2+, spots and faculae; each faded to its mean under ~2 pixels
  by `sunFadeIn`), pcg3d hash (24-bit numbers: exact twins), the twins in
  `world_builder.sky.sun_surface`; the sun's frame `sky.sun.sun_frame`
  (uploaded transposed: GLSL `M * v` is Panda's `v * M`). Shimmer checked on
  the twin (`test_the_surface_does_not_shimmer_in_motion`), not with
  `motion_shots.py` (made for the clouds). The disc's display: its kept
  hue (white) darkened by its relief (`limb * surface`), faded in from 16 to
  96 pixels of radius (`SUN_RELIEF_FROM_PIXELS`): without it a bright disc
  shows no surface (the tonemap saturates it). Cells: 2 x 2 x 2 search,
  feature points in the cells' middle half; a granule pattern held 80 % of
  its life (`GRANULE_HOLD`).
- **F done.** `sunChromosphere` (stable form of the shell's integral: `asin`
  near 1 is not float32), `sunProminences` (h in [1, 1.3] only: none on
  the disc), `sunCorona` (theta substitution, s = h tan theta: the integrand
  cos^(k-2) is smooth, so 8 to 16 steps are exact without streamers). The sky
  draws them on its pixels (`sunAboveAlong`, inputs on the sky's node), the
  impostor over its cap (disc + 8 px): the sky is not drawn twice.
  Cost at 2560 x 1440 (`frame_profile.py`, near world at 3 R): the
  impostor 0.16-0.38 ms; the corona and prominences in the sky ~0.8-0.9 ms
  with all the view inside the corona's reach; today's sun 0.02-0.04 ms.
- **G done.** `sun_light.glsl` (included by `pbr_light.glsl`,
  `object_light.glsl`; the camera's `uSunAngularRadius`): `sphereLightCosine`
  returns `max(N.L, 0)` itself while the disc is up (bit-exact there),
  `sunRepresentativeL` (Karis: offset by sin, not tan: the sphere a unit
  away), `sunWidenedA` (a + sin / 2; energy (a / a')^2). The lit-at-all
  gates (model_main, terrain_light's cloud march) open at -sin. Eclipse:
  `capCoverage` when both radii pass 0.05 rad (a small disc sees a straight
  edge: the flat form is right and float32-safe); the closed forms with acos
  were float32 noise on the GPU, so: two sectors (half-angle tangents) less
  twice L'Huilier's excess. `_cull`: true penumbra cone. Not done: the
  haze's Lambert-sphere phase (`haze.glsl`) keeps a point sun (see the
  questions).
- **H done.** PCSS-lite in `casterShadow` (`uCasterDepth`: the map through
  a non-comparing sampler; `uCasterSoft`: span tan a / side, the widest
  share 0.25, n). The penumbra's depth uses s.z unclamped (receivers past
  the casters' far side). The first clamp (24 texels, lightened as kept^2)
  was wrong: clamping is sampling, the filter's average already fades a
  shadow past its umbra; now only past a quarter of the map. Penumbra vs the
  exact disc coverage: mean error < 0.06 (`test_casters.py`).
- **J done** (before I: I's world needs it). `SunBody` and
  `World.sun_body`; mass or density, at most one (neither: solid, an
  altitude, no pull). Collision: a `CollisionPlane` tangent under the
  camera, stashed beyond `max_distance` (the bodies' 10 km). `nearest(...,
  sun=False)` for the planet-only uses (`set_sun`'s anchor).
- **I done.** `worlds/near_sun.yaml`: kerbin and the moon 3 R from the Sun,
  `reference_distance: null` (gain 1 at the planet: its light as on the
  other worlds; the exposure takes the rest), the Sun's mass, the
  `asteroid_cube` field beside them as its "belt" (see the questions; no
  ship: world files have none). The sun poses come off the line to the
  home planet by 20 degrees (`tools.sun_view_pose`): on it, 3 R is the
  planet's centre in near_sun.yaml and 10 R puts it in the way.
- **K done** (2026-12-01). Replaces A's `SunLook` and J's `SunBody`: see
  "Part K" below. `World._landed` (the bodies with terrain) is what the
  per-terrain paths iterate; `Body.shadow` is a body's index in `Shadows`
  (None without terrain). A world without a star gets a black stand-in
  `SunGeometry` 1 AU above the home body (`DARK_STAR_DISTANCE`), so every
  part still has a sun; `set_sun` moves it too. `Shadows` keeps its
  direction-only mode (`set_sun_geometry(None)`) for parts used alone.

| Part | Content | Invariant to check |
|---|---|---|
| A | `sun.py` geometry + `SunLook` (position, radius, reference distance, gain points) + world file parse/write (`world_file.py`, `docs/source/world_file.md`) + numpy tests | infinite sun unchanged; `test_world_file.py` round trip |
| B | `sun.glsl` + per-body / per-camera / per-node wiring in `World` (`set_sun`, `update`, `_light_stages`, `lights_at`), live setters for `sun_intensity` (`atmosphere/__init__.py:318`), `sun_brightness`, terrain/model/asteroid/sea colours, Shadows per-pixel radius | shipped worlds pixel-identical (`compare_shots.py`) |
| C | Shared exposure: `set_exposure` on every part, `ExposureLook`, auto-exposure in `World.update` | identical images at d_ref |
| D | Sun impostor + limb darkening + glare; disc removed from `sky.frag`; reflection mask; `SunSettings` | sunset, noon, space poses close to before (limb only) |
| E | Surface: (super)granulation, spots, faculae, rotation, pixel-footprint fades | no shimmer in motion (`motion_shots.py`-style run) |
| F | Chromosphere, prominences, corona (LOS integral) | corona visible in the eclipse pose |
| G | `sun_light.glsl` sphere-light terms in models, terrain, asteroids; `atmoSunlight` disc share; spherical-cap eclipse; true-cone `_cull` | identical at 0.55° to 1e-4 (twins) |
| H | Caster PCSS-lite + umbra fade + `ShadowSettings` knobs | far-sun ship shadow unchanged |
| I | `worlds/near_sun.yaml` (sun + an inner planet at ~3 R☉, a belt, a ship), `terrain_shots.py` poses (`sun_far`, `sun_10r`, `sun_3r`, `sun_1_2r`, `eclipse_corona`), a near-sun flight in `flight_bench.py`, docs (`docs/source/sun.md` new; `world.md`, `object_lighting.md`, `shadows.md` incl. its stale status table), CHANGELOG | — |
| J | The sun as a body (decided 2026-11-30): `SunLook.mass` or `density` (exactly one with a position, as a body's; none at infinity), world file keys; `World.gravity_field` pulls toward it; `nearest`, `altitude_at` (distance less its radius), `up_at` count it; a collision sphere at its radius (`enable_collision`, `COLLISION_MASK`); `far_distance` reaches it. Kept out of what lights and shades: not a light group in `lights_at` (`_nearest_indices` over the planets only), not an eclipse caster on itself, no terrain, air or shadow map. `near_sun.yaml` (part I) gets its mass; a flight into it in `flight_bench.py`; docs `world.md`, `sun.md`, `world_file.md` | a game's `gravity_field`, `nearest`, `altitude_at` unchanged at infinity and without a mass; a ship stops at the sun's surface |

Conventions (as the shadows plan):
- Leave everything uncommitted; the user commits and branches.
- A CPU twin for every new GLSL function, plus one GPU read-back test each, with the
  `_evaluate` helper (`tests/test_atmosphere_tables.py:207`) or
  `tests/test_objects.py` `_pbr_twin` pattern.
- Inputs bound once and rewritten in place (PTA). `bind_defaults` before `bind`, so
  every shader links without the feature.
- Visual confirmation with `scripts/terrain_shots.py` PNGs, inspected, then confirmed
  by the user. `scripts/compare_shots.py BEFORE AFTER --diff` proves the unrelated
  views did not change.
- Cost: GPU and frame ms before and after on the existing poses,
  `scripts/frame_profile.py` and `scripts/flight_bench.py`. Expected: sun impostor
  under 0.1 ms far away; under 0.5 ms with corona and prominences filling the screen.

## Backlog entries to add (`BACKLOG.md`, new "Sun (#61)" section)

- **HDR pipeline.** What: a float16 scene buffer, one tonemap + exposure pass before
  FXAA/FSR in `post/chain.py`, shaders writing linear light. Why (copy the "What HDR
  would give" section above into the entry): real bloom over foreground edges, eye
  adaptation to scene luminance (night, eclipses, caves), one exposure and tonemap
  for all parts, linear blending of bright layers, emissive models. Affects: `depth.py:222` scene buffer, `aces_tonemap` in about 6
  shader families (terrain, models, clouds, asteroids, sky, stars), the sea's
  `displayInverse` reflection decode, the stars' after-tonemap add, cloud march
  buffers, every per-part exposure, the numpy twins (`ocean.py` `aces_tonemap`).
- **One physical sun brightness.** Derive terrain colour, `sun_intensity`,
  `sun_brightness` and `sun_radiance` from one surface radiance: E = L☉·π·(R/d)².
  Re-tunes every look.
- Limb-darkened eclipse coverage; terrain-bake penumbra with several occluders; cloud
  and ring shadows softened by sun size.
- ~~The sun as a gravity source (`gravity.py`) and as a solid (collision).~~ Now part J.
- Sun glint on the sea (`sea.glsl` has no sun direction today).

## Verification

- `pytest` whole suite, serially and in one process (the suite must still pass that
  way); new tests: `tests/test_sun.py` (geometry, gain curve, LUT),
  `tests/test_sun_shader.py` (GPU vs numpy for `sunAt`, ray–sphere, limb, corona
  integral, `sphereLightCosine` vs brute-force sphere integration, spherical-cap
  overlap vs Monte Carlo), plus updated `test_shadows.py`, `test_objects.py`,
  `test_world.py`, `test_world_file.py`, `test_quality.py` (new section).
- Parity: `terrain_shots.py` on every existing pose before and after parts B, C, G,
  H; `compare_shots.py --diff` shows no change (part D: changes only on the disc).
- Near sun: `demo_world.py worlds/near_sun.yaml --position …` and the new
  `terrain_shots` poses. Check the disc size against asin(R/d), the terminator width
  ≈ 2α on the inner planet, ship shading and soft shadows, the exposure path, and no
  aliasing on the granulation while flying.
- Cost numbers from `frame_profile.py` and `flight_bench.py`, reported in
  `docs/source/performance.md`.

## Questions for the review (logged while doing G to J)

1. **G, highlights at 0.55 degrees.** The sun's size now widens every PBR
   highlight a little (GGX a + sin(0.55 deg)/2 = a + 0.0048) and moves it to
   the disc's nearest point: very smooth metal (roughness 0.045) loses ~17 %
   of its peak, rough surfaces nothing visible. Keep it, or apply the
   widening only past some size (a near sun)?
2. **G, the terminator at 0.55 degrees.** The last half degree of daylight
   is softer (the disc setting) on the terrain, models and in the air's
   transmittance (`atmoSunlight`): a few pixels at the terminator change.
   Fine, or should a small sun stay a point?
3. **G, the asteroid haze** (`haze.glsl`'s Lambert-sphere phase) keeps a
   point sun: its rocks are seen in aggregate, the sphere term would not
   show. Do it anyway?
4. **H, ship shadows under today's sun.** The plan said "far-sun ship shadow
   unchanged", but the 0.55 degree sun does give a penumbra: a ship 30 m up
   now casts a 0.3 m soft edge (a few texels to tens at 2048), where it was
   sharp. Keep the physical edge, or keep today's sun sharp (the soft path
   only past some size)?
5. **J, the shipped worlds' sun mass.** I left `mass: null` in the shipped
   worlds (solid, with an altitude, no pull). With the real Sun's mass
   (1.989e30 kg at 7.2e10 m) a ship near the home planet would feel
   0.025 m/s^2 (with G = 6.674e-11) toward the sun while the planet stays
   put (the bodies do not orbit): it would drift. Give them a mass anyway,
   or only once bodies orbit? `near_sun.yaml` (part I) has the real mass.
6. **I, the belt and the ship.** `near_sun.yaml`'s "belt" is the shipped
   15 km `asteroid_cube` beside the planet, not a belt round the sun (an
   annulus of 2.8-3.5e9 m would hold billions of rocks at any of the
   shipped densities: the memory risk of `jupiter_rocky`). World files have
   no ships, so none is in it: the soft ship shadows are checked by
   `test_casters.py` (a ball over a plane under a 0.1 rad sun). Want a real
   belt (a sparse spec of its own), or a ship placed by a script pose?
7. **I, `reference_distance` of near_sun.yaml.** Null: the planet gets the
   other worlds' light, the sky and terrain look as tuned, the auto-exposure
   only darkens further in. With the reference at 1 AU (or the shipped
   worlds' 7.25e10 m) the planet would get 580 times the light, the
   exposure clamped at 0.01 would not take it back: blown out. Keep null?
8. **I, a faint square round the far sun's eclipse** (`eclipse_corona` on
   three_planets, in space): a slightly lighter rectangle a few disc widths
   round the moon. Not traced yet (the impostor's cap is a circle; the sky's
   glare is smooth); possibly the asteroid ring's haze or the sky-view
   table's texels behind it. Worth a look when you review the shots.

### Answers (2026-12-01)

1. Fine. 2. Fine. 3. Keep the haze's point sun. 4. The penumbra was physical
for our sun, which was twice too big: the shipped suns now sit 1 AU from the
first body with the Sun's radius (0.267 degrees of radius, as the real one;
their light at the first body unchanged), so a ship 30 m up gets a 0.14 m
penumbra. (The default `SUN_ANGULAR_RADIUS` of a sun at infinity stays 0.55.)
5. The shipped suns (and near_sun.yaml) have the Sun's mean density, 1408
kg/m^3 (`density: 1408.0`): they pull as the Sun. 6. Not an issue. 7.
near_sun.yaml is loaded by its world-file test and from the command line
(terrain_shots.py, flight_bench.py, demo_world.py); nothing loads it by
default. 8. Found (near_sun.yaml given the old 0.55 degree sun to bring it
back): the tonemap's black floor. Hill's ACES fit crushes v < 0.00325 to black
and rises almost vertically above it, so the glare's slow fall-off ended in a
hard edge 14 disc radii out (round, stretched to a rounded square by the red
nebula over it). Fixed in the tonemap, not the glare (it would come back with
any dim gradient): a power toe under v = 0.01, value and slope matched
(`display.glsl`, `ocean.py`, `sea.glsl`'s inverse). Likely the "faint red
circle looking away from the sun" of the look remarks too (the same edge in
the red channel): to check.

Also fixed: flying through the sun (the demo's floor only saw where a fast
frame ended: now the move stops at the surface; the world's collision holds
the sun's sphere beyond the tangent plane's range, so a game's fluid
collisions meet it from any distance).

Bug fixed: the demo's altitude (HUD, the flight's speed and floor) did not
switch to the sun: it kept the nearest planet for its terrain
(`nearest(..., sun=False)`). It now takes the sun when its surface is nearer
(the planet still for the terrain).

## Look remarks (2026-12-01, to treat later)

- The prominences ("eruptions") are ugly.
- The surface's noises (granulation, the network: small and large scales)
  are ugly.
- Looking away from the sun: a faint red circle artifact. **Fixed
  2026-12-01**: not the tonemap; rays leaving the sun pass its axis behind
  the camera, and `sunAboveAlong` cut the corona at h <= 1 and drew the
  chromosphere's rim there. Both now look ahead of the camera only.
- The sunspots look good.
- The flare (glare) round it looks good.
- From very close to the sun, the nebula and the Milky Way are extremely
  saturated; looking toward the sun, everything round it gets dark. Not HDR
  (none: the exposure follows the sun's distance from the camera, not what
  is on screen or where it looks). To find: the auto-exposure's factor
  (near_sun.yaml's reference is the planet's distance: farther out the
  factor rises past 1 and brightens the sky; nearer it falls), the stars'
  adaptation to the sky's light (`starAdaptation`), the glare's veil and
  the display's kept hue over a bright sky.
- The ice planet is lit far too much (three_planets): to find which change
  (its per-body gain is 1.002; the ring's field gain, the sphere-light
  terms, the exposure).

## Part K: the sun is a body (decided 2026-12-01)

The sun at infinity goes, and the sun stops being special anywhere but in
lighting: it is one of `World.bodies`, a body without terrain. Every part is
built per body only if the body has it (terrain, air, clouds, sea, shadow
maps, model lighting): the same frame later holds bodies such as gas giants.

Decisions: the sun is a `bodies:` entry with a `star:` block (no top-level
`sun:`); at most one star (lighting has one sun); no default position (a body
names its own); `World(sun=None)` becomes "no star body": lit by the ambient
alone, as before; the home body is named by a world-file key `home:` (default:
the first body with terrain), replacing "the first body" (the star's default
reference distance, the shots' and benches' home poses, the demo's start).

- **K1 Looks.** `StarLook` (from `SunLook`: `color`, `reference_distance`,
  `gain_points`, `surface`); `BodyLook.spec` optional (None: no terrain),
  `BodyLook.radius` (needed without a spec), `BodyLook.star`. Checks: a star
  has no terrain, air, clouds or sea; air needs terrain (as clouds need air,
  the sea a spec with one). `SunLook` and its direction / angular radius go;
  `SunGeometry` is built from the star body (position, radius, StarLook).
- **K2 World.** `World.bodies` holds the star; `Body.terrain` and the other
  parts optional; the eclipse bodies (`Shadows`) are the bodies other than the
  star, mapped by index; light groups (`lights_at`) the bodies with terrain;
  collision per body by kind (terrain, or the star's plane / sphere);
  `World.star`, `World.home`; `nearest`, `body(name)`, `altitude_at`
  (terrain height, or 0), `up_at`, gravity: every body, no flag. The infinite
  branches go from `World` (`_sun_toward`, `_sun_gain`, `_body_sun` fall
  backs, `positioned` checks). The parts' own standalone inputs (a model's or a
  field's `uSunDir`, `Shadows.set_sun(direction)`) stay: they are what a part
  takes without a world, and their tests use them.
- **K3 World file.** `home:`; a body entry's `planet: null` for none,
  `radius:`, `star:`; `sun:` refused with a message saying where it went. The
  shipped worlds rewritten (the Sun as a body named `sun`, 1 AU from the
  home; near_sun.yaml's at its old 0.55 degrees).
- **K4 Scripts.** `World.home` for the home poses (demo, shots, benches,
  galleries); the demo's sun special cases go (a body without terrain has
  ground 0).
- **K5 Tests, docs (sun.md, world.md, world_file.md), CHANGELOG.**

Later, not in K (the user's ideas, 2026-12-01):
- The corona as the star's envelope: physically an atmosphere, but emissive
  and optically thin, seen against space, where `Atmospheres` scatters an
  outside sun's light; it stays the star's (`StarLook.surface`) until a
  second envelope kind (a gas giant's air) makes a shared slot worth it.
- The prominences as the star's emissive clouds (loops along field lines,
  flares) through the same march frame: the redo of the "ugly eruptions".

