# The sun

The sun is the world's star: a body (`BodyLook` with a `StarLook`), a sphere
with a position, a radius and a mass. Its direction, size and brightness as a
light are derived where they are used (per body, per camera, per pixel), and
as a body it pulls, has an altitude and is solid. A game can fly to it, down
to a few of its radii, with planets, moons, rocks and ships that close.
Issue #61; the plan and its notes are `SUN_PLAN.md`.

## The look

A world file's star is an entry of `bodies` ([World files](world_file.md)):

```yaml
home: planet                  # the colour holds at its distance (null: the first
                              # body with terrain)
bodies:
  - name: sun
    position_m: [x, y, z]     # its centre
    density_kg_m3: 1408.0     # or mass_kg: it pulls (World.gravity_field)
    terrain: null             # no terrain, so no air, clouds nor sea
    radius_m: 6.957e8         # the Sun's
    atmosphere: null
    clouds: null
    ocean: null
    ambient: [0, 0, 0]
    exposure: 0.9
    is_star: true             # this body lights the world; StarLook's keys beside it:
    colour: [2.6, 2.5, 2.35]   # sunlight above the air, at reference_distance_m
    reference_distance_m: null  # null = the home body's distance
    brightness_curve_points: []           # (distance in its radii, factor): an artist's curve
    surface: {...}            # StarSurfaceLook: the disc
    chromosphere: {...}       # ChromosphereLook: the layer over it; null: none
    prominences: {...}        # ProminenceLook; null: none
    corona: {...}             # CoronaLook; null: none
auto_exposure: {compensation: 0.8, adaptation_s: 0.5, factor_range: [0.01, 100.0]}
```

A world has one star at most. Without one it has no sunlight: every part
still gets a sun, a black one 1 AU above the home body (no disc, nothing solid).

The shipped worlds have the Sun (its radius and mean density, 1408 kg/m^3)
1 AU from their home body, in the direction of their former sun at infinity:
its real size, 0.267 degrees of radius. `worlds/near_sun.yaml` keeps the
shipped worlds' former sun, 0.55 degrees of radius from the home planet
(7.25e10 m), for flying to it (the `sun_*` poses, the `sun` flight).

## Geometry and brightness

`world_builder.sun.StarGeometry` gives what any point sees: the direction to
its centre, the disc's angular radius asin(R / d), and the brightness gain

    gain(d) = (d_ref / d)^2 * artist(d / R)

Every *irradiance* knob keeps its tuned value at the reference distance and is
multiplied by it: the terrain's and the fields' sun colour, the bodies' sky
light, the air's `scattered_sunlight_gain` (`Atmospheres.set_sun_gain`), the clouds'
sunlight. The disc's *radiance* does not change with distance (its solid angle
does), so `SkyLook.sun_radiance` is never scaled.

| Part | Direction | Angular radius | Gain |
|---|---|---|---|
| A body: terrain, air, clouds, shadow maps | from its centre (`Body.sun_direction`) | the camera's | its centre's (`Body.sun_gain`) |
| The sky, its tables, the impostor, the exposure | the camera's, every frame | the camera's | the camera's |
| Rocks, the game's shaded models | per pixel (`sun.glsl`'s `sunAt`) | per pixel | per pixel |
| Panda3D's lights, tracked nodes | at each node | | at each point |
| Eclipses | the caller's | per pixel | |

`sun.glsl` (included by `shadows.glsl`, so every shader that sees air has it)
takes `uSunCentre` (the centre from the camera; a direction for a part used
without a world), `uSunRadius`, `uSunAngularRadius` (at the camera) and the gain
curve's table (`uSunGain`, `uSunGainRange`), all bound by `Shadows` and
rewritten in place each frame.

`World.set_sun(direction, about=None)` moves the star round a body (the
nearest with terrain to the camera) keeping its distance and brightness;
`World.set_sun_position(position)` moves it anywhere. `World.sun` is the
direction from the camera.

## Exposure

No HDR pipeline (see `BACKLOG.md`, "Sun"): every part keeps its own exposure
as an artistic bias, and `World` multiplies them all by one factor
(`AutoExposureLook`): `gain(d_camera) ** -compensation`, clamped to
`factor_range`, eased over `adaptation_s`. 1 near the reference distance
(within 0.1 %: the parts are not touched), so a world looks as tuned there.
`World.auto_exposure_factor` is the factor.

**Off by default for now** (`World.auto_exposure_on`, `World(auto_exposure_on=)`,
the demo's V key): without HDR, a factor that follows the sun alone saturates
the sky far from it (the nebula, x100 at 27 AU) and blacks out the side away
from it near it. Off, every part keeps its look's exposure: the home body's,
as tuned.

## The disc: the sun impostor

`world_builder.sky.sun.StarImpostor`, a cap of the sky sphere round the sun
(the disc and 8 pixels), drawn after the sky sphere and before the stars:

- **The disc as a sphere** (`sun_surface.glsl`'s `sunDiscAlong`): a
  ray-sphere test in sun radii, antialiased by the pixel's footprint; the
  disc writes its own depth, so a nearer planet hides it,
  and it hides a farther one and the stars behind it.
- **Limb darkening** per channel, `I = 1 - u (1 - mu) - v (1 - mu)^2`,
  normalised to a uniform disc's light.
- **The surface** (`sunSurface`): its **magma** (below: granules,
  supergranules, finer granules, flowing, coloured by their temperature),
  sunspots in their latitude bands, faculae toward the limb. Each layer
  fades to its mean under ~2 pixels: no shimmer.
- **Shown through a filter** once the disc is large on screen (16 to 96
  pixels of radius): its relief darkens its kept hue, or a disc thousands of
  times brighter than white would show no surface. A small disc stays the
  overexposed white an eye sees.
- **The air in front**, the low sun's redder rim and its glare, as the sky's
  former disc.

The sky itself (`sky.frag`) draws, on its own pixels and with the same code
(`sunLightAlong`, `sunAboveAlong`):

- the **glare**: the low sun's, and a lens glare as the disc's solid angle,
  in space too;
- the **chromosphere** (`sunChromosphere`; `StarLook.chromosphere`, a
  `ChromosphereLook`; world file `chromosphere` beside `is_star: true`, null
  for none): an exponential layer over the surface, its light falling by e
  every `height_radii` (0.003 shipped) up. Along a ray of impact h it is that layer's column from the
  camera on: `sqrt(h) exp(-(h - 1) / height)` whole (r ~ h + s^2 / 2h along
  the ray), times the share of it ahead of the camera,
  `erfc(-tc / sqrt(2 h height)) / 2` (tc: the closest approach's distance
  ahead; erfc by Abramowitz and Stegun 7.1.26, its exponent joined to the
  layer's so nothing overflows under the limb). From afar that is the limb's
  profile, box-filtered over a wide pixel; from near the sun or inside the
  layer, the glow along the horizon and above it, to 3 % of the integral
  along the ray, times `gain_light` (a share of the disc's light; 0 turns it
  off, as null does; `demo_world.py`: H, live); `colour` its glow (linear);
- the **prominences** (below);

  Seen from near the surface, the chromosphere and the corona were cut flat
  a few degrees over the horizon: a ray climbing from there has its closest
  approach behind the camera, under a radius from the centre, and they drew
  nothing for such a ray. They now stop only at the disc ahead;
- the **corona**, the star's envelope (below).

They stop at what is in front of the sky (a bloom over foreground edges needs
the HDR pipeline). The corona shows round the moon in a total eclipse.

`StarSurfaceLook` holds the surface's artist values (its magma, limb terms,
`gain_glare`, spot cover, `gain_faculae`, rotation); `StarLook.chromosphere`,
`StarLook.prominences` and `StarLook.corona` the layers above it; `StarSettings` what they cost
(`glare`, `detail`, `prominence_steps`, `corona_steps`;
[Quality settings](quality.md)).

## The prominences: magnetic loops

The star's prominences (`StarLook.prominences`, a
`world_builder.sky.prominences.ProminenceLook`; world file
`prominences` beside `is_star: true`, null for none; `sky/shaders/prominences.glsl`) are 3D
volumes of fine glowing threads, good from afar and from inside:

- **Shapes** (`single_loop_share`, `arcade_share`, `hedgerow_share`: their shares): an arch is a tube
  along a circular arc between two feet on the surface (its top `height_radii`
  over it, its feet `span_heights` apart: from 2, a half circle), leaning up
  to 20 degrees; an arcade, `arcade_loops` of them side by side; a hedgerow,
  a sheet of near-vertical threads under a wider arc. `tube_radius_ratio`: a tube's
  radius against its height.
- **Threads**: one read of the magma's tiling noise volume (`uPromVolume`,
  1/f^3) a sample, `threads_per_tube` across a tube and 12 times longer than wide,
  through a step (sparse bright strands; `thread_contrast`), twisted along
  an eruption. Brighter toward the feet (`foot_brightening`).
- **Life** (`instances(look, time)`, a pure function of the time: no state,
  the CPU's and the shader's the same): `alive_count` slots (at most 12), each one
  prominence at a time, which fades in, grows to its height (the first 30 %
  of its life), lives and fades out over its `lifetime_s`, then is replaced
  elsewhere: no pop. Their feet in the sunspot latitudes (5 to 35 degrees),
  their line up to 30 degrees off east-west, in the star's own frame (they
  turn with it). `eruption_share`: the share of arches that, from half their life,
  lift (`eruption_speed_radii_per_s`), swell, twist and fade. Gas streams down the
  threads toward the feet (`flow_speed_radii_per_s`: coronal rain).
- **The march** (`prominencesAlong`): each live prominence only inside its
  bounding sphere (most rays meet none), front to back, from the camera if
  it is inside one; samples on a grid of distances from the camera (the
  same for every ray: a sample count changing between pixels moved every
  sample and the threads with them, an edge across a loop), half a tube
  apart at `prominence_steps` 12, doubled as often as it takes to stay
  under 8 times the steps. A tube narrower than its pixels is widened to
  them and thinned as much (its column kept), its threads faded to their
  mean: no shimmer far away. Stopped at the surface where the ray meets it.
- **Shown** as the disc's relief is: their light (`gain_display` times `colour`,
  per channel through the tonemap: dense and bright, yellow to white; thin,
  deep red) over what is behind, dimmed through them (`opacity_per_radius`): over the
  disc too (`sun.frag`), and the sky (`sky.frag`) the same way, so no seam
  at the cap's edge. Over the stars: they are drawn after.
- **Cost** at 2560 x 1440: from 3 radii the sky pass 1.61 ms (1.57 before);
  a loop filling the screen (`prominence_under`) 5.6 ms a frame. The CPU
  makes the instances 4 times a second (0.8 ms) and only moves their flow
  in between (`ProminenceInputs.update`).
- **To look at them**: `terrain_shots.py` poses `prominence` (1.6 radii out,
  the biggest live one just over the limb, seen across its arc) and
  `prominence_under` (under its arch, looking up); `demo_world.py`'s P turns
  them off and on.

## The corona: the star's envelope

The corona is not the surface's: it is the star's envelope
(`StarLook.corona`, `world_builder.sky.corona.CoronaLook`; world file
`corona` beside `is_star: true`, null for none), an emissive, optically thin shell out to
`reach_radii`. Its light along a ray is summed in the frame of
`shaders/envelope.glsl`, which knows nothing of stars: the ray in the body's
frame and radii, from the camera (inside the shell or not) to where it
leaves it (`envelopeArc`), walked in the angle theta of s = h tan(theta)
(`envelopePoint`), where a light falling as r^-k is h^(1-k) cos^(k-2)(theta)
dtheta: smooth however near the camera or the body, so `corona_steps` (8 to
16) are enough. A gas giant's haze would reuse that frame with a model of
its own (scattering, where the corona only emits). The corona's model,
`sky/shaders/corona.glsl` (`sunCorona`), gives each step its structure: the
shape of a dipole magnetic field, its axis `tilt_deg` off the star's pole. A
point's field line tops out at r / sin^2(colatitude): where that is under
the `cusp_radii` (2.5, the Sun's), the loops are closed and bright (1 +
`helmet_brightening`): the helmets, their edges soft (fading over tops from
0.6 to 1.4 cusps). Past the cusp the field is open: only the streamer sheet
round the magnetic equator stays bright (`streamer_sheet_half_width`, folded
by `streamer_sheet_fold`); elsewhere the coronal holes (`polar_hole_light`),
with thin `polar_plume_contrast` along their radial lines. The folds' and
plumes' noises are read once a ray (where it passes nearest the star): two
noises a step cost +1.3 to +1.9 ms at 2560 x 1440 near the sun; read once,
the corona costs 1.73 ms for the sky pass at 3 radii and 1.11 ms at 10.

`gain_light` is its light just past the limb, a share of the disc's;
`colour` tints it (white: the star's light, as the real corona scatters
it). `demo_world.py`'s C turns it off and back on, live
(`StarImpostor.set_corona`).

## The magma

The surface is a material of its own, `world_builder.magma` and
`shaders/magma.glsl`, made for lava planets too (design:
`docs/superpowers/specs/2026-12-01-magma-material-design.md`). It is a
rewrite of the idea of al-ro's "Magma elemental"
(<https://www.shadertoy.com/view/sdBGWh>; the original in
`sources/magma_shaders/`):

- **One noise, several scales.** A 128^3 tiling volume of 1/f^3 noise (its
  main band 8 texels: 32 features of 4 texels a period) and its gradient, RGBA8,
  made once (0.2 s). Each scale of the look (`MagmaScale`: `size_radii`, a
  feature's width in the surface's units, the sun's radii; `weight`;
  `period_s`) reads it at its own size and rotation; a scale's `weight` is its
  share of the heat, its contrast against the others (the shipped sun's
  supergranules 0.6 against the granules' 1). It is read at level 0
  (no mipmaps): each scale fades to its mean before it would alias.
- **The flow** (al-ro's texture distortion, in 3D): a read 10 times
  coarser (`steering_noise_scale`) gives a slope, laid flat on the surface; two reads
  slide along it (`flow_texels` a cycle), each restarting in turn,
  crossfaded so no jump shows. A cycle takes the scale's `period_s`: the
  shipped sun's granules 20 s (they change by ~15 % a second; at the
  physical 600 s, 0.5 %: no motion to see), its supergranules 600 s. Each
  patch takes its phase from that coarse read, staggered 8 cycles over its
  height's range: they switch at their own moments, the surface's contrast
  steady within 0.5 % through a period (nothing pulses). The clock is each
  scale's phase, `fract(time / period_s)` wrapped in float64 on the CPU
  (`MagmaBinding.set_time`, `uMagmaPhase`): smooth at any time, where a
  float32 time stepped by 1/16 s eleven days in.
- **No repeat.** The scales' sizes and rotations differ; the heaviest
  scale (the granules) is read twice (a quarter turn apart) and blended by a
  slow value noise, which also warps it, whatever the detail drawn. Points a
  period apart on its lattice (of the volume and of the coarse read) have
  heats correlated by 0.18; without the blend and the warp, 1.0.
- **Colour.** The heat (low height is hot) maps to a temperature in
  `temperature_k: [coolest, hottest]` (required: the shipped sun's 800 and 5500, red
  to white; a physical granulation would be 5550 to 6300, a lava field ~800
  to 1500), then to colour through a blackbody table (Planck's law against
  the CIE 1931 observer, linear Rec. 709), its brightness against the
  hottest's raised to `contrast` (required, in (0, 1]: 1 physical, where the
  red end is black; the sun's 0.12 keeps it red; the hue is the
  blackbody's). Divided by its mean colour, per channel, over the near
  mean's hue, for the scales drawn and the
  pixel's footprint (a table per look, measured over the surface's own
  sphere: `magma_inputs(look, radius)`, 1 for the sun's radii, a planet's
  radius in metres for a lava sea, or a few-metre feature would not vary
  over it and the heat would clip to one end), its
  brightness is 1 on average near and far (within 1 %; a lava field's wide
  range within 5 %): the disc's light stays its radiance's, and its
  colours (and their mean, orange) are the look's, its mean colour the same
  near and far (a faded field is the colour of its mean heat, which the
  blackbody's curve makes another hue than the mean of its colours: up to
  20 % less blue for the sun, the far lava yellower; the table puts the
  near hue back). A lava's table (`magma_inputs(look, radius, shown)`,
  `shown` its emission gain times its body's exposure) keeps what the screen
  shows the same instead: the tonemap of a faded field's mean is brighter
  and yellower than the mean of a textured field's black crust and
  saturated cracks, so each footprint's light is scaled per channel to the
  near field's emitted mean, and given the blue its hot cracks' white had
  (by luminance: the crust stays black; the table's alpha).
- **As shown** (`sun.frag`'s `sunRelief`, twin `sun_surface.relief`): on a
  disc large on screen, the surface's colours times the limb's darkening go
  through the tonemap per channel (exposure 1.25): the hottest granules past
  white, the rest yellow, orange and red at their own brightness (it was
  clamped to 1 over the sun's near-white hue: every hot part one flat
  beige, only the darker ones showing, brown). The spots cool rather than
  darken (`SUN_SPOT_COOLING`: green and blue fall faster than red): dark
  red, not brown. The disc's light (the glare, what it casts) takes the
  surface's brightness only; a small disc stays the overexposed white.
- **Under its pixels**, a scale is its mean height (the fade-in rule of the
  other layers). `StarSettings.detail` draws the look's first 1, 2 or 3
  scales.
- A planet will pass per-scale read origins (`MagmaInputs.bind(node)`
  returns the node's `MagmaBinding`; its `set_origins`: camera-relative,
  wrapped in float64, written in place each frame), so its metre-scale
  coordinates stay exact in float32; the sun's are zeros. A look's measured
  inputs are shared (`magma_inputs`), each node's origins its own.

## Receivers under a big sun (part G)

- `shaders/sun_light.glsl`: `sphereLightCosine`, a uniform sphere's light on a
  surface as it sets (closed form, Snyder; Frostbite), N.L exactly while the
  disc is wholly up; the PBR highlight from the disc's point nearest the
  reflected ray, its lobe widened by the disc (Karis). In `pbrSun` and
  `objectLight`: the terrain, the models, the asteroids.
- `atmoSunlight`: the disc's share above the geometric horizon, seen along
  that part's middle (`Atmospheres.transmittance_to_sun(..., sun_radius)`).
- Eclipses of two large discs: the exact overlap of two caps of the sphere
  (`shadows.cap_coverage`: two sectors less L'Huilier's excess, well
  conditioned in float32), the flat discs' below 0.05 rad.
- `Shadows._cull`: the true penumbra cone of a sphere lit by a sphere.
- The objects' shadows (part H): a penumbra as wide as the depth behind the
  blocker times tan of the sun's angular radius (PCSS-lite,
  `ShadowSettings.caster_soft_samples`).

Accepted approximations: the terrain's shadow bake stores the centre ray's
occluder only (its penumbra is a smoothstep over the sun's radius); the
clouds' and the rings' shadows take one ray; the asteroid haze's phase keeps a
point sun.

## The sun as a body (parts J, K)

The star is one of `World.bodies` (`World.star`, `World.body("sun")`), and
every part of a body is a test: terrain, air, clouds, sea, shadow map and
light group are built only for a body with terrain (`World._landed`); the
rest is every body's. So the star (and any body without terrain: a gas giant
later) pulls (`gravity_field`, `up_at`), is `nearest` (`terrain=True` for the
nearest with ground), has an `altitude_at` over its surface (the demo's HUD
switches to it, with heliocentric latitude and longitude), is within
`far_distance`, and is solid (`enable_collision`): a plane tangent to its
surface under the camera, moved every frame within the bodies' collision
range, its owner tag the `Body`. Beyond that range the node holds its whole
sphere instead (off by tens of metres in float32, but a fast mover still
meets it). It casts no eclipse on itself.

## Shots and benchmarks

`scripts/terrain_shots.py` poses for the star (skipped without one):
`sun_far` (400 km over the point under it), `sun_10r`, `sun_3r`, `sun_1_2r`
(that many of its radii from its centre, on a line 20 degrees off the one to
the home planet, looking at it), `eclipse_corona` (in the moon's shadow in
space, where it looks 5 % wider than the sun: the corona round it).
`scripts/flight_bench.py worlds/near_sun.yaml --flight sun` flies from 10
radii to 1.5, nose at it.
`scripts/frame_profile.py`'s `sun` column is the impostor's cost.

Measured at 2560 x 1440 (RTX 3070): today's sun 0.02-0.04 ms; 3 radii away
(39 degrees across, near_sun.yaml as it was then), the impostor 0.16-0.38 ms and the corona and prominences
~0.8-0.9 ms more in the sky with all the view inside the corona's reach.
The magma surface: the impostor 1.17 ms at 1.2 radii (1.01 with the cellular
surface before it), 0.37 ms at 3 radii (0.38): performance.md section 46.
