# The sun

The sun stays a *directional* light for every shader, but it can be a real
sphere: a position and a radius, its direction, size and brightness derived
where they are used (per body, per camera, per pixel). A game can fly to it,
down to a few of its radii, with planets, moons, rocks and ships that close.
Issue #61; the plan and its notes are `SUN_PLAN.md`.

A `SunLook` with no position is the sun at infinity of before: one direction,
one angular radius, the same images.

## The look

```yaml
sun:
  color: [2.6, 2.5, 2.35]     # sunlight above the air, at reference_distance
  # at infinity:
  direction: [x, y, z]
  angular_radius: 0.0096
  # or a sphere (direction and angular_radius null):
  position: [x, y, z]         # its centre, metres
  radius: 6.957e8             # the Sun's
  reference_distance: null    # where color holds; null = the first body's
  gain_points: []             # (distance in its radii, factor): an artist's curve
  surface: {...}              # SunSurfaceLook: the disc and above it
  mass: null                  # or density: it pulls (World.gravity_field)
  density: null
exposure: {compensation: 0.8, adaptation_s: 0.5, minimum: 0.01, maximum: 100}
```

The shipped worlds have the Sun (its radius and mean density, 1408 kg/m^3)
1 AU from their first body, in the direction of their former sun at infinity:
its real size, 0.267 degrees of radius. `worlds/near_sun.yaml` keeps the
shipped worlds' former sun, 0.55 degrees of radius from the home planet
(7.25e10 m), for flying to it (the `sun_*` poses, the `sun` flight).

## Geometry and brightness

`world_builder.sun.SunGeometry` gives what any point sees: the direction to
its centre, the disc's angular radius asin(R / d), and the brightness gain

    gain(d) = (d_ref / d)^2 * artist(d / R)

Every *irradiance* knob keeps its tuned value at the reference distance and is
multiplied by it: the terrain's and the fields' sun colour, the bodies' sky
light, the air's `sun_intensity` (`Atmospheres.set_sun_gain`), the clouds'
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
takes `uSunCentre` (the centre from the camera, or the direction at
infinity), `uSunRadius`, `uSunAngularRadius` (at the camera) and the gain
curve's table (`uSunGain`, `uSunGainRange`), all bound by `Shadows` and
rewritten in place each frame.

`World.set_sun(direction, about=None)` moves a positioned sun round a body
(the one nearest the camera) keeping its distance and brightness;
`World.set_sun_position(position)` moves it anywhere. `World.sun` is the
direction from the camera.

## Exposure

No HDR pipeline (see `BACKLOG.md`, "Sun"): every part keeps its own exposure
as an artistic bias, and `World` multiplies them all by one factor
(`ExposureLook`): `gain(d_camera) ** -compensation`, clamped, eased over
`adaptation_s`. 1 near the reference distance (within 0.1 %: the parts are
not touched), so a world looks as tuned there. `World.exposure` is the factor.

## The disc: the sun impostor

`world_builder.sky.sun.SunImpostor`, a cap of the sky sphere round the sun
(the disc and 8 pixels), drawn after the sky sphere and before the stars:

- **The disc as a sphere** (`sun_surface.glsl`'s `sunDiscAlong`): a
  ray-sphere test in sun radii, antialiased by the pixel's footprint; a
  positioned sun's disc writes its own depth, so a nearer planet hides it,
  and it hides a farther one and the stars behind it.
- **Limb darkening** per channel, `I = 1 - u (1 - mu) - v (1 - mu)^2`,
  normalised to a uniform disc's light.
- **The surface** (`sunSurface`, part E): granulation (cellular noise on the
  turning sphere, a pattern held most of a granule's life then crossfaded),
  the supergranules' network, sunspots in their latitude bands, faculae
  toward the limb. Each layer fades to its mean under ~2 pixels: no shimmer.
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
- the **chromosphere** (a thin red shell's column, box-filtered over the
  pixel), the **prominences** (a march through the 1 to 1.3 radii shell
  beyond the limb), the **corona** (its r^-k light integrated along the ray
  over the angle, its streamers once a ray): part F.

They stop at what is in front of the sky (a bloom over foreground edges needs
the HDR pipeline). The corona shows round the moon in a total eclipse.

`SunSurfaceLook` holds every artist value (limb terms, glare, granule size,
contrast and life, network, spot cover, faculae, rotation, the chromosphere,
prominences and corona gains, the corona's falloff, streamers and reach);
`SunSettings` what it costs (`glare`, `detail`, `prominence_steps`,
`corona_steps`; [Quality settings](quality.md)).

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

## The sun as a body (part J)

A sun with a position is `World.sun_body` (`SunBody`): `gravity_field` and
`up_at` take its pull when it has a mass or a density; `nearest` (with
`sun=True`), `altitude_at` and `far_distance` count it; it is solid
(`enable_collision(..., sun=True)`): a plane tangent to its surface under the
camera, moved every frame within the bodies' collision range, its owner tag
the `SunBody`. Beyond that range the node holds its whole sphere instead (off by
tens of metres in float32, but a fast mover still meets it). It is not a light
group, casts no eclipse on itself, and has no terrain, air or shadow map.

## Shots and benchmarks

`scripts/terrain_shots.py` poses for a positioned sun (skipped at infinity):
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
