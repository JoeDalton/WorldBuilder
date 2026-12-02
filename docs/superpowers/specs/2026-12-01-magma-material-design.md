# Magma: an animated, flowing emissive material

Date: 2026-12-01. Issue #61 (the sun), with lava planets in view.

## Intent

The sun's surface today is cellular noise (granules and a supergranule
network, `sun_surface.glsl`'s `sunCells`), and the user finds it ugly. They
found a Shadertoy lava material they like (al-ro, "Magma elemental",
<https://www.shadertoy.com/view/sdBGWh>, MIT, copied into `magma_shaders/`):
a tiling fBm height field whose copies slide along its own slope and
crossfade (texture distortion / flow), each patch switching at its own moment,
coloured by a blackbody table from a temperature.

Build that as a **reusable material, "magma"**: the sun's surface now, lava
planets later. Keep the idea of several scales of one noise (granules,
supergranules), but with this project's smooth spectral noise, not cells.

## Goals

- A material that gives, at a point of a surface (3D, in the surface's own
  units), a temperature, animated by flow, at several scales of one noise,
  faded per scale by the pixel's footprint (no shimmer), and its emitted
  colour from a blackbody table.
- The sun's surface uses it in place of granulation and the network. The
  sun's look is **physical** (user's choice A): a narrow temperature range,
  a near-white disc, the pattern a ~15 % brightness texture with a slight hue
  shift.
- Lava planets (later) will use it with a **wide** range (user's choice B):
  a dark cooling crust and glowing channels. Nothing in this work may make
  that harder.
- **Temperatures are explicit and mandatory**: no defaults (user's rule). A
  look without them is refused; every world file states them.
- No noticeable tiling, checked by a test, not by eye only.

## Non-goals

- Lava planets themselves (terrain integration, a lit crust with normals,
  PBR): later. The material returns what they will need (temperature, and the
  height it came from), no more.
- The sunspots, faculae, limb darkening, chromosphere, prominences and corona:
  unchanged.
- The prominences' redo (the "ugly eruptions"): separate, later.
- HDR, bloom (their Image pass's glow): no HDR pipeline here (BACKLOG.md).

## Anti-goals

- A pulsing surface (everything switching phase at once): the stagger is the
  point.
- Visible lattice repetition up close (a few sun radii and nearer).
- Shimmer in motion when a scale is under a pixel (the current fade-in rule
  must hold).
- A sun that is no longer the Sun: its mean light and hue must stay what the
  look's `sun_radiance` and colour say.

## Constraints

- Performance target: 5600X / RTX 3070, > 160 FPS at 2560 x 1440. The sun
  impostor costs 0.16-0.38 ms 3 radii away today (`frame_profile.py`'s `sun`
  column); the new surface may add **at most 0.3 ms** at `sun_1_2r` (the disc
  filling the screen), measured.
- Every shader function has a NumPy twin and a shader-against-twin test (the
  project's rule for the sun: `sky/sun_surface.py`, `tests/test_sun_surface.py`).
- World files have no defaults, and the loader is strict.
- Inspired by al-ro's MIT shader, rewritten: our files do not carry its
  notice; the original stays in `sources/` under its own licence.

## Approaches considered

1. **Their triplanar method, rewritten as is**: a 2D tiling texture projected on
   three planes, blended by the normal, flow per plane. Closest to their code;
   ~15 texture reads per scale, 30-45 per pixel; the blend smears where the
   planes meet.
2. **A 3D tiling texture (chosen)**: one small volume, read at the surface
   point itself; the flow along the slope projected on the surface. ~3 reads
   per scale, no seams; the sun and a lava planet run the same code.
3. **Procedural noise in the shader** (our simplex): exact twins, no
   textures, but a 5-octave fBm twice (two phases) and its slope per pixel
   costs far more over a large disc.

The user picked 2, after asking about tiling; the answer (below, "Breaking
the repeat") is part of the design.

## Design

### The volume (`world_builder/magma.py`, CPU)

- One 3D tiling noise of size N^3, **N = 128**, made by spectral synthesis as
  the terrain's `tileable_noise` (white noise shaped by 1/f^beta in the
  frequency domain, 3D FFT instead of 2D; low frequencies cut): smooth,
  periodic, this project's look.
- Its gradient by spectral differentiation (exact and periodic).
- Packed **RGBA8**: R, G, B the gradient (signed, scaled to [0, 1]), A the
  height ([0, 1]). 8 MB. If a banding test fails at the sun's 8-bit steps,
  RGBA16 (16 MB) is the fallback (builder's measurement).
- Made once per process (`functools.cache`, as `make_noise_texture`). If it
  takes over ~0.5 s, bake it into `datafiles/` instead (builder's call, by
  measurement).
- Linear filtering, mipmaps, repeat wrap on all three axes.

### The blackbody table

- Planck's law integrated against the CIE 1931 2-degree observer (380-780 nm,
  5 nm: their Buffer B's table), to XYZ, to linear sRGB (Rec. 709
  primaries), negative channels lifted as theirs (`constrainRGB`).
- **Not** normalised per temperature: the table holds relative radiance, so a
  hotter point is both whiter and brighter (about T^4 and steeper in the
  visible). Each use normalises (below).
- A 1D float texture over the look's own range [t_min, t_max], 256 texels,
  made per look. The CPU twin evaluates the same table.

### The material (`shaders/magma.glsl`, with its twin in `magma.py`)

Per scale i (a look gives a list, coarse to fine):

1. **Where to read**: the point p (surface units) turned by the scale's own
   rotation (fixed, from the look's seed), times the scale's frequency
   (1 / size).
2. **Its flow**: one read of the volume at a *lower* frequency (their
   `getGradient` reads a 10x larger copy: `flow_scale` times larger here)
   gives the gradient g (RGB) and a slow height h0 (A). The flow velocity is
   g projected on the surface's tangent plane (p's normal: on a sphere, p
   itself), times the look's `flow` strength.
3. **Its phase**: phi = fract(t / period + h0). h0 staggers the switch from
   patch to patch (their Worley channel; here the slow height does it, no
   extra read).
4. **Two reads of height** at q + phi v and at q + offset + fract(phi + 0.5) v,
   crossfaded by |1 - 2 phi| (their `getDistortedTexture`), times
   (1 - |g|) as theirs (slow regions darker).
5. **Fade-in**: the scale's share by its size against the pixel's footprint
   at the surface, the current `sunFadeIn` rule (0 under 1.5 pixels: drawn
   as its mean; all over 4). A faded scale gives its mean height.

The heat is the weighted sum of the scales' heights (weights from the look),
mapped to [0, 1] by the CPU-measured range of that sum; **low height is hot**
(their emission is 1 - height: the channels glow). Temperature:
T = mix(t_min, t_max, heat). The material's result: T and the heat.

**Several scales of one noise**: each scale is the same volume at its own
size and rotation. The shipped sun has three, **in priority order** (the
look's list order is its priority, not its size): granules (~1 Mm),
supergranules (~30 Mm), finer granules (~0.5 Mm), matching today's three
detail levels. *(Builder-check call.)*

**Precision, for lava planets** *(builder-check call)*: each scale's read
coordinate is `origin_i + R_i * (p_local * f_i)`, `origin_i` a per-scale
uniform the CPU computes in float64 and wraps to the volume's period. The sun
passes zeros (its points are unit vectors: precise as they are); a planet will
pass its camera-relative origin, so float32 never holds a coordinate near
1e4 texels. The twin takes the same split. No cost for the sun.

**Mean light at every distance** *(builder-check call)*: blackbody is not
linear, so a faded scale (its mean height) changes the mean colour. The
normalisation divides by the mean of blackbody(T) *for the variance still
drawn*: a small CPU table, indexed by the kept share of the heat's variance
(sum of each scale's weight^2 times its fade^2, over the total), made per
look. So the disc's mean light and hue hold near and far, for the sun's
narrow range and a lava planet's wide one alike.

### Breaking the repeat

- The scales' sizes are the artist's, so their ratios are not whole
  numbers, and each is turned its own way: each repeats, their sum does not
  over any visible distance.
- The coarsest scale is read twice, at two rotations and offsets, blended by
  a slow value noise computed in the shader (the existing `sunValueNoise`,
  moved to a shared include), so neighbouring periods differ.
- The same slow noise warps the read position by a fraction of a feature.
- **Check**: a test computes, on the CPU twin, the autocorrelation of the
  heat over a patch several periods wide: no peak at the period (against a
  plain read, which has one). A close shot pose (`sun_1_2r` exists; add one
  nearer if needed) for the eye.

### The sun

- `SunSurfaceLook` loses `granule_size`, `granulation`,
  `granule_lifetime_s`, `supergranule_size`, `supergranulation`; it gains
  `magma: MagmaLook` (**no default**: its temperatures have none).
- So `StarLook.surface` has no default either (a star states its surface).
  Every shipped world's `star.surface` gets a `magma` block.
  *(Builder-check call)*: `StarLook.surface: SunSurfaceLook | None`, required;
  None draws no disc surface (no impostor). The world's dark stand-in sun
  (no star) uses None; `SunImpostor` requires a surface. Tests share one
  solar look from a fixture module, not a library constant.
- `sunSurface` returns a colour factor (vec3), no longer a scalar:
  blackbody(T) divided per channel by the mean of blackbody(T) over the heat's
  distribution (measured once on the CPU twin, as the current
  `GRANULE_MEAN`), so the disc's mean light and hue stay `sun_radiance`'s.
  The spots and faculae multiply / add as today. `sun.frag`'s `surface`
  becomes a vec3 (`relief` already is).
- `SunSettings.detail` draws **the first n scales of the look's list**
  (low 1, mid 2, ultra 3): with the shipped order, low the granules, mid with
  the supergranules, ultra with the finer granules: today's levels. The
  repeat-breaking two reads go to the coarsest scale *drawn*. The spots as
  today, the faculae from 2. The knob's labels and help text stay.
- The animation clock: the existing time input; the look's `period_s` per
  scale (the granules' current `granule_lifetime_s`, 600 s, is the
  reference).
- Tuning target (choice A): the old granulation's contrast (0.15) and the
  network's (0.02) as the scales' visible contrast, by the temperature range
  and weights. Starting point: t_min 5600 K, t_max 6100 K (to be tuned on
  shots).

### `MagmaLook` (in `magma.py`, read by world files)

- `t_min`, `t_max`: kelvin, **required**, t_min < t_max, both > 0.
- `scales`: tuple of `MagmaScale` (size in surface units, weight, period_s),
  coarse to fine, at least one. Required.
- `flow`: displacement strength (theirs 0.6). Required.
- `flow_scale`: how many times larger the flow's read is (theirs 10).
  Required.
- `seed`: required.
- No field has a default (the user's rule for temperatures, extended to the
  whole block so a world file states its material whole; the builder may
  argue otherwise for `flow_scale` only if a default is clearly physical).

### Shared code

- `shaders/magma.glsl` (in `src/world_builder/shaders/`, beside `sun.glsl`):
  self-contained, includes the shared hash/value noise.
- The hash and value noise (`sunHash`, `sunHash01`, `sunValueNoise` and
  their twins `pcg3d`, `hash01`, `value_noise`) move to a shared include and
  a shared Python module (names kept where they are imported, re-exported).
  `sun_surface.glsl` and its twin keep the spots' fbm on them.
- The cellular noise (`sunCells`, `cells`, the granule and network shapes,
  their means) is removed.

### Licence

- Our code is a rewrite inspired by al-ro's shader, not a copy: it does not
  carry the MIT notice (user's decision). `magma.glsl` and `magma.py` cite the
  shader as their inspiration (a link in the module docs).
- The original files move to `sources/magma_shaders/` with their own licence
  (reference only, not shipped), with a row in `sources/README.md`.

### Tests

- Blackbody table: twin against an independent computation at a few
  temperatures; 6500 K near white (within a few %); red below ~1000 K;
  brighter with T.
- Volume: periodic (opposite faces match), gradient equals finite
  differences, height in [0, 1].
- Shader against twin: heat and colour at points, several footprints
  (the existing harness of `test_sun_surface.py`).
- No shimmer in motion (the existing test, on the new surface).
- No tiling (autocorrelation, above).
- The sun's mean light per channel stays 1 (within 1 %) over the disc, at
  several footprints (all scales drawn, some faded, all faded).
- Looks: missing temperatures refused; t_min >= t_max refused; strict world
  file round trip with the magma block.
- Cost: `frame_profile.py` at `sun_1_2r` and `sun_3r`, before and after,
  in `docs/source/performance.md`.

### Docs

`docs/source/sun.md` (the surface section), `world_file.md` (the `surface`
keys), CHANGELOG, SUN_PLAN.md's look remarks (the noises: replaced).

## Left to the builder

- RGBA8 or RGBA16 (by the banding test); bake or generate the volume (by
  its time).
- The spectral slope beta and low cut of the volume (match the terrain's
  look; their Perlin fBm has 5 octaves of gain 0.5, about beta 2).
- The exact rotations, the coarse scale's two-read offsets, the warp's
  amplitude.
- The temperature range and weights of the shipped sun (tuned on shots to
  the target above).
- Splitting into plan tasks; order: volume and table, material and twin,
  the sun, worlds and docs, cost.
