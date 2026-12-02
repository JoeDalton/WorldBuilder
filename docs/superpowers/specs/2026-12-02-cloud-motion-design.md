# Living clouds: wind drift, slow morph, cumulus boiling

Date: 2026-12-02. Branch `61-better-sun`; the clouds' first motion.

## Intent

The clouds are static ([atmosphere.md](../../source/atmosphere.md), "Not
yet": "the clouds are static"). Make the sky alive: individual clouds drift
with the wind and slowly change shape, and cumulus "boil" (turrets rising and
rolling over), while the weather's large structures (systems, fronts, the
hand-placed storms) stay where they are.

## Goals

- **Wind**: the low clouds drift with a low wind, the high layer with an upper
  one; truly horizontal everywhere on the sphere.
- **Slow morph**: shapes change over minutes rather than sliding rigidly.
- **Boiling**: convective genera's detail rises and churns, by genus (cumulus,
  congestus and cumulonimbus boil; stratus is calm).
- **A pure function of time**: the clouds at `(position, t)` are the same
  whatever happened before. No accumulated GPU state. Shots, benchmarks and
  tests freeze t (0 by default), so today's images and baselines hold, and the
  CPU mirrors (`noise.density_on_sphere` and the others) stay exact at any t.
- **Game time**: the app gives the clock through `load_world(clock=...)`, a
  callable returning seconds, frozen while paused: the signature of
  SpaceFlight's `GameTimeManager.get_current_time`. A local
  `world_builder.clock.RealTimeClock` mimics it for the demos and the tests
  (pause, resume, a time scale for time-lapse, a set time for frozen shots).

## Non-goals

- Moving weather: the weather, coverage and genus cubes stay fixed (rebuilding
  them takes seconds).
- Moving the hand-placed features: a Cb stays where it is while its turrets
  drift through it, as a back-building storm. Revisit after seeing it.
- Simulated cloud dynamics.

## Anti-goals

- Measurably raising today's frame time. The frame is already over the
  160 FPS at 2560 x 1440 budget (5600X / RTX 3070). The target is a clouds'
  delta under 0.05 ms median at `start` and the `--genera` poses.
- Clouds popping in or out.
- A "texture sliding through a mask" look: the pattern translating rigidly
  while the cloud areas stay put.
- Ghosting from the temporal resolve (1 pixel in 16 traced a frame at MID).
- A coverage that pulses with time: the calibration (`threshold_from_peaks`)
  assumes stationary noise statistics.

## Literature

| Technique | Cost | Verdict |
|---|---|---|
| Differential scrolling: the base with the wind, the detail faster and rising, the tops leaning downwind by height (Schneider, *The real-time volumetric cloudscapes of Horizon Zero Dawn*, Advances 2015; the reference shaders `cloud_1/image` lines 235 and 249, `cloud_2/buffer C` lines 44, 53, 64) | no extra fetch | **phase 1** |
| Two-phase advection crossfaded by `\|1 - 2 phase\|` (Neyret, *Advected textures*, SCA 2003; Vlachos, *Water flow in Portal 2*, 2010; this repo's magma) | twice the advected octave's fetches | **phase 2**, if needed: a velocity that varies in space without stretching the noise over time |
| Histogram-preserving blending (Heitz and Neyret, *High-performance by-example noise using a histogram-preserving blending operator*, HPG 2018) | a few ALU | required with two-phase: a linear crossfade of two independent value-noise samples has variance (w² + (1 - w)²) σ², 0.5 σ² mid-blend, which would make the coverage pulse |
| Flow noise (Perlin and Neyret, 2001): gradients turned in time | needs analytic gradient noise | rejected: the field is a value-noise texture |
| Simulation (Harris, *Simulation of cloud dynamics on graphics hardware*, 2003; Dobashi et al., cellular automata, 2000) | high, stateful | rejected: frame cost, and not a function of t |

The two reference shaders (`cloud_1`, `cloud_2`, user-supplied Shadertoys)
both morph the same way: the shape noise scrolls with the wind, the detail
noise at another velocity (cloud_1: `+ (2t, 0, t)` then `+ (3t, -3t, t)`;
cloud_2: the detail at 3 times the wind), through a static coverage map, and
cloud_2 leans the tops downwind by height (`CLOUD_TOP_OFFSET`).

## Approaches

- **A, sliding layers (chosen for phase 1).** All noise turns rigidly with the
  wind. The fine octaves (3 and 4) and the billows move at their own
  velocities (rising, plus a sideways churn per octave), at rates set by
  genus. Octave 2 drifts slowly against octave 1, so shapes morph. No extra
  fetch. Limit: a velocity must be uniform in space (by genus), or the noise
  stretches without bound over time.
- **B, two-phase boiling (phase 2, only after A is seen).** A, plus the
  billows advected by a velocity field (rising by the convective depth and the
  height, spreading outward near the tops: the cauliflower), two phases
  crossfaded with the histogram-preserving blend. About one more fetch a
  sample in the cloud's skin. Gate: A's boiling judged too uniform, and B
  measured under 0.1 ms at `start` and `between_towers`.
- **C, simulation**: rejected (above).

## Design (phase 1)

### Time

`World._clock` (`load_world(clock=...)`, Panda's frame time by default)
reaches the clouds (`World._make_clouds`). There is no world-file time knob:
time-lapse is the clock's. `world_builder/clock.py`'s `RealTimeClock` has
`get_current_time()`, `get_time_step()`, `pause()`, `resume()`, `is_paused`,
`scale`, `set_time(t)`.

### Motion (`clouds/motion.py`, CPU, float64)

`CloudWind` (frozen; world file): the low and high winds (direction, speed),
the per-genus boil rates. Defaults: the low wind from the weather's own
(`synoptic.fields.wind`, aloft, at the focus; `GeneraSpec.wind` is the
*upper* wind that blows the anvils, and the shipped worlds have no genera),
the high from `upper_wind_at` at the focus.

`motion_at(wind, t, focus_up) -> CloudMotion`:

- **The spins**, low and high: rotations about the planet's centre, about
  `up x wind` at the focus, by `speed t / (R + slab middle)`. A rotation
  keeps heights exactly; a flat offset (today's unused `noiseOffset`) tilts
  out of the horizontal, by 10 degrees at 100 km on a 600 km planet. Octave 1
  and the 8 km cell octave turn rigidly with it.
- **Octave 2's drift**: a slow offset against octave 1 (to start: 5-10 % of
  the wind, about 60 degrees off it). The shapes morph as the two slide.
- **Boil offsets** by genus, for octaves 3 and 4 and the billows: up (the
  focus's radial) plus a sideways churn in its own direction per octave, at
  the genus's rate (to start, m/s: Cu 1.5, congestus 3, Cb 4, Sc 0.3, As and
  Ac 0.2, St and Ns 0), turned and scaled into each octave's own coordinates.
- Every offset wraps modulo the noise's tile (the texture repeats), so
  precision holds over hours.
- **Lean** (optional, tuning): a per-genus constant downwind shift of the
  noise by slab height (cloud_2's `CLOUD_TOP_OFFSET`), which also answers
  "the anvil does not lean" (clouds.md).

### The shader (no new fetch)

- `noiseOffset` is replaced by `mat3 uCloudSpin`: every noise coordinate is
  taken at `uCloudSpin * p` (9 FMAs); weather reads keep `p`. This covers
  `cloudDensityAt`, `cloudColumnAt`, `slabSampleDensity`, the shadow chord,
  `recipePosition`, the billows, `skyShadowLevels`, and `macroCover`, which
  read `p` before. The cirrus takes `uCirrusSpin`.
- The constant `OCTAVE_n_OFFSET`s stay; per-genus offsets
  (`uGenusMotion`, a PTA written once a frame) are added to them.

### The bakes

The light volume and the cloud shadow maps hold the two coarse octaves.

- **Shifted reads**: each keeps the spin it was baked at, and reads at
  `R_bakeᵀ R_now p` (one mat3 uniform per bake). Exact for the rigid part;
  approximate where the fixed weather slid under the clouds, and for
  octave 2's drift.
- **Re-bakes**: `wanted()` re-bakes when the spin turned past a tolerance
  since the bake (to start: `SUN_TOLERANCE`, since the field turning under a
  fixed sun is the sun turning over the field: about 520 m on a 600 km planet,
  about 50 s at 10 m/s), or octave 2 drifted past a distance. The light
  volume's bake is already spread over frames (0.3-0.4 ms each for about 32
  frames). The shadow maps redraw in one frame: measure the hitch, and spread
  it over rows if it shows.
- `field_setup.sun_visibility`'s CPU cache: the motion's time joins its key.
- The deck's tables are statistics: unchanged.

### The resolve

`reproject` takes `point - uCloudShift`: the low wind's move over the last
frame, camera-relative, in metres. Boiling and octave 2's drift are left to
the variance clamp. The high layer's motion is not reprojected (far, small on
screen).

## Will clouds pop at the weather's edges?

Not in real time, by estimate. A cloud lives while `noise + shift(p)` passes
the threshold; drifting changes only the shift, at `v · grad shift`. The
weather varies over tens of kilometres (the cube's texel is about 3.7 km on a
600 km planet): at 10 m/s a cloud crosses a 20-50 km gradient in 30-80
minutes, a real cumulus's lifetime or longer, so in a minute's watch the shift
moves 1-3 % of its range. The sharpest edges, the hand-placed discs, turn
their turrets over in 10-30 minutes. The real risk is the sliding look at
high time-lapse or from orbit.

**A throwaway spike settles it first**: drive the existing `noiseOffset` with
`wind x t` in the demo (the bakes go stale, which does not matter for the
shapes), time-lapse frames at 1x, 10x and 60x at a cumulus field's edge and
by a Cb, and measure on the CPU (`density_on_sphere`, top-down) the share of
cloud columns that appear or vanish a minute against those that only moved.
If the sliding reads badly: a slower noise wind against the macro scale, or
moving the features.

**Spike results (2026-12-02)**, cumulus on the shipped weather (600 km
planet, seed 7), 10 m/s, 200 m columns over a 40 km square; the share of
cloud columns that appeared or vanished beyond what the wind carried:

| Site | 1 min | 10 min | 30 min |
|---|---|---|---|
| Typical (flat coverage, 0.43) | 1.0 % / 0.8 % | 5.8 % / 5.2 % | 9.4 % / 8.7 % |
| The planet's steepest coverage edge | 0.8 % / 1.5 % | 1.4 % / 16 % | 1.1 % / 51 % |

No popping: at most 1.5 % a minute, and gradual. But drift alone is far too
persistent: real cumulus turn over about half their area in 10 minutes, these
5 %. So the morph (octave 2's drift) and the boiling carry the life, not the
weather's edges. On the GPU (the `noiseOffset` hack, 1x to 60x) the drift
renders as expected; the light volume baked at t = 0 shows as dark smudges
under the moved clouds after tens of minutes, which the shifted reads and
re-bakes above address.

## Verification

- `pytest -n auto`, `invoke quality` (and `pre-commit run --files` on new
  files).
- `cloud_bench.py` at `start` and `--genera`: frozen against moving t, delta
  under 0.05 ms median; the bakes' duty cycle and the shadow maps' redraw
  hitch reported.
- `motion_shots.py` with wind: lost and found cloud pixels no worse with
  `uCloudShift`.
- `terrain_shots.py` at t = 0: unchanged.
- `scripts/cloud_timelapse.py`'s frames, judged by the user: drift, boiling,
  calm stratus, forming and fading at the edges. Not on the `jupiter_rocky`
  preset.

## Left to the builder

- The spin per genus or per layer: one for the low clouds, one for the high
  layer, unless the time-lapse asks for more.
- Folding the spin per ray (`R o + s R d`) instead of per sample, only if
  measured.
- The exact rates, lean and octave 2's drift: tuned on the time-lapse with
  the user.

## Phase 1 as built (2026-12-02)

Calls made while building, beyond the above:

- **Bakes: turned charts, no shader change.** A chart lookup is
  `dot(p, axis)`, so reading a bake at the clouds' old place is reading it
  with its axes turned by `R_nowᵀ R_bake` (`motion.turn_chart_rows`). The
  readers' shaders are untouched. The shadow maps draw in one frame with the
  live motion; the light volume's card keeps the motion it started with.
- **The resolve: no shader change either.** The history's matrix is
  `translate(camera's move) · last frame`; the clouds' move over the frame,
  at the camera's column in the slab's middle, is taken off the camera's.
- **The boil's "up" is fixed** (the vertical at the winds' reference
  point): a direction varying over the sphere stretches the noise without
  bound. Far from the reference the boil leans.
- **The winds are the weather's own** (user's choice, replacing given
  defaults): the geostrophic wind aloft for the low clouds, the upper wind
  at the fastest jet's speed for the high layer, read at one point (the
  planet's reference, the genera's focus, or `CloudWind.at_deg`) and blowing
  so planet-wide. A calm at that point is a calm everywhere.
- **`PTA_*.empty_array` is not zeroed** (Panda): the motion arrays are
  filled with zeros when made. A bake read garbage motion before that.
