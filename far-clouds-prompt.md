# Prompt: far clouds as a solid surface built from the same density

## The goal

In WorldBuilder, beyond a handoff distance, clouds should stop being raymarched as a volume. Instead, draw them as a **solid surface**: a height field whose height is the depth at which the volume's own density reaches **optical depth 1**, seen from above. Shade that surface with the same lighting model the volume uses.

Near clouds stay volumetric, as today. Across the handoff, position, outline, colour and brightness must not jump.

Why:
1. **Cost.** In large scenes with heavy coverage (high altitude, the limb, orbit), the volume keeps stepping at every pixel. A height-field trace costs a small, fixed amount per pixel.
2. **Look.** The surface has relief, normals and shadows at distances where the volume has become a flat uniform slab.
3. **Reuse later.** The same approach will serve the gas giants in a later session. Do not implement gas giants. Do keep the surface code generic: it should consume a density provider through a small interface (see "Generic interface").

This is real repository work, not a trial: `src/`, tests and docs all apply.

## What exists today (survey of the code, 2026-12-20)

Read these first. Every line number may have drifted, so check before relying on one.

### Pipeline

Most of it is in `src/world_builder/clouds/march.py` (`_MarchLayer` ~1590-1832, `CloudMarch._build_layers` ~2664).

| Pass | What it does |
|---|---|
| March (`cloud_march.glsl`, `main` ~913-1301) | One pixel per block per frame (`march_block`: 4x4 / 4x2 / 2x2), cycling through the block. Writes premultiplied colour, plus aux (cloud distance in km, scene distance in km). |
| Resolve (`cloud_resolve.frag`) | Temporal resolve at full resolution, reprojected to the cloud distance. See `docs/source/clouds.md` ~1454-1503. |
| Ground shadow (`ground_shadow.frag`) | Half resolution. |
| Composite (`cloud_composite.frag`) | Writes `gl_FragDepth` at the cloud distance. Cull bin `cloud_layer`, after the sky. |

There is no culling by screen rectangle for a distant planet: every pass runs fullscreen.

### Density

There is no single function. It is a stack:
- In `cloud_field.glsl`: `getField`, `sampleNoise`, `cloudDensityAt`, `genusRecipeDensity`, and the weather and coverage functions `genusWeatherAt`, `genusCoverageAt`, `weatherHolds`.
- In `cloud_march.glsl`: `marchDensity`, `billowAt`, and `genusDensity` (~800-854).

The sky bands `uSkyBands[4]` hold up to `MAX_GENERA` = 10 genera. The high layer (cirrus family) is a single sheet crossing (`highCrossing`, ~688-747): keep it as it is.

### Far clouds today

They are still raymarched. In `genusDensity`, `detail = 1 - smoothstep(0.15, 0.6, footprint)`. Once `detail` reaches 0:
- density is the mean of the expected coverage, `-log2(1-0.92*cover)/(ext*thickness)`, with `cover = macroCover*macroThickness` (~581-636, 2 noise taps);
- there is no sun march;
- light comes from `genusFarTable` (`cloud_shading.glsl` ~166-179).

Each far sample still costs about 11 texture taps. A ray still takes at least `SEGMENT_SAMPLES` = 8 per segment, up to `2*march_steps+8`, and empty-space skipping stops at `nearReach`.

### Shading and shadows

- Shading: `cloudRadianceAt` (`cloud_shading.glsl` ~243), `cloudSunDepth`, `cloudSunAndSky`.
- Ground shadows: `planetCloudShadow` (`cloud_field.glsl` ~1854-1930) with `CloudShadowMaps`. It already falls back to the far table's mean.

### Measured cloud cost (RTX 3070, 2560x1440, HIGH)

| Where | Cloud cost |
|---|---|
| Ground | 2.2-2.8 ms |
| 1.5-10 km | 3.5-4.1 ms |
| In clouds or the tower pose | up to 4.8-6.1 ms |
| Orbit, straight down (no genera) | 1.3 ms, mostly the fixed passes |

Sources: `docs/source/frame_profile.md` ~52-71 and `docs/source/performance.md` §32, §35 and ~2623-2684. **No measurement exists for full overcast at the limb or at 10-30 km grazing views.**

### Tooling

- `scripts/cloud_bench.py`: `--uniform-coverage C`, `--passes`, `--genera`, and `--cloud-debug` bits 16/128 (step heatmaps).
- `scripts/frame_profile.py`, `scripts/perf_flights.py` (flights `high` and `skim`), `scripts/compare_shots.py`, `scripts/motion_shots.py`, `scripts/terrain_shots.py`.
- `GpuTimer` regions (`src/world_builder/perf/gpu_timer.py`).
- Cloud tests: `tests/test_clouds_*.py`, `tests/test_cloud_*.py`, and fixtures in `tests/cloud_fixtures.py`.

### Includes

Shaders are included with `#pragma include "relative/path.glsl"` and include guards. Shared GLSL lives in `src/world_builder/shaders/`.

## Is it cheaper? A qualified yes, to be proved by measurement

### Where it should save time

- **Horizon and limb views, and 10-30 km altitude views under heavy coverage.** Long grazing rays cross the slab, and every far sample is evaluated with no empty-space skip.
- **The surface cost does not depend on path length or slab thickness:** a few safe steps over a cheap bound, about 8 bisection steps, then a fixed shading cost.

### Where it will not

- **Near and overcast views from below or inside the clouds:** the near cloudy samples carry that cost, and they stay volumetric.
- **Straight-down orbit:** the march takes about 5 steps per ray there, and the fixed resolve, ground and composite passes dominate.
- **Opaque cover:** the volume already exits early at `OPAQUE` 0.04.

### The trap: a naive surface can be as expensive as the march

The gas giant trial's surface costs about 17-25 full field evaluations per pixel at full resolution:

| Part | Evaluations |
|---|---|
| Bisection | 8 |
| Hit | 1 |
| Normal | 2 |
| Ambient occlusion | 1 |
| Shadow taps | 5 |
| Trace steps | several |

To win:
- Evaluate the surface with the **far** density (macro cover, no fine noise).
- Keep shading taps minimal: the far table instead of shadow marches, and normals from the same cheap field.
- Make the trace's upper bound cheap. The `uCloudTops` cube (64 texels per face) is a natural candidate.

**The first step of the work is a baseline measurement.** Add poses at full overcast (`--uniform-coverage 0.9`, also 0.6) for:
- the limb from orbit;
- 3 radii;
- 20 km grazing (pitch about -5°);
- 10 km;
- the ground.

Record the current cloud cost per pass. The feature must beat this baseline at grazing and limb poses, and must not be slower anywhere beyond noise. Warm the shader cache: run twice after GLSL edits.

## Reference implementation: the gas giant trial (read-only, untracked)

Read these files, but do not change or stage them:
- `/home/joe/development/WorldBuilder/trials/gas_giant_solid_surface/shaders/`, split into `common`, `air`, `giant_field`, `lighting`, `volume` and `surface` `.glsl`;
- the assembly in `/home/joe/development/WorldBuilder/trials/gas_giant_solid_surface/demo_gas_giant.py` (`frag()`, `SHADER_MODULES`).

They are untracked. If you work in a worktree, read them from that absolute path.

### What to take from it

**The field interface** (`giant_field.glsl`):
- `fieldColumn(n, p, fp, detail)`: per-column data.
- `fieldDensity(column, p, h, fp, maxOct)`: extinction per layer.
- `fieldTop(column, fp, out layers)`: the optical-depth-1 height plus layer weights.
- `fieldEnvelope(n, fp)`: a cheap upper bound for the trace.
- `fieldAlbedo`.
- Constants `FIELD_TOP_MIN`, `FIELD_TOP_MAX`, `FIELD_SLOPE`.

**The optical-depth-1 height in closed form.** Each layer has a soft top (extinction rising linearly over a ramp) and is constant below it:
- `layerTau1` returns that height, and the layer's total optical depth.
- `overlay` stacks the layers from the bottom up. A layer whose total optical depth is below 1 acts as a veil, blending by its optical depth instead of being opaque.
- In the game, broken coverage and thin genera need this: the surface must output **transmittance, not just a hit**, so that the ground, or a lower layer, shows through holes and thin cloud.

**The trace** (`surface.glsl`):
- Safe steps `1.6*gap/(vz+FIELD_SLOPE)` over the envelope, over-relaxed and repaired by bisection.
- Below the envelope, steps over the exact `fieldTop`.
- 8 bisection steps.

**Float precision.** At a ray length of 2^18 km, float32 spacing is 0.03 km. `tEnd - 0.01` rounds to `tEnd`, the last test is skipped, and the planet disappears from a few radii away; this happened in the trial.
- Never clamp with a small margin.
- When the next step would pass the end, set `t = tEnd` and flag it as the last test.

**Level of detail by footprint.** Each noise octave fades toward its mean by `footprint/period`. The surface and the volume must use **the same footprint and the same fade** at the handoff, or they disagree.

**Normals.** Use central differences of `fieldTop`, with a stencil at least as wide as the noise texture's texel. Trilinear interpolation's slope kinks otherwise show as a fine grid.

**Lighting** (`lighting.glsl`):
- `surfaceSunShare(N, d) = μs/(μs+μv)`: the single-scattering share of a semi-infinite slab.
- `cloudLight`: shared by the volume and the surface.

**Handoff and debugging** (`volume.glsl`, `surface.glsl`):
- The volume fades out over `uVolFar` (x to y) and the surface fades in.
- The `DEBUG_SEAM` view colours each pixel by the difference between the volume's optical-depth-1 distance and the surface's hit distance, converted to vertical km. In the trial they agree within about 1 km.
- Build the same debug view here.

**Look.** Periodic relief patterns show immediately; use irregular, patchy noise. Billow shapes (rounded tops, creased lanes) read as cloud. Pits read as sand.

## Generic interface

Put the far-surface trace and shading in its own GLSL module (for example `clouds/shaders/cloud_surface.glsl`). It calls a small set of provider functions, implemented here by the rocky-planet cloud field:

| Provider function | Returns |
|---|---|
| A cheap upper bound | The tops' bound, as in `fieldEnvelope` |
| The optical-depth-1 height and total optical depth at a footprint | As in `fieldTop` and `layerTau1` |
| Albedo and layer weights | — |
| Far lighting terms | The far table |

A gas giant field must be able to implement the same functions later without touching the surface module. Keep provider-specific constants (slab bounds, slope bound) behind macros or uniforms the provider defines.

## Design questions to settle yourself, and write down

1. **Where the surface runs.**
   - Option A: inside `cloud_march.glsl`, where the march's last segments beyond the handoff are replaced by the surface trace. It inherits the block cycling, the temporal resolve, the aux distance and the composite for free. It is likely the simplest first version.
   - Option B: a separate pass at full resolution. It gives sharper edges but needs its own composite with depth.
   - Pick one, say why, and measure it.
2. **The handoff distance.** Make it footprint-based (where `detail` reaches 0 is a natural candidate), not a fixed number of km. Use a crossfade band.
3. **Multiple genera and bands.** Choose between one surface per band and one combined surface with layer overlay. The high sheet stays a crossing.
4. **Partial coverage.** Combine the opaque surface, veils and holes, and work out what the aux distance and `gl_FragDepth` should be for a veil.
5. **Ground shadows.** Should `planetCloudShadow`'s far path read the same `fieldTop` or optical-depth-1 data, so that shadows match the surface?
6. **Night side, eclipses, rings and lightning flashes.** Far clouds must still receive `cloudSunAndSky`'s terms.

## Acceptance

- **Seam.** The seam debug view is near zero across the handoff band at about 1 km, 10 km and 20 km altitude.
- **No jump.** Motion shots crossing the handoff distance, and `compare_shots`, show no jump in position, outline or brightness. Compare against today's look at the same poses.
- **Performance.** Cloud GPU cost at the baseline poses is lower at grazing and limb poses with heavy coverage, and not higher beyond noise elsewhere, including the ground, inside clouds and every quality preset. Report a table before and after, per pass. The target for the whole game is more than 160 FPS at 2560x1440 on an RTX 3070.
- **Robustness.** The planet stays whole from 1 to 5+ radii (float precision). No NaNs.
- **Tests.**
  - New tests for the optical-depth-1 closed form against numeric integration of the far density profile.
  - A test that veil transmittance tends to 1 at zero cover and to 0 when opaque.
  - A test that the trace's bound holds (the envelope ≥ `fieldTop`).
  - The cloud test suites stay green.

## How the user works (these override generic defaults)

- **Never commit or push.** The user commits.
- **Worktree.**  work in a worktree `../WorldBuilder-far-clouds`. on branch ` 97-cloud-cost-in-heavy-coverage-scenes` 
- **Before reporting:** `pytest -n 4` (do not use `-n auto`: it runs out of memory) and `invoke quality` must both pass. `invoke quality` skips untracked files, so also run `pre-commit run --files` on new files.
- **Changelog.** Update `CHANGELOG.md` `[Unreleased]` at the end of each plan task.
- **Run to the end.** Run the plan to the end and report once. Stop only for answers that only the user can give.
- **GPU work.** Benchmarks and offscreen shots need no warning. Run them twice after GLSL edits, because the first run recompiles in the driver. CPU timings are noisy (about ±12 %).
- **Remove the `jupiter_rocky` preset**everywhere :  it runs out of memory.
- **Python.** Use `/home/joe/development/SpaceFlight/.venv` with `PYTHONPATH=src`.
- **Docs.** Document the design and the measurements in `docs/source/clouds.md` and `docs/source/performance.md`, matching the existing sections.
