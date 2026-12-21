# Frame profile (WorldBuilder only)

Where a frame's time goes in WorldBuilder's own scenes, per part, and the biggest
culprits, as the reference the atmosphere's tables and the clouds' light
volume were measured against. SpaceFlight's frame (its draw of the
ships, its bots) is out of scope here: see [the performance
backlog](performance_backlog.md) for it.

A newer profile, per part on the GPU (PStats' GPU timers, after the light
volume, the god rays and genera by default), is in
[performance.md §32](performance.md), with the levers taken since (§33-35).
`frame_profile.py --at LAT LON ALT HEADING PITCH` (repeatable) adds the
demo's printed camera lines as poses (`at1`, `at2`...).

## How it was measured

- RTX 3070, 2560 x 1440 (and 1280 x 720), HIGH, the raymarched clouds, offscreen,
  GPU at P0; VS Code running (nothing else). November 2026, after
  [performance.md §24](performance.md) (one march over both ranges, 4 x 2 at HIGH,
  half-resolution depth passes, the second order of scattering, curled billows).
- `scripts/frame_profile.py`: at each of `terrain_shots.py`'s poses, settled, 80
  GPU-synced frames (a one-pixel read back after each step):
  - **frame**, **p95**: the median frame and its 95th percentile, everything shown;
  - **step**: the median of `taskMgr.step()` alone, before the GPU sync: the CPU's
    part (cull, draw and submission, the demo's update);
  - each part's cost: the median frame with it shown less with it off;
    **terrain** includes the near sea (drawn by the terrain's shader) and the
    terrain's own per-pixel atmosphere;
  - **atmo**: the per-pixel atmosphere's share (sky, terrain, sea, models), from
    its samples at 8 against 2, scaled linearly to all 8.
  Parts overlap (atmo is inside terrain and sky), and a part's cost includes its
  CPU's when the frame is CPU-bound. Run to run: 0.3-0.5 ms.
- **Serialized against pipelined.** The read back after each step makes the
  GPU finish before the next step starts, so the default mode's frame is the
  CPU's step *plus* the GPU's frame (11 ms at `ground` in November 2026, where
  the game ran at 6.2). It ranks GPU parts against each other. A game's frame
  overlaps the two and takes the slower: `--pipelined` times that (400 free
  steps, then 100 synced ones for **step**). A frame close to its step is
  CPU-bound; one above it, GPU-bound. `--terrain-passes` adds the terrain's
  cost in each camera pass (`t_view`, `t_refl`, `t_clouds`; before the
  reversed camera, `t_near`, `t_far`, `t_cldnear`, `t_cldfar`); **asteroids** is the fields' per-frame update. Run to run,
  pipelined: 0.1-0.15 ms. Measurements: [performance.md §38](performance.md).
- `scripts/flight_bench.py --flight low --trace`: the CPU's parts in flight.

## The frame, per pose (2560 x 1440, HIGH)

| Pose | frame | p95 | step (CPU) | terrain | sea refl. | sky | clouds | cirrus | models | atmo |
|---|---|---|---|---|---|---|---|---|---|---|
| ground | 7.26 | 9.19 | 3.64 | 2.72 | 0.78 | 0.50 | 2.17 | 0.24 | 0.07 | 0.64 |
| coast | 7.64 | 11.02 | 3.59 | 3.03 | 0.91 | 0.57 | 2.36 | 0.22 | 0.04 | 1.12 |
| ground_up | 7.05 | 7.73 | 3.86 | 2.06 | 0.90 | 0.89 | 2.74 | 0.26 | -0.06 | 0.78 |
| in_clouds | 8.06 | 13.77 | 3.46 | 2.67 | 1.02 | 0.79 | 3.11 | 0.28 | 0.03 | 1.20 |
| clouds_low | 7.33 | 9.31 | 3.86 | 2.88 | 0.87 | 0.13 | 1.82 | 0.30 | 0.01 | 1.16 |
| sunset | 7.98 | 9.82 | 4.00 | 3.55 | 1.06 | 0.57 | 2.22 | 0.22 | 0.06 | 0.40 |
| high (20 km) | 5.74 | 5.96 | 2.36 | 2.08 | 0.00 | 0.24 | 1.52 | 0.07 | 0.02 | 1.06 |
| ball_noon | 7.27 | 9.26 | 3.66 | 2.73 | 0.77 | 0.48 | 2.18 | 0.23 | 0.06 | 0.63 |
| orbit | 3.31 | 3.37 | 2.05 | 0.47 | 0.00 | 0.20 | 1.31 | 0.69 | 0.05 | 0.23 |

With genera:

| Pose | frame | p95 | step | terrain | sea refl. | sky | clouds | cirrus | atmo |
|---|---|---|---|---|---|---|---|---|---|
| ground_up | 7.83 | 8.39 | 3.46 | 1.70 | 0.71 | 0.80 | 3.63 | 0.18 | 0.72 |
| in_clouds | 10.12 | 15.93 | 3.51 | 2.98 | 1.05 | 0.78 | 4.80 | 0.28 | 1.18 |
| clouds_low | 9.48 | 15.17 | 3.90 | 3.39 | 0.73 | 0.01 | 3.53 | 0.18 | 1.01 |
| sunset | 8.77 | 14.51 | 4.04 | 3.82 | 1.08 | 0.55 | 2.59 | 0.21 | 0.38 |
| high | 7.14 | 7.87 | 2.38 | 2.45 | -0.03 | 0.21 | 2.49 | 0.06 | 1.06 |

With a ring (orbit / high): frame 5.75 / 7.25 ms (2.4 / 1.5 ms over the same poses
without it); the ring's own cost was not split out.

At 1280 x 720 the same poses take 4.8-5.4 ms (orbit 2.7, high 3.8) with the same
CPU step (3.5-4.0 ms): **at 2560 x 1440 the frame is GPU-bound** by 3-4 ms, at
720p nearly CPU-bound. The per-part costs at 720p (terrain 1.8-2.5, clouds
1.0-1.6, sea reflection 0.6-0.8 ms) are largely their CPU's (cull, draw).

In flight (the low flight, 2560 x 1440): mean 6.8 ms, median 6.3, p95 11.3, max
31.5. In the slowest 5 % of frames `renderFrame` takes 7.7 ms (3.5 median) and
`Terrain._select` 1.3 (0.24 median); the demo's `_fly` 0.7, a gen-1 GC 0.3,
`Terrain._upload` 0.5.

## The culprits, ranked

The budget is 6.25 ms (160 fps). At 2560 x 1440, HIGH, the plain poses run 7.0-8.1
ms, with genera 7.8-10.1:

1. **The terrain: 2.1-3.8 ms** (with the near sea and its per-pixel atmosphere),
   about 1.5-2.5 ms of it the CPU's at 720p. Its atmosphere is part B's; its
   draws (per chunk) are in performance_backlog.md ("Panda's per-draw cost").
2. **The clouds: 1.5-3.1 ms, with genera 2.5-4.8.** Within it, **the second order
   of scattering costs 0.7-0.85 ms with genera** (in_clouds 9.72 / 9.86 ms
   compiled out against 10.62 / 10.70 in; clouds_low 9.11 / 9.16 against 9.78 /
   9.86): far more than cloud_bench showed (~0), with the same table fetch in both,
   so it is the cloudy samples' extra work (register pressure, occupancy) rather
   than its arithmetic. Options: drop it at HIGH (keep at ULTRA), or take it from
   the light volume (part C) where the march reads one value for both orders.
3. **The CPU: 3.5-4.0 ms a frame** (2.0-2.4 from orbit and 20 km): Panda's cull
   and draw (`renderFrame` 3.5 ms median in flight, 7.7 in slow frames) and the
   demo's update. Not the limit at 1440p, the floor below which GPU work buys
   nothing.
4. **The per-pixel atmosphere: 0.4-1.2 ms** (sky, terrain, sea, models; most from
   20 km and in clouds). Part B's tables aim at <= 0.5 ms with their bakes: a gain
   of up to ~0.7 ms, and real multiple scattering.
5. **The sea's reflection: 0.8-1.1 ms** wherever the sea is near (it draws the
   scene again: performance_backlog.md's "sea reflection's reach").
6. **The p95 spikes: 9-16 ms against 7-10 median** at still poses (in_clouds 13.8,
   genera 15-16): periodic work in a still view (not the cloud bakes, which are
   change-driven; candidates: the terrain's selection and uploads, the GC, the
   shadows' re-bakes). Not traced yet; `flight_bench --trace` sees the same in
   flight (`Terrain._select` +1.1 ms, gen-1 GC +0.3).
7. **The sky: 0.1-0.9 ms; the cirrus 0.2-0.3 (0.7 from orbit); models ~0.**

So at HIGH, 1440p, a plain scene needs 1-2 ms off and a genera scene 2.5-4 to
reach 160 fps: the clouds' second order (0.7-0.85 with genera), the atmosphere's
tables (up to ~0.7), and the terrain's draw cost are the levers in that order of
certainty.

## The clouds from 100 km to a radius away (2026-12-20)

What the march spends on the clouds between 100 km and about a planet's
radius (600 km) away, where a 2 km cumulus feature still spans more than a
pixel and the march draws it in full detail. Measured to decide whether
drawing them as opaque lit blobs would pay. The conclusion is in
[performance.md §48](performance.md).

    python scripts/frame_profile.py --offscreen --mid --parts clouds \
        --cloud-debug 65536 262144 131072 --gpu-passes --frames 60 \
        --quality high [--uniform-coverage 0.9]

(The bits 65536, 262144 and 131072 were temporary and have been removed since;
they are in commit `d22eefd`.)

- RTX 3070, 2560 x 1440, offscreen, the solar system's home planet in the
  demo_world scene (terrain and sea drawn), sun at 210/35, the game clock at 0.
  Two runs each; they agree within 0.05 ms except where noted. The table is
  the second run.
- Poses (`MID_POSES`) over the home point, heading −120°: **graze10**,
  **graze20**, **graze30** (10, 20, 30 km up, pitch −5°; the horizon 110 to
  190 km away); **limb** (a radius up, pitch −60°); **radii3** (3 radii up,
  pitch −70°); **ground** and **in_clouds** as controls (nothing in view past
  100 km).
- `--uniform-coverage 0.9` gives the home planet's low and middle clouds that
  coverage everywhere (`tools.uniform_cover_world`: no pressure systems,
  pins, climate or mesoscale texture). "default" is the world's own weather.
- Columns: the GPU time of the `cloud_march` pass, ms (median frame), as
  today and with the measurement bits (`uCloudDebug`, temporary):
  - **one light**, bit 65536: past 100 km, the same density, steps and alpha,
    but the light held from the sample where the ray's opacity reaches 0.6
    and reused after it;
  - **opaque**, bit 262144: the same, and the pixel opaque and the ray ended
    there;
  - **none**, bit 131072: no clouds past 100 km (the most any change of that
    range can save; the cirrus sheet stays).
- The resolve (0.3-0.6 ms at HIGH, 0.5-1.0 at ULTRA) and the ground shadow
  (0.1-0.3 ms) do not depend on the range and did not change with any bit;
  the light volume and the cloud shadow maps did not re-bake at these still
  poses.

| Preset | Coverage | Pose | march | one light | opaque | none |
|---|---|---|---|---|---|---|
| HIGH | default | graze10 | 1.19 | 1.16 | 1.18 | 1.19 |
| HIGH | default | graze20 | 1.84 | 1.99 | 1.98 | 1.14 |
| HIGH | default | graze30 | 2.08 | 2.04 | 1.86 | 0.74 |
| HIGH | default | limb | 0.93 | 0.91 | 0.85 | 0.29 |
| HIGH | default | radii3 | 0.62 | 0.60 | 0.56 | 0.24 |
| HIGH | default | ground | 1.37 | 1.38 | 1.37 | 1.36 |
| HIGH | default | in_clouds | 0.93 | 0.93 | 0.93 | 0.93 |
| HIGH | 0.9 | graze10 | 1.10 | 1.10 | 1.10 | 1.07 |
| HIGH | 0.9 | graze20 | 1.56 | 1.57 | 1.57 | 1.25 |
| HIGH | 0.9 | graze30 | 1.58 | 1.56 | 1.56 | 0.79 |
| HIGH | 0.9 | limb | 0.61 | 0.57 | 0.50 | 0.27 |
| HIGH | 0.9 | radii3 | 0.45 | 0.43 | 0.39 | 0.24 |
| HIGH | 0.9 | ground | 1.11 | 1.11 | 1.11 | 1.11 |
| HIGH | 0.9 | in_clouds | 1.02 | 1.01 | 1.01 | 1.02 |
| ULTRA | default | graze10 | 4.35 | 4.36 | 4.20 | 4.20 |
| ULTRA | default | graze20 | 5.33 | 5.24 | 5.25 | 4.21 |
| ULTRA | default | graze30 | 4.59 | 4.76 | 4.77 | 2.21 |
| ULTRA | default | limb | 3.71 | 3.44 | 3.48 | 0.70 |
| ULTRA | default | radii3 | 1.32 | 1.30 | 1.26 | 0.56 |
| ULTRA | 0.9 | graze20 | 4.51 | 4.51 | 4.52 | 4.19 |
| ULTRA | 0.9 | graze30 | 3.23 | 3.22 | 3.24 | 2.32 |
| ULTRA | 0.9 | limb | 2.53 | 2.09 | 1.85 | 0.67 |
| ULTRA | 0.9 | radii3 | 0.96 | 0.91 | 0.83 | 0.56 |
| MID | default | graze30 | 1.28 | 1.24 | 1.15 | 0.58 |
| MID | 0.9 | graze30 | 0.83 | 0.75 | 0.66 | 0.47 |
| LOW | default | graze20 | 0.63 | 0.59 | 0.53 | 0.43 |
| LOW | default | limb | 0.34 | 0.34 | 0.33 | 0.12 |

At HIGH graze20, "one light" was 0.13-0.15 ms *slower* than the march in both
runs, and "opaque" in one of the two: the held light's branch costs about what
it saves there (the rays reach an opacity of 0.6 late, if at all, and the
pixels of a block diverge).

## The clouds' light noise at the user's pose (2026-12-20)

The mottled "orange-peel" texture and the contour-like lines on a cloud deck,
measured by `scripts/cloud_noise.py` (its docstring has the measures) at the
pose where the user saw them:

    python scripts/cloud_noise.py --body planet --start-lat 20.91 \
        --start-lon 30.4 --start-alt 30000 --start-heading -120 \
        --start-pitch -5 --at 18.76235 33.83702 6326 -97.3 -4.8 \
        --quality high --offscreen [--time-scale 1]

RTX 3070, 2560 x 1440, offscreen, HIGH; 8-bit levels over the cloud pixels
(61 % of the image); two runs each, the second's numbers.

| Clock | still_noise | still_flicker | turn_noise | mean_lum |
|---|---|---|---|---|
| frozen (baseline) | 1.249 | 1.047 | 1.914 | 203.14 |
| live, x1 (baseline) | 1.546 | 1.054 | 1.851 | 203.34 |

The two runs agree within 0.02 frozen and 0.04 live. The light noise
work's gates (performance.md §49) compared against these rows.

## The far march's parts (2026-12-21)

What the march spends its time on at the mid-range poses, by switching parts
off (`uCloudDebug`): **no light** (256: no lighting at all), **2 oct** (4: the
field's two coarsest octaves only), **no skip** (32768: no empty-space
skipping). The cheaper far-clouds work (performance.md §50) argued from it.

    python scripts/frame_profile.py --offscreen --mid --parts clouds --gpu-passes \
        --cloud-debug 256 4 32768 --frames 60 --quality high [--uniform-coverage 0.9]

RTX 3070, 2560 x 1440, offscreen; the `cloud_march` pass's GPU time, ms, the
second of two runs (they agree within 0.05 ms).

| Pose | HIGH | no light | 2 oct | no skip | ULTRA | no light | 2 oct | no skip |
|---|---|---|---|---|---|---|---|---|
| graze10 | 1.22 | 0.97 | 1.19 | 3.04 | 4.11 | 3.12 | 3.95 | 11.71 |
| graze20 | 2.08 | 1.41 | 2.03 | 2.45 | 5.12 | 3.97 | 4.94 | 7.09 |
| graze30 | 2.13 | 1.31 | 2.10 | 2.64 | 4.39 | 3.22 | 4.28 | 5.55 |
| limb | 1.01 | 0.88 | 1.00 | 1.04 | 3.86 | 2.42 | 3.81 | 3.94 |
| radii3 | 0.68 | 0.61 | 0.68 | 0.68 | 1.49 | 1.34 | 1.48 | 1.48 |
| ground | 1.38 | 1.17 | 1.36 | 1.39 | 4.97 | 4.24 | 4.83 | 5.02 |
| in_clouds | 0.86 | 0.63 | 0.84 | 0.85 | 2.63 | 1.91 | 2.60 | 2.58 |

With `--uniform-coverage 0.9`:

| Pose | HIGH | no light | 2 oct | no skip | ULTRA | no light | 2 oct | no skip |
|---|---|---|---|---|---|---|---|---|
| graze10 | 1.13 | 0.90 | 1.11 | 2.06 | 3.62 | 2.99 | 3.54 | 7.78 |
| graze20 | 1.58 | 1.30 | 1.55 | 1.69 | 4.54 | 3.89 | 4.40 | 5.17 |
| graze30 | 1.60 | 1.09 | 1.57 | 1.70 | 3.26 | 2.85 | 3.19 | 3.58 |
| limb | 0.63 | 0.52 | 0.62 | 0.63 | 2.52 | 1.55 | 2.48 | 2.52 |
| radii3 | 0.46 | 0.41 | 0.47 | 0.46 | 0.98 | 0.89 | 0.99 | 0.98 |
| ground | 1.10 | 0.70 | 1.06 | 1.08 | 3.57 | 2.18 | 3.38 | 3.47 |
| in_clouds | 1.01 | 0.66 | 0.97 | 0.99 | 3.19 | 2.02 | 3.05 | 3.11 |

The steps (`terrain_shots.py --cloud-debug 128`, HIGH, the world's weather,
sun 210/35): the share of a pixel's steps in clear air, averaged over the
pixels the march runs for, and the steps against the budget.

| Pose | clear-air share | steps / budget |
|---|---|---|
| graze20 | 57 % | 0.41 |
| graze30 | 50 % | 0.34 |
| limb | 46 % | 0.18 |

## The light's parts (2026-12-21)

What each part of the clouds' light costs in the march: `frame_profile.py
--offscreen --mid --pose graze20 graze30 limb ground in_clouds --parts clouds
--gpu-passes --frames 60 --cloud-debug 256 1 2 1024 512 2048`, the new
presets (§51), the second of two runs, ms of `cloud_march`. Each column is
what the march saves with the bit: **light** 256 (all of it), **sun depth** 1
(the volume's reads and the local steps; the far table everywhere instead),
**local steps** 2, **window** 1024 (the window's far read), **maps** 512 (the
shadow maps instead of the volume: negative, they cost more), **fade** 2048.

| Pose | march | light | sun depth | local steps | window | maps | fade |
|---|---|---|---|---|---|---|---|
| HIGH graze20 | 2.45 | 0.83 | 0.71 | -0.01 | 0.20 | -0.06 | 0.01 |
| HIGH graze30 | 2.13 | 0.83 | 0.72 | -0.01 | 0.14 | -0.01 | -0.02 |
| HIGH limb | 0.94 | 0.13 | 0.05 | 0.01 | 0.02 | -0.05 | 0.00 |
| HIGH ground | 1.64 | 0.24 | 0.19 | 0.08 | 0.05 | +0.03 | 0.00 |
| HIGH in_clouds | 0.87 | 0.25 | 0.17 | 0.07 | 0.04 | +0.04 | 0.00 |
| ULTRA graze20 | 3.34 | 0.92 | 0.82 | 0.07 | 0.15 | -0.25 | 0.03 |
| ULTRA graze30 | 3.11 | 1.13 | 1.01 | 0.00 | 0.19 | -0.35 | 0.02 |
| ULTRA limb | 1.86 | 0.56 | 0.45 | 0.01 | 0.08 | -0.03 | 0.00 |
| ULTRA ground | 3.02 | 0.43 | 0.34 | 0.13 | 0.08 | +0.03 | 0.01 |
| ULTRA in_clouds | 1.40 | 0.39 | 0.24 | 0.09 | 0.06 | +0.07 | 0.00 |

The sun depth is most of the light (0.7 of 0.8 ms at HIGH's graze poses,
1.0 of 1.1 at ULTRA's), and of it the window's read 0.13-0.22; the local
steps only count near (ground, in_clouds: 0.07-0.13), as they stop at
footprint 0.04. The shading's arithmetic (light less sun depth: phase,
powder, far table, sky) is 0.1 ms.

## The terminator in view: dusk20 (2026-12-21)

`dusk20` is `graze20` (20 km up over the home point, heading −120°, pitch
−5°) with the sun on the horizon ahead (`SUNS`: azimuth 240, elevation 0),
so the terminator crosses the view: the one pose where the clouds' light is
taken again by the sun's cosine (`lightStale`, performance.md §54). The
other poses' sun (35°) is outside that band, so they do not time it.
`frame_profile.py --offscreen --mid --pose graze20 graze30 limb ground
in_clouds dusk20 --parts clouds --gpu-passes`, two runs, the second; ms of
`cloud_march`, before → after the terminator refresh:

| Preset | dusk20 | the five others |
|---|---|---|
| LOW | 0.60 → 0.68 | within ±0.04 |
| MID | 1.13 → 1.25 | within ±0.04 |
| HIGH | 2.91 → 3.15 | within ±0.04 |
| ULTRA | 3.73 → 3.87 | within ±0.04 |

The first run after the GLSL edit read up to 2.1 ms at LOW graze20: the
driver's recompile, gone in the second.
