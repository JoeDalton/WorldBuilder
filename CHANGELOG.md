# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added
- **The far-planet cloud tiers measured, and a handover's spike split** (plan: far-planet cloud tiers, task 6; [performance.md §55](docs/source/performance.md), [frame_profile.md](docs/source/frame_profile.md), [clouds.md](docs/source/clouds.md#far-planets-the-deck-tier)):
  - before → after at 2560 x 1440 (the plan's base commit against now): per far body about 100 MB of video memory at LOW, 105 at MID, 260 at HIGH and 490 at ULTRA; HIGH with the planet near 9.08 → 8.27 ms and 2539 → 2004 MB, from the moon 4.35 → 2.41 ms and 2555 → 1789 MB; ULTRA 13.77 → 12.55 ms and 4383 → 3375 MB, from the moon 5.28 → 2.83 ms and 4419 → 2978 MB. The whole frame at LOW from a far pose: 1,130 MB (37 % of a 3 GB card, 28 % of a 4 GB one; was 1,430);
  - **the handover is the footprint fade, as planned**: the knobs were ordered wrongly (`march_warm` 0.45 under the fade, so a body was released at 0.54, before the fade started, and the handover was a 24-frame cross-fade in time where the march and the decks differ most). Now `deck_fade_start < deck_fade_end < march_warm` (0.6, 1.0, 1.3; ranges 0.3-0.9, 0.95-1.25, 1.3-4.0, disjoint): a body is taken under 1.3, its march warmed while its decks still draw alone, shown at fade 1, handed over through the fade 1.0 → 0.6, and released past 1.56, the decks alone since 1.0. The price: the near body keeps its march out to about 8,150 km over the home planet at 2560 x 1440, HIGH (5,800 km at LOW and MID, whose march pixel is coarser: the footprint is the march's pixel, the view's times sqrt(`march_block`));
  - going near no longer makes the shadow maps, the light volume and the march's first warm-up stages in one frame (8.25 ms against the flight's p95 of 5.0 at HIGH): the maps one frame, the light volume the next, then the warm-up (`PlanetClouds` now spreads them; 3.4, 3.3 and 5.9 ms);
  - `perf_flights.py`'s `handover` flight (`TransferFlight`): from 300 km over the home planet to the moon and back in 20 s, looking at the planet, both handovers in view; `perf_sweep.py` flies it with the others;
  - `frame_profile.py`: `vram_mb` lets go of the GPU timer's regions before reading (they kept freed passes alive), and `free:<body>` leaves a body the tiers made far freed;
  - the +59 MiB left after a few `set_tier` cycles is the driver's pool: Panda's prepared textures, buffers and shaders are the same after every cycle;
  - backlog: the seam's look gap and the decks seen from below during a teleport (both accepted by the user), the lightning cut before the fade ends, the near planet's clouds in a secondary camera, gas giants, the terrain's mountain shadow map for far bodies, an impostor for far decks, and Python's collector at a handover.
- **What a far planet still shows, checked** (plan: far-planet cloud tiers, task 5):
  - `terrain_shots.py --cloud-tier near|far [--cloud-tier-body NAME]`: force a body's clouds (default the home planet's) near or far for the shots (`World.force_cloud_tier`);
  - a far body's storms neither flash nor strike: its decks have no flash pass, and at 1600 x 900 a body went far from about 1.8 Mm with task 4's thresholds, inside lightning's 2 Mm reach (about 5 Mm since task 6), so bolts were struck without their cloud's glow (`PlanetClouds` quiets its lightning while far);
  - measured at 2560 x 1440, HIGH: the terrain's per-pixel cloud shadow on a far body costs 0.01 ms (from the moon) to 0.09 ms (the planet just past the fade, 0.16 ms at 1600 x 900), 2.9 ms at the ground during a teleport's warm-up (about 30 frames, while loading);
  - the march and the decks across the fade band (footprint 0.8) differ in look: 7.9 % of pixels more than 4 levels off (the decks sharper, bluer at the limb, duller at the terminator): accepted as is by the user (BACKLOG).
- **The game runs the cloud tiers: one cloudy body near, the others drawn with their decks** (plan: far-planet cloud tiers, task 4; [clouds.md](docs/source/clouds.md#near-and-far-the-march-or-the-decks)):
  - each frame `World.update` picks the near body by its clouds' footprint (`TierChooser`, its 2 s hold on real frame time so it runs with the game clock frozen or paused, and only between two bodies in range: leaving past the hysteresis and taking a body when none is near are immediate, so a teleport is never held; with `CloudSettings.march_warm` live); only that body runs the cloud raymarch, its light volume and its cloud shadow maps. The others fade to their decks, then free those: per far body at 2560 x 1440, about 100 MB of video memory at LOW and MID, 260 MB at HIGH and 490 MB at ULTRA (measured in task 6);
  - what a player sees: far planets' clouds look as before (the decks draw the same flat field the march draws that far). Flying to another body, its decks stay up until its march is built, then cross-fade into it. A teleport (`--body ice`) shows the decks for a few frames, and `World.loading` stays true meanwhile;
  - the quality menu and a resize no longer bring back a far body's buffers: `World.set_settings` hands the new shadow sizes to `PlanetClouds.set_shadow_sizes`, which makes them only for the near body;
  - `World.force_cloud_tier(body, near)`: force a body near (the others far) or far, at once, `None` for the automatic choice (for shots and benchmarks); a body without clouds raises `ValueError`;
  - without a depth camera (no window, headless tools) the clouds are not managed, as before;
  - `PlanetClouds.warming`: near but not yet shown. Latched: new shadow sizes while near rebuild the light volume and maps without fading the shown march out to its decks or making the world load again.
- **A planet's clouds switch tiers: the march near, the decks far** (plan: far-planet cloud tiers, task 3; [clouds.md](docs/source/clouds.md#near-and-far-the-march-or-the-decks)):
  - `PlanetClouds.set_tier(near)`, with `tier` and `ready`. Far, the decks fade in, then one thing is freed a frame: the march's passes, the light volume, the cloud shadow maps. Near, those are made again and the passes are built over frames (`CloudMarch.warm`). The decks draw alone until `ready`.
  - `PlanetClouds.adopt(light, maps)` and `set_shadow_sizes(light_tile, map_size)`: World's body still owns the light volume and the maps. Their sizes are applied while near and kept while far.
  - `CloudMarch.set_deck_fade(fade)`: `uMarchFade` on the composite and `uDeckFade` on the view's decks, which are copies of the reflection's decks drawn by the view alone. They go in `LAYER_BIN` at the body's order, before its composite (`passes.ORDER_STRIDE`).
  - `PlanetClouds.footprint(camera)` and `CloudMarch.feature`.
  - Wired to World in task 4 (above).
- **`clouds/tiers.py`: the far-planet cloud tiers' pure logic** (plan: far-planet cloud tiers, task 2): `slab_footprint` (the clouds' footprint at the slab's nearest point), `deck_fade` (smoothstep from march to deck) and `TierChooser` (the near body, with hysteresis 1.2 and a 2 s hold); the live knobs `CloudSettings.deck_fade_start` (0.6, 0.3-0.9), `deck_fade_end` (1.0, 0.95-1.25) and `march_warm` (1.3, 1.3-4.0), validated as `deck_fade_start < deck_fade_end < march_warm` (task 6's order: the march warms past the fade's end), the same at every preset. Not wired to the world yet.
- **`scripts/frame_profile.py --space` and `--vram`: the far bodies' clouds measured** (plan: far-planet cloud tiers, task 1; [frame_profile.md](docs/source/frame_profile.md)):
  - `--space`: the poses over several bodies (`SPACE_POSES`: `moon_planet`, `between`, `ice_orbit`, `planet_orbit`, each aimed with the new `tools.look_at`) and the controls `ground` and `graze20` by default; parts `clouds:<body>` (one body's clouds hidden) and `free:<body>` (its march detached, light volume and cloud shadow maps freed, then put back) per cloudy body;
  - `--vram`: the column `vram_mb`, the video memory in use (`GpuTimer.read_vram`, NVIDIA only, `n/a` elsewhere), and `mb:free:<body>` per `free:` part, the memory that part gives back;
  - `cpu:free:<body>`: the CPU's share (the step's difference) of each `free:` part;
  - measured at 2560 x 1440: a far body's march and maps hold 66 MB at LOW and MID, 168 MB at HIGH and 305 MB at ULTRA (an undercount under the leak fixed below: 100, 105, 260 and 490 MB measured in task 6), and freeing the two far bodies saves 0.0-0.8 ms of GPU at HIGH, 0.35-1.0 ms at ULTRA, more of CPU; and each detach / attach cycle of a march leaves 32 MB more video memory in use (to check in the tiers' switch);
  - `tools.look_at(body, lat, lon, altitude, target)`: the heading and pitch for a camera over a body to look at a point.
- **The clouds keep their own shading through the middle range at HIGH and ULTRA** (`CloudSettings.light_local_footprint`, "Near cloud shading reach", live; was `march.LIGHT_LOCAL_FOOTPRINT` 0.04): the sun march's local steps through the field up to footprint 0.6 (as far as the shapes go) at HIGH and ULTRA, none at LOW and MID; one step at HIGH, two at ULTRA (`light_local_steps`, "Near cloud shading steps", live; was 2 everywhere). The timing below is two steps at HIGH; one is not timed. The clouds 30-100+ km away kept their outlines but took the light volume's light alone, kilometres coarse: flat, orange at the terminator. +0.4-0.6 ms of the march at the grazing poses at HIGH and ULTRA, nothing elsewhere; LOW and MID unchanged ([performance.md §53](docs/source/performance.md)).
- **`CloudSettings.far_step_start`** ("Far step start", live, 0.1-1, default 1 at every preset): where the raymarch's longer far steps begin, as a share of `nearReach`. Measured at 0.5, 0.35 and 0.27: 21-31 % off the march at HIGH's grazing poses, but the near deck's bright tops go greyer and softer (6-20 % of the pixels at 30 km up), so the presets keep 1 ([performance.md §52](docs/source/performance.md)).
- **Cheaper cloud light** ([performance.md §52](docs/source/performance.md), [clouds.md](docs/source/clouds.md#lighting)): the phase once per ray and genus, the sky's depth from the sun's light volume read, and the far table's light alone past half the shapes' fade (no sun depth read; the raymarch's cumulus-like genera only, not the sheets). 0.08-0.15 ms off the march at the grazing poses, 0.46 ms at ULTRA's limb; the look within the run-to-run floor. Reusing a sample's sun depth over half a texel was tried and dropped (no gain, a visible change).
- **Debug bit 2: no local sun steps**, and the clouds' light measured part by part ([performance.md §52](docs/source/performance.md), [frame_profile.md](docs/source/frame_profile.md)): the volume's reads are 0.7 of the light's 0.8 ms at HIGH's far poses, the shading arithmetic 0.1.
- **`terrain_shots.py --world-sun`**: the "at" pose keeps the world's own sun at the game time (`--cloud-time`), as `demo_world.py` shows it, instead of 210/35.
- **Investigated: the deck's three lightings at the ice body's terminator** (BACKLOG.md): the brightening toward the sun is the terminator itself; the edge is where the cumulus shapes fade to their mean, squeezed near the horizon; the far tables agree with the light volume. No fix made: a far relief is a look call.
- **Plan: cheaper cloud light, earlier far steps, the terminator's three lightings** ([docs/superpowers/plans/2026-12-21-cloud-light-and-terminator.md](docs/superpowers/plans/2026-12-21-cloud-light-and-terminator.md)).
- **`scripts/frame_profile.py`**:
  - `--uniform-coverage C`: the home body's low and middle clouds at that coverage everywhere, with the terrain and sea still drawn (`tools.uniform_cover_world`, a temporary world file);
  - `--cloud-debug BITS ...`: each `uCloudDebug` value timed against none;
  - `--gpu-passes`: the clouds' passes' GPU time (`GpuTimer`);
  - `--parts NAME ...`: only the named parts;
  - `--mid`: the clouds' mid-range poses (`graze10`, `graze20`, `graze30`, `limb`, `radii3`, plus `ground` and `in_clouds` as controls).
- **`scripts/cloud_noise.py`**: the clouds' mottling at a pose, in 8-bit levels: the 3-15 px band of a still frame against the mean of 240 (`still_noise`), the frame-to-frame flicker, a turning flight's last frame against its pose held (`turn_noise`), and the clouds' mean luminance; the baseline at the user's pose is in [frame_profile.md](docs/source/frame_profile.md).
- The temporary `uCloudDebug` bits (65536, 262144, 131072, 524288) and `demo_world`'s G key used to measure the clouds past 10 and 100 km were removed after the measurements below (they are in commit `d22eefd`).
- **Measured: the clouds 100 km to a radius away, as lit blobs** ([performance.md §48](docs/source/performance.md), [frame_profile.md](docs/source/frame_profile.md)). On the home planet, lighting once a ray saves 0-0.2 ms of the march at HIGH and at most 0.7 ms at ULTRA, out of the 0.3-3 ms that range costs. On the gas giant trial it saves 2-4 ms of 81. That range's cost is the stepping, not the light. Moved to 10 km (`MID_SHAPE_M`, now 10 000 m, and the G key's switch with it), the result is the same: at most 0.3 ms saved at HIGH and 0.7 ms at ULTRA, against a ceiling of 0.2-3.9 ms, and 3-6 ms of 81 on the gas giant against a ceiling of 72.
- `BACKLOG.md`: shaped far tops (relief for the flat far slab), and the gas giant's clouds past 100 km.
- **A literature review of real-time cloud rendering** ([docs/literature/cloud-rendering-review.tex](docs/literature/cloud-rendering-review.tex), its PDF and `cloud-rendering.bib`):
  - it covers Horizon, Nubis, Frostbite, Red Dead Redemption 2, Unreal, the flight simulators, and temporal anti-aliasing and blue noise, each source checked against the downloaded document;
  - the downloads are kept out of git in `docs/literature/cloud-sources/`;
  - it diagnoses the decks' grain at the user's pose:
    - the mottling is the noise of each sample's sunlight from the sun march's local steps, averaged over too few samples (about 4 at rest at 4×2, 1 in motion);
    - the contour-like lines are the resolve's depth weights reacting to the terrain hidden behind an opaque deck;
  - it breaks down the gas giant trial's 81 ms: light march 41 ms, detail octaves 22 ms, air 1 ms; a half-resolution trace costs 22 ms.
- **Far cloud steps grow longer** (`CloudSettings.far_step_gain`, 3): past twice a band's near reach the raymarch's steps are 3 times longer, the budget's stretch unchanged, so near steps stay as they were; 5-14 % of the march at HIGH's far poses, under 1 % of the pixels changed (far towers' edges) ([performance.md §50](docs/source/performance.md)). A clear-air skip past the near reach was tried and dropped: no gain.
- **New cloud presets from the knob sweep** ([performance.md §51](docs/source/performance.md)): more steps and lighting, a coarser block at ULTRA. LOW 32 steps (was 24), lighting 1 (0.44); MID 64 steps (40), lighting 1 (0.67); HIGH 96 steps (64), lighting 1.5 (1); ULTRA 128 steps (96), the 4 x 2 block (was 2 x 2). HIGH with lighting 1.5 no longer draws the authored types' sun march as is (1.5 times its steps).
- **`demo_world.py`: B cycles the clouds** through LOW, MID, HIGH, ULTRA, then the presets before the sweep, LOW-, MID-, HIGH-, ULTRA- (`CLOUD_CANDIDATES`), named on the HUD, to compare them live.
- **Measured: every cloud knob alone from HIGH** ([performance.md §51](docs/source/performance.md)): cost, look against a reference, and noise in motion, toward new presets.
- **`--set SECTION.KNOB=VALUE`** in every script taking `--quality` (`demo_world`, `frame_profile`, `terrain_shots`, `cloud_noise`...): one knob over the preset, e.g. `--set clouds.march_steps=48`.
- **Measured: where the far cloud march's time goes** ([performance.md §50](docs/source/performance.md), [frame_profile.md](docs/source/frame_profile.md)): the light 15-40 % of the march, the detail octaves 1-4 %, the rest stepping; half the far steps land in clear air.

### Changed
- **Trials (`trials/demo_gas_giant.py`, on branch 96-gas-giants in the main checkout, not in this branch): the gas giant traces at half resolution by default** (`--scale 0.5`) with a static interleaved-gradient jitter (no history to average a moving one): 81 ms to 22.7 ms at 2560 x 1440.
- **Trials (`trials/demo_gas_giant.py`, the same main checkout): a ray stops at 4 % transmittance (`T_EXIT`, was 1 %) and a step holds at most 0.7 optical depth (`OD_CAP`, was 0.35)**: 22.7 ms to 21.4 ms at 2560 x 1440, 0.46 % of the pixels more than 4 levels off.

### Removed
- The last mention of the `jupiter_rocky` preset, in the cloud motion design. The preset itself is gone.

### Fixed
- **A free-and-rebuild cycle of a body's clouds (every near/far handover) left video memory behind**: about 128 MiB a cycle at 2560x1440 (+1402 MiB over ten march detach/attach cycles; +1283 MiB over ten `set_tier` far/near cycles). Three causes: the removed passes' cards (and the shadow maps' and light volume's) stayed in the binders' lists, which kept the textures they held; `CloudShadowMaps` and `CloudLightVolumes` left a receiver its old textures when freed (the maps gave back 0 of 40 MiB, the light volume 16 of 24); the clouds' shaded-node list was never pruned. Now the per-cycle growth is gone and freeing gives back its whole share (march -399, maps -40, light -24 MiB; far -406..-465 MiB in all, a stand-alone planet at 2560x1440). What stays: ten march detach/attach cycles end within 8 MiB of the start, but some cycles end +122 MiB, given back the next cycle (a delayed free); `set_tier` far/near cycles end within 3 MiB for the first five, then at a flat +59 MiB from the sixth on (no growth over 30 cycles, not given back by 300 more frames): a bounded one-time cost, not a per-handover leak ([performance.md §55](docs/source/performance.md)).
- **The clouds' terminator split by arcs around the camera**, worst at LOW (the ice body at dusk): the march reused a ray's light from where it entered the clouds up to 2× farther, and the light changes over kilometres there. Near the terminator (the sun's cosine within 0.3 of 0) it is now taken again once the sun's cosine moves 0.01 or the height 500 m (`lightStale`): 41 % → 0.05 % of the pixels off the exact light at LOW, 14.9 % → 0.24 % at HIGH; +0.1-0.25 ms of the march at a dusk view, nothing elsewhere ([performance.md §54](docs/source/performance.md)). `frame_profile.py`'s `dusk20` pose times it.
- **Docs**: how the terminator arcs were found and what was ruled out (performance.md §54), the `dusk20` timings (frame_profile.md), the backlog's terminator entry closed for the arcs, and a backlog entry for the demo HUD's sun elevation, which is the home planet's wherever the camera is.
- `terrain_shots.py`: `--sun` and `--world-sun` together are refused (the world's sun silently won).
- **The far step gain is 1 for an endless reach** (`farGain`: `t / reach - 1`, NaN before for an infinite `nearReach`); its docs say the steps reach any distance in no more samples, not that every ray takes fewer.
- **The "orange-peel" mottle on cloud decks at rest**: the resolve's history is three times longer when the view is wholly still (`march.MIN_WEIGHT` 0.03 to 0.01; any motion keeps 0.03, `MOVING_MIN_WEIGHT`, and `MOVING_WEIGHTS`): the noise at the user's pose halves (still_noise 1.249 to 0.593, flicker 1.05 to 0.56) with no ghosting under the live clock ([performance.md §49](docs/source/performance.md)).
- **Cloud decks 2 levels too dark**: the resolve's history is kept in full float (RGBA32F): in half float this frame's small share of a change was rounded away, biased dark (+0.01 ms, +59 MB at 1440p per planet with marched clouds).
- **Contour-like lines on an opaque cloud deck** (the outline of the hidden terrain behind it): the march records where each ray turns opaque (the distance target's third channel) and the resolve's depth weights ignore the scene behind that point; a tree or ridge in front of a cloud keeps its edge ([performance.md §49](docs/source/performance.md), `march.depth_weight`).

## [0.8.1] 2026-12-11

### Added
- **Performance sensors** (`world_builder.perf`; [perf_sweep](docs/source/perf_sweep.md)): `SPANS`, the main thread's time per part of `World.update` (terrain, clouds, asteroids, atmosphere, sea and lava, each stage of the light's reckoning, models, shadow casters, depth and post; the clouds' and the fields' set-up stages), Panda's render submission and Python's collections, per frame, off by default (one shared do-nothing context); `GpuTimer`, the GPU's time per render pass (every display region of every output) from OpenGL timestamp queries through ctypes, read a few frames late, the CPU held at most that many frames ahead of the GPU as a window's swap chain holds it (offscreen, the driver let it run any number of frames ahead: whole flights without a GPU time, and frame times the CPU's alone; the wait is the span `gpu wait`), and NVIDIA's free video memory; `machine.describe`, `affinity.pin_physical_cores` (one logical CPU per physical core, a restriction, no added load).
- **`scripts/perf_sweep.py`: what every knob costs, preset by preset, in five flights**, written to ONE file to carry between machines (`invoke perf-sweep`, ~80 min, resumable with `--resume`; `--quick`): offscreen 1920x1080, four physical cores; every preset, then each knob from MID to its neighbouring presets' values, flown in the flights its part is drawn in, MID flown again every 4 knob values as a control (each knob compared with the controls round it, the report's noise table their spread: against one MID flight made first, the session's drift made every knob of the ring cost ~1 ms) (`scripts/perf_flights.py`: across the ice planet's ring, low over a forest, high over the home planet, skimming its cloud tops, over a lava river toward a volcano; real-time paths, the same on any machine); each launch's loading recorded frame by frame to `World.ready`; a flight starts once the asteroid fields have grown to their whole ranges (`Population.grown`; `ready` takes 90 %). `scripts/perf_report.py` reads one or two files: each preset against a 1060 / 4-core / 1080p60 budget scaled to the machine (`--profile`), the loading's longest frames, where the frame goes, the knobs ranked by what they save from MID (a knob that needs its own launch against the preset's first flight, as fresh as its own; the presets table takes MID's median flight), the spikes and their causes, and two machines' measured ratios.
- **`World.ready`** (`on_ready`, `reset_ready`): latched once `World.loading` has stayed off for `READY_FRAMES` (10) frames; a settings change that rebuilds a part resets it. `tools.settle`, `demo_world.py --frames` and the demo's HUD ("loading ...") use it.
- `utils.Stages`: work spread over frames, a few milliseconds a frame (`WAIT` to leave the rest to the next frame).
- **`scripts/scene_shots.py`: the same pictures every run**, to check that a change meant to change nothing draws the same pixels (`compare_shots.py` reads them): the sweep's flight environments at a preset, still (each flight's start once the world has settled, then 64 frames) and flown (a frame at a time, 1/60 s of the path and of game time a frame, the world's workers waited for before each frame, pictures at fixed frames). Panda's clock steps 1/60 s a frame whatever the frame took, the game clock is held, and the clouds' history and frame count start again once the world has settled (their jitter is indexed by that count: how long loading took changed every cloud pixel). Two runs give identical stills; two flights differ by at most a few pixels.
- **`scripts/pstats_frames.py`: Panda's own frame, collector by collector**, flying one of those environments with PStats' `text-stats` recording: each collector's mean milliseconds a frame (cull, draw, set state, ...) and the mean counts.

### Changed
- **The render section has presets** (`RenderSettings.PRESETS`, `LEVELLED`): each level is one of AMD's FSR 1 modes with MSAA, upscaled by FSR 1: LOW performance (0.5) with 2x, MID quality (0.67) with 4x, HIGH (the defaults) ultra quality (0.77) with 8x, ULTRA native with 8x. Scale, MSAA and the upscaler are no longer kept across presets (a change makes the world custom); FXAA, the sharpening and the heat shimmer still are. `post.NATIVE` is the view drawn as it is (no post chain): a bare `ReversedDepthCamera`'s, the defaults before. The sweep varies the render knobs to their neighbouring presets' values like the others, and the upscaler also to bilinear (`perf_sweep.EXTRA_VALUES`; `RENDER_VALUES` removed). ULTRA's MSAA is 8x, not 16x: at native, 16x cost 3.4-3.7 ms more of GPU than 8x on the RTX 3070 (the low forest flight 18.0 against 14.3 ms), as much as the whole step from 0.77 to native.
- **MID is cheaper on the ground** (after the GTX 1070 sweep, MID 17.7 ms of GPU low over the forest): `terrain.min_level` 2 to 3 (about 14 m of finest spacing), `vegetation.mesh_range` 140 to 80 m (LOW's).
- **The world loads without long frames** (measured with the sweep's loading record, solar system, MID, RTX 3070, NVIDIA's shader cache warm): the worst frame from launch to ready went from 700 ms to 74 ms (the first), and the world is ready 28 s after launch instead of 42. The clouds' last set-up (`CloudMarch._finish`, ~0.6 s in one frame, once per planet with clouds) now runs in stages, 4 ms a frame (`FINISH_MS`): the weather and coverage cube maps and the high wind written a face per stage (`weather.weather_texture_pages`, `coverage_texture_pages`, `high_wind_texture_pages`), the cloud-top map made in the worker pool (`clouds.tops`, moved out of `clouds.march`: `cloud_top_job`), the pool's jobs waited for without blocking, then the textures sent to the GPU and the shaders compiled one a frame before the clouds show. The asteroid fields' prototypes (~80 ms in one frame) likewise: their normal maps, then a prototype's meshes a stage, each sent to the GPU before the rocks are drawn. With no shader cache (a full `~/.cache/nvidia/GLCache`, or a new driver) the shaders still compile on their first draw, one long frame each (measured with an empty cache: frames of 12.6, 11.8 and 11.2 s, ready after 111 s instead of about 30): a single compile cannot be split, and the shaders are prepared a frame apart, so the stalls do not pile up in one frame.
- **The worker processes run single-threaded BLAS** (`terrain.workers.WORKER_THREAD_ENV`: `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` 1, unless set): numpy's OpenBLAS started a thread per CPU in each worker when numpy was imported, before the workers lower their priority, so at the renderer's, spinning after each call. On four cores the three workers' twelve threads took the main thread's CPU: loading frames of 40-50 ms half spent waiting, ready 43 s after launch; now 28 s.
- **The asteroid fields fill without long frames**: the windows grow by what 4 ms scatter at the cost per cell measured so far (`population.GROW_MS`, `Population.ms_per_cell`; `CELLS_PER_FRAME` the most), and a class whose least step (a cell's width all round: thousands of cells) is more than the frame has left waits while another grows; a field allocates the slots its held budget needs when built (`field.initial_capacity`; each doubling copied the instance table, ~400 ms in one frame at ULTRA), and a table made bigger is written in place; a jump so far no cell of a window stays frees the class at once (~30 ms a class freed cell by cell); the rocks' normal maps are made a prototype a stage (`mesh.normal_map_texture_pages`), their collision meshes registered one a stage (`AsteroidCollision.set_prototype`). MID, the population's frames from 45-75 ms to 12-30 ms; ULTRA from 170-390 ms to 70 ms.
- **The terrain's shadow map loads over frames**: its heights' cube a face a frame, written in the texture's own RAM image (`shadow_bake.heights_texture_pages`; ~200 ms in one frame at ULTRA's 2048 a face, through two copies), their stack and their top a frame each; the tops' and the local map's textures written in place (one copy, not two). The clouds' textures are written 2 MB a stage (`weather.FILL_BAND_BYTES`; a face of a 1024 RGBA32F cube is 16 MB). `utils.run_all` runs any staged build at once (`world._run` and `weather.run_pages` folded into it).
- **The clouds' resolve costs a third** (`cloud_resolve.frag`; 0.92 to 0.31 ms a frame on an RTX 3070 at 1080p, about 2.9 to 1 ms on a GTX 1070, in every flight, the ring's included): clear sky is told from the samples' alpha alone, before their distances, the depth weights and the history's reprojection (it came after them: most of the pass's time was spent on pixels without a cloud); the depth weight `exp(-6 |ln(a/b)|)` is computed as `(min/max)^6`, the same weight without 12 transcendentals a pixel.
- **The asteroid windows keep within their frame's budget** (`population`; ULTRA's loading: the population's worst frame 94 to 19 ms, its p99 18 to 8.5 ms, RTX 3070, 200+ ms on a GTX 1070): a class's whole step counts against the frame's cells (a step over its quota left room for the next classes': 3,500 cells, 16 ms, against a quota of 800); the least step is a shell `MIN_STEP_CELLS` (1/8) of a cell thick, not a cell's width all round (2,000-10,000 cells for a wide window); a window lowered by the held budget shrinks over frames within the same budget, before any window grows (it shrank at once: 55-65 ms of freeing), and the held budget steps again only once no window is still shrinking (`Population.shrinking`), as far as the count needs at once (`(held / budget)^(1/3)`, the ranges' cube: 3 % a step, each waiting for its shrink, took whole seconds to come down from MID's budget to LOW's, 4-6 ms a frame on a GTX 1070); the sweep's settle waits for the shrinking too; the class that waited goes first the next frame; a window's step is guessed from cached ball sizes (`_size`), not bisected over every row of the window. The fields fill more slowly: ready 27 to 37 s at MID, 53 to 61 s at HIGH, 136 to 149 s at ULTRA on the RTX 3070.
- **`perf_report.py`**: a preset flown several times (MID's controls) is its median flight in every table (`Run.typical`); the `rtx3070` profile is calibrated from the GTX 1070's sweeps (GPU 3.6x, CPU 2.15x the target's; guessed 3x, 1.75x).
- `demo_world.py` reckons the light at the camera every 3 frames, as the game does (`LIGHT_PERIOD`, `World(light_period=...)`; it was every frame): a benchmark of the demo costs what the game does. MID, 1920x1080, four cores, RTX 3070: the skim flight 9.4 to 6.1 ms a frame (median), the forest flight 7.0 to 5.2 ms. The clouds' shadow at the camera (its second stage) is still about 2 ms when it runs at high speed: its 25 m cells (`field_setup.SHADE_CELL`) are all new.
- `flight_bench.py --trace` records through `world_builder.perf.SPANS` (the world's own spans too); its garbage collections are named `gc genN`.
- **The asteroid fields cost the main thread 60 % less in a ring** (MID, the ring flight, RTX 3070 / 5600X: the `asteroids` span 1.96 to 0.75 ms a frame, the world's main-thread work 3.64 to 2.41 ms; the same pixels at LOW, MID and ULTRA). The visible pass (`native/visible.c`) walks each class's rocks by blocks of 8 x 8 x 8 cells and passes over a block whose box proves none of its rocks can be drawn or near (it tested every slot, 140,000 at MID, 1.2 ms a frame, with 0.2 % of them in view; now 0.24 ms): the cell index's keys run block by block (`population._cell_keys`, `KEY_BLOCK`), the slots of cells leaving are still freed in their cells' row-major order (`_row_keys`), so every rock takes the slot it took before; the slots drawn come out in slot order within a bucket, its buffers are kept from frame to frame, and the slots drawn as terrain are passed as they are (`Population.visible(hidden=)`). The rocks in range are counted only on demand (`AsteroidField.count_in_range`, `Population.visible(count_range=)`; `stats["in_range"]` is None otherwise; `asteroid_bench.py` counts them): counting them meant testing every rock, those out of view too. A window that has reached its range with the camera still in its cell is passed over without numpy (`population.unchanged`), as are the collision's; the collision compares the slots drawn as terrain with the last frame's before listing them; the draws touch only the groups whose count or first row changed, and the index is written in the texture's own image (it was copied out of a whole array every frame); a view's planes take one rotation, not three.
- **The light at the camera and the terrain cost the main thread less** (MID, RTX 3070 / 5600X, the same pixels): the clouds' sun visibility on the CPU (`lights stage 2`) 0.58 to 0.27 ms a frame when skimming the cloud tops, 0.18 to 0.10 ms over the volcano, 0.10 to 0.07 ms over the forest; the `terrain` span 0.43 to 0.35 ms when skimming; the world's main-thread work 2.84 to 2.44 ms there. The weather cube's smooth read (`weather.sample_cube_smooth`) gathers its 16 taps at once and sums them in the same order (bit for bit the same; 3x faster); the sun-depth field reads the weather's channels once per set of points, not once per channel (`field_setup.genus_sun_depth`). The terrain's collision and trees reuse the last frame's lists while the chunks drawn are the same and all stored (`TerrainCollision.update`, `Trees.update`), and the trees' empty meshes are detached only once.
- **The ground with water draws after the dry ground, in a cull bin of its own, while the sea's near look shades it** (`terrain.TERRAIN_SEA_BIN`, sort 19; the dry ground's `TERRAIN_BIN` now 18, the trees' 17). In one bin sorted by distance alone, the two shaders (`terrain.frag`, `terrain_sea.frag`, 177 inputs each) alternated from chunk to chunk, in the view and in the sea's reflection: every chunk was a whole state change, its inputs and textures bound again. MID, RTX 3070 / 5600X, the same pixels: the main thread 0.33 ms less a frame over the forest (4.51 to 4.24 ms) and when skimming (4.86 to 4.54), and the GPU 0.5 ms less (3.21 to 2.69, 2.93 to 2.50: the water is no longer shaded where land hides it). Without the near look (one shader) the chunks stay in one bin: apart, the near wet ground drawn after the far land cost 0.3 ms more of GPU over the volcanic planet.
- **Shared helpers instead of copies (refactor: the same numbers and pixels)**: `world_builder.utils` is a package. `utils.maths` holds the copies the features had made of `smoothstep` (11; `smoothstep64` reads float64 as the CPU twins did, `smoothstep01`), the Gaussian, the clamped `bilinear` lookup (terrain shadow map, forest), the Fibonacci sphere (`fibonacci_sphere`, `mirrored=` for the other spiral; asteroids, clouds, atmosphere, plates, lava light), east/north frames (`east_north`, `east_north_many`, each caller's pole convention kept), Rodrigues' `cross_matrix` and `rotate_about`, the sun's share over a straight edge (`disc_above_edge`: atmosphere, shadows); `utils.type_hints` is quality's cache, config uses it too. `hash_noise` holds the 64-bit hashes the terrain noise and the asteroids' scatter both had (`mix64`, `unit53`, `lattice_hash`, `mix_seed`) and the pcg3d the forest had (`pcg3d_xyz`, `unit24`). `terrain.noise.smoothstep` moved to `utils.maths`, `noise._fbm_plan` is `noise.fbm_plan`, `clouds.motion.SPIN_TOLERANCE` is `utils.SUN_TOLERANCE`; removed: `utils.magnitude` (unused), `clouds.motion.rotation` (unused), `atmosphere.tables.sphere_directions`, `synoptic.fields.frame`. Every output checked bit for bit against the code before. Moved to `utils` from the feature that happened to hold them: `terrain.chart` is `utils.chart` (13 cloud modules, the ocean and the climate used it); the cube maps' texel directions (`sky.starfield`'s `cube_directions`, `padded_cube_directions`, now with the lava light's `offset`, `texel_directions`, `directions_to_texels`, `CUBE_FACES`) and their lookups (`clouds.weather`'s `sample_cube`, `sample_cube_smooth`, `sample_padded_cube`) are `utils.cube_map`; the display transform's CPU twin (`ocean.ocean`'s `aces_tonemap`, `display_colour`, `aces_inverse`, `display_inverse`, their constants and `DEFAULT_EXPOSURE`; magma and the sun's surface read it) is `utils.display` (`ocean` no longer exports `aces_tonemap`). `utils.panda` holds the Panda plumbing the features had copied: `load_shader` (20 loaders, each folder's pair loaded once; the modules' own caches removed), `ensure_cull_bin` (5), `render_target` (the post chain's `target_texture` and the clouds' `_target`; `post.target_texture` removed), `offscreen_buffer` and `float_colour_props` (9 buffers), `fullscreen_card` and `fullscreen_maker` (the bakes' and passes' cards: 9). GLSL: `display.glsl` (11 programs, 7 features), `pbr_light.glsl`, `object_light.glsl` and `cube_faces.glsl` moved to `src/world_builder/shaders/`, include-guarded. New shared includes there: `constants.glsl` (`WB_PI` for the five feature copies of π, `LUMINANCE_709` for four), `dither.glsl` (`interleavedGradient`: trees, cloud march), `blackbody.glsl` (`uBlackbody`, `blackbodyColour`: magma, lava bombs); `asteroids/shaders/quat.glsl` (`qrot`, both asteroid stages). New shared functions: `displayEncode` (haze, terrain, trees) and `displayInverse` (moved from the sea) in `display.glsl`, `discAboveEdge` in `shadows.glsl` (air, shadows), `depthUnproject` and `depthViewRay` in `depth_convention.glsl` (6 cloud-pass copies), `skyFacing` in `sun_light.glsl` (4); the cloud march's `resolved` is `cloud_field.glsl`'s `recipeResolved`. Scene shots before and after: identical. Then the copies that differed only by float rounding (their operations ordered differently) were merged too: `utils.maths.axis_angle_matrix` (magma's `MAGMA_TURN`, the asteroids' lobes, the swell drift; `ocean.swell_rotation` removed), `rotate_about` now vectorised (the synoptic swirls, the cyclones' swirl warp), `smoothstep`/`smoothstep01` for 15 more inline steps, `bilinear` (`layer=`) under the cube samplers, `TangentFrame.of(direction)` for three lat/lon round trips, `fibonacci_sphere` for magma's normals, `dirs_from_latlon` for the jets', `east_north_many` for the storm stencil, `horizon_dip` (atmosphere, shadows); in GLSL `WB_PI` for every π/2 literal and the asteroids' own `PI`, `schlick` (`pbr_light.glsl`: terrain water, far sea), the built-in `smoothstep` for the haze's and the swell band's copies, `horizonDip` (`shadows.glsl`: air, own shadow), `shaders/chart.glsl` `chartPlace` (local shadow, cloud maps, the local bake: its 1e-12 guard is the others' 1e-9) and `terrain/shaders/shadow_bake.glsl` `rayGain` (both bakes). Two more exact copies: `utils.maths.random_rotation` (magma's scales, the terrain noise's octaves) and `cloudSunAndSky`, now in `cloud_shading.glsl` (the march and the deck). Scene shots after these: at most 0.03 % of pixels differ, by 6/255 at most (float rounding); frame times unchanged.
- **Every noise in one package, `world_builder.noise` (refactor: the same numbers)**: `hashing` (was `world_builder.hash_noise`'s hashes, plus the swell's lattice hash `swell_lattice`, the scatter's `cell_hash`, the lightning's hash), `value` (`value_noise`/`fbm` from `hash_noise`, the forest's 2-D noise, the swell's `swell_noise`), `simplex` (was `terrain.noise`: `simplex3`, `fbm`, `ridged`, `warp`, the octave plans), `native` (the `libwb_noise` binding, from `terrain.noise`: `native_library`, `native_noise`), `volumes` (from `clouds.noise`: `value_noise_volume`, `curl_noise_volume`, `worley_volume`, their textures, `sample_volume`, `sample_cells`, `sample_cell_edges`, `NOISE_SIZE`; magma's volume sampler), `perlin` (`plasma`'s `bolt_noise_1d`, `bolt_fbm`) and `spectral` (`terrain.materials.tileable_noise`, `clouds.march.blue_noise`). `world_builder.hash_noise` and `terrain.noise` are removed; `clouds.noise` keeps the cloud density field. GLSL: `shaders/noise_1d.glsl` (the bolts' 1-D noise, from `plasma_bolt.glsl`), `noise_2d.glsl` (the sea's and the heat shimmer's value noise) and `noise_swell.glsl` (from `swell.glsl`), beside `hash_noise.glsl`.
- **Noise copies merged**:
  - Same numbers:
    - `value.lattice_blend` blends the corners of every value noise and volume sampler; `value.quintic_fade` is shared by `value_noise` and the bolts' 1-D noise.
    - `value.fbm` is renamed `value_fbm`, and `clouds.noise.fbm` is renamed `volume_fbm`.
  - Rounding only:
    - One `volumes.sample_volume` reads every volume (n³ or n³×channels, float or 8-bit), which replaces the magma's own sampler.
    - The forest's old 2-D noise used `lattice_blend` until it went (next item).
  - Same look, a new random pattern:
    - The forest's groves use `value_noise` on 2-D points (the z = 0 slice of the 3-D noise, quintic): `value_noise_uv` is removed.
    - The lightning's strikes use `hashing.key_hash` (splitmix64 over the keys' bits), which replaces the sin-fract `sin_hash`.
    - The shaders' float hash is now one function, `hashFloat` in `shaders/hash_float.glsl` (twin `hashing.hash_float`, which replaces `bolt_hash`). The bolts give the same bits.
    - `noise_2d.glsl`'s `valueNoise2D` replaces the sea's (`seaHash`/`seaNoise`) and the heat shimmer's (`shimmerHash`/`shimmerNoise`) copies. The sea's `NOISE_MEAN` is now 0.5, the new noise's mean.
  - Dropped: the swell's own lattice hash moving to pcg3d. Its GPU, C and numpy copies would all have to change at once, with a native rebuild and ABI bump, to save one hash; the reasons are documented on `swell_lattice`.
  - Dropped: building the clouds' 64³ value volume from `value_noise`. It would change every cloud's shape and calibration to save one function. The reasons are documented on `value_noise_volume`.
  - `tests/test_noise.py` covers the shared pieces: the blend, the fade, the 2-D slice, the key hash, the float hash and `valueNoise2D` read back from the GPU, the sea's `NOISE_MEAN`, the one sampler, and the two kept-apart hashes. Stale references to moved names were updated in the C, GLSL and docs comments.
  - The copies kept apart on purpose are documented in the code: `world_builder.noise`'s docstring, `cell_hash`, `swell_lattice`, `noise_swell.glsl`, `value_noise_volume`, `volume_fbm` and `simplex`.

### Fixed
- **Every planet's terrain could stall for good after flying among an asteroid ring's big rocks** (the ground left at its coarsest chunks, "N wanted, 0 generating"; the nearby ridges' shadow then fell on that ground, ~100 m under the real one, as hard-edged dark patches). A rock's terrain released while it still loaded stayed idle in its pool, no longer updated: its finished chunks were never collected, and a task leaves the shared pool's count of work in flight only when collected, so they held its slots (10 at most), and its other wanted chunks took each slot freed. A released rock's terrain now drops its work (`Terrain.stop_loading`, `ChunkExecutor.close`), as does a terrain destroyed on a shared pool. And whoever forgets its work, the pool no longer stalls: only tasks queued or running count in flight (and in each channel's share), and a finished task nobody collects is dropped after 30 s (`workers.UNCOLLECTED_S`), its key no longer wanted (it was held for good, ~205 KB a chunk).
- `cloud_resolve.frag`: `clearAt` is initialised (the driver warned that it "might be used before being initialized"; the pixels are the same).


## [0.8.0] 2026-12-04

### Added
- **Lightning in the thunderstorms** (prototype; [clouds](docs/source/clouds.md#lightning), [plasma bolts](docs/source/plasma.md)), after al-ro's "ray marched lightning with a volumetric cloud" (Shadertoy): bolts from the cloud base to the ground and flashes inside the cloud, in the storms whose places are known (a `GeneraSpec`'s cumulonimbus features, the weather's THUNDERSTORMS pins: `clouds.lightning.storm_sites`), a pure function of the game time (`LightningScheduler`: the same time, the same strike). The flashes light the clouds in a pass of their own after the march, drawn only while one is lit, at an eighth of the view's resolution, no history (`cloud_flash_pass.glsl` over `cloud_march.glsl`'s density, `CLOUD_FLASH_PASS`; `CloudMarch.set_flashes`, at most `MAX_FLASHES` = 4, the nearest): through the march's history they would smear over ~30 frames. Each flash's glow is dimmed by the cloud between it and the lit point (Beer's law, and the two-stream diffusion's `1 / (1 + 3/4 tau (1 - g))` for the light scattered through, so a thick tower glows), a non-uniform light; the composite upsamples it by a depth-weighted Gaussian (`cloud_flash.glsl`). The point a pixel shows takes each flash's light through the cloud's optical depth toward it (a march along the view ray, tried, cost twice as much and looked no better); `cloud_bench.py --sun AZ EL` for night. Measured at 2560 x 1440 with three flashes lit against `--no-lightning`: +0.26-0.55 ms over `under_anvil`, `cb_far`, `between_towers`; nothing with none lit. A bolt is a camera-facing ribbon (no per-pixel distance-field march), faded by the clouds in front (`World.track_translucent`). `CloudSettings.lightning` (live), `cloud_bench.py --no-lightning`. The bolts' core is a wider Gaussian (`BoltLook.radius_m` 2.5, at least a pixel and a half) and their glow fades from the axis without a slope at the ribbon's edge (`reach_m` 180, `min_pixels` 6), blended by the brighter of bolt and view (`M_max`: a ribbon folding at a bend no longer draws bright bands). The scheduler keeps each site's frame and each slot's strike (about 0.1 ms a frame of Python).
- **Lightning lights the scene** ([clouds](docs/source/clouds.md#lightning-on-the-scene)): each lit bolt is a line light on the terrain, its trees and the models (`shaders/lightning_light.glsl`: the closed-form irradiance of a segment, falling as 1 / distance; the trees per vertex, by its fluence; the PBR models' glint from the line's point nearest the reflected ray), at most `MAX_BOLT_LIGHTS` = 2, the nearest, no shadows; the flashes brighten the sky's light. Shared inputs written in place (`world_builder.lightning_light`: `bind_lightning_light`, `set_lightning_light`), one uniform branch while none is lit. `CloudSettings.lightning_light` (live; off under LOW). Not measured yet.
- **`world_builder.plasma`: reusable plasma bolts** for any effect (arcs, beams, sparks): `bolt_branches` (an FBM-displaced channel and its forks, `BoltShape`), `BoltTimeline` (leader, flare, return strokes, decay), `BoltLook`, and `PlasmaBolts` (strike, update, exposure, pixel angle, depth test), with `shaders/plasma_bolt.glsl` (`boltNoise1D`, `boltFbm`, `boltGlow`, `flashGlow`, `plasmaColour`) and its NumPy twins.
- **A volcanic planet** (`worlds/volcanic.yaml`, in `SHIPPED_PLANETS`): a hot, barren 600 km world of rugged plate-belt ranges, black basalt rock and dark grey ash lowlands, red ground light (`ground_ambient_light`) under thin, smoky, blue-absorbing air (a nearly grey Rayleigh, dust, an ozone layer absorbing blue), and a sparse cover of dark ash clouds.
- **Per-planet biome tints** (`PlanetSpec.biome_tints`, `terrain.planet.BiomeTints`: an RGB multiplier per biome, the terrain shader's `uBiomeTint`, the preview's maps): a planet recolours its ground without textures of its own.
- **Lava seas** (`ocean.lava`: `LavaLook`, `LavaSurface`; a body's optional `lava` key, which gives its terrain a sea as `ocean` does, never both): the lowlands under sea level hold the magma material (`magma.py`, until now the sun's), drawn by the terrain's new `terrain_lava.frag` variant (`Terrain.set_liquid`, `uSeaSurface` 2): the seabed lifted flat to sea level, a crust lit like rock (`crust_albedo`, `crust_roughness`) under the magma's blackbody light (`emission_gain`), read in the planet's own axes so it stays put as the planet turns; the shore lit red from below (`shore_glow`, fading over `shore_glow_height_m`). No waves, foam or reflection; water planets draw as before. The volcanic planet has one.
- **Cloud colour** (`CloudLightingLook.cloud_albedo`, `PlanetClouds(cloud_albedo=)`, `CloudMarch(cloud_albedo=)`, `uCloudAlbedo` in `cloud_shading.glsl`): every light a cloud sends back (sun, sky, twilight; the march's, the decks' and the high slab's) is multiplied by it, its transmittance unchanged. White (1, 1, 1) is the look before; the volcanic planet's ash clouds are dark grey (0.1, 0.095, 0.09). A new required key of the clouds' `lighting`: every shipped world has it (a file without it is refused: it is required in `lighting`).
- **Volcanoes** (`terrain.volcanoes`: `Volcano`, `VolcanoKind`, `volcano_relief`; `PlanetSpec.volcanoes`, optional in a file): pinned at a lat/lon, a concave cone (`base_radius_m`, `height_m`) furrowed by gullies down its flanks, a bowl crater with a rim at its summit (`crater_radius_m`, `crater_depth_m`; the crater and the gullies fade with the level of detail as noise octaves do), on ground levelled toward its centre's height (`Planet.volcano_base`, read once at full detail: the same cone at every level). Applied at the end of `Planet.evaluate`, so the chunks, the queries, the collision, the shadow maps, the weather's relief and the preview all see them; the height bounds (`PlanetSpec.volcano_peak_m`) and the shadows' reach include them. A `kind` (`dormant`, `lava_river`, `erupting`) says what else one does. The volcanic planet has five, and its start moves to a lava shore at (-7.0, 30.2) with four of them in view.
- **Rivers, of water or lava** (`terrain.rivers`: `River`, `RiverPath`, `Lake`, `Liquids`, `trace_rivers`, `carve`, `liquid_surface`; `PlanetSpec.rivers`, optional in a file). A river pinned at its source is traced downhill once, when the spec is resolved (`PlanetSpec.river_paths`, derived like `sea_bias`, pickled to the workers): a fan of headings ahead, the lowest taken with some momentum, straight on through a pit up to `max_cut_m`; its surface the ground's running minimum (it never rises); it ends in the sea, in a crater's lake or at `max_length_m`. Its channel is carved in `Planet.evaluate` (a bed `depth_m` under the surface, banks blending back over three half-widths), fading out on a mesh too coarse for it, where it is painted on the ground instead, a few vertex spacings wide. A `lava_river` volcano holds a lake in its crater and sends a river from it (the lake low in the crater and the river from a vent on the flank: "The craters' lava lakes sit low", below). The liquid is the planet's own: water, or lava with a lava sea (`Terrain.liquid_kind`, the shaders' new `uLiquid`; `uSeaSurface` is back to whether there is a sea). The chunks' vertices carry the surface (`VERTEX_DTYPE`'s new `liquid`, 44 bytes; `chunk.c`'s `wb_chunk_pack` takes it, native ABI 14) and `terrain.vert` lifts them to it, as it lifts the seabed; the sea's near look and reflection stay the sea's. The volcanic planet's two `lava_river` volcanoes each have a lake and a river, one running into the lava sea.
- **Heat shimmer over lava** (`ocean.lava.HeatShimmer`; a lava block's optional `heat_shimmer`: `strength_px`, `max_distance_m`, `rise_px`, `speed`): `terrain_lava.frag` writes the heat into the view's alpha (as 1 - heat: full on the lava, falling up the shore, fading out toward `max_distance_m`; the clouds' blend hides it behind them), and a new first pass of the post chain (`post/shaders/heat_shimmer.frag`, `PostChain.set_heat`, `ReversedDepthCamera.set_heat`) pushes the pixels about with drifting noise where the air under them is hot. It runs only while a camera is low enough over lava, and the `render` settings' new live `heat_shimmer` knob turns it off. The scene buffer's sort moved from -3 to -5 to make room (`SCENE_SORT`), and a chain's default first sort from -2 to -4. The volcanic planet shimmers.
- **Magma on a surface of any size** (`magma_inputs(look, radius)`, `MagmaInputs.radius`): a look's heat range and mean brightness are measured over the surface's own sphere (1 for the sun, in its radii; a planet's radius in metres for a lava sea). Measured over a unit sphere, a lava sea's 300 m features hardly varied, so its heat clipped to one end: a flat white sea. The sun is unchanged.
- **Up to 10 atmospheres** (`atmosphere.MAX_ATMOSPHERES`, and the GLSL's `#define`; it was 2): `solar_system.yaml`'s third planet with air refused to load. The loops stop at the world's count, a ray missing an atmosphere costs one sphere test, and segments are folded near to far as they are found (`atmoCompose`) instead of two per-atmosphere arrays ordered by hand. Within 0.1 ms of the old limit at 2560x1440 on the home system ([atmosphere.md](docs/source/atmosphere.md#how-many-atmospheres)).
- **Rivers' and lakes' banks carry their level** (`liquid_surface`; the vertex `liquid` field): the vertices beside a river (out to `BANK_WIDTH` half-widths) or round a lake (`LAKE_BANK` radii) hold its level under their ground, so the mesh finds the shore between a wet vertex and a dry one from their heights against the liquid, as the sea's against sea level. A river was a string of beads where a dry neighbour's height above sea level pulled the shore onto the wet vertex. A lava river's banks glow from it (`shore_glow` and the heat shimmer fade with the height over the nearest lava).
- **Optional features in world files** (`config._OPTIONAL`): a top-level feature's key may be left out (the feature off) and an off feature is not written; inside its block every key is still required. `biome_tints` is the first.
- **The clouds move** with the game's clock (`load_world(clock=...)`, now reaching them: a pure function of the time, no state on the GPU; [design](docs/superpowers/specs/2026-12-02-cloud-motion-design.md), with a short review of the literature; docs: [Motion](docs/source/clouds.md#motion)). `world_builder.clouds.motion`: `CloudWind` (`boil`, `morph`, `at_deg`; `CloudLook.wind` and `PlanetClouds(wind=, clock=)`, world file `clouds.wind`, null: still); the winds are the weather's own at that point (`weather_winds` into `Winds`, `PlanetClouds.winds`: its geostrophic wind aloft for the low clouds, its upper wind at the fastest jet's speed for the high layer); `motion_at`, `CloudMotion`. The weather stands; the noise moves through it: the wind turns it about the planet's centre (`uCloudSpin`, the high layer's `uHighSpin`), octave 2 drifts against octave 1 (the shapes morph), octaves 3 and 4 and the billows rise and churn by genus (`BOIL_MPS`: cumulus boil, stratus calm) through `uGenusMotion`, each an offset wrapped to the noise's tile: no extra texture fetch. The light volume and the cloud shadow maps turn their charts with the clouds (`turn_chart_rows`) and are baked again past `SPIN_TOLERANCE` or `DRIFT_TOLERANCE` (`motion.stale`); the light volume's bake keeps the motion it started with. The resolve reprojects the history from where the clouds were (`CloudMarch.cloud_move`). The CPU's mirrors follow (`DensityField.spin`, `octave_shifts`; `noise.field_coords`, `octave_offsets`; `CloudMarch.moved_field`, the CPU shade's `moved_deck_field`, cached by `SHADE_SECONDS`). `PlanetClouds.set_wind`, `set_time`, `motion`. The shipped worlds' clouds move (`clouds.wind`, `boil` and `morph` 1). `noiseOffset` (a flat offset, never set) is gone. Cost at 2560 x 1440 (`cloud_bench.py`, frozen against moving, 300 frames, two runs): in real time within the runs' noise (-0.04 to +0.14 ms on the clouds, about 0.1 ms between runs); at 60 times, +0.05 to +0.25 ms (the light volume baked again about every second); the motion's CPU, 12 us to make plus the genera's rows
- `world_builder.clock.RealTimeClock`: a game clock with SpaceFlight's `GameTimeManager` signature (`get_current_time`, `get_time_step`, `pause`, `resume`, `is_paused`), a `scale` (time-lapse) and `set_time`, for apps without one. `demo_world.py` runs it (`]` / `[` twice or half as fast, `O` pause, `BACKSPACE` back to 0, HUD line; `--cloud-time`, `--time-scale`); the shots and benchmarks (`terrain_shots`, `cloud_bench`, `motion_shots`, `frame_profile`, `flight_bench`, `vegetation_bench`) freeze it at 0 unless asked (`tools.add_clock_arguments`). New `scripts/cloud_timelapse.py`: the clouds from fixed views every `--step` game seconds, to PNG
- **Empty-space skipping in the cloud march** ([clouds](docs/source/clouds.md#the-raymarch), "Empty-space skipping"): a coarse cloud-top cube map (`march.cloud_top_cube`, `uCloudTops`, 64 texels a face, built once with the weather: each sky band's highest top over each texel and its neighbours, from the coverage and a convective field's local top, `march.genus_tops`) lets a sample above it jump `march.cloud_top_skip` along the ray with one texture read (`emptySkip`, out to where the band's genera keep their shapes, `nearReach`; `uCloudDebug` bit 32768 turns it off). The genera's march was 95 % clear-air steps (the convective band's 8.3 km above fair-weather cumulus, and sky under no cover): at 2560 x 1440 it costs 1.95 ms instead of 3.4 from 20 km up and 2.04 instead of 3.5 at `clouds_low` (the cumulus cap: 1.48 and 2.70). The frame with the genera against the cumulus cap is now +0.4, +0.4, -0.6 and +0.6 ms at ground, in_clouds, clouds_low and high (was +0.5, +0.5, +1.3, +2.2). The look is unchanged within the jitter's noise
- `--genera {all,cumulus,stratiform}` on the scripts' quality options (`tools.add_quality_arguments`): the `CloudSettings.genera` cap for a run
- BACKLOG: salvage the reference shader `cloud_2`'s TXAA as a full-resolution temporal pass after the resolve
- `demo_world.py`: the sun swings round the home planet again, as `demo_terrain.py`'s did (held J / K its azimuth, I / U its elevation as seen from the point under the camera, below the horizon too; kept at its distance: `World.set_sun(..., about=home)`; a HUD line). FSR 1's sharpening moves from U / I to `,` / `.`
- BACKLOG: the user's review of the world file and the weather (local winds for the clouds and the waves, `has_ocean`, the `climate` / `weather` / `clouds` syntax, pins against features, no reference point, and the rest found illogical)

- **Hurricanes look like hurricanes** ([design](docs/superpowers/specs/2026-12-03-hurricane-look-design.md), reference `hurr_cross.jpg`). In the weather's maps (`synoptic.rules.tropical_structure`, `_tropical`): inside a tropical cyclone's reach (`TC_REACH`, 0.8 of its radius) its own pattern replaces the background's cover and depth (`_Canvas.replace`, `GenusFields.storm`; the layers' mesoscale texture is held off there), fading back over the reach's outer half: a clear eye, a full eyewall of depth 1, three log-spiral rain bands (`BAND_ARMS`, `BAND_PITCH_DEG` 15) at full cover with clear gaps, merging into an overcast core within `INNER_CORE` radii of maximum wind, a principal band leading, their edges bent by an unswirled texture (`STORM_TEXTURE`); depth 0.9 by the eyewall to 0.6 at the reach (`TC_BAND_DEPTH`); a thin cirrostratus canopy (`CANOPY_RADIUS`, `CANOPY_COVER`) with three more open outflow arms (`OUTFLOW_ARMS`, `OUTFLOW_PITCH_DEG` 35) and cirrus on their outer reaches, thin enough that the bands show from orbit. Round a tropical system the genus maps' texels are the weather's own at each direction, not upsampled from the 256 cube (`weather.synoptic_channels`, `storm_texels`): the eye stays clear at 512
- **The clouds swirl round a hurricane's eye** (`motion.weather_swirls`, `Swirl`, `cloud_swirl.glsl`; [clouds](docs/source/clouds.md#motion)): within a tropical cyclone's reach the noise turns about the eye's axis at the storm's own angular speed (a table of 16 samples, dense near the eyewall, from its gradient wind over the whole reach; the high layer and the far masses do not swirl), tapering to the rigid wind at the reach (`noise.SWIRL_TAPER`). The rotation's shear is reset by two phases half a period apart (`motion.swirl_phases`, `SWIRL_PERIOD_S` 600 s), cross-faded for 30 s twice a period (`SWIRL_FADE`, 10 % of the time) with Heitz and Neyret's histogram-preserving blend of the raw noise (`noise.hp_blend`, `swirlBlend`): the bands stay, the clouds flow round through them, the coverage holds. The view's column and billows blend the two in a fade (each in a loop over the phases); the sun's and the shadows' marches take the heavier phase, turned once a march (`swirlTurnAt`), and the bakes are made again when it changes, once a half period (`motion.stale`). The phase is passed, never kept in a global. **Compiled in only where needed** (`CLOUD_SWIRL`): the march's `_swirl` variants (`march_fragment(..., swirl=True)`) only over the view's rectangle a storm's reach can be in (`motion.swirls_in_view`, `motion.swirl_hull`, `march.swirl_screen_rect`; `_MarchLayer.set_swirl_rect`: a scissored second card, the plain march discarding its pixels by the same test, `uSwirlRect`), and the light volume's and the shadow maps' bakes; the terrain's, the models' and the ground pass's shaders read the rigid wind's field. Up to `MAX_SWIRLS` (4) storms, the strongest. The CPU's mirrors take the heavier phase (`DensityField.swirl`, `noise.swirl_points`, `CloudMotion.swirls`, `phases`, `motion.swirl_rows`; `shadow_defaults.still_swirls`). Cost (`frame_profile`, 2560 x 1440, clouds column, one phase, against no swirls; two interleaved rounds): clouds_low looking at the storm 3.4 against 3.1 ms, orbit 1.25 against 0.96, from 150 km with the storm filling much of the view 2.84 against 2.1 (the variant over the whole view: 4.3, 1.55, 3.27); away from storms unchanged. The fades (10 % of the time) cost about 1 ms more inside a storm's reach while they last
- `planet.yaml` pins a hurricane at 15 N, 51 E (a pin refits the jets: the shipped weather changes with it)
- `planet.yaml` pins a cumulonimbus at 15 N, 83 E (a `tower_pin`, 6 km radius, full core cover; a tower pin is painted over the weather and does not refit the jets; drawn under the `stratiform` and `all` genera caps)
- **Lava rivers flow downhill** (`terrain.rivers.liquid_flow`; a lava look's required `river_current_texels`, 3 on the volcanic planet): each river vertex carries its current (`VERTEX_DTYPE`'s new `flow`, four bytes, the direction downstream in the planet's axes times its speed; 48 bytes a vertex, `chunk.c` packs it too, native ABI 15), and the magma's reads there slide down it (`magmaHeatDrifting` in `magma.glsl`, `magma.heat(..., drift=)`): faster where the river is steep (full at `FLOW_FULL_SLOPE`, at least `FLOW_MIN`), still in the lakes and tapering to nothing over its first and last `FLOW_TAPER` widths, so the river's crust meets the still sea and the lake without a seam.
- **The craters' lava lakes sit low** (`rivers.LAKE_DROP` 0.45 of the crater's depth under its rim, on every `lava_river` volcano; an `erupting` one holds no lake, river or seep: its crater feeds its pyrocumulus): the river no longer spills over the rim's lowest point but leaves from a vent on the flank, where the ground first falls `SEEP_DROP_M` under the lake, within `SEEP_REACH` crater radii.
- **Lava seeping down the `lava_river` volcanoes' flanks** (`ocean.lava.LavaSeep`; a lava block's optional `seep`): thin, meandering glowing rivulets from under the rim, in lanes round the cone, some lit (`active_share`), each its own length (`reach`), pulses running down them (`speed_mps`, `pulse_m`); drawn by `terrain_lava.frag` (`volcanoSeep`) on the first `MAX_SEEPING` (8) `lava_river` volcanoes, nothing for a look without it.
- **Rougher volcanoes** (`volcanoes.DETAIL_GAIN`, `GULLY_OCTAVES`): the ground's small relief (its `detail` band) is no longer levelled under a cone but kept on it at a quarter of its height up the cone (`DETAIL_GAIN` 0.25, a tenth of the first try's 2.5, which looked far too rough), none in the crater (its floor stays under its lake); its ranges and hills are still levelled (they vary by 1-3 km under the volcanic planet's cones, as much as the cones). The gullies are deeper (`GULLY_DEPTH` 0.07) and five octaves. The height bounds would allow for a gain over 1 (`PlanetSpec.volcano_peak_m`). A lava river's vent is the nearest point under its lake every way round the crater, on the ground the river is traced on.
- **The lava lights the clouds over it and the ground round it** (`ocean.lava_light`, a lava look's optional `glow`: `LavaGlow.cloud_gain`, `ground_gain`; `shaders/lava_light.glsl`; [clouds](docs/source/clouds.md#lighting), [world file](docs/source/world_file.md)). A cube map bakes the share of the ground that is lava round each direction at four radii (`lava_share_cube`, 256 a face, about 5, 9, 19 and 38 km on the volcanic planet; the sea's share smooth across the coasts, `COAST_BAND_M`; the rivers and the `lava_river` craters' lakes splatted in by area; each level the one before averaged on padded grids, seamless across the faces; 1.4 s once a process). A glowing plane lights a point z above it mostly from within about z: the clouds (`cloud_shading.glsl`'s `lavaUnderglow`, the march and the deck) take the lava's light times the share within their height, full at a column's base, 0.15 at its top (`LAVA_LIGHT_TOP`); the ground (`terrain_frag.glsl`, the lava variant) the share within its height over the lava, besides the shore's uplight. Its colour is the lava's far hue at the emission gain's luminance (`lava_light_colour`: its textured look's orange on screen; its mean radiance alone is the dark crust's deep red, which lit the clouds blood red). An erupting volcano's open vent lights its pyrocumulus from close by (`VENT_GLOW` 10 times the vent's area, as `1 / (d^2 + vent^2)`): the column's foot glows orange; the bake leaves those craters out. The volcanic planet: `cloud_gain` 0.5, `ground_gain` 2.5 (its basalt is dark). Shot tool frame times unchanged (7.3-8.3 ms at 1600 x 900).
- **Lightning is seen only within 2000 km** (`lightning.LIGHTNING_REACH_M`, `in_reach`): a storm farther from the camera neither flashes in its clouds nor strikes (`LightningScheduler.flashes`, `PlanetClouds._update_lightning`); from orbit, only the storms below, not the whole lit hemisphere's.
- **Pyrocumulus over the erupting volcanoes** (`genera.PYROCUMULUS`, `TOWER_SPECIES`, `pyro_rows`, `pyro_lean`, `PYRO_FLARE`, `PYRO_SHELF_SHARE`, `PYRO_LEAN`, `Feature.base_m`, `vent_radius_m`; `climate.eruption_features`; `rivers.crater_lake`, `find_lake`; [clouds](docs/source/clouds.md)): each erupting volcano stands a cloud of the weather's, a cumulonimbus in the genus maps (five crater radii, 6 km at least, wholly covered), its column rooted in its crater where a lava_river volcano's lake would be (0.45 of the crater's depth under the rim; it holds no lake, river or seep): nothing under that level, then a convective stem, the cumulus field's own noise and billows (cauliflower), meeting the threshold about a funnel from a vent 0.6 of the crater's radius, flaring to the full radius at the convective slab's top (its radius as the 2.5th power of the share of the way up). The funnel is loose: the column's bias falls `PYRO_LOOSE` (0.12 noise units) a funnel radius out and rises at most `PYRO_CORE` (0.35) inside, so the noise moves its edge by a good share of its radius; held tight at the vent (`PYRO_TIGHT` 0.6, loosening over the first 30 % of the way up) so its foot stays in its crater. No anvil shelf, nor the anvil's smoothing, under 60 % of the way up (`cloud_field.glsl`'s `pyroColumn`, `anvilWeightAt`, `fieldBiasAt`, in the view's column, its billows and every sun and shadow march; `uPyroCount`, `uPyroSite`, `uPyroShape`, `uPyroLean`, up to 4; `shadow_defaults.no_pyro`). The column leans downwind, its axis moving by `PYRO_LEAN` (0.5) of its radius at the top at the jets' fastest, as the 1.5th power of the share of the way up; its maps, and its anvil with them, are centred over its leaning top. Its anvil streams downwind as a cumulonimbus's. It holds a thunderstorm (`lightning.STORM_GENERA`: its storm from the shelf's lowest up). The volcanic planet's erupting volcano at (-6.4, 33.4) is 2 km lower (`height_m` 2500), so its column shows under the anvil.
- **A cumulonimbus's anvil no longer steps along the cloud maps' texels** (its plume downwind, a pyrocumulus's too, seen from above as a staircase): the march, the deck, the flash pass and the shadows' chord read a genus only where its bilinear coverage was over 0, which along a zero-coverage region's edge is the texels' outline, so the anvil's shelf, spreading past the columns, was cut there. They now read it where its coverage or its anvil's spread is over 0 (`cloud_field.glsl`'s `weatherHolds`), and the empty-space skip's top map holds the slab's top under the shelf too (`march.genus_tops`). The convective features' maps (coverage, depth, the anvil's spread) are averaged over a texel's footprint, as the hurricanes' are (`genera._feature_profile`, `weather._storm_stencil`): the tower's rim no longer steps either.
- **The convective clouds' maps are read through a cubic B-spline** (`cloud_field.glsl`'s `cubeBSpline`, four bilinear fetches in the face's plane; CPU twin `weather.sample_cube_smooth`, read by `noise`'s slab density and `field_setup`'s shadow channels): the weather cube (coverage, shift, depth, the anvil's spread) wherever the march, the deck, the shadows and the lightning read it. A cumulonimbus's 6 km disc on 1.85 km texels was a diamond from above; its contours are round now. Measured with the shot tool (1600 x 900): the top-down view of the volcanic pyrocumulus 6.85 ms (7.13 bilinear).
- **Volcanoes are not round** (`Volcano.outline_irregularity`, `outline_lobes`, `Volcano.outline`, `volcanoes.OUTLINE_SHARES`; world file keys, required on each volcano): a cone's radius varies round it by three harmonics of the angle about its centre, `outline_lobes`, one more and twice and one more times round, sharing `outline_irregularity` (the most it wanders, a share of its base radius) 46, 35 and 19 %, at phases of its own position; round within 1.5 crater radii (the rim and the lake stay circles), wholly irregular by 3. The volcanic planet's: 0.25 and 2.
- **Lava spatter** (`ocean.spatter`: `LavaSpatter`, `SpatterNodes`, `bomb_records`, `bomb_position`; a lava block's optional `spatter`): bombs thrown from each active volcano's crater in bursts on ballistic arcs (an erupting one's `bombs`, a `lava_river` one's 30 %), bright orange at launch, cooling to a dull red (`cooling_s`; the volcanic planet's twice as fast on the same arcs: `launch_speed_mps` [80, 220], `gravity_mps2` 39.24, `cycle_s` 12, `cooling_s` 7.5), each a streak along its motion at least a pixel wide (`shaders/spatter.vert`, `.frag`), a pure function of the game time with no state; drawn as lightning's bolts are (brighter-of blend, the scene in front hides them, the clouds in front fade them), within `max_distance_m` of their vent. `Terrain.camera_planet`.
- Physics helpers for client games on `World` (#76), beside `up_at` and `altitude_at`, each by the nearest body: `gravity_at(point, g_constant=1.0)` (the bodies' gravity vector, the field `up_at` reads, which now goes through it; zeros in open space), `in_atmosphere_at(point)`, `air_density_at(point)` (relative to sea level's: `exp(-h / rayleigh_height_m)` over the height above sea level, 0 above the top of the air), `temperature_at(point)` (degrees Celsius: the terrain's climate at sea level cooled by its lapse rate, floored at `ABSOLUTE_ZERO_C`; 0 in open space and near a body without terrain) and `wind_at(point)` (zeros: not modelled yet). A stable interface: what is not modelled gives 0. Docs: `world.md`
- **Prominences as magnetic loops** (#61): `world_builder.sky.prominences`, `sky/shaders/prominences.glsl`. `StarLook.prominences` (required keyword, None for none; world file `star.prominences`) is a `ProminenceLook` (`count`, `gain`, `colour`, `opacity`, the kinds' shares `arch`, `arcade`, `hedgerow` and `erupt`, `height`, `span` (in heights), `thickness`, `arcade_loops`, `arcade_spacing`, `threads`, `thread_contrast`, `foot_glow`, `flow_speed`, `lifetime_s`, `eruption_speed`, `seed`). `instances(look, time)`: `count` slots, each one prominence at a time that fades in, grows, lives and fades out over its lifetime, then is replaced elsewhere (a pure function of the time: no state, no pop); feet in the sunspot latitudes, in the star's turning frame; erupting arches lift, swell, twist and fade; gas streams down the threads. Each is a volume of threads (the magma's noise volume read 12 times longer along the loop than across) along a circular arc (an arch), several side by side (an arcade) or a sheet under it (a hedgerow), brighter at the feet; marched inside its bounding sphere only, on a grid of distances from the camera (no edge where a sample count changes), stopped at the surface; a tube under its pixels widened and thinned, its threads faded to their mean (no shimmer). Shown through the tonemap per channel as the disc's relief (yellow to white where dense, deep red where thin), over the disc too and the sky dimmed through them (`sunProminencesAlong`; `sky.frag` and `sun.frag` the same: no seam). `ProminenceInputs` (on the sky's node): the instances made 4 times a second, their flow moved every frame. `SunImpostor(prominences=)`, `set_prominences`, `frame_at`, `time`; `demo_world.py`'s P toggles them (HUD); `terrain_shots.py` poses `prominence` and `prominence_under` (`tools.prominence_view_pose`, `pose_looking_at`). `SunSettings.prominence_steps` is now the march's density. The old prominences are gone: `SunSurfaceLook.prominences`, `prominence_cover`, `prominence_colour`, `sunProminences`, `sunProminenceSteps`, `sun_surface.prominences`, `prominence_threshold`, `prominence_noise(_texture)`, `prominence_steps`, `uProminence*` (they were a noise of direction, cut over a near camera's horizon). Cost at 2560 x 1440: the sky pass at 3 radii 1.61 ms (1.57), a loop filling the screen 5.6 ms a frame. Docs: [The sun](docs/source/sun.md), `world_file.md`
- The sun can be a sphere with a position and a radius (#61, [SUN_PLAN.md](SUN_PLAN.md) part A): `SunLook.position`, `radius`, `reference_distance` and `gain_points` (world file keys of the same names; a sun at infinity keeps `direction` and `angular_radius`, a positioned one sets them to null). `world_builder.sun.SunGeometry` gives what any point sees of it: the direction to its centre, the disc's angular radius asin(R/d), and the brightness gain (d_ref/d)^2 times an artist's curve in log-log, with a 1D table of that curve for the shaders. The shipped worlds now have the Sun's radius, placed so their first body (the origin in `deep_space.yaml`) sees today's 0.55 degree disc in today's direction. The shipped worlds look as before from their first body
- A sun with a position is seen where it is (#61, SUN_PLAN.md part B): each body takes the direction and brightness gain at its centre (its terrain, air, clouds, mountain shadow maps; `Body.sun_direction`, `Body.sun_gain`), the sky the camera's (direction and disc size, every frame), the asteroid rocks and the game's shaded models per pixel (`sun.glsl`'s `sunAt`, bound by `Shadows.bind`: `uSunCentre`, `uSunRadius`, `uSunGain`, `uSunGainRange`), Panda3D's lights and tracked nodes at their own places, the eclipses' penumbrae by the disc's size at each point (`Shadows.sun_angular_radius_at`, `set_sun_geometry`; the casting bodies' cones from each caster's centre). The brightness gain scales the air's `sun_intensity` (`Atmospheres.set_sun_gain`), the clouds' sunlight, the terrain's and the fields' sun colour and the bodies' sky light. `World.set_sun(direction, about=None)` moves a positioned sun round a body (the nearest to the camera) at its distance; new `World.set_sun_position`. `World.sun` is the direction from the camera. A sun at infinity draws exactly as before
- An auto-exposure for a sun with a position (#61, part C): `ExposureLook` (world file `exposure:`; `World(exposure=...)`), a factor `gain(d_camera)^-compensation` clamped and eased over `adaptation_s`, times every part's own exposure, through new `set_exposure` setters (`Sky`, `Terrain`, `Sea`, `ModelLighting`, `CloudMarch`/`PlanetClouds`, `AsteroidField`). 1 near the reference distance (within 0.1 %), so the shipped worlds are unchanged; `World.exposure` gives the factor
- The sun is drawn as a sphere by its own impostor (#61, part D: `world_builder.sky.sun.SunImpostor`, `shaders/sun.vert`, `sun.frag`, `sun_surface.glsl`): a cap of the sky round the sun, drawn after the sky sphere and before the stars, with the disc as a ray-sphere hit (antialiased by the pixel's footprint), limb darkening per channel (`SunSurfaceLook`, world file `sun.surface`: `limb_u`, `limb_v`, normalised to a uniform disc's light), the low sun's redder rim and glare as before, and a lens glare in space too (`glare`). A positioned sun's disc writes its depth: a nearer planet hides it, it hides a farther one and the stars behind it. In the sea's reflection with the sky. The glare is drawn by the sky on its own pixels (`sun_surface.glsl`'s `sunLightAlong`, shared), so the impostor's cap is the disc and 8 pixels. New settings section `sun` (`SunSettings`: `glare`, a kept choice; levels come with part E). The sky sphere no longer draws the disc (`sky.frag`; `Sky(sun_angular_radius=...)` removed; the sky's colour and display shared as `sky_along.glsl`'s `skyAlong`, `sky_common.glsl`'s `skyDisplay`)
- The sun's surface (#61, part E: `sun_surface.glsl`'s `sunSurface`; CPU twins in `world_builder.sky.sun_surface`): granulation (3D cellular noise on the turning sphere, crossfaded between two seeds over a granule's life; a finer octave at `detail` 3), the supergranules' bright network, sunspots (umbra and penumbra in the 5-35 degree bands, their threshold set from `spot_cover` by the twin) and faculae bright toward the limb. Each layer fades to its mean once its features are under ~2 pixels (`sunFadeIn`): no shimmer in motion (half a pixel's move flickers 3 to 10 times less than unfaded). A disc large on screen (16 to 96 pixels in radius and up) is shown darkened by its relief (limb and surface, 1 at a smooth disc's centre), as through a filter; a small one stays the overexposed white of part D. The sun turns about its `pole` (`rotation_period_s`). `SunSurfaceLook` gets `pole`, `rotation_period_s`, `seed`, `granule_size`, `granulation`, `granule_lifetime_s`, `supergranule_size`, `supergranulation`, `spot_cover`, `faculae`; `SunSettings` gets levels again (`detail`)
- What is above the sun's surface (#61, part F): the chromosphere (a thin red shell's column, exact and box-filtered over the pixel), prominences (a march of `prominence_steps` through the 1 to 1.3 radii shell beyond the limb) and the corona (its r^-k light integrated along the ray over the angle, `corona_steps` samples carrying its streamers: right from afar and from inside it, to `corona_reach`). They show round the moon in a total eclipse and near the sun. The sky draws them on its pixels (`sun_surface.glsl`'s `sunAboveAlong`, as the glare), the impostor over its cap (the disc and 8 pixels): no sky drawn twice, and like the glare they stop at what is in front of the sky. `SunSurfaceLook` gets `chromosphere`, `chromosphere_height`, `prominences`, `prominence_cover`, `corona`, `corona_falloff`, `streamers`, `corona_reach`; `SunSettings` `prominence_steps`, `corona_steps`
- A big sun lights as a sphere (#61, part G): `shaders/sun_light.glsl` (twins in `world_builder.sun`): `sphereLightCosine`, the sphere's closed-form light on a surface as it sets (Snyder; Frostbite), N.L exactly while its disc is wholly up, in `pbrSun` and `objectLight` (the terrain, the models, the asteroids); the PBR highlight from the disc's point nearest the reflected ray, its lobe widened by the disc (Karis' representative point and normalisation). `atmoSunlight` and its twin `Atmospheres.transmittance_to_sun(..., sun_radius)` let through the disc's share above the geometric horizon, along that part's middle. Eclipses of two large discs are the exact overlap of caps of the sphere (`shadows.cap_coverage`, in a well-conditioned form: two sectors less L'Huilier's excess), the flat discs' as before below 0.05 rad (within 1e-4). `Shadows._cull` takes the true penumbra cone of a sphere lit by a sphere (it missed bodies near its edge). At 0.55 degrees: the terminator's last half degree is softer and very smooth highlights slightly wider; the rest unchanged
- The objects' shadows have the sun's penumbra (#61, part H): `casterShadow` searches the blockers' depth (the same map read raw, `uCasterDepth`), makes the penumbra as wide as the depth behind them times tan of the sun's angular radius, and filters n x n comparisons over it (PCSS); wider than a quarter of the map, the shadow is lightened as the true one would be; under 1.5 texels, the sharp 3 x 3 of before. New `ShadowSettings.caster_soft_samples` (LOW 0, MID 3, HIGH 4, ULTRA 6); `CasterMap.update(..., sun_angular_radius=)`, `CasterMap.soft_samples`. Today's sun now gives a ship 30 m up a 0.3 m penumbra
- A sun with a position is a body (#61, part J): `SunLook.mass` or `density` (world file keys; at most one, none at infinity), `World.sun_body` (`SunBody`: position, radius, mass). `World.gravity_field` and `up_at` take its pull when it has a mass; `nearest` (new `sun=True`), `altitude_at` (over its surface) and `far_distance` count it; `enable_collision(..., sun=True)` makes it solid: a plane tangent to its surface under the camera, moved every frame within the bodies' collision range (exact to centimetres where a 700 Mm sphere in float32 is off by tens of metres), its owner tag the `SunBody`, `Collisions.sun`. It is no light group, casts no eclipse on itself, and has no terrain, air or shadow map. The shipped worlds' suns have no mass (see SUN_PLAN.md's questions)
- Near the sun (#61, part I): `worlds/near_sun.yaml` (the home planet and its moon 3 sun radii from the Sun, 39 degrees across, with its mass; a field of rocks beside them); `terrain_shots.py` poses `sun_far`, `sun_10r`, `sun_3r`, `sun_1_2r` (a positioned sun's radii from its centre, off the line to the home planet: `tools.sun_view_pose`) and `eclipse_corona` (in the moon's shadow in space, where the moon looks 5 % wider than the sun: its corona round it), skipped at infinity; `flight_bench.py --flight sun` (from 10 radii toward it, until 1.5); `frame_profile.py`'s `sun` column; the docs: [The sun](docs/source/sun.md) new, `world.md`, `object_lighting.md`, `shadows.md` (its status table brought up to date: rings and objects' shadows done). `demo_world.py` keeps the nearest planet (`nearest(..., sun=False)`)
- The shipped worlds' sun is the Sun at 1 AU from their first body (its radius: 0.267 degrees of radius, its real size; it was 0.55, twice too big) with its mean density (`density: 1408.0`: it pulls); their light at the first body is unchanged. `near_sun.yaml` takes the same density, and the shipped worlds' former sun (0.55 degrees of radius from its home planet; it was 3 sun radii away). `demo_world.py`'s altitude, flight speed and floor switch to the sun when its surface is nearer than the planet's (the HUD shows it)
- A hard edge where a dim gradient crossed the tonemap's black floor (the "square" round the eclipse, the edge of the sun's glare and of the nebula's clouds): the ACES fit (`aces_tonemap`) crushed v < 0.00325 to black and rose almost vertically above it. Under v = 0.01 the curve is now a power of v of the same value and slope there (`ACES_TOE`, `ACES_TOE_VALUE`, `ACES_TOE_POWER` in `display.glsl` and `ocean.py`), undone by the sea's `aces_inverse`; above it unchanged. The darkest pixels everywhere (night, space) are lifted a little: what was crushed to black now shows
- Flying through the sun: the demo's floor saw only where a frame's move ended, so one fast frame crossed the whole sun; the move now stops at its surface (`_short_of`). The world's collision for it holds the sun's whole sphere beyond the tangent plane's 10 km (it was stashed: a fast mover skipped the plane)
- A key given twice in a world file (or a file it links) was silently the last one (YAML's way): `near_sun.yaml` had two `exposure` keys. Every YAML the library reads (world files and the files they link, the terrain's `textures.yaml`) now goes through one strict loader, `config.parse_yaml` / `config.load_yaml` (`yaml.safe_load` but for that), which refuses it, naming the file, the key and its line; the tests read YAML through it too
- A faint red circle round the direction away from the sun: rays leaving it pass its axis within a radius of its centre behind the camera, and the corona was cut there (as if into the disc) while the chromosphere's red rim was drawn. Both now look only ahead of the camera (`sunAboveAlong`, `sunCorona`: the disc only when its closest approach is in front)
- `demo_world.py` treats a sun with a position as a body for all but its light: the nearest body counting it (`demo.body`) gives the HUD's lat/lon and altitude (heliocentric, the world's axes), the local up and heading, the printed pose (`--body sun --lat .. --lon .. --alt ..`, which `--body sun` reads back) and the orbit jump; `demo.planet` is the nearest planet, for its terrain (the scripts that read the ground use it)

### Changed
- **Far lava, the colour of the near lava on screen** (`MagmaInputs(look, radius, shown)`, `magma_inputs(..., shown)`, `LavaSurface(..., exposure)`; `uMagmaMean` is RGBA). A faded field is the colour of its mean heat: on screen, through the tonemap, the volcanic lava's flat far sea was (0.99, 0.68, 0) where the textured lava averaged (0.50, 0.20, 0), yellow against red. The mean table is per channel now (every look: its mean colour the near hue at every footprint, the sun's too, within 2 %); a lava's is further matched through the display's ACES at `emission_gain` times the body's `exposure`, the light the screen emits the same near, between and far (within 3 %), the blue its hot cracks' white gives added by luminance (the table's alpha), so the crust stays black.
- **The textured lava reaches further**: its features fade by the pixel's area (the geometric mean of its two axes), not its longer axis, which at a grazing angle is many times the other (the 300 m rafts went flat at about 25 km at a 6 degree pitch; now about three times as far).
- **The clouds' clock runs 4 times the game's** (`clouds.planet.CLOUD_TIME_SCALE`, every planet): their drift with the wind, their boiling and their morphing; the lightning keeps the game's time. Their baked decks go stale (`motion.stale`) four times as often in game time.
- The volcanic planet's look: its lava flows 16 times faster (each magma scale's `period_s` divided by 16: 11.25, 2.5, 0.75 s); its ground is dark grey, not brown: `biome_tints` per channel against each material's own colour (desert [0.023, 0.04, 0.14], the orange sand about 0.016 and a little cool; rock [0.066, 0.074, 0.085], about 0.01; beach [0.019, 0.024, 0.052]), and thinner, greyer air, whose brown veil made the dark ground read brown (`rayleigh_per_m` [3.5, 2.9, 2.4]e-6, `mie_per_m` 6e-6, `mie_extinction_per_m` 9e-6, `scattered_sunlight_gain` 14); a stronger red ground light (`ground_ambient_light` [0.5, 0.15, 0.07]); fewer, darker clouds (`background_bias` -0.3, `over_sea_gain` 0.05, `cloud_albedo` [0.1, 0.095, 0.09]). Less flat land: `mountain_coverage_bias` 0.7 (was 0.35), `hills_height_m` 1000 (450), `detail_height_m` 90 (55): the share of land under a 5 degree slope (1 km baseline) fell from 37 % to 12 %.
- `aces_inverse` moved from `sea.glsl` to `display.glsl`, beside the tonemap it undoes, with `displayAddLight` (light added to a display colour as if in its linear light).
- **`three_planets.yaml` is now `solar_system.yaml`**, with the volcanic planet in it (45,000 km from home); the scripts' default world, the tests and the docs follow.
- **World files: no reference point, no `has_ocean`** ([design](docs/superpowers/specs/2026-12-02-world-file-climate-design.md)). A planet's origin is lat 0, lon 0: `PlanetSpec.reference_lat_deg` / `reference_lon_deg` are gone, every `BodyChart` (`WorldSpec.chart`, levels' positions in chart metres) is charted from (0, 0), the sea's swell drifts on the frame there. **SpaceFlight's levels move** until they are re-placed. A body has a sea when it has an `ocean`: `terrain.has_ocean` is no longer a file key (`PlanetSpec.has_ocean` is set from the body; a bare terrain config may still give it). The tools start where they did on the shipped worlds through `world_file.SHIPPED_STARTS` / `shipped_start(path)` (`WorldDemo.home_point`); `preview.render_map` takes its centre.
- **World files: one `climate` block, every key explicit** (`world_builder.climate`). A body's `climate` holds its terrain's temperatures and humidity and its `weather`, which holds `pins`, `upper_wind` and `clouds`; `BodyLook.climate` replaces `BodyLook.clouds` (`CloudLook` is gone). **The terrain has no `climate` key any more**: `ClimateParams` is `temperature` (`TemperatureParams`: `sea_level_mean_c`, `regional_variation_c`, `equator_to_pole_difference_c`, `altitude_cooling_c_per_m`, `regional_wavelength_m`, `regional_octaves`) and `humidity` (`HumidityParams`: `planet_mean`, `regional_variation`, `regional_wavelength_m`, `regional_octaves`), given in the body's `climate` and handed to its terrain (a body with terrain needs one; `climate.weather: null` for no weather; `BodyLook(climate=)` replaces `spec.climate`, `ClimateLook.of(spec, weather)` keeps the spec's). The weather (`WeatherLook`): `seed`, `snapshot_time_s` (was `time_s`), `pressure_systems` (`systems`), `thermal_equator_lat_deg` (`season_deg`: the latitude the belts are centred on), `pins`, `upper_wind` (`UpperWindLook`: `jet_stream_by_latitude`, was `jets`; `pressure_system_wind_ratio`, `jet_vortex`), `clouds`. The clouds (`CloudsLook`): `noise_seed`, `convective_base_altitude_m` (was `altitude_m`), `stratus_base_altitude_m`, `cover` (`CloudCoverLook`: `background_by_latitude` was `zonal`, `background_bias` `amount`, `edge_softness` `contrast`, `dry_air_factor` `dry_floor`, `hot_desert_loss` `desert_clearing`, `over_sea_gain` `maritime`, `windward_slope_gain` `orographic`, `windward_slope_scale` `orographic_slope`, `terrain_smoothing_wavelength_m` `climate_wavelength_m`, `mesoscale_wavelength_m` and `mesoscale_strength` the `meso_*`), `cirrus_family` (`CirrusFamilyLook`: `base_altitude_m` and `thickness_m` (the slab), `background_by_latitude`, `background_bias`, `pressure_system_share` (`shield`), `mesoscale_strength` (`meso`)), `motion` (`CloudWind`: `boiling_rate_factor`, `morphing_rate_factor`, were `boil` and `morph`; `at_deg` gone: the winds are read at lat 0, lon 0 until the local wind), `lighting` (`CloudLightingLook`: `cloud_sunlight_gain`, `cloud_skylight_gain`, `cloud_base_skylight`); the clouds take the body's `exposure`. Pins and the genera's features are one list, `weather.pins`, of `system_pin` (a synoptic preset, `long_axis_heading_deg` a compass bearing) and `tower_pin` (a genus's disc, `core_coverage`), both at lat/lon. Null seeds derive from the planet's. The weather decides the genera and the cirrus: `cloud_type`, `cirrus` and the `genera` block are gone, and the world files' `genera.wind` (the anvils' override): the weather's upper wind blows them. **`CloudSettings.genera` caps the genera** (Restart): `cumulus` (LOW and MID: no genera, one cumulus field on the weather's cover under the weather's cirrus, the old path and its cost; tower pins are not drawn), `stratiform` (HIGH: the convective clouds and the stratus family), `all` (ULTRA). The cumulus cap costs what the old path did (three_planets, HIGH settings, old seeds, 2560 x 1440, median frame: ground 10.2, in_clouds 9.8, clouds_low 8.3, high 7.3 ms, against 10.5, 10.0, 8.5, 7.3 before the change). The HIGH and ULTRA presets now draw the weather's genera, 0.1-1.7 ms more (10.3, 10.3, 9.7, 9.0 ms; BACKLOG: the genera march's cost). `PlanetClouds(high_slab_m=)`, `CloudMarch(high_slab_m=)`, `genera.weather_cirrus(weather, high_slab_m)` and `check_layers(..., high_slab_m)`: a march without genera draws the weather's cirrus at the climate's slab.
- **World files: every other vague key renamed to say what it is** (78 keys; the list is in the [design](docs/superpowers/specs/2026-12-02-world-file-climate-design.md)'s last section). Some of them:
  - body: `ambient` → `ground_ambient_light`;
  - atmosphere: `mie_g` → `mie_anisotropy`, `sun_intensity` → `scattered_sunlight_gain`;
  - ocean: `wind_dir` / `wind_strength` → `wave_wind_direction` / `wave_wind_alignment`, `fm_depth_rad` → `swell_phase_modulation_rad`;
  - elevation: `plates` → `tectonic_plate_count`, `dunes` → `has_dunes`;
  - stamps and paints: `blend` → `blend_mode`, `strength` → `paint_opacity`;
  - the star: `limb_u` → `limb_darkening_linear`; the corona's `helmet` → `helmet_brightening`; the prominences' `count` → `alive_count`;
  - the sky: `star_brightness` → `procedural_star_flux`; the starfield's `stars` → `star_count`, `red` / `blue` → `red_star_share` / `blue_star_share` (the shares of tinted stars: the files' comments called them the nebula's);
  - asteroids: `lumps` → `lump_amplitude`, `kappa` → `axis_concentration`; the field's `ambient` → `rock_ambient_light`, `haze` → `draw_far_rocks_as_haze`.

  The code's fields and arguments of the same names follow (`OceanLook` and `Sea`, `SkyLook` and `Sky`, `Starfield`, `ElevationParams`, `CoronaLook`, ...). An old key is an unknown key.
- **A weather pin's `heading_deg` is a compass bearing** (degrees clockwise from north, as the winds'; null: 90, east, as before). It was an angle from east toward north: an old 30 is now 60.
- `clouds.weather.derived_seed(planet_seed, part)`: the weather's and the clouds' seeds from the planet's (a world file's null seeds; see below).

- The cirrostratus veil streaks along the local upper wind (`highWind`, as the cirrus's), not the layer-wide `uHighJet`: round a cyclone it streaks round the eye (`alongJet` is gone)
- **World files and looks made consistent: units in every name, ranges as lists, `terrain`, `auto_exposure`, star names** (#61). Breaking for world files and for code building looks; the shipped world files are migrated.
  - **Units**: every dimensional field names its unit in a short SI-style suffix, and its world file key is the same: `_m`, `_kg`, `_kg_m3`, `_deg`, `_rad`, `_s`, `_c`, `_k`, `_per_m`, `_per_s`, `_per_km`, `_mps`, `_c_per_m`, `_rad_per_s`, and `_radii` (or `_heights`, `_diameters`, `_texels`) for a length in a body's own units. E.g. `BodyLook.position_m`, `mass_kg`, `radius_m` (file: `density_kg_m3`); `FieldLook.position_m`, `far_m`; `KeepOut.centre_m`, `radius_m`, `end_m`; `StarLook.reference_distance_m`; `SkyLook.star_hpr_deg`; `CloudLook.altitude_m`; `PlanetSpec.radius_m`, `reference_lat_deg`, `reference_lon_deg`, `stratification_mps`; every length of `ElevationParams` (`mountain_height_m`, ...); `ClimateParams.temperature_mean_c`, `lapse_rate_c_per_m`, ...; `Stamp.height_scale_m`, `height_offset_m`, `falloff_m`; `Placement.lat_deg`, `lon_deg`, `width_m`, `height_m`, `rotation_deg`; `AtmosphereParams.height_m`, `rayleigh_per_m`, `mie_per_m`, `ozone_per_m`, ... ; `WeatherSpec.season_deg`, `meso_wavelength_m`, `climate_wavelength_m`; `WeatherPin.lat_deg`, `lon_deg`; `GeneraSpec.focus_deg`, `stratus_altitude_m`, `high_slab_m`; `Feature.east_m`, `north_m`, `radius_m`; `OceanLook.swell_amplitude_m`, `swell_scale_per_m`, `foam_speed_rad_per_s`, `near_band_m`, ...; the asteroid shapes' `half_size_m`, `edge_m`, `thickness_m`, `radial_edge_m`, `Clumping.scale_m`, `Density.dust_per_km`, `FieldSpec.sizes_m`, `SpinSpec.rate_rad_per_s`, `Tumble.cone_angle_rad`, `ShapeSpec.lump_scale_radii`, `crater_size_rad`, `MaterialSpec.patch_scale_radii`, `RockSpec.radius_m`; the star's `CoronaLook.reach_radii`, `cusp_radii`, `tilt_deg`, `ProminenceLook.height_radii`, `span_heights`, `arcade_spacing_diameters`, `flow_speed_radii_per_s`, `eruption_speed_radii_per_s`, `opacity_per_radius`, `MagmaLook.flow_texels`, `MagmaScale.size_radii`. The parts' arguments follow: `Sky(star_hpr_deg=)`, `PlanetClouds(altitude_m=)`, `AsteroidField(position_m=, far_m=)`, `Sea(near_band_m=, anchor_range_m=, ...)` (and its attributes `near_band_m`, `anchor_range_m`)
  - **Ranges are one list**: `AutoExposureLook.factor_range` (was `minimum`, `maximum`), `MagmaLook.temperature_k` (was `t_min`, `t_max`), `Annulus.radius_m: [inner, outer]` (was `inner`, `outer`; `inner_m` and `outer_m` are properties), `OceanLook.swell_depth_m: [shallow, deep]` (was `swell_shallow`, `swell_deep`); a `Distribution` in a file is `range: [lo, hi]` (bare `lo`/`hi` refused; its attributes are still `lo`, `hi`)
  - **Gains say what they scale**: `gain_<what>`: `StarSurfaceLook.gain_glare`, `gain_faculae`, `CoronaLook.gain_light`, `ChromosphereLook.gain_light`, `ProminenceLook.gain_display`
  - **The star**: `SunLook`, `SunSurfaceLook`, `SunImpostor`, `SunGeometry`, `SunSettings` are `StarLook`, `StarSurfaceLook`, `StarImpostor`, `StarGeometry`, `StarSettings` (settings section `star`). The chromosphere is its own star-level block, `ChromosphereLook` (`gain_light`, `height_radii`, `colour`; world file `chromosphere:`, null for none; `StarLook.chromosphere` a required keyword, `StarImpostor.set_chromosphere`), out of the surface (`chromosphere`, `chromosphere_height`, `chromosphere_colour` gone)
  - **`terrain`**: a body's terrain block is `terrain:` (was `planet:`). **`auto_exposure`**: the world's auto-exposure is `auto_exposure:` (`AutoExposureLook`, was `exposure:`/`ExposureLook`; `World(auto_exposure=, auto_exposure_on=)`)
  - **colour**: "colour" is "colour" everywhere (fields, keys, uniforms such as `uCoronaColour`, docs)
  - Removed: `CloudLook.weather_seed` (unused), `PlanetSpec.has_clouds` (the body's `clouds` says it)
  - Docs: `world_file.md` (the unit suffixes, ranges), `sun.md`, `world.md` and the parts' pages
- **World files: `is_star`, one `radius_m`, every parameter commented** (#61). The home planet's file is `worlds/planet.yaml` (was `kerbin.yaml`; `SHIPPED_PLANETS`' first name too). A body's `star:` block is now `is_star: true` (false by default: a planet file says nothing of it) with the star's keys (`colour`, `reference_distance_m`, `gain_points`, `surface`, `corona`, `prominences`, `chromosphere`) beside the body's; a star's keys on a body that is not one are unknown keys. A body's radius is one key at its level for every body: a planet's terrain takes it (`terrain.radius_m` refused: `give it once, as the body's radius_m`; `load_planet` reads it there too); the planet files' `radius: null` and `star: null` are gone. An old `star:` key says where it went. `world_to_yaml` writes the new layout. Every parameter of the shipped world files has a comment, from its field's own docs (`SunSurfaceLook.seed` is the spots' noise only). Docs: `world_file.md`
- **The chromosphere seen from near the sun, its colour the look's; the corona is the star's envelope, with a dipole field** (#61). From near the surface the chromosphere was cut flat a few degrees over the horizon: a ray climbing from there has its closest approach behind the camera, under a radius, and it drew nothing for it (the corona's fault, fixed before); it now stops only at the disc ahead. The chromosphere is an exponential layer (`chromosphere_height` its scale height, 0.003 shipped, was a 0.01 shell cut hard at its top), drawn along the whole ray: `sunChromosphere(h, tc, height, footprint)` is its column from the camera on, `sqrt(h) exp(-(h - 1) / height)` times the share ahead, `erfc(-tc / sqrt(2 h height)) / 2` (`sunErfcP`: Abramowitz and Stegun 7.1.26), within 3 % of the integral along the ray from afar and from inside the layer; `chromosphere: 0` turns it off, `demo_world.py`'s H toggles it live (HUD: `chromosphere (H)`). `SunSurfaceLook.chromosphere_colour` (linear, world file key; shipped `[1.0, 0.15, 0.04]`, red-orange on screen; it was a hard-coded pink, `SUN_CHROMOSPHERE_COLOUR`). The corona moved from `SunSurfaceLook` (`corona`, `corona_falloff`, `streamers`, `corona_reach` gone) to `StarLook.corona` (required keyword, None for none; world file `star.corona`), a `world_builder.sky.corona.CoronaLook` (`gain`, `falloff`, `reach`, `colour`, `field`, `streamers`, `helmet`, `holes`, `cusp`, `sheet_width`, `warp`, `plumes`, `tilt`, `seed`). Its frame is `shaders/envelope.glsl` (`envelopeArc`, `envelopePoint`: a body's envelope along a ray, from the camera to the shell's edge; the integral now stops there), its model `sky/shaders/corona.glsl` (`sunCorona`, `coronaDipole`, `coronaNoises`; twins `corona`, `dipole_field`, `dipole_noises`, `envelope_arc`; `sun_surface.corona` and `corona_beta` moved there). `field: rays` is the old look; `field: dipole` (shipped) gives helmets over the closed loops under the cusp, the streamer sheet past it, coronal holes with plumes over the poles. `SunImpostor` takes `corona=` and `set_corona` (live); `demo_world.py`'s C cycles the file's field, the other and none (HUD: `corona (C)`). Cost at 2560 x 1440: the dipole as the rays at 3 radii (sky pass 1.73 against 1.69 ms), +0.3 ms at 10 (1.11 against 0.79). Docs: [The sun](docs/source/sun.md), `world_file.md`
- The sun's supergranules show (#61): their `weight` (a scale's share of the heat: its contrast against the others) is 0.6 in the shipped worlds (was 0.2). Its spots' edges are soft: the penumbra comes in over 0.08 of the spot fbm's rise, from 0.03 under the threshold (was 0.015 from it), the umbra over 0.06 (was 0.015; `SUN_PENUMBRA_FROM`, `SUN_PENUMBRA_EDGE`, `SUN_UMBRA_FROM`, `SUN_UMBRA_EDGE` and their twins in `sun_surface`)
- **The sun is fiery, and flows where you can see it** (#61): its magma spans red to white (800-5500 K) and its colours are kept. `MagmaLook.contrast` (required, in (0, 1]): the blackbody's brightness against the hottest's raised to it (1 physical, the cool end black; the sun's 0.12 keeps it red), `blackbody_table` and `make_blackbody_texture` take it. `magmaLight` / `magma.light` divide by the mean *brightness* (luminance; `MagmaInputs.mean_table` is (4, 32), a one-channel texture), not by the mean colour per channel: the colours and their mean hue are the look's (they averaged to white, and the sun showed only its darker, browner parts). On a disc large on screen, `sun.frag`'s `sunRelief` (twin `sun_surface.relief`) shows the surface through the tonemap per channel (exposure 1.25) where it was clamped to 1 over the sun's hue: the hottest granules past white, the rest yellow, orange, red; the disc's light takes the surface's brightness only. Spots cool rather than darken (`SUN_SPOT_COOLING`, `sun_surface.SPOT_COOLING`): dark red, not brown. The flow is visible: the shipped sun's `period_s` (one cycle of a scale's flow, already per scale in the world files) are 20 s, 600 s and 10 s (were 600, 86400, 300: 0.5 % change a second) and `flow` 2 texels (was 0.6). The flow's clock is each scale's phase wrapped in float64 (`MagmaInputs.phases`, `MagmaBinding.set_time`, `uMagmaPhase`): `magmaHeat` and `sunSurface` lose their `time` argument and `sun.frag` its `uSunTime` (a float32 time stepped by 1/16 s eleven days in). Review minors fixed: `MagmaLook.seed` must be an integer in [0, 2^31); a faded scale's mean accounts for `flow_scale` and the phase stagger; the volume has no mipmaps (they were made, never read); the repeat test compares points a period apart on the lattice (0.18, against 1.0 without the breakers) and the large-time test steps frame by frame. Docs: [The sun](docs/source/sun.md), `world_file.md`
- **The sun's surface is magma** (#61, [the design](docs/superpowers/specs/2026-12-01-magma-material-design.md)): the hashes and value noise the sun's shaders share moved to `shaders/hash_noise.glsl` (`hashPcg3d`, `hash01`, `valueNoise`, `valueFbm`; the `sun*` names gone) and their twins to `world_builder.hash_noise`. New `world_builder.magma`: `blackbody_rgb` (Planck's law against the CIE 1931 observer, linear Rec. 709, relative radiance), `blackbody_table`, `magma_volume` (a 128^3 tiling 1/f^3 noise, its main band 16 cycles a period and its spectral gradient, RGBA8, 0.2 s to make, made once), `sample_volume` (its trilinear twin), `make_volume_texture`, `make_blackbody_texture`; the looks `MagmaLook` (`t_min`, `t_max` in kelvin, `scales`, `flow`, `flow_scale`, `seed`) and `MagmaScale` (`size`, `weight`, `period_s`), with no defaults: a world file states its magma whole. The material, `shaders/magma.glsl` (`magmaHeat`, `magmaColour`, `magmaLight`) and its twins (`magma.heat`, `colour`, `light`; `MagmaInputs` measures a look once, 0.4 s, and binds it): per scale the volume read at its own size and rotation, two reads slid along the slope projected on the surface and crossfaded at a phase each patch takes from a slow read (al-ro's texture distortion, in 3D), faded to its mean under its pixels; each patch's phase staggered so the surface never pulses (its contrast steady within 1 % through a period); the heaviest scale read twice (a quarter turn apart) and blended by slow value noise, and warped by it, so nothing repeats (autocorrelation at the volume's period 0.03, a plain read's above 0.8); the heat's colour against its mean colour for the scales drawn and the footprint (a table per look), so the mean light is 1 per channel near and far (the sun within 1 %, a 700-1600 K lava field within 5 %, a channel without light staying 0); `MagmaInputs.bind` returns a node's own `MagmaBinding` (its read origins, for planets). **The sun's surface is that magma**: `SunSurfaceLook.magma` (required, no default) replaces `granule_size`, `granulation`, `granule_lifetime_s`, `supergranule_size`, `supergranulation`; the cellular noise (`sunCells`, the granule and network shapes) is gone; `sunSurface` returns a colour (the magma's light, the spots and faculae over it as before) and `sun.frag` takes `uSunTime` (no more `uGranules`, `uGranuleTime`); `SunSettings.detail` draws the first 1, 2 or 3 of the magma's scales (the shipped sun's: granules, supergranules, finer granules). `StarLook.surface` is required too (keyword; None draws no disc: the dark stand-in of a world without a star); `SunImpostor` needs a surface. The shipped worlds' stars have a physical magma (5550-6300 K: the granules' displayed contrast 0.17 as the old look's, the supergranules' 2 %). `frame_profile.py` takes the `sun_10r`, `sun_3r`, `sun_1_2r` poses. Docs: [The sun](docs/source/sun.md) (its magma), `world_file.md` (the `surface.magma` keys); the shader that inspired it is kept in `sources/magma_shaders/` under its own licence. Cost at 2560 x 1440: the impostor +0.16 ms at 1.2 radii (1.01 to 1.17), none at 3 radii (performance.md section 46)
- **The sun is a body, and the only sun** (#61, SUN_PLAN.md part K): the sun at infinity, `SunLook`, `SunBody`, `World(sun=)` and the world file's top-level `sun:` are removed (a file with `sun:` is refused, with a pointer to the docs). The star is an entry of `bodies` (`BodyLook(name, None, position, mass=, radius=, star=StarLook(...))`; world file: `planet: null`, `radius`, and a `star:` block with `colour`, `reference_distance`, `gain_points`, `surface`). Every part of a body is now a test: terrain, air, clouds, sea, shadow map and light group are built only for a body with terrain (`BodyLook.spec` may be None, `radius` is then required; a star has no terrain), so a body without terrain is a solid sphere with a mass and an altitude (the star, a gas giant later). `World.star` and `World.home` (new `World(home=)`, world file `home:`; default the first body with terrain) are `Body`s; `nearest(point, terrain=False)`, `enable_collision` makes every terrain-less body solid (`Collisions.smooth`; no `sun=`), `WorldSpec.home_body()`, `WorldSpec.chart` of a terrain-less body (from latitude 0, longitude 0). A world without a star has no sunlight (a black sun 1 AU above the home body). `SunGeometry(position, radius, star, anchor=None)`. The shipped worlds have a `sun` body, and their body files `radius: null` and `star: null`. The scripts take `demo.home` and `demo.planets` (the bodies with terrain)
- **The auto-exposure is off by default** (`World.auto_exposure`, settable; `World(auto_exposure=False)`, also through `load_world`; the demo's V key, its state in the HUD): far from the sun it saturated the sky (the nebula, the factor at its x100 ceiling 27 AU out), near it the side away from the sun went black. Off, every part's exposure is its look's (the home body's, as tuned); on again, it goes straight to its target
- `demo_world.py`'s yaw (A / E) turns about the camera's own up axis, as pitch and roll turn about theirs; it turned about the nearest body's vertical, which spun the view round the screen's centre when looking up or down. Y still levels the roll
- **Planets without a sea have no ground under sea level**: all their ground is raised by the continental curve's lowest point (`PlanetSpec.ground_offset`, 5,500 m on the ice, desert and moon presets; 0 with a sea), and their height bounds with it. The ice and desert worlds' clouds go from 2,200 to 7,700 m, the desert's mean temperature from 31 to 66.75 C (the lapse rate over the offset); the ice planet is colder at its new heights. Positions placed by altitude on those planets are 5,500 m lower relative to the ground #67

### Removed
- **The corona's random rays** ([the sun](docs/source/sun.md)): the corona is always its dipole field's (helmet streamers, polar holes and plumes). `CoronaField`, `CoronaLook.magnetic_field_shape` and `ray_contrast`, `corona.CORONA_SEED` and the shader's `uCoronaField` (`sunCorona` loses its `field` argument) are gone; the world keys `magnetic_field_shape` and `ray_contrast` with them. `demo_world.py`'s C key turns the corona off and on.
- **The one-type cloud march: the genera are the only path** ([clouds](docs/source/clouds.md#genera)). `PlanetClouds` and `CloudMarch` take a `GeneraSpec` (positional, after the executor) and lose `cloud_type`, `cirrus`, `planet`, `weather` and `weather_seed`; the weather's cirrus is the spec's `cirrus_weather`. `layer_slabs(genera, altitude)` and `check_layers(genera, altitude, air_top)`; `CloudType` keeps `CONVECTIVE`, `STRATUS` and `CIRRUS` (the high layer's ice) — `CUMULUS` and `CUMULONIMBUS` are gone with `field_setup.planet_weather`, `genera.weather_cirrus` and `world._cloud_specs` (now `_genera_of`, always a `GeneraSpec`). **`CloudSettings.genera`'s lowest cap is `convective`** ("Convective only", LOW and MID: the convective clouds alone, tower pins included) instead of `cumulus` (one cumulus field); It costs what the cumulus field did: three_planets at HIGH settings, 2560 x 1440, median frame, convective / stratiform / the old cumulus: ground 11.1 / 12.2 / 11.6 ms, in_clouds 10.3 / 11.2 / 9.9, clouds_low 11.6 / 12.2 / 12.8, high 8.9 / 9.4 / 9.0. `cloud_bench.py` draws the convective clouds alone without `--genera`. `motion.BOIL_MPS` loses its `cumulus` key. The tests' field is `tests/cloud_fixtures.py`'s.
- **Fossils swept out** (no change on screen; three_planets at LOW, 2560 x 1440: ground 7.6, clouds_low 7.8 ms a frame):
  - `ShadowSettings.cloud_far_reach` ("Clouds' long shadows") and its `uCloudFarReach`, `cloud_field.glsl`'s `cloudFarDepth` and its twin `noise.far_cloud_depth` (`CLOUD_FAR_STEP(S)`): the billboards' per-vertex long shadow, unread since they went; the light volume and the shadow maps carry the long shadows. A saved value is skipped with a warning.
  - `CloudSettings.march_refresh_moving` and `march.MOVING_BLOCKS`, `MOVING_HOLD`, `MOVING_STILL` (a smaller block while moving: no less grain measured, off everywhere); the march layers' `scene_cut` (`uSceneDepthCut`: the composite always cuts at the scene's depth) and `depth_buffers` (always empty).
  - Dead code: `cloud_shading.glsl`'s `cloudRadiance`, `CloudMarch.moved_field`, `fronts.front_distance`, `workers.SharedArray` and `shared_array`, `shadow_map.height_cube` (the workers' `_face_heights` bakes it), `CubeGrid.index_coords`, `cubesphere.FACE_NAMES`, `atmosphere.glsl`'s `ATMO_ANALYTIC_SUN` branch, the sea's `uWaveOff`, `swell.glsl`'s `swellHeight` (terrain.vert inlines it), `terrain_light.glsl`'s `displayEncoded`; `OctaveBand` keeps only `octaves` and `threshold_offset`.
  - Comments and docstrings that still spoke of the billboards as present (`cloud_sphere.vert`, `sphere.CloudVolume`, "moved out of sphere"), `AtmosphereSettings.vertex_steps` (the stars only now), and the `uCloudDebug` bit list (8192, 16384 and 32768 added, the free bit 2 dropped from it).
  - `deck.CLOUD_BIN` ("cloud_sphere", the billboards' name) is `deck.DECK_BIN` ("cloud_deck"): it holds only the decks.
  - `PlanetClouds.set_wind` (never called: the wind is the one `PlanetClouds(wind=)` is made with).
  - **The migration layer**: `scripts/migrate_world.py` and its tests, `config.RENAMED` and `config._MOVED` (old world keys refused with their new name or where they went: an old key is now an unknown key), the `star:` block's refusal, and `QualitySettings.RENAMED` (a renamed knob reading its old id: a saved one is now an unknown knob, skipped with a warning). The terrain's `has_ocean` and `climate` in a body's file are still refused: they come from the body.
  - The billboard era's settings shims: `CloudSettings.RENAMED` (`shells` → `octave_bands`, `march_resolution` → `march_block`), `march.block_of`'s old resolutions (0.25, 0.5, 1.0) and `cloud_bench.py --march-resolution`. A saved `shells` or `march_resolution` is now an unknown knob.
  - References to deleted plans and specs (`RENDERING_PLAN.md`, `SHADOWS_PLAN.md`, `MARCH_PLAN.md`, `ASTEROID_EDGE_PLAN.md`, the genera and synoptic-weather specs) point at the docs that hold their content, or go; names left by renames corrected in docstrings and comments (`AtmosphereParams.sunlight_slant_radius_m`, `star_hpr_deg`, `swell_frequency_per_m`, `genusWeatherAt`, `haloRing`, `CloudMotion.moved`, `billow_gain`, `cloudShadowDepth`, `shadow_bake_cube.frag`, `widened_a`, `tools.add_quality_arguments`, `uHighJet`); the README's clouds (no more billboards or flat field).

### Fixed
- `test_weather_rules.py::test_interfaces_unchanged` failed on ARM (Ubuntu): it read the showcase's features in a 128-texel genus map, where a feature is averaged over a 9.4 km footprint (`genera._feature_profile`) and a 12 km congestus on its own reads 0.41; it had passed only where the weather's cover round it lifted it (0.66 on x86, 0.56 on ARM). It now reads the maps' own size (`GENUS_SIZE`, 512), skipping features under two texel footprints across, where each reaches 99 % of its coverage alone.
- `test_the_haze_starts_at_the_near_plane[True]` failed alone or under `pytest -n auto`: its `ReversedDepthCamera` takes the window's clear colour when made, and was made before the test's shots set it black (Panda's grey background drowned the haze); the test sets it first
- **A hurricane's edges no longer step along the cloud maps' texels** (seen from orbit as saw-toothed rims): its pattern, evaluated directly at each texel of the genus maps (512) and of the weather cube (256), had edges about one texel wide (four times the background's), which the bilinear lookup draws as a staircase along the texels. It is now averaged over a texel's footprint first, a Gaussian of one texel (`weather.synoptic_channels`'s `footprint`, `_storm_stencil`, `texel_footprint`; 25 evaluations a storm texel, the maps' build a few seconds longer)
- A tropical cyclone's spiral bands turned the wrong way (anticyclonically outward); they and the outflow arms now wind counterclockwise inward in the north, clockwise in the south
- The weather's gridded climate clamped at the cube's face edges, drawing a seam across the cover near them; it is sampled on a padded grid, blended with the neighbour face's lookup within a texel of the edge (`weather.sample_padded_cube`, `starfield.padded_cube_directions`)
- The ground's cloud shadow inside the sky bands' shell (above the lowest base: 600 m with the stratus) marched every genus toward the sun; it reads the shadow maps' levels past it now (`cloudMapLevelsAt`, as the clouds' own lighting), the march only where they do not hold it (0.4 ms at `clouds_low` with the genera)
- `scripts/tools.py` and `demo_world.py` (which `frame_profile.py` runs) read the prominences' renamed field (`alive_count`)
- Shader inputs read before they were written held garbage: Panda's `PTA_*.empty_array` leaves its elements uninitialised. Every such array is now made filled (`world_builder.utils.filled`: zeros, identity matrices; a test keeps `empty_array` out of the library). Among what it fixes (an audit of the 144 arrays): `uRingCount` in every world without a ring (the terrain, sky and models looped over garbage rings), `uSplit` never written (the march's near and far step budgets split at a random distance), `uDepthMode` before a reversed camera, `uShadowCount` and `uAtmoCount` before any body was added, `uAerialOn` without a window, `cloudLightOn`, `uLocalShadowOn` and the cloud and caster maps' `on` flags at size 0 (LOW), the haze's `uCloudTop` round a cloudless planet, the sun's magma origins (`set_origins` had no caller), `uGroundShadowOn` while the clouds' weather was pending, and the first frame's resolve inputs (`uHistoryValid`) and sun cap
- A body file whose keys were wrapped in one of their own (`sun:` round a linked `sun.yaml`'s) said its `planet` was missing; unknown keys of a body are now reported first (`bodies[3]: unknown keys ['sun']`)
- 12.9 FPS flying fast near a ring (min speed 4,300 km over the ice planet: about 145 km/s): the population's windows replaced every held rock each frame (47 of 78 ms), none drawn. A size class is now let go (the haze standing in) while the camera crosses more than 2 % of its range a frame, 8 frames in a row, and held again after 8 frames under 1 % (`FAST_TURNOVER`, `SLOW_TURNOVER`, `TURNOVER_FRAMES`; a range of 0 for `Population.update` frees a class at once): 47.9 FPS there; the slow flight through the ring unchanged
- Frame spikes as big rocks are drawn as terrain flying through a ring (their update up to 9-17 ms): their chunks upload 2 and 1 ms a frame at most (they load hidden and are shown once loaded; at a planet's 4 ms, terrains loading together took 2-3 ms of a dozen frames), and their collision is made as they start loading, not solid (its chunks registered a few a frame), only switched solid when shown (made then, every drawn chunk was registered that frame: 1.5-3 ms). Their update now 2 ms p95, 2.7 p99; the frame's p99 there 19.9 ms, max 22.5
- Frame spikes flying through an asteroid ring when the population's windows move (`Population.update` 11 ms on the slowest 5 % of frames, the frame's p95 28 ms and p99 31 at 1600 x 900): a cell index per class finds a leaving cell's rocks by a binary search (not a test of every held rock of the class), the new cells are counted once (and not at all for a window that did not move: 1 ms every frame), and the windows that only follow the camera move one class a frame, the smallest first (`MOVES_PER_FRAME`, `MOVE_LAG_CELLS`: the cells nest, so a big class crossing a cell moved every smaller one on that frame). The collision's windows move the same way (a cell wider, so one a frame behind still covers its reach). Now `Population.update` 2 ms on the slowest frames, the collision 1 (5 at most before), the frame's p95 17.6 ms and p99 21
- A frame of 15-17 ms each time a big rock was first drawn as terrain while flying through a ring: a new `Terrain` loaded the tree models (a rock has none) and made its own noise texture. `Terrain` now makes its `Trees` only for a body with vegetation (on the first such `set_spec`), and every terrain shares one noise texture (`make_noise_texture` cached): a rock's terrain is made in about 1.3 ms
- An asteroid field's collision passed over every rock held each frame to find those within its 20 km: about 10 ms a frame with the `ring` (290,000 rocks), 17 ms flying in it, wherever the camera was (36 FPS at 1600 x 900 with the ring in view from the ice planet). It now keeps its own windows of cells within reach, moved by their difference, their rocks from the same scatter: 0.15 ms away from the ring, 0.13 ms median flying in it (3.4 ms p99); the frame there 22.5 to 9.0 ms. `AsteroidCollision.registered` and `holds(rock)` replace the per-slot `_registered`
- A distant planet's ring and clouds showed through the near planet's cirrus: every planet's cloud composite sat at the same place in the clouds' bin and a field's haze was drawn after every cloud. `World` now orders the cloud composites and the fields' front passes by distance each frame, farthest first, a field right after its own planet's clouds (`PlanetClouds.set_draw_order`, `FieldHaze.set_front_order`)
- The sky not drawn below the horizon (a black band) in basins under sea level on planets without a sea: the sky and the air take the sea-level sphere as the ground. Fixed by the ground offset above #67
- A distant planet's clouds on its night side showed black through the day sky (the ice planet from the home planet's ground): the clouds skip their own planet's air in front (atmosphere.md, "Clouds at the horizon") and skipped every other too. The march and the far deck now take every atmosphere but their own (`otherAtmospheresAlong`), as that planet's terrain does
- More tests changed the shared camera's lens without giving it back: `test_cloud_cover.py`'s scene left a lens of its own on the app's camera (and its pose), `test_depth.py` its 70 degrees; both restored. The whole suite now passes run serially in one process
- A glowing rectangle around a distant planet with an atmosphere, seen from inside another (the home planet from the ice planet's air): the sky-view table baked every atmosphere, and the far one's air, half a degree across, spread over the table's texels. The table now holds the camera's atmosphere alone and `skyViewAlong` marches the others per pixel
- `test_asteroid_haze.py`'s ring fixture (and a sea test in `test_scene.py`) restored the camera's field of view from `Lens.get_fov()`, the lens's own vector, changed by `set_fov`: the 40 degrees leaked into the next tests (`test_far_rocks_keep_their_textured_colour` failed after them in one process)
- A ring seen from inside an atmosphere showed its dark side dark against the day sky: the air between the camera and the ring now dims it and adds its own light, as over the moon (the haze and the rocks: `hazeAir`, from the sky's own table past the top of the air, else marched), so the dark side fades into the sky and the lit side shows through. Unchanged from space; +0.15-0.2 ms with the ring across the day sky at 2560 x 1440 #74
- Horizontal bands across the clouds on worlds without genera (the shipped worlds, `genera: null`): the fair-weather march read the weather once a kilometre of ray, and since the synoptic weather a cloud's depth and shift change over tens of metres, so each read was a step in its sun depth and sky reach. Every sample reads it now (`march.WEATHER_STRETCH` 1 m, with or without genera; `WEATHER_STRETCH_GENERA` removed), for +0.05-0.15 ms of clouds at 2560 x 1440 (performance.md §43) #77
- Horizontal bands across a cloud deck at sunset: with a low sun the light volume's window (the sun march's depth past its local steps) rose less than one of the volume's slices, and the difference of its two reads held only the bake's error from slice to slice. The far read now goes at least three slices up (`LIGHT_WINDOW_SLICES`), the difference scaled back to the window's rise; no cost (performance.md §44) #77

## [0.7.0] 2026-11-28

### Added
- A game's translucent surfaces (shield bubbles) are hidden by the clouds in front of them: `World.track_translucent(node)` hands them the clouds composited each frame, and their shader fades itself by `cloud_cover.glsl`'s `cloudCoverBefore(gl_FragCoord.xy, distance)` (on Panda's model path once a World is built). `cover_off_in(camera)` for another view (the seas' reflections are done), `clouds.cover.no_cover(node)` for an untracked node, `clouds.cover.translucent_bubble` a reference surface (`demo_world.py --bubble`); a worked example in world.md (a smoke billboard, the blend modes) #65
- `World.altitude_at(point)` and `World.up_at(point)` (against the bodies' gravity, None where it is negligible), and `GameWorld.chart(body)` / `WorldSpec.chart(body)`: a body's `BodyChart` (chart metres to world positions and level orientations) #65
- `GameWorld.load_steps(step, quiet_s=0.5, timeout_s=60.0)`: a generator for a game's loading phase, stepping until the world has stayed loaded for a moment #65
- All terrain is solid from the start: `World(collision_mask=...)` and `load_world(collision_mask=...)` (default: all bits; None = nothing solid) give every body's ground and sea and every field's rocks a `"terrain"` collision node, 10 km (bodies) and 20 km (fields) around the camera; the game enables nothing. A missing native library raises `NativeCollisionError` when the world is built. `World.enable_collision(into_mask, bodies=None, fields=None, **kw)` now only changes that (and covers fields; returns `Collisions(bodies, fields)`), `disable_collision` covers the fields #65
- `GameWorld.views` (and `World.update(views=...)`): more cameras, a rear-view mirror's, that the asteroid fields and rings are drawn for #65
- `load_world(..., keep_outs={field name: [KeepOut, ...]})` adds a level's room to the file's fields, and `load_world` takes a `WorldSpec` as well as a path (no temporary file round trip); `world_file.with_keep_outs(spec, keep_outs)` #65

### Changed
- **Breaking:** a world file has no default values. A block that is there is
  written whole (a missing field is an error naming where it is); a block that
  is not there is not in the world: no `sun` is no sun (no direct light, no
  disc in the sky), no `sky` is no skybox, no `space_ambient` is no ambient
  light in open space. `WorldSpec` and `World` take `sun=None` and
  `space_ambient=None` for this. The looks keep their defaults in code #65

## [0.6.1] 2026-11-28

### Changed
- Render scale can go as low as 0.33 for Ultra Performance
- SCALE_PRESETS exposed

## [0.6.0] 2026-11-28

Frame time at 2560 x 1440, HIGH, as a game runs it (CPU and GPU overlapping,
`frame_profile.py --pipelined`), on an RTX 3070 / Ryzen 5600X: `ground` 6.20 to
3.44 ms, `coast` 6.02 to 3.46, `sunset` 6.30 to 3.57, 20 km 3.85 to 2.10 (the
steps below; FRAME_COST_PLAN.md, performance.md §38-40).

### Added

- `world_builder.post` (#68): the view's way to the screen, brought over from
  SpaceFlight with AMD's FSR 1 added. `PostChain` runs the passes from a
  view's texture to a window region:
  - with the bilinear upscaler, a copy or FXAA, stretched bilinearly;
  - with FSR 1, an optional FXAA at the view's size, then EASU at the
    output's size, then RCAS sharpening.

  EASU and RCAS are ports of `ffx_fsr1.h` (MIT; `texelFetch` taps in GLSL
  1.40, reciprocals guarded against black and white). The `render` section
  of `WorldSettings` (`RenderSettings`) sets it, with no levels of its own,
  as for `display`:
  - `scale`, 0.5 to 1;
  - `msaa`;
  - `fxaa`;
  - `upscaler`: bilinear or FSR 1;
  - `sharpness`: live, in stops.

  FSR 1 without MSAA forces FXAA (`fxaa_forced`). `FSR_MODES` holds AMD's
  ultra quality to performance scales (0.77 to 0.5).
- The depth camera draws with the `render` settings (#68):
  `ReversedDepthCamera(render=...)`, `World.use_depth_camera`, `load_world`.
  - Its scene buffer is drawn at `scale` of the game's region, with `msaa`
    samples (0 keeps the window's).
  - A `PostChain` now shows the buffer in the window, where the card was. At
    the defaults it is a plain copy, as before.
  - The clouds' march and the depth copy follow the view's size, so a lower
    scale also costs fewer cloud pixels.
  - Games no longer need a post-process buffer of their own over the
    camera's (SpaceFlight's `FilterManager`), which was a second full-screen
    multisampled buffer and copy.

  `set_settings(render)` changes:
  - the sharpness live;
  - the scale or the passes with a new chain;
  - the multisamples with a new scene buffer. `World.set_settings` then
    attaches the clouds again.

  `describe()` gives a one-line summary for a log or HUD, with the samples
  the driver actually granted. With `scene_buffer=False` (a window with float
  depth), the camera still uses a scene buffer when the settings need the
  chain.
- `PostChain(output_size=(w, h))` (#68) ends in a texture of that size
  (`chain.texture`) instead of a window region. This is for a view shown on a
  card, such as SpaceFlight's rear-view mirror: drawn small, upscaled by
  FSR 1 to the card's size on screen. `resize(render_size, output_size)`
  follows a new size. `set_active(False)` stops every pass (a hidden
  mirror).
- `depth.view_size(app)`: the view's size in pixels, which is the live
  reversed camera's render size, else the app camera's region. The parts
  that size a pass or pick detail per pixel follow it (see Changed).
- The scripts' render arguments (`tools.add_quality_arguments`):
  `--render-scale`, `--msaa`, `--fxaa`, `--fsr` and `--sharpness`. The demo's
  keys:
  - F9 cycles the scale: native, then FSR 1's modes;
  - F10 toggles FSR 1;
  - F11 cycles MSAA (off, 2, 4, 8, 16);
  - F12 toggles FXAA;
  - U / I make FSR 1 sharper or softer;
  - N switches to native and back.

  The HUD's last line is the camera's `describe()`. The docs page is
  [Render scale, anti-aliasing and FSR 1](docs/source/render_pipeline.md).

  Measured at 2560×1440 at HIGH on an RTX 3070, GPU-synced, ground pose. The
  GPU's share of a frame:
  - native: 5.15 ms;
  - 0.77 with FSR 1: 3.89 ms;
  - 0.67 with FSR 1: 2.96 ms (the same as bilinear at 0.67);
  - 0.5 with FSR 1: 1.96 ms.

  The clouds' raymarch went from 3.5 to 1.8 ms at 0.67. MSAA 4 costs about
  0.25 ms.
- `world_builder.depth.ReversedDepthCamera` (#57): one camera over the whole
  view, reversed and infinite (near at 1, infinity at 0), with a float depth
  buffer's precision (about 1e-7 of the distance at every range): one cull
  and one draw of the scene. Its own camera under `app.camera` (the app's
  lens stays standard, for picking), a "greater" depth test, culling cut at
  the world's far distance, a fixed near plane (1 m; one following the
  altitude cut a game's cockpit and close ships). `update(far)`: the world
  gives it `far_distance(origin)`. A window's framebuffer has no float
  depth, so it draws into a scene buffer of its own (presented in the window, or in a
  game's post-process buffer, under the other regions; `scene_buffer=False`
  for an output with float depth already: `depth.float_depth_fbprops`). The
  scene buffer keeps its output's multisampling (`depth.scene_buffer_props`).
  It copies its depth into `depth_texture` after each frame.
- The depth convention's one source: `shaders/depth_convention.glsl` and
  `depth.depth_mode_input()` (`uDepthMode`, `DEPTH_STANDARD`,
  `DEPTH_REVERSED_01` with `gl-depth-zero-to-one`, `DEPTH_REVERSED_11`
  without: macOS), `depth.far_plane_test`, `depth.view_test`,
  `depth.reversed_lens`, `depth.zero_to_one`. The renderers that pin or read
  depth follow it: `Sky.set_depth_mode`, `Sea.set_depth_mode` (its mirror's
  camera reversed too), `FieldHaze.set_depth_mode`, the clouds.
- `World.use_depth_camera`, `World.far_distance`; `depth.planet_far`, `depth.system_far`.
- `AsteroidField.out_of_reach`; `MaterialSet.mean_rough_ao`.
- `scripts/frame_profile.py --pipelined` (frames as a game runs them; the
  default mode's frame is the CPU and the GPU added) and `--terrain-passes`
  (the terrain's cost in the view, `t_view`, and the sea's reflection,
  `t_refl`); a part `asteroids` (the fields' per-frame update).
- The tests run in either depth convention: desktop's 0-1 by default,
  `WB_DEPTH_ZERO_TO_ONE=0` for macOS's [-1, 1].

### Changed

- The sea's reflection, the trees' and the clouds' pixel angle, and the
  asteroid fields' pixels per radian follow the view's size
  (`depth.view_size`) instead of the window's (#68). At a lower render scale
  they cost less, and their detail drops with the view's pixels. The sea
  makes its reflection buffer again when the view's size changes.
- Docs: `World.update`'s order (the seas before the lights, the casters'
  map last), the tracked lights every `light_period` frames, the depth
  camera's culling and multisampling (world.md, shadows.md,
  object_lighting.md, terrain.md); FRAME_COST_PLAN.md notes the near plane
  and cull bounds changed since. `world_file._BODY_ONLY` (unused) removed.
- `Trees` remembers the chunks in range whose plants have no impostor: they
  were looked at again on every pass (in a low flight ~11 of them a pass,
  nine times the chunks really made).
- Per-chunk Python in a terrain selection made one numpy pass: the
  collision's reach (`TerrainCollision.update`) and the trees' box distances
  (`Trees.update`), most of a selection's ~2 ms in SpaceFlight's Mission 3.
- `TerrainQuery` answers a single point in plain floats (the same chunk and
  triangle as for many; the arrays' path where none is stored): the demo's
  altimeter and a game's altitude every frame. `Swell` makes its native
  struct once.
- The demo's HUD is one text per line, each set only when it changed;
  `WorldDemo.hide_hud()` hides it for shots (`terrain_shots.py`,
  `motion_shots.py`, `tree_gallery.py`).
- `World(light_period=N)` spreads the light's reckoning over its frames:
  `lights_at` runs in `LIGHT_STAGES` (3) stages (the air's light; the
  eclipses and the clouds' shadow; the rings' and the mountains' shadows),
  one a frame at N = 3, instead of all of it every N-th frame (SpaceFlight's
  Mission 3: a ~1 ms bump every third frame, now ~0.25-0.42 ms each frame).
  The lights set are as of the job's first frame (two frames old at 3); a
  moved sun or a change in the tracked nodes still reckons them at once.
- `CasterMap.update` tests every caster's shadow size in one numpy pass
  (it made a few small arrays per caster): 197 to 129 µs an update with 16
  ships.
- `performance_backlog.md` cleaned up: the items about the billboard clouds,
  the split cameras and the clouds' depth passes (all gone) and the done ones
  removed; where the frame stands now (the demo, SpaceFlight's Mission 3: 11.7
  ms at 2560 x 1440, ~16 before) and the candidates left, with two new ones
  (the caster map's fit, the light's every-third-frame spike). Mission 3's
  history moved to performance.md §41.
- **One reversed-Z camera instead of the split cameras** (#57):
  `load_world` draws the view with a `ReversedDepthCamera` and hands it to the
  world (`World.use_depth_camera`). Games should set `gl-depth-zero-to-one #t`
  before opening their window (not on macOS: its OpenGL has no clip control;
  the world then keeps about a 24-bit range's precision). The demo and
  scripts do (`tools.window_config`). -0.2 to -0.25 ms low over the ground.
- **The clouds read the view's depth instead of drawing their own**: the
  march, its resolve, the composite and the ground shadow pass read last
  frame's (`ReversedDepthCamera.depth_texture`); their depth pass, which drew
  the scene again, is gone: -1.1 to -1.45 ms a frame low over the ground. In
  motion the clouds' edges against a moving silhouette are a frame late (a
  forward flight: the same error against converged frames as before).
- An asteroid field or ring out of the camera's reach does no per-frame work
  for its rocks once it has let them go (its haze still follows the camera):
  the demo's ring, 60,000 km away, took ~1.1 ms of every frame.
- A field's haze makes its table of the rocks not drawn only when the pixel
  scale, the smallest size drawn or the classes' limits change: 0.3 ms less a
  frame inside a field.
- The ground's materials (terrain, and rocks drawn with its textures) no
  longer read their normal, roughness and occlusion texture past 600 m, where
  the normal map has faded out: each layer's mean roughness and occlusion
  stand in (`uMeanRoughAO`): 0.17-0.36 ms of GPU low over the ground.
- The sea's reflection culls to its own standard range through explicit
  bounds (`depth.frustum_bounds`), whatever its lens.
- `PlanetClouds.use_split_depth` is `use_depth_camera`; the clouds' shaders
  read one depth texture (`uSceneDepth`) through one matrix (`uClipToRender`).
- `frame_profile.py --terrain-passes` measures `t_view` and `t_refl`.

### Removed

- **The split depth cameras** (#57): `depth.SplitDepthCameras`,
  `split_clear_of`, `camera_span`, `MIN_SPLIT_M`, `planet_ranges` /
  `system_ranges` (the far distance: `depth.planet_far` / `system_far`),
  `World.use_split_depth`, `World.depth_ranges`, `SPACE_SPLIT_M`, the haze's
  split passes (`FieldHaze.set_split`, `uHazeSplit`, `uHazeToFar`), the
  clouds' near range (its depth pass, card, `set_near`, `uSceneDepthNear`,
  `uNearDepthOn`, `uClipToRenderFar`). A game building the split cameras
  itself builds a `depth.ReversedDepthCamera` (or uses `load_world`).
- The clouds' depth pass and what served only it: `clouds.passes.pass_states`
  and `pass_camera`, the terrain's depth-only stage (`depth_only_shader`,
  `terrain_depth.frag`, `PASS_TAG`), the trees' `pass_state` and
  `IMPOSTOR_TAG` (and the impostors' coarser-target sprites:
  `uPointScale`), `depth.CLOUD_NEAR_BIT`, `CLOUD_FAR_BIT`,
  `HIDE_FROM_CLOUD_PASS`.
- `cloud_bench.py --passes` has no `-near` / `-depth` columns.

### Fixed

- The sea's reflection, made again (`Sea._rebuild_reflection`) before its
  old buffer had drawn a frame, came out switched off: the old buffer's
  `is_active()` is False until it is opened. It now takes the sea's own
  state. The sea then reflected nothing, which showed as darker water toward
  the horizon. It showed once the reflection followed the render scale,
  because the first update made the buffer again.
- `load_world` in an app without a window (`window-type none`: a game's
  headless runs) failed on `app.camLens`: there `GameWorld.depth` is None
  and bodies get no sea (both draw through the window); `update` and
  `destroy` work without them.
- `depth.frustum_bounds` is six planes (an `IntersectionBoundingVolume`),
  no longer a `BoundingHexahedron`: Panda carries the cull volume into each
  model's frame, where a hexahedron rebuilt its planes from corners out at
  the far distance in single precision. Past ~10,000 km (a far moon) they
  came out metres off near the camera, and culled a game's cockpit panels at
  the screen's edge, flickering as the far distance moved. The sea's
  reflection and SpaceFlight's mirror build theirs with it too.
- The clouds' ground shadow pass unprojected clip z = 0 for its footprint,
  infinity in reversed 0-1 depth: the cloud shadow's softness on the ground
  came out wrong with the reversed camera.

## [0.5.0] 2026-11-22

### Added

- World files: a whole world (bodies, asteroid fields and rings, sun, sky) in
  YAML, loaded in one line, `world_builder.load_world(app, "my_world.yaml")`,
  then `world.update(camera_in_the_world)` each frame
  (`world_builder.world_file`, [World files](docs/source/world_file.md)).
  A file is a definition only (no quality, camera or clock: those are
  arguments of `load_world`) with every knob of every object, no presets:
  planets (elevation, climate, stamps, paints), atmospheres, clouds with
  their global and pinned weather and genera, seas, the sky, fields (shape,
  density, sizes, spins, rock shapes, keep-outs, axis), mass or density per
  body. Any block may be `{file: other.yaml}`, a file of the world file's
  own folder, with sibling keys overriding it. `parse_world` reads a file
  without a window; `world_to_yaml` writes one.
- `world_builder.config`: the strict, reflective reader and writer behind
  it (`from_config`, `to_config`, `dump_yaml`), for any of the library's
  frozen dataclasses; errors name the key's place.
- Shipped worlds in `src/world_builder/worlds/`: `three_planets.yaml` (the
  home planet and its moon, an ice planet 3000 km across with air and
  clouds, and a ring from 5,000 to 10,000 km around it) and
  `deep_space.yaml` (the 15 km asteroid cube). They are the former presets
  written out in full, and a test keeps them equal.

### Changed

- `scripts/demo_world.py` is the one demo: it flies any world file
  (`--body --lat --lon --alt` or `--position`, `--quality`, `--frames
  N --shot FILE`). It was broken (it inherited from the terrain demo
  without running its constructor).
- The benches and shots (`frame_profile`, `flight_bench`,
  `vegetation_bench`, `terrain_shots`, `motion_shots`, `tree_gallery`,
  `cloud_bench`, the asteroid scripts) take their window settings and quality
  arguments from the new `scripts/tools.py` (which also holds the shared
  `local_sun`, `set_local_sun` and `settle`) and fly `WorldDemo`; the world
  they fly is a world file where it is fixed.

### Removed

- `world_builder.asteroids.spec.PRESETS` (`cube`, `icy_ball`, `ring`) and
  `_ringlets`: `worlds/asteroid_cube.yaml`, `asteroid_icy_ball.yaml` and
  `ring.yaml` define the fields in full; `world_builder.load_field("ring")`
  reads one. `asteroids.preview --field` and `asteroid_bench.py --field` take
  a file or a shipped name (they took a preset name). The tests read the
  files.
- `world_builder.terrain.planet.PRESETS` (`earthlike`, `earth`, `desert`,
  `forest`, `moon`, `ice`, `tiny`, `jupiter_rocky`): the library keeps no
  planet presets. `worlds/earth.yaml`, `desert.yaml` and `forest.yaml` (and
  the existing `kerbin`, `moon`, `ice`) define the planets in full;
  `world_builder.load_planet("desert")` reads one for the tools that draw a
  planet alone (`terrain.preview --planet`, `terrain_metrics.py --planet`,
  `weather_report.py --planet`, `find_landforms.py --planet`). The tests read
  the files too (`earthlike.yaml`, `tiny.yaml` and the others), through
  `load_planet` and `load_field`; a loaded planet is no longer resolved
  (`sea_bias` is computed by `Planet`), so `dataclasses.replace` on one is safe.
- `world_builder.terrain.level` (`load_level`, `level_for`, the level YAML
  format) and `terrain/levels/` (`demo`, `tiny`, `earth`, `jupiter_rocky`):
  a world file's `planet` block replaces them. The sample stamp images moved
  to `worlds/stamps/`; `scripts/make_sample_stamps.py` regenerates them.
- `scripts/demo_terrain.py`, `scripts/demo_asteroids.py` and
  `scripts/demo_genera.py`: the hand-wired demos, replaced by
  `demo_world.py` on world files. With them go the demo's test balls and
  ship, burst capture, march-block keys, genus toggles and sun keys.


## [0.4.2] 2026-11-21

### Removed

- The old cirrus sheet (cloud genera, Task 24): `clouds.cirrus`
  (`CloudSheet`, `CirrusSpec`, the stamps), its atlas
  (`clouds/cirrus_atlas.png` and `.json`), `scripts/bake_cirrus_atlas.py`,
  `scripts/cirrus_preview.py` and `shaders/cirrus.vert` / `cirrus.frag`.
  The march's high layer draws the weather's cirrus instead, 0.13-0.4 ms
  cheaper (performance §37, Task 24). `PlanetClouds.sheet`,
  `PlanetClouds.bind_inputs` (it bound the sheet alone) and its `game`
  argument go with it.
- The temporary `--high-placeholder` of the terrain demo and
  `terrain_shots.py` (Task 20) and the placeholder cirrus, with
  `march.thin_samples` and `THIN_TWO_SAMPLES`: every high genus is read
  once, at the sheet point.
- The billboard cloud renderer: `clouds.sphere` (`CloudVolume`, its tiles,
  shells and sprite atlas), `clouds.half_res` (`HalfResClouds`), the
  native `billboards.c`, and the `CloudSettings` knobs `renderer`,
  `count_scale`, `overlap_near`, `overlap_far`, `interior_growth`,
  `half_resolution`, `uploads_per_frame`, `resorts_per_frame` and
  `tile_cache` (a saved config holding them loads with them skipped), and
  `CloudSpec`'s `radius`, `aspect` and `deep_radius`. The low clouds are
  always raymarched (`clouds.march.CloudMarch`). The demos lose
  `--cloud-renderer` and `--half-res-clouds`, `cloud_bench.py` its
  `--renderer`, `--half-res` and `--interior-growth`.

### Added

- Crisp clouds from orbit: the march's far path draws a coverage as
  opaque masses with sharp, ragged edges and clear gaps (`macroCover`: the
  coverage moved by two octaves of the noise volume at 40 and 14 km, then
  stepped at a half, each octave fading in as the view pixel resolves it),
  their alpha following the weather's coverage under them
  (`macroThickness`), not a translucent slab of alpha 0.92 c through which
  the ground and its coastlines showed. The weather's mesoscale texture
  (`WeatherSpec.meso_wavelength`, 160 km) keeps its physical size on every
  planet: scaled by the planet's feature scale it was 1700 km on Earth.
  Debug bit 16384 turns the far masses off.
- Clear skies (synoptic weather, clear-sky step): the fair-weather
  background goes through a contrast (`weather.contrast`, a smooth step at
  `CLOUD_EDGE` 0.30), so the sky is clear or cloudy, not a thin cover
  everywhere, and `synoptic.rules.zonal_cover` drops its 0.15 floor to 0.10
  (ITCZ 0.55, storm tracks 0.45): the subtropics are clear. Tunables:
  `WeatherSpec.cloud_amount` (bias), `cloud_contrast` (the step's
  half-width, 0.10), `cirrus_amount`. The cirrus cover takes the same
  contrast, its floor 0.02 (was 0.08): patches, not a veil. On Earth the
  drawn low cloud's mean is 0.41-0.43, 37-39 % of the planet clear (13 %
  before), 32-35 % overcast, 70-73 % of the subtropics clear;
  `scripts/weather_report.py` checks these bands too (ISCCP's total 0.675
  counts the high and middle clouds not drawn). Widening the highs'
  subsidence was tried and changed nothing measurable: left as it was.
- Synoptic weather, part 8: `scripts/weather_report.py`, the Earth-scale
  planet's weather against observed climatology over 5 weather seeds and 5
  days (the jets' and the Hadley cell's latitudes, the lows' count and size,
  the subtropical highs on the eastern basins, the tropical cyclones' count
  and genesis, the circulation's sense, the warm front's cloud sequence);
  exit 1 on a failed band. All pass. `terrain_shots.py` takes the demo's
  `--time` and `--pin`.
- Synoptic weather, part 7 (the weather's genera drawn): the stratus genus
  is a family (`noise.GenusField.family`, `RECIPE_FAMILY`), the weather's
  stratus thickening into its nimbostratus where it says so, in one slab
  from 300 m under its base, 1550 m thick (`genera.STRATUS_FAMILY`: under
  the convective clouds' 2.2 km base). The nimbostratus's share, in cube
  A's channel 2 (`noise.FAMILY_SHARE_CHANNEL`, `genera.genus_share`), sets
  the cloud's extent and density (`noise.family_range`, `family_height`):
  the stratus at 0, a deep rain cloud at 1. `CloudSettings.weather_nimbostratus`
  (restart; off at the low and mid presets) draws it. The cirrostratus
  takes the weather's own (cube B's channel 2); the cirrus cover keeps its
  cirrus and cirrocumulus (`weather.CIRRUS_SHEET_GENERA`). The weather's
  altostratus is not drawn: as a genus of its own (altostratus to
  nimbostratus over 0.6-6 km, a first version) it shared both sky bands
  and cost 2-3 ms on the Kerbin-like planet, 6-8 ms on Earth. clouds.md,
  "Genera", has what the frontal shield is and why it is drawn low.
- Synoptic weather on the cloud genera (rebased on #59): the stratus
  genus's coverage is the weather's stratus and stratocumulus under its
  features (`genera.WEATHER_GENERA`, `genus_coverage`, `has_coverage`), the
  convective depth and anvil shelf the weather's, and the upper wind
  (`genera.upper_stream`, `upper_wind_at`) the weather's meandering jets
  (`weather.upper_stream`). The nimbostratus, altostratus and altocumulus,
  and the cirrostratus and cirrocumulus channels of the high layer, stay
  their features' alone (the weather's Ci, Cs and Cc feed the cirrus cover).
- Synoptic weather, part 1 (issue #8): the weather's scales follow the
  planet. `PlanetSpec` gains `day_length_h` (6 h by default) and
  `stratification` (N*H, 100 m/s); `clouds.synoptic.Scales.from_planet`
  derives the cyclones' size (Eady wavelength of the deformation radius),
  the storm-track wavenumber, the Hadley cell's edge (eddy-limited, as
  Omega^-1/2), the jets (Rhines / Williams spacing), one storm band per
  eddy-driven jet and the tropical cyclones' band and size, calibrated on
  Earth. A literature review with every equation of the model:
  `docs/literature/synoptic-weather-review.tex`.
- Synoptic weather, part 2: the weather as a closed-form function of time,
  `WeatherSpec.time_s` (no simulation, no state). `clouds.synoptic.jets`:
  each jet a meandering axis of three Rossby waves (long waves near still,
  short ones moving east), its troughs and ridges, and the upper wind's
  stream function along it. `clouds.synoptic.systems`: lows (Norwegian or
  Shapiro-Keyser), migratory, blocking and subtropical highs (on the
  eastern flanks of the ocean basins), cut-off lows and tropical cyclones
  (born over warm sea, recurving, dying at landfall), each on a
  closed-form track with a life cycle; a train of lows per storm band,
  born downstream of their jet's troughs and riding its wave.
  `clouds.synoptic.fields`: sea-level pressure (a zonal climatology plus a
  kernel per system, Holland's profile for tropical cyclones) and the wind
  (geostrophic, gradient wind in a tropical cyclone, friction at the
  surface, the trades near the equator), culled by cube-face tiles.
- Synoptic weather, part 3: the clouds come from the weather (closes the
  placeholder of issue #8). `clouds.synoptic.fronts`: each low's warm, cold
  and occluded fronts (Norwegian), or its fractured cold front and
  bent-back warm front (Shapiro-Keyser), shaped by its stage.
  `clouds.synoptic.rules`: the genera each zone holds: the warm front's
  cirrus, cirrostratus, altostratus and nimbostratus shield, the cold
  front's cumulonimbus line, the warm sector's stratus and
  stratocumulus, the comma head and the dry slot, the cold air's open
  cells, a high's clear core, stratocumulus deck over cold sea and fog, a
  tropical cyclone's eye, eyewall, spiral bands and outflow cirrostratus;
  all eight other genera are computed. `weather.synoptic_cube` holds
  them; `coverage_map`, `weather_cube` and `genera.genus_planes` read it
  (the convective family's coverage, depth and anvil shelf; the
  stratiform sheet's stratus and stratocumulus) and the cirrus sheet takes
  the systems' cirrus. The cirrus and the anvils follow the meandering
  jets (`weather.upper_stream`); the orographic cloud follows the
  systems' surface wind.
- Synoptic weather, part 4: local weather presets pinned at coordinates
  (`WeatherSpec.pins`, `clouds.synoptic.presets.WeatherPin`): a fair-weather
  high, a warm front approaching, a cold front, a squall line, overcast
  and drizzle, a hurricane, thunderstorms. A preset is a role relative to
  a weather system (the pin on the cold front of a mature low): the
  system is placed so, its track worked back to its birth, the jets
  refitted so a pinned low lies downstream of a trough and a pinned high
  under a ridge, and the free systems form round it, keeping clear of
  it. A pin the planet cannot hold raises with the reason (no ocean,
  latitude, land, cold sea, outside the storm track, dry air, pins too
  close); pins on the same low share it. Stable air under a warm front's
  shield and in its warm sector calms the fair-weather cumulus.
- Synoptic weather, part 5: `python -m world_builder.terrain.preview
  --weather` draws three maps per planet: the globe under all its cloud,
  the genera by colour, and a surface chart (isobars every 4 hPa, cold,
  warm and occluded fronts with their symbols, the jets' axes, the
  systems' centres: `clouds.synoptic.chart`). It and
  `scripts/demo_terrain.py` take `--time SECONDS` and `--pin LAT LON
  PRESET` (repeatable; a bad preset name lists the good ones); the
  demo's showcase features are left out when a pin asks for the weather
  there. The weather docs (atmosphere.md, clouds.md) describe the
  synoptic model.
- Planet presets `earth` (6371 km, a 23.934 h day: Earth's weather scales)
  and `jupiter_rocky` (69 911 km, a 9.925 h day: many narrow jets and small
  storms; too heavy for the demo yet), each with a level of its own
  (`terrain/levels/earth.yaml`, `jupiter_rocky.yaml`: the demo level's
  600 km radius no longer overrides theirs).

### Fixed

- A thin veil of a near cloud recoloured every cloud behind it (at
  sunset, red clouds far behind a yellow one turned yellow): the march took
  the light (the sun's colour through the air, twilight, eclipses:
  `cloudSunAndSky`) once a pixel, at its first cloud. It takes it again as
  the ray goes on, at a cloud sample past `max(growth × where it was last
  taken, that + a least distance)` (`lightStale`, the uniform
  `uLightRefresh`): `CloudSettings.light_refresh_growth` (presets 2× low,
  1.6× mid, 1.4× high, 1.25× ultra; 0 once a pixel; the demo's L cycles
  them) and `light_refresh_min` (2 km on a 600 km planet, scaled by the
  radius). The takes along a ray grow with the log of its far/near
  distance ratio, not its length: grazing views through a cloud field stay
  cheap.
- Clouds glowed grey on the Earth-scale planet's night side, against a
  black sky and sea: their sky light faded on a curve of the sun's height
  alone (`smoothstep(-0.3, 0.1)`), tuned on the 600 km planet, where the
  air above a cloud stays sunlit for many degrees after sunset. It now also
  takes the sunlit share of the air above the cloud, from the planet's
  shadow height and the air's scale height (`cloudSkyFade`,
  `noise.sky_light_fade`): with the sun 8° down, ~0.1 % on Earth (35 %
  before), ~90 % of the curve on the 600 km planet, whose twilight is
  unchanged. A render of every commit since #59 showed no regression: the
  Earth preset, new on this branch, had never been seen at night.
- Stratiform sheets stayed grey-white at sunset beside orange cumulus: the
  march's samples land 100-300 m into a sheet, under the tens of metres a
  low sun lights at its top, so their sun depth left it in shadow. A recipe
  genus (the stratus, its nimbostratus) takes its sun terms from its far
  table at every distance (`cloudRadianceFrom`; debug bit 8192 restores
  the per-sample ones).
- The march's loop over a band shared by several genera re-read each
  genus's weather at every sample when they alternated, and read the field
  of a genus without coverage: each keeps its weather now
  (`BAND_WEATHER`), and a genus without coverage is skipped first
  (2-4 ms at the ground with a deep slab sharing the bands). A family
  genus reads no noise outside its cloud's extent, and a genus without
  coverage where a band's chord starts no longer sets the band's cut top
  (`skyBandChord`).
- The terrain demo's clouds stayed sunlit through an eclipse (since the
  cloud genera, #59): the demo no longer bound the world's `Shadows` (the
  moon, the rings, the mountains) to the clouds' nodes, which kept their
  defaults (no casters). It binds them again (`PlanetClouds.bind_maps`, as
  `World` does), so `terrain_shots.py`'s eclipse poses show it too.
- The weather's population spacing check kept its systems in arrays
  rebuilt for every candidate: 2 s of a 9 s bake on a planet of thousands
  of systems.

### Changed

- The extratropical lows are smaller: their radius 0.6-1.05 of the
  cyclone scale (a quarter of the Eady wavelength), not 0.75-1.3, so
  1100-1950 km across on Earth, the observed 1000-2000 km (40 % were over
  2000 km: `weather_report.py`). The literature review's equation follows.
- `WeatherSpec` loses the placeholder systems' fields (`storm_tracks`,
  `cyclones`, `tropical` and their radii, swirls and strengths): the
  systems follow the planet. `zonal`, `jets` and `cirrus_zonal` default
  to None (the planet's own); `systems=False` gives the climate's
  background alone (`cloud_bench.py`'s uniform weather); `cirrus_shield`
  is now the share of the systems' cirrus the sheet keeps.
- `weather.vortices` and its comma-shaped `Vortex` are gone (the
  synoptic systems replace them). `stream_table`, `stream_vortices` and
  `stream_function` keep their signatures as the zonal-mean upper wind.

- The terrain demo's `B` key: a burst capture of the next 12 frames into
  `--capture-dir` (default `captures/`, git-ignored), a folder each. Per
  frame: the screen, and per march depth range the clouds' raw march (the
  traced pixels) and the resolve's output, read from their framebuffers
  (reading a render target's texture back froze the march for the rest of
  the run). Each frame's pose, block, still frames and cloud debug bits go
  in `meta.json`. While it runs the clock is held at the frame rate measured
  before it, so the camera moves as far a frame as in play despite the slow
  readbacks. Documented in clouds.md ("Testing"); its image helpers, the
  `-` / `+` block keys and `frame_profile.py`'s bench scenes are tested
  (`tests/test_demo_tools.py`).
- The terrain demo's `-` and `+` keys trace a smaller or larger share of the
  view's pixels a frame in the clouds' march (`CloudSettings.march_block`:
  1/16, 1/9, 1/8, 1/4 or all), live: the march rebuilds its passes, as a
  preset change does. The HUD's clouds line shows the share.
- `frame_profile.py --scene bench-sea|bench-dry`: a simple bench scene (the
  level's planet without vegetation, its mountains 600 m, with its reflective
  sea or without), profiled at the ground, 1.5 km and 10 km up. Results in
  performance.md §37. `TerrainDemo(spec_hook=)` changes the level's planet
  spec before it is built.

- The high layer's cirrus as procedural flow streaks (`clouds.md`, "The
  cirrus"), replacing the placeholder: detached streaks along the upper
  wind in patches, fibres in tapering bundles with fine strands, tufts
  (heads) with tails trailing upwind from 6 taps along the flow, hooked
  across it (the fall streak's shear), the domain warped by the curl
  noise at two scales. The upper wind has a form on the GPU
  (`genera.high_wind_cube`, `upper_wind_field`, `upper_stream`;
  `highWind`, an RGBA32F cube: the wind and its stream function, the
  streaks' across-the-wind coordinate), so the streaks curve with the jets
  and around the lows. Each part fades to its mean where a pixel cannot
  resolve it (`march.cirrus_means`), the fibres by the footprint across
  and along the wind apart (`march.footprint_along`): fibres across a
  grazing view stay sharp. The cirrus has real optics (depth 1.5, a faint
  halo) and is read once at the sheet point, like the cirrostratus and
  cirrocumulus. CPU mirror: `march.cirrus_streaks`, `cirrus_detail`,
  `cirrus_tufts`, `cirrus_patches`. The showcase gains a cirrus field far
  to the north (`genera.SHOWCASE_HIGH`, `SHOWCASE_HIGH_EYE`) and the poses
  `genus_cirrus`, `genus_cirrus_overhead`, `genus_cirrus_grazing`.
- The cirrus's heads are fibrous, not solid blobs (`clouds.md`, "The
  cirrus"). The tails' taps fan out toward the head (`march.CI_FAN`), so
  the fibres splay out there. The head is a wide, frayed window on the tuft
  noise, striated by the strands, at most 1.2 (`CI_HEAD_*`). It costs no
  extra fetch.
- `--cirrus` / `--no-cirrus` (the terrain demo, `terrain_shots.py`): the
  weather's cirrus in the march's high layer (`GeneraSpec.cirrus_weather`:
  `weather.cirrus_cover_map` fills cube B's channel 1), on by default, off
  by default with `--showcase`.
- `genera.weather_cirrus`: the high layer of a march without genera, the
  weather's cirrus alone, so a one-type march (`--no-genera`,
  `demo_world.py`, `cloud_bench.py`) draws the cirrus too.
- `CloudMarch.set_genus_visible` / `genus_visible` (and `PlanetClouds`')
  take a high genus's name (`"cirrus"`): the high genera have bits of
  `uGenusMask` past the low genera's (`march.HIGH_MASK_SHIFT`). The C key
  shows or hides the march's cirrus; the HUD says "march cirrus on/off".
- The high layer's cirrostratus and cirrocumulus (`clouds.md`, "The high
  layer"). The cirrostratus is a nearly uniform veil (optical depth 0.2)
  with slow swells 25 km across stretched 6 times along the upper jet,
  faint fibres, the sun plain through it, milky toward the horizon, and a
  22 degree halo in its phase (`haloRing`). The cirrocumulus is white
  grains of Worley cells 200 m across in rows across the jet, which fade
  to their mean where a pixel cannot resolve them
  (`march.cirrocumulus_grains`). Both read their pattern once where the
  ray crosses the slab's middle (`march.sheet_crossing`), with the pixel's
  footprint stretched by the slant (`march.slab_footprint`). Each high
  genus has optics of its own (`genera.HIGH_OPTICS`, `HighOptics`;
  `uHighExtinction`, `uHighCap`, `march.high_optical_depth`) and the layer
  a stretch axis (`genera.high_jet`). The showcase gains an overhead row
  (`genera.SHOWCASE_HIGH`, `SHOWCASE_HIGH_PITCH`) and the poses
  `genus_cirrostratus` and `genus_cirrocumulus`. `thinSlabRadiance` takes
  a halo strength.
- The clouds' high layer in the raymarch (`clouds.md`, "The high layer"): a
  sky band of its own above the genera (`genera.HIGH_SLAB`, 11-12.5 km;
  `GeneraSpec.high`, `GeneraSpec.high_slab`), crossed in one or two
  jittered samples with no sun march, sorted among the bands' stretches.
  Its genera (cirrus, cirrostratus, cirrocumulus) take coverage cube B's
  channels 1-3 (`genera.HIGH_CHANNELS`, `high_genera`). It is lit as a
  thin slab: `cloud_shading.glsl`'s `thinSlabRadiance`, which the cirrus
  sheet now shares. The shader variant compiles only when a high genus is
  covered (`march.march_fragment`; `cloud_march_high.frag`,
  `cloud_march_recipes_high.frag`). For now its density is a placeholder
  veil. `planet.check_layers` refuses a high slab under the genera's top
  or above the air. The demo and `terrain_shots.py` gain `--no-cirrus` and
  a temporary `--high-placeholder` (poses `high_cb`, `high_overhead`,
  `high_grazing`, `high_above`).
- The cloud genera showcase: `scripts/demo_genera.py` (the terrain demo's
  `--showcase`), every genus alone (`genera.showcase_features`,
  `GeneraSpec.background`) in two rows: the cumulus species along the
  northern horizon (`genera.SHOWCASE_ROW`: humilis, mediocris, congestus,
  cumulonimbus) and the stratiform and mid-level genera along the southern
  (`genera.SHOWCASE_SOUTH`: stratocumulus, stratus, nimbostratus,
  altostratus, altocumulus, 38 km out; `showcase_slots`). Keys 1-9 show or
  hide each genus of the march (`PlanetClouds.set_genus_visible`; the
  cumulus species are one genus), and `terrain_shots.py --showcase` has a
  `genus_<name>` pose per feature (a cumulus from 1 km over the start; a
  low sheet and the altocumulus from under it; the altostratus against the
  sun). Cumulus humilis and mediocris features (`genera.GENUS_DEPTHS`).
- `docs/source/cloud_genera_research.md`: the ten cloud genera and the
  density functions the literature draws them with.
- Recipe genera: every genus but the convective one evaluates one generic
  density (`genusRecipeDensity` in `cloud_field.glsl`,
  `noise.recipe_density_on_sphere` on the CPU) from its preset's knobs
  (`GenusPreset.recipe`, `noise.GenusField`: value fbm, Worley blobs
  `"worley"` or closed cells `"cells"`, horizontal and vertical stretch, a
  profile, billowy or wispy erosion, `erosion_base` to keep it to the
  base), its coverage calibrated on its own column peaks, erosion included
  (`noise.recipe_column_peaks`), its far table its own
  (`noise.recipe_deck_light_table`), and the CPU's cloud shadow marching it
  as the shadow maps do (`noise.recipe_shadow_on_sphere`,
  `field_setup.genus_sun_depth`). A tileable Worley F1/F2 volume
  (`noise.worley_volume`, the `cloudCells` texture) and a second coverage
  cube (`genusCoverB`). A genus preset may override its type's field
  (`GenusPreset.field`) and optics (`GenusPreset.optics`). The march
  compiles the recipe only where a genus needs it
  (`cloud_march_recipes.frag`; the bakes' `CLOUD_RECIPE_SHADOWS`).
- Five recipe genera, all in `GeneraSpec.genera` by default and marched only
  where a feature holds them (each non-convective feature fills its own
  genus's coverage map, `genera.genus_coverage`):
  - stratocumulus (cube A channel 1), 0.8-1.8 km: closed cells 1.5 km
    wide (Worley `F2 - F1`, apart however high the coverage), domed,
    flat-based, billowy;
  - nimbostratus (cube A channel 2), 0.6-5 km: a thick, dark, featureless
    layer that blots out the sun, its base ragged;
  - altostratus (cube A channel 3), 4.7-6 km: a thin grey sheet stretched
    along east, the sun dimly through it;
  - altocumulus (cube B channel 0), 3.5-3.8 km: a thin lens of closed
    cells 350 m apart with billowy erosion: small rounded patches, shaded,
    regularly arranged with small clear gaps, 1-5 degrees across from the
    ground;
  - and the stratus, now on the recipe (Changed).

- `AsteroidField.reach(camera_world)`: how far a field's rocks can still be
  drawn (its largest rock at the settings' `min_pixels`, at most the field's
  far side).

### Changed

- Cloud colours: the stratiform genera and the cumulonimbus were far too
  dark outside.
  - The sheets now scale their sunward depth as the cumulus do: stratus
    preset `shadow_strength` 0.35 (was 1), nimbostratus 0.4 with
    `multiple_scattering` 0.35 (was 0.05). The altostratus keeps a physical 1.
  - The sky's light under a deep column turns neutral grey (it was the blue
    floor that made thick sheets' bases navy).
  - A cumulonimbus's tower takes half its sky as open sky under its anvil.
  - At noon (display levels): stratus top 200 → 226, underside 87 → 132;
    nimbostratus top 190 → 211, face from outside 67 → 99; cumulonimbus sides
    157 → 169. The cumulus are unchanged.

- Far clouds keep their lumps. The march no longer fades features finer
  than a share of the step's length (`uStepFade`, `march.STEP_FADES`, the
  `genusDensity` step-length argument: removed); the view pixel alone
  decides what a sample resolves. The billows and fine octaves now survive
  tens of kilometres further, so towers and cumulus are no longer smooth
  blobs. Far clouds also shimmer less against a full-resolution reference
  (`cloud_bench --jitter`: error 6.15 → 2.51, flicker 3.28 → 2.32 at
  `start`). Costs 0.1-0.25 ms.

- Far clouds' edges: where a pixel no longer resolves the fine octaves, the
  billows or a recipe genus's octaves, cells and erosion, their spread now
  widens the threshold's window (`edgeWidening`: the expected density over
  the noise a pixel spans) on top of the fade to their means. Thresholding
  the mean alone drew far clouds with smooth, sharp outlines; their edges
  are now softer and frayed. The march's view only: the bakes and the CPU
  mirrors keep the plain fade. `uNoiseSigma`, `uBillowSigma`, and the cell
  spreads in the deck entry's row 14 (`noise.cell_spreads`). Debug bit 4096
  turns it off. No measurable cost.
- Far clouds keep their own self-shadowing and powder as far as their shapes
  (footprint 0.15-0.6 of the coarse feature), reading the light volume
  alone out there. Before, they faded to the far table's averages from a
  quarter of that (about 110 km at 2560x1440 for the cumulus). About
  +0.05 ms, within the noise.

- The cirrus defaults: `PlanetClouds(cirrus=True)` (was a `CirrusSpec`)
  draws the weather's cirrus in the march's high layer, with or without
  genera; `CloudLook.cirrus` is a bool (default False; was a `CirrusSpec`
  or None), and `demo_world.py` sets it. `planet.check_layers` takes
  `cirrus` as a bool: the sheet's rule is gone, the high slab's applies
  whenever the cirrus is drawn. `PlanetClouds.high_slab` gives the high
  layer's slab, which `World.depth_ranges` reaches. `cloud_bench.py`'s
  `--no-cirrus` turns off the march's cirrus.
- The march takes the high slab's crossings out of its sorted segments:
  the one on the way down before every band, the one on the way up after
  (a ray's height is convex, the slab above every band). The high variant
  cost the low clouds 0.1-0.2 ms more with them sorted among the bands
  (performance §37, Task 23).
- `CloudSettings.shells` is `octave_bands` (a saved `shells` loads as it);
  `clouds.sphere`'s helpers the march uses moved to `clouds.field_setup`,
  `clouds.deck` and `clouds.passes`.
- Cumulus congestus grow into connected towers that reach their top
  (`DensityField.deep_exponent`, `deep_erosion`, `cell_power`), and the
  cumulonimbus's anvil and shelf are smooth (`noise.anvil_weight`,
  `ANVIL_SCALE`).
- The genera are one union march (`CloudMarch(genera=...)`): every genus is
  marched in one pass over the sky bands (`march.sky_bands`, the genera's
  slabs merged; at most `noise.MAX_GENERA` genera and `MAX_SKY_BANDS` bands),
  so genera may overlap: `planet.check_layers` no longer keeps the stratus
  under the convective clouds; it checks the genera's and bands' counts and
  the cirrus against the union's top (`PlanetClouds.top_radius` too). Every
  genus keeps all its `octave_bands` (no more halving).
- One light volume and one shadow map pair hold all the genera's summed
  depth: `PlanetClouds.shadow_families` is removed; `shadow_caster()` and
  `bind_shadow_inputs(node)` take no family; `CloudMarch.genus_caster(g)` is
  one genus's part on the CPU, `CloudMarch.genera_count` how many (was
  `families`). `CloudLightVolumes.volume` and `CloudShadowMaps.pair` are
  single (were the lists `volumes` and `pairs`).
- `ShadowSettings.cloud_light_slices` counts slices of each sky band a frame.
- The stratus is a recipe genus: a grey, uniform sheet of 10 km value fbm
  stretched three times east, a soft top, a flat base, ragged (wispy) near
  its base only, its outline sharper; its coverage calibrated with its
  erosion in (`noise.recipe_column_peaks`).
- The march takes only the genera holding cloud somewhere
  (`genera.genus_specs(covered=True)`): an empty genus sharing a band
  cost the demo 0.65 ms. `planet.check_layers` still counts them all.
- A slab bridging two groups of slabs (the nimbostratus between the low
  sheets and the convective clouds) splits its sky band at the gap
  (`march.sky_bands`; `band_masks` takes each genus reaching into a band):
  merged, the low sheets took a 9.9 km band's light-volume slices and bake
  steps.

- The far plane reaches the asteroid fields' rocks (#39):
  `World.depth_ranges` returns the larger of the bodies' far distance (or
  `SPACE_FAR_M` in open space) and every field's `reach`. In open space the
  far plane was a fixed 1,000 km, so the biggest rocks were cut while
  still a few pixels wide: a line where the drawn rocks met the haze (the
  `ring` preset seen from 80 km over its plane: now 3,440 km, the line
  gone, no cost seen). With bodies the far plane still follows their
  horizon; it only grows. `demo_terrain.py --ring` does the same.

### Fixed

- Clouds shimmered at rest, worst on thick sheets (nimbostratus) and with
  large march blocks. The cause was the light volume's read jitter (a texel
  and a slice either way, new each visit), also applied to the depth-up read
  behind the sky's reach and the diffused light's fade. A sample near a
  sheet's top or edge read a much deeper column, which made black dots in
  the raw march; they moved every visit and nudged their blocks in the
  resolve. At rest in front of the nimbostratus (4x4 block), unjittering
  that read took the frame-to-frame change from 0.34 to 0.07 levels.
- The jitter is now gone from the sun-depth reads too (the stratus at rest,
  the cumulonimbus in motion still shimmered: with the jitter off alone,
  the stratus's frame-to-frame change 0.22 → 0.09 levels, the cumulus's
  0.45 → 0.26). It hid streaks along the sun on an anvil and on tower faces,
  whose cause was the light window's two reads: the far one, taken where
  the sun ray goes, blended other texels than the near one, and their
  interpolation errors did not cancel in the difference. The far read is
  now taken straight above the near one (`cloudLightSunDepth`): no streaks,
  no jitter; a tower's face a little flatter. The two reads then differ only
  by their slice, and the linear read's kinks at each slice drew bands along
  the heights on an anvil's underside: the volume is now read across its
  slices with a cubic B-spline (`cloudLightAt`, four slices inside the
  band; clouds 4.53 → 4.63 ms at `genera_cb`, 5.54 → 5.37 ms at the anvil
  pose, within noise). The exact fix, a chart sheared
  along the sun, is in BACKLOG.md.

- The clouds traced at every pixel (march block 1x1) were grainy all over
  in motion: the resolve took a quarter of each pixel's raw sample a frame,
  without the smooth mean the larger blocks take. At 1x1 it now takes the
  smooth mean in motion (`march.SMOOTHING`, 1) and a sixteenth of the frame
  at least (`march.MOVING_WEIGHTS`). Flying toward the cumulonimbus
  (`motion_shots.py`, `genera_cb`): grain 4.97 → 1.24, specks 6.5 % →
  0.53 %, error against the converged view 3.02 → 1.43 (HIGH's 4x2: 0.92,
  0.11 %, 1.23). ULTRA's 2x2 (half the smooth mean, a quarter a frame) gets
  the same: grain 1.33 → 0.88, error 1.52 → 1.36. Nothing changes at rest.

- The sea reflected only the cumulus family: the reflection's deck was genus
  0's alone. Every low and middle genus now has its own deck at its slab's
  middle (`deck.deck_nodes`; `cloud.frag` shades it as that genus:
  `uDeckGenus`, its weather, density and far table, none when hidden),
  drawn highest first. The high layer is still not reflected.
- The marched clouds ignored eclipses, the mountains' shadow and the rings':
  only the billboards' shader took them, and the march never did. The
  march's light (`cloudSunAndSky`, once a pixel, and the high layer's
  crossing) now multiplies them in, as every other receiver does. The world
  binds the shadow inputs to the march's passes and decks through
  `PlanetClouds.bind_maps`.
- The march's cirrus, two artefacts seen flying at its height:
  - **A second, offset layer.** Two causes:
    - A crossing of the high slab that never meets its middle (a camera
      inside the slab, looking away from it) read the patterns at the
      crossing's middle, another height for every ray; it now draws nothing
      (`sheetCrossing` returns -1, `march.sheet_crossing` None).
    - The showcase also drew the old cirrus sheet under its own cirrus.
      `--cirrus` now defaults to none with `--showcase`.
  - **Stairs along the fibres up close.** The upper wind's stream function
    went through a cube map's 8-bit filter weights, steps of about 30 m. It
    is now a 2D array of the faces, blended in float (`highWindAt`).
- A faint contour across a thin cloud sheet seen at a grazing angle (the
  altostratus): the march counted a ray opaque at transmittance 0.04 and
  snapped its alpha from 0.96 to 1 there; the light let through now eases to
  0 over 0.04-0.08 (`march.opaque_residual`, `opaqueResidual` in
  `cloud_march.glsl`).
- A field's haze ended abruptly at the depth split (#39): only the far
  camera drew it, from the split on, on the assumption that every rock
  nearer is drawn. A ring's dust never is, and from orbit the split sits
  hundreds of kilometres out (halfway down to the ground: 248 km at 500 km
  up). The near camera now draws the haze up to the split
  (`FieldHaze.set_split`, which the field calls when the app's camera is a
  split's near one); both passes cut the rays at the same plane, given from
  Python (read from the near lens's projection in floats it was off by
  kilometres: a seam).
- Rocks beyond the split were veiled twice over the stretch before it (by
  their own veil, then by the near camera's haze pass): their veil now
  starts at the split (`haze.glsl`'s `hazeVeilStart`).

## [0.4.1] 2026-11-14

### Added

- Physically based shading for the game's models (`World.track_light(node,
  shader=True)`), derived from panda3d-simplepbr's BRDF (GGX, Smith-GGX,
  Schlick) in the world's units, with every world shadow, the air and the
  tonemap as before: glTF's metal and roughness, emission, normal maps (or a
  frame from the screen without tangents), and the sky reflected from the
  sky-view table. A quality knob, `ModelSettings.shading` (the new `models`
  section): LOW to HIGH PBR with normal maps and sky reflections; ULTRA
  (`PBR_FULL`) adds glTF's occlusion maps (read back from the .gltf:
  panda3d-gltf drops them), the sky's reflection blurred by the roughness
  (the sky-view table is now mipmapped) and the light the ground bounces
  up. The cheaper tiers (the terrain's light, PBR, PBR with normal maps)
  stay choices of the knob.
- Physically based ground (`TerrainSettings.pbr`, on at every preset):
  the land lit by the models' BRDF (now `terrain/shaders/pbr_light.glsl`),
  a dielectric with its biome textures' roughness and occlusion; nothing
  measurable in cost. The trees take the same switch (a leaf's waxy
  specular over their translucent diffuse), the asteroids their own
  (`AsteroidSettings.pbr`, on at every preset).
- `QualitySettings.DISTINCT_PRESETS`: a section whose cheaper presets
  coincide reads as the highest level it equals.
- `terrain_shots.py --model PATH`: the `ship` and `ship_fill` poses, a
  game's model whole and filling the screen; the terrain demo's F8 cycles
  the models' preset, and it hangs SpaceFlight's tie-interceptor beside the
  white test ball (`--test-ship`, `--no-test-ship`).

### Changed

- The far sea is no longer a sharp mirror (#55): the rough fresnel and the
  reflection's blur take the unresolved slopes the grazing flattening hid
  (capped at 0.4), so far water reflects less and blurrier, its colour
  showing through, and the seam with the rippled near water fades. LOW
  (no fresnel table) takes them as a steeper Schlick look.

### Fixed

- glTF models were decoded to linear light twice: panda3d-gltf loads their
  colour textures as sRGB, and the model shader decoded them again (too
  dark, too saturated). `objects.mark_model` marks the parts authored in
  linear light (on each geom's state); the base colour is now a PBR
  material's `baseColor` (its `diffuse` is darkened by its metalness).

## [0.4.0] 2026-11-12

### Added

- Vegetation placement, Serious Sam 4's way (VEGETATION_PLAN.md V1,
  `docs/source/vegetation.md`): a vegetation density per vertex (procedural,
  painted over by a level's `density:` paints, `stamps.DensityPaint`), the
  ground's convexity, the trees and the small plants on jittered grids whose
  cells derive from the baked crowns (`trees/crowns.json`), per-group rules
  (instances per hectare by biome, slope, convexity and altitude ramps).
- The trees one by one (`world_builder.terrain.trees`, `terrain.trees`): the
  plants placed on each chunk drawn as instanced meshes near the camera
  (`VegetationSettings.mesh_range`) and as impostors out to `tree_range`
  (one point per plant, drawn from views baked by
  `scripts/bake_tree_impostors.py`), crossing over a dithered band; rocks and
  bushes are meshes only. `scripts/build_tree_assets.py`, `tree_gallery.py`
  and `vegetation_bench.py` make and look at them.
- The far forest (V2): Bruneton and Neyret's shader-map in the ground's
  shader, from tables measured on our own trees
  (`scripts/bake_forest_tables.py`, `terrain.far_forest`), fed by four new
  bytes per terrain vertex (the trees' cover, the far groups' densities); the
  forest floor under the trees, grass in the clearings. The terrain's vertex
  record is now 40 bytes (`chunkgen.VERTEX_DTYPE`, the native `chunk.c`:
  rebuild the noise library).

- `scripts/frame_profile.py --at LAT LON ALT HEADING PITCH` (repeatable):
  more poses, from the demo's printed camera line.

- `World(light_period=N)`: the light at the camera and the tracked nodes
  (`lights_at`, the CPU's march through the clouds' shadow) reckoned every N
  frames, at once when the sun moves or the tracked nodes change. 1 (the
  default) is every frame, as before.
- `world_builder.atmosphere.tables`: the atmospheres' precomputed tables
  (Hillaire 2020): the sunlight's transmittance (256 x 64, read by
  `atmoTransmittance`) and the light scattered more than once (32 x 32,
  `atmoMultiple`), built on the CPU when an atmosphere is added;
  `inscatter_reference`, a CPU reference for a view ray.
- The sky-view table (`world_builder.atmosphere.sky_view.SkyView`,
  `Sky.attach_view`): the air from the camera to space for every direction,
  baked each frame inside an atmosphere; the sky, the sea's reflection of it
  and the stars read it instead of marching (from space they still march).
- The aerial-perspective cells (`world_builder.atmosphere.aerial`,
  `Atmospheres.attach_aerial`, `AtmosphereSettings.aerial`): the air in front
  of the terrain, sea and models from a 32 x 32 x 32 grid over the view baked
  each frame, instead of a march per pixel (within 128 km, the camera inside
  an atmosphere; marched elsewhere, as before).
- `AtmosphereParams.ground_albedo` (0.3): the ground's bounce in the
  multiple scattering.
- An ozone layer in the air (`AtmosphereParams.ozone`, `ozone_altitude`,
  `ozone_width`; Hillaire's Earth values): it absorbs orange and green, so
  the twilight sky stays blue instead of olive. In the view rays, the
  multiple scattering and the sunlight (its depth toward the sun marched
  into the transmittance table's alpha; `transmittance_to_sun` includes it).
- The clouds' light volume (`world_builder.clouds.light_volume`,
  `ShadowSettings.cloud_light_size` and `cloud_light_slices`; RENDERING_PLAN.md
  part C): the clouds' optical depth toward the sun and up for every voxel of
  their slab around the camera, baked a slice or two a frame when the sun turns
  or the camera moves far. The raymarch lights its clouds by it in place of the
  shadow maps' levels, takes the sky's reach from its depth up in place of the
  height ramp, and far away (`march.LIGHT_LOCAL_FOOTPRINT`) its sunlight from it
  alone, without the sun march's local steps (`uCloudDebug` 512 back to the maps
  and the ramp, 1024 the whole chord). Off at LOW, 128 at MID, 256 at HIGH and
  ULTRA.
- God rays (`AtmosphereSettings.god_rays`, on at HIGH and ULTRA): the clouds'
  and the mountains' shadows in the air of the aerial cells and the sky-view
  table (`god_rays.glsl`; `Atmospheres.god_ray_root`, `bind_god_rays`):
  shafts under broken cloud and down valleys at a low sun, across the sky too.
  `frame_profile.py` has a `godrays` column.
- A frame-rate cap (`world_builder.display`: `DisplaySettings.frame_cap`,
  off (0) by default, 90 on a 180 Hz display; `FrameCap`, which `World` and the demo make): the
  `display` section of `WorldSettings`, a choice kept by every preset
  (`QualitySettings.LEVELLED` False; the schema's sections say `levelled`).
  Capped at a divisor of the display's refresh, every frame shows for the
  same time: a compositor held a 6.9 ms frame for one 5.5 ms refresh or two,
  and turning stuttered (performance.md §27). The demos and benchmarks take
  `--frame-cap N` (the benchmarks 0 by default).
- `flight_bench.py --flight turn --at LAT LON ALT HEADING PITCH --sun AZ EL`:
  turning on the spot; the trace times the light volume, the cloud maps, the
  atmospheres, the sky and the shadow maps too, and the report has p99.

### Changed

- HIGH terrain drops one level of the finest LOD (`TerrainSettings.min_level`
  defaults to 1, about 3.6 m of vertex spacing); ULTRA keeps the finest (0).

- Each terrain chunk carries a coarse mesh over its own vertices (every
  other one: `chunkgen.triangle_indices(COARSE_STRIDE)`, a quarter of the
  triangles), drawn instead of the full one by the clouds' depth passes and
  the sea's reflection (`mesh.COARSE_PASSES`); `build_chunk_node` returns a
  node holding the two. Up to 0.3 ms less a frame at 2560 x 1440.

- The clouds' shadow on the terrain and the sea, with the raymarch, from one
  pass at the depth passes' resolution (`clouds.march._GroundShadow`,
  `PlanetClouds.bind_ground_shadow`, which `World` and the demo call): the
  ground reads it back by distance, per pixel where none agrees and in the
  sea's reflection. 0.36-0.70 ms less a frame at 2560 x 1440. The terrain's
  debug view 6 shows the clouds' shadow alone.

- The raymarch's resolve in motion: each frame takes at least about a cycle
  of the block (`march.MOVING_WEIGHTS`: 1/8 at 4 x 2), and the clamp's
  statistics come from a seamless window (the 4 x 4 samples about a pixel,
  weighted by a radial bump that vanishes two samples away;
  `march.stats_window` mirrors it). The 33-frame history had lagged clouds
  whose look changes fast in flight, and the clamp had cut that lag along its
  box's jumps between the block's cells: a mosaic of 4 x 2 blocks and grain on
  shaded cloud. Specks in motion 12.9 to 6.8 % and 17.0 to 6.4 % at the
  user's poses, +0.05 to 0.13 ms (performance.md §30). `STATS_REACH_MOVING`
  is gone.

- The raymarch's steps no longer lengthen as a ray's light is spent in a
  cloud. That made the steps' grid follow what the samples found, and the
  visits' jitter left its contours: bands across a tower's face, strongest
  behind a thin veil. 0.36 ms more over a stratus deck at 2560 x 1440
  (performance.md §29). `march.STEP_DEEPENING` is gone.

- The demo and the scripts sharing its options (`terrain_shots.py`,
  `motion_shots.py`, `flight_bench.py`, `frame_profile.py`) draw the clouds by
  genus by default: `--genera` is on, `--no-genera` for the plain field
  (`cloud_bench.py` keeps its own opt-in `--genera` and pose sets).
  `motion_shots.py` and `frame_profile.py` now honour `--start` (they
  ignored it), and `motion_shots.py` takes the sun from the start pose as
  the demo does.

- The raymarched clouds' multiple-scattering fill and second order fade with
  the cloud above (`1 / (1 + 0.2 * depth)` of the light volume's column up):
  a cumulonimbus's base and its anvil's underside are dark grey at noon (0.57
  of a lit cumulus's brightness, was 0.74); thin cumulus and dusk unchanged.
  `--cloud-debug 2048` for the old look.
- The sea decodes its reflection with the inverse of `displayColour`
  (`displayInverse`), not of the per-channel tonemap: the sky and the clouds
  keep a bright colour's hue, and decoded per channel a lit cloud's slight
  warmth came back far redder (red up to 2.9 times its blue for a true 1.11).
- The light volume's read jitter moves on at each sample along a ray (was one
  draw a ray): the error over grey clouds in motion 1.55 to 1.41 levels.
- The raymarched clouds in motion: the composite's depth is no farther than
  the scene's (the march stops there), the history's distance is held within
  the fresh samples', and the history survives a jump small against the
  clouds' distance (`march.HISTORY_JUMP_SHARE`). Flying forward the lagging
  distance put the clouds behind the ground: 90 % of a stratus cut, its edge
  sliding against the mountains, half a descent's clouds missing; now 0.3 % and
  1.6 % (performance.md §28). The clear-sky early-out tests the 3 × 3 samples.
  In motion the resolve keeps a quarter of the clamp's floor and takes this
  frame's samples as their smooth mean: a tower is no longer grainy while the
  camera moves (the grain 1.47 to 1.11 of the still look's), and spreads its
  samples' statistics wider in motion (`STATS_REACH_MOVING`).
- The light volume's reads are jittered by a texel and a slice either way
  (`LIGHT_JITTER`), not half: the dark specks on far towers in motion (2.7 %
  of the cloud off its still look, 1.07 % now).
- The light volume is smoothed once baked (`cloud_light_smooth.frag`, a
  [1, 2, 1] tent along its three axes, one frame a bake, into a third atlas):
  the remaining specks on far towers' shaded sides gone (0.71 % of the cloud
  off its still look at the first pose, 1.25 % at the second, the rest on the
  deck's edges).
- `CloudSettings.march_refresh_moving` (advanced, off): the raymarch traces
  twice the pixels while the camera moves (`march.MOVING_BLOCKS`).
- `scripts/motion_shots.py`: the clouds in motion against converged, flown from
  a pose with the demo's speed rule at a fixed frame time (`--flicker` too).
- The frame cap is off by default (`DisplaySettings.frame_cap` 0).
- The raymarch's steps: each stretch's first step is a random share of its
  length (per pixel and visit), and the field's fine octaves fade by the step's
  length from its distance alone, not the step deepened in a cloud: both drew
  bands up a tower's face seen level (weaker now; the rest is the step budget,
  RENDERING_PLAN.md "After C").
- The clouds' two finest fbm octaves are turned off the noise's axes
  (`noise.OCTAVE_TURNS`, `OCTAVE_3_TURN` / `OCTAVE_4_TURN` in
  cloud_field.glsl), as the billows already were: the value noise's lattice
  planes drew stacked slices and interference lines across a tower's face seen
  at a grazing angle. The clouds' fine detail is a different pattern; their
  coverage is unchanged (the calibration follows `noise.fbm`).
- The air's light scattered more than once comes from the multiple-scattering
  table instead of a flat share of the sunlight: the planet's shadow at dusk
  is lit by the sky above it, and the low sky by day is brighter (the
  ground's bounce). `AtmosphereParams.multiple_scattering` is now that
  light's scale (1, physical), no longer a share (0.12). The per-pixel march
  reads the sunlight's transmittance from its table (cost even); the
  multiple-scattering read and the ozone cost ~0.2-0.7 ms at 2560 x 1440,
  HIGH, until the sky-view and aerial-perspective tables take the march off.

- The raymarch's two scene-depth passes are drawn at half the view's
  resolution per axis (`march.DEPTH_SCALE` 2): about 0.45-0.55 ms less a
  frame in SpaceFlight's Mission 3 at 2560 x 1440; static shots identical
  but for a few pixels.
- The raymarch's billows are bent by a tileable curl noise
  (`march.CURL_STRENGTH` 2, `noise.curl_noise_volume`): wisps and small
  fragments curl into tufts. +0.0-0.15 ms at 2560 x 1440, HIGH; steadiness
  unchanged.
- The clouds take a second order of scattering (`CloudOptics.octave_gain`
  0.3, `octave_attenuation` 0.5, every cloud type): sunlight that scattered
  once more sees half the sunward depth, its phase half-way to isotropic, as
  EVE-Redux's multiple-scattering lobe. A share of the first order's light,
  so lit tops keep their brightness and shadowed sides open up. The far
  clouds' table (`deckLight`) is RGBA: the second order's column mean in
  alpha. `octave_gain` 0 is the old look.
- `CloudSettings.march_resolution` (per axis: 0.25, 0.5, 1.0) is now
  `march_block` (bx, by): the march traces one pixel of each block a frame.
  Besides 4 x 4, 2 x 2 and 1 x 1 (a quarter, a half, full) it takes 4 x 2 (one
  pixel in 8) and 3 x 3 (one in 9), EVE-Redux's default range, in orders where
  consecutive frames never trace touching pixels (`march.block_order`).
  **HIGH now traces 4 x 2** (it was 2 x 2, which ULTRA keeps): its clouds cost
  about 60 % of what they did (0.4-2.9 ms less at 2560 x 1440), a little softer
  in motion (performance.md §24). Saved settings keep their block
  (`RENAMED`; "Quarter", "Half" and "Full" are the same choices).
  `cloud_bench.py --march-block 4x2` (`--march-resolution` still takes 1, 0.5
  or 0.25).
- The raymarched clouds march once over both depth ranges of the split
  cameras (EVE-Redux's single march), not once per range: a ray runs from the
  near range's near plane to its surface, else the far range's, and stops
  once opaque, so a cloud near the camera spares the march what lies behind
  it. Each range keeps its own step budget. Two cards lay the one result over
  the view (the near range's over the pixels its depth pass drew). Clouds cost
  0.3-1.8 ms less at 2560 x 1440, HIGH, where the camera is in or near cloud
  (performance.md §24); the look is unchanged. `cloud_bench.py --passes` has a
  `-near` column in place of `far` and `near`.
- Fewer render states made per frame for the tracked models: the model
  shader's attrib is only set on a node when it differs (`ModelLighting.apply`).
- The cloud shadow maps and the terrain's shadow bake are not drawn again for
  a sun that moved less than 0.05° since they were (`utils.SUN_TOLERANCE`,
  `sun_moved`): a slowly turning sun redraws them every few frames, not
  every frame.
- The terrain's collision range (`Terrain.enable_collision(max_distance=)`)
  defaults to 20 km, not 100 km: every drawn chunk within it is checked each
  frame.
- The cloud march's per-frame inputs (its matrices, offsets, history flags)
  are bound once and written in place, and `ModelLighting.update` gives the
  shader the body's rotation only when it turned: fewer render states made
  each frame.
- `World.update` reads the tracked nodes' positions once, keeps the bodies'
  centres and radii, and the caster map compares its casters by key (no
  quadratic list scan).

### Fixed

- A stutter every 16 frames in the demo: its HUD, naming each settings
  section's preset, built every preset anew, and each settings object
  resolved its class's type hints (~0.3 ms each, ~6 ms a refresh). The hints
  are now resolved once per class (`quality._type_hints`); the frame's p95 at
  a still pose fell from 17.7 to 14.3 ms.
- Trees in clouds: the raymarch's depth passes draw the trees too (their
  impostors sized in the pass's pixels, `trees.pass_state`), and the resolve
  weighs each sample by how near the scene it stopped at is to the pixel's
  (`uSceneDepthNear`, `uSceneDepthFar`): a tree in a cloud no longer stands
  unfogged in front of it or shows a halo of sky around it. The impostors'
  facing and the artifacts where cloud met terrain are corrected.
- The tree population's tuning (`forest.SPECIES`) changed `TREE_CELL`; the
  far forest's tables are baked again for it.

### Removed

- The ray-marched canopy (`vegetation.Canopy`, `terrain.canopy`, the
  `canopy*` and `vegetation_cells` shaders, the ground's shell variant
  `terrain_veg.frag`): the trees one by one (`terrain.trees`) and the far
  forest draw the vegetation. `VegetationSettings` keeps `enabled`,
  `mesh_range` and `tree_range`; `terrain.vegetation` replaces
  `terrain.canopy`. Saved settings with the old knobs still load (they are
  dropped).

## [0.3.0] 2026-11-04

### Added

- Clouds by genus (`world_builder.clouds.genera`,
  docs/source/clouds.md#genera; #45): stratus, and cumulus growing with the
  convective depth through congestus to cumulonimbus, drawn by billboards.
  `PlanetClouds(genera=GeneraSpec(...))`, `CloudLook.genera`, `--genera` in
  the terrain demo, `terrain_shots.py` and `cloud_bench.py` (its genera
  poses). The maps are a placeholder for the weather: features around one
  point.
  - `CloudType.CONVECTIVE` and `DensityField.min_top`, `anvil`,
    `cell_weight`: a field's top rising with the depth, its anvil, a cell
    octave gathering towers; `CloudSpec.deep_radius`: billboards growing
    with the depth. Neutral by default: the other types are unchanged.
  - The cumulonimbus's anvil spreads as a smooth lens to 3 radii of its
    tower (`noise.SHELF_BAND`, `shelf_lift`, `shelf_fbm`, `with_shelf`,
    `DensityField.shelf_shift`): a deep column's top over its own spread
    map, two octaves only, its top fading in density. It streams downwind
    on the cirrus's upper wind (`genera.anvil_spread`, `upper_wind_at`,
    `GeneraSpec.wind`).
  - The weather cube may carry the depth (a third channel) and the anvil's
    spread (a fourth); the coverage's fbm shift is tabulated by depth.
  - Expensive near the big clouds (docs/source/performance.md §21, §22):
    half resolution makes those frames 2.5-2.9 times faster on a weak GPU.
- `CloudSettings.interior_growth` (on at LOW and MID): billboards deep
  inside a cloud grow and thin as the cube, the same extinction for less
  overdraw.

### Changed

- The raymarch is the default low-cloud renderer at every quality preset
  (`CloudSettings.renderer = "march"`; billboards stay selectable, a
  rebuild). MID now marches at a quarter of the view's resolution (40 steps).
  The sea's reflection still shows the deck alone (no shapes, no stratus);
  a cheap mirror march is described in docs/source/clouds.md#the-raymarch.
- Faster raymarch (docs/source/performance.md "Phase 4.2"): the billows share
  the column's noise, the resolve returns early in clear sky, the march stops
  at 4 % transmittance and its steps grow in dense cloud (about 0.4-1.2 ms at
  1440p, half resolution). A quarter resolution meets the cost target
  (2.1-2.3 ms plain, 2.5-3.1 ms genera); HIGH and ULTRA keep a half.
- `CirrusSpec.base` defaults to 11 km (was 8 km): over the cumulonimbus's
  cap, 10.5 km.
- The LOW and MID cloud presets draw the clouds at half resolution
  (`CloudSettings.half_resolution`): 2.5-2.9 times faster frames near big
  clouds on a weak GPU. HIGH and ULTRA keep full resolution.

- Raymarched low clouds, now the default renderer at every preset
  (`CloudSettings.renderer = "march"`; `"billboards"` stays selectable; `world_builder.clouds.march`,
  docs/source/clouds.md#the-raymarch; #45).
  - `CloudMarch` draws the billboards' field, weather, lighting and far
    field per pixel, from the camera to the scene's depth: a game's model
    inside a cloud is hidden by just the cloud in front of it, and the
    camera inside a cloud sees it all around. It reaches orbit with no deck.
  - One pixel of every 2 × 2 block (4 × 4 at a quarter resolution: LOW and MID) is traced each frame and gathered into
    the full resolution by reprojection (`march_resolution`, `march_steps`,
    stepped by the quality presets). The result is laid over the scene at
    the cloud's own depth, so models cut it at full resolution.
  - 1.3-2 times the billboards' cost over open sky on a weak GPU, the same
    inside the slab, two-fifths in a dense cloud
    (docs/source/performance.md §20).
  - The raymarch draws the genera (`CloudMarch(genera=...)`, one pass of two
    families, `march.family_segments`), and `PlanetClouds` no longer forces
    billboards with them; both families cast their shadows.
  - The raymarch is steadier at every preset: a blue-noise jitter at the march's
    pixel (the gradient noise at the view's stride put a lattice of diagonal
    stripes in motion), features finer than a step fade to their means (the far
    shimmer), the resolve's statistics and reprojection distance are smooth
    across a block, and a pixel on fresh samples takes their smooth mean
    (`march.blue_noise`, `march.SMOOTHING`). `cloud_bench.py --jitter`,
    `--passes` and `--steps-sweep` measure it; debug bits 128 and 256.
  - The raymarch casts a cloud shadow on the ground, sea and models, as the
    billboards do (`CloudMarch.shadow_layer`, `shadow_field`,
    `bind_shadow_inputs`, `sun_visibility`), and reads the cloud shadow maps'
    levels for its own lighting (`PlanetClouds.bind_maps`; the maps' texels
    hold the depth a quarter, a half and three quarters of the way along the
    chord, `noise.cloud_shadow_on_sphere(levels=True)`).
- `Knob.kept`: a settings knob that is a choice rather than a level of
  quality. Moving to a preset (`WorldSettings.with_level`,
  `with_section_level`, `QualitySettings.at_level`) keeps it, and it makes
  nothing custom. The clouds' renderer is one: cycling the quality presets
  no longer switches the raymarch back to billboards.
  - `PlanetClouds.use_split_depth` hands it the split cameras (`World` does
    it in `use_split_depth`); `PlanetClouds.set_visible` hides either
    renderer; a change of renderer rebuilds the volume live.
  - The billboards' lighting moved, unchanged, into
    `clouds/shaders/cloud_shading.glsl`, which both renderers share.
  - `scripts/cloud_bench.py` times and shoots the clouds alone (no terrain)
    with either renderer, still or moving. Its `--interactive` mode flies a
    probe ball in and out of the clouds. `terrain_shots.py` and the terrain
    demo take `--cloud-renderer`.

- High cirrus over a planet's clouds (`world_builder.clouds.cirrus`,
  docs/source/atmosphere.md#cirrus).
  - `CloudSheet`, built by `PlanetClouds(cirrus=CirrusSpec())`, or
    `CloudLook(cirrus=...)` in a `World`: baked patches of cirrus uncinus
    stamped on one sheet at 8-9 km. Each patch has cottony tufts along a
    curved front, comet tails that curve, widen and merge, and strands of
    uneven width and strength along every curve.
  - `scripts/bake_cirrus_atlas.py` bakes the 24 patches into
    `clouds/cirrus_atlas.png/.json`; `scripts/cirrus_preview.py` draws the
    atlas, or the placed field beside a reference photo, for tuning.
  - The stamps are a Poisson field, thinned by a cover map of the cirrus's
    own (anvils over the wet tropics, streaks along the jets, a shield ahead
    of each low), so that the share of sky under a stamp is the map's. Each
    has its tufts downwind along the upper wind (the jet streams, bent
    around the weather's cyclones). Neighbours stay parallel: their heading
    wanders together, and stamps fade out where the wind turns along their
    length.
  - It draws behind every cumulus where sight lines leave its sphere and in
    front of them where they enter it, so the order holds from the ground to
    orbit and in the sea's mirror, with no sorting.
  - `PlanetClouds` (and `World`, before building anything) refuses cirrus
    that is not above the clouds or not inside the air.
  - `weather.py` gains the upper wind (`WeatherSpec.jets`, `upper_wind`,
    `stream_table`, `stream_vortices`) and the cirrus cover
    (`cirrus_cover_map`).
  - The terrain and world demos draw it (C toggles it); `terrain_shots.py`
    gains the `cirrus_up`, `cirrus_between`, `cirrus_above` and
    `cirrus_dusk` poses.
  - Its cost is not measured yet: see docs/source/performance_backlog.md,
    "Cirrus".
- `world_builder.shadows`: what hides the sun from a point, for every
  receiver (docs/source/shadows.md). Its first term is the eclipse: each
  body hides the sun's disc for the others, with a physical penumbra
  (`shadows.glsl`'s `eclipseVisibility`, the covered share of the sun's
  disc). It darkens the terrain and far water, the cloud billboards and
  deck, the air's samples (the sky and the aerial perspective), and the
  sky light (down to `ECLIPSE_SKY_FLOOR`). `Shadows` feeds the shared
  uniforms, as `Atmospheres` does; `Shadows.eclipse` is its CPU twin, which
  `World.light_at` (Panda3D's lights, the sea's near look) now applies: an
  airless moon in its planet's shadow goes dark. `Shadows.set_sun` works
  out which bodies' shadows can reach which, so a view with no eclipse
  costs about what it did (within ~0.2 ms). (#13)
- Cloud shadows (#11): the planet's clouds shade the terrain, the far
  water and the near sea, marched per pixel through the deck's density
  field toward the sun (`cloud_field.glsl`'s `cloudShadowDepth`, its CPU twin
  `noise.cloud_shadow_on_sphere`), so the shadow follows the clouds drawn
  and the sun. `CloudVolume.bind_shadow_inputs(node)` lets a node's
  shaders read them, and `PlanetClouds.bind_shadow_inputs` its volume's,
  again after a change of renderer (`World` binds each body's clouds to
  its terrain; a raymarched volume casts none yet);
  `CloudVolume.sun_visibility` (and `PlanetClouds'`) is the CPU side, in
  `World.sun_visibility` and `lights_at`. The march takes the genera's
  weather (convective depth, cell octave, anvil shelf) where its chord
  enters the slab. `PlanetClouds.bind_inputs(bind)` gives every layer's
  shader more inputs (the eclipses: `World` binds them so). `ShadowSettings`
  (`cloud_shadow_steps`) is a new `shadows` section of `WorldSettings`.
  `Sea.set_light(light, sun=...)` takes the sun's share apart, which the
  shadow dims per pixel. Far away and under a grazing sun the march gives
  way to its mean (`noise.ground_shadow_table`), which neither sparkles
  nor bands. F7 in the terrain demos cycles the shadows' preset.
  `terrain_shots.py` gains `clouds_noon`, `clouds_low` and
  `clouds_grazing`.
- Mountain shadows (#11): each body's shadow ceiling cube map
  (`world_builder.terrain.shadow_map`: per texel the lowest altitude from
  which the sun clears every occluder, and how far the occluder is),
  baked in the worker pool for each sun in one pass over a sun-aligned grid
  (~2.3 s at 1024), its heights sampled once. `ShadowMap` (one per body in
  `World`, `Body.shadow_map`) swaps it in when ready; shadows.glsl's
  `terrainShadow` reads it with a physical penumbra, on the terrain (the
  moon's craters too), the near sea and the clouds; its CPU twin is in
  `World.sun_visibility` and `lights_at`. `ShadowSettings.terrain_map_size`
  sets its size. `terrain_shots.py` gains `mountains_low`,
  `mountains_orbit` and `moon_terminator`.
- Nearby ridges' shadows (#11): `terrain.shadow_map.LocalShadowMap`, a 50 m
  shadow map around the camera (owned by each body's `ShadowMap`) for the
  occluders nearer than the global map's reach, sampled in the pool as the
  camera moves a quarter of it and baked for each sun (~1 s);
  `terrainShadow` takes the lesser of the two maps.
  `ShadowSettings.local_map_size` and `local_map_spacing` set it.
- The clouds' shadow from maps (#11): `clouds.shadow_map.CloudShadowMaps`
  marches it once per texel of two maps around the camera (by where the
  sun's ray enters the clouds' base) instead of once per pixel of ground,
  drawn again when the camera has moved a quarter of a map or the sun has
  turned. `ShadowSettings.cloud_map_size` sets them; `World` makes them for
  a body with clouds (`Body.cloud_maps`).
- Long cloud shadows (#11): with a low sun, each cloud billboard looks
  past its own march toward the sun for the clouds kilometres away that
  shade it (`cloud_field.glsl`'s `cloudFarDepth`, per vertex, its CPU twin
  `noise.far_cloud_depth`). `ShadowSettings.cloud_far_reach` sets how far
  (0: off). `terrain_shots.py` gains `dusk_in_clouds` and
  `dusk_above_clouds`.
- Models drawn as the world is (#13): `world_builder.objects`, a model
  shader that decodes a model's colour, lights it as the terrain lights its
  ground and tonemaps it alike, with the air in front, and shades it per
  pixel by every world shadow (`model_light.glsl`'s `modelSunlight`: the
  eclipses, the body's air, clouds and mountains). `World.track_light(node,
  shader=True)` draws a model with it, by the inputs of the body nearest it
  (`Body.models`, `ModelLighting`). On an airless body the sun sets at its
  own horizon with a penumbra (`shadows.glsl`'s `ownShadow`, CPU twin
  `Shadows.own_shadow`). The demos' test balls (now a white and a textured
  one) use it; M switches them to Panda3D's lighting. `terrain_shots.py`
  gains `ball_noon`, `ball_sunset`, `ball_eclipse`, `ball_cloud_edge`,
  `ball_mountain_edge` and `--panda-lights`.
- The mountains' shadow maps are baked on the GPU (#11): with a window,
  `ShadowMap` (`output=`, which `World` passes) marches each texel of the
  global cube map and each node of the local map toward the sun in a
  fragment shader (`terrain.shadow_bake`), a band of rows a frame: a new
  sun's maps within a few frames, not seconds, and the worker pool left
  to the terrain. The CPU twins march the texels around a point
  (`march_ceiling`, `march_local`). Without a window, the pool bakes as
  before. `sky.starfield.texel_directions`.
- Ring shadows (#13): a ring dims the sun crossing it, on its planet's
  terrain, sea, clouds, air and models: a band of shadow with its ringlets
  in it (`Shadows.add_ring`, `shadows.glsl`'s `ringVisibility`, CPU twin
  `Shadows.ring_visibility`; its depth from its rocks and dust,
  `asteroids.haze.ring_depth`). `World` adds every ring field's. The
  bodies' shadows fall on the rocks and the haze (a planet's across its
  ring). `terrain_shots.py` gains `ring_shadow_ground`,
  `ring_shadow_orbit` and `ring_planet_shadow`.
- Objects cast shadows (#13): a model tracked with
  `World.track_light(node, cast=True)` shadows the terrain, the sea and
  the models the model shader draws, itself too, through a sun-space depth
  map fitted every frame to the casters' bounds
  (`world_builder.shadows.casters.CasterMap`, `World.casters`; read by
  `shadows.glsl`'s `casterShadow`, 3x3 hardware comparisons). Its pass
  draws the casters alone (camera bit 20, `depth.CASTER_BIT`).
  `ShadowSettings.object_shadows` and `caster_map_size` set it. The demos'
  balls cast; `terrain_shots.py` gains `caster_pad`,
  `caster_ship_on_ship`, `caster_self` and `caster_altitude`.
- `World.track_light(node, cast=False)` / `untrack_light(node)`: a game's
  model lit by the light where it is, not at the camera: its own Panda3D sun
  and ambient lights (`world_builder.lights.TrackedLights`), set every
  `update` in one vectorised call. `World.lights_at(points)` and
  `World.sun_visibility(points)` give the light and the world's shadows at
  many points at once (`Atmospheres.light_at`, `transmittance_to_sun`,
  `in_shadow`, `twilight` and `depth_toward` take arrays). The demos' test
  ball is tracked. (#13)
- `SunLook.angular_radius` and `Sky(sun_angular_radius=)`: one sun size, the
  disc the sky draws and every penumbra (`shadows.SUN_ANGULAR_RADIUS`,
  0.55°). (#13)
- `scripts/terrain_shots.py`: a pose's sun can be aimed at a body
  (`AimedSun`), and four eclipse poses: `eclipse_ground`, `eclipse_total`,
  `eclipse_orbit`, `lunar_eclipse`. (#13)
- `world_builder.gravity.Gravity` and `World.gravity_field(g_constant)`: the
  bodies' raw gravity vector at many points at once, from point masses
  (`g = -G sum m (x - p) / |x - p|^3`, capped inside a body at its surface
  value). A fused native kernel (`native/gravity.c`, 4-9x faster) with a numpy
  fallback.
- `world_builder.asteroids`: asteroid fields from a spec, stored nowhere
  (docs/source/asteroids.md). A `FieldSpec` sets the extent (box or ball, soft
  edges), the density and its clumping (noise above a threshold set from a
  coverage), the size distribution (`Distribution`: uniform, normal,
  lognormal, power law, U-shaped, table), spins (axis distribution, size
  scaling, free symmetric-top tumble), prototypes, ice and keep-outs.
  `Scatter` gives the rocks of any part of it, the same every time: Poisson
  cells per size class, density thinning and a Matern hard core (no two
  rocks overlap). A native scatter (`native/scatter.c`) gives numpy's rocks
  ~100x faster. `python -m world_builder.asteroids.preview` draws a field's
  rocks and statistics. (#14)
- Rock prototypes (`asteroids.shape`, `asteroids.prototype`,
  `asteroids.mesh`): an ellipsoid with lumpy noise, ridges and craters,
  meshed on the terrain's cube-sphere grid at four levels of detail (band
  limited, crack-free, with each level's error), with a full-detail normal
  map and a radius grid for collision; built by `ChunkExecutor` workers.
  `scripts/asteroid_gallery.py` renders them. (#14)
- `world_builder.asteroids.field.AsteroidField`: an asteroid field drawn by
  hardware instancing around the camera (one draw per prototype and level
  of detail), rocks held per size class within their drawing distance,
  levels of detail by pixel error, spin and tumble in the vertex shader at
  the game's clock, the terrain's materials and lighting. `AsteroidSettings`
  (the `asteroids` section of `WorldSettings`) sets its costs.
  `scripts/demo_asteroids.py` flies through one; `scripts/asteroid_bench.py
  --field` times it: 3-5 ms p95 frames against SpaceFlight's 10-37 ms for
  the same 15 km cube. (#14)
- `AsteroidField.enable_collision`: the rocks near the camera solid to a
  game's CollisionTraverser, through a native solid
  (`native/asteroid_collision.cpp`, in the collision library) testing spheres
  and segments against each rock's finest mesh as drawn, turned to the
  field's time; one entry per collider. Its owner gives the material
  (`material_at`) and the surface's speed (`velocity_at`) at a hit.
  `scripts/asteroid_bench.py --collision` times it: 2.4 ms a traverse
  against 32 ms for SpaceFlight's per-rock spheres. (#14)
- An `AsteroidField` without a camera (headless) keeps its rocks and their
  collision up to date and draws nothing. (#14)
- `scripts/asteroid_bench.py`: frame times of an asteroid field flown along
  fixed paths; `--legacy` rebuilds SpaceFlight's current field (one node and
  collision sphere per rock) as the reference to beat. (#14)
- `scripts/compare_shots.py`: compares two folders of screenshots pixel by
  pixel, for shader changes meant to change nothing. (#14)

- Big rocks near the camera drawn as terrain (`asteroids.promotion`,
  `asteroids.rock.RockSpec`): the terrain's level of detail and collision
  within ~0.8 radii of their surface, turning with the field's time; pooled
  `Terrain`s on the field's workers and textures. `AsteroidSettings` gains
  `terrain_min_radius` and `max_terrain_rocks`.
  `scripts/asteroid_bench.py --flight approach` flies into one, and
  `--terrain-rocks N` overrides their number. (#14)
- Crooked asteroid shapes (`ShapeSpec.family`): besides round rocks (now
  with big bulges), contact binaries (two lobes at an angle, a waist, as
  Toutatis), bent and twisted rocks (as 54509 YORP) and angular fragments
  (planes clipping the body). Small rocks are mostly crooked, big ones
  mostly round (`ShapeSpec.round_share`, 15 % to 85 %), chosen by the
  scatter in numpy and C alike (native interface 13). Lumps are evaluated
  on the body's surface. `asteroid_gallery.py --family NAME --views N`.
  (#14)
- Ice in patches (`asteroids.shape.IcePatches`, `MaterialSpec.patch_scale`):
  a rock's ice covers its share of the surface where a smooth noise ranks
  highest, a few patches of ice on a rocky rock, a few of rock on an icy
  one, each pure (no rock/snow blend, no beige). The rank is the normal
  map's fourth channel (RGBA8); the rock's terrain and `material_at` read
  the same function. Far rocks keep the patches' mean colours. (#14)
- The terrain draws any body (`spec.evaluator()`; a `Planet` or a rock), with
  per-body height bounds for the LOD pass (a small body was mostly culled
  by the planets' -7 km), a texture period per grid (`grid_for(radius,
  uv_period)`: no stretched textures on small bodies), an orientation
  (`Terrain(orientation=)`, `set_orientation`: a turning body), lighting as
  an object (`spec.radial_light`), a plain display encoding
  (`Terrain(tonemap=False)`) and shared texture arrays (`Terrain(textures=)`).
  (#14)
- `World` takes no body for open space: the sky, the sun and the lights
  alone, `space_ambient` the sky light away from any body. (#14)
- Planet rings: `asteroids.spec.Annulus` (inner and outer radius,
  thickness, soft faces and rims, a radial profile of ringlets and gaps),
  in the numpy and native scatter (native interface 11), and a `ring`
  preset 220,000 km across. (#14)
- The haze of the rocks not drawn (`asteroids.haze`, `shaders/haze.frag`):
  along each pixel's ray, the cross-section of the rocks under the drawn
  size (the hard core's thinning included) and past the field's `far`, plus
  `Density(dust=)`, lit as Lambert spheres. A ring is a band of light from
  afar; rocks appear out of it on approach. Drawn by the far camera of a
  split from its near plane, on a hull pulled inside the far plane.
  `AsteroidField(haze=)`. The haze averages the clumps (backlog). (#14)
- `World(fields=[FieldLook(...)])` and `World.field(name)`: asteroid fields
  and rings in a world, on its pool, settings, sun and clock, part of its
  loading. `scripts/demo_asteroids.py` is built on it (split depth, the sky,
  render's origin at the camera) and gains `--preset ring` and a far view
  (Home). (#14)

- A planet's clouds are one part, `world_builder.clouds.planet.PlanetClouds`,
  with two layers named by how they are drawn:
  `clouds.sphere.SphericalClouds` is now `CloudVolume` (the low clouds:
  billboard shells and the far deck), and the cirrus is
  `clouds.cirrus.CloudSheet`. `PlanetClouds` takes `SphericalClouds`'
  arguments plus `cirrus`, drives both layers (sun, sky light, settings,
  pixel angle, half resolution, update, removal) and checks the cirrus
  against the low clouds and the air (`planet.check_layers`). In a `World`,
  `Body.clouds` is a `PlanetClouds` (the volume: `body.clouds.volume`) and
  the cirrus is `CloudLook.cirrus`.
- More realistic planet relief (#9). The same seed now gives a different
  planet, and the demo level moved to keep a coast to its north and a range
  to its south:
  - tectonic plates (`terrain.plates`, `ElevationParams.plates`, 14 by
    default, none on the moon): mountain belts where plates close, mid-ocean
    ridges and rift valleys where they open, long straight coasts where they
    slide, and continents pulled onto plate edges. The noise mask still
    raises a few ranges inside plates;
  - ranges are massifs: a summit level that rises and falls along a range,
    and a crest profile with broad valleys and sharp ridges instead of
    `crest**3`, so a range is mostly mountain rather than a few spikes;
  - plains: a regional character field scales hills and detail, from flat
    plains to rough country (flat land at 100 m: 0-4 % of earthlike land
    patches before, 30-55 % now);
  - coasts: a regional coast style, smooth (the shore follows the
    continental field) or rugged (islets and inlets);
  - desert landforms on arid land (`terrain.landforms`, each a toggle in
    `ElevationParams` and only computed where it is): sand seas of
    Sandastray's dunes (its nine layered noises, combined by min, add and
    multiply: rounded dunes with sharp crests, 100-150 m high) on every
    arid plain, at any height (most plains of the desert planet), and
    tablelands in some upland regions: tables on a warped Voronoi noise cut
    by valleys that widen with a regional erosion stage, from narrow
    canyons to plains with rounded mesas, buttes and spires, their walls
    shaped by the planet's rock strata (`terrain.strata`: hard layers in
    cliffs with ledges shedding gently outward, soft ones in slopes, a
    talus at the foot; the wall rises straight on from the talus' top) and
    tinted by them in bands (a strata mask in each vertex's sixth biome
    byte). All band limited: coarse chunks keep their mean height.
    Tableland chunks cost about 4 times the others (23 ms against 6 ms);
  - rock starts at 35 degrees, not 30 (`biomes.ROCK_SLOPE`);
  - cost: fine chunks as before; coarse chunks (level 7 and up at 600 km,
    which evaluate the low band directly) about 25 ms instead of 13 ms; the
    pool's throughput in `terrain.bench` 340 chunks/s instead of 399.
    `plates=0` saves most of it.
  `scripts/terrain_metrics.py` measures flatness, slopes, coast roughness
  and peaks per preset. `scripts/find_landforms.py` finds places over each
  desert landform (sand seas, canyons by depth, mesas by relief), and the demos (`demo_terrain.py`, `demo_world.py`,
  `terrain_shots.py`) take `--planet PRESET`, `--seed N` and
  `--start LAT LON`.
- The terrain demo's moon is 21,000 km out (was 10,000 km): as wide in the
  sky as the sun, so it can eclipse it. (#13)
- The terrain demos (`demo_terrain.py`, `demo_world.py`, and the shots and
  flight bench built on them) take `--ring`: a small ring of dust and rocks
  around the planet, in its equator's plane, 1.5 to 2.1 radii out
  (`ring_spec`; off by default, so runs compare with earlier ones).
  `terrain_shots.py --ring` adds its poses, `ring_ground` and `ring_orbit`.
  (#13)
- `sky.SUN_ANGULAR_RADIUS` moves to `world_builder.shadows` (`sky` still
  imports it). (#13)
- Asteroid fields without thresholds (#14):
  - each size class holds a ball of cells around the camera (not a box),
    moved by its difference and grown over frames (about 30,000 new cells a
    frame); `AsteroidField.loading` waits for every window to be within 10 %
    of its range. Crossing a cell in a ring cost 230 ms, now a few ms;
  - `far` defaults to None (each rock as far as its size draws it); a far,
    or a window still growing, fades its class's rocks out over its last
    fifth, and the haze takes them in, class by class (no square, no
    fronts);
  - the haze between the camera and a rock veils it (`haze.glsl`, shared by
    the haze and the rocks): far rocks melt into the haze they leave to;
  - a native visible pass (`native/visible.c`, interface 12) over a compact
    copy of the rocks held, which also lists the big rocks near for the
    terrain rocks (they cost 19 ms a frame in a ring);
  - `instance_budget` counts rocks drawn in view (HIGH 80,000), and a new
    `held_budget` (HIGH 300,000) bounds the rocks held in every direction:
    a ring is drawn down to 2 pixels (it was 12);
  - a coarser mesh level (2 quads a face side) for rocks a few pixels wide;
  - what the haze misses per metre is tabulated each frame (one lookup a
    sample: the ring's frames 23 ms to 12);
  - only new rows of the instance table are written on the CPU (an upload
    cost 11 ms with 45,000 rocks);
  - `asteroid_bench.py` flies a ring (`--field ring`), reports rocks held
    and in range, and takes `--setting NAME=VALUE`.

- The terrain's fragment shader is split into includes other shaders can
  share, with no pixel changed: `terrain_material.glsl` (the biome texture
  blend, `layeredMaterial`) and `object_light.glsl` (sun, sky light and
  highlight, `objectLight`); it takes `aces_tonemap` from `display.glsl`
  instead of keeping its own copy. (#14)
- **Breaking:** `BodyLook.mass` is required (keyword only), for the gravity
  field; `Body.mass` reads it.
- Terrain chunks generate about 3x faster (~8 ms instead of ~24): the noise
  sums its octaves in a small native library (`native/noise.c`, plain C over
  ctypes), shipped in the platform wheels next to the collision library and
  built by `invoke native`. Without it the numpy noise runs, with the same
  results to ~1e-12. The weather map, the Milky Way glow and the sea level
  are computed faster through it too. (#20)
- Wanted chunks are generated by benefit: ground nothing covers yet first,
  then the chunks largest on screen, those in view before those behind
  (`Terrain.update(..., camera_forward=)`, passed by `World`). (#20)
- The worker processes start with the pool, during the caller's own
  start-up, and keep glibc's freed memory (Linux): the demo's first frame
  comes in ~3.8 s instead of ~6.9, its ground is loaded in ~12 s instead of
  ~22. (#20)
- The sky is drawn after the opaque ground, only where it shows (its own
  cull bin, `sky.SKY_BIN`, before the clouds'); `CloudSettings.shells` takes
  at most 6 shells (was 7). (#20)
- `OceanSettings.reflection_fov_scale` defaults to 1.1 (was 1.4): fewer
  chunks and billboards in the reflection, no clamped edges measured. (#20)
- Short sight lines through the air take fewer atmosphere samples (from 2,
  for nearby ground), within one 8-bit level of colour. (#20)
- Cloud tiles generate 2-10x faster: the clouds' volume noise runs in the
  native library too (bit for bit), and each tile draws as many candidate
  points as it needs. The clouds' set-up (weather map, deck light) runs in
  the worker pool, and the workers share the weather map instead of each
  building it. The demo's first frame comes in ~2.1 s, its world is loaded
  in ~9 s. (#20)
- Per-frame shader inputs of the ocean are bound once and written in place;
  the clouds' pixel angle and sky light are set only when they change. (#20)
- The sea is drawn by the terrain's own chunks, on the true sphere and with
  the terrain's LOD, instead of by a separate mesh under the camera (#20):
  - `world_builder.ocean.Sea` gives it its near look (the old ocean's waves,
    reflection, depth colour and foam) below `OceanLook.near_band`
    (12-18 km), crossfaded into the terrain's flat water above: the 15 km
    handover and its first-time shader compile are gone. Only chunks with
    water pay for the near look's shader.
  - The swell is a field of the planet-frame point, the same for every
    camera, drifting with the wind by slow rotations (no seams, no anchor
    jumps). It fades out with each chunk's resolution, so it flattens with
    distance through the LOD.
  - Collision and `TerrainQuery` follow the drawn water, swell included,
    instead of the sea-level sphere (`Terrain.set_swell`, which `Sea` calls
    every frame). The swell's CPU copy is `terrain/native/swell.h`, in the
    noise library (ABI 3) and the collision solid, with a numpy fallback.
  - Depth colour and foam read each vertex's own depth instead of seabed
    textures baked on a tangent plane, so they reach every distance the
    chunks resolve; the waves' phases are computed in float64 on the CPU.
  - The coastline is one mesh, without the depth bias that hid two meshes'
    seam.
- The terrain's chunks draw front to back in their own cull bin
  (`terrain.TERRAIN_BIN`, before the opaque bin): 1-1.6 ms less a frame low
  over the sea. Chunks that are all water stay out of the sea's reflection,
  and the near look's swell tilt comes from the vertices instead of being
  evaluated per pixel. (#20)
- The LOD pass runs in the native library (`lod.c`,
  `quadtree.NativeLodSelector`, picked by `make_selector`; the Python
  `LodSelector` stays, as the reference and the fallback): 0.5 ms a pass
  instead of 2.4 at the start pose, and in low flight 1.5 ms off the frame
  and a fifth off the refinement lag. Kept chunks are marked as recently used
  only when they are let go, not on every pass. (#20)
- A chunk's geometry is computed in the native library too (`chunk.c`: face
  directions, normals and slope, the vertex buffer and its box): a chunk
  takes 6.7 ms instead of 8 (median), and the refinement lag in low flight
  drops by another fifth. The planet's rules (curves, biomes, stamps, paints)
  stay in Python only. (#20)
- Terrain tiles hang under cell nodes about 32 km wide (`terrain.CELL_SIZE`),
  so an origin snap moves the cells instead of every tile: the 5-13 ms frame
  every 4 km of low flight is gone (p95 18.7 → 17.4 ms, the mean unchanged).
  `flight_bench.py` takes `--trace` (what the slowest frames spend) and
  `--no-hud`. (#20)
- The planet clouds' back-to-front re-sort runs in the native library
  (`billboards.c`, a radix sort writing the triangle indices): 1.45 → 0.75 ms
  a frame in low flight, p95 17.7 → 16.5 ms, the mean 13.3 → 12.5 ms. The
  numpy fallback sorts stably over the previous order too, so both give the
  same order. (#20)
- The planet clouds' tiles are built in the native library too, straight
  into Panda's vertex buffer (`wb_billboard_vertices`): 0.3-1 ms a tile
  instead of 0.6-3.6, the low flight's p95 16.25 → 15.9 ms and its update
  p95 8.5 → 7.8 ms. (#20)
- `CloudSettings.half_resolution` (off by default): the clouds drawn at half
  the view's resolution into one layer per split-depth range and laid over
  the scene (`clouds.half_res.HalfResClouds`; `World.use_split_depth(depth)`
  gives the world the split cameras it needs). 1-1.7 ms less GPU time low
  over the planet, ~1.2 ms more main-thread time: for GPU-limited setups.
  The demos take `--half-res-clouds`. (#20)
- The terrain's chunks share one render state: their own shader values are
  in a chunk table instead of inputs per chunk node, which made Panda draw
  each chunk in a state of its own. Low flight: mean frame 12.45 → 10.55 ms,
  p95 16 → 14.1 ms, refinement lag ~190 → ~150 ms (median); the images are
  unchanged (#20):
  - The table is a float texture on the terrain's root (`uChunkTable`), one
    slot per uploaded chunk, three texels each: centre and swell band; uv
    origin, uv step and skirt depth; level and face. Slots are freed when
    chunks are evicted, and the table doubles when it runs out.
  - Every vertex names its chunk's slot in `biome_b`'s last two bytes,
    written at upload (`mesh.build_chunk_node(chunk, margin, slot)`). The
    skirt flag is now `biome_b`'s top bit (the alpha byte >= 128); the
    generated chunk data keep 255 there.
  - The chunk nodes' `uChunk`, `uChunkCentre`, `uLevel` and `uFace` inputs
    are gone; `terrain.vert` fetches the values and hands the level and the
    vertex step to the fragment stage as flat varyings.
- The demos and scripts load `transform-cache false`: the camera-relative
  world gives every drawn node a new net transform every frame, so Panda's
  composed-transform cache only made garbage to collect. Low flight: mean
  10.65 → 9.6 ms, p95 14.25 → 13.05 ms. Recommended for games
  (docs/source/world.md). (#20)
- The terrain's store and node trims move a kept chunk they meet to the end
  of the LRU order instead of walking past every kept chunk each frame
  (0.42 ms each), and the chunk table copies only the new slots: low flight
  mean 9.75 → 8.65 ms, p95 13.3 → 11.65 ms. (#20)
- `Sea.update` costs 0.2 ms a frame instead of 0.47: the swell's drift has
  its constant terms computed once (`ocean.SwellDrift`, which
  `swell_rotations` now uses) and is skipped while the clock stands, the
  nadir frame is placed in plain floats, the wave phases are written in one
  go, and the reflection's fov and the water's light only on change. (#20)
- Planet clouds share the sky's tonemap (`displayColour` in the new
  `atmosphere/shaders/display.glsl`, which now holds `aces_tonemap` too;
  `sky_common.glsl` includes it). `CloudLook.exposure` and
  `SphericalClouds(exposure=)` default to 0.9, the sky's (was 1.15), and the
  clouds' sunlight takes the air's whole reddening (was half), so sunsets
  stay orange. From orbit, the clouds along the terminator are a paler
  orange, and twilight-lit cloud shows faintly inside it. The flat
  `CloudField` keeps its knee and its 1.15.

### Removed

- The flat-world parts: the flat cloud field (`world_builder.clouds.field`:
  `CloudField`, `CloudLayer`, `Clouds`, `lod_shells`; `shaders/cloud.vert`;
  `scripts/demo_clouds.py`) and what only it used:
  - `cloud.sample_field_particles`, `snap_to_noise_period`,
    `volume_fraction` and `CloudSpec.volume_fraction`;
  - `noise.density`, `column_peaks`, `resolve_field`, `measure_coverage` and
    `streak_direction` (the planet's are `density_on_sphere`,
    `sphere_column_peaks` and `with_threshold`);
  - `CloudSettings.resort_frames` (saved settings that name it load with a
    warning);
  - the shaders' flat mode (`uSpherical`, `earthCurvature`, `horizonFade`,
    `hazeColour`, the soft-knee tonemap) and `pack_layer_params`'
    `wrap_radius` and `wrap_fade_band`;
  - `world_builder.PLANET_RADIUS_M`, the flat parts' shared droop radius.

  The planet clouds' shell bins are now the contiguous sorts 23-28.
- The flat sea's leftovers: `OceanLook.haze_colour` and `haze_distance`
  (ignored since the sea is drawn on the terrain) and the historical
  `ocean/OCEAN_SWELL_ARTIFACT_REPORT.md`.

- `world_builder.ocean.Ocean`, its swell mesh, `ocean/seabed.py` and the
  `ocean.vert` / `ocean.frag` / `seabed.glsl` shaders; use `Sea`, which a
  `World` builds from an `OceanLook`. (#20)
- `OceanSettings.seabed_cascades` and `swell_grid_subdivs`: saved settings
  that name them load with a warning. (#20)
- `OceanLook.handover`, `Terrain.set_sea_surface` and `World`'s
  `BodyOcean`; `Body.ocean` is now the body's `Sea`. `OceanLook.haze_colour`
  and `haze_distance` are ignored (the atmosphere hazes the sea). (#20)

### Fixed
- Clouds no longer turn yellow/orange at the horizon, in the sea's
  reflection and seen at a grazing angle from orbit, even at noon (#50): none
  of them (raymarch, billboards, deck, cirrus) draws any air in front of
  itself any more, as that air removed their blue and its in-scattered light
  was too dim to restore it. Clouds therefore have no distance haze
  (docs/source/atmosphere.md#clouds-at-the-horizon). `uCloudDebug` bit 2
  (no atmosphere) is gone with it.
- Planet clouds toward the horizon, and toward the limb from above, looked
  orange even with the sun overhead. The air in front of them leaves lit
  tops a little warm, and the clouds' own knee (the hue kept at every level,
  no display gamma) turned that into orange. Seen from inside the deck, the
  far clouds' yellow and blue speckle is gone too
  (docs/source/atmosphere.md, clouds at the horizon).
- Chunks uploaded in the frame after an LOD pass waited for the camera to
  move or for the 15-frame fallback before being shown. (#20)
- `flight_bench.py`'s descent stopped only over dry land; over a calm sea it
  flew on to its time limit. (#20)
- A ring seen from the ground was drawn over the clouds (their billboards
  write no depth, the ring's haze was drawn after them), veiling and
  dimming them where it passed behind. Its haze is now split at its
  planet's clouds' tops (`FieldHaze.set_clouds_top`,
  `PlanetClouds.top_radius`, the cirrus's included): what lies beyond them
  is drawn before them, and before the cirrus's far side. (#14)
- `CloudVolume.sun_visibility` raised a `KeyError` once its cache of
  shades had grown past its size, on a call with a cell already in it and
  a new one (in flight, after a few thousand 25 m cells): the cache is now
  dropped before the lookup, not in it. (#11)

## [0.2.0] 2026-10-23

### Added

- `SplitDepthCameras.update(split, far, translucent=...)` keeps the split off
  big translucent volumes (a game's shield bubbles), which the two cameras'
  overlap band would otherwise blend twice into a ring (`split_clear_of`,
  `camera_span`). (#16)
- `world_builder.world.World`: every part a game draws around its camera
  (each body's terrain, air, planet clouds and swell ocean, the sky, the sun
  and Panda3D lights), built from the game's looks (`BodyLook`, `CloudLook`,
  `OceanLook`, `SunLook`, `SkyLook`) and updated with one
  `World.update(origin_world, far)` a frame; `scripts/demo_world.py` is the
  terrain demo built on it. (#16)
- Terrain collision for a game's own Panda3D `CollisionTraverser`
  (`Terrain.enable_collision`): a native collision solid over the drawn
  chunks answers ship, sensor and laser colliders with ordinary collision
  entries, one per collider, plus `material_at` for the ground at a hit. The
  Linux x86_64 and aarch64 (manylinux2014), Windows x64 and macOS
  (universal2) wheels ship it built; from a source checkout,
  `invoke native` builds it, and `invoke develop` does so too. (#16)
- `Terrain.loading`: whether the view still waits for ground, for a game's
  loading phase (undrawn ground is not solid either). (#16)
- Terrain on a true spherical planet: a cube-sphere with quadtree LOD,
  float64 positions re-based around the camera, and collision queries on the
  sphere. (#1)
- Several bodies (a planet and its moon) sharing one worker pool, and a
  near/far camera split (`world_builder.depth`) for views from the ground to
  orbit. (#1)
- `world_builder.atmosphere`: single scattering by air and haze, applied by
  every shader, with an analytic planet shadow, a twilight fill, redder
  sunsets on small planets (`sunset_radius`), and the light at any point
  (`Atmospheres.light_at`) for lighting anything else. (#2)
- `world_builder.sky`: a procedural star field (point stars, a Milky Way band
  and nebulae with live palettes) or a painted cube map, and the sun's disc,
  seen through the atmospheres. (#2)
- Planet clouds (`clouds.sphere.SphericalClouds`): billboard shells near the
  camera and a deck far away, one pattern from the ground to orbit, following
  a weather map (`clouds.weather`: circulation, cyclones, climate, terrain),
  their cost set by their settings (`CloudSettings`, #18). (#2)
- `Ocean.set_light`, to light the water as the sea under the camera (dark at
  night), and a setting for its reflection's resolution (now
  `OceanSettings.reflection_scale`). (#2)
- `ocean.aces_tonemap`, the NumPy twin of the shaders' tonemap. (#4)
- `clouds.noise.sun_optical_depth_on_sphere` (the clouds' sun march on the
  CPU) and `deck_light_table` (the far deck's averaged lighting). (#5)
- Scripts: `terrain_shots.py` (fixed poses to PNG, with GPU-bound frame
  times; `night_sea` checks the sea's reflection by night, [#4) and
  `flight_bench.py` (frame times in scripted fast flights). (#2)
- The terrain demo gains the moon, the atmosphere, clouds, the sky and
  Panda3D lights that follow the light at the camera (#2); and a white test
  ball ahead of the start pose, to judge the lighting on models (#5).
- Scene-graph tests on a live ShowBase (`tests/test_scene.py`). (#2)
- Documentation: [Lighting on objects](docs/source/object_lighting.md), how
  models are lit compared with the world and what would make them match.
  (#5)
- The ocean's seabed (`Ocean.set_seabed`, `ocean.seabed.SeabedMap`): sea-floor
  heights from the app, baked around the camera on a worker thread. They
  give the water a colour by depth (shared with the terrain's sea surface,
  `Terrain.set_shallow_water`), shoreline foam, and a
  swell that dies out over the shallows. The terrain demo feeds it from the
  terrain and keeps the game's 20 m swell. (#12)
- `Ocean.set_debug_mode`, with views of the wave filtering and the depth.
  `Ocean.set_swell_amplitude`, the swell's height live. (#12)
- A `beach` pose in `terrain_shots.py`: the shore nearest the reference
  point, up close. (#12)
- Quality settings for every part of a world, for a game's settings menu
  ([Quality settings](docs/source/quality.md)) (#18):
  - one frozen dataclass of knobs per part: `TerrainSettings`,
    `AtmosphereSettings`, `SkySettings`, `CloudSettings`, `OceanSettings`;
  - each with LOW / MID / HIGH / ULTRA presets (the shared `QualityLevel`);
  - each field described for a menu (label, range or choices, unit,
    live / rebuild / restart);
  - `settings=` and `set_settings()` on `Terrain`, `Atmospheres`, `Sky`,
    `SphericalClouds`, `CloudField` / `Clouds` and `Ocean`;
  - `world_builder.settings.WorldSettings` bundles them, with lenient,
    versioned `to_dict()` / `from_dict()` for a settings file;
  - discoverable without naming a knob: `WorldSettings.schema()` describes
    every one as plain data (id, label, kind, range or choices, unit, how
    it applies, default and per-level values), each object declares the
    section it takes (`SETTINGS_TYPE`), and `WorldSettings.apply(*objects)`
    / `settings_for(object)` hand them over; a renamed knob keeps reading
    its old id (`RENAMED`).

  New knobs:
  - **Terrain:** the finest detail (`min_level`: MID drops one LOD level,
    LOW three), the LOD distance, texture distance and filtering, its caches
    and upload budget, texture size, workers.
  - **Atmosphere:** the march's steps per pixel and per vertex (a uniform
    now, not a `#define`).
  - **Sky:** the share of stars drawn, the glow's size.
  - **Clouds:** each of the old level's parts on its own, their
    reflection, their tile budgets.
  - **Ocean:** its reflection's resolution and margin, and the swell mesh,
    which it remakes.

  The demo takes `--quality` and a `--<part>-quality` per part, as do
  `terrain_shots.py` and `flight_bench.py`.

### Changed

- Releases carry the Linux x86_64 and aarch64, Windows x64 and macOS wheels
  (`world_builder-<v>-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl`,
  `world_builder-<v>-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl`,
  `world_builder-<v>-py3-none-win_amd64.whl`,
  `world_builder-<v>-py3-none-macosx_11_0_universal2.whl`) and the sdist,
  no longer a `py3-none-any` wheel: a game depending on a wheel's URL
  points at the new names, one per platform with markers. Panda3D is pinned
  to 1.10.16, the version the native library is built against. (#16)
- The atmosphere's step count is a uniform: HIGH frames ~2 ms faster at sea
  level (the loop is no longer unrolled), with the same image. The
  reflection camera's mask is `world_builder.depth.REFLECTION_CAMERA_MASK`.
  The ocean sizes its reflection from the main camera's display region, not
  a game's `graphics_manager`. (#18)
- The terrain demo keeps only its flight controls, the sun (J / K / I / U)
  and each part's quality preset (F1 - F5: terrain, air, sky, clouds,
  ocean; F6 all). (#18)

- Faster frames: worker processes at lower priority, one per physical core
  but one; a cheaper LOD pass, run less often; per-frame shader inputs
  written in place; cloud shaders that skip invisible billboards and clear
  air exactly. (#2)
- The terrain demo and scripts ask for no multisampling (Panda got ×16
  whatever was asked) and turn vsync off. (#2)
- The ocean's mirror shows the sky and the clouds. (#2)
- The sun's disc and the glow around it keep the colour of the light they
  cast: orange at sunset (the disc was white whatever its light), and so does
  their reflection on the sea. A low sun is drawn with a hotter core, a
  redder rim and a glare. (#5)
- The clouds' terminator is gradual instead of a hard line from lit to dark,
  close up and from orbit: their sunlight fades out toward the planet's
  shadow, and the still-lit air above lights them through twilight. (#5)
- The ocean's waves no longer alias. They fade by their size on screen
  instead of by camera distance, and what they lose is kept: the fresnel is
  averaged and the reflection blurred over the unresolved slopes. The
  `wave_fade_near`, `wave_fade_far` and `wave_fade_k2` arguments are gone.
  (#12)
- `TerrainQuery` groups many points by chunk 2.5–3 times faster. (#12)

### Removed

- Every way to set a part's cost but its settings (#18):
  - `CloudQuality`, `QUALITY_SCALES`, `at_quality`, `VOLUME_FRACTIONS` and
    `SHELL_OCTAVES` (use `QualityLevel` and `CloudSettings.preset`);
  - `CloudField(quality=, resort_frames=)` and its read of
    `game.app.graphics_settings.config["clouds"]["quality"]`;
  - `SphericalClouds(quality=, shells=, volume_fractions=)`;
  - `Ocean(wave_iterations=, reflection_scale=, swell_grid_subdivs=)`,
    `set_wave_iterations`, `set_foam`, and its read of
    `graphics_settings.config["render"]["reflection_scale"]`;
  - `Terrain(min_level=, workers=)`, `set_min_level`, `set_textured` and
    `set_reflected`;
  - the module constants that mirrored knobs (`STORE_SIZE`,
    `NODE_CACHE_SIZE`, the upload and LOD budgets, `TILE_CACHE`,
    `REFLECTION_FOV_SCALE`, `DEFAULT_REFLECTION_SCALE`,
    `REFLECTION_CAMERA_BITS`).

### Fixed

- An ocean drawn before its first update (e.g. behind a game's loading
  screen) failed on a missing `uSeabedCount` shader input: the seabed's
  count is now set when it is built. (#16)
- `SplitDepthCameras` drew its far camera into the window even when the
  scene renders into an offscreen buffer (a game's render-scale or
  anti-aliasing pipeline, e.g. `FilterManager`): it now draws into the near
  camera's own output. (#16)
- A chunk generated on the query path (`TerrainQuery` with `generate=True`,
  the default of `sphere_contact` and the point queries) went into the
  terrain's store without its height bounds: the LOD selector saw it as
  unknown, and evicting it later raised `KeyError` in `Terrain.update`. The
  query now hands such chunks to the terrain's own store. (#16)
- `TerrainQuery` point queries (`height_at`, `altitude`, ...) failed on an
  empty array of points. (#16)
- A planet seen from beyond 10,000 km was culled whole (Panda's
  `lens-far-limit`): the far camera gets explicit cull bounds. (#1)
- `hide(HIDE_FROM_NEAR)` did nothing: each split-depth camera now has a
  camera bit of its own. (#1)
- The ocean was not hidden from its own reflection camera (the same Panda
  camera-mask rule): it now hides from the whole `REFLECTION_CAMERA_MASK`.
  (#2)
- The reflection camera follows the main camera's field of view (it was
  copied once). (#2)
- The flat cloud field's vertex shader writes `gl_ClipDistance[0]`, so the
  ocean's reflection pass no longer clips it at random. (#2)
- The planet clouds' cull bins no longer tie with the flat field's (sort 25).
  (#2)
- `flight_bench.py` sampled the ground under the previous camera position
  when placing a low flight. (#2)
- The worker-priority test failed on Windows (no `os.nice`). (#2)
- The sea's reflection by night was about twice as bright as the sky: the
  reflection, already tonemapped, was tonemapped again. It is now decoded to
  linear light first, and the colour it is cleared to is tonemapped like the
  rest. (#4)
- Clouds along the terminator were blue-grey from far away and turned orange
  when closing in: the far deck's lighting is now the average of its
  close-up lighting, by the sun's elevation and the weather's coverage. (#5)

## [0.1.0]

The port from SpaceFlight: procedural terrain with biomes, stamps and LOD,
the reflective ocean and the volumetric billboard clouds, all three curved
by a camera-relative drop.
