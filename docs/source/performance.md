# Performance notes

> **A note on the command lines below.** They are the ones used when each
> measurement was made. The hand-built terrain demo and its flags (`--genera`,
> `--showcase`, `--ring`, `--start`, `--planet`, `--cirrus`, the test balls and
> their poses) have since been replaced by world files (`scripts/demo_world.py`,
> [World files](world_file.md)), so some of these commands no longer run as
> written; the measurements and what they showed stand.

Known computational costs and open concerns for `world_builder.terrain` and,
in §13, the atmosphere, sky and clouds drawn with it, with the measurements
behind them. Frame rate in the demo is currently high (GTX 1070, i7-6700K: 4
cores / 8 threads), so nothing here is urgent. This page records where the
time goes, what was tried, and what to look at first if it becomes a problem.

Measured with `python -m world_builder.terrain.bench`, headless demo runs,
`python scripts/flight_bench.py` (frame times in scripted fast flights,
`--profile` for the main thread, `--offscreen` to avoid the display's refresh
cap or throttling) and `python scripts/terrain_shots.py` (settled frame times
at fixed poses, §13).
CPU timings on this machine are noisy (frequency scaling): treat them as
±30 %. Since the move to the cube-sphere (600 km planet by default), the
figures in §3–5 and §10 are re-measured; §1, §2 and §6–9 still hold as written.

**The billboard cloud renderer was removed on 2026-11-15**: the low clouds
are always raymarched now ([clouds](clouds.md#the-raymarch)). The sections
that measure the billboards are kept as history and no longer describe the
code: §13's cloud rows, "Cheaper clouds, and the weather", §15's cloud tiles,
§19's "The clouds' re-sort in C", "The clouds' tiles built in C" and
"Half-resolution clouds", and §21-22 (the genera by billboards); §20 and
§23 compare the raymarch against them. Knobs they name (`count_scale`,
overlaps, `shells`, `interior_growth`, `half_resolution`, tile uploads,
re-sorts and cache) no longer exist (`shells` is now `octave_bands`).

## Summary

| # | Concern | Where | Impact today | Status |
|---|---|---|---|---|
| 1 | Worker pool throughput vs the render loop | `workers.py` | Too many workers slowed the frame | Default: physical cores − 1, lower priority |
| 2 | glibc returns numpy temporaries to the OS | worker processes | Workers ~40 ms/chunk instead of ~24 | Applied (§14) |
| 3 | numpy per-octave cost | `noise.py`, `planet.py` | was ~25 ms per chunk | Native noise: ~8 ms (§14) |
| 4 | LOD pass in Python | `quadtree.py` | ~1 ms per pass, not every frame | Optimised |
| 5 | Chunk and triangle counts | `quadtree.py` (K=2) | ~600 draws, ~5 M triangles, twice with the reflection | Fine on desktop GPUs |
| 6 | Memory held by the caches | `terrain.py` | ~410 MB RAM, ~190 MB GPU per planet you are near | Fine on desktop |
| 7 | Synchronous generation in queries | `query.py` | 25 ms stall per missing chunk | **Must handle before game integration** |
| 8 | Fragment shader texture samples | `terrain.frag` | Up to ~20 samples per pixel | Fine so far |
| 9 | Initial fill and spec changes | `terrain.py`, `planet.py` | Several seconds of blur; 0.3 s main-thread hitch | Accepted |
| 10 | Descent from orbit | `workers.py`, `depth.py` | Demand above the pool's ceiling when boosting; split-depth draws twice | Accepted (coarse, never holes) |
| 12 | Frame time in fast flight | demo main thread | was ~30 fps flying low, boosted | Fixed: 89 fps offscreen (§12) |
| 14 | New chunks visibly late (#20) | generation, LOD pass, start-up | ground sharp ~3.8 s after a jump | ~1.0 s (§14) |

## 1. Worker pool throughput

**Current default** (`workers.default_workers`): one worker per *physical*
core but one (Linux topology; two logical CPUs left free elsewhere), never
fewer than one. Workers run at `nice +10`, so generation yields the CPU to the
render loop. Measured in fast low flight (4 cores / 8 threads, chunks/s
across the whole flight, all workers niced):

| Workers | fps (50 Hz display) | Demo update, median | Chunks/s | Backlog (wanted) |
|---|---|---|---|---|
| 6 (old default, cores − 2) | 35 | 15.6 ms | 136 | 137 |
| 4 | 43 | 11.7 ms | 121 | 138 |
| 3 (new default) | 47 | 9.5 ms | 111 | 141 |
| 2 | 49 | 8.6 ms | 84 | 153 |

Workers on the renderer's hyper-threaded sibling cost frame time and added
little: the backlog hardly moves between 6 and 3. The older measurements
below were taken before the cube-sphere and before niceness.

Each chunk is generated in a spawned worker process (`ChunkExecutor`,
`cores - 2` = 6 workers here). Throughput does not scale with worker count:

| Workers | Chunks/s | Worker time per chunk |
|---|---|---|
| 1 | 25 | 40 ms |
| 2 | 38 | 41 ms |
| 4 | 49 | 45 ms |
| 6 | 42 | 65 ms |

With the malloc fix of §2 applied to the workers:

| Workers | Chunks/s | Worker time per chunk |
|---|---|---|
| 1 | 40 | 24 ms |
| 2 | 54 | 26 ms |
| 4 | 54 | 30 ms |
| 6 | 48 | 42 ms |

A bare `ProcessPoolExecutor` with dummy 25 ms CPU tasks returning 200 KB
scales linearly on the same machine (39 → 156/s for 1 → 4 workers), so the
pool itself is not the limit. Two effects seem to combine:

- **Workers slow each other down** (24 → 42 ms with 6 workers): only 4
  physical cores, hyper-threads sharing them, plus memory bandwidth.
- **Something outside the worker compute caps throughput** around 54/s even
  when per-chunk time is flat (2 → 4 workers). Not yet identified.

Suspects to measure, in order:

1. Parent-side result handling: each result is a ~200 KB pickled `ChunkData`
   (161 KB of vertex bytes, plus elevation and weights), unpickled in the
   executor's management thread, which competes for the GIL with the main
   thread.
2. Per-task pickling of the `PlanetSpec` (small today, but it carries the
   stamp and paint lists).
3. Cold per-worker caches: `octave_frame`, `planet_for`, stamp mip pyramids,
   paint channels.

Ideas once measured: return only elevation and weights and pack vertices on
the main thread, or pass results through shared memory; default the worker
count to the physical core count; batch several chunks per task.

What it costs today: fine at normal speed; when boosting near the ground,
finer levels arrive late (the coarse parent stays visible, no holes). Demand
is roughly `8 K v / leaf size` chunks/s: about 50/s at 400 m/s near the
ground.

## 2. glibc malloc and numpy temporaries

Most temporaries in the noise code are (N, 3) float64 arrays of about 128 KB,
right at glibc's default mmap threshold, so each one is mapped and unmapped
from the OS: page faults on every numpy operation. Raising the threshold for
the workers takes a chunk from ~40 ms to ~24 ms:

```
MALLOC_MMAP_THRESHOLD_=4194304 MALLOC_TRIM_THRESHOLD_=67108864
```

**Applied** (§14): `ChunkExecutor` sets them in `os.environ` before the pool
spawns its workers (`workers.WORKER_MALLOC_ENV`, unless already set; Linux
only). With the native noise there are far fewer temporaries, so it matters
less: 342 against 358 chunks/s (with numpy: 74 against 152).

Single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`) was also tried: marginal
(62 → 68 chunks/s in that run).

## 3. Noise cost per chunk

`simplex3` costs about 0.7–1.6 ms per octave for one chunk's 5,329 samples
(65² vertices plus a 4-sample border at leaf level). It is bound by numpy's
per-operation overhead (~150 operations per call), not by arithmetic.

Per leaf chunk:

- About 24 octaves are evaluated per vertex (ridged mountains 9, hills 5,
  detail 7, climate jitter 3).
- The low band (warp, continents, mountain mask, base climate: ~23 octaves)
  is evaluated on a lattice of each cube face (230 m at 600 km; it scales
  with the planetary features) and Catmull-Rom interpolated, which costs
  under 5 cm of elevation error. This roughly halved the chunk time.
- Normals and slopes are now 3D cross products of neighbouring positions;
  no measurable change.
- Total: ~25 ms single-threaded, ~20–28 ms at every level (bench, 600 km):

| Level | 0 | 2 | 4 | 6 | 8 | 10 | 13 |
|---|---|---|---|---|---|---|---|
| ms | 26 | 23 | 22 | 28 | 28 | 26 | 25 |

Already done: a 64-bit hash instead of a permutation table (no visible
repeats), `take()` instead of fancy indexing for the gradient lookup (4×
faster gather), band limiting (octaves shorter than 4× the vertex spacing are
skipped).

Further options, from cheapest:

- Cache low-band lattice nodes across chunks in each worker: ~4 ms per leaf
  goes to evaluating only 16–25 lattice nodes, all overhead.
- Fewer detail octaves at leaf level, or a tiling 2D detail texture for
  wavelengths under ~64 m.
- Local float32 coordinates per chunk (only safe after removing the large
  lattice offsets).
- numba: would remove most of the overhead, but adds a dependency (declined
  so far).

**Done since** (§14): the octave sums are a small C library (`native/noise.c`),
so a chunk is ~8 ms; what is left is ~5 ms of noise and ~3 ms of numpy
(biomes, normals, interpolation, packing).

## 4. LOD selection in Python

`LodSelector.select` walks the six face quadtrees in pure Python (bench,
600 km planet, warm caches):

| Camera altitude | Chunks drawn | LOD pass |
|---|---|---|
| 2 m | ~590 | 3.0 ms |
| 1 km | ~625 | 3.2 ms |
| 20 km | ~290 | 1.5 ms |
| 1,200 km | 13 | 0.1 ms |

Those were the first cube-sphere figures, the flat chart's cost (2.9 ms for
562 chunks). After optimising the hot loop, the same bench gives **1.1 ms at
2 m, 1.1 ms at 1 km, 0.5 ms at 20 km**:

- Per node, the box extents for its height bounds and its horizon terms are
  cached (`LodSelector._prepare`). A visit is then 3 dot products, 3 clamps
  written as comparisons (no `min`/`max` calls) and one square root.
- Distance and culling are one call (`_measure`).
- The terrain keeps one `(h_min, h_max)` tuple per stored chunk
  (`Terrain._bounds`), so the cache recognises unchanged bounds by identity.
- The wanted and prefetch lists are sorted by the distances measured in the
  traversal. Re-measuring them with unknown bounds for the sort overwrote
  cache entries the next pass needed: about 30 % misses while flying.

Each node's tangent-frame box itself is built once per key, in pure Python
(~15 µs; numpy took 230 µs on so few points). A pass over new ground pays
that for its new keys.

When it runs: after the camera moves a quarter of a leaf (29 m) or a 250th
of its altitude, which is inside the 15 % hysteresis band, so no split waits
visibly; after uploads at most every 3rd frame; and at least every 15
frames. It used to run every frame in fast flight (every upload triggered
one).

Further options if needed: reuse the previous selection and only revisit
nodes near split thresholds; vectorise the tests per level.

## 5. Chunk, vertex and draw counts

With `split_factor` K = 2, a ring of ~66 chunks is drawn per level (the
annulus between 2 and 4 chunk sizes), not the ~10 first estimated:

| Camera (600 km planet) | Chunks drawn | Finest level |
|---|---|---|
| 10 m altitude | ~590–630 | 0 |
| 1 km | ~625 | 0 |
| 20 km | ~270–320 (to the horizon) | 5–6 |
| 200 km | ~120 | 9 |
| 3 radii (orbit) | ~14 | 12 |

Near a cube-face seam both faces contribute partial rings, about 25 % more
chunks than in the middle of a face. The planet's horizon is close (35 km
from 1 km up at 600 km), so the haze-limit cap is gone: chunks are culled at
the true horizon.

Each chunk is 4,481 vertices (36 bytes each) and ~9,000 triangles (grid +
two-sided skirts): ~2.5 M vertices and ~5 M triangles near the ground, in
~600 draw calls. The ocean's reflection pass now draws the terrain too (`reflected`
toggles it), which doubles all of that.

Levers, all in `TerrainSettings` ([Quality settings](quality.md)):

- `min_level` (HIGH drops one, MID three, LOW four): each dropped level removes ~40–60
  chunks.
- `split_factor` K = 1.5 instead of 2 (LOW's): ~40 chunks per level instead
  of ~66, with coarser triangles on screen (~16 px instead of ~12 px at the
  near edge of each ring).
- `reflected` off (LOW's).
- `max_distance` (a 3D cap; off by default, since from orbit it would cull
  the whole planet).

## 6. Memory

| Cache | Size | Per entry | Total |
|---|---|---|---|
| `store_size` (chunk data, RAM) | 2,000 | ~205 KB | ~410 MB |
| `node_cache_size` (uploaded geometry, GPU) | 1,200 | ~161 KB | ~190 MB |

(`TerrainSettings`, at HIGH; LOW keeps 1,200 / 800.)

Both caches are protected from evicting chunks the current selection depends
on (drawn chunks, the roots, every child of a split node) and chunks waiting
for upload, which is what fixed the terrain disappearing and reappearing.

With several bodies, the caps are maxima: below them a terrain keeps 3× what
its selection needs, at least 256 tiles. Only the body you are near holds
the full ~600 MB. A moon seen from the planet holds a few dozen tiles, and a
planet you leave releases its ground within a frame or two. That costs
regeneration if you come back, which is the same as arriving fresh. The
check adds about 0.5 ms to an LOD pass (4.2 ms in total at the demo start,
against 3.6 ms for the selector alone).

Options: drop `vertex_bytes` from stored chunks once uploaded (re-upload
would then need regeneration), half-precision normals, smaller caches.

## 7. Synchronous generation in queries — before game integration

`TerrainQuery` generates a missing chunk on the calling thread when
`generate=True`: ~25 ms per chunk, plus ~3 ms for a direct planet evaluation
when it falls back with no chunk at all. `sphere_contact` defaults to
`generate=True` (the demo's probe uses it).

For the game this must not happen per frame: bots' sensors far from the
camera would query chunks the renderer never generated. Options: query with
`generate=False` (uses the finest stored ancestor, so distant bots collide
with coarser ground), request missing chunks from the worker pool and answer
coarse until they arrive, or keep a separate low-resolution physics cache
around each bot.

Smaller point: each query call does an `np.unique` over chunk keys (~100 µs).
Batch queries per frame when many bots query at once.

## 8. Fragment shader

Per pixel, for each biome with weight ≥ 0.02 (usually 2–3, up to 6):
albedo+height at two scales and the normal/roughness/AO map, plus two side
projections for steep rock. Worst case is around 20 texture fetches, in
loops with branches (explicit gradients via `textureGrad`). Beyond ~4 km the
shader blends to each biome's mean colour and stops sampling.

Not measured on the GPU. Watch it on weaker GPUs or at high resolution;
the easy levers are fewer macro samples, no triplanar, and a shorter
texture distance (`TerrainSettings.detail_far`).

## 9. Initial fill and planet changes

- Startup or a preset/seed switch regenerates everything, coarse first: about
  630 chunks, ~6.5 s with 6 workers (offscreen run), during which the terrain
  sharpens progressively.
- Spawned workers re-import the demo script (and its Panda imports) on
  start: about a second before the first chunks arrive.
- `PlanetSpec.resolved()` computes the sea bias on the main thread (40,000
  directions, ~0.3 s) on each spec change: a visible hitch on N and F1–F4.
  Could move to a worker, or be cached per seed and preset.
- Uploads are cheap (0.2–0.4 ms per chunk, budget 6 per frame or 4 ms).

## 10. Descent from orbit

Speed in the demo grows with height above ground (`SPEED × h / 300 m`), so a
descent is exponential. With `SPEED` at 150 m/s, as measured below, that was
about 2 s per factor of e, 0.4 s boosted; it is 300 m/s now, which halves
both. Chunk demand is roughly constant per factor of altitude, about one ring
of ~66 chunks per halving of the altitude: at 150 m/s, ~16 chunks/s
unboosted, ~80/s boosted (twice that now), against the pool's ~50–67/s (§1).
Boosting all the way down therefore shows coarser ground for a moment near
the bottom (the coarse parent stays visible, never holes). The fixes are
those of §1 and §2, plus generating in-view chunks first.

Scripted descents from 3 radii to 300 m above the demo's coast (6 workers,
1280×720):

| Descent | Duration | Frame median / p95 | LOD pass median / p95 | Finest level on arrival | Fully refined |
|---|---|---|---|---|---|
| Unboosted | 18.5 s | 20 / 46 ms | 4.1 / 15 ms | 1 | on arrival |
| Boosted (5×) | 4.5 s | 20 / 45 ms | 2.7 / 6 ms | 7 | 8 s later |

The LOD pass ran every frame during these descents (every upload triggered
one), and each pass visits more nodes while many children are still missing:
hence its p95. It has since been throttled to every 3rd frame while only
uploads changed (§4). One frame of ~600 ms appears if the swell ocean has
never been drawn before the 15 km handover (its shaders compile then); the
demo starts on the ground, where they compile at startup.

Depth partitioning (`world_builder.depth`) culls and draws the scene twice
(far camera, then near camera). Panda's cull is C++; only chunks straddling
the split are drawn by both, which is a handful near the ground and none
from high up, where the split is far below the camera.

## 11. Several bodies

All bodies share one worker pool (`ChunkExecutor` channels), so a second
body adds no processes. Each runs its own LOD pass every frame: a moon
10,000 km away is 6–15 chunks and ~0.1–0.5 ms. Only bodies you are near
cost real time.

A bug worth remembering: a generator expression created inside a list
comprehension (`[(ch, (k for k in ch.wanted if k not in ch.pending)) for ch
in ...]`) looks `ch.pending` up late, as the *last* channel's. With two
channels, the planet's already-queued keys were submitted again on every
fill: the pool's queue grew without end and the planet stopped refining.
`workers._unsent` binds it properly, and
`test_channels_share_the_pool_without_duplicates` guards it.

Another: Panda's culling frustum (`Lens.make_bounds`) ends at
`1 / lens-far-limit`, 10,000 km by default, whatever the lens's far distance.
A planet seen from just beyond its moon (10,000 km away), or the moon from
beyond the planet, was culled whole while the depth range covered it; its
cloud deck and the sky's atmosphere, never culled, stayed on screen.
`SplitDepthCameras` now gives the far camera cull bounds to its true far
plane (`depth.frustum_bounds`); `test_frustum_bounds_reach_past_ten_thousand_km`
guards it.

## 12. Frame time in fast flight

`scripts/flight_bench.py`, fast flight 300 m over the demo coast, boosted
(~750 m/s as first written; ~1,500 m/s with today's 300 m/s base speed),
terrain refining all the way (~115 chunks/s generated, ~140 wanted):

| Step | fps | Demo update, median / p95 |
|---|---|---|
| Before (window, 50 Hz display) | 30 | 17.2 / 31.9 ms |
| Workers niced, physical cores − 1, LOD hot loop (window) | 48 (capped) | 7.8 / 13.5 ms |
| + per-frame uniforms written in place, throttled passes and HUD, cheap ground query (offscreen) | 89 | 4.7 / 8.4 ms |

Cruising at 3 km (~7.5 km/s as first written; ~15 km/s now) and descending
from orbit run at 400–800 fps offscreen.

What changed besides §1 and §4:

- **Per-frame shader inputs** (camera, planet centre, sun; since then the
  atmospheres' too) are `PTA` arrays bound once and written in place.
  Setting new values on the terrain root made a new render state per input
  per frame, for Panda to compose and garbage-collect.
- **The HUD** refreshes 5 times a second; its text geometry was rebuilt
  every frame (~1 ms).
- **The ground query under the camera** skips `np.unique` for a single point,
  and the triangle test converts only the 4 vertices it needs to float64
  (it converted all 4,225).

Measured and left alone:

- **Unpickling results:** 0.02 ms per chunk. The profile's time in the
  pool's result thread is blocking reads, not work.
- **Panda's state garbage collection rate:** lowering it gained ~3 %,
  within noise.

What remains per frame flying low: ~4.7 ms of Python (LOD passes ~1 ms,
uploads ~0.7 ms, the ocean and the rest) and ~6 ms of rendering, two cameras
plus the ocean's reflection pass.

## 13. Atmosphere, sky and clouds

Settled views, offscreen at 1280×720 (MSAA 4×), the demo's start area:

| View | Clouds on | Clouds off | Billboards |
|---|---|---|---|
| Start (1.3 km, deck overhead) | 166 fps | 226 fps | 185 k |
| Inside the deck (2.7 km) | 187 fps | 255 fps | 152 k |
| 20 km up | 415 fps | 601 fps | 62 k |
| Orbit (deck only) | 1079 fps | 1181 fps | 0 |

- **The atmosphere** costs 8 samples per pixel of terrain, sky and deck: a
  fraction of a millisecond on a GTX 1070.
- **Billboards evaluate it per vertex.** Per fragment, under the deck's
  overdraw, it took a flight skimming the slab to 4 fps; per vertex the same
  flight is GPU-cheap. Their own shading (4-octave density plus a 4-step sun
  march per fragment) is unchanged.
- **Cloud tiles** take ~20 ms each in the workers, alongside terrain chunks;
  the pool gives each free slot to the channel with the fewest in flight. The
  initial fill (88 cloud tiles and ~610 chunks) takes ~12–16 s with 3 workers,
  against ~6.5 s for terrain alone; clouds arrive within the first 4 s.
- Fast flight (§12) with clouds: 67 fps flying low (89 without), offscreen.

### Multisampling: the window was at ×16

The demo asked for 4 samples and got 16. Panda scores framebuffer configs
higher the more samples they have, and GLX offers every config with at least
the count asked for, so a GTX 1070 window gets 16 whatever count is
requested (2, 4 or 8: always 16). At 1600×900 that put the start view at
40 ms (25 fps) in the window, against 20 ms (the display's 50 Hz cap) with
an exact ×4 drawn into an offscreen buffer. Blending hundreds of thousands
of translucent billboards into 16 samples per pixel was most of the clouds'
cost.

The demo and the scripts now ask for **no multisampling** (`window_config`
in `scripts/tools.py`). An exact count would need the scene drawn into an
offscreen buffer (an FBO gets exactly what it asks for) and shown on a
full-screen quad; that was tried and works, and was left out for now.

### Measuring the GPU

An offscreen frame is not held back by the GPU: the same poses timed
identically at 1600×900 and 3200×1800. `terrain_shots.py` now waits for the
GPU after every timed frame (a one-pixel read back), so a frame is CPU plus
GPU in series, and the difference between two runs is the difference in
work. Its options: `--size`, `--offscreen`, `--quality
low|mid|high|ultra` (the whole world's preset), a `--<part>-quality` per
part over it (`--clouds-quality`, `--ocean-quality`, ...), `--no-clouds`, `--cloud-debug BITS` (cloud_field.glsl's `uCloudDebug`: 1 no
sun march, 4 two octaves only, 8 flat colour), `--frames
N`. `flight_bench.py` takes the same.

### Cheaper clouds, and the weather

Settled frames, offscreen at 1600×900, no MSAA, waiting for the GPU (median
of 150; clouds off: ground 10.2 ms, in the deck 7.2 ms, 20 km up 5.3 ms).
The **cloud cost** is the frame time minus that.

| Version | Start (1.3 km) | Inside the deck (2.7 km) | 20 km up |
|---|---|---|---|
| Before, its own weather (185k / 152k / 62k billboards) | 5.1 ms | 5.9 ms | 2.0 ms |
| Before, uniform coverage 0.3 (82k / 80k / 31k) | 3.3 ms | 4.5 ms | 2.2 ms |
| New shaders, old overlap 2.5, uniform 0.3 (81k / 79k / 31k) | 3.2 ms | 4.0 ms | 1.5 ms |
| New, first-pass HIGH (overlap 2.0 / 1.5, octaves 4-3-3-2), uniform 0.3 (57k / 55k / 18k) | 2.1 ms | 2.8 ms | 1.2 ms |
| New, first-pass HIGH, the new weather (53k / 60k / 17k) | 1.7 ms | 3.1 ms | 1.2 ms |
| New, first-pass MID (23k / 26k / 7k) | 1.2 ms | 2.0 ms | 1.1 ms |

At equal coverage, the shader work (an exact early-out after one or two
octaves, fewer octaves in the far shells, 4 air samples per billboard vertex
instead of 8) saves 3–30 %, most where the far shells dominate; less overlap
saves as much again. The old weather happened to put twice the uniform
coverage over the start area, hence its 185k billboards.

What did not work: **the sun march per vertex** for the far shells. Marched
at a billboard's centre, every far billboard was lit flat (a white or blue
disc); at its corners, the corners sit in clear air and nothing was shaded.
The per-fragment march on every shell costs 0.2–0.9 ms in these views, so it
stays.

**HIGH restored.** Those HIGH settings (overlap 2.0 / 1.5, three octaves
from shell 1) looked lumpier and blander than before, so HIGH is back to
the old overlap (2.5) and keeps all four octaves to shell 2; the cheaper
settings are MID's. Measured on a busier machine (clouds off took 0.4–1.5 ms
longer than above): HIGH ~3.9 ms at the start, ~6.5 ms in the deck, ~1 ms at
20 km, about what it cost before.

The debug switches confirm where the rest goes: with no MSAA, no single cost
dominates. Overdraw is what is left, and the clouds' quality presets (F4 in the demo) trade it.

Fast flight (§12) is unchanged: 61 fps flying low offscreen (59 before),
CPU-bound. The weather map costs ~2 s of main-thread time when the clouds
are built (startup, a planet change), then is cached; each worker builds its
own copy once.

Savings found but not yet made are listed in the
[performance backlog](performance_backlog.md).

## 14. Chunks sooner, faster loading (#20)

New chunks showed up visibly late at good frame rates. Three causes, measured
on the same machine (3 workers, offscreen 1600×900, demo level):

- **Generation:** 85 % of a chunk's ~24 ms was numpy simplex noise (90k-160k
  evaluations a chunk, numpy's per-operation overhead). The octave sums are
  now a C library (`native/noise.c`, see [the native libraries](native_build.md)):
  the same noise (bit-identical per octave, sums within ~1e-12), ~8 ms a
  chunk. Pool throughput, all workers warm: 74 chunks/s before, 152 with the
  malloc fix (§2), 358 with the native noise too.
- **Showing what arrived:** a pass ran 3 frames after an upload only if
  another upload landed in that very frame; otherwise the chunk waited for the
  camera to move or the 15-frame fallback (up to 250 ms). Uploads now count
  until a pass shows them.
- **Order:** wanted chunks were sorted coarse first over the whole view, so
  horizon chunks went before the ground under the camera. Now ground nothing
  covers comes first (coarse first), then the chunks largest on screen
  (distance over size), those behind the view (`camera_forward`) as if 3x
  farther. Sorting costs ~0.1 ms a pass.

CPU-only refinement bench (the real pool, 60 Hz frames, no rendering):

| | Before | After |
|---|---|---|
| Initial fill | 11.1 s | 5.6 s |
| Jump to unseen ground: ground under the camera sharp | 3.8 s | 1.0 s |
| Same, everything loaded | 4.5 s | 2.4 s |
| Flight at 1,500 m/s, 300 m up: mean level under the camera | 0.77 | 0.00 |

With numpy noise and the rest of the changes: 2.1 s to sharp, 4.9 s loaded.

Start-up of the demo (clouds on), `TerrainDemo` built offscreen:

| | Before | After |
|---|---|---|
| First frame | 6.9 s | 3.8 s |
| Ground and clouds loaded | 22.5 s | 12.0 s |

What changed there: the workers start with the pool (their imports overlap
the caller's set-up; they used to spawn at the first request), the Milky Way
glow is built once at the size the sky uses (2.6 s at 256, before the noise
made it 0.4 s), the sea level evaluates only the continental field (and the
noise), empty paint channels are not blurred, placeholder textures are made
only for missing maps, and `scipy.interpolate` (0.11 s a process) is
replaced by a numpy PCHIP. The weather map still takes 0.6 s in each worker
(1.3 s before), once.

Frames (`flight_bench.py --offscreen`, `terrain_shots.py`, waiting for the
GPU each frame):

| | Before | After |
|---|---|---|
| Low flight, boosted: fps / frame p95 | 50 / 30 ms | 62 / 23 ms |
| Low flight: chunks generated per second | 102 | 191 |
| Start pose (ground) | 14.0 ms | 11.8 ms |
| Coast (2 km up) | 13.8 ms | 12.3 ms |
| Inside the clouds | 12.5 ms | 11.4 ms |
| Sunset (600 m up) | 15.1 ms | 12.1 ms |
| 20 km up | 7.5 ms | 6.5 ms |
| Beach | 17.3 ms | 14.9 ms |
| Orbit | 2.8 ms | 2.3 ms |

From the backlog's free savings, all four made: the sky after the terrain
(its own bin, depth-tested), the reflection camera at 1.1x the main
field of view (no clamped texels measured with `uDebugMode == 5`; 1.0 clamps
2 % of the beach's water), the sun's depth for Rayleigh and Mie in one call,
and fewer atmosphere samples on short sight lines (full count from 2 Mie
scale heights of climb or 32 of length; at least 2): within one 8-bit level
of the 8-sample image, 125 → 145 fps at the coast without clouds. On the CPU,
the ocean's per-frame inputs are bound arrays, the clouds' pixel angle and
sky light are set only when they change, their re-sort scores tiles without
numpy, and the store is trimmed once a frame instead of once per chunk
(~1 ms a frame in fast flight).

Tried and left out:

- **Look-ahead** (generating a level or two below the chunks being waited
  for): no measurable gain at 60 or 30 Hz once a chunk takes 8 ms; a level
  now waits on the pass and upload cadence, not on generation.
- **A deeper queue** (4 tasks a worker instead of 2) and **a pass every
  frame while uploading**: within noise either way.
- **`-march=native`** for the noise: ~15 % more, not worth per-CPU builds.

## 15. Clouds and loading, second round

The clouds were then most of what was left of the loading time: with them the
demo's first frame came 1.4 s later and its ground 3.6 s later.

- **Cloud noise in C.** `wb_volume_fbm` (`native/noise.c`) samples the 64³
  volume as `sample_volume` does (float32 corner differences, float64 blends,
  the GPU's half-texel offset), bit for bit, 7x faster. Tiles, the column
  peaks, the deck light and the sun march all use it.
- **Tile batches sized to the tile.** A tile needs about its slab volume over
  a billboard's candidates whatever the accept rate, so it draws that many
  (at least 2,048) instead of 20,000. Tiles per shell: 20 / 17 / 18 / 15 ms
  before, 7.7 / 4.1 / 2.4 / 1.4 ms after. Their billboards differ (other
  random draws), their statistics do not.
- **The weather map made once.** It is made in the pool while the caller goes
  on, then shared with the workers (`workers.SharedArray`, shared memory)
  instead of rebuilt by each one (0.7 s each). Its absence had stalled the
  start of the fill: 27 chunks in the first 2.5 s, now ~110.
- **The deck light in the pool too**; the clouds finish their set-up in
  `update()` once both are in (`CloudVolume._finish`).
- **The glow in the pool** (`Starfield.prefetch_glow`) while the terrains are
  built; the placeholder textures' noise on half spectra with cached filters
  (817 → 596 ms, the same bytes); the atlas's mean alpha with numpy.

Demo start-up (clouds on): first frame 3.7 s → 2.1 s, everything loaded
12.0 s → 9.2 s. Without clouds: 1.7 s and 8.2 s. What remains of the fill is
generation in a busy machine: ~900 chunks at ~150 a second with 3 workers
beside the renderer (chunks take ~13 ms there against 8 idle).

## 16. The sea on the terrain's chunks

The sea moved from its own mesh under the camera onto the terrain's chunks
(see [Sea](ocean.md)). Measured against the clouds round (§15) with
`terrain_shots.py --offscreen`, the two trees run in turn, twice each, every
frame waiting for the GPU. A first version was 1-4 ms slower wherever the
sea showed. Swapping pieces out one at a time (a scratch script hiding the
reflection, the near look, the wet chunks) found three causes:

- **The swell evaluated per pixel.** The near look recomputed the 3D swell
  field and its gradient for every water pixel: 32 lattice hashes of five
  32-bit integer multiplies each, 0.8-1.6 ms on a GTX 1070. The vertices
  already compute the field to raise the water; they now pass it and its
  gradient on (`vSwell`). The shading then follows the drawn water, and the
  images match.
- **All-water chunks in the reflection.** Panda culls a node wholly behind
  the mirror's clip plane. Seabed bounds were below it; the water's are not,
  so the mirror pass drew every all-water chunk only to clip each vertex
  (about +1 ms). Those chunks are now hidden from the reflection camera.
- **Draw order.** Panda's opaque bin sorts by state, which chunks share, so
  they drew in no useful order and hidden water was shaded. The terrain now
  draws front to back in its own bin (`TERRAIN_BIN`): 1.0-1.6 ms less at the
  sea poses, and some on land too.

| Pose | Before (§15) | After |
|---|---|---|
| Start pose (ground) | 11.3 ms | 10.7 ms |
| Beach (40 m) | 13.5 ms | 14.7 ms |
| Coast (2 km) | 12.7 ms | 12.7 ms |
| Sunset (600 m) | 12.0 ms | 12.6 ms |
| Night sea (3 m) | 11.8 ms | 12.5 ms |
| 13 km | 8.8 ms | 9.3 ms |
| 17 km | 5.8 ms | 8.3 ms |
| 20 km | 6.1 ms | 6.2 ms |
| Orbit | 2.2 ms | 2.4 ms |

What remains:

- **The near look costs a little more low over the sea** (0.5-1.2 ms). Part
  of it is the near look's shader variant, larger for the land in coastal
  chunks too (0.2-0.7 ms, measured with its share at 0); the rest was not
  broken down.
- **Between 12 and 18 km the near look fades out** instead of switching at
  15 km, so the reflection pass and the near look run up to 18 km (2.5 ms at
  17 km, where the old ocean was hidden). `OceanLook.near_look_fade_altitudes_m` sets the
  band; a lower one moves that cost down.

Flights: the low flight 15.3 → 14.5 ms median (`flight_bench.py`), and the
descent through the band has no spike (worst frame 21-24 ms, 38-43 before,
the old handover's). The descent used to stop only above dry land: it
tested `demo._ground` for truth, and the old query clamped the sea to
exactly 0. Start-up is unchanged (first frame 1.7 s, everything loaded
8.7-9.0 s).

Gone with the separate ocean: its 324k-vertex mesh, drawn by both cameras;
the seabed bakes (15-36 ms each, half of it holding the GIL); the 600 ms
shader compile the first time the old ocean showed.

## 17. The LOD pass in C

In fast low flight the LOD pass ran nearly every frame on the main thread:
~470 nodes visited and ~870 measured per pass, in Python floats, 2.4 ms at
the start pose. `lod.c` runs the same pass, operation for operation
(`tests/test_native_lod.py` requires identical selections along flights).
It keeps its own copy of the chunks' bounds and readiness, which `Terrain`
updates where they change, so a pass calls nothing back.

- The traversal: 1.03 ms in Python, 0.023 ms in C, for a pass over 450
  drawn chunks. Turning the results into Python keys costs more than the
  pass (0.15 ms, with `zip` over the columns).
- Around it, `Terrain._select` marked every kept chunk (~1,500) as recently
  used in two LRU dicts on every pass. Kept chunks are never evicted, so
  only the ones let go are marked now, when they are let go: the same order
  for the chunks that can be evicted.

The pass at the static poses: 2.4 ms → 0.5 ms. Low flight
(`flight_bench.py --flight low`, two runs each, the same tree with the
Python selector patched in): frame median 14.5 → 13.0 ms, the demo's update
8.4 → 6.4 ms, refinement lag 345 → 270 ms (median). The machine had just
been rebooted and its GPU held a low power state (P5), which slows the GPU
side of every frame; these numbers are CPU-side and compared within the
same session.

## 18. A chunk's geometry in C

A chunk took ~8 ms in a worker: 4.3 ms of native noise and ~3.5 ms of numpy
in ~100 small steps. Only the steps that shape the grid went native
(`chunk.c`); the planet's rules (curves and masks around the noise, biome
weights, stamps, paints) stay in Python, so they are written once. Timed per
step, per chunk:

| Step | numpy | Native |
|---|---|---|
| Face directions (and the meshgrid) | 0.41 ms | one tangent per row and column |
| Normals, and the slope at the biome scale | 0.57 ms | one pass |
| Vertex packing, the sea box, the bytes | 0.60 ms | one pass |

Each follows its numpy expression's order of operations: on this machine the
chunks come out identical, a coastal one included (its sea-lifted box and
skirts). A chunk: 8.0 → 6.7 ms median (70 chunks, levels 0-6). In low flight
(after §17): 253 chunks a second instead of ~225, the backlog 94 instead of
~130, the refinement lag 214 ms instead of ~270 (median), 980 ms instead of
1,400-1,800 (p95).

## 19. The slowest frames

The mean was down to what the GPU and the main thread's steady work cost;
this round targets the slowest 5 % of frames. A feature is kept only if the
p95 drops and the mean frame and update do not rise.

`flight_bench.py --trace` times the main thread's parts in every frame and
prints what the frames at or over the p95 spend beyond the median ones;
`--no-hud` skips the demo's HUD (~5 ms every 0.2 s, out of scope). Low
flight before this round, without the HUD: mean 13.5 ms, median 13.2, p95
18-19, max 36-47.

| Part | In slow frames | In median frames | Share of slow frames |
|---|---|---|---|
| `Terrain._rebase` | 3.8 ms | 0.1 ms | 50 % |
| Panda's `renderFrame` | 6.8 ms | 5.5 ms | all |
| The clouds' tile uploads | 1.0 ms | 0.1 ms | 30 % |
| The clouds' re-sort | 2.1 ms | 1.5 ms | all |
| Panda's state GC | 1.7 ms | 1.2 ms | all |

### Re-basing by cells

Every 4 km of flight the origin snaps and the terrain re-placed every
uploaded tile (~1,500 `set_pos`, drawn or not): a 5-13 ms frame. Tiles now
hang under cells about 32 km wide (the coarse ones under one cell at the
planet's centre), and a snap moves the cells only (see
[Terrain](terrain.md), precision).

| Low flight, two runs each | Before | Cells |
|---|---|---|
| Frame mean | 13.4-13.5 ms | 13.3 ms |
| Frame p95 | 18.5-18.9 ms | 17.4 ms |
| Frame max | 35-38 ms | 27-33 ms |
| Update mean / p95 | 6.6-6.7 / 10.6-11.0 ms | 6.4-6.5 / 9.3-10.0 ms |

`Terrain._rebase` left the slow frames (+3.2 ms → +0.02). The clouds'
re-basing, which snapped in the same frames, went with it (+0.36 → +0.06).

### The clouds' re-sort in C

The planet clouds re-sort the stalest four shown tiles back to front every
frame in flight. Scoring the ~86 shown tiles took 0.15 ms; the sorting 1.3 ms
(numpy's argsort and index arithmetic, ~130 µs per thousand billboards), up
to 7.9 ms for big tiles. `billboards.c` computes the distances, radix-sorts
them and writes the triangle indices in one pass. It sorts stably over the
tile's previous order, as the numpy fallback now does, so the two give the
same buffer (tested). The tiles re-sorted and when are unchanged.

| Low flight, two runs each | Before | Native re-sort |
|---|---|---|
| Frame mean | 13.2-13.4 ms | 12.4-12.6 ms |
| Frame p95 | 17.6-17.8 ms | 16.3-16.6 ms |
| Frame max | 30-33 ms | 28-29 ms |
| Update mean | 6.4-6.5 ms | 5.7 ms |
| `_resort` (median frame) | 1.45 ms | 0.75 ms |

What remains is the four tiles' sorts at 54 µs per thousand billboards in
flight (17 in isolation: the particles are cold in the cache by then), and
the scoring.

### The clouds' tiles built in C

A tile's upload built its vertices in numpy (four per billboard, then a
copy into Panda's buffer): 0.6 ms for 1,900 billboards, 3.6 ms for 8,200,
up to three tiles a frame. Building them in the workers would have sent five
times the bytes through the pipe and still copied them on the main thread.
`wb_billboard_vertices` writes them straight into Panda's buffer instead,
with the tile's bounds and reach in the same pass, and the index buffer is
sized directly (`add_next_vertices` cost 0.15 ms of it). A tile: 0.3 ms /
0.75 ms / 1.0 ms for 1,900 / 5,700 / 8,200 billboards; numpy and C give the
same bytes (tested).

| Low flight, four runs each | Before | Native build |
|---|---|---|
| Frame mean | 12.3-12.5 ms | 12.1-12.5 ms |
| Frame p95 | 15.9-16.5 ms (16.25) | 15.6-16.7 ms (15.9) |
| Update mean / p95 | 5.7 / 8.5 ms | 5.6 / 7.8 ms |
| The clouds' upload in slow frames | +1.1 to +1.3 ms | +0.15 to +0.45 ms |

### What `renderFrame` spends

After the three changes above, Panda's `renderFrame` was the slow frames'
largest part (+2.5-3 ms over median frames). Uploads and newly shown chunks
explain little of it (frames with uploads render ~0.7 ms slower, correlation
0.25). PStats (`want-pstats`, recorded as text by `text-stats -r`) shows the
main thread's cull and draw growing in the slow frames: cull +1.3 ms (+0.9
of it the reflection's), draw +2.6 (setting state +1.2, shader inputs +0.7,
vertex buffer transfers +0.3), and less of it without clouds (their tiles
add draw calls).

**The low flight is CPU-bound.** At 2560×1440, 2.56 times the pixels, its
frames take as long as at 1600×900 (12.5-12.7 ms mean). The GPU's own timer
queries (`pstats-gpu-timing`) looked otherwise, the far pass "taking" 9.3 ms
in median frames and 13.8 in slow ones, but they measure from one query to
the next on the GPU's timeline, waits for the CPU's commands included. So
what is left of the slow frames is CPU work per drawn node (state and
shader inputs per chunk and per cloud tile), not GPU work; see the log of
remaining paths in the [performance backlog](performance_backlog.md).

### Half-resolution clouds (a setting, off by default)

`CloudSettings.half_resolution` draws the clouds at half the view's
resolution (`clouds.half_res`, see [Atmosphere, sky and planet
clouds](atmosphere.md)). Their GPU cost is mostly per pixel: with clouds
minus without, at 1600×900 and at 800×450 (a quarter of the pixels):

| Pose | 1600×900 | 800×450 |
|---|---|---|
| Start (ground) | 3.6 ms | 1.6 ms |
| Coast | 4.5 ms | 2.4 ms |
| Inside the clouds | 4.6 ms | 1.9 ms |
| Sunset | 4.5 ms | 1.6 ms |
| 20 km up | 1.7 ms | 0.7 ms |

The layers (one per split range) need the scene's depth, drawn again into
each at half resolution (the terrain with a depth-only fragment stage).
Frames GPU-synced (`terrain_shots.py`, CPU and GPU in series), full against
half resolution, two runs each:

| Pose | Full | Half |
|---|---|---|
| Start (ground) | 10.7 ms | 9.9 ms |
| Coast | 11.9 ms | 10.4 ms |
| Inside the clouds | 11.0 ms | 9.3 ms |
| Sunset | 12.3 ms | 10.6 ms |
| Beach | 14.9 ms | 13.5 ms |
| 20 km up | 6.1 ms | 5.8 ms |

But the two layer cameras cull and draw the scene again on the main thread:
about 1.2 ms a frame (cull 0.5 + 0.25 ms, draw 0.3 + 0.15 ms, and their
state). The low flight here is CPU-bound, so there it loses: mean 12.45 →
13.2 ms, p95 16.35 → 17.15 ms, at 1600×900 and at 2560×1440 alike. It pays
where the GPU is the limit (a weaker GPU, heavier GPU settings), which is
why it is a setting, off in every preset. The images match but for softer
cloud edges against the ground's silhouettes (up to a pixel).

### One state for every chunk

Every chunk node carried four shader inputs of its own (its centre and
swell band, uv origin and step, skirt depth, level, face), so Panda drew
each in a state of its own: binding its inputs, changing state. Setting the
four once on the terrain's root instead (wrong images, to measure) cut the
low flight's mean frame by 2.4 ms and its p95 by 3.

The values now live in a table: a float texture on the terrain's root, one
slot per uploaded chunk, three texels each (`Terrain._make_chunk_table`). Each
vertex names its chunk's slot in `biome_b`'s two spare bytes, written at
upload (the skirt flag moved to the top bit), and `terrain.vert` fetches
the values (`texelFetch`); the fragment stage gets the level and the step
as flat varyings. They are the same float32 values, so the images are the
same (the ground identical pixel for pixel; a test reads the table back
from the GPU). Panda keeps an RGBA texture's RAM image as BGRA: written in
RGBA, every value came out with x and z swapped.

| Low flight | Before (2 runs) | Chunk table (4 runs) |
|---|---|---|
| Frame mean | 12.4-12.5 ms | 10.5-10.6 ms (11.4 in one run) |
| Frame p95 | 15.9-16.2 ms | 14.1-14.2 ms (16.4 in one run) |
| Frame max | 26 ms | 23-28 ms (108 once) |
| Refinement lag (median) | 183-196 ms | 141-192 ms |

One run of four had a 108 ms frame and a higher p95; the three others did
not. A frame with uploads renders 0.6-0.8 ms slower than one without (its
new chunks' vertex buffers, and the whole table re-sent: Panda 1.10 has no
partial texture update).

### No transform cache

Panda's state garbage collection ran every frame: 1.2 ms, 0.6 ms once the
chunk table left only 65 render states. What remained were transforms: the
world moves around the camera, so every drawn node's net transform is new
every frame, once per camera, and Panda's cache of composed transforms only
filled up (2,200 entries) for the collection to empty. Variants, low
flight:

| Variant | Frame mean | p95 | Collection |
|---|---|---|---|
| Default | 10.7 ms | 14.3 ms | 0.6 ms a frame |
| `garbage-collect-states-rate 0.25` | 10.9 ms | 14.4 ms | 0.8 ms (5,800 states pile up) |
| Collection off, by hand every 30 frames | 10.5 ms | 14.0 ms | nothing left to collect |
| `transform-cache false` | 9.6 ms | 13.1 ms | none (no cache) |

`transform-cache false`, two more runs each: mean 10.65 → 9.6 ms, p95
14.25 → 13.05 ms. Cruise and descent (three runs each) are unchanged, as
are still views (GPU-synced poses within ±0.3 ms, the bench's noise): a
still camera is the only case where a composed transform comes back.

It is a process-wide Panda setting, so the library does not set it: the
demo and the scripts do (`tools.window_config`), and a game drawing
the world should load it too ([A whole world](world.md)).

### Evictions that walk past nothing

The store and the uploaded nodes are LRU dicts, trimmed each frame past
their resident limit, never a chunk the selection keeps. Since chunks are
marked as recently used only when they leave the selection (§17), the kept
ones sat at the front of both dicts, and every trim walked past them: 420 to
640 of them a call, 0.42 ms a frame each in median frames, up to 0.6 ms. A
trim now moves a kept chunk it meets to the end (it is in use: as recently
used as any), so the front holds the evictable ones. The chunk table also
copies only the slots an upload pass filled, already in BGRA order, instead
of the whole table twice.

| Low flight, two runs each | Before | After |
|---|---|---|
| Frame mean | 9.7-9.8 ms | 8.6-8.7 ms |
| Frame p95 | 13.2-13.4 ms | 11.6-11.7 ms |
| Update mean | 5.5 ms | 4.4-4.5 ms |
| Refinement lag (median) | 144-153 ms | 110-129 ms |
| `_evict_store` / `_evict_nodes` / `_upload` (median frame) | 0.42 / 0.42 / 1.28 ms | 0.04 / 0.07 / 0.67 ms |

Smaller upload budgets (3 chunks and 2 ms a frame, or 4 and 3, against 6
and 4) did not lower the p95 any more (11.7-13.6 ms against 11.9), with
uploads this cheap: the defaults stay.

### `Sea.update`

0.56 ms a frame low over the sea: the swell's drift 0.26 ms, placing the
nadir frame 0.15, the mirror 0.07, the light 0.06, the wave phases 0.04
plus a 64-entry write loop. The swell layers' axes never change (the wind
at the planet's reference point), so their Rodrigues terms are computed once
(`ocean.SwellDrift`; `swell_rotations` is built on it and gives the same
rotations): a frame turns two angles, and nothing when the clock has not
moved. The nadir frame is placed in plain floats (numpy's per-call cost
dominates on 3-vectors), the phases are written through one view of their
array, and the reflection's fov, its pixel angle and the water's light are
set only when they change.

| Low flight, two runs each | Before | After |
|---|---|---|
| Frame mean | 8.8-9.0 ms | 8.5-8.6 ms |
| Frame p95 | 12.2-12.6 ms | 11.9-12.0 ms |
| Update mean | 4.7 ms | 4.3 ms |
| `Sea.update` (median frame) | 0.47 ms | 0.20 ms |

## 20. Raymarched clouds (#45)

`CloudSettings.renderer = "march"` ([the raymarch](clouds.md#the-raymarch))
against the billboards. Everything here was measured on a weak GPU: an Intel
UHD Graphics under WSL2, through Mesa's D3D12 driver
(`GALLIUM_DRIVER=d3d12`, GL 4.1; without it Mesa draws on the CPU). Scenes
are drawn offscreen at 1600×900, each frame waiting for the GPU, with the
clouds alone (`scripts/cloud_bench.py`: the air, the sky, the cirrus, no
terrain). The **cloud cost** is the frame with the clouds minus without.
Timings on this machine drift by 1-2 ms from run to run (the clouds-off
frame alone moves between 3 and 9 ms), so only same-session numbers are
compared.

**The billboards first** (the reference before any change, one session):

| Pose | LOW | MID | HIGH | HIGH, half resolution |
|---|---|---|---|---|
| Below (300 m) | 2.6 ms | 3.6 ms | 6.8 ms | 3.3 ms |
| Start (1.3 km) | 3.6 ms | 5.4 ms | 6.1 ms | 4.9 ms |
| Inside the slab (2.7 km) | 5.5 ms | 12.0 ms | 15.0 ms | 7.4 ms |
| Above (4.5 km) | 4.2 ms | 6.0 ms | 8.1 ms | 4.8 ms |
| 20 km up | 2.7 ms | 3.7 ms | 3.9 ms | 2.5 ms |
| Orbit (deck only) | 7.0 ms | 8.4 ms | 6.2 ms | 5.6 ms |
| Sunset | 4.1 ms | 6.7 ms | 8.1 ms | 6.1 ms |

**Both renderers, one session** (the march without longer steps in clear
air, see below):

| Pose | Billboards HIGH | March HIGH |
|---|---|---|
| Below | 6.6 ms | 9.3 ms |
| Start | 6.2 ms | 13.2 ms |
| Inside the slab | 17.0 ms | 16.7 ms |
| Above | 9.0 ms | 11.4 ms |
| 20 km up | 2.6 ms | 4.7 ms |
| Orbit | 5.4 ms | 4.4 ms |
| Sunset | 8.0 ms | 8.4 ms |
| A model in a dense cloud | 43.4 ms | 17.3 ms |

Over open sky the march costs 1.3-2 times the billboards; inside the slab
the same; in a dense cloud two-fifths. The billboards' cost grows with the
cloud's volume on screen (their overdraw); the march's with the air its rays
cross, cloud or not, until the first opaque cloud. Its rays take 33-47
steps on average (debug view 16), many reaching the 64-step budget.

Where its time goes (one-step marches and passes switched off):

- **Fixed, ~3-4 ms**: per range, a depth pass of the scene, the march's
  per-pixel set-up (the ray, the slab's spheres, the air once per pixel),
  the full-resolution resolve and the composite.
- **The near range, ~1-2 ms** when the slab reaches into it; it resolves at
  the march's resolution (its clouds are close and soft), which roughly
  halved it.
- **The steps**: the rest.

**Flicker, and what it cost to remove.** A first version crossed clear air
in up to four-times-longer steps, and read the weather once per kilometre:
the start pose's frame went from 15.7 to 10.8 ms. But a step longer than the
finest features samples thin cloud by chance, which the per-frame jitter
changes: thin cloud blinked and edges came out ragged. Measured as each
pixel's brightness spread over 16 still frames (`cloud_bench.py` poses,
8-bit steps, over the clouds' pixels; the billboards: 0):

| | Mean | Worst 1 % | Cloud on screen |
|---|---|---|---|
| Longer steps in clear air | 2.7 | 17.7 | 15.7 % |
| Without them | 1.0 | 5.4 | 19.4 % |
| Without them, the jitter frozen too | 0.4 | 4.3 | 19.4 % |

So the longer steps were also missing a fifth of the clouds' area. Two
exact ways to skip clear air were tried and gave nothing: each sample's own
margin under the threshold over the field's steepest change
(`noise_slope`), and a ceiling of the fbm per 500 m cell from the texels
each octave's filter can touch (`fbm_ceiling`). The fbm is narrow (99 % of
it between 0.25 and 0.70), the threshold sits at 0.55, and the two fine
octaves can each peak anywhere in a cell: the ceiling stayed above the
threshold in all but 0.004 % of the cells, and the march proved 0 % of its
steps clear. What is left of the flicker is the budget lengthening the
steps of long rays, and the jitter.

What stayed within the noise: a 2 × 2 neighbourhood for the resolve's
clamp instead of 3 × 3, a half-float distance instead of a 32-bit one, 4
air samples per pixel instead of 8, no sun march, no air.

## 21. Genera (#45)

Stratus, congestus and cumulonimbus by billboards ([genera](clouds.md#genera)),
`cloud_bench.py --genera`, on the same weak GPU and set-up as §20 (one
session, the cloud cost):

| Pose | Cloud cost | Billboards |
|---|---|---|
| Cumulus only, below / start / inside / above | 7.1 / 10.3 / 21.5 / 11.4 ms | 55-57 k |
| Cumulonimbus 40 km away, from the ground | 9.3 ms | 66 k |
| From 20 km up, 50 km away | 7.2 ms | 55 k |
| Between the towers (3.5 km up, in the congestus) | 71.7 ms | 87 k |
| Under the anvil | 57.7 ms | 81 k |
| Inside the congestus | 35.3 ms | 78 k |
| Above the stratus deck | 54.4 ms | 118 k |
| Under it | 63.3 ms | 155 k |
| Orbit | 9.1 ms | 0 |

Far away the genera cost what the cumulus do. Near the big clouds they cost
3-7 times as much: their volume on screen, which billboards pay for in
overdraw. Without the billboards growing with the depth (2.5 times at
depth 1) a cumulonimbus would take some 15 times more of them. All the genera
load within 25 s (their tiles, the maps by depth ~1 s). In the full world
(`terrain_shots.py --genera`): 52 ms at the ground pose, 57 ms at the coast.
Making this affordable is the next phase.

## 22. Cheaper genera (#45)

Where the genera's time goes, near the big clouds (§21): even flat-coloured
with two octaves (`--cloud-debug 12`) they cost 33-39 ms of their 60-70.
It is **overdraw**: their billboards' screen area, summed, is 30-33 times the
screen's between the towers and under the stratus (6 times for the
cumulus), most of it in the nearest shells. A CPU march of the field over
the view finds 53-64 % of those fragments behind cloud already opaque
(optical depth 5): blended, they cannot be skipped.

Whole frames, one session, the genera's poses (clouds-only bench, 1600 x 900;
the half-resolution pass's depth passes count in the frame):

| Pose | HIGH | HIGH, half resolution | MID | MID, half resolution |
|---|---|---|---|---|
| Between the towers | 78.8 ms | 29.3 ms | 41.1 ms | 17.5 ms |
| Under the anvil | 63.1 ms | 24.2 ms | 34.7 ms | 15.7 ms |
| Inside the congestus | 42.3 ms | 18.0 ms | 24.0 ms | 12.5 ms |
| Above / under the stratus | 61.6 / 68.9 ms | 24.9 / 26.8 ms | 34.9 / 39.0 ms | 15.7 / 16.7 ms |
| A cumulonimbus 40 km away | 13.9 ms | 8.5 ms | 9.6 ms | 6.9 ms |
| Orbit | 12.5 ms | 8.8 ms | 11.9 ms | 8.9 ms |

**Half resolution** (`CloudSettings.half_resolution`, §19) is the lever:
a quarter of the fragments, 2.5-2.9 times faster frames near the big
clouds. It is on at LOW and MID, where the GPU is the weak one: there it
saves 40-50 ms near big clouds. It stays off at HIGH and ULTRA because on a
GTX 1070, CPU-bound in low flight, its extra camera passes (~1.2 ms) cost
more than it saved.

**Larger billboards inside** (`CloudSettings.interior_growth`, on at LOW
and MID): a billboard with cloud every way at twice its radius grows twice
(an eighth as many), at four times, four times. 14-16 % near the
cumulonimbus, nothing elsewhere (few billboards qualify), and softer
detail inside the towers: a trade for the cheaper presets.

Tried and dropped:

- **Occluders**: depth-only discs, drawn before the clouds, behind
  billboards whose surroundings hold optical depth 6 within two radii every
  way. 6-13 %, and black discs at the towers' silhouettes: there the cloud
  as drawn (each billboard capped, its sprite's profile, the shells'
  crossfades) is not as opaque as the field, and the discs hid the sky
  behind it.
- **Larger, flatter stratus billboards** (twice the radius, aspect 2):
  30 % on the stratus, but the larger quads stick out of its 500 m slab and
  are cut flat: planes with straight edges.

**The anvil's shelf** (clouds.md, "Genera") adds a lens some 36 km
across under the cap, drawn by the deep clouds' billboards. Whole frames,
before and after it (MID with half resolution, its preset's):

| Pose | HIGH before | HIGH after | MID before | MID after |
|---|---|---|---|---|
| Between the towers | 78.4 ms | 111.7 ms | 17.7 ms | 20.4 ms |
| Under the anvil | 63.5 ms | 150.9 ms | 15.3 ms | 24.0 ms |
| 20 km up, 50 km off | 11.4 ms | 14.8 ms | 7.6 ms | 7.6 ms |
| Over the anvil (13 km, 25 km off) | — | 44.9 ms | — | 11.8 ms |
| A cumulonimbus 40 km away | — | — | 7.2 ms | 7.7 ms |
| Inside the congestus | — | — | 13.1 ms | 12.7 ms |

Under the anvil the sheet fills the view: 1.6 times the frame at MID, 2.4
at HIGH. Elsewhere it is a few milliseconds at most.

## 23. The raymarch on a strong GPU: the baseline (#45)

Before reworking the raymarch ([the raymarch](clouds.md#the-raymarch)), the
same comparison as §20–22 on a **GTX 1070** (Linux, 1600×900, offscreen, one
session), with `scripts/cloud_bench.py`'s new columns: the frame's 95th
percentile, and with `--stability 16` the clouds' **spread** (each cloud
pixel's brightness range over 16 frames, 8-bit steps: mean / 99th
percentile) and **grid** (how much one pixel of each march block stands out
from the others, 0 = none; the billboards measure their own texture's
0.003–0.05 at the same block). Cloud cost = the frame less the frame with
the clouds hidden (0.7–1.6 ms).

**Cumulus, HIGH, still** (cloud cost ms; spread mean / p99; grid):

| Pose | Billboards | March | March spread | March grid |
|---|---|---|---|---|
| Below | 1.92 | 3.08 | 2.8 / 18 | 0.066 |
| Start | 2.67 | 4.84 | 2.0 / 14 | 0.042 |
| Inside the slab | 4.95 | 6.50 | 1.3 / 15 | 0.035 |
| Above | 3.23 | 4.77 | 2.8 / 16 | 0.057 |
| 20 km up | 1.64 | 2.45 | 8.6 / 57 | 0.135 |
| Orbit | 2.21 | 1.62 | 0.4 / 3 | 0.006 |
| Sunset | 2.88 | 3.57 | 1.2 / 8 | 0.054 |
| A model in a dense cloud | 10.92 | 6.95 | 0.7 / 8 | 0.009 |

The billboards' still frames do not change (spread 0). At MID the
billboards (half resolution, a quarter of the billboards) cost 0.7–2.3 ms;
the march, whose resolution MID does not lower, 3.1–5.5 ms, as unsteady as
at HIGH (grid 0.07 everywhere).

**Moving** (10 m a frame, HIGH): the view's own change dominates the
spread for both (billboards 6–12 mean, march 5–13), but the march's
**grid** rises to 0.13–0.29 (billboards 0.01–0.02, the sea's glints
0.21 at `below`): the dot grid seen in flight.

**Genera, billboards** (the march cannot draw them yet): HIGH 2.0–2.7 ms
far off, 7.8 ms over the anvil and in the congestus, 12.3 / 14.0 ms above /
under the stratus, 21.5 ms between the towers, 27.3 ms under the anvil. MID
(half resolution) 0.9–4.3 ms everywhere.

**Where the march's time goes** (HIGH, cloud cost ms):

| Pose | Resolution ¼ (1/16 traced) | ½ (1/4, HIGH's) | 1 (all) | No sun march | No billows | Steps a ray |
|---|---|---|---|---|---|---|
| Below | 2.19 | 3.08 | 7.84 | 3.03 | 2.68 | 38 |
| Start | 2.53 | 4.84 | 12.91 | 4.30 | 4.09 | 45 |
| Inside | 3.13 | 6.50 | 18.90 | 5.65 | 5.45 | 39 |
| 20 km up | 1.51 | 2.45 | 5.86 | 2.16 | 2.16 | 9 |
| Orbit | 1.54 | 1.62 | 3.06 | 1.64 | 1.66 | 5 |
| Model in cloud | 3.39 | 6.95 | 20.49 | 5.55 | 5.57 | 26 |

- **A fixed ~2.2 ms a frame** (the cost's intercept against the traced
  share; orbit's 1.5 ms with 5 steps): the depth pass per range, the
  resolve at full resolution, the composite, the near range's own set.
  At HIGH that is 35–45 % of the march.
- **The traced pixels**: ~11–17 ms a frame's worth of them inside the slab.
- **The lighting is not where the time goes on this GPU**: the per-sample
  sun march is 0.4–1.4 ms of it, the billows 0.4–1.4 ms, the air nothing
  measurable.

**In the world** (`flight_bench.py --flight low`, HIGH, frame ms mean /
p95): billboards 12.2 / 21.4, march 11.2 / 19.1. Low flight is CPU-bound on
this machine: the march spares the main thread the billboards' tiles, sorts
and uploads (the demo's update 6.7 → 5.4 ms mean).

So on a strong GPU the march's case is the big clouds (two-thirds of the
billboards' cost in a dense cloud, and the genera's 12–27 ms close up at
HIGH) and the main thread; over fair-weather cumulus it costs 1.3–1.8 times
the billboards, a third of it fixed. Its unsteadiness (still frames that
flicker, a block grid in motion) is the first thing to fix.

### Steadier: the reconstruction (Phase 1)

What made the march unsteady, and what changed (clouds.md, "The
raymarch"): the jitter moved on every frame while a pixel was traced once
every 4 (it skipped through the sequence: its visits never stratified the
step), so it moves on per visit; the resolve copied a block's one sample
into the pixels with no history, reprojected the others by the block's
distance, and gave the traced pixel a fixed third over its history, so
1 pixel in 4 stood apart every frame: now every pixel blends the four
nearest samples by the nearest's Gaussian weight, reprojects by its own
distance, clamps its history to ±1.25 σ of the 3 × 3 samples, and counts
its samples (this frame's share 1 / (count + 1), down to 0.05); far off,
the fine octaves and the billows fade to their means where a pixel cannot
resolve them, and a stretch of the slab takes 8 samples at least. The near
range gathers too.

The **grid** below is absolute now (the largest class RMS less the
smallest, in 8-bit steps: the ratio of the first table rose as the noise
fell). Same session, HIGH, cloud cost ms; spread (mean / p99) still; grid
still and moving 10 m a frame:

| Pose | Cost, old | Cost, new ½ | Cost, new ¼ | Spread old | Spread new ½ | Spread new ¼ | Grid moving old / ½ / ¼ |
|---|---|---|---|---|---|---|---|
| Below | 3.98 | 3.81 | 2.45 | 2.8 / 18 | 0.9 / 8 | 0.8 / 4 | 0.32 / 0.33 / 0.51 (the sea's glints) |
| Start | 5.35 | 5.49 | 3.08 | 2.0 / 14 | 0.7 / 7 | 0.6 / 3 | 0.19 / 0.06 / 0.06 |
| Inside | 6.43 | 7.26 | 3.48 | 1.3 / 15 | 0.5 / 5 | 0.4 / 3 | 0.09 / 0.05 / 0.06 |
| Above | 5.14 | 5.36 | 2.86 | 2.8 / 15 | 0.9 / 6 | 0.8 / 4 | 0.35 / 0.09 / 0.07 |
| 20 km up | 2.50 | 2.84 | 1.55 | 8.6 / 57 | 1.6 / 20 | 1.4 / 11 | 1.06 / 0.29 / 0.22 |
| Model in cloud | 6.93 | 7.62 | 3.78 | 0.7 / 8 | 0.2 / 1 | 0.2 / 1 | 0.01 / 0.07 / 0.08 |

(½ and ¼: `march_resolution`, a quarter and a sixteenth of the pixels
traced a frame.) The cost moved within this machine's drift (the old
pipeline measured again in one session with the new: 7.19 / 7.15 ms
inside, 2.04 / 1.98 at orbit). Tried and dropped: the clamp's statistics
from the 4 bilinear samples instead of the 3 × 3 (twice the spread, no
faster); steps half as long far off (`STEP_GROWTH` 0.005: the 20 km sparkle
gone too, but 0.4–0.9 ms dearer and longer rays stretched to the budget).

At **a sixteenth** the march is steadier than it was at a quarter, and
costs 1.5–3.8 ms: what the billboards cost at HIGH (1.6–4.9; 10.9 in a
dense cloud). Moving, its detail is coarser (each pixel's samples come at
a quarter of the resolution until the history fills in): to judge in
flight before any preset changes.

**Steadier, second pass.** The first pass left a light jitter at ¼, a faint
grid in flight, and clouds that came in thin when the camera moved fast.
Causes found in the resolve: the Gaussian weight by the nearest sample's
distance was itself block-periodic (a traced pixel took a whole sample, its
neighbours a few per cent, so the samples' noise sat on the lattice); and the
clamp's width, from 9 samples that often agree, clamped the history by the
steps' own noise and started its count over, feeding the noise. Now the share
is the same for every pixel, the clamp has a floor (0.04 + 15 % of the mean)
**while the view is still** (`uStill`: with the floor on in motion, a cloud
coming closer kept its thin look: the error against the converged frame was
twice the old pipeline's, with a bias towards transparent), a clamp takes a
count down to 4 at least, and `MIN_WEIGHT` is 0.03. RTX 3070, 2560 × 1440, ¼,
still, 30 frames (spread mean / p99, grid), before → after: start 0.73 / 4.1,
0.020 → 0.56 / 3.0, 0.012; inside 0.48 / 3.1, 0.026 → 0.30 / 2.1, 0.025; above
0.99 / 4.8, 0.056 → 0.78 / 3.4, 0.054; 20 km up 2.10 / 15.9, 0.184 → 1.61 /
9.4, 0.045. The cost is unchanged (start 1.9–2.2 ms, 20 km 1.1–1.2 ms). In
flight at 80 m a frame (`lag.py`-style: the last moving frame against the
converged one, RMS in 8-bit steps) the new pipeline equals the old (start
1.85 vs 1.86, above 3.41 vs 3.35).
Tried and dropped: a bicubic history read (sharper in motion, but its error
against the converged frame rose by a quarter and it biased towards
transparent); no distance weight with a wider Gaussian (in between); a
Gaussian-smoothed reconstruction for pixels taking a whole frame (no change).

**The streaks in the clouds were the billows' noise** (clouds.md, "The
raymarch"): value noise has its lattice's planes in it, and the ridged billows
(`1 - |2n - 1|`) showed them as parallel streaks across every cloud, all one
way, which no resolve could remove: with the billows off (`--cloud-debug 32`)
or the flat colour (8) the cloud was smooth or the streaks stayed in its
alpha; with the billow noise sampled through a rotation off the axes most
were gone, and the last ones were the ridge itself: `1 - |2n - 1|` carves
sheets, not lumps, so the billows are now two layers of the raw noise (clouds.md). The same planes are in the field's own octaves (the billboards share
them); they are fainter, being larger and blobbier, and not changed here.
`cloud_bench.py --turn D` yaws the view D degrees a frame, for the
reprojection under rotation; `terrain_shots.py --pose ground_up` is the demo's
start looking up, where the streaks were seen.

### The raymarch with genera (Phase 3)

RTX 3070, 2560 × 1440, HIGH (the march at **half** resolution, 64 steps),
`cloud_bench.py --genera`, cloud cost in ms (march / billboards; at a quarter
the march costs about 3.0 ms between the towers and 3.3 under the anvil):

| Pose | March | Billboards |
|---|---|---|
| cb_far | 3.76 | 1.35 |
| cb_high | 3.25 | 1.55 |
| anvil_top | 3.65 | 5.87 |
| between_towers | 7.56 | 16.64 |
| under_anvil | 8.79 | 21.42 |
| in_congestus | 7.22 | 5.65 |
| stratus_above | 8.01 | 9.17 |
| stratus_below | 5.07 | 10.48 |

The march wins where the genera fill the view (2-2.4 times cheaper under and
between the towers) and loses over a distant sky, as without genera (§23). It
draws both families in one pass: the tower's anvil, which billboards render as
patches, is smooth.

### Phase 4 baseline: where the time goes, and the jitter per preset

**The cost** (RTX 3070, 2560 × 1440, HIGH, pipelined frames, scene of
`terrain_shots.py`): the frame without clouds is 2.7-4.0 ms, with the march
6.2-9.2 ms (with genera 8.8-12.8 ms), against 6.25 ms for 160 fps; the frame is
GPU-bound (the CPU's step is 3.7 ms). Of the clouds' cost the march pass is
75-80 % (the far range's layer is nearly all of it; the near layer adds about
0.7 ms of fixed cost even over empty sky), the resolve 0.3-0.5 ms, the depth
passes 0.1-0.5 (and 0.4-0.5 ms of CPU: the terrain is drawn again per range),
the composite 0.05-0.4, the cirrus 0.15-0.5, the ground shadows 0.3-1.5. In the
march pass (start pose, half resolution): fixed passes 1.26 ms, per-pixel
set-up 0.7, lighting 0.57, billows 0.7, the steps the rest; **88-98 % of the
steps are in empty air** (`--cloud-debug 128`: red empty, green cloud, blue the
budget). Measure with `cloud_bench.py --renderer march --passes`, `--steps-sweep`
and `--cloud-debug 128 | 256` (256: no lighting).

**The jitter** (`cloud_bench.py --renderer march --jitter --quality L`, 1600 ×
900, a flight of 10 m and 0.3 degrees a frame, 30 frames; **flicker** is the
RMS of the preset's difference from the same flight at full resolution, from
frame to frame; grid and spread as above; sharp the gradient ratio):

| Preset (res, steps) | Pose | spread / p99 | still grid | err | flicker | moving grid | sharp |
|---|---|---|---|---|---|---|---|
| LOW (¼, 24) | start | 1.17 / 5.6 | 0.035 | 2.42 | 2.09 | 0.059 | 0.92 |
| | above | 2.94 / 15.6 | 0.075 | 3.68 | 2.38 | 0.093 | 0.93 |
| | high | 1.38 / 7.2 | 0.084 | 3.26 | 3.79 | 0.087 | 0.88 |
| | inside | 0.86 / 3.1 | 0.086 | 3.50 | 1.65 | 0.060 | 1.00 |
| MID (½, 40) | start | 0.80 / 3.1 | 0.008 | 1.14 | 1.35 | 0.023 | 0.98 |
| | above | 1.23 / 4.4 | 0.037 | 2.24 | 1.91 | 0.034 | 1.00 |
| | high | 1.23 / 6.4 | 0.051 | 1.78 | 2.39 | 0.071 | 0.95 |
| HIGH (½, 64) | start | 0.65 / 2.2 | 0.010 | 0.79 | 1.00 | 0.022 | 0.98 |
| | above | 0.90 / 2.4 | 0.038 | 1.12 | 1.21 | 0.022 | 0.98 |
| | high | 1.41 / 9.1 | 0.054 | 2.06 | 2.80 | 0.076 | 0.94 |
| ULTRA (½, 96) | high | 1.42 / 9.3 | 0.054 | 2.06 | 2.81 | 0.076 | 0.94 |
| genera LOW | between_towers | 1.97 / 6.7 | 0.046 | 14.93 | 5.03 | 0.253 | 0.91 |
| | under_anvil | 1.39 / 4.1 | 0.045 | 11.05 | 4.83 | 0.410 | 1.16 |
| genera HIGH | between_towers | 1.23 / 4.1 | 0.038 | 4.34 | 3.03 | 0.255 | 0.98 |
| | under_anvil | 0.82 / 3.1 | 0.028 | 2.52 | 1.93 | 0.276 | 1.00 |

Still frames are steady (spread near 1); the shimmer is in motion, worst at LOW
and with genera, and at 20 km (`high`) at every preset: more steps (ULTRA)
change nothing there, so it is not the sampling along the ray but the
accumulation and the far edges. The genera's moving grid (0.25-0.41, a
lattice) is the largest single pattern. These are the numbers Phase 4's
steadiness work has to beat (MARCH_PLAN).

### Phase 4.1: the jitter, after

Same flights, 1600 × 900 (`cloud_bench.py --renderer march --jitter`; the *err*
and *flicker* columns compare with a full-resolution render whose detail now
differs from the preset's, so they no longer isolate noise: read the still
spread, the grids, the pictures). Before → after:

| Preset | Pose | still spread / p99 | still grid | moving grid |
|---|---|---|---|---|
| LOW | start | 1.17 / 5.6 → 0.59 / 2.1 | 0.035 → 0.029 | 0.059 → 0.047 |
| | above | 2.94 / 15.6 → 0.95 / 3.1 | 0.075 → 0.098 | 0.093 → 0.080 |
| | high | 1.38 / 7.2 → 1.02 / 3.3 | 0.084 → 0.056 | 0.087 → 0.042 |
| MID | high | 1.23 / 6.4 → 0.74 / 2.4 | 0.051 → 0.032 | 0.071 → 0.026 |
| HIGH | start | 0.65 / 2.2 → 0.34 / 1.7 | 0.010 → 0.006 | 0.022 → 0.024 |
| | high (20 km) | 1.41 / 9.1 → 0.74 / 2.4 | 0.054 → 0.032 | 0.076 → 0.026 |
| ULTRA | high | 1.42 / 9.3 → 0.73 / 2.4 | 0.054 → 0.032 | 0.076 → 0.026 |
| genera LOW | between_towers | 1.97 / 6.7 → 1.75 / 7.2 | 0.046 → 0.068 | 0.253 → 0.044 |
| | under_anvil | 1.39 / 4.1 → 1.57 / 6.4 | 0.045 → 0.089 | 0.410 → 0.063 |
| genera HIGH | between_towers | 1.23 / 4.1 → 0.78 / 3.1 | 0.038 → 0.015 | 0.255 → 0.049 |
| | under_anvil | 0.82 / 3.1 → 0.56 / 2.2 | 0.028 → 0.010 | 0.276 → 0.038 |

What the causes were (each found by looking at a moving frame, then confirmed):
the interleaved gradient noise read at the view pixel (a stride of `uBlock` apart)
printed diagonal stripes in motion, and on the genera the largest grid; the
far shimmer was octaves finer than the steps (1 % of the distance) aliasing, not the
ray's sampling (ULTRA's 96 steps did not touch it); the clamp's statistics and
the reprojection distance changed with the pixel's place in its block. Tried and
dropped: a footprint-widened threshold (worse at 20 km), lighting at the step's
middle (worse), a lower `MIN_WEIGHT` at a quarter (no change), a larger step fade
at a quarter (no gain, and the look moves between presets). The cost fell a little
(the faded octaves are not fetched): start at 2560 × 1440, ½: 4.2 → 3.5 ms, ¼: 2.2 → 2.0.
Still short of the target: the genera at LOW (24 steps over a 10 km slab): still
p99 6-7 levels. Cumulus at LOW is softer (the billows fade at 24 steps).

### Phase 4.2 (so far): what the speed work found

At 2560 x 1440 on the RTX 3070, cloud cost, half resolution: start 4.2 -> 3.8,
inside 5.9 -> 4.9, model_in_cloud 5.5 -> 4.5 ms; a quarter: start 2.2 -> 1.9 ms
(the 4.0 baseline above; the jitter work of 4.1 took 0.7 ms off at the start pose
and restoring the far detail gave 0.3 back). Genera at half resolution:
between_towers 6.9, under_anvil 7.9, stratus_above 6.1 ms.

- Built: the billows' pass shares the column's noise (0.1 ms); the resolve returns early
  in clear sky (0.1-0.2); the march stops at 4 % transmittance and its steps grow
  with the cloud's depth (`inside` -0.5, `model_in_cloud` -1.2 ms).
- Tried and dropped: reusing the lighting on every other cloudy step (start 3.78 ->
  3.78, inside 4.91 -> 4.78 ms: not worth the look risk). The fixed passes are small
  now (`--passes`: depth 0.08, resolve 0.3, composite 0.14 ms at HIGH), so halving the
  depth pass or folding the composite cannot reach the target; the march pass is 75 %.
- Resolution is the lever (steps barely matter: a warp runs as long as its busiest
  pixel). Cloud cost at 2560 x 1440, 64 steps, a quarter / a half resolution: start
  2.1 / 3.8, inside 2.3 / 4.9 ms; genera between_towers 2.5 / 6.8, under_anvil 3.1 /
  8.1 ms. Only a quarter meets the 2.5 / 3.5 ms targets. The price at HIGH
  (`--jitter`, quarter vs half): still p99 about the same (2.0-3.3 vs 2.2-5.1), error
  against the full-resolution reference about 3x (start 3.1 vs 1.2), moving flicker
  2-3x, edge sharpness 0.8-0.9 vs 0.95. MID now marches at a quarter (40 steps); HIGH
  and ULTRA stay at a half until the look at a quarter has been judged.
- Not worth it: skipping clear air by a bound (it holds in 0-7 % of steps) or by an
  occupancy map (38-81 % of steps cleared, 26-30 % fewer iterations, 5-8 % less
  time: a warp runs as long as its busiest pixel, and cloudy steps cost several
  empty ones). The per-step cost is the cloudy pixels' (lighting 14-24 %, billows
  17-22 %, four octaves), and the passes (about 1.1 ms a frame).
- The far detail (`STEP_FADE`) was the shape regression of 4.1: `march.STEP_FADES`.

## 24. Salvaging EVE-Redux: one march over both depth ranges

EVE-Redux (LGhassen's raymarched clouds for KSP) marches once over KSP's two
cameras, whose depths it merges into one distance buffer. The march here had a
layer per range of `SplitDepthCameras`: a depth pass, a march (64 steps), two
resolves and a composite each, so the far march went on behind a cloud the near
one had already made opaque. Now one march runs from the near range's near plane to
the near range's surface, else the far range's (both depth passes are kept and read
in the march), with one history and a card per range
([clouds.md](clouds.md), "The raymarch").

RTX 3070, 2560 x 1440, HIGH (half resolution, 64 steps), `cloud_bench.py
--passes`, the clouds' cost (ms over the frame without them):

| Pose | Two layers | One march, one budget | One march, a budget per range |
|---|---|---|---|
| start | 3.71 | 3.34 | 2.96 |
| inside | 4.31 | 3.07 | 3.55 |
| model_in_cloud | 4.36 | 3.10 | 3.54 |
| sunset | 2.41 | 2.17 | 2.19 |
| genera cb_far | 2.81 | 2.29 | 2.47 |
| genera anvil_top | 2.78 | 2.26 | 2.39 |
| genera between_towers | 5.70 | 3.52 | 5.47 |
| genera under_anvil | 6.79 | 4.05 | 6.64 |
| genera in_congestus | 5.65 | 3.23 | 5.44 |
| genera stratus_above | 5.73 | 4.39 | 4.41 |
| genera stratus_below | 3.77 | 1.82 | 2.02 |

- **One step budget for the whole ray** was cheapest, but it lengthened the near
  range's steps for far stretches that an opaque cloud near the camera never lets the
  march reach. `--jitter`'s error against the full-resolution reference rose where the
  camera is in or near cloud: inside 1.74 -> 2.51, under_anvil 4.65 -> 8.30,
  in_congestus 4.42 -> 6.72, still p99 3.2 -> 4.1 in congestus.
- **A budget per range** (`uSplit`, `march.step_scales`) gives the near range its own
  64 steps, as when it had a march of its own. Every `--jitter` and `--stability` column
  is back at the two layers' values (within 0.1-0.3), and the still shots differ by
  0.0-1.0 levels on average (jitter noise, no seam at the split). Kept.
- Where the gain comes from: the far part of a ray is no longer marched behind an
  opaque near cloud (inside, model_in_cloud, stratus), and the fixed passes are fewer
  (one march's set-up, one resolve pair). Inside the towers the near range's own 64
  fine steps are the cost, unchanged: tracing fewer pixels (non-square blocks, next)
  is the lever there.
- SpaceFlight's Mission 3 (still pose, 2560 x 1440, 3 runs each, alternated): mean
  14.66 -> 14.46 ms, p95 16.6 -> 16.2 ms, within the run-to-run noise (0.5 ms). The
  camera is 900 m under the slab, where little lies behind an opaque near cloud.

### Non-square blocks: an eighth (4 x 2) and a ninth (3 x 3)

EVE-Redux traces one pixel in 8 or 9 a frame by default (`TemporalUpscaling` x8,
x9); the march had only a half (2 x 2) and a quarter (4 x 4) per axis, so one in 4
or one in 16, with nothing between (§23 "Phase 4.2": a half too dear, a quarter
too soft). `CloudSettings.march_block` now takes (bx, by): 1 x 1, 2 x 2, 4 x 2,
3 x 3, 4 x 4. EVE's own 4 x 2 and 3 x 3 orders trace touching pixels on consecutive
frames; ours (`march.block_order`, an exhaustive search) keep consecutive pixels a
diagonal apart even across the blocks' edges.

RTX 3070, 2560 x 1440, HIGH (64 steps, the one march of the section above): clouds'
cost (`--passes`, ms) and `--jitter` (moving error against full resolution, edge
sharpness against it, still p99):

| Pose | 2 x 2 | 4 x 2 | 3 x 3 | 4 x 4 |
|---|---|---|---|---|
| start: cost / err / sharp | 2.96 / 1.36 / 0.96 | 1.91 / 1.98 / 0.93 | 1.82 / 2.04 / 0.91 | 1.41 / 3.49 / 0.87 |
| inside | 3.55 / 1.73 / 0.97 | 2.14 / 2.19 / 0.94 | 2.31 / 2.19 / 0.93 | 1.47 / 3.34 / 0.90 |
| high (20 km) | 1.52 / 2.29 / 0.91 | 1.11 / 4.37 / 0.84 | 1.09 / 4.40 / 0.82 | 0.99 / 6.80 / 0.75 |
| sunset | 2.19 / 0.84 / 0.95 | 1.41 / 1.40 / 0.92 | 1.44 / 1.40 / 0.91 | 1.15 / 2.62 / 0.88 |
| genera cb_far | 2.47 / 3.83 / 0.87 | 1.54 / 5.74 / 0.77 | 1.53 / 5.74 / 0.76 | 1.16 / 9.36 / 0.67 |
| genera between_towers | 5.47 / 8.37 / 0.84 | 3.13 / 10.68 / 0.75 | 2.94 / 10.68 / 0.73 | 2.03 / 16.37 / 0.62 |
| genera under_anvil | 6.64 / 4.95 / 0.94 | 3.75 / 8.67 / 0.83 | 3.47 / 8.67 / 0.81 | 2.34 / 16.98 / 0.74 |
| genera stratus_above | 4.41 / 2.00 / 0.96 | 2.67 / 2.26 / 0.93 | 2.57 / 2.28 / 0.89 | 1.85 / 2.91 / 0.84 |

- An eighth or a ninth costs about 60 % of a half (0.4-2.9 ms less), and its error
  against the reference is 1.1-1.9 times a half's, against 1.5-3.4 times for a
  quarter. The still shimmer (p99) is no worse than a half's (2.2-5.9 against
  2.6-6.4 levels); the moving grid is lower than a half's in the genera's towers.
- 4 x 2 and 3 x 3 cost the same; 4 x 2 is slightly sharper (0.01-0.04) with a lower
  grid on the plain poses. `STEP_FADES` and `SMOOTHING` for both are between a
  half's and a quarter's (0.15, 0.75), not tuned further.
- What an eighth loses is edge sharpness in motion (0.92-0.94 plain, 0.75-0.85 in
  towers, against 0.95-0.97 and 0.84-0.94): the reconstruction's bilinear mix of the
  fresh samples, which the exact-pixel reconstruction (next) aims at.
- **HIGH now traces 4 x 2** (ULTRA keeps 2 x 2, LOW and MID 4 x 4). SpaceFlight's
  Mission 3 (still pose, 2560 x 1440, 3 runs each against the tree before §24,
  alternated): mean 14.88 -> 12.44 ms, median 14.57 -> 11.83, p95 16.64 -> 14.43,
  p99 20.65 -> 17.86 (runs within 0.2 ms of each other).

### Tried and dropped: EVE's jitter and reconstruction, a sharper history

Three experiments aimed at the eighth's and the quarter's softness in motion
(`cloud_bench.py --jitter`, RTX 3070, 2560 x 1440, HIGH at 4 x 2 and LOW at 4 x 4,
plain and genera, each against the current march). None was kept; the code is in the
history of this session only.

- **A space-time blue noise for the steps' jitter** (Wolfe et al. 2022, scalar, as
  EVE-Redux reads NVIDIA's): 64 slices of 64 x 64, each slice blue in space and each
  pixel's sequence blue in time (void and cluster with the energy counted within a
  slice and within a pixel's column; low-frequency power 0.0001 in space and 0.015 in
  time, against 0.06 and 0.28 for white noise; a 21 s bake). Read a slice per visit
  (shifted by the block's R2 offset) or a slice per frame (EVE's): **no change**. Every
  column within 0.0-0.2 of the 2D blue noise moved on by the golden ratio, LOW with
  genera included (still p99 5.69 against 5.67); a slice per frame was slightly worse
  still (p99 +0.3-0.5). The jitter's residue is not where the steadiness goes.
- **EVE's reconstruction** (as far as its renderer's buffers show: the pixel traced
  this frame takes its own ray, the others keep their reprojected history unless the
  clamp finds it changed): **worse**. HIGH still p99 2.2 -> 3.7-8.3, still grid 3-6
  times, moving grid up to 10 times (20 km: 0.023 -> 0.248), for +0.01 of sharpness and
  the same error. Each pixel gathers a sample every 8 (or 16) frames, and the clamp's
  statistics change with the block's pixel traced: the traced pixels show as a grid.
  At LOW with genera it was sharper (0.71 -> 0.79) with a strong grid (0.37).
- **A Catmull-Rom history read** (five bilinear taps, held within the four texels
  around against its overshoot): **worse**. Cost +0-0.06 ms, but sharpness in motion
  0.02-0.08 lower and flicker 5-20 % higher (orbit +20 %), the moving grid a little
  lower. The repeated bilinear read is not what softens the clouds in motion either.

So the eighth's softness in motion (sharpness 0.92-0.94 plain against 0.95-0.97 at a
half) is not the jitter's, the bilinear mix's or the history filter's. Not yet tried:
the history's lag (its minimum weight and the clamp in motion), and more samples a
frame where the view moves (a half while turning, an eighth when still).

### The look: a second order of scattering, curled billows

RTX 3070, 2560 x 1440, HIGH (4 x 2):

- **A second order of scattering** (`CloudOptics.octave_gain` 0.3,
  `octave_attenuation` 0.5; EVE-Redux's multiple-scattering lobe, in
  Wrenninge's form): a few operations a cloudy sample and a fourth channel in
  the far table. `--passes` with genera, gain 0 against 0.3: cb_far 2.04 /
  2.07, between_towers 4.30 / 4.24, under_anvil 5.01 / 4.98, stratus_above 3.41 /
  3.38 ms: nothing measurable. At 0.5 of the light and a quarter of the depth it
  flattened the towers.
- **Curled billows** (`CURL_STRENGTH` 2): one more fetch of a 32³ RGB8 volume
  per cloudy sample with billows. Clouds' cost, straight against curled: below
  1.54 / 1.69, start 2.30 / 2.33, inside 2.80 / 2.89, above 2.42 / 2.52,
  model_in_cloud 2.66 / 2.58 ms; still spread and grid unchanged.
- **A zenith sky-occlusion map: not built** (BACKLOG.md): the twin's vertical
  optical depths make towers thinner than an overcast cumulus deck, so one scale
  would have lightened tower bases.

### Half-resolution depth passes

The two scene-depth passes the march stops at (one per depth range) are drawn at
half the view's resolution per axis (`march.DEPTH_SCALE` 2); the march and the
composite cards read a pixel's 2 x 2 block. SpaceFlight's Mission 3 (2560 x 1440,
HIGH, 3 runs each, alternated, two sessions): mean 14.45 -> 13.90 and 14.43 -> 13.99
ms, p95 16.65 -> 15.82 ms. In cloud_bench its scenes hold almost no geometry and the
passes cost ~0.1 ms, so the gain is the game's drawing of the scene twice more, at
full resolution. `terrain_shots` (ball_noon, in_clouds, mountains_low, ground_up,
clouds_low) at 2560 x 1440, full against half: mean 0.05-0.19 levels, at most 5
pixels a frame over 32 levels (the HUD aside).

In the same sessions, the Phase 4 look items (second order of scattering, curled
billows) cost 0.3-0.8 ms in Mission 3 against "Tuned march" (13.65 ms), where
cloud_bench showed ~0.1: the curl's share is nil (curl off: 13.93 against 13.89),
the rest in the second order's always-run code or the noise of a busy desktop
(single runs move by 0.4 ms). To measure on an idle machine.

### Where a frame goes now

The reference profile after this section's work is
[frame_profile.md](frame_profile.md) (`scripts/frame_profile.py`): at 2560 x 1440,
HIGH, 7.0-8.1 ms a frame (genera 7.8-10.1), GPU-bound by 3-4 ms over a 3.5-4.0 ms
CPU step. It also settles this section's open question: compiled out, the second
order of scattering saves 0.7-0.85 ms with genera.

## 25. The atmosphere's tables (RENDERING_PLAN.md part B)

Hillaire 2020's tables in place of parts of the per-pixel march
([atmosphere.md, "The tables"](atmosphere.md#the-tables)). RTX 3070, 2560 x
1440, HIGH, `scripts/frame_profile.py`, two runs each, against the tree
before (HEAD 2417e7a, alternated in one session; ±0.3-0.4 ms run to run):

- **B.1, transmittance table** (the march's sunlight read, not computed):
  even, within noise (coast 7.73 / 7.67 against 7.65 / 7.68 ms; 20 km 5.77 /
  5.72 against 5.99 / 5.85).
- **B.2, multiple-scattering table and the ozone layer** (a fetch and a
  density more a sample, the look's change): +0.2 (coast), +0.7 (in clouds),
  +0.2 (20 km), ~0 (sunset) ms.
- **B.3, sky-view table** (the sky, its reflection in the sea and the stars
  read a 256 x 128 table baked each frame instead of marching): **-0.27 to
  -0.43 ms** against the sky's march with everything else the same
  (`frame_profile`'s `skyview` column: ground -0.28, coast -0.43, in clouds
  -0.31, 20 km -0.15, sunset -0.39; most where the sea reflects the sky), its
  bake included; 0 from orbit (no bake outside the air). The sky's own cost
  at the ground pose: 0.50 ms before, 0.20 after.

B.1-B.3 together against the tree before: ground +0.24, coast +0.13, in
clouds +0.12, 20 km +0.38, sunset 0, orbit +0.27 ms (the terrain's per-pixel
march carries B.2's fetch and ozone, from orbit too: the aerial-perspective
cells, B.4, are what take it off).

- **B.4, aerial-perspective cells** (the terrain, sea and models read a
  32 x 32 x 32 grid baked each frame instead of marching per pixel, within
  128 km with the camera in the air): **-0.3 to -1.1 ms** against their
  march (`frame_profile`'s `aerial` column, its bake included: ground -0.63,
  coast -1.12, in clouds -0.94, 20 km -0.98, sunset -0.31; 0 from orbit,
  where it is off).

**B.1-B.4 against the tree before** (frame, ms; the same session's HEAD
runs): ground 7.23 to 6.80, coast 7.62 to 6.69, in clouds 7.85 to 7.04, 20 km
5.72 to 5.12, sunset 7.95 to 7.68, orbit 3.33 to 3.57. The per-pixel
atmosphere's share (`atmo`, steps 8 against 2) went from 0.4-1.2 ms to ~0
wherever the camera is in the air. From orbit the march stays, with B.2's
extra fetch and ozone (+0.24 ms), on the cheapest frame: left (B.5).

- **B.5, presets.** Do the tables pay at LOW and MID, where the march has 4
  and 6 samples? Yes (two runs each; `aerial` and `skyview` columns, ms):
  LOW cells -0.37 to -0.77, sky view 0 to -0.25; MID cells -0.40 to -0.96,
  sky view -0.21 to -0.43. Both stay on at every preset.

  LOW had to be measured `--offscreen`: in a window its frames (~4.3 ms)
  sat at 5.53 ms, the display's refresh, with every part reading 0, though
  vsync was off (the compositor holds the swap). A windowed profile below
  ~5.6 ms measures the display, not the frame.

## 26. The clouds' light volume (RENDERING_PLAN.md part C)

The raymarch lit by a baked volume of the clouds' depths toward the sun and up
([shadows.md](shadows.md#the-cloud-light-volume)). RTX 3070, 2560 x 1440, HIGH,
the demo's poses, medians of 120 frames, alternated in one session:

- **The bake, re-baking every frame** (the sun turned 0.2 degrees a frame, the
  worst case: a day's sun re-bakes it every ~12 s), with genera (two volumes),
  frame on against off: at four slices a frame 128² +0.6, 256² +0.9 to +1.5,
  512² +3.2 to +3.4 ms; at 256² two slices +0.8 to +1.0, **one slice +0.3 to
  +0.4** (HIGH's), 512² one slice +1.1 to +1.2. Reading the weather at every
  step (the towers' streaks' fix) is what made it dearer than its first version
  (+0.1 to +0.45 ms at four slices). With the sun and the camera still: 0.
- **Lighting by it against the shadow maps**, still: as the maps within noise
  for the sun's depth alone; +0.1 to +0.2 ms with the sky's reach read from it
  too (two more fetches a lit sample).
- **The volume alone far away** (no local sun steps past a view footprint): with
  genera -0.1 ms at 0.04 (HIGH), up to -0.2 at 0.02, nothing measurable without
  genera; at 0.02 far towers 2.3 levels softer on average (p99 22).
- **The second order of scattering**, compiled out against in, alternated, with
  genera (ground, in clouds, clouds low): within noise. Part A's 0.7-0.85 ms is
  gone from the current tree, so it was not folded into the volume.
- **God rays** (C.5; `frame_profile.py`'s `godrays`, on against off): ground
  +0.09, in clouds +0.11, clouds low ~0, sunset +0.17 ms; with genera, ground
  +0.31 (the sky-view bake's share in it: `skyview` went from -0.30 to ~0).
- **Part C against the end of part B** (1315226, a scratch worktree,
  alternated, two runs): ground 8.45 / 8.30 against 8.70 / 8.73 ms, in clouds
  8.26 / 8.40 against 8.50 / 8.53: +0.25 to +0.35 ms (the volume's sky read,
  the god rays). The end-of-B tree itself ran 8.3-8.45 ms in this session
  against 6.80 / 7.04 when §25 measured it: the machine's state, not the code.

## 27. Stutter while turning: frame pacing, and a frame cap

Reported: turning on the spot (A held) at dusk, genera on, shadows ULTRA
(`flight_bench.py --flight turn --at 17.70233 26.91499 6882 -113.2 -11.6 --sun
270 0.5 --genera --shadows-quality ultra`), stutter with a passable mean and
an awful p99. RTX 3070, 2560 x 1440, a 180 Hz display.

- **Not the renderer.** Each frame synced to the GPU, offscreen: 8.8-8.9 ms
  at every heading, sun at 3 or 0.5 degrees (p99 9.6-9.9, the readback ~2 ms
  of it); facing the sun costs no more. `--trace`: the Python side flat in the
  slow frames, the excess all in `renderFrame`. No offscreen bake draws in the
  slow frames more than in the others (the light volume, the cloud maps and
  the mountains' shadow do not re-bake on a turn).
- **The presentation.** In a window the frames are 5.5 ms or 11.0 ms (median
  5.9, p95 11.0, p99 11.3): one refresh or two. The compositor shows a
  window's frames on the display's refresh whatever `sync-video` says (vsync
  on or off measured the same). At ~6.9 ms a frame, three in four make the
  5.5 ms refresh and the fourth is held for a second: uneven motion, worst
  while the whole view turns.
- **The fix: a frame cap** at a divisor of the refresh the frame rate holds
  (`WorldSettings.display.frame_cap`, `world_builder.display.FrameCap`: Panda's
  clock in its limited mode; off by default, 90 on a 180 Hz display). The same turn at 90:
  median, p95 and p99 all 11.1 ms (max 22.2), against 6.1 / 10.2 / 11.1 (max
  168) uncapped. The benchmarks run uncapped (`--frame-cap` 0 by default in
  `flight_bench.py`, `frame_profile.py`, `terrain_shots.py`).
- Other ways out: a variable-refresh display (FreeSync, G-Sync) or a
  fullscreen window the compositor leaves alone; or a frame under the refresh
  (5.5 ms here: ~1.4 ms off at this pose).

## 28. The clouds in motion: the composite's depth and the history's distance

`scripts/motion_shots.py` flies the demo from a pose with its speed rule at a
fixed 120 fps frame time, saves frames, then holds each position still until
the clouds converge: the moving frame against its converged twin, over the
clouds (lost: cloud pixels missing while moving; found: extra). 2560 x 1440,
HIGH, genera. The user's poses: stratus in mountains
(`--at 19.24143 30.08032 2093 113.1 -30`, flying forward from 2 km), descent
from 200 km (`--at 28.89450 30.39999 199852 180 -88.7`, forward).

| | stratus fwd: lost / err | stratus back | descent: lost / err |
|---|---|---|---|
| before (3015db2) | 94.4 % / 77.2 | 2.0 % / 2.72 | 50.4 % / 37.0 |
| depth no farther than the scene | 1.2 % / 2.57 | 2.0 % / 2.64 | 13.5 % / 13.2 |
| + the history's distance clamped | **0.3 % / 1.25** | | **1.6 % / 2.96** |

- **Cause**: the composite wrote the cloud's depth from the resolved distance,
  mixed over up to ~33 frames like the colour. Flying forward the clouds come
  nearer each frame, the lagged distance is too far, the depth landed behind
  the ground under them and the depth test cut them (backward the error errs
  nearer: nothing cut, the asymmetry reported). Confirmed by a composite
  writing depth 0: lost 1.1 %. The same lag moved the history from too far,
  where the clamp threw it away (the descent's small clouds).
- **Kept, cost ~0** (`cloud_bench --passes` with genera, full frame 2.07 / 4.54
  / 4.41 against 2.11 / 4.46 / 4.35 ms; `--jitter` identical to two decimals):
  the scene cut, the distance clamp, the jump limit relative to the slab's
  distance (2 %: 10 % measured the same on a boosted descent), the clear-sky
  test over the 3 x 3.
- **Grain in motion** (the user: a tower grainy moving, smooth still; flying up
  past one, `--at 20.56659 30.40000 4194 0 -8 --vertical up`). The harness's
  grain: the moving frame's fine detail (luminance against its 5 x 5 mean)
  where the converged clouds are smooth, over the converged's (1: as smooth).
  Tower up / stratus fwd / descent: err over the clouds and grain:

  | | tower | stratus | descent |
  |---|---|---|---|
  | above | 2.22, 1.47 | 1.25, 1.11 | 2.86, 1.72 |
  | fresh samples wholly the smooth mean in motion (A) | 2.24, 1.39 | 1.30, 1.06 | 3.22, 1.63 |
  | A + count kept 8 after a clamp | 2.26, 1.38 | 1.30, 1.06 | 3.20, 1.62 |
  | **A + a quarter of the clamp's floor in motion** | **2.63, 1.11** | **1.57, 1.03** | **3.56, 1.40** |
  | A + half the floor | 2.81, 1.04 | 1.57, 1.03 | 3.89, 1.30 |

  The grain was the clamp's range in motion: the 3 x 3 samples' own spread,
  nothing where they agree, so the history followed their noisy mean every
  frame (not the count: keeping 8 changed nothing). Kept: A and a quarter of
  the floor (`MOTION_FLOOR`), most of the grain gone for a little lag (extra
  cloud in the descent 5.6 to 7.2 %). Earlier, without A and measured by
  flicker alone, the quarter floor had looked not worth its lag.
- **The user still saw grain; more pixels in motion** (asked for). A 2 x 2
  block while moving (4 x 2 still; `CloudSettings.march_refresh_moving`,
  `march.MOVING_BLOCKS`): tower up err 2.72, grain **1.31** (worse than 1.11
  at 4 x 2), stratus 1.51 / 1.06, descent 3.42 / 1.62. Each fresh sample is
  as noisy, and the 3 x 3 the resolve smooths over is half as wide: no gain.
  Left opt-in (off), for the user's own flights. Not the light volume's or the
  step boundaries' jitter either (both off: tower grain 1.18).
- **The resolve's spread wider in motion** (`STATS_REACH_MOVING` 1.5 samples
  against 0.9): tower 2.69 / 1.09, stratus 1.62 / 1.03, descent 3.68 / 1.36.
  Kept. Over the user's own range (4 to 8 km, 84 frames at 120 fps), original
  against now: grain 1.45 against **0.99** at every sample (0.97-1.01), error
  over the clouds 1.68 against 1.70: by this measure as smooth moving as
  still.
- **What the user still saw: dark specks** on a tower's silhouette and a far
  small tower, blocks of the march's size (their screenshot,
  `--at 21.8847 30.40000 4559 0 -7 --vertical up`). The harness's speck: a
  cloud pixel more than 10 levels off its converged twin. 2.70 % of the cloud,
  and 2.43-3.18 % with each resolve change of this section undone, 2.49 % with
  the original resolve: not the resolve. With the shadow maps' light instead
  of the light volume (`--cloud-debug 512`) 0.74 %: the volume's reads. Its
  read jitter at none 5.30 %, a quarter of a texel 5.01 %, half (as built)
  2.70 %, **one 0.94 %**, one and a half 1.04 %: the coarse texels of a far
  tower made dark samples, which the jitter spreads and the history averages
  when still. Kept at a texel (`LIGHT_JITTER`): specks 1.07 %, error over the
  clouds 2.31 to 1.78; the grid stays gone (`in_clouds`). The rest (dark
  blocks on silhouettes) is there with the maps' light too.
- **Still seen: specks on a far tower's shaded side** (the user's second
  screenshot, `--at 22.4116 30.4 3356 0 -6 --vertical up`, 2 samples): 1.39 %,
  0.68 % with the maps' light. Not the jitter's draw shared along a ray (a new
  draw each step: 1.40 %), not the far path (local steps everywhere: 1.05 %
  against 1.02 on one sample), barely the sky's reach (off: 0.92 %). The bake
  samples the field at each voxel's centre: far out a feature a texel across
  is one deep voxel among shallow ones, and a jittered read across it a dark
  sample. **Smoothed** once a bake is whole (a [1, 2, 1] tent along the three
  axes, `cloud_light_smooth.frag`, 12 bilinear reads a texel over the
  2048 x 1024 atlas, one frame a bake): specks 1.39 to **1.25 %**, error over
  the clouds 1.66 to 1.42, the tower clean in the shots (the rest on the deck's
  edges, there with the maps' light too); at the first pose specks 1.07 to
  **0.71 %**, error 1.78 to 1.40. With the smoothing the jitter's reach no
  longer matters (a texel 1.25 %, half 1.28, a quarter 1.28): kept at a texel.
- **Grain on grey clouds in motion after the base's fade** (clouds.md
  "Lighting", `DIFFUSE_FADE`; the user's screenshot, `--at 29.7159 29.8232
  2067 -175 4`, forward, 2 samples). Error over the clouds / specks: without
  the fade (`--cloud-debug 2048`) 1.34 / 0.20 %, with it (0.2) 1.55 / 0.38 %,
  at 0.1 1.46 / 0.30 %, a uniform 0.3 instead 1.80 / 0.55 %. The fade itself
  is not noisy (its up read unjittered: 0.39 %; the sky's reach by the ramp:
  0.35 %; in motion wholly the samples' smooth mean: 0.38 %): darker cloud
  shows the march's own sampling noise, which the fill washed out. Kept: the
  volume reads' jitter **moved on at each sample along the ray** (R3), not one
  draw for the whole ray: 1.41 / 0.36 % (1.18 / 0.19 % without the fade).
  Open: the sun term's own noise (more local steps, a smoother read).
- **Not built**: depth-aware (bilateral) reconstruction and exact-pixel
  history: no edge halo seen in converged shots, the motion errors already
  near converged.
- A boosted descent into the slab (5x, ~10 km a frame at 100 fps) still ghosts
  at 9-12 km: 27-52 % extra cloud, clouds passed kept by the history.

## 29. Bands on a tower's face: the steps' lengthening

The user's poses, reproduced only with their start (`--start 29.7159
29.8232`: the genera's towers are laid out around it; `motion_shots.py` and
`frame_profile.py` had ignored `--start`, and `motion_shots.py` took the sun
from the level's reference). 2560 x 1440, HIGH, march.

- **What was seen**: settled, bands and contours across a cumulonimbus's
  face, strongest behind a thin veil of cumulus
  (`--at 31.60402 28.72949 2438 -24.5 6.3`), and on the tower at
  `--at 29.74164 29.82320 2358 0 -8`.
- **Attribution** (settled shots with one input frozen at a time): the
  samples' jitter and the steps' boundaries frozen, strong contour bands; the
  light volume's jitter frozen or the shadow maps' light instead, the bands
  stay; the noise volume as 32-bit float instead of 8-bit, no change. The
  steps' grid, then. Without the steps' lengthening by the light already
  spent (1.5 times the share lost), frozen gives regular bands (the grid
  alone) and the jitter averages them away: settled, **the bands are gone**.
  With it, a step's length depended on what the samples before it found, the
  grid moved with the cloud, and the visits' average kept its contours (a
  veil's spent light lengthened every step behind it).
- **Cost** (`cloud_bench --passes`, genera poses, the full clouds' ms): with
  the lengthening against without, within 0.06 ms at the convective poses
  (between towers 4.24 / 4.30, under the anvil 5.06 / 5.07); over a stratus
  deck **+0.36 ms** (above 3.58 / 3.94, below 1.82 / 2.18). Kept: without.
- **In motion** (`motion_shots.py`, forward, 2 samples, err over the clouds,
  grain, specks): the tower 4.18, 1.24, 13.0 % against 4.10, 1.18, 12.9 %;
  the veil 4.97, 1.01, 17.0 % against 4.97, 0.96, 17.1 %. The specks in motion
  (blocky edges where clouds overlap, grain) are another matter, still open.
- **Tried and dropped**:
  - re-marching a step that would take much of the pixel's light, in
    sub-steps of a fifth of it each: five effective samples on a dense
    cloud's face, but the bands stayed, and backing up into the step before
    when it found air ran rays out of steps (the tower turned transparent);
  - a depth-aware resolve at depth steps (a pixel's history moved by one of
    the two clouds' distances, the one where the history agrees, and the
    clamp from that cloud's samples): no change in the specks (13.0 %), a
    little more grain. Read back in motion, the history on depth steps is
    kept as anywhere else (this frame's weight 3 %, the clamp moving it by
    nothing): there was no rejection to correct.

## 30. Grain and blocks on clouds in motion: the resolve's window and history

The user's poses with their start (`--start 29.7159 29.8232`): the tower
`--at 29.74164 29.82320 2358 0 -8`, the veil `--at 31.60402 28.72949 2438
-24.5 6.3`; flown forward by the demo's speed rule (a fixed 120 fps: ~19 m a
frame at 2.3 km); 2560 x 1440, HIGH (4 x 2). Measured on the resolve's own
output, read back (the premultiplied cloud over the bare scene): moving
against converged at each sample's pose, the cloud layer alone (`motion_shots`'
mask also takes in the sea's reflections and shadows), with the light
volume's and the shadow maps' bakes frozen from the flight's start. Unfrozen,
a bake started mid-flight landed while the twin settled, lit otherwise (up to
25 levels on the anvil's shaded base).

- **What `motion_shots`' 13 % specks were**: mostly a smooth bias (moving
  brighter on the shaded cloud, the anvil's base and the tower under it; the
  error's autocorrelation 0.95 eight pixels away), gone with the history off
  (fresh samples alone: no bias). The history lagging: the shaded base, seen
  at a grazing angle from inside the slab, changes fast as the camera flies
  (lumps 25 km away uncover base 34 km away: those pixels' converged look
  186 to 149 levels over 36 frames), and ~33 frames of history trail it.
- **What the user saw**: in the moving frame a mosaic of the block's cells
  (4 x 2 rectangles; the stored distance too, its runs 4, 8, 12 pixels long)
  and dark specks, over that shaded cloud. Without the clamp: none, a smooth
  smear instead (the lag twice as large). The clamp drew both. Its box (mean
  +- 1.25 sigma of the 3 x 3 samples about the nearest one, a Gaussian of 1.5
  samples in motion) jumped at each cell's edge, a quarter of its weight
  swapped, and where it cut the lagging history it printed the jumps. And a
  box from a few noisy samples (a sample's spread ~13 levels there: chiefly
  its place within its long step) let the lag through where it was wide and
  cut it where it happened to be narrow: grain (the dark specks clamped 4-5
  times as often as the rest).
- **Elsewhere** (a literature review): Unreal, Unity and Frostbite reproject
  clouds by the same transmittance-weighted distance; Epic's help for
  `r.VolumetricRenderTarget.MinimumDistanceKmToEnableReprojection` names this
  failure ("imperfect approximation of cloud depth as a single front surface,
  especially visible when flying through the cloud layer"). None fixes the
  depth: they shorten the history (Unreal's cloud buffer replaces a pixel
  once a cycle, its docs recommend that mode for flying through clouds;
  Guerrilla's Nubis does not amortize near clouds over frames). Karis
  (SIGGRAPH 2014): a min/max box "results in 3x3 box artifacts", like low
  resolution pixels.
- **Kept**: the statistics' window seamless (the 4 x 4 samples about the
  pixel weighted by a radial bump, (1 - (d / 2)^2)^2, nothing from two
  samples away: a sample enters and leaves at no weight), and in motion each
  frame at least about a cycle of the block's share (`MOVING_WEIGHTS`: 1/8 at
  4 x 2, 1/16 at 4 x 4, 1/4 at 2 x 2 and 1 x 1; still, as before).

  | | specks | err | smooth err | fine > 5 levels |
  |---|---|---|---|---|
  | tower, before | 12.9 % | 4.03 | 3.6 / 3.9 | 0.82 / 1.48 % |
  | window alone | 12.9 % | 4.01 | 3.6 / 3.9 | 0.57 / 1.11 % (blocks gone) |
  | weight 1/8 alone | 7.0 % | 2.87 | 2.5 / 2.7 | 0.47 / 0.92 % (blocks stay) |
  | **both** | **6.8 %** | **2.80** | 2.4 / 2.6 | **0.33 / 0.71 %** |
  | veil, before / both | 17.0 / **6.4 %** | 4.93 / **3.11** | | |

  The weight's trade (with the window, the tower): 0.08 fine 0.70 %, 0.15
  0.60 %, 0.25 1.02 % (the samples' noise past it); the moving frame no finer
  than the converged one at 1/8 (0.63-0.67 against 0.68-0.73).
- **The references** (`motion_shots`, before and after: error over the
  clouds, specks, grain): the tower rising 1.57 / 1.09 % / 0.93 to 1.21 /
  0.24 % / 1.07; the stratus forward 1.39 / 0.16 % / 1.07 to 0.89 / 0.02 % /
  1.11; the descent 4.63 / 13.2 % / 1.74 to 3.45 / 6.3 % / 1.86 (extra cloud
  6.1 to 6.9 %).
- **Cost** (`cloud_bench --passes`, genera, the clouds' ms, two runs each):
  +0.05 to +0.13 ms (far 2.09 to 2.15, under the anvil 5.02 to 5.11, a stratus
  deck from above 3.92 to 4.05): ~12 samples and their distances against 9,
  the four nearest read once with the window. A product of two axes' bumps
  instead, all 16: +0.16 to +0.20 ms. Still, the window changes nothing
  (`cloud_bench --stability 30`, genera, 1600 x 900: spread, p99 and grid
  the same at every pose, p99 a little lower at three: 3.6 to 3.3, 3.8 to
  3.4, 2.7 to 2.4).
- **Tried and dropped**: re-marching a step that would take much of the
  light (sub-steps of a fifth of it): noisier on the anvil, whose rays spend
  ~125 of their 136 steps before it; choosing the history's distance at depth
  steps (the near or far cloud's, by where the history agrees), or the front
  distance (where the opacity passes 0.2): no change (the history on depth
  steps is not rejected: this frame's weight 3 %, the clamp still); throwing
  the history away when its distance disagrees with the samples' by 20 %:
  specks 12.9 to 10.2 %, left out; four times the steps: 11.3 %, the blocks
  stay; no clamp: the lag doubles; motion taken as still: worse.
- **Open**: from inside the convective slab, rays toward an anvil 30 km away
  spend 89-95 % of their steps in clear air, 5-13 in it (RENDERING_PLAN.md's
  lead: skipping where the weather says no cloud can be, §31: it clears
  under a third of those steps there); and the light volume
  re-baked mid-flight (a descent changes its reach by 3 %) swaps a differently
  lit volume in at once (BACKLOG.md).

## 31. Skipping clear air by the weather: measured, not built

The lead of §30's open item: a step whose weather (its shift, convective depth
and anvil spread, read every step with genera) leaves no cloud at its height
even with every octave, the cell octave and the billows at their most needs no
noise, and a run of them could be crossed in one step. Probed in the march
(2026-11-09), `terrain_shots --at`, genera, HIGH, 1600 x 900, the user's
`--start 29.7159 29.8232`:

| pose | steps in clear air | of them, cleared by the weather |
|---|---|---|
| tower (`29.74164 29.82320 2358 0 -8`) | 90 % | 18 % |
| veil (`31.60402 28.72949 2438 -24.5 6.3`) | 75 % | 23 % |
| stripes (`22.46569 30.31014 2831 0 -1`) | 92 % | 29 % |
| grain (`29.54261 29.82320 4912 0 -8.2`) | 99 % | 89 % |

The bound held (no step it cleared found cloud, the far coverage's blend
aside). The clear air at the low poses is between fair-weather cumulus whose
weather allows cloud almost everywhere: only the noise tells it clear. The
ceiling of the time saved, a cleared step taken as eight (unsafe, cloud
jumped), frame ms, two runs each: tower 8.05 / 8.48 to 9.25 / 8.61, veil
7.14 / 7.48 to 7.21 / 7.35, stripes 8.24 / 8.08 to 7.95 / 8.21 (no gain: the
rays then reach and shade farther cloud), grain 6.79 / 7.02 to 5.56 / 5.65
(-1.3 ms, above the cumulus tops). Not built at the low poses' expense; worth
it above the convective tops only, where the weather's local top clears most
of the ray.

## 32. The frame again, per part on the GPU (2026-11-09)

At 2560 x 1440, HIGH, genera (now the default), the march, the user's
`--start 29.7159 29.8232`, after the light volume, god rays and §28-30.

**How.** PStats with `pstats-gpu-timing 1` (Panda's GPU timer queries) into
`text-stats`, the demo settled at a pose, then segments of 150 frames each
with one part off (frame_profile.py's parts, a terrain debug view, or the
terrain drawn with its depth-only fragment stage); a part's cost is the
whole GPU frame's drop. Not the passes' own timers: NVIDIA writes a
timestamp when the commands reach it, so a short pass's time leaks into the
next collector ("Set State" on the GPU, 0.7-1.4 ms, follows the terrain's
draws, 0.2 without them). Lessons kept:

- Offscreen and free-running, nothing holds the CPU back: 4.3 ms a frame at
  `ground` is the CPU alone. Windowed, the same pose takes 6.85 ms, the GPU
  frame (7.0 under the timers); the GPU is at 100 % throughout at full clock
  (`nvidia-smi dmon`), and `auto-flip` or a threaded pipeline (`Cull/Draw`,
  `/Draw`) change nothing: **the frame is GPU-bound**, every GPU millisecond
  counts.
- At 1280 x 720 the CPU is the limit (~4.4-5 ms), the GPU waits and the
  timers count its waits: no use there.
- The p95 at still poses (16-18 ms against medians of 9-11 in frame_profile)
  was the demo's HUD: a 6 ms stutter every 16 frames, fixed (CHANGELOG).

**The GPU frame and what each part takes off it, ms:**

| pose | GPU | clouds | terrain | of it: shading / geometry | sea refl. | cloud shadows on the ground | textures |
|---|---|---|---|---|---|---|---|
| ground | 7.0 | 2.6 | 4.1 | 2.1 / 2.0 | 1.1 | 0.8 | 1.1 |
| coast | 7.0 | 3.2 | 3.0 | 2.1 / 0.9 | 0.9 | 0.9 | 0.1 |
| open sea | 4.9 | 2.4 | 1.9 | (sea shading ~0.9) | 0.45 | 0.45 | - |
| tower (`29.74164 29.82320 2358 0 -8`) | 9.2 | 6.1 | 2.5 | 1.9 / 0.6 | 0.8 | 0.8 | 0.1 |

- **Clouds**: the march 1.1 (ground, open sea), 2.1 (coast), 4.2-4.6 (tower,
  veil `31.60402 28.72949 2438 -24.5 6.3`); the two resolves 0.3-0.4; the
  rest their depth passes, composite and cirrus (0.1-0.4).
- **Terrain**: its fragment stage (main view and reflection) ~2 ms: the
  layered textures 1.1 at ground, the clouds' shadow (`cloudShade`: maps and
  weather per pixel, both families) 0.8-0.9 everywhere, the air
  (`applyAtmospheres`, `atmoSunlight`) 0.4, the mountains', objects' and
  rings' shadows 0.4; the near sea's shading ~0.9 at sea. Its geometry, drawn
  by five passes (the near and far ranges, the sea's reflection, the clouds'
  two depth passes; ~3.4 M triangles, ~420 draws a frame), 0.6-2.0. Not
  overdraw (front to back already) nor the resolution (the same at 720p
  shaded flat); `split_factor` 1.25 instead of 2 takes 30 % of the triangles
  and 0.9 ms (1.5: 0.3).
- **Others**: the sky 0.2-0.3, the cirrus 0.1-0.4, god rays 0.2-0.4, the
  sky-view and aerial tables save 0.4 and 1.2-1.4 against their marches.
- **The CPU**: 3.5-4.5 ms a frame (the demo's update 1.6-2.5, cull 0.7, draw
  submission ~2); not the limit at 1440p, but the floor once the GPU is down
  to ~4.5 ms. A threaded `Cull/Draw` pipeline takes it to 1.9 ms offscreen
  (the App alone), unmeasured for correctness.

## 33. The clouds' shadow on the ground from one pass

§32's first lever: the terrain's and the sea's `cloudShade` (0.8-0.9 ms at
every pose). Split by switching its parts off (GPU frame, ms): the march where
the maps miss costs nothing measurable; the stratus family 0.3-0.45; reading
the near map first and the far one only where the near does not hold the
point 0.1-0.15. The lookup itself is the cost, run for every pixel of the 2 x
2 quads of the ground's small triangles. Now a pass at the depth passes'
resolution computes it once per texel from the scene the march's depth passes
drew, and the ground reads it back by distance (shadows.md, "The clouds'
shadow on the view's ground"). GPU frame, per pixel against the pass (the
same run, 2560 x 1440, HIGH, genera, `--start 29.7159 29.8232`):

| pose | per pixel | pass | saved |
|---|---|---|---|
| ground | 7.45 | 7.01 | 0.44 |
| coast | 7.56 | 6.85 | 0.70 |
| open sea | 5.20 | 4.84 | 0.36 |
| tower (`29.74164 29.82320 2358 0 -8`) | 9.26 | 8.83 | 0.43 |

What remains of the 0.8-0.9: the pass, the four fetches, and the sea's
reflection, still per pixel. The shade alone (terrain debug view 6, clouds
hidden, 1600 x 900): the same but at far shadows' edges near the horizon (a
pixel: half the resolution), over 2 levels on 1.1-2.2 % of pixels.

## 34. The terrain's geometry: a coarse mesh for the passes that need no detail

§32 put the terrain's geometry at 0.6-2.0 ms (its fragment stage emptied in
the main view and the reflection: the GPU frame against the terrain hidden).
Hidden from one camera at a time, that empty-shaded run, ms off the GPU frame:

| pose | all of it | the clouds' depth passes | the reflection | main, far | main, near |
|---|---|---|---|---|---|
| ground | 2.0 | 0.75 | 0.55 | 0.57 | 0.36 |
| coast | 0.85 | 0.41 | 0.22 | 0.14 | ~0 |
| tower | 0.57 | 0.34 | 0.13 | 0.09 | ~0 |

(The depth passes' share includes what the march and the ground shadow pass
change without the ground's depth.) The depth passes draw as many vertices as
the view, the reflection about as many again: ~10 M indices a frame at
`ground`, a third each. Now each chunk has a coarse mesh over its own vertices
(every other one: a quarter of the triangles; terrain.md, "LOD"), which those
passes draw instead. Same run, fine mesh everywhere against the coarse one in
those passes (GPU frame, ms):

| pose | fine everywhere | coarse passes | indices a frame |
|---|---|---|---|
| ground | 6.65 | 6.34 | 10.0 M to 5.7 M |
| coast | 6.34 | 6.27 | 8.3 M to 4.8 M |
| open sea | 4.55 | 4.55 | 3.7 M to 2.8 M |
| tower | 8.48 | 8.41 | 6.0 M to 3.9 M |

Less than the vertex counts promised: what those passes cost was only partly
their vertices. The CPU: +0.03 to 0.11 ms a frame (offscreen, free-running:
4.10 to 4.13-4.21 at `ground`), a node more per chunk to cull. The look: the
reflection differs on 0.18 % of pixels at `coast` (two shots of one: 0.08 %),
along the shore; the clouds against the hills at the tower and veil poses
within two shots' own noise (1.3 % against 1.7 %, 2.7 % against 3.8 % over 2
levels). What remains of the terrain's geometry is the view's own (0.4-0.9 ms
at `ground`), at its level of detail: §32's `split_factor` 1.25 took 0.9 ms
and 30 % of the triangles.

## 35. The march at the user's tower pose: where its 4.5 ms go

2560 x 1440, HIGH, genera, `--start 29.7159 29.8232`, GPU frame (PStats GPU
timers, segments of one run): what each switch takes off the march pass.

| switched off | tower (`29.74164 29.82320 2358 0 -8`) | veil (`31.60402 28.72949 2438 -24.5 6.3`) | coast |
|---|---|---|---|
| (the march) | 4.6 | 4.2 | 2.1 |
| lighting (`--cloud-debug 256`) | 1.0 | 0.95 | 0.2 |
| the sun's depth (1) | 0.85 | 0.8 | 0.2 |
| billows (32) | 0.75 | 0.5 | 0.07 |
| two octaves only (4) | 0.4 | - | 0.15 |
| half the step budget (32) | 1.75 | 1.8 | 0.7 |
| half the near range's budget only | 1.16 | 1.25 | 0.06 |
| half the far range's budget only | 0.51 | 0.50 | 0.67 |

(`in_clouds`: 1.05 and 0.54.) From inside the slab the first 2 km cost twice
the 28 beyond: each range has 64 steps, the near one needs 100-170 at its
shortest step (~30 m as stretched), and there every cloudy step takes the
whole detail (billows, the fine octaves, the sun march's two local steps).

**Tried and dropped (no change, exact):** the billows and the fine octaves
skipped where the column is whole however deep the billows carve (a bound:
1.47 of their window); the light volume read once, not twice, where a sample
has no local steps (its sun read and its sky read at the same point). Taking
work out of the loop's body without taking iterations away buys nothing:
the time follows the iterations, the cloudy ones dear.

**A trade, not taken:** the near range's budget halved (32): settled stills
within two shots' own noise (tower 3.2 % against 2.6 % of pixels over 2
levels, veil 4.9 against 4.4, in_clouds 0.6 against 0.7); in motion
(`motion_shots`, tower, forward) error 2.36 to 2.41, grain 1.23 to 1.27,
specks 3.79 to 3.95 %.

## 36. The far forest: Bruneton's shader-map (VEGETATION_PLAN.md V2, 2026-11-12)

`scripts/vegetation_bench.py --ab --frames 480 --rounds 8` on the tiny planet, RTX 3070, 2560 x 1440, HIGH,
with the trial's instanced trees off (`vegetation.tree_range=0`: the far forest alone, everywhere;
[vegetation](vegetation.md)):

| Version | forest_low | mixed_mid | forest_dusk | high |
|---|---|---|---|---|
| Tables looked up per pixel (float32 3D texture) | +0.64 ms | +0.52 ms | +0.68 ms | |
| The same, 16-bit texels and `textureLod` | +0.54 ms | +0.23 ms | | |
| The shader-map's body skipped (forest floor and split ground light only) | +0.00 ms | +0.10 ms | | |
| **Shares looked up per vertex** (`terrain.vert`, `forest_table.glsl`), radiance per pixel | **+0.15 ms** | **+0.19 ms** | **+0.16 ms** | -0.01 ms |

The fetches were not the cost: the shader-map's arithmetic in an already large fragment shader was. The
angles and densities vary slowly over the ground, so the table lookups moved to the vertex stage (1.1 M
vertices against 3.7 M pixels); V2's share was +0.15 ms.

The whole stack (the trial's instanced trees plus the far forest, default settings) costs +2.6 to +2.7 ms
over forest and +4.8 ms among the trees (forest_edge), against the trial's +0.9-1.0 and +2.5 ms: V1's denser
forest (~420 conifers per hectare at full density) gives the trial's point-sprite impostors 425 000 trees at
forest_low instead of about 200 000. That layer is part V3's to replace.

The ray-marched canopy trial was then removed (it was off by default: no change to these numbers). With the
instanced trees, the vegetation on against off (default `--ab`): forest_edge +4.23, forest_low +2.50,
mixed_mid +0.79, high +0.01, desert +0.53, forest_dusk +2.38 ms.

## 37. Cloud genera baseline (2026-11-15)

**Windowed and offscreen rows are not comparable.** The rows up to Task 17
were timed in a window (`terrain_shots.py` without `--offscreen`); from Task
18 on the desktop throttled windowed runs to 1 s frames, so they were timed
offscreen (`--offscreen`), which measures about 1.5 ms less for the same
tree. Each table below says which it is; compare a row only with rows of the
same kind. [The phase 5 summary](#phase-5-summary-offscreen) is the current
state.

**Windowed.** Before the genera work
(docs/superpowers/plans/2026-11-15-cloud-genera.md), from the user's start
(`terrain_shots.py --start 29.7159 29.8232`), HIGH, 2560 x 1440, RTX 3070,
the raymarch, the mean of 60 frames once settled (terrain_shots prints no
percentile):

| Pose | Frame | FPS |
|---|---|---|
| `genera_cb` (the cumulonimbus 40 km north) | 12.57 ms | 80 |
| `genera_congestus` (north-west) | 12.74 ms | 78 |
| `cirrus_overhead` (75 degrees up) | 8.21 ms | 122 |
| `cirrus_grazing` (4 degrees up) | 12.50 ms | 80 |

At these poses the frame is already about twice the 160 FPS target (6.25 ms)
before any genus is added: the later phases are measured against these rows
(no regression) as well as against the target.

After the congestus and anvil changes and the billboards' removal (phases 1
and 2), the same poses (windowed):

| Pose | Frame | Against the baseline |
|---|---|---|
| `genera_cb` | 13.77 ms | +1.20 ms |
| `genera_congestus` | 14.01 ms | +1.27 ms |
| `cirrus_overhead` | 8.07 ms | -0.14 ms |
| `cirrus_grazing` | 13.51 ms | +1.01 ms |

The removal costs nothing (the march was already the renderer). The extra
millisecond where the low clouds are in view is more cloud to march (the
congestus features at coverage 0.65, not 0.45, and a cell octave twice as
strong gather larger masses) and the anvil's and its shelf's low-frequency
octaves, two more noise fetches where the anvil weight or the shelf is
non-zero, with no early-out there (clouds.md, "The anvil is smooth").

**Phase 3 (union march).** One march of all the genera over the sky bands,
one light volume and one map pair (clouds.md, "Genera"). Windowed, 2560 x
1440, HIGH, the medians of interleaved runs of the tree before and after (run to run
±0.8 ms):

| Pose | Before | Union march |
|---|---|---|
| `genera_cb` | 13.10 ms | 12.84 ms |
| `genera_congestus` | 13.03 ms | 12.24 ms |

`cloud_bench.py --genera` between the towers: the clouds cost 0.71 ms, within
the 0.58-0.84 ms the tree before measured. Every genus keeping all its
`octave_bands` (the two marches had halved them) costs about +0.35 ms, which
the band of one genus's own sample loop (no genus loop) and the skipped
genera at zero coverage take back.

The showcase (`demo_genera.py`, phase 4), the same settings (windowed), from 1 km over
the start: `genus_congestus` 9.39 ms, `genus_cumulonimbus` 9.72 ms,
`genus_stratus` (from the ground, the terrain in view) 12.42 ms: above the
showcase's 60 FPS.

**Phase 5, Task 16 (the stratus on the recipe, the stratocumulus).** The
demo now compiles the march's recipe variant (`cloud_march_recipes.frag`:
its stratus is a recipe genus). Windowed, interleaved runs of the tree
before and after, 2560 x 1440, HIGH, the means of 60 frames (each run's first pose
dropped: 0.5-1.3 ms slow after idle):

| Pose | Before | After | |
|---|---|---|---|
| `genera_cb` | 12.36 ms | 12.43 ms | +0.07 ms |
| `genera_congestus` | 12.69 ms | 12.67 ms | -0.02 ms |

Task 15 predicted +0.2 ms for the variant; it is within the noise (±0.15
ms) here, where the stratus deck is out of view. The stratocumulus, a genus
of the default's with no feature of its own, first cost +0.65 ms
(`genera_cb` 13.0 ms): it shares the stratus's sky band, and a band of two
genera takes the generic genus loop, not the band's own (Phase 3's ruling);
the same with its slab made the stratus's (13.1 ms), so the band's
thickness was not it, and skipping a recipe genus's bake steps where its
coverage is 0 changed nothing (the bakes were not it). The march now takes
only the genera holding cloud somewhere (clouds.md, "An empty genus is not
marched"). Each genus added to a shared band costs about this much where
the band is in view: Tasks 17-18 (Ns, As, Ac) should keep their slabs
apart where they can.

The showcase's southern sheets from under them (`terrain_shots.py
--showcase`, 2560 x 1440, windowed): `genus_stratus` 8.93 ms, `genus_stratocumulus`
10.74 ms (St and Sc share a band there: the genus loop).

**Phase 5, Task 17 (nimbostratus, altostratus).** The default's genera now
list both, with no feature: the demo marches the convective clouds and the
stratus alone, its shaders, uniforms and sky bands as before (the bands
change only where a slab bridges two groups). Windowed, 2560 x 1440, HIGH, the means
of 60 frames, three interleaved runs each: `genera_cb` 12.07, 12.00, 11.99
ms, `genera_congestus` 12.24, 12.22, 12.28 ms (Task 16, another session:
12.43 and 12.67); the 1600 x 900 shots of `genera_cb`, `genera_congestus`
and `clouds_noon` are at the noise floor against before the task (mean
difference 0.48, 0.28, 0.04 levels; p99 6, 4, 1).

The showcase (`terrain_shots.py --showcase`), 2560 x 1440, windowed:

| Pose | Task 16 | Task 17 | |
|---|---|---|---|
| `genus_nimbostratus` | | 10.91, 10.98 ms | |
| `genus_altostratus` | | 10.65, 10.70 ms | |
| `genus_stratus` | 8.93 ms | 9.55 ms | +0.6 ms |
| `genus_stratocumulus` | 10.74 ms | 11.72 ms | +1.0 ms |

The low sheets' band now holds the nimbostratus too (three genera in the
genus loop), and the convective band the nimbostratus and the altostratus.
Merged into one 9.9 km band (`march.sky_bands` before the bridge split:
clouds.md, "The nimbostratus") the cumulus poses cost +1.1-1.2 ms at 1600 x
900 and the low sheets lost their light-volume slices; split, the cumulus
poses are +1.0 ms there. All well under 16.6 ms.

**Phase 5, Task 18 (altocumulus; the opaque cutoff eased).** The default's
genera list the altocumulus with no feature (cube B's channel 0, unused
elsewhere): the demo does not march it. The eased cutoff
(`march.opaque_residual`) is a few instructions a pixel, after the march.
**Offscreen** (`--offscreen`: the desktop throttled windowed runs to 1 s
frames this session, so these are not comparable with the windowed rows
above), 2560 x 1440, HIGH, the means of 60 frames, three interleaved runs
of the tree before and after:

| Pose | Before | After | |
|---|---|---|---|
| `genera_cb` | 10.53, 10.48, 10.55 ms | 10.58, 10.51, 10.53 ms | +0.02 ms |
| `genera_congestus` | 10.46, 10.49, 10.50 ms | 10.51, 10.53, 10.49 ms | +0.03 ms |

Within the noise (±0.05 ms between runs). The 1600 x 900 shots of
`genera_cb`, `genera_congestus` and `clouds_noon` against before: mean
difference 0.40, 0.26, 0.04 levels, p99 5, 3, 1 (before against itself:
0.47, 0.34, 0.05).

The showcase, offscreen, 2560 x 1440, one run each:

| Pose | Before | After | |
|---|---|---|---|
| `genus_altocumulus` | | 10.00 ms | |
| `genus_altostratus` | 9.74 ms | 10.10 ms | +0.36 ms |
| `genus_nimbostratus` | 9.75 ms | 9.93 ms | +0.18 ms |
| `genus_stratus` | 8.51 ms | 8.63 ms | +0.12 ms |
| `genus_stratocumulus` | 10.25 ms | 10.46 ms | +0.21 ms |
| `genus_humilis` | 12.20 ms | 12.55 ms | +0.35 ms |
| `genus_mediocris` | 12.05 ms | 12.44 ms | +0.39 ms |
| `genus_congestus` | 11.92 ms | 12.31 ms | +0.39 ms |
| `genus_cumulonimbus` | 12.11 ms | 12.51 ms | +0.40 ms |

The altocumulus sits inside the convective band (with the nimbostratus
and the altostratus): one more genus in its genus loop, +0.35-0.4 ms where
that band is in view (Task 16's estimate was 0.6 ms a genus). All well
under 16.6 ms.

### Phase 5 summary (offscreen)

The end of phase 5 (Task 19: the recipe genera St, Sc, Ns, As and Ac, the
showcase's two rows). **Offscreen** (`--offscreen`), 2560 x 1440, HIGH, RTX
3070, from the user's start (`--start 29.7159 29.8232`), the means of 60
frames once settled, in one session: the demo's poses and the showcase's
(`--showcase`) run twice, interleaved, each run's first pose dropped (a
throwaway `ground`). The two runs differ by 0.06 ms at most.

| Pose | Run 1 | Run 2 | FPS |
|---|---|---|---|
| `genera_cb` | 10.50 ms | 10.52 ms | 95 |
| `genera_congestus` | 10.48 ms | 10.52 ms | 95 |
| `clouds_noon` | 9.39 ms | 9.41 ms | 106 |
| `genus_humilis` (showcase) | 12.45 ms | 12.46 ms | 80 |
| `genus_mediocris` | 12.42 ms | 12.44 ms | 80 |
| `genus_congestus` | 12.22 ms | 12.27 ms | 82 |
| `genus_cumulonimbus` | 12.41 ms | 12.46 ms | 80 |
| `genus_stratus` | 8.58 ms | 8.60 ms | 116 |
| `genus_stratocumulus` | 10.39 ms | 10.43 ms | 96 |
| `genus_nimbostratus` | 9.93 ms | 9.93 ms | 101 |
| `genus_altostratus` | 10.04 ms | 10.09 ms | 99 |
| `genus_altocumulus` | 10.02 ms | 10.07 ms | 99 |

- **The showcase** (>60 FPS, 16.6 ms): met at every pose, 12.5 ms at
  worst (the cumulus row: the convective band's genus loop holds Ns, As
  and Ac too), about 14 ms windowed.
- **demo_terrain** (>160 FPS, 6.25 ms): not met. 10.5 ms offscreen at the
  towers, about 12 ms windowed: back at the pre-project baseline (12.57
  ms, 80 FPS, windowed) after phases 1-2's +1.2 ms, and about 1.7 times
  the target. The gap predates the genera: the march alone took about 4.5
  ms at a tower pose before them (§35), the rest of the frame is the
  terrain's, the sky's and the passes' (§32).
- **No regression in phase 5.** Task 18's offscreen rows (`genera_cb`
  10.53 ms, `genera_congestus` 10.51 ms) and these agree within 0.03 ms.
  Against Task 15's tree (Task 16's "Before", windowed: 12.36 and 12.69
  ms; less the ~1.5 ms offscreen offset, about 10.9 and 11.2 ms) phase 5
  is 0.4-0.7 ms faster at these poses: the default's empty genera are not
  marched, and the demo's bands are as before. The offset is an estimate
  from one session (Task 18), so read that as "no regression", not as a
  gain.
- **The showcase against Task 18's offscreen row:** within 0.1 ms at every
  pose.

### Task 20: the high layer's thin-layer path (offscreen)

This adds the high layer's band (11-12.5 km) and its crossings, with one or
two samples, no sun march and a placeholder veil (clouds.md, "The high
layer"). These are **offscreen** (`--offscreen`) times at 2560 x 1440,
HIGH, RTX 3070, from the user's start (`--start 29.7159 29.8232`), the
means of 60 frames. Each run's first pose is dropped (`ground`).

**No high genus covered (the demo):** the march compiles the same shader
as before (`CLOUD_HIGH` off). The tree before (HEAD, exported) and after
ran interleaved, twice each:

| Pose | Before | After | |
|---|---|---|---|
| `cirrus_overhead` | 6.36, 6.35 ms | 6.30, 6.26 ms | -0.08 ms |
| `cirrus_grazing` | 10.73, 10.68 ms | 10.67, 10.67 ms | -0.04 ms |
| `genera_cb` | 10.75, 10.73 ms | 10.60, 10.65 ms | -0.12 ms |
| `genera_congestus` | 10.94, 10.63 ms | 10.59, 10.63 ms | -0.18 ms |
| `clouds_noon` | 9.46, 9.47 ms | 9.48, 9.49 ms | +0.02 ms |

The "after" times are within the noise or below it. A first, earlier pair
of runs of the tree before gave 6.30-6.31, 10.63-10.85, 10.55-10.56,
10.53-10.54 and 9.37-9.41 ms: the session drifts by about 0.2 ms. The shots
against before: mean difference 0.67-0.85 levels for the cirrus and genera
poses, 0.27-0.36 for `clouds_noon`, p99 1-8, against 0.39-0.54 before
against itself. The excess is the march's jitter on the cumulus. The sky,
where the cirrus sheet draws (its light now through `thinSlabRadiance`),
does not differ.

**The placeholder in view** (`--high-placeholder`, a cirrus feature 150 km
across over the cumulonimbus), against the same poses without it. Both ran
`--no-cirrus`, interleaved, twice each:

| Pose | Without | With | |
|---|---|---|---|
| `high_cb` | 8.30, 8.33 ms | 8.59, 8.59 ms | +0.28 ms |
| `high_overhead` | 5.98, 5.96 ms | 6.27, 6.24 ms | +0.29 ms |
| `high_grazing` | 10.98, 11.04 ms | 11.21, 11.23 ms | +0.21 ms |
| `high_above` | 6.62, 6.68 ms | 6.89, 6.91 ms | +0.25 ms |
| `genera_cb` | 10.27, 10.38 ms | 10.63, 10.64 ms | +0.31 ms |

The high path costs 0.2-0.3 ms where it covers the view. The cirrus sheet
costs about as much (`cirrus_overhead` 6.30 ms with it, 5.97 ms without).
This covers the coverage fetch, one or two noise reads, the crossing's light
(`planetCloudLight`: the air's sunlight twice) and its share of
`CLOUD_HIGH`'s code. The genera's recipes (Tasks 21-23) will add their own
noise.

### Tasks 21-22: the cirrostratus and the cirrocumulus (offscreen)

These add the cirrostratus's veil and the cirrocumulus's grains to the high
layer (clouds.md, "The high layer"). The times are **offscreen**
(`--offscreen`) at 2560 x 1440, HIGH, RTX 3070, from the user's start
(`--start 29.7159 29.8232`), the means of 60 frames. Each run's first pose
is dropped (`ground`). This session drifted by up to 1 ms between runs, more
than Task 20's.

**The normal scenes** compile the plain variant, as before (no high genus
covered). The tree before (Task 20's, copied) and after ran interleaved,
twice each:

| Pose | Before | After | |
|---|---|---|---|
| `genera_cb` | 11.56, 11.50 ms | 11.20, 11.24 ms | -0.31 ms |
| `genera_congestus` | 11.27, 11.58 ms | 11.30, 11.38 ms | -0.09 ms |
| `clouds_noon` | 11.13, 10.21 ms | 10.06, 11.30 ms | +0.01 ms |
| `cirrus_overhead` | 6.98, 6.88 ms | 6.76, 7.10 ms | 0.00 ms |
| `cirrus_grazing` | 11.96, 12.76 ms | 11.39, 12.08 ms | -0.63 ms |

All of these are within the session's noise. The shots against before give
a mean difference of 0.04-0.36 levels (p99 1-6), against 0.05-0.41 (p99
1-5) for before against itself. Against Task 20's own shots the figures are
the same.

**The placeholder cirrus** (`--high-placeholder --no-cirrus`) goes through
the reworked crossing (the coverage at the sheet point, the optics per
channel). Before against after, interleaved, twice each:

| Pose | Before | After |
|---|---|---|
| `high_overhead` | 6.78, 6.71 ms | 6.76, 6.76 ms |
| `high_grazing` | 12.36, 12.55 ms | 12.58, 12.37 ms |

It costs the same.

**The new genera in view** (`--showcase --no-cirrus`): the showcase with
its high features against the same tree with them left out (the plain
variant). It ran four times without and three times with, interleaved.
"No pattern" is a build whose cirrostratus is its coverage alone and
whose cirrocumulus is its grains' mean. That isolates the patterns'
noise from the crossing's cost.

| Pose | Without | With | No pattern |
|---|---|---|---|
| `genus_cirrostratus` | 9.83-10.17 ms (9.96) | 10.85-11.18 ms (10.97) | 10.68-11.50 ms (10.74 median) |
| `genus_cirrocumulus` | 9.90-10.43 ms (10.17) | 10.82-11.18 ms (10.97) | 10.34-10.65 ms (10.50) |

- **The cirrostratus** costs about 1.0 ms where its veil fills the whole
  view. Of that, its swells, fibres and halo are 0.1-0.2 ms. The rest is the
  high path itself: the crossing, the variant, and the light at every pixel
  of the view. That is more than the placeholder's 0.2-0.3 ms at
  `high_overhead`, where low clouds share the view.
- **The cirrocumulus** (a patch over a third of the view) costs about 0.8
  ms. Its grains are about 0.45 ms: the Worley volume's RG32F trilinear
  fetch, the slow noise and the ripple's `sin`.

A smaller Worley texture (F1 alone, R16F) would cut the grains' fetch. It
was not tried.

### Task 23: the cirrus's flow streaks (offscreen)

The times are **offscreen** (`--offscreen`) at 2560 x 1440, HIGH, RTX 3070,
from the user's start (`--start 29.7159 29.8232`), the medians of 60
frames. Each run's first pose is dropped (`ground`). This session was
quiet: repeated runs agree within 0.05-0.1 ms.

**Step 0: where the thin path's time went.** Tasks 21-22 measured about
1 ms for a cirrostratus filling the view, its patterns 0.1-0.2 ms. Timed in
one process, the poses settled once and debug bits toggled round-robin
(temporary bits: no high segments at all; `highCrossing` returning at once;
returning after the coverage fetch; everything but the composite; the
existing 256, no lighting), every variant cost the same as the full
crossing within 0.15 ms at `genus_cirrostratus`. The crossing's own work
(the bookkeeping, the coverage fetch, `planetCloudLight`,
`thinSlabRadiance`, the composite and the resolve's full path) is about
nothing. What costs is the variant itself: `CLOUD_HIGH` grew the sorted
segments from 8 to 10 and inlined `highCrossing` in the segments' loop,
which slowed the low clouds' march everywhere. The high slab's crossings
now stay out of the sorted segments, composited before and after their
loop (clouds.md, "The high layer": a ray's height is convex). Interleaved,
the tree before (Task 22's shader) against after, and the same poses with
the showcase's high features left out (the plain variant):

| Pose | Before | After | No high feature |
|---|---|---|---|
| `genus_cirrostratus` | 9.83, 9.95 ms | 9.78, 9.72 ms | 9.43 ms |
| `genus_cirrocumulus` | 9.79, 9.93 ms | 9.72, 9.70 ms | 9.49 ms |

The high path now costs about 0.3 ms over the plain variant (0.4-0.5 ms
before). Most of Tasks 21-22's "1 ms" was that session's drift.

**The normal scenes, sheet mode** (`--cirrus sheet`, the default; the
plain variant, whose code the task did not change). The tree before
(Task 22's shader) and after, interleaved, twice each:

| Pose | Before | After |
|---|---|---|
| `genera_cb` | 10.53, 10.57 ms | 10.59, 10.53 ms |
| `genera_congestus` | 10.53, 10.55 ms | 10.59, 10.53 ms |
| `clouds_noon` | 9.47, 9.48 ms | 9.43, 9.50 ms |
| `cirrus_overhead` | 6.35, 6.34 ms | 6.38, 6.35 ms |
| `cirrus_grazing` | 10.71, 10.66 ms | 10.70, 10.63 ms |

No regression.

**The weather's cirrus by the march** (`--cirrus march`) against the sheet
(`--cirrus sheet`) and neither (`--cirrus none`), interleaved, twice each
(one run's `genera_congestus` in sheet mode, 11.32 ms, an outlier):

| Pose | Sheet | March | None |
|---|---|---|---|
| `genera_cb` | 10.59, 10.59 ms | 10.43, 10.49 ms | |
| `genera_congestus` | 10.55 ms | 10.42, 10.46 ms | |
| `clouds_noon` | 9.63, 9.42 ms | 9.34, 9.29 ms | |
| `cirrus_overhead` | 6.39, 6.34 ms | 6.02, 6.03 ms | 5.81 ms |
| `cirrus_grazing` | 10.70, 10.64 ms | 10.53, 10.51 ms | |
| `cirrus_up` | 6.71, 6.71 ms | 6.57, 6.59 ms | 6.35 ms |

The march's cirrus costs about 0.2 ms over none, 0.1-0.35 ms **less** than
the sheet (which costs 0.35-0.55 ms): the target (no more than about 0.5
ms over the sheet) is met with room. Its streaks are sparse at the demo's
cover (about 0.2), and the tails' taps are skipped where the tufts are not
resolved.

**The showcase's cirrus** (`--showcase --no-cirrus`), against the same
poses with the high features left out:

| Pose | With | No high feature |
|---|---|---|
| `genus_cirrus` (the field filling the view) | 8.69, 8.72, 8.78 ms | 8.41 ms |
| `genus_cirrus_overhead` | 8.71 ms | |
| `genus_cirrus_grazing` | 8.30 ms | |

About 0.3-0.35 ms where the field fills the view: the variant's 0.25-0.3
ms plus the streaks' noise (up to 12 fetches a crossing: the wind, two
curl reads, the patches, fibres, bundles, strands and six tufts).

**The heads reworked** (fibrous, fanned: clouds.md, "The cirrus"), Task
23's tree against after, interleaved (a session drifting by ±0.4 ms):
`genus_cirrus` 8.69, 8.74, 9.41 ms before, 8.72, 9.09, 8.74 after;
`genus_cirrus_overhead` 8.69, 8.83, 8.67 before, 8.73, 8.75, 8.69 after;
`--cirrus march` `cirrus_overhead` 6.02, 5.94 before, 5.90, 5.92 after
(5.76, 5.84 with `--cirrus none`). The cost is unchanged: there is no new
fetch. A fan driven by the strands' noise (70 m) cost +0.4 ms at
`genus_cirrus_overhead` (9.77, 9.73 against 9.21, 9.37), its taps scattered
in the texture cache; the fibres' noise (180 m) costs nothing. The
stability is unchanged (mean 0.02-0.05 levels still, 0.03-0.16 after a
turn, p99 1).

**Stability.** Still, two frames 0.5 s apart (1600 x 900, the sky's
pixels): mean difference 0.00-0.05 levels, p99 0-1, at `genus_cirrus`,
`genus_cirrus_overhead`, `genus_cirrus_grazing`, and with `--cirrus
march` at `cirrus_up` and `cirrus_between`. After a turn of 1 degree in
20 frames and 40 to settle: 0.00-0.17 levels, p99 1. The cirrus is read
at the sheet point, with no jitter: nothing to shimmer.

### Task 24: the cirrus sheet deleted (offscreen)

The weather's cirrus is the march's now (`--cirrus`, the default; clouds.md,
"The high layer"), the old sheet gone. The times are **offscreen**
(`--offscreen`) at 2560 x 1440, HIGH, RTX 3070, from the user's start
(`--start 29.7159 29.8232`), the means of 60 frames. Each run's first pose
is dropped (`ground`). The tree before (HEAD, exported, `--cirrus sheet`:
the old default) against after (the default), interleaved.

**With the genera** (the demo's default), three times each:

| Pose | Sheet (before) | March (after) | |
|---|---|---|---|
| `cirrus_overhead` | 6.29, 6.27, 6.26 ms | 5.93, 6.02, 5.94 ms | -0.31 ms |
| `cirrus_grazing` | 10.64, 10.57, 10.77 ms | 10.43, 10.96, 10.45 ms | -0.19 ms (medians) |
| `cirrus_up` | 6.67, 6.66, 6.66 ms | 6.51, 6.97, 6.53 ms | -0.13 ms (medians) |
| `clouds_noon` | 9.47, 9.43, 9.46 ms | 9.24, 9.40, 9.28 ms | -0.15 ms |
| `genera_cb` | 10.68, 10.61, 10.84 ms | 10.50, 10.51, 10.97 ms | -0.17 ms (medians) |
| `genera_congestus` | 10.64, 10.58, 11.36 ms | 10.48, 10.44, 10.50 ms | -0.16 ms (medians) |

The after run with 10.96 and 6.97 ms had a CPU spike (its LOD pass 3.7 ms
against 1.7-2.4), as had the before run with 11.36.

**One cloud type** (`--no-genera`: the march's high layer of the weather's
cirrus alone, `genera.weather_cirrus`, a new path), twice each:

| Pose | Sheet (before) | March (after) | |
|---|---|---|---|
| `cirrus_overhead` | 5.40, 5.39 ms | 5.01, 4.99 ms | -0.40 ms |
| `cirrus_grazing` | 10.52, 10.53 ms | 10.41, 10.36 ms | -0.14 ms |
| `cirrus_up` | 5.93, 5.95 ms | 5.74, 5.71 ms | -0.22 ms |
| `clouds_noon` | 7.48, 7.51 ms | 7.31, 7.23 ms | -0.23 ms |

(One more after run stopped on a `MemoryError` in the demo's update; run
again, it gave the second column's numbers. Not seen before or since.)

**The showcase** (`--showcase`, no weather cirrus either side: the head
with `--cirrus none`), three times each: `genus_cirrus` 8.88, 8.80, 8.78 ms
before, 9.18, 8.80, 8.82 after; `genus_cirrus_overhead` 8.92, 8.80, 8.74
before, 8.95, 8.75, 8.75 after. The same (the first after run's 9.18 an
outlier).

The march's cirrus is 0.13-0.4 ms **cheaper** than the sheet everywhere,
as Task 23 measured. The shots: the cirrus is now the march's streaks
(mean difference 2.6-8.6 levels on the cirrus and genera poses, all in the
sky); `clouds_noon`, which shows no cirrus, 0.41-0.45 against 0.25-0.36
for before against itself; the showcase 0.9.

### Every genus in the reflection, eclipses on the march (offscreen)

The march's light takes the eclipses, mountains and rings once a pixel
(`cloudSunAndSky`), and the reflection draws one deck a covered genus.
At 2560x1440, HIGH, with the user's start, two interleaved runs, in ms:

| Pose | Before | After |
|---|---|---|
| `genera_cb` | 10.99, 11.02 | 11.07, 10.99 |
| `genera_congestus` | 11.03, 11.00 | 11.08, 11.14 |
| `clouds_noon` | 9.51, 9.79 | 9.71, 9.72 |

Within the noise. The demo's default has two covered genera (convective and
stratus), so two decks, drawn in the reflection's buffer only.

### The step fade removed: far clouds keep their lumps (offscreen)

The march no longer fades features finer than a share of the step's length
(`uStepFade`, `march.STEP_FADES`); the view pixel alone decides. At
2560x1440, HIGH, with the user's start, in ms:

| Pose | Before (HEAD) | After |
|---|---|---|
| `genera_cb` | 11.00, 11.00 | 11.19, 11.25 |
| `genera_congestus` | 10.98, 10.99 | 11.13, 11.07 |
| `clouds_noon` | 9.74, 9.54 | 9.81, 9.72 |

About +0.1-0.25 ms (the after tree also has the deck per genus and the
eclipse terms, both within noise on their own).

Steadiness (`cloud_bench --genera`, 2560x1440):

| Pose, measure | Fade on | Fade off |
|---|---|---|
| `start`, `--jitter` err / flicker | 6.15 / 3.28 | 2.51 / 2.32 |
| `cb_high`, `--jitter` err / flicker | 4.28 / 5.36 | 3.17 / 3.91 |
| still spread / p99 | 0.82 / 2.9 | 0.99 / 3.6 |
| moving 10 m a frame, spread | 7.34 | 7.83 |

The clouds' own cost in the bench: +0.1-0.2 ms.

### Bench scenes: where a simple scene's frame goes (offscreen)

`frame_profile.py --scene bench-sea|bench-dry --genera --start 29.7159
29.8232`: the demo's planet with no vegetation, mountains 600 m, with or
without its reflective sea; 2560x1440, HIGH, one run, ms (a part's cost is
the frame with it less without; negative ones save: the atmosphere's tables).

| Scene, pose | frame | step (CPU) | terrain | refl | sky | clouds | cirrus | godrays |
|---|---|---|---|---|---|---|---|---|
| sea, ground | 9.02 | 3.88 | 3.89 | 0.91 | 0.39 | 2.76 | -0.08 | 0.20 |
| sea, 1.5 km | 8.53 | 3.39 | 2.25 | 0.47 | 0.26 | 3.82 | 0.14 | 0.17 |
| sea, 10 km | 7.50 | 2.71 | 1.28 | 0.39 | 0.37 | 3.84 | 0.20 | 0.19 |
| dry, ground | 8.38 | 3.64 | 3.75 | -0.04 | 0.14 | 2.72 | 0.05 | 0.01 |
| dry, 1.5 km | 8.06 | 3.21 | 2.25 | 0.16 | 0.26 | 4.09 | 0.25 | 0.20 |
| dry, 10 km | 7.10 | 2.65 | 1.27 | -0.02 | 0.16 | 3.60 | 0.07 | 0.04 |

The target is 6.25 ms (160 FPS). The clouds and the terrain are most of it.

**The clouds** (`cloud_bench --genera --passes`, pose `start`): 3.4 ms in
all.
- The march is 3.0 ms, the resolve 0.5, the bakes (light volume, shadow
  maps) about 0.35; the depth passes and composites are within noise.
- Without billows (bit 32), without self-shadowing (bit 1) or without any
  lighting (bit 256), it saves at most 0.2 ms. The cost is the density's
  sampling, step after step.
- Step budget against block (`--steps-sweep`, `start`, clouds ms):

  | block | 24 | 40 | 64 | 96 |
  |---|---|---|---|---|
  | 4x4 | 2.95 | 3.63 | 3.47 | 3.95 |
  | 3x3 | 2.63 | 3.19 | 3.97 | 4.93 |
  | 4x2 (HIGH) | 2.76 | 3.58 | 4.32 | 5.32 |
  | 2x2 | 4.48 | 5.60 | 7.05 | 9.03 |

**The terrain**: 3.9 ms at the ground with no vegetation; MID terrain gives
3.2. **The reflection**: 0.9 ms at the ground; MID ocean (reflection 0.35 of
the view, not 0.75) gives 0.7.

**The CPU** (the `step` column): 2.7-3.9 ms. It does not bound the frame
yet, but it would once the GPU's part fell under it.

**Findings (not acted on: the user's call).**
- **The main culprits** are the clouds' march (about 3 ms, all in sampling
  the density) and the terrain (3.9 ms at the ground with no vegetation, a
  lot for a simple scene: its shader and its chunk count are the next things
  to profile).
- **The low-hanging fruits**, by gain against look risk:

  | Change | Gain | Look risk |
  |---|---|---|
  | march block 3x3 and 40 steps (HIGH: 4x2, 64) | about 1.1 ms | more shimmer, softer far detail |
  | march block 4x4, 64 steps | about 0.85 ms | more shimmer in motion |
  | march steps 64 -> 40 at 4x2 | about 0.75 ms | slight banding or noise in far clouds |
  | terrain at MID | about 0.7 ms at the ground | less terrain detail |
  | the sea's reflection at 0.35 of the view (MID's) | about 0.2 ms | a blurrier reflection |

  The first cloud change and MID terrain together would take the 10 km
  views to about 5.3-5.7 ms. The ground would still be about 7 ms, over
  the target.
- **Trying them**: the demo's `-` and `+` keys step the march's block
  (1/16, 1/9, 1/8, 1/4 of the pixels, or all) live, and the HUD shows the
  share. F1-F5 step a part's preset.

### The 1x1 march in motion (offscreen, 2026-11-21)

The user's bursts flying past a cumulonimbus: at 1x1 grain over the whole
cloud (the second difference in time above the horizon, 5.60 levels inside
the clouds, 3.70 at their edges), at 4x4 none (0.30 inside and at the
edges). At 1x1 the resolve took a quarter of each pixel's raw sample a
frame in motion, with no smooth mean. `motion_shots.py
--start 29.7159 29.8232 --at 29.7159 29.8232 432 0 8 --boost --frames 40
--every 20 --flicker`, the block forced:

| 1x1: smoothing, moving weight | err cloud | grain | speck % |
|---|---|---|---|
| 0, 1/4 (before) | 3.02 | 4.97 | 6.50 |
| 0.75, 1/8 | 1.74 | 1.89 | 0.87 |
| 1, 1/8 | 1.63 | 1.56 | 0.63 |
| 1, 1/16 (kept) | 1.43 | 1.24 | 0.53 |
| *4x2 (HIGH), for reference* | *1.23* | *0.92* | *0.11* |
| 2x2 (ULTRA): 0.5, 1/4 (before) | 1.52 | 1.33 | 0.44 |
| 2x2: 1, 1/16 (kept) | 1.36 | 0.88 | 0.43 |

The 4x4 edges the user saw blinking in the showcase (`demo_genera.py`, the
same settings as `demo_terrain.py`) did not show in its burst: at the
clouds' edges 0.30 levels, as inside; what flickered there was the
coastline below (the terrain in motion) and, faintly, the clouds' outline
and their reflection on the sea. A first count (4.20 at the edges) had taken
the beaches for cloud. Not pursued: the user found it fine since.

### The light volume's read jitter removed (offscreen, 2026-11-21)

The jitter of §28 (`LIGHT_JITTER`, a texel and a slice either way per pixel
and visit) is gone. At the user's stratus pose (4x2 block, at rest), with
the jitter off alone, the stratus's frame-to-frame change went 0.22 → 0.09
levels and its isolated dark pixels 2.3 % → 0.7 %; the cumulus's change
0.45 → 0.26 (its remaining dots are rays grazing lumpy edges). What it hid
was not the texels' grid: streaks along the sun on the cumulonimbus's anvil
and tower faces, from the light window's two reads (shadows.md, "Readers").
They stayed at 128, 256 and 512 texels, with a 5-texel binomial smoothing in
the bake, with a cubic read and with 32-bit floats; they went with the far
read taken straight above the near one. That costs nothing (one
`normalize`); a tower's face is a little flatter (BACKLOG.md, the sheared
chart). The reads then differing only by their slice, the linear
interpolation's kinks at each slice drew bands on an anvil's underside
(`--at 23.08764 29.27759 3139 -62.9 22.3`, no `--start`): the slices are now
read with a cubic B-spline, four reads instead of two. At 2560x1440 HIGH,
frame / clouds: `genera_cb` 9.19 / 4.53 → 9.20 / 4.63 ms, the anvil pose
8.49 / 5.54 → 8.33 / 5.37 ms (noise).

## 38. The frame is CPU-bound: what the CPU spends it on (2026-11-26)

RTX 3070, 5600X, 2560 x 1440, HIGH, offscreen, GPU at P0. The plan and its
diagnosis: FRAME_COST_PLAN.md.

**Pipelined, not serialized.** frame_profile.py's frames were GPU-synced, so
its frame was the CPU's step plus the GPU's frame (11 ms at `ground`). Timed
as a game runs (`--pipelined`), the frame was 6.2 ms there, equal to the CPU's
step: the CPU bounds it. Skipping the asteroid fields' update (pure CPU) took
the frame down by as much as the step (6.15 to 5.02 ms), so the GPU was under
~5 ms. GPU work only pays below that.

**Baseline** (`frame_profile.py --offscreen --pipelined --terrain-passes`, ms;
the terrain's columns: hidden from one camera at a time):

| pose | frame | step | terrain | t_near | t_far | t_refl | t_cldnear | t_cldfar | asteroids |
|---|---|---|---|---|---|---|---|---|---|
| ground | 6.20 | 6.69 | 2.71 | 0.18 | 0.81 | 0.71 | -0.23 | 0.44 | 1.00 |
| coast | 6.02 | 6.48 | 2.64 | -0.15 | 0.86 | 0.62 | 0.16 | 1.04 | 1.14 |
| sunset | 6.30 | 6.32 | 3.05 | 0.28 | 0.68 | 0.70 | 0.28 | 1.04 | 1.11 |
| high | 3.85 | 3.84 | 0.91 | -0.02 | 0.26 | 0.00 | -0.05 | 0.54 | 1.13 |

One run's per-pass parts are noisy (0.2-0.3 ms); an earlier run of the same
split gave the clouds' far depth pass 0.85-0.95, the main far range 0.73, the
reflection 0.55-0.6, the main near 0.1-0.3, the clouds' near depth 0.1-0.2.
The terrain's cost is nearly all CPU: Panda's cull and draw per chunk per
pass (PStats at `ground`: Draw 3.9 ms, Set State 1.85 of it; 531 Geoms, 1045
transform changes a frame).

**The asteroid ring, 60,000 km away: 1.0-1.15 ms a frame**, though nothing of
it is drawn from the home planet. Its population walked its windows every
frame (0.6 ms) and its haze remade its table of what is missing (0.4 ms).
Now a field out of reach, its rocks let go, skips its population
(`AsteroidField.out_of_reach`), and the haze keeps its table while the pixel
scale, the smallest size and the limits hold (the camera is not an input):

| pose | frame before | after |
|---|---|---|
| ground | 6.20 | 5.14 |
| coast | 6.02 | 4.86 |
| sunset | 6.30 | 5.33 |
| high | 3.85 | 2.82 |

Inside a field the haze's table is kept too (`asteroid_bench.py --field
asteroid_cube --offscreen`, median frame ms, before / after): cruise 2.11 /
1.77, sweep 1.96 / 1.62, outside 2.37 / 2.05.

**Panda's per-chunk overhead: two cuts tried, neither kept** (a throw-away
hack, `ground`, pipelined, two runs each, ms):

- *A shared transform.* Each chunk's offset from its cell baked into its
  vertices at upload, its node left at the identity, so the chunks of a cell
  share the cell's transform (cell-relative float32 keeps ~2 mm at 32 km; the
  trees' impostors given the offset instead): 5.01 / 5.00 to 4.83 / 4.81, and
  4.66 / 4.62 to 4.44 / 4.53 with the vegetation off. About 0.2 ms, against the
  shader changes it needs (the chunk-relative position from the chunk table)
  and the impostors' placement: not worth it. Most of the per-draw cost is
  not the transform.
- *One node less per chunk* (the fine and coarse GeomNodes straight under the
  cell, no chunk node between): 5.30 to 5.40, its step 5.02 to 5.70. Worse.

A first try that modified the drawn chunks' vertex arrays in place gave 15 ms
(every array re-sent each frame, 2729 transform changes): a harness artefact,
noted so it is not repeated. What remains of the terrain's CPU is its draws'
count: chunks times passes. Fewer passes (#57's single camera, the clouds
reading the scene's depth) or fewer chunks (a split by roughness) are the
levers.

**The normal map's texture past its fade.** `layeredMaterial` read every
layer's normal, roughness and occlusion texture at any distance, though the
normal is faded out from 600 m; there its roughness and occlusion come from the
texture's smallest mipmaps, about its mean. Now each layer's means
(`MaterialSet.mean_rough_ao`) stand in and the fetch is skipped. Serialized
frame (GPU-synced, so the GPU's share shows), three rounds, before / after, ms:
`ground` 10.58 / 10.57, 10.80 / 10.52, 10.34 / 10.11; `sunset` 11.54 / 11.33,
11.55 / 10.91, 11.17 / 10.94. The pipelined frame does not move (4.95-5.05 at
`ground`): it is still the CPU's. Shots without clouds at `ground`: 15 % of
pixels one level brighter or darker, beyond two levels as two shots of the same
tree (0.011 % against 0.007 %).

## 39. One reversed-Z camera instead of the split (#57 spike, 2026-11-27)

A throw-away script (FRAME_COST_PLAN.md, Task 6) turned the demo's split
cameras into one at run time, the sky, the terrain and the sea's reflection
drawn (clouds and fields hidden; the reflection could not be: `Sea.update`
turns its buffer back on whenever the sea is in view): the app's camera seeing
both camera bits, its
lens `set_near_far(inf, 1)` (Panda 1.10.16 makes that a reversed, infinite
projection: near at +1, far at -1, mapped to 1 and 0 with
`gl-depth-zero-to-one`), "greater" depth test, depth cleared to 0, culling to
the split's own far distance (`frustum_bounds` of a finite copy of the lens),
the scene in an offscreen buffer of its own (32-bit float depth; Panda's
default framebuffer properties cannot be changed from code, so a game asks for
it when it makes its window or scene buffer). The sky and its stars were pinned
at the reversed far plane (depth 0, copies of their vertex stages) and drawn
after the ground, "greater or equal" against the cleared 0; the sea's
reflection camera got the same reversed lens and a depth cleared to 0.

Two things the first try got wrong, kept as the migration's warnings:
- *The sky drawn first without depth* let the stars (its child, in their own
  bin after the ground) draw over the moon. Planets hid it: `stars.vert` drops
  stars where a sky direction meets an atmosphere's ground, so only airless
  bodies rely on the depth test. Pinned at depth 0 and depth-tested, the stars
  stop at any body (moon from orbit: identical to the split's).
- *The sea's reflection left standard* while "greater" sat on render: its
  ground failed against its depth cleared to 1, and with the sky depth-tested
  its sky too; the far sea reflected nothing and came out up to 25 levels
  darker (6.6 % of the pixels at `ground`, 20 % at the tower). Every camera
  that draws the scene with perspective must take the reversed convention at
  once.

**Frame** (pipelined, ms, two runs each, same per configuration):

| pose | split | single, 0-1 depth | single, [-1, 1] (macOS) | macOS, scaled near |
|---|---|---|---|---|
| ground | 3.19 / 3.21 | 2.99 / 3.01 | 2.97 / 2.98 | 2.98 / 2.98 |
| sunset | 3.31 / 3.32 | 3.12 / 3.13 | 3.12 / 3.13 | 3.10 / 3.11 |
| tower (`29.74164 29.82320 2358 0 -8`) | 2.38 / 2.39 | 2.35 / 2.36 | 2.34 / 2.35 | 2.36 / 2.36 |
| high | 1.72 / 1.73 | 1.68 / 1.69 | 1.69 / 1.69 | 1.69 / 1.69 |
| orbit | 1.38 / 1.45 | 1.36 / 1.40 | 1.35 / 1.36 | 1.35 / 1.36 |

**Culling** (PStats, per frame): the same Geoms and triangles from 20 km and
orbit; at the ground 239 Geoms against 266 and 10 % fewer triangles (the chunks
straddling the split no longer drawn twice), cull 1.02 to 0.70 ms, draw 2.61 to
2.28 ms. Nothing missing in the shots.

**Look**, against the split's shots: desktop within two shots' own noise
everywhere (`ground` 0.035 %, `high` 0.008 %, tower 0.011 % of pixels, orbit and
the moon from orbit identical; at `sunset` 0.56 %, the sun's glint on the sea,
as between two runs of the same tree). The macOS path breaks only from orbit: the
coasts and land speckle (0.93 % of pixels, up to 143 levels: the land, sea and
skirts fighting for depth); a near plane of 1 % of the height above the ground
(1 m to 1 km) takes it to 6 pixels.

**Verdict: go.** A single camera is no slower anywhere and 0.2 ms faster at
the ground with the sky and terrain alone; the full scene adds the clouds'
near-range passes, the haze's second pass and the objects across the split.
Migration plan: FRAME_COST_PLAN.md, Phase 2.

**The demo on the reversed camera (Task 6.7a, 2026-11-27).** `load_world`
now draws with one `ReversedDepthCamera`, its view in a float-depth scene
buffer presented in the window (a window's framebuffer has no float depth: GLX
offered 24 bits when asked for 32 float). Pipelined, 2560 x 1440, HIGH, two
rounds each, ms (split / reversed): `ground` 4.92, 5.10 / 4.72, 4.85; `coast`
4.84, 4.85 / 4.59, 4.64; `sunset` 5.24, 5.27 / 5.00, 5.05; `high` 2.79, 2.80 /
2.81, 2.82; `orbit` 2.01, 2.03 / 2.05, 2.06. About 0.2-0.25 ms less low over
the ground; 0.02-0.04 ms more high up and in orbit (the scene buffer's copy to
the window). Shots against the split's: without clouds at most 0.035 % of
pixels over 2 levels (two shots of one tree: 0.017-0.06 %); with clouds below
their own run-to-run difference.

## 40. The clouds on the view's own depth (FRAME_COST_PLAN.md Task 7, 2026-11-27)

With one reversed camera, the clouds' depth pass (a camera of the march's
drawing the scene's depth again at half resolution, the terrain through a
depth-only stage) was the dearest pass left: switched off, the pipelined
frame fell by 1.21 ms at `ground`, 1.11 at `coast`, 1.45 at `sunset`, 0.70 at
`high`, nearly all of it the terrain's cull and draw in it (`t_clouds`
1.0-1.4 ms). Now the view's depth is copied into a texture after each frame
(`RTM_copy_texture`: the composite samples it while the view draws, which a
bound attachment would not allow) and the clouds read last frame's: the
march's stop, the resolve's scene distance, the composite's cut, the ground
shadow pass's scene points (at half resolution, reading the full one). Last
frame's also settles the ground shadow pass's circularity (the terrain reads
it while drawing): it already falls back per pixel where a texel's distance
disagrees with the pixel's.

Pipelined, 2560 x 1440, HIGH, two rounds each, ms (own pass / view's depth):

| pose | before | after |
|---|---|---|
| ground | 4.64, 4.61 | 3.42, 3.45 |
| coast | 4.61, 4.56 | 3.46, 3.46 |
| sunset | 5.02, 4.97 | 3.58, 3.56 |
| high | 2.80, 2.79 | 2.11, 2.08 |

In motion (`motion_shots.py --at 20.91 30.40 800 0 0 --boost --frames 60
--every 15`, 1600 x 900; moving frames against converged ones), mean error
over the clouds 1.35 levels before, 1.36 after; the clouds lost and found
the same (0.96 %, 0.10-0.11 %). Still shots: within the clouds' own
run-to-run difference (the largest, at `sunset`, the sun's glint along the
far shore, which moves between runs).

## 41. A game's frame: SpaceFlight's Mission 3 (November 2026)

The heaviest scene a game draws with `World`: the earth-like planet (terrain,
raymarched clouds with genera and cirrus, the swell sea, every shadow), its
moon, and some 25 ships tracked with the model shader and casting shadows.
SpaceFlight's `scripts/bench_mission3.py`: the game offscreen, HIGH, each frame
waiting for the GPU (so CPU and GPU in series), RTX 3070 / 5600X. Two runs of
the same tree differ by up to 0.8 ms.

**Early November, with the split cameras: about 16 ms a frame** at 2560 x
1440 (~11 at 1280 x 720). PStats then:

| Part | ms a frame |
|---|---|
| GPU: the clouds' far march / near march (camera 900 m under the slab) | 2.5 / 1.5 |
| GPU: the clouds' depth passes (near, far) and resolves | 0.75 + 0.2 |
| GPU: the main view (far range 2.1, near 0.65) | 2.8 |
| GPU: the sea's reflection / the caster map / the game's mirror | 0.55 / 0.15 / 0.1 |
| CPU: Panda's draw (set state 3.0, of which shader inputs 0.95, textures 0.7) | 5.3 |
| CPU: Panda's cull (about ten cameras) | 1.5 |
| CPU: `World.update` (the light at the ships and the camera, mostly) | ~2 |
| CPU: the game (bots' flight model and thinking, collisions) | ~3 |

Made then, with no visible change:

- **The light at the camera and the tracked nodes every N frames**
  (`World(light_period=N)`; SpaceFlight uses 3), at once when the sun moves
  or the tracked nodes change: `lights_at` (the CPU's march through the
  clouds' shadow) was ~1 ms a frame with a score of nodes.
- **No new render state per frame for the tracked models**: the model
  shader's attrib is set on a node only when it differs
  (`ModelLighting.apply`), and the body's rotation given to the shader only
  when it turned (`ModelLighting.update`).
- **The cloud march's per-frame inputs bound once**: matrices, offsets and
  flags as PTAs written in place, the composite's two states made once.
- **`World.update`** reads the tracked nodes' positions once and keeps the
  bodies' centres and radii; the caster map compares its casters by key.
- **A sun tolerance** for the cloud shadow maps and the terrain's shadow
  bake (`utils.sun_moved`, 0.05°): a slowly turning sun no longer redraws
  them every frame.
- **The terrain's collision range** defaults to 20 km (it was 100 km).

Measured and not worth it: `transform-cache false` (within the noise), the
game's mirror (under 0.5 ms), the ships' shadows (~0.4 ms), the cirrus.

**2026-11-27, after §38-40 (one reversed camera, the clouds on its depth):
11.7 ms median at 2560 x 1440** (mean 12.1, p95 15.4), **9.1 at 1280 x 720**
(mean 9.5): four times the pixels add 2.6 ms, so the frame is mostly the
CPU's now. cProfile over 300 frames at 1280 x 720 (inflated by the profiler,
ms a frame):

| Part | ms |
|---|---|
| Panda's `renderFrame` (cull and draw) | 3.3 |
| The game's bots (`move_bot_task`; the ships' physics 0.9 of it) | 2.35 |
| `World.update` | 1.95 |
| of it: the light at the tracked nodes (`_light`, every third frame) | 0.47 |
| of it: the caster map's fit (`casters.update`) | 0.44 |
| of it: the terrain (`_select` 0.3) | 0.43 |
| of it: the sea / the models' inputs | 0.15 / 0.1 |
| Waiting for the GPU (the bench's read-back) | 1.6 |

## 42. The backlog's smaller leads, measured (2026-11-27)

RTX 3070, 5600X, HIGH. Each change against its parent commit, the trees run
in turn (two rounds), or old and new in one process where the scene moves.

**The light at the tracked nodes in three stages** (`World(light_period=3)`:
the air's light; the eclipses and the clouds' shadow; the rings' and the
mountains' shadows and the lights set, one a frame). Mission 3 at 1280 x 720,
the old schedule (all of it every third frame) and the new swapped every 300
frames, six rounds each, ms (median of the rounds):

| | mean | p95 | max |
|---|---|---|---|
| staged | 8.78 | 10.96 | 13.12 |
| every third frame | 9.05 | 11.49 | 15.54 |

The rounds' means range 7.5-10.1 ms either way (the battle): the mean's
difference is noise, as the work is the same; the peak is what went. The
stages: 0.42 / 0.25 / 0.42 ms, against 0.98 ms at once.

**The terrain selection's per-chunk loops as numpy passes**
(`TerrainCollision.update`, `Trees.update`), ms a selection (mean, p95):

| | Mission 3, fly (1280 x 720) | the demo's low flight |
|---|---|---|
| `_select` before | 1.94-2.29, 6.9-7.8 | 2.27-2.39, 7.8-7.9 |
| `_select` after | 1.39-1.44, 4.9-5.2 | 1.68-1.84, 6.1-6.4 |
| collision's reach | 0.67-0.81 → 0.29-0.30 | (not enabled) |
| trees | 0.78-0.89 → 0.46-0.50 | 1.74-1.87 → 1.13-1.25 |

In flight a selection runs about every other frame in Mission 3 (~450 in
900), ~1.4 a frame in the demo (1775 in 1264: each of its three bodies'
terrains): a frame with one is a slow frame.

**One point's terrain query in plain floats** (`TerrainQuery._interpolate_one`):
167 → 13.5 µs at the demo's camera, the swell's native struct made once.

**The eclipse in the air's march as two loops** (`atmoStep`): no gain
(`frame_profile.py --offscreen`, GPU-synced, before / after, two rounds:
`ground` 9.49, 8.93 / 9.36, 9.25; `high` 6.70, 6.68 / 6.57, 6.97; `orbit` 4.73,
4.82 / 4.80, 4.78; pipelined alike). The eclipses were already gathered only
where a shadow can reach.

With an eclipse set up (the sun behind the moon, the camera in its shadow
on the planet: the moon one of the planet's casters, the eclipsed loop
taken), GPU-synced, before / after, two rounds: under the moon looking at
the horizon 8.44, 8.42 / 8.44, 8.47 ms; looking up 5.69, 5.71 / 5.69, 5.72;
from 20 km 7.79, 7.82 / 7.83, 8.14. No gain either. The eclipse's own cost
(the same poses with the sun 30° off the moon, no caster): ~0 near the
ground (8.52, 8.30 / 8.51, 8.40; looking up 5.58, 5.40 / 5.49, 5.39), 0.5-0.9
ms from 20 km looking down (8.29, 7.89 / 7.42, 7.36), where the air's march
fills the view (the sun's angle differs between the two: approximate).
The two loops were removed: the shader is as it was before them.

**Two leads closed.** A chunk's unpickling, the GIL's share of its trip
through the pipe: 18.7 µs for 250 KB, ~0.03 ms a frame at 150 chunks a
second. The mountain maps read back synchronously after a frame (Panda 1.10
has no asynchronous read-back): 33 ms (global, 6 x 1024²) and 9.1 ms (local,
1024²), against the twins' 0.23 ms a frame in flight (up to 9.1 / 3.5 ms in
the frames that march new texels: those spikes are the lead left).

## 43. The weather at every sample without genera (#77, 2026-11-29)

The fair-weather march (no genera: the shipped worlds) read the weather
once per `uWeatherStretch` = 1000 m of ray; each read stepped the clouds'
sun depth and sky reach (horizontal bands, `--body planet --lat 21.13171
--lon 30.36528 --alt 1902 --heading 15.1 --pitch 1.5`; isolated with the
debug bits: gone with 1 and 256, still there with 64, 512, 1024). Now 1 m,
as with genera: every sample one more weather cube fetch.

`cloud_bench.py --offscreen --size "2560 1440" --frames 120`, the clouds'
cost (shown minus hidden), the two runs interleaved (1000, 1, 1000, 1):

| pose   | 1000 m        | 1 m           |
|--------|---------------|---------------|
| below  | 2.74 / 2.69   | 2.73 / 2.80   |
| start  | 3.27 / 3.25   | 3.37 / 3.33   |
| inside | 3.11 / 3.06   | 3.22 / 3.21   |
| above  | 3.40 / 3.35   | 3.51 / 3.45   |
| sunset | 3.03 / 3.03   | 3.15 / 3.17   |

+0.05-0.15 ms.

## 44. The light window over three slices at a low sun (#77, 2026-11-29)

A sunset deck banded (`--body planet --lat 65.68439 --lon -15.37095 --alt
3431 --heading 124.5 --pitch -8.6`): the debug bits put it in the light
volume's window difference (gone with 64, 512 and 1024; there with 2048 and
8192). `cloudLightSunDepth` now reads the window's far point at least three
slices up and scales the difference back (shadows.md). `cloud_bench.py
--offscreen --size "2560 1440" --frames 120`, the clouds' cost, HEAD's
shader and the fix interleaved:

| pose   | before        | after         |
|--------|---------------|---------------|
| start  | 3.49 / 3.39   | 3.36 / 3.48   |
| above  | 3.54 / 3.48   | 3.54 / 3.56   |
| sunset | 3.17 / 3.09   | 3.20 / 3.18   |

Within noise. At noon (the window rising more than three slices) the frame
is the same to 0.1/255 on average.

## 45. The sun as a sphere (#61, SUN_PLAN.md parts D to J, 2026-11-30)

The sun impostor, its surface, the corona and prominences, the sphere-light
terms and the objects' penumbra. `frame_profile.py --offscreen --size "2560
1440"` (its `sun` column: the impostor shown less hidden; the corona and
prominences are in the `sky` column, the sky draws them), median frames:

| pose | frame | sky | sun |
|---|---|---|---|
| three_planets, ground | 9.46 | 0.37 | 0.04 |
| looking at the sun from the ground | 5.55 | 0.45 | 0.03 |
| looking at it from 400 km | 3.70 | 0.32 | 0.04 |
| near_sun (3 radii), from the ground | 6.84 | 1.60 | 0.36 |
| near_sun, from 400 km | 4.90 | 1.45 | 0.38 |
| 1.3 radii from it (the surface fills the view) | 4.17 | 0.75 | 0.16 |

Today's sun costs nothing measurable. Near it, the impostor is under 0.4 ms
and the corona and prominences add ~0.8-0.9 ms to the sky with all the view
inside the corona's reach (6 radii): over the plan's 0.5 ms; the step counts
(`StarSettings.prominence_steps`, `corona_steps`) are the knobs. On the way
there: the corona's streamers sampled once a ray instead of every step, the
cells searched over 8 instead of 27, the granules' second pattern only while
crossfading, and the corona drawn by the sky rather than over a cap as wide
as it (the sky drawn twice there): 2.8 ms to the figures above.

`terrain_shots.py` (1600 x 900, 30 frames): near_sun's `sun_far` 2.50 ms,
`sun_3r` 2.54, `eclipse_corona` 2.64; three_planets' `sun_far` 2.73,
`sun_3r` 3.60, `eclipse_corona` 2.77. `flight_bench.py near_sun.yaml
--flight sun --size "2560 1440"`: from 10 radii to 1.5, mean 2.6 ms, p99
3.5, max 4.3 (283 frames: the boost follows the altitude over the sun).

## 46. The sun's magma (#61, 2026-12-01)

The sun's surface as the magma material (granules and supergranules
flowing, two scales at the HIGH preset's `StarSettings.detail` 2; design:
`docs/superpowers/specs/2026-12-01-magma-material-design.md`), against the
cellular granulation before it. `frame_profile.py near_sun.yaml --offscreen
--size "2560 1440" --pose sun_1_2r sun_3r` (its new sun poses), median
frames, ms:

| pose | frame before | after | `sun` before | after |
|---|---|---|---|---|
| `sun_1_2r` (the surface fills the view) | 3.66 | 3.85 | 1.01 | 1.17 |
| `sun_3r` | 3.71 | 3.71 | 0.38 | 0.37 |

+0.16 ms at most, under the design's 0.3 ms (+0.28 before the final review's fixes put the repeat breakers on the granules). (The `sky` column rose by about
as much: the impostor is a child of the sky's node, so hiding the sky hides
it too.) Per pixel and scale: three reads of the 128^3 RGBA8 volume (the
flow's, two of height), two more and four value noises for the heaviest
scale (the repeat breakers). Making the volume takes 0.21 s once a
process, measuring a look (`MagmaInputs`) 0.4 s once a look.

## 47. The world's main-thread work (#92, 2026-12-09)

A game built on WorldBuilder spends its own frame on the CPU, so the world's
main-thread work was cut without changing a pixel. Each change was checked
the same way:

- **pictures:** `scripts/scene_shots.py`, the sweep's five flights at LOW,
  MID and ULTRA. These are stills at each flight's start, plus MID flown a
  frame at a time. `compare_shots.py` then compares them with the build
  before. Every still is identical. Flights also match, apart from at most a
  few tens of pixels by at most 5 steps on the forest and skim flights; two
  runs of the same build differ by that much too.
- **CPU:** `perf_sweep.py --no-knobs --levels mid`, read as the world's
  top-level spans summed. On the RTX 3070, the thread's CPU time follows the
  GPU's wait.

Panda's own frame was read with `scripts/pstats_frames.py`. Its draw is
1.9 ms, of which 0.9 ms is setting state (textures and shader inputs, about
190 a frame); the cull is 0.4 ms. The terrain's chunks already share five
states, so nothing was left there to take without touching pixels.

The world's spans, MID, RTX 3070 / 5600X, ms a frame:

| flight | before | after | where |
|---|---|---|---|
| ring | 3.64 | 2.41 | asteroids 1.96 → 0.75 |
| forest | 2.02 | 1.96 | sun visibility 0.10 → 0.07, terrain 0.27 → 0.25 |
| high | 1.85 | 1.81 | |
| skim | 2.84 | 2.44 | sun visibility 0.58 → 0.27, terrain 0.43 → 0.35 |
| volcano | 2.07 | 1.95 | sun visibility 0.18 → 0.10 |

- **The asteroids' visible pass** (`native/visible.c`) walks each class by
  blocks of 8³ cells. It skips a block whose box proves none of its rocks is
  drawn or near. It used to test every slot: 140,000 at MID, 0.2 % of them
  in view.
- **The clouds' sun visibility** comes from the weather cube's smooth read,
  whose 16 taps are now gathered at once and summed in the same order.
- **The terrain's collision and trees** reuse their lists while the chunks
  drawn stay the same.

What is left is spread over about twenty spans of 0.02 to 0.55 ms. The
largest is the clouds' update (0.55 ms), and within it the lightning,
motion and swirl work each takes under 0.1 ms.

### Panda's own frame (2026-12-10)

The method: `renderFrame`'s thread CPU time, median of 240 frames at a
settled pose of a flight. It is measured again with one offscreen buffer
inactive, or one branch of `render` stashed, at a time (the pictures are
then wrong, but their cost shows). Noise is about 0.02 ms.

Over the forest at MID it took 2.12 ms:

| part | ms |
|---|---|
| the view's pass | 0.95 |
| the sea's reflection | 0.54 |
| the clouds' passes | 0.22 |
| every other pass | under 0.03 each |

By branch of `render`, the terrain alone took 1.17 ms: its chunks with
water 0.62, its dry ground 0.53, its trees 0.20.

**The chunks with water were most of it.** They shared the dry ground's
front-to-back bin, so the two terrain shaders (177 inputs each) alternated
from chunk to chunk, and every chunk was a whole state change. Drawn in a
bin of their own (`TERRAIN_SEA_BIN`) while their shader differs, the frame
took 0.33 ms less over the forest and 0.36 ms less skimming the cloud
tops, with the same pixels; the GPU also took 0.5 ms less on both flights.
Without the near look (one shader) they stay in the dry ground's bin:
apart, near wet ground drawn after the far land cost 0.3 ms more of GPU
over the volcanic planet. The terrain's share is now 0.84 ms (water 0.30,
trees 0.20).

**What was ruled out:**

- **Skipping the reflection when no water is in view.** The view holds
  water in every frame of both flights that draw the reflection.
- **Chunk nodes without transforms** (each chunk's offset from its cell
  added in `terrain.vert` from the chunk table instead): 0.03 ms. An
  experiment that flattened the chunks' transforms into their vertices had
  promised 0.5 ms, but the chunks' fixed bounds then no longer matched
  their vertices, and most chunks were culled.
- **`perf`** is not allowed for users here (`perf_event_paranoid` 4), so
  there is no native profile of Panda's GL backend.

## 48. The clouds from 100 km to a radius away: blobs would not pay (#97, 2026-12-20)

(The temporary bits and `demo_world`'s G key used here were removed after
these measurements; they are in commit `d22eefd`.)

**The question.** Between 100 km and about a planet's radius away, the
clouds are still marched in full detail: on the home planet at 2560 x 1440
(0.48 mrad a pixel), a 2 km cumulus feature at 600 km is at a footprint of
0.14, and `genusDensity`'s flat far branch only starts at 0.15. Would they be
cheaper drawn as opaque, lit blobs with the march's own outline (the same
density deciding the shape, the light taken once a ray), blending into the
march when the camera comes closer?

**How.** Before building anything, three temporary `uCloudDebug` bits in
`cloud_march.glsl` gave rough forms of the two blob models and the ceiling
(table and method: [frame_profile.md](frame_profile.md), "The clouds from
100 km to a radius away"):
- **one light** (65536): past 100 km, the light held from the sample where
  the ray's opacity reaches 0.6 and reused after it. The outline and the
  soft edges are the march's (the same density, steps and alpha);
- **opaque** (262144): the same, the pixel then opaque and the ray ended;
- **none** (131072): no clouds past 100 km.

The home planet in the demo_world scene, RTX 3070, 2560 x 1440, every preset,
the world's weather and a uniform 0.9 coverage, seven poses from 10 km
grazing views to 3 radii; GPU time of the march pass (`GpuTimer`). The gas
giant trial (`trials/demo_gas_giant.py`, back to a full raymarch: 256 steps,
a 5-tap light march a sample) at its default start pose (55 km up, pitch
−8°, the horizon 2 770 km away), with the same three variants (a copy of
the trial; the trial unchanged).

**Results, the march's GPU time, ms (HIGH, then ULTRA):**

| Pose | march | one light | opaque | none |
|---|---|---|---|---|
| graze30, world's weather | 2.08 / 4.59 | 2.04 / 4.76 | 1.86 / 4.77 | 0.74 / 2.21 |
| graze20, world's weather | 1.84 / 5.33 | 1.99 / 5.24 | 1.98 / 5.25 | 1.14 / 4.21 |
| limb, world's weather | 0.93 / 3.71 | 0.91 / 3.44 | 0.85 / 3.48 | 0.29 / 0.70 |
| limb, coverage 0.9 | 0.61 / 2.53 | 0.57 / 2.09 | 0.50 / 1.85 | 0.27 / 0.67 |
| radii3, world's weather | 0.62 / 1.32 | 0.60 / 1.30 | 0.56 / 1.26 | 0.24 / 0.56 |
| ground, in_clouds | unchanged | unchanged | unchanged | unchanged |

| Gas giant, start pose | GPU frame, ms |
|---|---|
| full raymarch | 81.0-81.7 |
| one light past 100 km | 79.0-79.4 |
| opaque past 100 km | 77.1 |
| nothing past 100 km | 48.9-49.2 |

**What it shows.**
- **The range is worth having a cheaper path for**: with nothing past 100 km
  the march takes 0.3-1.3 ms less at HIGH (2-3 ms at ULTRA, 40 % of the gas
  giant's frame) at the grazing and limb poses. The controls do not move.
- **Blobs lit once a ray recover almost none of it**: 0-0.2 ms at HIGH,
  0.1-0.7 at ULTRA (the limb at 0.9 coverage the best case), 2-4 ms of 81 on
  the gas giant. At graze20 the held light was slower than the march
  (0.13-0.15 ms, both runs).
- **Why**: out there the light is already cheap. Past 0.04 of a feature
  (`LIGHT_LOCAL_FOOTPRINT`, about 170 km for a 2 km cumulus at 1440p) a
  sample's sun depth is one read of the light volume, with no local sun
  steps. What the range costs is the stepping: the many samples a grazing ray
  takes through 100-600 km of slab (the step budget, `SEGMENT_SAMPLES`, no
  empty-space skip past `nearReach`), each reading the density. A blob with
  the march's exact outline must take the same samples to find that outline,
  so it keeps the cost. The opaque variant ends the ray at an opacity of 0.6
  instead of 0.96 (`OPAQUE`), which saves little because the marched clouds
  are dense: few samples lie between the two.
- **The look**: both blob variants changed under 1.5 % of the pixels by more
  than 4 levels (of 255) at graze30 and the limb (HIGH), so they would be
  near-invisible. The gain, not the look, rules them out.

**Where a gain would have to come from**: fewer samples, not cheaper ones.
That means a shape that is cheaper to find than by stepping the density,
which cannot keep the exact outline of the volume. Examples are a
height-field of the tops (the far-clouds prompt's surface, in a footprint
range where the outline's details are sub-pixel), the decks (the solar-system
tiers, `plan_solar_system.txt`), or longer steps past 100 km (the
the kind of trade `march.STEP_FADES` makes). Not decided; the user's call.

**The switch at 10 km instead of 100 km** (`MID_SHAPE_M` 10 000, the gas
giant's 10 km; the same runs, twice, agreeing within 0.07 ms except ULTRA
limb, 0.24). GPU time of the march, ms, HIGH then ULTRA:

| Pose | march | one light | opaque | none past 10 km |
|---|---|---|---|---|
| graze30, world's weather | 2.11 / 4.59 | 2.04 / 4.50 | 2.06 / 4.50 | 0.29 / 0.72 |
| graze10, coverage 0.9 | 1.13 / 3.63 | 1.12 / 3.62 | 1.12 / 3.59 | 0.83 / 2.53 |
| limb, coverage 0.9 | 0.63 / 2.51 | 0.58 / 2.09 | 0.51 / 1.85 | 0.28 / 0.66 |
| ground, world's weather | 1.37 / 4.83 | 1.37 / 4.81 | 1.36 / 4.77 | 1.16 / 3.70 |
| ground, coverage 0.9 | 1.13 / 3.65 | 1.10 / 3.51 | 1.09 / 3.34 | 1.04 / 2.86 |
| in_clouds | 0.88 / 2.52 | unchanged | unchanged | unchanged |

| Gas giant, start pose | GPU frame, ms |
|---|---|
| full raymarch | 81.2-81.4 |
| one light past 10 km | 78.2-78.3 |
| opaque past 10 km | 75.1-75.3 |
| nothing past 10 km | 9.7 |

The ceiling grows (85-90 % of the march at the grazing poses, 88 % of the
gas giant's frame), but the blobs still recover almost none of it: at most
0.3 ms at HIGH, 0.3-0.7 at ULTRA (the ground and the limb under heavy
cover), 3-6 ms of 81 on the gas giant. Moving the switch nearer brings more
of the view into the blob tier without making a blob cheaper: each still
steps the density to find its outline, and its light was never the cost.
Inside the clouds nothing changes (the rays are opaque before 10 km).

## 49. The clouds' light noise and contour lines on a deck (#97, 2026-12-20)

The user's view of a cloud deck from 6 km (start `--body planet --lat 20.91
--lon 30.4 --alt 30000 --heading -120 --pitch -5`, camera `--at 18.76235
33.83702 6326 -97.3 -4.8`, 2560 x 1440, HIGH): a mottled "orange-peel"
texture, worse in motion but visible at rest, and contour-like lines across
the deck. The causes, measured variant by variant, and the literature are in
`docs/literature/cloud-rendering-review.tex` §2. Measured by
`scripts/cloud_noise.py` (frame_profile.md has its baseline: still_noise
1.249, still_flicker 1.047, turn_noise 1.914, mean_lum 203.14 frozen).

- **The lines: the resolve's depth weights behind an opaque deck.** Each
  sample weighs by its scene's distance against the pixel's own; under an
  opaque deck that scene is hidden terrain, and a ridge's outline printed on
  the deck (with the weights at 1: no lines). Now the march writes where its
  ray turned opaque (the distance target's `.b`, km, 0 if never) and a sample
  whose ray turned opaque nearer than both scenes weighs whole
  (`march.depth_weight`). At the reference pose the lines are gone from the
  still frame; the frame changes by 1.0 level on average, 0.03 % of the
  pixels by more than 10. A tree or a ridge in front of the cloud is nearer
  than the opaque point and keeps the weights. The tower pose (start
  `29.7159 29.8232`, `--at 29.74164 29.82320 2358 0 -8`) and a 60-frame turn
  at both poses: the moving frame against its held twin 1.378 / 0.323 before,
  1.371 / 0.328 after (no halo at the cloud edges). The noise measures do not
  move (flicker 1.05 both): the lines are a still pattern.
- **Tried, not kept: the local sun steps faded with the footprint** instead
  of stopping at 0.04 (their share 1 to 0 over footprints 0.01-0.04, the
  light volume's own depth over their stretch for the rest). At the
  reference pose still_noise 1.249 to 1.221, turn_noise 1.914 to 1.735,
  mean_lum +0.26 (frozen; live 1.546 to 1.481, 1.851 to 1.725): far from the
  0.6x the plan asked. The deck there is near, its footprints mostly under
  0.01, where the steps keep their whole share; with no local steps at all
  the flicker had fallen to 0.58 (the review's Table 1), so the steps are the
  noise's source, but not the far ones. And the march cost +0.2 ms there
  (2.73 to 2.95 ms, two runs each; the tower +0.03 ms).
- **The mottle: a longer history at rest** (`MIN_WEIGHT` 0.03 to 0.01, only
  where the view is wholly still: any motion, a slow pan or flight included,
  keeps 0.03 as `MOVING_MIN_WEIGHT` beside `MOVING_WEIGHTS`, as before). 0.03 kept about four of a
  pixel's own samples at 4 x 2, too few for the noise of each sample's
  sunlight. Frozen: still_noise 1.249 to **0.593** (0.47x), still_flicker
  1.047 to 0.560, turn_noise 1.914 to 1.495 (its held reference is cleaner);
  live (x1): 1.546 to 0.988, flicker 1.054 to 0.569. No ghosting at the deck's
  holes with the live clock over 600 frames, against 0.03 (offscreen at
  ~12 fps: each frame drifts 13 times what it does at 160 fps).
- **The history in full float.** With 0.01 the deck came out 4 levels darker
  (mean_lum 199.20), and as much without the clamp: the resolve's half-float
  colour rounded this frame's small share of a change away. In full float
  (RGBA32F, `_buffer`'s `colour_bits`) both 0.03 and 0.01 give 205.11: the
  half-float history had kept the deck **2 levels dark** at 0.03 already.
  The resolve +0.01 ms (0.515 to 0.524 at the reference pose, 0.380 to 0.389
  at the tower), +59 MB of video memory at 2560 x 1440 (its two results),
  for each planet whose clouds are marched.
- **Limits of the opaque point**: the high sheet's crossing never sets it (an
  opaque cirrostratus over terrain keeps the old weights), and a far mass seen
  steeply from above stays at transmittance 0.08 (`FAR_ALPHA`), above
  `OPAQUE`: the lines could remain there. Neither seen at the poses measured.
- **The gas giant trial** (`trials/demo_gas_giant.py`, in the main
  checkout on branch 96-gas-giants, not in this branch; its default start pose, 2560 x 1440, GPU timer, two runs each).
  Half-resolution trace by default (`--scale 0.5`) with a static
  interleaved-gradient jitter (no history to average a moving one): 81 ms to
  **22.7 ms**, a fine static dither left where a full-resolution frame is
  smooth. Tried and reverted: the light march going cheap (2 taps, the step
  quadrupling) once the ray's transmittance is under 0.3 (Horizon Zero
  Dawn's): 22.6 ms, and 23.1 ms with the same dynamic loop never cheap. Most
  of the light's 11 ms is spent before the ray is 70 % opaque.

## 50. Cheaper far clouds without history (#97, 2026-12-21)

The method
and tables: [frame_profile.md](frame_profile.md), "The far march's parts".

**Where the far march's time goes** (HIGH, the world's weather):
- **the light** is 15-40 % of the march: 0.7-0.8 ms of 2.1 at graze20 and
  graze30, 0.2 ms at the ground pose (ULTRA: 1.0-1.4 ms of 4-5). Past a
  footprint of 0.04 it is one light-volume read plus the sun and sky terms
  (`cloudSunAndSky`) and the phase, still paid at every lit sample;
- **the detail octaves** are 1-4 % (two octaves only: 0.03-0.05 ms less): the
  exact early-outs already skip them where the coarse shape is empty;
- **the stepping** is the rest, and **the empty-space skip already pays**:
  without it graze10 takes 3.04 ms instead of 1.22 (ULTRA 11.7 against 4.1);
- **half the steps land in clear air** at the far poses (graze20 57 %,
  graze30 50 %, limb 46 %), and a ray takes 0.18-0.41 of its budget on
  average: most far rays are not held by the budget, so longer far steps
  shorten them directly.

**Where the far march starts.** Both of the plan's step changes act past a
band's `nearReach`, `0.15 · feature / uPixelAngle`: 157 km for the
convective band and 784 km for the stratus band at HIGH (2560 x 1440,
4 x 2 block, `uPixelAngle` 1.9 mrad), twice that at ULTRA (2 x 2). Skipping
every sample past it changes 0.9 % of graze20's pixels by more than 4
levels, but 20 % of limb's and 7 % of radii3's: the grazing poses' rays end
before it, or hold their clouds in front of it.

**Clear-air skip past the reach (Task 2): no gain, reverted.** Where the
cloud-top map is 0 (no coverage over the texel and its neighbours: 40-60 %
of the convective band's map, 1 % of the stratus band's), a far sample
skipped the ground's reach. The shots changed by run-to-run noise
(0.005-0.13 % of the pixels more than 4 levels off), the march within ±4 %
(noise) at HIGH and ULTRA, so the code went. The clear air the
step view counts at the far poses lies within the near reach, between
clouds over covered ground, where the existing skip (above the local top)
already runs.

**Far step gain (Task 3): kept, under its 20 % goal.** Steps
`far_step_gain` (3) times longer past twice the reach, the budget's
stretch counted without it (the near steps unchanged). `cloud_march` GPU
ms, the second of two runs:

| Pose | HIGH | gain 3 | ULTRA | gain 3 |
|---|---|---|---|---|
| graze20 | 2.08 | 1.97 (-5 %) | 5.12 | 5.00 (-2 %) |
| graze30 | 2.13 | 1.84 (-14 %) | 4.39 | 4.26 (-3 %) |
| limb | 1.01 | 0.95 (-6 %) | 3.86 | 3.60 (-7 %) |
| ground | 1.38 | 1.36 | 4.97 | 4.94 |
| in_clouds | 0.86 | 0.85 | 2.63 | 2.58 |

With `--uniform-coverage 0.9`: graze30 -8 % at HIGH, the rest within ±2 %.
The shots: 0.75 % of graze30's pixels more than 4 levels off, 0.25 %
graze20's, 0.14 % limb's, 0.02 % radii3's (0.03 % run to run), all on the
far towers' edges by the horizon, no ring; `cloud_noise` unchanged (graze30
still_flicker 0.276 against 0.265, turn_noise 2.490 against 2.499; the
user's pose 0.560 and 1.553 against 0.560 and 1.575).

**The gas giant trial (Task 4).** At its start pose, 2560 x 1440, `--scale
0.5`, the GPU median of 140 frames, two runs each: stopping a ray at 4 %
transmittance (`T_EXIT`, the game's `OPAQUE`) and capping a step at 0.7
optical depth (`OD_CAP`) take it from 22.68 ms to 21.39 ms (-1.3 ms,
-6 %), 0.46 % of the pixels more than 4 levels off. Each alone saved about
1 ms; together they overlap (the steps the cap lengthens are the deck's
last ones, where the exit now stops), hence not the 21.0 ms the plan
expected.

## 51. The cloud knobs one at a time, toward new presets (2026-12-21)

Each knob changed alone from HIGH (`--set clouds.KNOB=VALUE`), RTX 3070,
2560 x 1440, the home planet's weather, sun 210/35:
- **cost**: the cloud passes' GPU ms (march + resolve + ground), one run of
  60 frames (`frame_profile.py --mid --gpu-passes`); the light volume's
  bake is not in it (its column read 0);
- **look**: shots (`terrain_shots.py`) against a reference (HIGH with 192
  steps, a 2 x 2 block, lighting 2, refresh 1.25, octaves 4, far gain 1):
  the share of pixels more than 4 levels off, and the mean difference in
  levels after an 8 x 8 blur (shape and shading, not grain). The user's
  pose is 18.76235 33.83702 6326 m, heading -97.3, pitch -4.8, from the
  start 20.91 30.4;
- **motion**: `cloud_noise.py` at the user's pose (still noise, still
  flicker, turn noise; 8-bit levels).

LOW and MID draw the convective genera only and ULTRA all of them: their
look columns count the clouds they lack, not their quality.

| Config | graze20 | graze30 | limb | ground | in_clouds | mean | graze30 >4 / blur | ground >4 / blur | user >4 / blur | still | flicker | turn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | nan | nan | nan | nan | nan | nan | 0.00 % / 0.00 | 0.00 % / 0.00 | 0.00 % / 0.00 | 0.305 | 0.199 | 0.748 |
| p_low | 0.75 | 0.70 | 0.53 | 0.56 | 0.52 | 0.61 | 24.56 % / 3.89 | 98.83 % / 41.41 | 57.13 % / 14.02 | 0.546 | 0.619 | 1.000 |
| p_mid | 1.36 | 1.35 | 0.87 | 1.00 | 0.94 | 1.10 | 18.00 % / 1.98 | 78.08 % / 18.80 | 54.53 % / 14.84 | 0.667 | 0.687 | 1.287 |
| p_high | 2.57 | 2.42 | 1.57 | 1.96 | 1.63 | 2.03 | 3.17 % / 0.35 | 12.97 % / 1.56 | 44.47 % / 7.61 | 0.580 | 0.560 | 1.583 |
| p_ultra | 5.86 | 5.08 | 4.56 | 5.91 | 3.80 | 5.04 | 7.05 % / 0.85 | 15.85 % / 1.44 | 30.73 % / 3.21 | 0.422 | 0.324 | 0.919 |
| steps32 | 2.07 | 1.98 | 1.56 | 1.68 | 1.63 | 1.78 | 15.72 % / 1.55 | 17.33 % / 2.03 | 58.24 % / 17.34 | 0.765 | 0.757 | 2.122 |
| steps48 | 2.29 | 2.19 | 1.58 | 1.81 | 1.64 | 1.90 | 4.08 % / 0.53 | 14.72 % / 1.73 | 52.47 % / 11.33 | 0.643 | 0.649 | 1.780 |
| steps96 | 3.02 | 2.68 | 1.54 | 2.22 | 1.61 | 2.21 | 2.18 % / 0.24 | 11.80 % / 1.44 | 28.17 % / 3.42 | 0.458 | 0.417 | 1.198 |
| steps128 | 3.38 | 2.83 | 1.57 | 2.51 | 1.62 | 2.38 | 1.92 % / 0.22 | 10.84 % / 1.35 | 12.78 % / 1.52 | 0.388 | 0.315 | 0.951 |
| block44 | 2.02 | 2.07 | 1.20 | 1.55 | 1.23 | 1.61 | 8.20 % / 0.80 | 13.39 % / 1.60 | 44.82 % / 7.61 | 0.558 | 0.533 | 1.085 |
| block33 | 2.56 | 2.49 | 1.50 | 1.89 | 1.53 | 1.99 | 4.43 % / 0.41 | 13.01 % / 1.56 | 44.59 % / 7.61 | 0.684 | 0.556 | 1.389 |
| block22 | 3.71 | 3.70 | 2.81 | 3.11 | 2.37 | 3.14 | 1.57 % / 0.19 | 13.20 % / 1.58 | 44.40 % / 7.63 | 0.734 | 0.592 | 1.418 |
| scale044 | 2.52 | 2.34 | 1.55 | 1.97 | 1.66 | 2.01 | 3.17 % / 0.36 | 36.42 % / 6.33 | 39.99 % / 7.50 | 0.715 | 0.636 | 1.903 |
| scale067 | 2.55 | 2.36 | 1.57 | 1.97 | 1.63 | 2.02 | 3.16 % / 0.35 | 21.72 % / 2.51 | 42.04 % / 7.82 | 0.665 | 0.607 | 1.734 |
| scale15 | 2.58 | 2.42 | 1.58 | 1.95 | 1.62 | 2.03 | 3.16 % / 0.34 | 3.43 % / 0.85 | 47.40 % / 6.90 | 0.467 | 0.464 | 1.208 |
| oct4332 | 2.54 | 2.38 | 1.55 | 1.96 | 1.61 | 2.01 | 4.64 % / 0.48 | 14.94 % / 1.78 | 45.24 % / 7.78 | 0.567 | 0.559 | 1.533 |
| oct4433 | 2.55 | 2.38 | 1.57 | 1.96 | 1.62 | 2.02 | 3.17 % / 0.35 | 13.25 % / 1.57 | 44.50 % / 7.62 | 0.592 | 0.560 | 1.521 |
| oct4 | 2.56 | 2.42 | 1.56 | 1.97 | 1.63 | 2.03 | 3.07 % / 0.33 | 12.99 % / 1.50 | 43.83 % / 7.48 | 0.588 | 0.558 | 1.565 |
| refresh0 | 2.52 | 2.34 | 1.57 | 1.95 | 1.62 | 2.00 | 3.18 % / 0.35 | 13.19 % / 1.58 | 44.50 % / 7.62 | 0.593 | 0.560 | 1.525 |
| refresh2 | 2.53 | 2.38 | 1.55 | 1.95 | 1.59 | 2.00 | 3.18 % / 0.35 | 13.30 % / 1.58 | 44.48 % / 7.61 | 0.590 | 0.561 | 1.565 |
| refresh16 | 2.54 | 2.38 | 1.57 | 1.96 | 1.63 | 2.02 | 3.17 % / 0.35 | 13.14 % / 1.57 | 44.47 % / 7.61 | 0.593 | 0.560 | 1.525 |
| refresh125 | 2.59 | 2.44 | 1.58 | 1.98 | 1.64 | 2.05 | 3.17 % / 0.35 | 13.36 % / 1.59 | 44.52 % / 7.63 | 0.594 | 0.560 | 1.485 |
| gain1 | 2.64 | 2.66 | 1.61 | 1.96 | 1.63 | 2.10 | 2.75 % / 0.29 | 13.02 % / 1.56 | 44.46 % / 7.60 | 0.590 | 0.560 | 1.571 |
| gain6 | 2.48 | 2.26 | 1.57 | 1.97 | 1.64 | 1.98 | 3.44 % / 0.40 | 13.26 % / 1.58 | 44.47 % / 7.60 | 0.591 | 0.560 | 1.521 |
| genera_conv | 2.32 | 2.14 | 1.35 | 1.57 | 1.50 | 1.78 | 3.19 % / 0.40 | 10.36 % / 1.47 | 39.09 % / 6.49 | 0.567 | 0.520 | 1.457 |
| genera_all | 2.51 | 2.37 | 1.56 | 1.95 | 1.57 | 1.99 | 3.16 % / 0.35 | 13.15 % / 1.57 | 44.48 % / 7.61 | 0.592 | 0.560 | 1.480 |
| nimbo_off | 2.52 | 2.39 | 1.57 | 1.96 | 1.62 | 2.01 | 3.17 % / 0.35 | 13.30 % / 1.58 | 44.51 % / 7.63 | 0.596 | 0.560 | 1.534 |
| refl_off | 2.56 | 2.43 | 1.59 | 1.96 | 1.60 | 2.03 | 3.16 % / 0.35 | 13.20 % / 1.60 | 44.55 % / 7.62 | 0.581 | 0.560 | 1.574 |

- **Steps are the grain's lever**: 64 to 96 costs 0.18 ms (mean) and takes
  the user's pose from 7.6 to 3.4 levels (blurred) and its turn noise from
  1.58 to 1.20; 128 costs 0.35 ms for 1.5 levels and 0.95. HIGH with 128
  steps (2.38 ms) looks closer to the reference at that pose than ULTRA
  (5.04 ms: 3.2 levels, turn noise 0.92).
- **The block is the cost's lever**: 4 x 4 saves 0.42 ms and its turn noise
  is lower (1.09); 2 x 2 costs 1.1 ms more for little at rest (graze30 0.35
  to 0.19 levels) and more still noise.
- **Lighting (`march_scale`)** costs nothing in these passes and is the
  ground pose's look: 0.44 (LOW) 6.3 levels, 0.67 (MID) 2.5, 1.5 0.85; its
  cost is in the light volume's bake, not measured here.
- **No effect at these poses**: `light_refresh_growth` (every value within
  0.05 ms and 0.02 level), `shell_octaves` but 4-3-3-2 (a little detail
  lost), `weather_nimbostratus`, `reflected`, `genera` "all" against
  "stratiform" (this world has no other genus). Far gain 6 saves 0.05 ms
  more than 3, gain 1 costs 0.07 ms more.
- Not measured: knobs together (each is alone here), other poses for the
  noise, the light volume's bake.

**Applied as the presets** (2026-12-21): LOW 4 x 4, 32 steps, lighting 1;
MID 4 x 4, 64, 1; HIGH 4 x 2, 96, 1.5; ULTRA 4 x 2, 128, 1.5 (the other
knobs as they were). Expected from the table, each knob's change added:
LOW about 0.7 ms, MID 1.6, HIGH 2.2, ULTRA 2.4 (5.0 before); not yet
measured together. `demo_world.py`'s B key cycles them and the presets
before ("-").

## 52. Cheaper cloud light, earlier far steps (#97, 2026-12-21)

**What the light costs.** The method and the table:
[frame_profile.md](frame_profile.md), "The light's parts". At HIGH's
grazing poses the light is 0.8 ms of the march's 2.1-2.5, 0.7 of it the
sun depth: the light volume's reads (near and window end) and, near, the
local steps. The phase, powder and tables are 0.1 ms. So the reads are the
lever, not the arithmetic.

**What came off the light** (HIGH / ULTRA, ms of the march, two runs each,
before → after):

| pose | HIGH | ULTRA |
|---|---|---|
| graze20 | 2.45 → 2.32 | 3.34 → 3.20 |
| graze30 | 2.13 → 2.05 | 3.11 → 2.96 |
| limb | 0.94 → 0.93 | 1.86 → 1.80 → 1.40 (far table) |
| ground | 1.64 → 1.66 | 3.02 → 3.05 |
| in_clouds | 0.87 → 0.86 | 1.40 → 1.39 |

- **Exact** (the phase once per ray and genus, the sky's depth from the sun's
  read): 0.08-0.15 ms at the grazing poses, nothing near. The look at 8 poses
  (the 5 above, radii3, the user's and the ice body's terminator,
  2560×1440): at most 0.04 % of the pixels more than 4 levels off, the
  run-to-run floor. Noise at the user's pose unchanged (still 0.396, flicker
  0.362, turning 1.033 against 0.388, 0.362, 1.034). A first version kept a
  phase per genus in an array: ground +20 %, in_clouds +15 % (a dynamically
  indexed array goes to local memory), replaced.
- **The far table alone past half the shapes' fade** (kept, no knob): 0.40
  ms at ULTRA's limb, 0.03 at HIGH's, nothing elsewhere (the far range is
  short at the grazing poses' 4×2 block). Look at most 0.061 % (ground),
  noise +2 %, 0 %, −1 %. The final review found it also switched the sky
  terms (the column's grey, its reach) at once, which the sheets show
  unmasked, and cut the deck at its own ramp's 0.12: now the march's only
  and not the sheets'. The same 1.43 ms at ULTRA's limb, the look at most
  0.094 % (the user's pose), noise +2 %, 0 %, −3 %.
- **Reusing the sun depth within half a light volume texel** (dropped): at
  most 0.05 ms, under the 0.1 ms gate, and the look moved: 7.2 % of the
  pixels at ground, 12.7 % at the user's pose, 9.4 % at the terminator.

**The far steps from an earlier distance** (`far_step_start`, the far
gain's start as a share of `nearReach`; kept at 1). Against 1, march ms
(two runs each), the share of the pixels more than 4 levels off, noise at
the user's pose (still, flicker, turning; 0.388, 0.362, 1.034 at 1):

| start | HIGH graze20 | HIGH graze30 | ULTRA graze20 | ULTRA graze30 | look graze20 | look graze30 | noise |
|---|---|---|---|---|---|---|---|
| 1 | 2.32 | 2.03 | 3.26 | 3.00 | | | |
| 0.5 | 1.84 (−21 %) | 1.48 (−27 %) | 2.82 | 2.17 | 1.4 % | 6.3 % | 0.387 0.362 1.037 |
| 0.35 | 1.68 (−28 %) | 1.41 (−31 %) | 2.57 | 2.01 | 4.4 % | 17.3 % | 0.380 0.362 1.019 |
| 0.27 | 1.60 (−31 %) | 1.40 (−31 %) | 2.40 | 1.93 | 17.1 % | 19.6 % | 0.394 0.362 1.007 |

The limb, ground and in_clouds poses move by at most 2 %; the other poses'
look stays under 0.5 % (the terminator 0.14-0.48 %). What changes at 30 km
up is the near deck in the view's lower third, 30-80 km away: its bright
tops turn greyer and softer (−8.5 levels where they change at 0.5), the
longer steps sampling their thin lit skin less often. The gate (under 2 %
at every pose) fails at every value, so every preset keeps 1; the knob
stays, live, to compare.

## 53. The clouds' own shading through the middle range (#97, 2026-12-21)

A lit sample's sun depth takes the sun march's two local steps through the
field (its own cloud's shape toward the sun) before the light volume's
reads, up to a view footprint (`CloudSettings.light_local_footprint`, was
`march.LIGHT_LOCAL_FOOTPRINT` 0.04). Past it, the volume alone, whose texels
(1-3 km at 30-200 km) are as wide as a cumulus: the clouds keep their
outlines but every part of them takes the same light, flat (orange at the
terminator). The presets now: none at LOW and MID (0), as far as the
shapes go at HIGH and ULTRA (0.6; the far table's light alone takes over
at half the shapes' fade, footprint ~0.375, §52).

March ms (frame_profile, 2560 x 1440, two runs), 0.04 → the preset:

| pose | LOW | MID | HIGH | ULTRA |
|---|---|---|---|---|
| graze20 | 0.59 → 0.60 | 1.07 → 1.07 | 2.33 → 2.85 (+22 %) | 3.26 → 3.68 (+13 %) |
| graze30 | 0.60 → 0.63 | 1.04 → 1.04 | 2.05 → 2.52 (+23 %) | 3.01 → 3.61 (+20 %) |
| limb | 0.30 → 0.30 | 0.42 → 0.42 | 0.90 → 0.90 | 1.43 → 1.42 |
| ground | 0.38 → 0.38 | 0.65 → 0.61 | 1.67 → 1.66 | 3.07 → 3.09 |
| in_clouds | 0.22 → 0.22 | 0.36 → 0.32 | 0.86 → 0.85 | 1.41 → 1.40 |

- **HIGH's look**: the clouds 30-100+ km away regain their lit and shaded
  faces (16.6 % of the pixels more than 4 levels off at graze20, 14.0 % at
  graze30, 4.6 % at the ice body's terminator, under 0.3 % elsewhere).
  Noise at the user's pose: still 0.399 → 0.388, flicker 0.362 → 0.362,
  turning 1.018 → 1.035.
- **LOW and MID** lose their local steps everywhere for little: at the 4 x
  4 block footprint 0.04 was near the camera (0.04 ms at MID's ground and
  in_clouds, nothing far). LOW's look under 0.04 % at every pose; noise
  0.491 → 0.517, 0.566 → 0.566, 0.867 → 0.854.
- **Then HIGH takes one local step, not two** (`light_local_steps`, ULTRA
  keeps 2; not timed: the user's call). The table's HIGH column is two steps.

## 54. The clouds' light taken again across the terminator (#97, 2026-12-21)

The march takes a ray's light (`cloudSunAndSky`: the sun's colour through
the air, twilight, the sky, eclipses, the terrain's and the rings' shadows)
at its first cloud sample and again once the ray is `light_refresh_growth`
times farther (2× at LOW, 1.25× at ULTRA). At the terminator the light
changes over kilometres, so a ray lit what it saw with the light of where it
entered the clouds: arcs around the camera split the terminator (the user's
ice body pose, `--at-body ice --at 2.09023 -93.24110 56937 -50.2 -26.9`,
game time 6.1 min), worst at LOW. Not the light's height (near and far
cumulus took it 14-16 km up), the light volume, the far table, the terrain
maps or the air in front: taking the light at every sample removed them.
Now, where the sun's cosine is within 0.3 of 0, the light is also taken
again once it has moved 0.01 or the height 500 m (`lightStale`).

How it was found, to redo it on another artifact (`terrain_shots.py
--at-body ice --at 2.09023 -93.24110 56937 -50.2 -26.9 --cloud-time 366
--world-sun`, 1600 x 900, each suspect in a scratch copy of `src` run with
`PYTHONPATH`, compared with `compare_shots.py`; `read_image` gives 0-1, so
the levels are x 255):

- **The reference**: a temporary debug bit that made `lightStale` true at
  every sample. It removed the arcs; the light-refresh preset of a finer
  growth (1.25, least 100 m) at LOW moved only 0.14 % of the pixels, so
  "refresh more often by distance" is not enough: the light must follow the
  sun's cosine. Keep this kind of reference for any lighting artifact: the
  fix is measured against it (the table below).
- **Ruled out**, each with the arc unchanged: the light's height (the
  sample's height written to the colour: near and far cumulus 14-16 km);
  eclipses (visibility 1); the local terrain shadow (1 everywhere); the
  sun's depth, the shading weight and the volume's hold (constant across the
  arc, written to the colour); the air in front (bit 256's flat radiance has
  no arc); the sky column (changes the image, not the arc). Bit 1 (far table
  for the sun's depth) is no test there: the near samples' `farCoverage` is 0.
- The arcs are where a neighbouring ray turned opaque before or after taking
  the light again; the inputs that change over kilometres there are the
  planet's shadow, `cloudSunTint`, `cloudTwilight`, `cloudSkyFade` and
  `globalTerrainShadow`.
- Do not trust the demo's HUD sun elevation off the home planet (BACKLOG).

Pixels more than 4 levels off against the light taken at every sample
(1600 x 900):

| pose | before | after |
|---|---|---|
| ice terminator, LOW | 41.2 % | 0.05 % |
| ice terminator, HIGH | 14.9 % | 0.24 % |
| dusk20 (graze20, the sun on the horizon ahead), HIGH | 4.45 % | 0.50 % |

March ms (frame_profile, 2560 x 1440, the second of two runs), before →
after: dusk20 LOW 0.60 → 0.68, MID 1.13 → 1.25, HIGH 2.91 → 3.15, ULTRA
3.73 → 3.87; graze20, graze30, limb, ground and in_clouds (the sun at 35°,
outside the band) within ±0.04 at every preset. Noise at the user's home
pose unchanged (still 0.282 → 0.283, flicker 0.255 → 0.255, turning 0.755
→ 0.769).

## 55. Far planets' clouds: one near body, the others on their decks (#97, 2026-12-22)

Plan `2026-12-21-far-planet-cloud-tiers`: only the cloudy body the camera
is near runs the cloud raymarch, its light volume and its cloud shadow maps;
every other cloudy body draws its clouds with its decks (the sea
reflection's, shown to the view) and frees those buffers. How it works:
[clouds.md](clouds.md), "Near and far" and "Far planets: the deck tier".
The user's rule for it: video memory counts as much as frame time (3 and 4
GB cards).

**Before and after** (`frame_profile.py --space --vram --gpu-passes --parts
clouds`, 2560 x 1440, RTX 3070, the second of two runs; before = the plan's
base commit, every cloudy body marching; the full table per pose in
[frame_profile.md](frame_profile.md), "Far planets' clouds: after the
tiers"). Frame ms, then CPU (step) and GPU (the rest), then the whole GPU's
video memory:

| Preset | Pose | frame | CPU | GPU | MB |
|---|---|---|---|---|---|
| LOW | ground (planet near) | 4.29 → 4.17 | 3.23 → 2.87 | 1.06 → 1.30 | 1420 → 1218 |
| LOW | moon_planet (none near) | 2.99 → 1.96 | 2.48 → 1.65 | 0.51 → 0.31 | 1430 → 1130 |
| MID | ground | 6.56 → 5.78 | 4.11 → 3.43 | 2.45 → 2.35 | 1557 → 1336 |
| MID | moon_planet | 3.78 → 2.15 | 2.90 → 1.63 | 0.88 → 0.52 | 1570 → 1246 |
| HIGH | ground | 9.08 → 8.27 | 4.43 → 3.85 | 4.65 → 4.42 | 2539 → 2004 |
| HIGH | graze20 | 8.56 → 7.56 | 3.31 → 2.69 | 5.25 → 4.87 | 2553 → 2018 |
| HIGH | moon_planet | 4.35 → 2.41 | 2.97 → 1.71 | 1.38 → 0.70 | 2555 → 1789 |
| HIGH | ice_orbit (none near) | 6.29 → 4.22 | 3.27 → 2.07 | 3.02 → 2.15 | 2575 → 1817 |
| ULTRA | ground | 13.77 → 12.55 | 4.66 → 4.10 | 9.11 → 8.45 | 4383 → 3375 |
| ULTRA | graze20 | 10.39 → 9.19 | 3.44 → 2.81 | 6.95 → 6.38 | 4405 → 3397 |
| ULTRA | moon_planet | 5.28 → 2.83 | 2.99 → 1.75 | 2.29 → 1.08 | 4419 → 2978 |
| ULTRA | ice_orbit (the ice near) | 12.11 → 10.75 | 6.40 → 5.61 | 5.71 → 5.14 | 4441 → 3503 |

- **Memory per far body** at 2560 x 1440: about 100 MB at LOW, 105 at MID,
  255-267 at HIGH and 480-504 at ULTRA (the saving over the number of far
  bodies, and the same as `free:` of the near body gives back). Two far
  bodies at HIGH: 535 MB, 13 % of a 4 GB card; three (none near): 766 MB.
- **Time**: with the planet near, 0.1-0.8 ms at LOW and MID, 0.8-1.0 at
  HIGH, 1.1-1.2 at ULTRA; with no cloudy body near, 1.0-2.5 ms. Two thirds
  CPU (the far bodies' light volumes, maps and march no longer updated), the
  rest GPU (0.2-0.9 ms at HIGH, 0.5-1.2 at ULTRA).
- **The whole frame at LOW from a far pose** (`moon_planet`): 1,130 MB, 37 %
  of a 3 GB card and 28 % of a 4 GB one (1,430 MB before: 47 % and 35 %);
  the desktop's ~185 MB included.

**The per-body figures, reconciled.** Three figures were in the plan's
reports: 168 MB at HIGH (task 1, `frame_profile` `mb:free:`), ~390-400 MB
(tasks 3 and 4) and 406-465 MiB freed (task 3bis). They measured different
things:
- task 1 measured under the leak (task 3bis's causes A and B): freeing left
  the march's cards in the binders' lists and the maps' and light volume's
  textures bound to their receivers, so part of each body's memory was not
  given back (the maps 0 of 40 MiB, the light 16 of 24). Its 66 / 70 / 168 /
  305 MB are an undercount;
- tasks 3, 3bis and 4 measured a stand-alone planet (`nvidia-smi`, a test
  script) with `CloudSettings()`'s defaults and ULTRA's shadow sizes (light
  slices 256, maps 2048): between HIGH's and ULTRA's figures here.

Measured one way now (`frame_profile`, the leak fixed, in the game's world):
the before/after difference over the far bodies and the near body's
`mb:free:` agree, 100 / 105 / 260 / 490 MB a body at LOW / MID / HIGH /
ULTRA.

**The flight** (`perf_flights.py`'s new `handover`: from 300 km over the
home planet to 2,000 km over the moon and back in 20 s, the distance a
constant factor a second, looking at the planet; recorded frame by frame,
2560 x 1440, real time, the second of two runs; wall ms):

| Preset | frames | median | p95 | bound (p95 + 2) | worst handover frame |
|---|---|---|---|---|---|
| HIGH, before the split | 8,738 | 1.79 | 5.04 | 7.04 | 8.25 (going near) |
| HIGH | 8,757 | 1.78 | 5.04 | 7.04 | 5.9 (the warm-up's build), 12.8 with a GC (below) |
| ULTRA | 7,455 | 1.85 | 7.40 | 9.40 | 7.18 (the light volume's bake, GPU) |

- **To redo (2026-12-22):** the flight and the handover distances below were
  measured with the old thresholds (`march_warm` 0.45 below the fade). They
  are now `deck_fade_start` 0.6 < `deck_fade_end` 1.0 < `march_warm` 1.3
  (taken under 1.3, released past 1.56, the fade at 1 by then): rerun the
  `handover` flight at HIGH and ULTRA and update this paragraph.
- **The handovers** happen at footprint 0.54 going out (about 2,850 km up at
  HIGH: the near body leaves past 1.2 x `march_warm`; the decks fade in
  over 24 frames, then the march, the light volume and the maps are freed in
  the next three) and at 0.45 coming in (about 2,350 km: the body near, the
  march warm 3 frames later, shown 35 frames later, faded in over 24). Going
  out costs nothing visible (worst 3.1 ms at HIGH, 3.9 at ULTRA).
- **The spike that was split.** Going near made the shadow maps and the
  light volume in `set_tier` and ran the march's first warm-up stages
  (`clouds build buffers`, `clouds build inputs`, 2.5 ms) in the same frame:
  `clouds` 3.7 ms of CPU and `panda render` 2.5 ms (the new buffers' GL
  objects), 8.1-8.25 ms in both runs. Now the maps are made one frame, the
  light volume the next, then the warm-up (`PlanetClouds._to_make`; test
  `test_going_near_spreads_its_work_over_frames`): 3.4, 3.3 and 5.9 ms.
- **A Python collection at the handover.** Every run has a generation-1
  collection (`gc gen1` span, 4.1-6.7 ms) a few frames after the planet
  comes near (the warm-up's allocations trip it); in the second HIGH run it
  fell on the build frame: 12.8 ms (6.7 of it the collection; 6.4 ms in the
  first run, where it fell on a frame of its own). The same flight's other
  generation-1 collection, at the turn by the moon with no handover, costs
  8-9 ms. Not split here: Python's collector is the frame's, not the tiers'
  (BACKLOG).

**The +59 MiB plateau of task 3bis** (ten `set_tier` far/near cycles of a
stand-alone planet at 2560 x 1440, `nvidia-smi`, and Panda's prepared
objects, `get_prepared_objects()`): the video memory ends +0 and +2 MiB
after the first two cycles, then +58-59 MiB flat from the third, and the
freed state reads -407 MiB instead of -465 from then on; the prepared
counts are the same after every cycle (32 textures, none queued, 25 vertex
buffers, 11 shaders, 8 samplers, 12 windows and buffers; 20 textures and 2
windows freed). Flat counts with a flat +59 MiB: the driver keeps a pool
after the first reuse, not a retention by the game. Task 3bis's per-cycle
leak before the fix was +128 MiB a handover (+1283 MiB over ten); the
transient +122 MiB on some march attach cycles is a free the driver does a
cycle late.

**Changed in the measurement scripts**: `frame_profile.py`'s `vram_mb` lets
go of the GPU timer's regions before it reads (they kept freed passes
alive), and its `free:<body>` leaves a far body freed.

## Not covered

The sea's parts are measured in §16; its reflection pass re-renders the
scene (terrain, sky and clouds; M takes the terrain out of it), measured as a
whole in the [performance backlog](performance_backlog.md).
