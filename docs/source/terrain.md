# Terrain

[`world_builder.terrain`](https://github.com/JoeDalton/WorldBuilder/tree/main/src/world_builder/terrain/)
is procedural planetary terrain on a true sphere, seen from orbit down to the
ground: heightmap-based, with climate-driven biomes, hand-made stamps,
cube-sphere quadtree LOD and collision queries. SpaceFlight does not use it
yet.

```
python scripts/demo_world.py              # 3D flight: planet, moon, orbit to ground (controls in the script)
python scripts/demo_world.py my_world.yaml --body planet --lat LAT --lon LON --alt M   # a world file, from another place
python scripts/find_landforms.py          # places over dunes, mesas and canyons
python scripts/terrain_shots.py           # fixed poses, to PNG
python -m world_builder.terrain.preview   # globe and top-down maps of every shipped planet, to PNG
python -m world_builder.terrain.preview --weather   # each globe under its clouds' weather
python -m world_builder.terrain.bench     # chunk, LOD and worker timings
python scripts/flight_bench.py            # frame times in scripted fast flights
python scripts/make_sample_stamps.py      # regenerate the sample stamp images
pytest tests/test_terrain_*.py tests/test_depth.py
```

The demo, the shots, the preview and the bench take `--radius` (metres).

## Layers

| Layer | Modules | Notes |
|---|---|---|
| Planet definition | `noise`, `chart`, `planet`, `biomes`, `stamps`, `level` | Pure functions of a **direction on the unit sphere**, in float64 numpy. The renderer and the collision queries read the same planet. |
| Chunks | `cubesphere`, `chunkgen`, `quadtree`, `workers` | The six faces of a cube pushed onto the sphere, each a quadtree of tiles with 65×65 vertices plus skirts. Generated in spawned worker processes: uncovered ground first (coarse first), then the tiles largest on screen, in view before behind. The LOD pass runs in the native library when it is built (`quadtree.NativeLodSelector`). |
| Rendering | `mesh`, `materials`, `terrain`, `shaders/`, `world_builder.depth` | Panda3D. True geometry, camera-relative placement, depth split between two cameras, biome texture arrays, sunlight through the planet's own air, the ocean's tonemap, and every atmosphere along the sight line (`world_builder.atmosphere`). |
| Queries | `query` | `height_at`, `altitude`, `normal_at`, `sphere_contact`, `segment_intersect`, `material_at` on planet-frame positions, all on the same triangles that are drawn. |
| Collision | `collision`, `native` | `Terrain.enable_collision`: a native Panda collision solid over the drawn chunks, for a game's `CollisionTraverser`. |

### Planet scale

The radius is the one knob (`PlanetSpec.radius_m`, the body's `radius_m` in a world file,
`--radius` on the tools). It defaults to 600 km, a Kerbin-sized world.

- **Planetary features scale with the radius.** The warp, continents, mountain
  ranges and climate bands are given for a 600 km planet and multiplied by
  `planetary_feature_scale` (radius / 600 km unless set). An Earth-sized planet gets
  ten-times-bigger continents rather than ten times as many.
- **Mountain height** follows the square root of that scale, the factor
  kept within 2/4.8 to 7/4.8: 2 to 7 km for the default 4.8 km crests.
- **Ground-level character does not scale:** hills, detail, local climate
  patches and biome rules are in metres, so the ground looks the same at
  any radius.
- **The chunk grid follows the radius** (`cubesphere.grid_for`): enough levels
  for the finest spacing to stay near 2 m. That is 14 levels at 600 km, 17 at 6371 km.
- **The finest tile** is `QUADS` (64) quads of that spacing: 1.8 m spacing and
  115 m tiles at 600 km. The knob is `cubesphere.TARGET_SPACING` (2 m; the grid
  rounds to the nearest power of two). At runtime, `TerrainSettings.min_level`
  (`Terrain(settings=)`, `set_settings`; HIGH drops one level, MID two, LOW four, ULTRA none)
  stops refining at a coarser level, and collision follows. That and the
  terrain's other cost knobs (LOD distance, texture distance and filtering,
  caches, upload budget) are listed in [Quality settings](quality.md).
- Below a 150 km radius, features stop shrinking.

### Elevation

The elevation is built up in stages:

1. A domain warp.
2. Continents, with a sea bias set so that `ocean_fraction` of the planet lies below sea level.
3. Tectonic plates (`terrain.plates`): mountain belts, ridges, rifts and the
   pull of each plate's crust on the continents.
4. Mountain ranges: massifs of ridged mountains along the plates' belts (and
   a few inside plates, from a noise mask).
5. Hills, then detail, scaled by the region's character and, near the sea,
   its coast style.
6. Desert landforms on arid land (`terrain.landforms`): dunes, and
   tablelands (canyons, mesas, buttes, spires).
7. Without a sea, the ground offset (`PlanetSpec.ground_offset`): all the
   ground raised by the continental curve's lowest point (5,500 m on the
   shipped planets), so none lies under sea level. The sky, the air and the
   shadows take the sea-level sphere as the ground: a basin under it showed
   a black band below the horizon (issue #67). The height bounds move with
   it; so must what a world file places by altitude (the ice and desert
   planets' clouds went from 2,200 to 7,700 m, the desert's mean temperature
   from 31 to 66.75 °C, by the lapse rate). The ice planet is colder for it.
8. Stamps.

**Plates.** A planet has `ElevationParams.tectonic_plate_count` of them (14; 0 for none,
as on the moon): the Voronoi cells of jittered Fibonacci points, their edges
bent by a warp, each turning about its own Euler pole. Where two plates meet,
their relative motion makes the boundary:

- **closing**: a mountain belt (`mountain_belt_half_width_m` either side), lifting the
  continental field so it stands on land: coastal ranges and island arcs;
- **opening**: a mid-ocean ridge at sea, a rift valley on land;
- **sliding**: long, smooth coasts.

Each plate's crust (continental or oceanic) pulls the continental field, so
some coasts follow plate edges. All of it is in the low band: every pair of
nearby plates adds its belt with a weight that is zero before the pair stops
being nearby, so nothing jumps at triple junctions.

**Ranges.** A range's summit level rises and falls along it (massifs and
passes), and the ridged crest field goes through a profile with broad valley
floors, steep flanks and sharp crests.

**Character and coasts.** Two regional fields: *character* runs from plains
(hills and detail almost gone) to rough country; *coast style* runs from
smooth (near the shore the hills fade, so the coast follows the continental
field) to rugged (islets and inlets).

**Deserts.** Arid land is where the climate at sea level would make desert
(`biomes.aridity`). Each landform is a toggle in `ElevationParams` and costs
only where it is:

- `has_dunes`: sand seas on every arid plain, at any height, but only on
  otherwise flat ground: no range, no tablelands (the hills are
  flattened under them). On the desert planet they cover most plains. The
  dunes are those of the Sandastray game: nine stretched noise layers, 42 m
  to 1.4 km, combined in order by min (sharp crests), add and multiply, with
  one grain; 100-150 m from trough to crest (`dune_size_factor`, `dune_height_m`).
  The steepest crests turn to rock. Coarse chunks fade the layers finest
  first, keeping the mean height;
- `has_tablelands`: in some regions of the arid uplands, a layered plateau cut
  up by erosion. The tables are the cells of a warped Voronoi noise (about
  4 km, `table_spacing_m`), 200-700 m above their valleys (`table_height_range_m`), with
  gently hilly tops. A regional erosion stage widens the valleys: young
  country is narrow canyons between broad tables, old country is plains
  where whole tables have gone, leaving rounded mesas, and buttes and
  spires (`spire_spacing_m`) standing on the plain. The walls take their shape
  from the planet's rock strata (`terrain.strata`): level layers 20-250 m
  thick, hard ones standing as 80° cliffs with a ledge on top (shedding
  outward at 8°), soft ones as 50° slopes, and a 30° talus at the foot.
  Coarse chunks average the cross-section over their spacing, so the cliffs
  blur instead of stepping.

**Strata colours.** The layers are tinted (placeholder colours: grey, red,
ochre, buff, pale, brown), and the shader tints the ground by altitude from
the same table, only in the tablelands (a mask in each vertex: the sixth
biome byte, beach being the rest of the weights): the same bands at the
same height on every wall, faint on the flat floors and tops.

`scripts/terrain_metrics.py` prints numbers for the look of each shipped planet:
the share of flat land, slope percentiles, the coastline's box-count
dimension, peaks per area of mountains, and land heights.

Detail is band-limited to the chunk's vertex spacing: octaves shorter than
about four samples fade out, so coarse chunks never alias. Dunes fade by
harmonic, the same way; the tablelands average their walls' cross-section
over the spacing, so the cliffs blur instead of stepping. Fields with nothing
shorter than about 10 km (the "low band") are sampled on a lattice of each
cube face (230 m at 600 km, scaled with the features) and interpolated. That
costs under 5 cm of error and saves about half the time.

### Biomes

Temperature and humidity come from low-frequency noise. Each planet's `climate` sets their mean and spread, which is how you bias a planet (`worlds/desert.yaml`, `forest.yaml`, `ice.yaml`, …).

On top of that:

- Altitude cools the temperature at 6.5 °C/km, so peaks get snow.
- Slopes steeper than about 35–48° turn to rock. The slope is measured against the local vertical.
- On planets with an ocean, ground up to 6 m above sea level becomes beach.
- Paint masks are applied last.

### Hand-made content

The hand-made pieces are listed in the terrain block of a [world file](world_file.md)
(`terrain.stamps`, `paints`, `density_paints`); `worlds/planet.yaml` is the
shipped example, its images in `worlds/stamps/`.

- **Stamps** are 16-bit grayscale PNG heightmaps.
- **Paints** are colour PNGs that force biomes.

Each stamp or paint is placed by latitude and longitude, with a size and
rotation; a paint can
reuse a stamp's placement. Stamps blend in one of these modes: `replace`,
`add`, `max`, `min`, or `flatten` (level to the ground height at the stamp's
centre), fading in over `falloff_m` from their edges. Coarse chunks read
a box-filtered mip of the image, so a stamp never aliases.

## The cube-sphere

Chunk keys are `(level, face, i, j)`.

- Level 0 is the finest. The top level is a whole face, so the planet seen
  from far away is just its six root chunks, or their children.
- The cube is equal-angle: face coordinate `a` maps to `tan(πa/4)`. Grid
  lines are great circles, and cells range from 0.71× to 1× the nominal spacing.
- Samples sit at integer indices along each face. Neighbouring chunks of any
  level share their edge samples exactly.
- Across a face seam, both faces compute bit-identical directions. Heights
  differ by millimetres there, because each face has its own low-band
  lattice; the skirts hide that, as they hide the T-junctions between levels.
- On the four equatorial faces, texture u runs east and v north. Textures
  are rotated across the other seams.

### LOD

- A tile splits when the camera is nearer than K = 2 times its size, and
  merges back only 15 % farther out. The distance is measured to a box in
  the tile's own tangent frame, bounded by its height range.
- Tiles wholly behind the planet's bulge are culled, using exact sphere
  geometry, as are tiles wholly beyond `max_distance` when it is set. The
  bulge is the body's lowest ground (sea level with an ocean), and a root
  not generated yet is assumed to span the body's whole height range: both
  come from the body (`height_bounds`, see [Other bodies](#other-bodies)).
- Away from face seams, a ring holds about 66 tiles per level, as on the
  flat chart. Near a seam, the two faces' grids don't align and both
  contribute partial rings.
- A parent is never replaced before all its children are ready.
- **Two meshes per chunk.** A chunk's node holds its full grid (64 x 64
  quads, `triangle_indices()`) and a coarse one over the same vertices: every
  other one, a quarter of the triangles (`triangle_indices(COARSE_STRIDE)`,
  the skirt from every other edge vertex). Both index buffers are shared by
  every chunk. The passes that want the ground's shape but not its detail draw
  the coarse mesh alone (`mesh.COARSE_PASSES`): the sea's reflection
  (blurred, at a fraction of the view's resolution; the clouds' depth passes
  did too until they went, FRAME_COST_PLAN.md Task 7). The view's cameras draw the full one (performance.md §34).

## Other bodies

The terrain draws any **body**: what a spec's `evaluator()` returns. A
`PlanetSpec` gives a `Planet`; an asteroid's `RockSpec` gives a `RockBody`
(`world_builder.asteroids.rock`, see [Asteroid fields](asteroids.md)). The
chunk pipeline, the LOD pass, the queries and the collision only ask a body
for:

- `spec`: its radius, `has_ocean`, `has_vegetation`, `paints`, and
  optionally `radial_light` (False: lit as an object, below);
- `grid`: its `CubeGrid`;
- `height_bounds`: its lowest and highest ground, metres from the radius.
  A planet's are -7 km and +9 km; a 200 m rock's are about -110 m and
  +1.5 m. Using the planets' for a small body culled most of it and
  over-refined the rest;
- `sample_face_grid(face, ka, kb, step)`, whose `GridSample` may carry its
  own biome weights (a rock: snow for its ice, rock for the rest), and
  `sample_dirs`.

**Small bodies.** `grid_for(radius, uv_period)` takes the texture period: a
face edge spans a whole number of it. Planets keep 4,096 m (every biome's
tiling divides it); a rock uses 128 m, so its rock and snow textures (4 m
tiles) are not stretched 13-52 times as they were below 500 m.

**Orientation.** `Terrain(orientation=)` and `set_orientation(q)` turn the
body (world from planet frame, a unit quaternion), every frame for a
spinning asteroid. Chunks, cells, the chunk table, queries and collision
stay in the planet frame: the camera and the view direction are turned into
it, the root carries the rotation, `to_planet` / `to_render` turn, and the
vertex shader turns the faces' texture axes (`cube_faces.glsl`). The cost is
constant per frame, whatever the chunk count. A sea on a turning body is not
supported (its frame assumes planet axes).

**Lighting as an object.** A body whose spec sets `radial_light = False` (a
rock) has no day and night by its vertical: each face is lit as it faces the
sun and the sky light comes from all round, as the instanced asteroids are
lit. `Terrain(tonemap=False)` encodes for display without the ACES tonemap,
next to models lit by Panda3D's fixed-function lights, and
`Terrain(textures=)` shares texture arrays already on the GPU (an asteroid
field's rocks share the field's).

## Coordinates and precision

Positions are float64 metres in the **planet frame**: the planet centre is at
the origin, axes are fixed to the planet, and +Z points to the north pole.
Nothing in the renderer depends on that frame being static. Rotating the
terrain root later would rotate the planet.

Panda transforms are float32, so the world moves around the camera rather
than the camera through the world:

- The camera stays at (or near) the render origin.
- The terrain root is offset by `origin − camera`, computed in float64.
  `origin` is the camera snapped to a 3D grid: 4 km up to 64 km of
  altitude, then doubled as often as needed to stay at least altitude / 16,
  so orbital speeds do not re-place every tile each frame.
- Tiles hang under cell nodes, and cells under the root at
  `cell centre − origin`:
  - a cell is a tile's ancestor about 32 km wide (`terrain.CELL_SIZE`, level
    8 here), for every finer tile;
  - the coarser tiles, drawn only far away, share one cell at the planet's
    centre.
  - A tile sits at `centre − cell centre`, set once at upload, and its
    vertices are float32 offsets from its own float64 centre.
  - When the origin snaps, only the cells move: a few dozen nodes instead
    of every uploaded tile (which made a 5-13 ms frame every 4 km in low
    flight).
- `Terrain.to_render(p)` places any other planet-frame object the same way.

| Tile | Size | float32 vertex resolution |
|---|---|---|
| Leaf (level 0) | 115 m | under 1 mm |
| Level 6 | 7.4 km | about 2 mm |
| Face root | 940 km | about 6 cm (only ever seen from far away) |

A tile's offset from its cell adds as much again: about 1 mm under a 32 km
cell, a few centimetres under the planet's (tiles ≥ 30 km away).

### Depth

`world_builder.depth.ReversedDepthCamera` draws the view once with a
reversed, infinite projection (near at 1, infinity at 0) into a 32-bit float
depth buffer: depth error about 1e-7 of the distance at every range, the
ground under the camera and a moon thousands of kilometres off in one view
(#57; it replaced the split cameras, KSP's scaled-space trick, which drew the
view twice). The terrain needs nothing of its own: it draws through Panda's
projection. See [World](world.md), "Order and the depth camera".

## Lighting

`Terrain(sun_direction=, sun_colour=, ambient=)` and `Terrain.set_sun` take
the sunlight *above any air* and the sky light, both linear.

- **Through its own air.** With `atmosphere=` (the index of its own
  atmosphere in `atmospheres=`), the shader passes the sunlight through that
  air (`atmoSunlight`): reddened near the terminator, gone in the planet's
  shadow. An airless body just has a soft day/night line.
- **Sky light fades through twilight**, as the sun goes from about 12°
  above the local horizon to 12° below it, so the night side is dark rather
  than lit by a blue sky.
- **Aerial perspective** comes last, in linear light before the tonemap:
  the terrain is seen through every atmosphere the sight line crosses.
- **Shadows.** Other bodies' eclipses, the planet's clouds' shadow and the
  mountains' (a shadow map per body, `terrain.shadow_map.ShadowMap`) dim the
  sunlight: see [Shadows](shadows.md).
- **The ground's BRDF.** With `TerrainSettings.pbr` (live, a uniform), land
  is lit by the physically based BRDF the game's models take
  (`terrain/shaders/pbr_light.glsl`, derived from panda3d-simplepbr's; see
  [Lighting on objects](object_lighting.md)): GGX, Smith-GGX visibility,
  Schlick's Fresnel, a dielectric (metal 0), the biomes' roughness and
  ambient occlusion from their texture sets, and the sky light reflected
  through Karis' analytic split-sum fit. Its units are `objectLight`'s, so
  a rough ground is as bright either way: what changes is the specular,
  a sheen at grazing angles and at a low sun, glints on smooth ground.
  Off, `objectLight`'s gloss. The forest's ground keeps its sun and sky
  shares apart (`groundLight`, for `forestLight`); the far water keeps its
  own light and Fresnel either way. The trees take the same switch (their
  leaves' specular, [Vegetation](vegetation.md)); the asteroids their own,
  `AsteroidSettings.pbr`.

  On at every preset: it costs nothing measurable. `terrain_shots.py`'s
  `ground` and `coast` at 2560 x 1440 (the ground over most of the frame),
  four rounds each way, median frame ms: off 9.53, 9.59, 9.98, 9.59 and
  9.05, 9.07, 9.38, 9.13; on 9.62, 9.62, 9.60, 9.62 and 9.14, 9.14, 9.11,
  9.12. The frame's ground is about 1% brighter on average (at most 7/255
  of display colour), from the specular's grazing sheen.

## Several planets

A world can hold several bodies: one `Terrain` each, all updated with the
same camera.

```python
executor = ChunkExecutor()                      # one worker pool for all
atmospheres = Atmospheres()                     # the planet's air
atmospheres.add(spec.radius_m, AtmosphereParams())
planet = Terrain(render, spec, executor=executor,
                 atmospheres=atmospheres, atmosphere=0)
spec_moon = load_planet("moon")                 # worlds/moon.yaml's terrain
moon = Terrain(render, spec_moon, executor=executor,
               atmospheres=atmospheres,         # seen through the planet's air
               position=(3.0e6, 9.0e6, 1.0e6), materials=planet.materials)
for terrain in (planet, moon):                  # every frame
    terrain.update(camera_world)                # float64, world frame
atmospheres.update(camera_world)
```

- **Frames.**
  - The world frame is shared, and `Terrain.position` is each body's
    centre in it (float64, settable, so orbits can move it later).
  - Each terrain's queries, chunk centres and `to_render` work in its own
    planet frame (centre at the origin, same axes);
    `terrain.to_planet(p_world)` converts.
  - float64 is fine at solar-system scale: about 30 µm at 1 AU.
- **One worker pool.** `ChunkExecutor` serves one channel per terrain. Each
  channel has its own spec, version, wanted list and results. Each free
  slot goes to the channel with the fewest tasks in flight, so a distant
  moon's handful of coarse tiles is not stuck behind the planet's thousands.
- **Memory follows the view.** A terrain keeps at most
  `TerrainSettings.store_size` / `node_cache_size` tiles (2,000 / 1,200 at
  HIGH), and below that, 3× what its current selection
  needs (at least 256). A planet you fly away from releases its ground; a
  moon seen from the planet costs about 6–15 tiles.
- **Depth.** One reversed camera (`world_builder.depth`) keeps the depth
  error about 1e-7 of the distance with a float buffer: a moon 21,000 km away
  costs nothing on the ground. Its cull distance (`depth.system_far`) reaches
  the farthest visible body.
- **No atmosphere:** leave `atmosphere=` unset (no air of its own). Give
  such a body bare sunlight and almost no ambient light (`set_sun`); it is
  still seen through the other bodies' air when a sight line crosses it.
- **Barren worlds:** `PlanetSpec.has_vegetation=False` removes grass and
  forest, and desert takes whatever snow leaves. The `moon` planet (`worlds/moon.yaml`) is a
  200 km airless ball of sand, with rock only on cliffs.

A body seen through another's air is dimmed and tinted by it: from the
planet's surface by day the moon is a pale disc in a blue sky (see
[Atmosphere, sky and planet clouds](atmosphere.md)).

## Sea, sky and clouds

- **The terrain draws its own sea** on planets with `spec.has_ocean`
  (see [Sea](ocean.md)). `terrain.vert` lifts every vertex under sea level
  to the water, raised by the swell, and keeps its depth for the shading.
  The chunks with water hang under `Terrain.sea_root`, so the near look's
  shader (`Terrain.set_sea_near`, set by a `Sea`) costs land nothing.
  Each chunk tells the shader its centre and its resolution
  (`uChunkCentre`), so the swell is computed in the planet frame and
  flattens with the chunk's level.
- **LOD and culling.** The LOD measures the ground's own range, seabed
  included, so open sea stays coarse. Each chunk's culling box covers what
  is drawn: the water and its swell.
- **Draw order.** The chunks draw front to back in their own cull bins,
  before the opaque bin, so near ground hides what lies behind it before
  that is shaded: the dry ground's (`terrain.TERRAIN_BIN`), then the chunks
  with water's (`TERRAIN_SEA_BIN`). In one bin sorted by distance alone, the
  two shaders alternated from chunk to chunk, each chunk a whole state
  change (0.3 ms of the main thread a frame low over the sea).
- **One state for every chunk.** A chunk's own shader values (centre and
  swell band, uv origin and step, skirt depth, level, face) are in the
  terrain's chunk table, a float texture with one slot per uploaded chunk;
  each vertex names its slot (`biome_b`'s last two bytes, written at upload,
  the skirt flag in the top bit). Inputs per chunk node made Panda draw each
  chunk in a state of its own: ~2 ms a frame low over the planet.
- **The terrain is reflected by the sea.** The sea's reflection camera
  draws the scene a second time; `TerrainSettings.reflected` off (LOW's)
  hides the terrain from it by `depth.REFLECTION_CAMERA_MASK`. Its clip
  plane at the water is applied by the terrain's vertex shader
  (`gl_ClipDistance`), since a custom shader does not get it for free. The
  same shader clips the wet vertices out of that pass, so the sea does not
  reflect itself.
- **Sky, haze and the limb** come from the planet's atmosphere (single
  scattering), and the clouds from one planet-wide density field: see
  [Atmosphere, sky and planet clouds](atmosphere.md). The terrain takes
  `atmospheres=` (the world's) and `atmosphere=` (its own index, for its
  sunlight); there is no separate haze any more.

## Textures

Put PBR sets in `src/world_builder/terrain/textures/<biome>/` for the six biomes: snow, rock, grass, forest, desert and beach. Files are recognised by name, case-insensitively (`*colour*` / `*diff*` / `*albedo*`, `*normal*` / `*nor_gl*`, `*displacement*` / `*height*` / `*bump*`, `*rough*`, `*AO*` / `*AmbientOcclusion*`); names with preview, metal, spec or opacity are skipped. The roughness and the occlusion feed the ground's BRDF (`TerrainSettings.pbr`, [Lighting](#lighting)); ground is a dielectric, so a metal map has nothing to add.

The ambientCG and Poly Haven naming schemes both work, and a DirectX normal map is detected from `dx` in its name. Any biome or map that is missing falls back to a procedural placeholder. `textures/textures.yaml` sets each biome's tile size (`tile_m`, a power of two up to 512 m), normal convention (`normal: gl | dx`) and albedo `tint`, and the layer size cap (`max_size`).

## Collision

`Terrain.enable_collision(into_mask, name="terrain", owner_tag="owner", max_distance=20_000)` makes the drawn terrain solid to a game's own `CollisionTraverser` (traversing `render`). It adds one into-only `CollisionNode` holding a native `CollisionTerrain` solid (`terrain/native/terrain_collision.cpp`).

The solid answers for every drawn chunk within `max_distance` of the camera. Chunks are registered as the LOD selection shows them and dropped as it hides them.

**What the game gets:**

- **Spheres** (ships, ordnance, sensors) and **segments** (lasers) get ordinary `CollisionEntry` objects, so event and queue handlers work unchanged.
- **At most one entry per collider per frame**, with the surface point and the normal of the very triangle drawn there. With the sea, the drawn water is solid, swell included (`Terrain.set_swell`, which a `Sea` calls every frame), and its normal is the drawn triangle's.
- **No holes at LOD seams.** Each direction is answered by exactly one drawn chunk.
- **Material:** the node's owner tag is a `TerrainSurface`. Its `material_at(point, relative_to=None)` names the ground at a hit point: `"water"`, or the dominant biome's name.

**Where the node goes:** it hangs beside `Terrain.root`, not under it, and copies the root's transform each frame. Under the root, its collide mask would send the traverser through every chunk node for every collider.

**Cost:** on the earthlike planet, with 64 ships, 33 active sensors and 300 lasers within 5 km of the camera, the terrain adds about 0.6 ms to a traverse, and 1.1 ms with every ship and laser hugging the ground (`scripts/collision_bench.py`). `scripts/collision_viewer.py` shows the same load live in a window: contacts, normals and the traverse time.

The library ships in the Linux (x86_64, aarch64), Windows x64 and macOS (universal2: Intel and Apple silicon) wheels, built against Panda3D 1.10.16 (the version world_builder pins). From a source checkout, `invoke native` builds it, and `invoke develop` does so too (see [the native library](native_build.md)). `enable_collision` raises `NativeCollisionError` when it is missing or built for another Panda3D series.

`include_ocean=False` makes the seabed solid instead of the sea surface. The drawn chunk meshes themselves are never collision targets: their into-mask is off.

**Loading:** only drawn ground is solid, and the ground around a new camera position takes seconds to load (about 10 s from nothing on the earthlike planet). `Terrain.loading` is True while the last LOD pass still wanted chunks it needs. A game's loading phase should wait for it to stay False for a moment: in flight it turns on briefly whenever detail refines.

`TerrainQuery` stays the Python path for one-off queries (`altitude`, `height_at`, and so on): numpy for many points, plain floats for one (an altimeter's, a game's altitude every frame: ~13 µs).

## Paths to SpaceFlight

- **Collision:** `terrain.enable_collision(into_mask)` with SpaceFlight's terrain into-mask. The existing `ship-into-terrain`, `laser-into-terrain` and sensor handlers then see the planet. `munition_into_terrain` picks its sparks with `owner.material_at(hit_point, root_node)`. SpaceFlight's own sea `CollisionPlane` is no longer needed where there is a terrain: the sea is solid where it is drawn. Gravity and a radial "up" for flight are a separate matter, not needed for collision.
- **Loading phase:** a level should wait for `not terrain.loading` (held for a moment) before ships fly near the ground, since ground that is not drawn yet is not solid.
- **Camera:** SpaceFlight already keeps the player at the render origin
  (`recenter_render_origin`). The terrain's root must hang under `render`,
  not the game root, and be updated after that recentring with the camera's
  float64 planet-frame position.
- **Depth:** the world's `ReversedDepthCamera` draws the view; `app.camLens`
  stays a standard lens for picking and `lens.project`. A shader writing
  `gl_FragDepth` itself must follow its convention
  (`shaders/depth_convention.glsl`).
- **Ocean and clouds** are the planet's own: `World` builds them with the
  body's radius (`BodyLook.ocean`, `BodyLook.clouds`), or build `Sea` and
  `PlanetClouds` with the terrain's.
