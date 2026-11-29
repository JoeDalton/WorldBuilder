# Asteroid fields backlog

Improvements found but not made, so the fields could move on (October 2026).
The design is in [Asteroid fields](asteroids.md).

## Decisions pending

- **Clump pockets in the haze.** The haze averages the clumps (see Clumps
  under Haze). Proposed: the scatter's own clumping function, computed
  natively on a few camera-centred grids (each level twice as wide; in the
  ring's plane, 3D for a box or a ball), recomputed on the workers as the
  camera moves, read by the haze's samples. Its pockets would match the
  rocks' exactly; a GLSL noise could not (the CPU's 64-bit hash). Waiting
  for a go.

## Rock shapes

The prototypes are potatoes: an ellipsoid, lumpy noise, faint ridges and
craters, with the fine detail in the normal map only. That is enough for now.
Ways to make them better:

- **Sharp ridges.** Ridged noise has V-shaped crests that interpolating
  between vertices cannot follow at any resolution: at the first default
  amplitude (0.05 of the radius), every level of detail stayed about 0.05 off
  the finest, which made the intermediate levels nearly useless. The default
  is down to 0.02. To get crests back, soften the noise's absolute value (a
  smooth `sqrt(x² + ε²)`), or move the ridges into the normal map only.
- **Silhouettes.** The finest mesh (32 quads per face side) is still about
  0.025 of the radius off the full detail: 5 m on a 200 m rock, 50 m on a
  2 km one. The normal map hides it in the shading, not in the outline. The
  64-quad level (ULTRA) halves it. Rocks from 200 m up get the terrain's
  level of detail near the camera (phase 6).
- **Generation time.** About 230-300 ms per prototype on one core (the
  binary and bent families evaluate more noise): 32 prototypes take about
  3.3 s across the workers at level load. The vertex normals
  evaluate the shape five times per vertex; the finest level could reuse
  neighbouring vertices instead (as the normal map does), and the radius
  function could go native.
- **Normal map seams.** Each face's normal map is clamped at its edge, so
  filtering stops at face seams: a faint line can show on a very close
  rock. A cube-map array (GL 4.0) or a one-texel border copied from the
  neighbouring faces would remove it.
- **Tumbling from the shape.** `Tumble.ratio` is a distribution;
  "from_shape" (I1/I3 - 1 from each prototype's ellipsoid axes) would tie
  tumbling to how elongated each rock is.
- **Unique rocks.** Every rock is one of a few prototypes, turned and
  scaled. Phase 6's terrain rocks add per-rock detail up close; instanced
  rocks could vary too, through a per-instance offset into a noise in the
  shader.
- **Overhangs, arches and caves.** A radius function cannot have them: these
  are the hero rocks (designed for in the plan, not built).
- **Crooked rocks cost a little more to draw.** Their coarse meshes are
  further from their finest (more large-scale relief), so nearer rocks take
  finer levels: the `cube` flights' p95 rose about 10-15 % (3.7 ms cruise,
  4.6 ms outside).
- **Grazed slivers.** The native segment test marches every half mesh
  spacing: a laser grazing a bump thinner than that (about 5 % of the
  radius at 16 quads) passes through it to the next entry. Bulgier shapes
  make such grazes likelier; a finer march near the bounding sphere's entry,
  or a triangle test of the cells crossed, would catch them.

## Drawing

- **Whole table uploads.** Only new rows are written on the CPU, but Panda
  1.10 uploads the whole texture (64 bytes a slot, 20-30 MB for a ring's
  rocks) each time some changed: every third frame while flying through a
  ring. One texture per size class, or a ring of row blocks, would bound
  it. Measured 2026-11-29 flying the `ring` at 50 m a frame: the frames
  whose windows move wait 1.9 ms more on the GPU (5.7 against 3.8 ms), the
  CPU's upload itself 0.24 ms.
- **Spikes in fast flight.** At 16 km/s through a ring, frames reach 20-40
  ms when the big windows move (their new cells scattered, the rocks of the
  old freed by a scan of the class) and the table uploads. Spreading a
  move's new cells over frames (the class limit standing in), and a native
  free pass, would flatten them. Measured 2026-11-29 (the `ring`, 50 m a
  frame, 1600 x 900): `Population.update` 11 ms on the slowest 5 % of
  frames against 1 ms. The free pass is 1.1-1.3 ms per class that moves
  (the class's slots found by a scan, 0.1 ms, then `_Ball.contains` over
  each held rock's cell, 50,000-64,000 a class); the cells nest (400 m to
  12.8 km, powers of two), so a big class crossing a cell moves every
  smaller one on the same frame and their passes add up (3.7 ms of
  `contains`). The entering cells' scatter is 1.9 ms (4 at most). A cell
  to slots index per class (or the slots kept sorted by cell row), so a
  leaving row's rocks are found directly, would take the free pass off.
- **The collision's window moves.** The collision's own windows
  (`asteroids.collision`, 20 km) sit on the population's cell grids, so they
  cross on the same frames: 2.7-3 ms there against 0.12 ms (`_count` 0.68,
  `_difference` 0.76, the scatter 0.36, matching the rocks drawn as terrain
  0.11). `_count` and `_difference` build the same intervals
  (`population._pieces`): built once, about 0.7 ms less.
- **The visible pass reads every slot.** `wb_asteroid_visible` (native,
  `population.Visible`) tests every slot held each frame: 2.6-3.1 ms of the
  CPU's frame with the `ring` in view from the ice planet (290,000 slots,
  147,000 in range, 17,600 drawn; profiled 2026-11-29, after the collision's
  own windows took its 10 ms away it is the field's largest per-frame
  cost). Leads: walk the classes' windows by cells against the view's
  frustum (a cell outside it, or under min_pixels for its class's largest
  rock, skips all its rocks); keep the slots grouped by class and cell so a
  class wholly under min_pixels at a distance is skipped in one test; or
  skip the frames where neither the camera nor the view moved (the last
  result kept). The held budget bounds it today.
- **Rocks held in every direction.** The windows hold rocks all round the
  camera (to turn freely): half a million in a ring for 15,000 drawn. The
  held budget bounds the CPU's share; a window narrower behind the camera
  (filling as it turns, the class limit standing in) would hold far fewer.
- **Texture seams.** Textures follow each cube face's grid, so their
  pattern turns at the face edges of every rock; triplanar mapping in the
  body frame would hide it (needed anyway for hero rocks).

- **Biome patches on planets.** The ice patches' idea (a ranked noise,
  thresholded at each share) would give planets' biome borders crisp,
  patchy edges where they now blend by weight.

## Haze

- **A front is still visible** (reported 2026-10-27, flying the `ring`
  demo after the thresholds were removed): rocks still appear or vanish
  along a visible line. Not investigated yet. Suspects, in order:
  - the far plane: in open space `World`'s far plane is 1,000 km, but at
    2 pixels the biggest rocks are drawn out to about 2,600 km, so the far
    plane cuts them hard (fix: `World.far_distance` reaching the fields'
    reach, or the fields' `far` capped at it to fade them into the haze);
  - the held budget's class limits: their fade band (the last fifth of a
    limit) moves 3 % a frame while the budget adjusts, and the rocks there
    are a few pixels wide, brighter than the haze that takes them;
  - the clumps: the haze averages them, so where a pocket of rocks ends the
    haze does not darken with it (see Clumps below);
  - the size cut itself: a 2-pixel rock dithers out over a quarter of its
    distance, a bright dot against a haze of the same mean but no texture.

  To find it: shots of the same view with the far plane pushed out, with
  the held budget off, and with uniform density (no clumps).

  Measured 2026-11-15: the far plane (1,000 km) is the line, the class
  limits a fainter one; the mean brightness matches across both, the grain
  does not. The far plane now reaches the fields' rocks
  (`AsteroidField.reach`, `World.far_distance`); the options left are in
  `ASTEROID_EDGE_PLAN.md`.

- **Shadows.** The haze and the rocks take no shadows: a planet's shadow
  across its ring, the ring's on the planet, the rocks' on each other are
  for the shadows issue.
- **Grazing rays.** 32 midpoints along a ray within a ring's plane span
  thousands of kilometres: its ringlets alias into faint dashes on the far
  rim. More samples where the ray is long, or a per-pixel jitter, would
  smooth them.
- **Clumps.** The haze averages the clumping (its coverage): an even glow
  where the rocks drawn gather in pockets, so the two disagree where a
  pocket's rocks thin out into the haze. The clumping function itself (the
  scatter's fbm and smoothstep, computed natively) sampled on a few
  camera-centred grids (a clipmap: 128² cells per level, each level twice
  as wide, in the ring's plane; a 3D one for a box or a ball), recomputed on
  the workers as the camera moves a cell, and read by the haze's samples in
  place of the coverage, would put the pockets in the haze exactly where
  the rocks are. A GLSL copy of the noise would not match the CPU's bits
  (its 64-bit hash), so the pockets would sit beside the rocks'.
- **Forward scattering.** Rocks are Lambert spheres, dark against the sun;
  fine dust scatters forward and glows there (Saturn's rings seen against
  the sun). A phase term for the dust would add it. Raised again by issue
  #74 (a ring against the sun is its dark side: "maybe there should be a
  luminous haze due to very fine particles?"): since #74 the air in front
  hides that dark side from a planet's ground, but from space it stays
  dark. To investigate: the dust's share of the haze's optical depth
  (`Density.dust`) given a strongly forward phase (Henyey-Greenstein,
  g 0.6-0.9, as the clouds' `lobePhase`) instead of the rocks' Lambert
  sphere, in `hazeRadianceLit`; what Cassini's images of Saturn's rings
  against the sun show for its strength.

## Rocks as terrain

- **A turning rock's surface speed.** A rock drawn as terrain is solid
  through the terrain's `TerrainSurface`, which has no `velocity_at`: a
  game's handlers see its surface as still (a big rock turns slowly, about
  1 m/s at its surface at the default rates).
- **Normal detail on the terrain.** The terrain only beats the instance's
  normal map within 0.8 R of the surface, because its chunks carry no
  normal map of their own. Chunk normal maps of the finer detail (as the
  instances have) would let the swap happen farther, and look finer on the
  way.
- **What terrain rocks cost.** The detail they add up close is modest for
  scattered rocks; they stay mostly for hero rocks. Measured with
  `scripts/asteroid_bench.py --field asteroid_cube --flight approach --offscreen
  --terrain-rocks N` (HIGH, 1600×900, two runs each, frame ms):

  | `max_terrain_rocks` | Mean | Median | p95 | Max |
  |---|---|---|---|---|
  | 0 | 1.82-1.93 | 1.78-1.83 | 2.06-2.51 | 3.1-3.2 |
  | 8 | 2.63-2.96 | 1.97-2.07 | 5.45-5.46 | 15-159 |

  p95 is more than twice as high, and the first terrain made costs a
  15 ms frame (159 ms in one run, likely a cold shader compile). To try:
  - make one terrain at the field's start, hidden, so its shader and
    inputs are ready;
  - load fewer chunks per frame while the terrain is still hidden;
  - make LOW and MID default to 0 terrain rocks, and keep terrain for hero
    rocks only.
- **Textures.** This checkout has no biome texture sets
  (`terrain/textures/<biome>/`), so rocks show the procedural placeholder,
  whose tiling reads as a knitted pattern up close.
