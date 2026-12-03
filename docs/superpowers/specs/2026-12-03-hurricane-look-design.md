# Hurricane looks: the structure in the weather maps, clouds swirling round the eye

Date: 2026-12-03. Status: approved (plan `explore-how-we-could-wise-gem`).

## Intent

A pinned hurricane should read as one, from orbit and from inside. The reference is
the classic cross-section (`hurr_cross.jpg`, repo root):
- a clear eye;
- an eyewall of towers up to the tropopause;
- spiral rain bands of towers with clear gaps between them;
- a cirrus canopy spreading at the top, with anticyclonic outflow arms.

The canopy must stay thin enough for the rain bands to show from orbit. The clouds
must turn round the eye with the storm's own wind.

## What was there

- **The weather draws the storm** (`synoptic/rules.py` `_tropical`): an eye, an eyewall,
  two log-spiral bands at 15° pitch, and a cirrostratus disc.
- **The bands drown.** They add at most 0.4 of coverage over a background that is 0 or 1,
  and that background's mesoscale blobs (160 km) are bigger than the 100 km storm.
- **The eye is small on the map.** It is about two texels of the 256 weather cube, and the
  512 genus maps only upsample it.
- **The canopy** is a 0.2 optical-depth veil, stretched along one axis for the whole planet.
- **The winds are consistent but unused.** The low wind comes from the pressure field (a
  Holland vortex round the eye). The upper wind is a stream function with an anticyclonic
  outflow bump. The clouds' noise turns rigidly with one wind read at lat 0, lon 0, so
  nothing swirls.

## Decisions (the user's)

- The clouds follow the local wind **round cyclones** now. The general local wind (and the
  waves following it) comes later.
- **Structure:**
  - the storm replaces the background inside its reach;
  - bands at full coverage with clear gaps;
  - a circular outflow canopy, not too dense.
- **Left out:**
  - no dense stratiform central overcast;
  - the storm frozen at the weather's snapshot (no track motion);
  - the 193 m/s eyewall wind stays for now.

## Approaches considered for the motion

| Approach | Trade-off | Verdict |
|---|---|---|
| Per-cyclone swirls: the noise turned about each eye by ω(r)·τ, two phases with a histogram-preserving blend | Twice the noise reads, only inside a storm's reach; exact circles (the CPU spike) | **Chosen** |
| Two-phase advection by a low-level wind cube everywhere | General, but twice the reads on every sample (over budget), and straight-line advection smears near an eye (the spike) | Later, for the general local wind |
| Turning the coverage map with the storm | Bands are quasi-stationary relative to the eye; the clouds flow through them | Rejected |

## Design

### The structure (CPU, built with the weather)
- **Inside the reach `R`** (a few r_max), the storm's pattern replaces the background's
  coverage and depth. It fades back to the background over the reach's outer fifth.
- **Bands:** a smoothstep threshold on the log spiral's cosine.
  - Full coverage in the bands, clear gaps between them.
  - Wider bands (merging) near the eyewall.
  - Depth from 0.9 near the eyewall to about 0.6 at the reach.
- **Eyewall:** a ring of depth 1; its anvil shelf merges into the canopy.
- **Resolution:** the texels of the genus maps within a tropical system's reach are
  evaluated directly at the maps' resolution, not upsampled from the 256 cube.
- **Canopy:** cirrostratus over the eyewall and the inner bands, plus outflow arms (built:
  the bands' geometric sense, more open, 35° pitch; the high layer swirled anticyclonically
  at first, dropped for its cost: the outflow's arms are in the maps, its streaks follow
  `highWind`). Its density is kept low enough that the bands show from orbit (a mean transmittance
  of at least 0.5 seen from above). It is streaked along the local upper wind, not one axis
  for the layer.

### The swirl (shader, only inside a storm's reach)
- **CPU:** up to four tropical systems near the camera. Each one's angular-speed table
  ω(r) = V_t(r)/r comes from the weather's own winds: the cyclone's gradient wind for the
  low clouds (built: over the whole reach; `synoptic.fields.wind` turns geostrophic past
  four radii of maximum wind, ~130 m/s near the equator). The high layer and the far masses
  do not swirl (built: dropped for the variant's cost).
- **Shader:** a sample within a reach has its noise point turned about the eye's axis
  before the global spin. Two phases half a period apart are blended by Heitz–Neyret's
  histogram-preserving blend (the coverage calibration holds). ω falls to 0 at the reach,
  so there is no seam; outside every reach, today's path runs unchanged (built: the
  `CLOUD_SWIRL` variant drawn only over the storm's screen rectangle, the plain march
  elsewhere; fades of 30 s, 10 % of the time).
- **The bakes** and the sun's march take the heavier phase alone, turned once a march
  (built: blending them doubled the lighting's cost). While there are swirls, the bakes are
  re-baked once a half period, when the heavier phase changes.
- **The resolve:** the reprojection keeps the global shift, and the variance clamp takes
  the rest.

## Constraints

- Frame cost unchanged away from storms.
- With a storm filling the view, at most +0.3 ms on the clouds.
- Tests and quality green; no commits.

## Left to the builder

The reach, the band count, threshold and pitch, the canopy's density and the period are
tuned on shots and the time-lapse.
