# Welcome to the WorldBuilder documentation!

WorldBuilder procedurally builds worlds in Panda3D: cube-sphere planetary
terrain seen from orbit to the ground, single-scattering atmospheres, a
procedural sky (stars, nebulae, the sun), a reflective sea drawn on the terrain, and
a planet's clouds (raymarched volumetric clouds following its weather, and
high cirrus above them). It started inside
[SpaceFlight](https://github.com/JoeDalton/SpaceFlight), which uses it for its
ocean and clouds.

These pages are developer documentation: how each system is organised and how
it works.

- [World files](world_file.md): a whole world in a YAML file, loaded in one
  line: `load_world(app, "my_world.yaml")`; every knob of every object, no
  presets, links between files.
- [A whole world](world.md): `World` builds every part a game draws around
  its camera (bodies, air, clouds, ocean, sky, sun, lights) from the game's
  looks, and updates them all every frame.
- [Terrain](terrain.md): the planet's layers, the cube-sphere and its LOD,
  precision and depth, several bodies, and the demo.
- [Vegetation](vegetation.md): where the trees, bushes and rocks stand
  (density, grids, rules) and the far forest's shader-map.
- [Atmosphere, sky and planet clouds](atmosphere.md): the scattering model,
  the star field and the clouds over a whole planet, with their weather.
- [Sea](ocean.md): the sea the terrain draws, its two looks, its swell and
  its reflection.
- [The native collision library](native_build.md): the C++ collision solid
  behind terrain collision, how it is built and shipped in a wheel for each
  platform, and what it depends on.
- [Asteroid fields](asteroids.md): fields and rings of rocks scattered from
  a spec, stored nowhere: sizes, density, clumping, spins, keep-outs,
  rock shapes; its [backlog](asteroids_backlog.md) lists what could be better.
- [Clouds](clouds.md): raymarched clouds, their density fields and shading.
- [Plasma bolts](plasma.md): glowing electrical discharges for any effect,
  the clouds' lightning among them.
- [Cloud genera: a literature review](cloud_genera_research.md): the ten WMO
  genera (altitudes, sizes, looks) and the density functions the graphics
  literature draws them with.
- [Shadows](shadows.md): what hides the sun from a point (eclipses so far),
  on every receiver, with a CPU twin for what the CPU lights.
- [Render scale, anti-aliasing and FSR 1](render_pipeline.md): the
  view's resolution, MSAA, FXAA and AMD's FSR 1 upscaler, and what follows
  the view's size.
- [Quality settings](quality.md): every cost/quality knob, the LOW to ULTRA
  presets, and how a game's settings menu reads and saves them.
- [Performance](performance.md): where the time goes, measured, and what was
  done about it; the [performance backlog](performance_backlog.md) lists the
  savings found but not yet made; the [frame profile](frame_profile.md) is
  where a frame goes now, per part, and the biggest culprits.

The per-class API is in the auto-generated [code reference](apidocs/index.rst).

```{toctree}
:maxdepth: 2
:caption: Contents

world_file
world
sun
terrain
vegetation
atmosphere
ocean
native_build
asteroids
asteroids_backlog
clouds
plasma
cloud_genera_research
shadows
render_pipeline
quality
performance
performance_backlog
frame_profile
perf_sweep
object_lighting
apidocs/index
```
