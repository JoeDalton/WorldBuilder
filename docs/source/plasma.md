# Plasma bolts

[`plasma.py`](../../src/world_builder/plasma.py) draws electrical discharges
as glowing ribbons: the clouds' [lightning](clouds.md#lightning), and any
effect a game needs (an arc between two electrodes, a beam, sparks off a
hull).

It follows al-ro's "ray marched lightning with a volumetric cloud"
(Shadertoy; <https://al-ro.github.io/projects/cloud/>). There a bolt is a
capped cylinder displaced by 1D Perlin FBM, which descends over half its
period, flares wider as it connects, then holds; its light is a distance
glow `(radius / distance) ^ 0.8` gathered along a 32-step march of the
bolts' distance field, every pixel. Here the channel is made once a strike on
the CPU and drawn as a ribbon facing the camera, as wide as the glow reaches;
each fragment reads the glow at its distance from the axis. A bolt costs only
the pixels it covers, and nothing while none is struck.

## The parts

- **Shape** (`BoltShape`, `bolt_polyline`, `bolt_branches`): a channel
  between two points, kept exactly at both, displaced across its line by two
  FBMs of the distance along it (the reference's x and z offsets), and up to
  `branches` forks off it (and theirs, to `depth`), each turned off its
  parent's way, shorter, thinner and dimmer. The same seed, the same bolt.
- **Timeline** (`BoltTimeline`): the leader down the trunk (`descent`,
  dim), the return stroke's flare (`flare`, `flare_width`), then `strokes`
  return strokes `stroke_gap` apart, each fading over `decay`. Once the
  leader connects, every branch shows to its tip.
- **Look** (`BoltLook`): the core's radius (2.5 m), the glow's reach
  (180 m) and falloff (0.8), its intensity before exposure and its tint (the
  reference's `(0.3, 0.6, 1.0)`). The core is a white Gaussian about the
  radius (half at it, no rim); the glow fades from the axis to its reach as
  `(1 - smoothstep(0, reach, d))^2`, no slope where the ribbon ends, so its
  edge does not show. A channel thinner than a pixel and a half is drawn
  that wide, as bright; the ribbon is at least `min_pixels` (6) wide.
- **Shaders**: `shaders/plasma_bolt.glsl` holds the maths, pure functions
  (`hashFloat` from `hash_float.glsl`, `boltNoise1D`, `boltFbm`, `boltGlow`, `boltGlowWithin`,
  `flashGlow`, `plasmaColour`), with NumPy twins in `plasma.py` and `world_builder.noise`.
  `plasma_bolt.vert` widens the ribbon to face the camera;
  `plasma_bolt.frag` cuts it at the leader's tip, shades it, applies the
  exposure and the tonemap (`displayColour`) and adds it to the view.

## Using it

```python
from world_builder.plasma import BoltShape, BoltTimeline, PlasmaBolts, bolt_branches

bolts = PlasmaBolts(app.render)            # its root under the scene
bolts.set_depth_mode(depth.mode)           # the view's depth test
bolts.set_pixel_angle(fov_y / height)      # its least width
world.track_translucent(bolts.root)        # clouds in front fade it

branches = bolt_branches(start, end, BoltShape(branches=2), seed=7)
bolts.strike(branches, clock(), anchor=(0, 0, 0), timeline=BoltTimeline())
...
bolts.set_exposure(exposure)               # with the world's
bolts.update(clock())                      # every frame
```

The points are relative to the strike's `anchor`, in a frame of the
caller's; `update(time, origin)` places that frame's origin in the render
frame each frame, so a camera-relative scene keeps its bolts in float64
until the last step (the lightning's frame is the planet's).

The ribbons draw in the `fixed` bin (60), after the clouds, blended by
the brighter of the bolt and the view (`M_max`: a ribbon folding over itself
at a bend, or a branch over its trunk, is not counted twice), depth-tested against the scene and writing no depth, and are not
shadow casters. Without a world tracking them they read no cloud cover
(`clouds.cover.no_cover`).
