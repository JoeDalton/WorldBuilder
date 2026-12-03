# A whole world

[`world_builder.world`](../../src/world_builder/world.py)'s `World` builds and
updates every WorldBuilder part a game draws around its camera:
- each body's terrain, air, planet clouds and sea;
- the sky and the sun;
- Panda3D lights for everything else.

A game does not build it by hand: it writes its world in a
[world file](world_file.md) and loads it with `world_builder.load_world`, which
builds this `World` and its depth camera in one line. This page is what
that builds, for code that needs to reach into it (`GameWorld.world`), or that
builds a world itself, for instance one varied from its own settings.

The split is between what the world looks like and how it works:
- **The game decides the look:** which bodies there are and where, the sun,
  the colours, the clouds and the swell. It passes these as small frozen
  dataclasses.
- **`World` does the work:** building the parts, binding them to the air,
  sharing one worker pool, and updating them every frame.

The same world, built in code instead of read from a file:

```python
world = World(
    app,
    bodies=[
        BodyLook(
            "planet",
            spec,
            atmosphere=AtmosphereParams(),
            climate=ClimateLook(),  # world_builder.climate: its weather and clouds
            ocean=OceanLook(swell_amplitude_m=20.0),
            mass_kg=5.97e24,
        ),
        BodyLook("moon", moon_spec, position_m=moon_centre, ambient=(0.025,) * 3, mass_kg=7.35e22),
        BodyLook(
            "sun",
            None,  # no terrain
            position_m=sun_centre,
            ambient=(0.0, 0.0, 0.0),
            mass_kg=1.99e30,
            radius_m=6.957e8,
            star=StarLook(surface=None, corona=None, prominences=None, chromosphere=None),  # its light alone
        ),
    ],
    home="planet",
    sky=SkyLook(),
    settings=world_settings,
)
depth = ReversedDepthCamera(app)  # after the world: see "Order" below
world.use_depth_camera(depth)

# Every frame, once the camera is placed:
depth.update(world.far_distance(origin_world))
world.update(origin_world, far=depth.far)

world.destroy()
```

`scripts/demo_world.py` flies a world file's world.

**Open space.** A world may have no body with terrain: `World(app, [star],
sky=..., space_ambient=...)` is the sky, the sun and the Panda3D lights alone,
for a space level (the star needs `reference_distance_m` there: no home body
to hold its colour at). Its light everywhere is the bare sun and `space_ambient` (the
sky light away from any body), `loading` is always False, and `far_distance`
is at least `SPACE_FAR_M` (1,000 km), farther where a field's rocks are drawn
farther (see below). An asteroid field (`world_builder.asteroids`) can share its worker
pool (`executor=world.executor`).

## Looks

Each look field is an argument of the same name of the part it configures,
with the same default. A test checks this, so the looks never drift from the
parts. (A world *file* has no defaults: see `world_file.md`.)

- **`BodyLook`**: one planet, moon or star. Each part is built only if the
  body has it: a body without terrain (`spec=None`) is a solid sphere with a
  mass and an altitude, and nothing drawn.
  - `name`: what `World.body(name)` finds it by.
  - `spec`: a planet (a preset, or built from a world file's `terrain` block),
    or None: no terrain (no air, clouds nor sea either).
  - `position_m`: its centre, in the world frame.
  - `radius_m`: needed without a spec; the spec's otherwise (a world file
    gives it once, on the body, and its terrain takes it).
  - `star`: a `StarLook`, or None: this body is the world's sun (one at
    most; a star has no terrain). A world file writes `is_star: true` and
    the `StarLook`'s keys flat on the body.
  - `atmosphere`: `AtmosphereParams`, or None for an airless body.
  - `climate`: a `ClimateLook` (`world_builder.climate`: the climate, its
    weather, the weather's pins, upper wind and clouds), or None. It needs
    air. See [World files, "Climate"](world_file.md#climate).
  - `ocean`: an `OceanLook`, or None. An ocean needs `spec.has_ocean` (a
    world file sets it from the body's `ocean`). Without a look, the
    terrain still draws a code-built planet's sea, as flat water only.
  - `ground_ambient_light` and `exposure`: the terrain's sky light and tonemap.
- **The clouds** (`ClimateLook.weather.clouds`, a `CloudsLook`): the world
  builds `PlanetClouds` with the weather's genera (capped by
  `CloudSettings.genera`; the `cumulus` cap of the low and mid presets
  draws one cumulus field instead, without genera), the cirrus family above
  them, the clouds' light gains, and the body's `exposure` (the sky's
  tonemap: one exposure, so hazed clouds match the sky behind them). The
  cirrus's slab (`cirrus_family.base_altitude_m` and `thickness_m`,
  11-12.5 km) must clear the convective clouds' and stay inside the air, or
  the world refuses it.
- **The terrain's climate** (`ClimateLook.temperature` and `humidity`):
  given, they replace the spec's own (`PlanetSpec.climate`), so a world file
  gives them once, at the body; `ClimateLook.of(spec, weather)` keeps the
  spec's.
- **`OceanLook`**: `Sea`'s arguments: water colour, wind, swell, foam,
  `near_look_fade_altitudes_m` (the altitudes over which the near look fades into the far
  one) and `wave_reanchor_distance_m` (how far the waves stay anchored before
  re-anchoring). Its `tuned_elevation_deg` is the world's own: the sun
  elevation the water colour was tuned in.
- **`FieldLook`**: an asteroid field or a planet's ring
  (`AsteroidField`'s arguments, see [Asteroid fields](asteroids.md)):
  `name` (what `World.field(name)` finds it by), `spec`, `position_m`,
  `orientation` (a ring lies in its field's xy plane), `keep_outs`,
  `exposure`, `far_m`, `draw_far_rocks_as_haze`. Its `rock_ambient_light` defaults to the world's
  `space_ambient`. Given as `World(fields=[...])`; it takes the world's pool,
  `asteroids` settings, sun, clock (the rocks turn with the game's time) and
  the bodies' textures. Its rocks are massless.
- **`StarLook`** (`BodyLook.star`): the star's light. Its colour above any
  air at `reference_distance_m` (None: the home body's), its brightness by the
  inverse square of the distance (`brightness_curve_points` over it), its `surface`
  (`StarSurfaceLook`: the disc and its surface), `chromosphere`
  (`ChromosphereLook`), `prominences` and `corona`. Its direction and
  disc come from its body's position and radius. See [The sun](sun.md).
  `World(home=name)` names the home body (default: the first with terrain);
  `World.star` and `World.home` are their `Body`. A world without a star
  has no sunlight.
- **`AutoExposureLook`** (`World(auto_exposure=)`; a world file's
  `auto_exposure`: `compensation`, `adaptation_s`, `factor_range`): one factor over every part's
  exposure, following the sun's brightness at the camera
  (`World.auto_exposure_factor`). Off until `World.auto_exposure_on` is set (or
  `World(auto_exposure_on=True)`): see [The sun](sun.md), "Exposure".
- **`SkyLook`**: `Sky`'s arguments: stars, nebula, the sun's radiance, exposure (the
  disc is the sun impostor's, `World.star_disc`).

Quality is not part of the look. It comes in as `settings=`, a
`WorldSettings` (see [Quality settings](quality.md)), and
`World.set_settings` changes it live.

## Frames

- **World frame.** Float64 metres, with render's axes: nothing is rotated.
  Body positions (the star's too) are given in it.
- **Render frame.** Float32. The game keeps render's origin near the camera.
- **`origin_world`.** Where render's origin is in the world frame. Only the
  game knows it:
  - a game that keeps its player at the origin passes the player's world
    position;
  - `demo_world.py`, whose camera sits at the origin, passes the camera's.

  `World` adds the camera's own render position, read from `app.camera`, to
  get the camera's world position. Everything is placed around that.

## Every frame

`World.update(origin_world, far=None)`. `far` is the view's far distance this
frame (`ReversedDepthCamera.far`). It defaults to `far_distance()`.

In order, it updates:
1. each body's terrain, placed and detailed around the camera, its collision
   node following, then each asteroid field (its rocks in range, drawn and
   solid, its haze);
2. the air (`Atmospheres.update`) and the bodies as sun occluders
   (`World.shadows`, a `Shadows`: each body eclipses the sun for the others,
   see [Shadows](shadows.md)); with the terrain, each body's mountain
   shadow maps (`Body.shadow_map`, the global one and the local one
   around the camera) collect what the pool baked; after the clouds, their
   shadow maps (`Body.cloud_maps`) are drawn again if they must be;
3. the sky;
4. each body's clouds, with the angle one pixel spans, taken from the
   camera's own output (a window, or a game's offscreen buffer);
5. each body's sea (`Sea.update`):
   - its swell, drifted to the game time and handed to the terrain, its
     query and its collision solid;
   - its near look's share by altitude (`near_look_fade_altitudes_m`), which also turns the
     reflection pass on or off;
   - its frame, the tangent plane at the camera's nadir, with the waves
     anchored to the ground through a chart;
6. Panda3D's sun and ambient lights, set to the light at the camera
   (`World.light_at`), and each tracked model's at the model: the air reddens the sun, an airless body's shadow
   hides it, and the other bodies eclipse it. Their colours are multiplied by `light_scale`. A game
   whose models use Panda3D's fixed-function lighting scales them down, since
   that lighting has no tone map and clips the physical noon sun (about 2.5)
   to white (see [Lighting on objects](object_lighting.md));
   a model tracked with `shader=True` takes its nearest body's model shader
   inputs instead (`Body.models`). With them, each near sea's light, relative
   to the daylight its colour was tuned in. `World(light_period=N)` sets
   these lights every N frames, their reckoning spread over the frames
   before in `LIGHT_STAGES` stages (one a frame at 3: no frame takes it
   whole); they are reckoned at once when the sun moves or the tracked
   models change;
7. the casters' shadow map (`World.casters`), fitted to the tracked models
   that cast (see [Shadows](shadows.md)).

## Order and the depth camera

Build the world before its `ReversedDepthCamera` (`world_builder.depth`): the
sea's reflection camera copies the app's lens once when it is built. Then hand
the camera to the world, `world.use_depth_camera(depth)`: the sky, the seas'
reflections and the fields' haze take its depth convention, and the clouds'
raymarch draws its passes with it.

The camera draws the view with a reversed, infinite projection (near at 1,
infinity at 0) and keeps a float depth buffer's precision at every range: a
planet from orbit and a rock under the camera in one view, one cull and one
draw (#57; the split cameras it replaced made two). A window's framebuffer has
no float depth, so it draws into a scene buffer of its own, presented in the
window (or in the game's post-process buffer, where the app's camera drew)
under the other regions; `scene_buffer=False` for an output that has float
depth already (`depth.float_depth_fbprops()`). Load `gl-depth-zero-to-one #t`
in the game's PRC before ShowBase opens its window: OpenGL's 0-1 depth keeps
the float precision. macOS's OpenGL has no clip control: there the depth keeps
about a 24-bit range's precision (far bodies' depths may fight). The near
plane stays at 1 m everywhere: one following the altitude cut the cockpit and
close ships. It culls to the world's far distance (`depth.frustum_bounds`:
six planes, exact in every model's frame; Panda's own frustum stops at
10,000 km, and a box's corners that far out cost its planes metres of
precision near the camera). The world's `render` settings (render scale,
MSAA, FXAA, FSR 1) set its scene buffer's size and samples, and the passes
that show it in the window. See
[Render scale, anti-aliasing and FSR 1](render_pipeline.md).

Load `transform-cache false` in the game's PRC (before ShowBase opens its
window). The world moves around the camera, so every drawn node's net
transform is new every frame and Panda's cache of composed transforms only
fills up for its garbage collection to empty: about 1 ms a frame in low
flight (see [performance](performance.md) §19). The library sets no PRC of
its own; `scripts/tools.window_config` does.

A game's own translucent volumes, such as shield bubbles, are drawn once by
the one camera. The clouds write no depth, though, so a volume that writes none
either (drawn after them) would be laid over a cloud in front of it:
**`track_translucent(node)`** gives it the clouds composited each frame, and
its shader fades itself by them with `cloud_cover.glsl`'s
`cloudCoverBefore(gl_FragCoord.xy, distance)` (the opacity of the cloud between
the camera and the fragment, `distance` metres away):

```glsl
#pragma include "cloud_cover.glsl"   // on Panda's model path once a World is built
...
alpha *= 1.0 - cloudCoverBefore(gl_FragCoord.xy, length(viewPos));
```

A dense cloud in front hides it, a thin one lets it through, one behind stays
behind. The clouds are those of the body the camera is nearest. A node whose
shader includes the file but no world tracks gets its inputs with no cloud from
`clouds.cover.no_cover(node)` (`untrack_translucent` leaves those). The clouds are
marched for the main view: `cover_off_in(camera)` switches the cover off in
another one (a rear-view mirror; the seas' reflections are done for you).
Limits: one distance per pixel (a volume inside a cloud is all in front of it or
all behind), the cirrus decks are not covered. `clouds.cover.translucent_bubble`
is a reference surface (`scripts/demo_world.py --bubble DISTANCE RADIUS`,
`--no-cover` to compare).

### Example: a smoke billboard behind the clouds

A game's puff of smoke, a camera-facing card drawn with straight alpha. The
world is loaded first: that puts `cloud_cover.glsl` on Panda's model path,
where the fragment shader's `#pragma include` finds it.

```python
from panda3d.core import CardMaker, Shader, TransparencyAttrib
from world_builder import load_world
from world_builder.clouds.cover import no_cover

game_world = load_world(app, "my_world.yaml")
world = game_world.world

maker = CardMaker("smoke")
maker.set_frame(-50.0, 50.0, -50.0, 50.0)      # 100 m across
smoke = app.render.attach_new_node(maker.generate())
smoke.set_billboard_point_eye()
smoke.set_transparency(TransparencyAttrib.M_alpha)
smoke.set_depth_write(False)                    # translucent: tests depth, writes none
smoke.set_bin("fixed", 60)                      # after the clouds' bin
smoke.set_light_off()
smoke.set_shader(Shader.load(Shader.SL_GLSL, vertex="smoke.vert", fragment="smoke.frag"))
no_cover(smoke)                                 # inputs with no cloud: it draws untracked too
world.track_translucent(smoke)                  # the clouds' inputs, set by every update

world.cover_off_in(mirror_camera)               # a second view (a mirror): no cover there

# Every frame, as for anything in the world: the camera stays at render's
# origin, so the smoke is placed relative to it, then the world is updated.
smoke.set_pos(*(smoke_world - camera_world))
game_world.update(camera_world)

# When the smoke is gone
world.untrack_translucent(smoke)
smoke.remove_node()
```

`smoke.vert` hands the fragment its distance from the camera (view space is
metres from the eye):

```glsl
#version 330
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
out vec2 vUv;
out float vDistance;
void main() {
    vUv = p3d_MultiTexCoord0;
    vDistance = length((p3d_ModelViewMatrix * p3d_Vertex).xyz);
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
```

`smoke.frag` fades by the cloud in front of each fragment:

```glsl
#version 330
#pragma include "cloud_cover.glsl"
in vec2 vUv;
in float vDistance;
out vec4 fragColour;
void main() {
    float puff = 1.0 - smoothstep(0.2, 0.5, length(vUv - 0.5));   // a soft disc
    float alpha = 0.8 * puff;
    alpha *= 1.0 - cloudCoverBefore(gl_FragCoord.xy, vDistance);
    fragColour = vec4(vec3(0.35), alpha);
}
```

What to scale depends on the blend:

| Blend | Scale by `1 - cover` |
|---|---|
| straight alpha (`M_alpha`: smoke, a shield) | the alpha |
| additive weighted by alpha (`INCOMING_ALPHA, ONE`: fire) | the alpha |
| additive (`ONE, ONE`: a laser's glow) | the colour |
| premultiplied (`ONE, ONE_MINUS_INCOMING_ALPHA`) | the colour and the alpha |

The fragment's distance must be the one from the camera to that fragment in
metres: from the view-space position as here, or `length(worldPos - eye)` with
the eye from `p3d_ViewMatrixInverse[3]` (both in render's frame, whose units are
metres). A node made of many particles (one geometry, animated in its vertex
shader) is tracked once, as one node.

## Other members

- **`far_distance(origin_world)`**: how far the view reaches, over every body
  (`depth.system_far`), and every asteroid field's rocks too
  (`AsteroidField.reach`: a shorter far plane cut the biggest while they were
  still a few pixels wide): the camera's `update` argument.
- **`gravity_field(g_constant=1.0)`**: the bodies' gravity as point masses
  (`BodyLook.mass_kg`, keyword only); `acceleration(points)` is the raw vector
  for N points at once (numpy, or native: 4-9x faster), `-g` is "up". The
  field is capped inside a body, at its surface value.
- **`loading`**: True while any terrain waits for ground, any clouds for
  tiles, or any field for its prototypes and the rocks in range. Wait for it to stay False for a moment before trusting the ground
  (see the terrain's loading phase in [Terrain](terrain.md)).
- **Collision is on from the start.** Every body's ground (and sea) and every
  field's rocks get a `"terrain"` collision node with the world's
  `collision_mask` (a `World` argument, `load_world`'s too; default all bits;
  None = nothing solid), within `COLLISION_RANGE_BODIES_M` (10 km) and
  `COLLISION_RANGE_FIELDS_M` (20 km) of the camera. The game sets up nothing
  else. A missing native library (`invoke native`) is a `NativeCollisionError`
  at construction.
- **`enable_collision(into_mask, bodies=None, fields=None, **kw)`**: changes
  that (another mask or range, a body or field left out): bodies' drawn
  terrain and fields' rocks, solid to the game's collision
  traverser, under one `name` (`bodies`/`fields`: names, None = all, () =
  none). `kw` are the arguments of both (`name`, `owner_tag`, `max_distance`)
  and of one (`include_ocean` for bodies, `samples` for fields); each part
  gets its own. It returns `Collisions(bodies=[...], fields=[...])`;
  **`disable_collision()`** undoes both.
- **`altitude_at(point, generate=False)`, `up_at(point)`**: the height above
  the nearest body's ground (0 under it, infinite in open space; only what is
  already generated unless `generate`) and "up", against the bodies' gravity there
  (`up_at(point, g_constant=1.0, minimum=MIN_GRAVITY_NORM)` (0.1): None in open space or where
  gravity is weaker than `minimum`, for the game to choose).
- **Physics helpers**, what a game's physics reads at a point (world frame,
  metres), each by the nearest body; the interface is stable, the
  quantities not modelled yet give 0:
  - `gravity_at(point, g_constant=1.0)`: the bodies' gravity vector (the
    field `up_at` reads; zeros in open space).
  - `in_atmosphere_at(point)`: whether the point is below the top of the
    nearest body's air.
  - `air_density_at(point)`: the air density relative to sea level's,
    `exp(-h / rayleigh_height_m)` over the height above sea level (1 at sea
    level and below), 0 above the top, over airless bodies and in open space.
  - `temperature_at(point)`: degrees Celsius, the terrain's climate at sea
    level under the point (mean, regional patches, latitude) cooled by its
    `altitude_cooling_c_per_m`, not below absolute zero (`ABSOLUTE_ZERO_C`). 0 in
    open space and near a body without terrain; no day and night, seasons or
    upper atmosphere yet. About 0.35 ms a call.
  - `wind_at(point)`: the air's velocity, m/s: zeros for now.
- **`set_sun(direction)`**: moves the sun; every part follows.
- **`light_at(point)`, `lights_at(points)`**: the light (direct, ambient)
  at one point or many, each by its nearest body, in the world's shadows;
  **`sun_visibility(points)`** is those shadows' share alone (the
  eclipses, the clouds', the mountains': see [Shadows](shadows.md)).
  `lights_at(points, local=False)` leaves the clouds' and the mountains'
  out, for what a shader shades per pixel (the near sea).
- **`track_light(node, cast=False, shader=False)`, `untrack_light(node)`**:
  a model lit by the light where it is, not at the camera: its own Panda3D
  sun and ambient lights (the world's off on it), set by `update` in one
  vectorised call (every `light_period` frames), times `light_scale`. Place the model before
  `update`. With `cast=True` it casts shadows on the terrain, the sea and
  the shaded models (`World.casters`, see [Shadows](shadows.md)). With
  `shader=True` the world's model shader draws it: lit and tonemapped as
  the terrain, every world shadow per pixel, the air in front (see
  [Lighting on objects](object_lighting.md)); `Body.models` holds its
  inputs near each body.
- **`body(name)`**: a body's terrain, clouds and sea, for tools and debug
  views.
- **`field(name)`**: an asteroid field, to make it solid
  (`enable_collision`) or find clear spots (`scatter.find_clear`).
- **`destroy()`**: removes every part and the lights, and stops the worker
  pool.
