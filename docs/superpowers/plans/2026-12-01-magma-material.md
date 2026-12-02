# Magma Material Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reusable animated emissive "magma" material (flowing spectral
noise at several scales, coloured by a blackbody table), used first for the
sun's surface in place of the cellular granulation and network.

**Architecture:** A 128³ tiling RGBA8 volume (gradient + height of 3D 1/f^β
noise) is read at the surface point per scale; two reads slid along the
slope and crossfaded give the flow (al-ro's texture distortion, rewritten);
the weighted heat maps to a temperature, then to colour through a blackbody
table; a per-look table of mean colours keeps the mean light constant as
scales fade. GLSL in `shaders/magma.glsl`, NumPy twins in `magma.py`.

**Tech Stack:** Python 3.14, NumPy, Panda3D, GLSL 330.

**Spec:** `docs/superpowers/specs/2026-12-01-magma-material-design.md`

## Global Constraints

- Run with `../SpaceFlight/.venv` and `PYTHONPATH=src`; tests:
  `PYTHONPATH=src ../SpaceFlight/.venv/bin/python -m pytest -n auto -q`.
- **Never commit**: the user commits. Each task ends with CHANGELOG
  [Unreleased] updated, `pytest -n auto` and `invoke quality` green (venv
  activated), and `pre-commit run --files` on untracked files.
- No defaults in `MagmaLook` / `MagmaScale`; temperatures explicit and
  mandatory; `StarLook.surface` required (`SunSurfaceLook | None`).
- Volume N = 128, RGBA8 (R,G,B gradient signed in [0,1], A height); blackbody
  table 256 texels over [t_min, t_max]; CIE 1931 2° observer 380-780 nm, 5 nm.
- At most 4 scales (`MAGMA_MAX_SCALES = 4`).
- Every GLSL function has a NumPy twin and a shader-against-twin test.
- Cost: at most +0.3 ms at `sun_1_2r`, 2560 x 1440, measured with
  `scripts/frame_profile.py`.
- Our code is a rewrite inspired by al-ro's MIT shader: no MIT notice in our
  files; cite <https://www.shadertoy.com/view/sdBGWh> in the module docs.
- Fade-in rule (`sunFadeIn`): a scale is 0 under 1.5 pixels, whole over 4.

## Review Focus

1. A game clock of hours or days (time 1e6 s): the flow phase must stay
   smooth in float32. Test in Task 4 (`test_the_flow_is_smooth_at_large_times`).
2. A narrow temperature range (t_max - t_min = 1 K): no division blow-up in
   the mean normalisation, the factor ~1. Test in Task 4.
3. A look with 5 scales, or none: refused with a message. Test in Task 3.
4. The camera on the surface (footprint ~1e-7 radii) and at the limb
   (mu = 0.01): finite, no NaN. Test in Task 5.
5. A world without a star (dark stand-in, `surface=None`): no impostor,
   nothing reads the magma inputs. Test in Task 5.

---

## File Structure

- Create `src/world_builder/shaders/hash_noise.glsl`: pcg3d hash, hash01,
  value noise, fbm (moved from `sun_surface.glsl`, renamed `hashPcg3d`,
  `hash01`, `valueNoise`, `valueFbm`; `sun*` aliases removed).
- Create `src/world_builder/hash_noise.py`: their twins (moved from
  `sky/sun_surface.py`: `pcg3d`, `hash01`, `value_noise`, `fbm`).
- Create `src/world_builder/magma.py`: `MagmaScale`, `MagmaLook`,
  blackbody, the volume, the twins, the tables, Panda texture makers.
- Create `src/world_builder/shaders/magma.glsl`: the material.
- Modify `src/world_builder/sky/shaders/sun_surface.glsl`,
  `sky/sun_surface.py`, `sky/shaders/sun.frag`, `sky/sun.py`, `world.py`,
  `config.py` (types), worlds `*.yaml` with a star.
- Tests: the hash twins stay in `tests/test_sun_surface.py`; create
  `tests/test_magma.py` and `tests/magma_looks.py` (the shared solar look
  fixture module).
- Move `magma_shaders/` to `sources/magma_shaders/`; row in
  `sources/README.md`.

---

### Task 1: Shared hash and value noise

**Files:**
- Create: `src/world_builder/shaders/hash_noise.glsl`, `src/world_builder/hash_noise.py`
- Modify: `src/world_builder/sky/shaders/sun_surface.glsl:81-151`, `src/world_builder/sky/sun_surface.py:63-140`
- Test: `tests/test_sun_surface.py::test_the_shader_s_hash_and_noises_are_the_twins`

**Interfaces:**
- Produces (GLSL): `uvec3 hashPcg3d(uvec3 v)`, `vec3 hash01(vec3 cell, uint seed)`,
  `float valueNoise(vec3 p, uint seed)`, `float valueFbm(vec3 p, uint seed, int octaves)`;
  include guard `HASH_NOISE_GLSL`.
- Produces (Python, `world_builder.hash_noise`): `pcg3d(v)`, `hash01(cell, seed)`,
  `value_noise(p, seed)`, `fbm(p, seed, octaves)` (same bodies as today).
- `sun_surface.py` re-exports them (`from world_builder.hash_noise import ...`).

- [ ] **Step 1:** Change the existing test's GLSL names to the new ones
  (`hash01`, `valueNoise`, `valueFbm`); its `sunCells` line stays until Task 5.
- [ ] **Step 2:** Run it: FAIL (`hash01` undefined in GLSL).
- [ ] **Step 3:** Move the functions; `sun_surface.glsl` includes
  `../../shaders/hash_noise.glsl`; its callers use the new names.
- [ ] **Step 4:** `pytest tests/test_sun_surface.py tests/test_sky*.py -q`: PASS.
- [ ] **Step 5:** CHANGELOG line (internal move: one clause in the magma
  entry started here); quality green. No commit.

### Task 2: Blackbody table and the noise volume

**Files:**
- Create: `src/world_builder/magma.py`
- Test: `tests/test_magma.py`

**Interfaces:**
- Produces:
  - `CIE_1931: np.ndarray` (81, 3), 380-780 nm by 5 nm (their Buffer B's values).
  - `blackbody_rgb(t_kelvin: ArrayLike) -> np.ndarray` (..., 3): linear
    Rec. 709 relative radiance (Planck x CIE summed, XYZ to RGB with Buffer
    B's matrix, negatives lifted by `constrainRGB`'s rule), **not** normalised.
  - `blackbody_table(t_min: float, t_max: float, size: int = 256) -> np.ndarray`
    (size, 3) float32: texel i at `t_min + i / (size - 1) * (t_max - t_min)`.
  - `magma_volume(size: int = 128, beta: float = 2.0, low_cut: float = 2.0, seed: int = 11) -> np.ndarray`
    (size, size, size, 4) uint8: RGB = gradient (spectral derivative, scaled
    by its own max |component| to [-1, 1], stored as `(g + 1) / 2`), A =
    height in [0, 1]. Index order `[z, y, x]` (Panda's 3D RAM layout).
  - `sample_volume(volume: np.ndarray, coords: ArrayLike) -> np.ndarray`
    (..., 4) float64 in [0, 1]: trilinear, repeat wrap, coords in texels
    with GL's half-texel centres (texel i covers [i, i+1), centre i + 0.5);
    the twin of `texture(sampler3D, coords / N)` without mipmaps.
  - `make_volume_texture() -> Texture` (`functools.cache`; F_rgba8, repeat
    on u, v, w; linear mipmap; anisotropy off).
  - `make_blackbody_texture(t_min, t_max) -> Texture` (256 x 1, F_rgb32,
    clamp, linear, no mipmaps).

- [ ] **Step 1: Write the failing tests**

```python
def test_blackbody_is_whitish_at_6500_k_and_red_when_cool():
    rgb = blackbody_rgb(6500.0)
    assert np.ptp(rgb / rgb.max()) < 0.06
    cool = blackbody_rgb(1000.0)
    assert cool[0] > 5 * cool[2]

def test_blackbody_brightens_with_temperature():
    lum = blackbody_rgb(np.linspace(800, 7000, 50)) @ (0.2126, 0.7152, 0.0722)
    assert np.all(np.diff(lum) > 0)

def test_the_table_spans_its_range():
    t = blackbody_table(5600.0, 6100.0)
    np.testing.assert_allclose(t[0], blackbody_rgb(5600.0), rtol=1e-6)
    np.testing.assert_allclose(t[-1], blackbody_rgb(6100.0), rtol=1e-6)

def test_the_volume_tiles_and_its_gradient_is_the_height_s():
    v = magma_volume(size=32)
    assert v.shape == (32, 32, 32, 4) and v.dtype == np.uint8
    h = v[..., 3] / 255.0
    g = v[..., :3] / 255.0 * 2 - 1
    # periodic central differences, x along the last axis, in units of the
    # stored scale: correlation, not equality (the scale is normalised)
    dx = (np.roll(h, -1, 2) - np.roll(h, 1, 2)).ravel()
    assert np.corrcoef(dx, g[..., 0].ravel())[0, 1] > 0.95
    a = sample_volume(v, [[0.5, 0.5, 0.5]])
    b = sample_volume(v, [[32.5, 0.5, -31.5]])
    np.testing.assert_allclose(a, b)
```

- [ ] **Step 2:** `pytest tests/test_magma.py -q`: FAIL (no module).
- [ ] **Step 3:** Implement. The volume: white noise (default_rng(seed)),
  `np.fft.rfftn`, shaped by `1/f^beta` with f < low_cut zeroed (as
  `materials._spectrum` in 3D), height `irfftn` normalised to [0, 1];
  gradient by `irfftn(2πi k F)` per axis. Time it at N = 128: if over 0.5 s,
  note it in the task report (baking is Task 7's call).
- [ ] **Step 4:** Tests PASS; `python -c "import time; ...; magma_volume()"`
  prints the time.
- [ ] **Step 5:** CHANGELOG; quality green. No commit.

### Task 3: The looks, read from world files

**Files:**
- Modify: `src/world_builder/magma.py`, `src/world_builder/config.py` (only if
  the reader needs the new types registered)
- Test: `tests/test_magma.py`, `tests/test_config.py`

**Interfaces:**
- Produces (frozen dataclasses, no field defaults):
  - `MagmaScale(size: float, weight: float, period_s: float)`: size in
    surface units (sun radii for the sun), > 0; weight >= 0; period_s > 0.
  - `MagmaLook(t_min: float, t_max: float, scales: tuple[MagmaScale, ...], flow: float, flow_scale: float, seed: int)`:
    0 < t_min < t_max; 1 <= len(scales) <= `MAGMA_MAX_SCALES` (4); at least
    one weight > 0; flow >= 0; flow_scale >= 1.
  - `MAGMA_MAX_SCALES = 4`.

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize("kwargs,message", [
    ({"t_min": 6000.0, "t_max": 6000.0}, "t_min.*t_max"),
    ({"t_min": 0.0}, "t_min"),
    ({"scales": ()}, "scales"),
    ({"scales": (SCALE,) * 5}, "at most 4"),
    ({"scales": (MagmaScale(0.01, 0.0, 600.0),)}, "weight"),
    ({"flow_scale": 0.5}, "flow_scale"),
])
def test_a_bad_magma_look_is_refused(kwargs, message): ...

def test_a_magma_look_needs_every_key():
    data = to_config(SOLAR_MAGMA); data.pop("t_min")
    with pytest.raises(ConfigError, match="t_min"):
        from_config(MagmaLook, data)
    assert from_config(MagmaLook, to_config(SOLAR_MAGMA)) == SOLAR_MAGMA
```

`SOLAR_MAGMA` lives in `tests/magma_looks.py` (the shared fixture module):
`MagmaLook(5600.0, 6100.0, (MagmaScale(0.0015, 1.0, 600.0),
MagmaScale(0.045, 0.3, 86400.0), MagmaScale(0.0007, 0.4, 300.0)), 0.6,
10.0, 7)`, plus `SOLAR_SURFACE` once Task 5 defines the field.

- [ ] **Step 2:** FAIL. **Step 3:** Implement with `__post_init__` checks
  (ValueError, messages naming the field). **Step 4:** PASS.
- [ ] **Step 5:** CHANGELOG; quality green. No commit.

### Task 4: The material and its twin

**Files:**
- Create: `src/world_builder/shaders/magma.glsl`
- Modify: `src/world_builder/magma.py`
- Test: `tests/test_magma.py`

**Interfaces:**
- GLSL uniforms (bound by `MagmaInputs.bind(node)`, below):
  `sampler3D uMagmaVolume; sampler2D uBlackbody; sampler2D uMagmaMean;`
  `mat3 uMagmaRotation[4]; vec3 uMagmaOrigin[4];`
  `vec4 uMagmaScale[4]  // frequency (texels per surface unit), weight, 1 / period_s, mean height`
  `vec4 uMagma          // flow, flow_scale, heat_lo, heat_hi`
  `vec2 uMagmaTemperature  // t_min, t_max`; `int uMagmaScales`.
- GLSL functions:
  - `vec2 magmaHeat(vec3 p, vec3 normal, float footprint, int scales, float time)`:
    (heat in [0, 1], kept variance share in [0, 1]). `p` surface-local; each
    scale reads at `uMagmaOrigin[i] + uMagmaRotation[i] * (p * frequency)`
    (texel units; texture coordinate = that / 128). Flow read at frequency /
    flow_scale gives gradient (to [-1, 1]) and h0; v = gradient minus its
    normal component, times flow (texels). phi = fract(time * inv_period + h0);
    height = mix(read(q + phi v), read(q + 37.0 + fract(phi + 0.5) v), abs(1 - 2 phi)) * (1 - length(gradient_tangent)).
    Fade by `sunFadeIn`'s rule with cell size 1 / (frequency / 128).
    A scale with fade f contributes `f * h + (1 - f) * mean_height`
    (`uMagmaScale[i].w`, the CPU-measured mean of that scale's flowed
    height). The coarsest drawn
    scale is read twice (second rotation = its rotation times a fixed 90°
    turn about (1,1,1)/√3, offset 61.0 texels), blended by
    `smoothstep(0.3, 0.7, valueNoise(p * frequency / 512.0, seed))`, and its
    read position warped by `0.25 * (valueNoise(... + 17) - 0.5)` texels per
    axis. heat = 1 - clamp((Σ w_i h_i - heat_lo) / (heat_hi - heat_lo), 0, 1)
    (low height is hot).
  - `vec3 magmaColour(float heat)`: `texture(uBlackbody, vec2(heat * 255/256 + 0.5/256, 0.5)).rgb`.
  - `vec3 magmaLight(vec2 heatKept)`: `magmaColour(heat) / texture(uMagmaMean, kept).rgb`:
    mean 1 per channel at any fade.
- Python (`world_builder.magma`):
  - `class MagmaInputs`: built from `(look: MagmaLook, origin=None)`;
    `.rotations` (4, 3, 3), `.scales` (4, 4), `.heat_range: tuple[float, float]`
    (the 0.5 and 99.5 percentiles of Σ w_i h_i over 20000 random sphere
    points at time 0, `functools.cache` by look), `.mean_table` (32, 3)
    (mean `blackbody_rgb` over the heat distribution with the scales' share of
    variance from 0 to 1: scales faded by a common factor s, table index
    `kept = Σ (w_i s)^2 / Σ w_i^2`), `.bind(node)` (all uniforms and the
    three textures), `.set_origin(origins)`.
  - Twins: `heat(p, normal, footprint, scales, time, inputs, volume) -> (heat, kept)`,
    `colour(heat, inputs)`, `light(heat, kept, inputs) -> (..., 3)`.

- [ ] **Step 1: Failing tests** (GPU ones use `test_sun_surface._gpu`'s
  pattern with `bind=inputs.bind`):

```python
@pytest.mark.parametrize("footprint", [1e-6, 3e-3, 0.5])
def test_the_shader_s_heat_is_the_twin(window, tmp_path, footprint): ...
    # atol 2e-3 on heat (8-bit volume, GPU filtering), 1e-3 on kept

def test_the_shader_s_light_is_the_twin(window, tmp_path): ...  # rtol 5e-3

def test_the_light_s_mean_is_one_at_every_fade():
    for footprint in (1e-6, 2e-3, 1.0):
        rgb = light(*heat(P, P, footprint, 3, 0.0, INPUTS, VOLUME), INPUTS)
        np.testing.assert_allclose(rgb.mean(axis=0), 1.0, rtol=0.01)

def test_no_scale_repeats():
    # heat along a great-circle arc covering 6 periods of the coarsest drawn
    # scale (granules), 64 samples a period; autocorrelation at the period lag
    # under 0.3, against > 0.8 for one plain read (no rotation blend, no warp)

def test_the_flow_moves_and_never_jumps():
    # at 200 times over one period: mean |Δheat| per step small (< 0.05),
    # max |Δheat| < 0.2, and heat at t and t + period/2 differ (std > 0.05)

def test_the_flow_is_smooth_at_large_times(window, tmp_path):
    # the shader's heat (float32) at time 1e6 s equals the twin's (float64)
    # within the same atol as at 0 (2e-3)

def test_a_one_kelvin_range_is_a_factor_near_one():
    look = replace(SOLAR_MAGMA, t_min=5800.0, t_max=5801.0)
    ...  # light within 1e-3 of 1 everywhere, finite
```

- [ ] **Step 2:** FAIL. **Step 3:** Implement GLSL and twins together,
  identical arithmetic (float32 in the twin where the GPU's precision
  matters: the phase). **Step 4:** PASS (GPU tests skip without a window,
  as the existing ones).
- [ ] **Step 5:** CHANGELOG; quality green. No commit.

### Task 5: The sun's surface uses it

**Files:**
- Modify: `src/world_builder/sky/sun.py` (`SunSurfaceLook`, `SunImpostor`,
  `SunSettings` help text), `sky/shaders/sun_surface.glsl` (`sunSurface`),
  `sky/sun_surface.py` (`surface` twin; remove `cells`, `granule_shape`,
  `network_shape`, `GRANULE_MEAN`, `NETWORK_MEAN`), `sky/shaders/sun.frag`,
  `src/world_builder/world.py` (`StarLook.surface` required, the dark star's
  `surface=None`, impostor only with a surface), `tests/magma_looks.py`
  (`SOLAR_SURFACE`).
- Test: `tests/test_sun_surface.py`, `tests/test_sun.py`, `tests/test_world.py`,
  every test building `StarLook()` / `SunSurfaceLook()` (grep).

**Interfaces:**
- `SunSurfaceLook`: fields `granule_size`, `granulation`,
  `granule_lifetime_s`, `supergranule_size`, `supergranulation` removed;
  `magma: MagmaLook` added, first field, no default (the rest keep theirs).
- `StarLook(colour, reference_distance, gain_points, surface)`: `surface:
  SunSurfaceLook | None` with no default (move it first or make it kw_only;
  every field stays required in files anyway).
- `vec3 sunSurface(vec3 p, float mu, float footprint, int detail, float time, vec4 spots, uint seed)`:
  `magmaLight(magmaHeat(p, p, footprint / max(mu, 0.05), detail, time))`
  times the spots' factor plus faculae (as today, scalar spots/faculae
  applied to all channels). Twin `surface(p, mu, footprint, detail, time, spots, seed, inputs, volume) -> (..., 3)`.
- `sun.frag`: `surface` a vec3; `uGranules`, `uGranuleTime` removed;
  `uSunTime` (float seconds, the impostor's clock) added.
- `SunImpostor.__init__(sky, surface: SunSurfaceLook, settings)`: binds
  `MagmaInputs(surface.magma)`.

- [ ] **Step 0:** Before any change, render the "before" shots for Task 7:
  `scripts/terrain_shots.py src/world_builder/worlds/near_sun.yaml --offscreen --pose sun_far sun_10r sun_3r sun_1_2r eclipse_corona --out <scratchpad>/magma_before`,
  and run `scripts/frame_profile.py` on the same world at `sun_1_2r` and
  `sun_3r` (the `sun` column) for the cost baseline.
- [ ] **Step 1: Tests**: rewrite `test_the_shader_s_surface_is_the_twin`
  (detail 1-3, footprints 1e-5 and 0.2; vec3 result; faded: equals the
  spots' band mean per channel within 1 %), the shimmer test on the new
  twin (same thresholds), and add:

```python
def test_the_disc_s_mean_light_is_unchanged():  # 20000 points, detail 3,
    # footprint 1e-5: mean per channel within 1 % of the spots-only mean

def test_the_surface_is_finite_on_it_and_at_the_limb():  # footprint 1e-7,
    # mu 0.01: np.isfinite(all)

def test_a_world_without_a_star_has_no_sun_disc(window):  # sky on, no star:
    # world.sun_disc is None, world.sun_geometry.star.surface is None
```

- [ ] **Step 2:** FAIL. **Step 3:** Implement; fix every `StarLook()` /
  `SunSurfaceLook()` call in tests to `tests/magma_looks.py`'s looks.
  **Step 4:** full suite PASS.
- [ ] **Step 5:** CHANGELOG; quality green. No commit.

### Task 6: Worlds, docs, sources

**Files:**
- Modify: every `src/world_builder/worlds/*.yaml` with a `star:` block
  (three_planets, tiny_world, deep_space, near_sun): `surface.magma` block,
  old granule keys removed. `docs/source/sun.md` (the surface section),
  `docs/source/world_file.md` (surface keys), SUN_PLAN.md look remarks (the
  noises: replaced), CHANGELOG.
- Move: `magma_shaders/` to `sources/magma_shaders/` (`git mv` not needed:
  untracked; plain move); row in `sources/README.md` (al-ro, Magma
  elemental, MIT, its own licence; "what it gives us": the flow and
  blackbody ideas).
- Test: `tests/test_world_file.py` (every shipped world parses; its star's
  `surface.magma.t_min < t_max`).

- [ ] **Step 1:** Add the world-file test; FAIL (old keys refused).
- [ ] **Step 2:** Write the blocks (start from `SOLAR_MAGMA`'s values).
- [ ] **Step 3:** PASS; quality green (pre-commit on the untracked sources
  files too). No commit.

### Task 7: Tune and measure

**Files:**
- Modify: the worlds' magma values; `docs/source/performance.md`;
  `docs/source/sun.md` (measured costs).

- [ ] **Step 1:** `scripts/terrain_shots.py src/world_builder/worlds/near_sun.yaml --pose sun_far sun_10r sun_3r sun_1_2r eclipse_corona --offscreen`
  `--out <scratchpad>/magma_after`, against Task 5's "before" shots; tune t_min / t_max and
  weights so the granules' visible contrast is ~0.15 and the network's ~0.02
  (measure: std / mean of the disc's luminance in `sun_1_2r`, centre crop).
- [ ] **Step 2:** `scripts/frame_profile.py` on near_sun at the `sun_1_2r`
  and `sun_3r` poses, against Task 5's baseline: the `sun` column's
  increase ≤ 0.3 ms. If over: drop the fine scale
  at mid, or halve the coarse scale's second read; report.
- [ ] **Step 3:** If the volume's generation (Task 2's time) is over 0.5 s,
  bake it to `datafiles/magma_volume.npy` and load it (test: the baked file
  equals `magma_volume()`).
- [ ] **Step 4:** Look for banding in `sun_1_2r` (8-bit volume): if steps
  show in smooth regions, switch to RGBA16 (`F_rgba16`, uint16 data) and say
  so in the report.
- [ ] **Step 5:** Docs and CHANGELOG with the numbers; full suite and quality
  green. No commit. Report to the user with the shots' paths.
