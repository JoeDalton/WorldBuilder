# Cloud light noise and cost without more history: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the mottled "orange-peel" texture and the contour-like lines on the home
planet's cloud decks, at rest and in motion. Then cut the gas giant trial's 81 ms. Neither
part may lean further on temporal accumulation while the camera moves.

**Architecture:** The texture is the noise of each sample's sunlight. Its source is the sun
march's two local steps, read at each jittered sample. At 4×2 the history holds about four of
a pixel's own samples at rest, and one in motion. The lines are the resolve's depth weights
reacting to the terrain hidden behind an opaque deck. The fixes:
- the march records where each ray turned opaque, and the resolve ignores the scene behind
  that point;
- the local sun steps fade out with the pixel's footprint instead of stopping at a hard
  switch;
- the history lengthens only while the camera is still.

The gas giant trial gets a half-resolution trace with no history, and a light march that goes
cheap once a ray is mostly opaque.

**Tech stack:** Python 3.14, Panda3D GLSL 330. Run with
`/home/joe/development/SpaceFlight/.venv/bin/python` and `PYTHONPATH=src`.

**Spec:** `docs/literature/cloud-rendering-review.tex` (its PDF next to it). §2 holds the
measurements this plan argues from, and §5–6 the literature on temporal reuse in motion.

## Global constraints

- Work in the worktree `/home/joe/development/WorldBuilder-far-clouds`, branch
  `97-cloud-cost-in-heavy-coverage-scenes`. Never commit: the user commits.
- At the end of every task, update `CHANGELOG.md` `[Unreleased]`.
- Before reporting, run all of these green:
  - `pytest -n 4` (`-n auto` runs out of memory);
  - `invoke quality`;
  - `pre-commit run --files <untracked files>`.
- After a GLSL edit the first run recompiles shaders. Run every GPU measurement twice and keep
  the second.
- The reference pose for every measurement:
  - **Start:** `--body planet --lat 20.91 --lon 30.4 --alt 30000 --heading -120 --pitch -5`.
  - **Camera:** `--at 18.76235 33.83702 6326 -97.3 -4.8`.
  - 2560×1440, HIGH.
- No change to the march's view jitter, its block, its step budget, the clamp
  (`CLAMP_SIGMA` 1.25) or the moving weights (`MOVING_WEIGHTS`). Each was measured and is not
  the cause (review Table 1).
- `trials/demo_gas_giant.py` lives in the **main** checkout
  (`/home/joe/development/WorldBuilder/trials/`), untracked. Edit it in place: the user
  asked for edits there before. Never edit anything else in the main checkout.

## Review focus

1. **A tree or ridge in front of a cloud** must stay sharp-edged after Task 2: the depth
   weights still apply where the scene is nearer than the ray's opaque point. Test:
   `test_depth_weight_applies_in_front_of_the_opaque_point`.
2. **A thin cloud that never turns opaque** (transmittance stays above `OPAQUE`) keeps today's
   weights exactly: its stored opaque distance is 0. Test:
   `test_depth_weight_without_an_opaque_point_is_todays`.
3. **The far deck's brightness** must not jump where the local steps fade (Task 3). Mean
   luminance over cloud pixels at the reference pose may shift by at most 2 levels. Checked
   by the Task 3 gate with `scripts/cloud_noise.py`.
4. **Clouds drifting with the live clock** (time scale 1) must not ghost with the longer still
   history (Task 4): drifting clouds at rest are exactly where a long history lags. Checked
   by the Task 4 gate with `--time-scale 1`.
5. **Turning in place**, the common in-game motion, is where the grain was worst. Every gate
   measures it (`cloud_noise.py`'s turn).

---

### Task 0: Remove the mid-range measurement bits

The user judged the "blobs" a bad idea. The measurements stay recorded in
`docs/source/performance.md` §48.

**Files:**
- Modify: `src/world_builder/clouds/shaders/cloud_march.glsl`. Remove `MID_SHAPE_M`,
  `MID_HOLD`, `midHeld`, `heldRadiance`/`held`, the 131072 segment cut, the hold blocks in
  both loops and the 524288 green.
- Modify: `src/world_builder/clouds/shaders/cloud_field.glsl`. Restore the `uCloudDebug` comment
  to end at "32768 no empty-space skipping. (Bit 2 is free.)".
- Modify: `scripts/demo_world.py`. Remove `SOLID_CLOUDS`, `_solid_clouds`,
  `_cycle_solid_clouds`, the `g` binding, its HUD line and its docstring line.
- Modify: `scripts/frame_profile.py`. Remove `--mid`, `MID_POSES` and the `d<bits>` / `g_m<bits>`
  columns' help text that names the removed bits. Keep `--cloud-debug`, `--gpu-passes`,
  `--parts` and `--uniform-coverage`.
- Modify: `/home/joe/development/WorldBuilder/trials/demo_gas_giant.py`. Remove `uSolid`,
  `SOLID_KM`, `SOLID_NAMES`, `solid`, `_cycle_solid` and its HUD line.
- Modify: `CHANGELOG.md`. Replace the temporary-bits entries with one line: removed after
  measurement.

- [ ] **Step 1:** Make the removals.
- [ ] **Step 2:** Run `grep -rn "MID_SHAPE_M\|262144\|524288\|_cycle_solid\|uSolid"` over
  `src scripts` and the trial. Expected: no hits.
- [ ] **Step 3:** Run `pytest -n 4 tests/test_clouds_march.py tests/test_clouds_far.py`.
  Expected: PASS.
- [ ] **Step 4:** Launch `python scripts/demo_world.py --frames 30 --shot /tmp/x.png` and the
  trial `--frames 30`. Expected: both compile and run.
- [ ] **Step 5:** Update CHANGELOG.

### Task 1: `scripts/cloud_noise.py`, the gate's measure

**Files:**
- Create: `scripts/cloud_noise.py`
- Create: `tests/test_cloud_noise_tool.py`
- Modify: `docs/source/frame_profile.md` (a short section, with the baseline table)

**Interfaces:**
- Produces:
  - `band(lum: np.ndarray) -> np.ndarray`: luminance minus its 15×15 box mean, after a 3×3
    box. This is the 3–15 px band where the mottling lives.
  - `band_noise(image: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float`: the
    standard deviation over `mask` of `band(image) - band(reference)`, in 8-bit levels.
  - The CLI:

    ```
    cloud_noise.py [WORLD] --at LAT LON ALT HEADING PITCH [--body B --start-lat .. --start-lon ..
                   --start-alt .. --start-heading .. --start-pitch ..] [--time-scale S]
                   [--quality L] [--out DIR] [--offscreen]
    ```

    It prints one line per measure:
    - `still_noise`: the last still frame against the mean of 240 still frames, taken in the
      same process after a 300-frame settle;
    - `still_flicker`: the mean absolute frame-to-frame change over cloud pixels, 30 frames;
    - `turn_noise`: a 60-frame forward-and-yaw flight (keys `arrow_up` + `a`, motion_shots'
      `_FixedClock(120)`), its last frame against the same pose held 300 frames;
    - `mean_lum`: the mean luminance over cloud pixels of the converged still.

    It saves a 320×110 crop (×2) of each at `x=1100, y=760`. The cloud mask is the shot
    with clouds against the same shot with `set_visible(False)`, more than 6 levels apart.
- Consumes: `motion_shots._grab`, `motion_shots._FixedClock`; `WorldDemo(start=...)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_band_is_zero_on_flat_and_linear_images():
    flat = np.full((64, 64), 120.0)
    ramp = np.tile(np.arange(64.0), (64, 1))
    assert np.abs(band(flat)).max() < 1e-9
    assert np.abs(band(ramp)[16:-16, 16:-16]).max() < 1e-9

def test_band_noise_sees_ten_pixel_blobs_and_not_their_absence():
    y, x = np.mgrid[0:128, 0:128]
    blobs = 4.0 * np.sin(x / 10.0 * np.pi) * np.sin(y / 10.0 * np.pi)
    base = np.full((128, 128), 100.0)
    mask = np.ones((128, 128), bool)
    assert band_noise(base + blobs, base, mask) > 1.0
    assert band_noise(base, base, mask) == 0.0
```

- [ ] **Step 2:** Run `pytest tests/test_cloud_noise_tool.py -v`. Expected: FAIL, no module.
- [ ] **Step 3:** Implement `band`, `band_noise` and the CLI in `scripts/cloud_noise.py`. Use a
  box filter by cumulative sums with edge padding. Pass the start keys to `WorldDemo(start=)`
  as `demo_world.start_from_args` builds them.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Record the baseline: run at the reference pose twice, frozen and with
  `--time-scale 1`. Write the second run's numbers into `frame_profile.md` as the baseline
  table. The scratch probe of the review measured still flicker at 1.05.
- [ ] **Step 6:** Update CHANGELOG.

### Task 2: The resolve's depth weights stop at the opaque point

**Files:**
- Modify: `src/world_builder/clouds/shaders/cloud_march.glsl`. Record `opaqueKm`, the
  distance at which `transmittance` first falls to `OPAQUE` or below, 0 if never. Write it to
  `fragDistance.b` at every exit that writes `fragDistance`; they are at lines 1022 and
  1315–1349 today. The early exits write 0.
- Modify: `src/world_builder/clouds/shaders/cloud_resolve.frag`.
  `depthWeight(float other, float own, float opaqueM)` returns 1.0 when
  `opaqueM > 0.0 && opaqueM < min(other, own)`, and today's
  `(min/max)^DEPTH_SHARPNESS` otherwise. The tap loop passes
  `tapDistance.b * 1000.0` (read `.rgb`, not `.rg`).
- Modify: `src/world_builder/clouds/march.py`. Add `depth_weight(other: float, own: float,
  opaque: float) -> float`, the CPU mirror, with `DEPTH_SHARPNESS = 6.0`.
- Test: `tests/test_clouds_march.py`.

- [ ] **Step 1: Write the failing tests**

```python
def test_depth_weight_without_an_opaque_point_is_todays():
    assert depth_weight(9000.0, 10000.0, 0.0) == pytest.approx(0.9 ** 6)

def test_depth_weight_behind_the_opaque_point_is_whole():
    # a deck opaque at 40 km over terrain at 50 and 80 km: the ridge behind does not split it
    assert depth_weight(80e3, 50e3, 40e3) == 1.0

def test_depth_weight_applies_in_front_of_the_opaque_point():
    # a tree at 300 m in front of a cloud opaque at 2 km: still sharp-edged
    assert depth_weight(300.0, 2500.0, 2000.0) == pytest.approx((300.0 / 2500.0) ** 6)

def test_the_resolve_shares_the_depth_rule():
    text = RESOLVE_SHADER.read_text()
    assert "float depthWeight(float other, float own, float opaqueM)" in text
    assert float(re.search(r"DEPTH_SHARPNESS = ([\d.]+);", text).group(1)) == DEPTH_SHARPNESS
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the shader and mirror changes as listed under Files.
- [ ] **Step 4:** Run `pytest -n 4 tests/test_clouds_march.py`. Expected: PASS.
- [ ] **Step 5: Gate.** Take `cloud_noise.py` crops at the reference pose. Expected: no
  contour lines in the still crop, matching the review's Fig. 1 second row. Also run
  `motion_shots.py` at the forest pose of `performance.md` §28. Expected: no halo of sky
  around trees in front of clouds, the error within ±0.1 of its baseline.
- [ ] **Step 6:** Document it in `docs/source/clouds.md` "The raymarch" (the depth weights'
  rule) and in `performance.md` §49 (opened here; Tasks 3–4 add to it). Update CHANGELOG.

### Task 3: The local sun steps fade with the footprint

**Files:**
- Modify: `src/world_builder/clouds/march.py`. Replace `LIGHT_LOCAL_FOOTPRINT = 0.04` with
  `LIGHT_LOCAL_FADE = (0.01, 0.04)`: footprints over which the local steps' share falls from
  1 to 0. Push it as `uLightLocalFade` (vec2).
- Modify: `src/world_builder/clouds/shaders/cloud_march.glsl:836`. Replace the boolean with
  `cloudLightLocalShare = 1.0 - smoothstep(uLightLocalFade.x, uLightLocalFade.y, footprint)`.
- Modify: `src/world_builder/clouds/shaders/cloud_field.glsl`. `bool cloudLightLocal` becomes
  `float cloudLightLocalShare`. In `cloudLightSunDepth`, the local steps are taken when the
  share is above 0, and their depth is added times the share:
  `depth += cloudLightLocalShare * slabOpticalDepthAt(...)`. The light window's `reach` uses
  the same local step count as today.
- Test: `tests/test_clouds_march.py`.

- [ ] **Step 1: Write the failing test**

```python
def test_the_shader_fades_the_local_steps():
    text = SHADER.read_text()
    assert "uniform vec2  uLightLocalFade;" in text
    assert "smoothstep(uLightLocalFade.x, uLightLocalFade.y, footprint)" in text
    assert LIGHT_LOCAL_FADE[0] < LIGHT_LOCAL_FADE[1] == 0.04
```

- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement the changes as listed under Files.
- [ ] **Step 4:** Run `pytest -n 4 tests/test_clouds_march.py tests/test_clouds_light_refresh.py
  tests/test_cloud_light_volume.py`. Expected: PASS.
- [ ] **Step 5: Gate**, `cloud_noise.py` at the reference pose, second run against the Task 1
  baseline:
  - `still_noise` and `turn_noise` at most 0.6× the baseline;
  - `|Δ mean_lum|` ≤ 2 levels.

  If the brightness fails, move the fade's start to 0.02 and re-measure. If the noise then
  fails, stop and report the two runs to the user; do not tune further. Also check the tower
  pose of `performance.md` §35 (`--start 29.7159 29.8232 --at 29.74164 29.82320 2358 0 -8`):
  - `motion_shots.py` there has grain ≤ its baseline;
  - the converged shot shows no visible line where the fade starts.
- [ ] **Step 6:** Measure the march's GPU time with `frame_profile.py --gpu-passes` at the
  tower and reference poses: expected within noise or lower. Add both to `performance.md`
  §49. Update `clouds.md` ("Lighting": the fade) and CHANGELOG.

### Task 4: A longer history at rest only

**Files:**
- Modify: `src/world_builder/clouds/march.py`. `MIN_WEIGHT = 0.03` becomes `0.01`. The
  docstring states the measured reason: the light noise at rest needs about 12 own samples at
  4×2. `MOVING_WEIGHTS` is unchanged, so motion is untouched by construction:
  `least = mix(max(uMovingWeight, uMinWeight), uMinWeight, uStill)`.
- Test: `tests/test_clouds_march.py`.

- [ ] **Step 1: Write the failing test**

```python
def test_motion_keeps_its_weights_with_the_longer_still_history():
    assert MIN_WEIGHT == 0.01
    assert all(w >= 1.0 / 16.0 for w in MOVING_WEIGHTS.values())
```

- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Set the value and its docstring.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Gate**, `cloud_noise.py` at the reference pose:
  - `still_noise` at most 0.6× Task 3's;
  - `turn_noise` unchanged within 5 %.

  Then `--time-scale 1`: hold 600 frames and save crops at frames 300 and 600. Expected: no
  smear behind drifting cumulus edges; the crops differ only by the drift. If it ghosts, try
  `0.015`, then stop and report.
- [ ] **Step 6:** Add it to `performance.md` §49. Update CHANGELOG.

### Task 5: Gas giant trial, half-resolution trace with a stable jitter

**Files:**
- Modify: `/home/joe/development/WorldBuilder/trials/demo_gas_giant.py`.
  - The `--scale` default goes from 1.0 to 0.5.
  - The jitter `hash(gl_FragCoord.xy + fract(uTime) * 61.0)` becomes
    `ign(gl_FragCoord.xy)`, interleaved gradient noise, static in time:
    `fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))))`. No accumulation
    (Nubis³'s static far jitter, review §3).

- [ ] **Step 1:** Make both changes.
- [ ] **Step 2:** Run `trials/demo_gas_giant.py --offscreen --size "2560 1440" --frames 150`
  twice with the scratch `GpuTimer` copy at
  `/tmp/claude-1000/s/377511575597/scratchpad/mid/giant_cost.py`, or a `--gpu` flag added to
  the trial. Expected: ≤ 23 ms (22.4 measured at 0.5).
- [ ] **Step 3:** Save a shot at 1.0 and at 0.5. Expected: soft, no visible per-frame noise
  when the trial runs live (`--time-scale 20`).
- [ ] **Step 4:** Update CHANGELOG (Trials).

### Task 6: Gas giant trial, cheap light once mostly opaque

**Files:**
- Modify: `/home/joe/development/WorldBuilder/trials/demo_gas_giant.py`, the 5-tap light loop
  (`for (int k = 0; k < 5; k++)`). Once `T < 0.3`, take 2 taps instead of 5. Their step
  starts at `0.5 + fp` and quadruples (Horizon, slides 83–84: "about twice as fast" from
  cheap light once opacity passes 0.3).

- [ ] **Step 1:** Make the change.
- [ ] **Step 2:** Time it as in Task 5. Expected: ≤ 15 ms at scale 0.5 (11.0 with no light at
  all).
- [ ] **Step 3:** Compare a shot with Task 5's at the start pose: mean colour within 2 levels
  over the clouds. If not, try `T < 0.15`.
- [ ] **Step 4:** Update CHANGELOG (Trials).

### Task 7: Wrap-up

- [ ] **Step 1:** Update the review's §2 with the tasks' measured results (a short
  "Applied" paragraph) and rebuild it:
  `cd docs/literature && latexmk -pdf cloud-rendering-review.tex && latexmk -c`.
- [ ] **Step 2:** `BACKLOG.md` "Steadiness": close the grain and contour items these tasks
  settled. Add these entries, each with its review section:
  - the clouds' wind in the reprojection (live clock measured no worse at rest);
  - the RCAS default and denoise (a 1-px effect);
  - a far-cloud impostor (Harris).
- [ ] **Step 3:** Run `pytest -n 4`, `invoke quality` and `pre-commit run --files` on
  `scripts/cloud_noise.py` and `tests/test_cloud_noise_tool.py`. Expected: all green.

## Not in this plan (and why)

- **Precomputed air tables for the gas giant:** they would save 1 ms of 81 (review Table 3).
- **Block amortisation with reprojection for the gas giant:** this needs history in motion,
  which the user wants to avoid. Tasks 5–6 reach about 15 ms without it.
- **Any change to the march's jitter, block, steps or clamp:** each was measured and none is
  the cause (review Table 1).
- **RCAS strength:** a real but 1-pixel effect, the user's choice. It is listed in the backlog.
