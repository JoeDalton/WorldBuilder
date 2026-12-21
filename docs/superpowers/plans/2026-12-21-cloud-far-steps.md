# Cheaper far clouds without history: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut the cloud march's cost where it is highest, the grazing and limb views where
past 10 km is 85–90 % of the march (performance.md §48). Take fewer far samples, by two
techniques from the literature review that need no history. The camera is rarely at rest in
the game, so nothing here may lean on temporal accumulation.

**Architecture:** The march already has, per the review's §3:
- the exact early-outs on the coarse octaves (Horizon's cheap sample);
- light only where there is cloud;
- the scene-depth cut (Nubis 2017);
- linear step growth with an analytic per-step integral (Frostbite);
- empty-space skipping, but only up to `nearReach`.

Past `nearReach` a far grazing ray takes the whole step budget through hundreds of km of slab
(§48: "the stepping, not the light"). Two changes:
1. **Far clear-air skipping.** Past `nearReach`, skip where the cloud-top map says the band
   has no cloud at all (top 0, dilated). This is conservative, so the image does not change.
   It is the hierarchical empty-space bound of Nubis 2017 and Nubis³ at the map's scale.
   Skipping above the local top stays near-only: the far mean fills the whole slab, which
   aliased in blocks.
2. **Longer far steps.** The step growth is multiplied by a gain that ramps from 1 at
   `nearReach` to `far_step_gain` at twice it. That is where the genera's shapes are already
   fading to their mean (footprint 0.15–0.6), as in Nubis 2017's adaptive step with level of
   detail (8.1 → 3.34 ms in its table). The budget is still shared by the whole ray, so a ray
   never takes more samples than today; what the far range gives up goes to the near steps.

**Tech stack:** Python 3.14, Panda3D GLSL 330. Run with
`/home/joe/development/SpaceFlight/.venv/bin/python` and `PYTHONPATH=src`.

**Spec:** `docs/literature/cloud-rendering-review.tex` (§3 "Placing the steps", §9 synthesis,
Table `tab:synth`) and `docs/source/performance.md` §48 (where the march's cost is).

## Global constraints

- Work in the worktree `/home/joe/development/WorldBuilder-far-clouds`. Start once the user
  has committed the cloud light-noise work (the tree clean). Never commit: the user commits.
- At the end of every task, update `CHANGELOG.md` `## Unreleased`.
- Before reporting, run all of these green:
  - `pytest -n 4` (`-n auto` runs out of memory);
  - `invoke quality`;
  - `pre-commit run --files <untracked files>`.
- After a GLSL edit the first run recompiles shaders. Run every GPU measurement twice and keep
  the second.
- Change nothing in the resolve, its history, the block, the jitter or `MIN_WEIGHT`. Every
  gain here must hold with the camera moving.
- The poses are `frame_profile.py`'s `MID_POSES` (graze10/20/30, limb, radii3, ground,
  in_clouds) over the home point, 2560×1440 offscreen, with the world's weather and with
  `--uniform-coverage 0.9`. The user's deck pose (start `--body planet --lat 20.91 --lon 30.4
  --alt 30000 --heading -120 --pitch -5`, camera `--at 18.76235 33.83702 6326 -97.3 -4.8`) is
  `cloud_noise.py`'s reference.
- `trials/demo_gas_giant.py` lives in the **main** checkout
  (`/home/joe/development/WorldBuilder/trials/`, branch 96-gas-giants). Edit it in place,
  in Task 4 only; the user asked for it. Never edit anything else in the main checkout.

## Review focus

1. **The ground and in-cloud poses must not get slower or noisier.** The far range's spare
   budget goes to the near steps, and the near steps must not exceed today's budget. Test:
   `test_the_far_gain_never_adds_samples`; gate: the ground and in_clouds march times.
2. **No visible ring where the far steps lengthen** (`nearReach`): the gain ramps over
   [reach, 2·reach]. Test: `test_far_steps_are_continuous_at_the_reach`; gate: the graze
   shots.
3. **A cloud at the edge of a covered texel must not be cut by the far skip.** The skip reads
   the dilated map and acts only where the band's top is 0. Test:
   `test_the_far_skip_acts_only_where_no_band_cloud_is`; gate: `compare_shots` near-identical.
4. **An anvil's shelf past its columns** has coverage 0 but cloud. `genus_tops` holds the slab
   top there, so the far skip must keep it. Pinned by the existing
   `test_genus_tops_hold_the_anvil_past_the_columns`. Re-run it in Task 2.
5. **Far sparkle in motion from longer steps over thin far clouds.** `SEGMENT_SAMPLES` (8 per
   segment) still bounds the step. Gate: the graze still flicker and turn noise from
   `cloud_noise.py`.

---

### Task 1: Where the far march's time goes (measurements only)

**Files:**
- Modify: `docs/source/frame_profile.md` (a new section, "The far march's parts"),
  `docs/source/performance.md` (opens §50).

- [ ] **Step 1:** At HIGH and ULTRA, with the world's weather and `--uniform-coverage 0.9`,
  time the march with the parts off:

  ```
  python scripts/frame_profile.py --offscreen --mid --parts clouds --gpu-passes \
      --cloud-debug 256 4 32768 --frames 60 --quality high [--uniform-coverage 0.9]
  ```

  Bit 256 is no lighting, 4 two octaves only, 32768 no empty-space skipping. Expected: two
  runs within 0.07 ms. The table's `g_march` and `g_m<BITS>` columns are the result.
- [ ] **Step 2:** The empty-step share. Shoot graze20, graze30 and limb with
  `terrain_shots.py --offscreen --size "2560 1440" --cloud-debug 128 --at <the pose> --pose at`
  (the poses' LAT LON ALT HEADING PITCH from `frame_profile._poses`). Over the pixels where
  red + green > 0.1, report the mean of red / (red + green): the share of steps in clear air.
- [ ] **Step 3:** Baselines for later gates, saved in the scratchpad:
  - `terrain_shots.py` shots (no debug bit) at graze20, graze30, limb, radii3 and ground;
  - `cloud_noise.py` at the user's pose and at graze30 (`--at` the graze30 pose, no start),
    frozen.
- [ ] **Step 4:** Write the tables into `frame_profile.md` and a short §50 in
  `performance.md` ("Cheaper far clouds: what the far march spends"). Update CHANGELOG.

**Decision recorded in the ledger:** if the clear-air share is under 15 % at every pose and
both coverages, skip Task 2 (nothing to skip) and say so in §50.

### Task 2: Far clear-air skipping

**Files:**
- Modify: `src/world_builder/clouds/shaders/cloud_march.glsl`. Add
  `float clearSkip(vec3 p, vec3 dir, int band)`: 0 unless `texture(uCloudTops, p)[band] <=
  0.0`, else `uCloudTopSkip / sqrt(max(1.0 - mu * mu, 1e-6))`, as `emptySkip`'s rising case.
  It is off under debug bit 32768. In both segment loops,
  `float skip = t < skipReach ? emptySkip(...) : clearSkip(...)`.
- Modify: `src/world_builder/clouds/tops.py`. Add `clear_skip(top: float, mu: float, skip:
  float) -> float`, the CPU mirror.
- Test: `tests/test_clouds_top_map.py`.

**Interfaces:**
- Consumes: `cloud_top_cube` (0 where no band genus has coverage), `cloud_top_skip`.
- Produces: `tops.clear_skip(top, mu, skip) -> float`; GLSL `clearSkip(p, dir, band)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_far_skip_acts_only_where_no_band_cloud_is():
    assert clear_skip(0.0, 0.0, 14_000.0) == pytest.approx(14_000.0)
    assert clear_skip(1.0, 0.0, 14_000.0) == 0.0  # any cloud top: no skip
    assert clear_skip(0.0, 0.8, 14_000.0) == pytest.approx(14_000.0 / 0.6)


def test_the_march_skips_clear_air_past_the_near_reach():
    text = SHADER.read_text()
    assert "float clearSkip(vec3 p, vec3 dir, int band)" in text
    assert text.count("t < skipReach ? emptySkip(p, dir, bandOf[s]) : clearSkip(") == 2
```

  `SHADER` is `cloud_march.glsl`'s path; import it as `test_clouds_march.py` does.
- [ ] **Step 2:** Run `pytest tests/test_clouds_top_map.py -v`. Expected: FAIL (no
  `clear_skip`).
- [ ] **Step 3:** Implement as listed under Files.
- [ ] **Step 4:** Run `pytest -n 4 tests/test_clouds_top_map.py tests/test_clouds_march.py`.
  Expected: PASS, `test_genus_tops_hold_the_anvil_past_the_columns` included.
- [ ] **Step 5: Gate.**
  - Task 1's `frame_profile` runs again: the march at graze20, graze30, limb and radii3 no
    slower, and lower where Task 1 found clear air. The ground and in_clouds poses within
    ±0.05 ms.
  - `compare_shots.py` against Task 1's shots: under 0.5 % of the pixels more than 4 levels
    off. The skip is conservative, so the image should not change.
  - If the shots differ more, find where with the bit 128 shot and fix the cause. Do not
    loosen the gate.
- [ ] **Step 6:** Document it in `clouds.md` ("Empty-space skipping": the far rule and why
  the near rule stays near) and `performance.md` §50. Update CHANGELOG.

### Task 3: Longer far steps, the budget kept

**Files:**
- Modify: `src/world_builder/clouds/march.py`:
  - `steps_over(segment, min_step, growth, reach=math.inf, gain=1.0)`;
  - `march_steps` and `march_ray` take `reach` and `gain` (the same defaults);
  - the uniform `uFarStepGain` is pushed from the settings.
- Modify: `src/world_builder/clouds/cloud.py`. Add the knob `far_step_gain: float = knob(3.0,
  "Far step gain", range=(1.0, 6.0), help="How much longer the raymarch's steps grow where
  the clouds' shapes fade to their mean (past nearReach): fewer far samples, the same
  budget.")` after `march_steps`. Same in every preset.
- Modify: `src/world_builder/clouds/shaders/cloud_march.glsl`:
  - `float farGain(float t, float reach)` = `1 + (uFarStepGain - 1) * clamp((t - reach) /
    reach, 0, 1)`;
  - the step's length is `k * max(dtMin, a * growth * farGain(a, reach))` in both loops,
    where `reach` is the segment's `skipReach`;
  - `needed` counts each segment with the gain: up to `reach` as today; over
    `[reach, 2·reach]` at `growth · (1 + uFarStepGain) / 2`; past `2·reach` at
    `growth · uFarStepGain`. `stepsOver` gains the same two parameters, mirroring
    `steps_over`.
  - `uSplit` is untouched (still 0).
- Test: `tests/test_clouds_march.py`.

**Interfaces:**
- Consumes: `nearReach(genera)` (shader), `steps_over`, `march_steps`, `march_ray`.
- Produces:
  - `steps_over(segment, min_step, growth, reach=math.inf, gain=1.0) -> float`;
  - `march_steps(..., reach=math.inf, gain=1.0)`, `march_ray(..., reach=math.inf, gain=1.0)`;
  - `CloudSettings.far_step_gain`;
  - the uniform `uFarStepGain`.

- [ ] **Step 1: Write the failing tests**

```python
def test_far_gain_leaves_the_near_range():
    assert steps_over((0.0, 1e4), 50.0, 0.01, reach=2e4, gain=3.0) == steps_over(
        (0.0, 1e4), 50.0, 0.01
    )


def test_far_gain_counts_fewer_steps_past_twice_the_reach():
    plain = steps_over((1e5, 3e5), 50.0, 0.01)
    far = steps_over((1e5, 3e5), 50.0, 0.01, reach=2e4, gain=3.0)
    assert far == pytest.approx(1.0 + (plain - 1.0) / 3.0)


def test_the_far_gain_never_adds_samples():
    for segments in ([(500.0, 1.2e5)], [(1e5, 4e5)], [(2e3, 8e3), (3e4, 9e4)]):
        t0, _ = march_steps(segments, 50.0, 0.01, 64)
        t1, _ = march_steps(segments, 50.0, 0.01, 64, reach=2e4, gain=3.0)
        assert len(t1) <= len(t0)


def test_a_grazing_ray_takes_fewer_samples():
    t0, _ = march_steps([(1e5, 4e5)], 50.0, 0.01, 64)
    t1, _ = march_steps([(1e5, 4e5)], 50.0, 0.01, 64, reach=2e4, gain=3.0)
    # 65 samples today (the budget, stretched); 1 + 138.6 / 3 = 47 with the gain
    assert len(t1) <= 0.75 * len(t0)


def test_far_steps_are_continuous_at_the_reach():
    _, dt = march_steps([(1.5e4, 2.5e4)], 50.0, 0.01, 4096, reach=2e4, gain=3.0)
    ratios = dt[1:-1] / dt[:-2]
    assert ratios.max() < 1.05


def test_the_shader_grows_the_far_steps():
    text = SHADER.read_text()
    assert "uniform float uFarStepGain;" in text
    assert "float farGain(float t, float reach)" in text
    assert CloudSettings().far_step_gain == 3.0
```

- [ ] **Step 2:** Run them. Expected: FAIL (`steps_over` takes no `reach`).
- [ ] **Step 3:** Implement as listed under Files. Keep the count's error at the ramp under
  one step: it only sets the stretch.
- [ ] **Step 4:** Run `pytest -n 4 tests/test_clouds_march.py tests/test_quality.py
  tests/test_perf.py` (the presets' and the knobs' sweep). Expected: PASS.
- [ ] **Step 5: Gate**, each against Task 1's baselines:
  - **Cost:** the march at graze20, graze30 and limb at least 20 % lower at HIGH and at ULTRA,
    with the world's weather. The ground and in_clouds poses within ±0.05 ms.
  - **Look:** `compare_shots.py` at graze20, graze30, limb, radii3 and ground: under 2 % of
    the pixels more than 4 levels off, and no ring in a 4× crop across `nearReach`.
  - **Motion:** `cloud_noise.py` at graze30 and the user's pose: still_flicker within 10 % and
    turn_noise within 5 %.
  - If the look or motion fails, try `far_step_gain` 2.0. If that fails too, stop and report
    both runs; do not tune further.
- [ ] **Step 6:** Document it in `clouds.md` ("The raymarch": the far gain) and
  `performance.md` §50, and add the knob to the settings docs where `march_steps` is listed.
  Update CHANGELOG.

### Task 4: Gas giant trial, fewer samples per ray

Measured on 2026-12-21 at the trial's start pose, `--scale 0.5`, 2560×1440, against its
22.7 ms, two runs each (a scratch copy with a GPU timer and `#define` switches):
- stopping a ray at transmittance 0.04 instead of 0.01, as the game's `OPAQUE`: 21.7 ms,
  0.02 % of the pixels more than 4 levels off;
- capping a step at 0.7 optical depth instead of 0.35: 21.5 ms, 0.5 % of the pixels off.

**Files:**
- Modify: `/home/joe/development/WorldBuilder/trials/demo_gas_giant.py`:
  - `const float T_EXIT = 0.04;` beside `FLOOR`, used by the march loop's `T > 0.01`
    and by the two `T > 0.01` tests after it (the floor and the air beyond);
  - `const float OD_CAP = 0.7;` in the step's cap
    `dt = min(dt, max(0.35 / max(sigPrev, 1e-3), fp * 0.75))`.

- [ ] **Step 1:** Make both changes.
- [ ] **Step 2:** Time it. Make a scratch copy of the trial that attaches
  `world_builder.perf.gpu_timer.GpuTimer` at frame 10 and prints the median at the end (as
  in the light-noise plan's Task 5). Run it with `--offscreen --size "2560 1440" --frames 150
  --scale 0.5`, twice. Expected: at most 21.0 ms (both together; each alone measured
  about −1 ms).
- [ ] **Step 3:** Look. Take a shot with `--frames 30 --shot` before and after. Expected:
  under 1 % of the pixels more than 4 levels off. If not, keep only the exit at 0.04 (0.02 %
  measured alone) and record it.
- [ ] **Step 4:** Add both to `performance.md` §50. Update CHANGELOG ("Changed", the trials
  entry).

### Task 5: Wrap-up

- [ ] **Step 1:** In the review's synthesis (`tab:synth`), mark the two applied rows; add an
  "Applied (2)" paragraph to §2 with the measured gains. Rebuild:
  `cd docs/literature && latexmk -pdf cloud-rendering-review.tex && latexmk -c`.
- [ ] **Step 2:** `BACKLOG.md`: under "Speed", record what is left and why it is not in this
  plan (the items below).
- [ ] **Step 3:** Run `pytest -n 4`, `invoke quality` and `pre-commit run --files` on the
  untracked files. Expected: all green.

## Not in this plan (and why)

- **Lower trace resolution, or a longer block in motion.** Both lean on history or blur. The
  user is wary of temporal accumulation (review §5–6).
- **A far-cloud panorama impostor** (Harris). It is history at a coarse scale, and its seam
  risk is real; only if the far march stays costly after Tasks 2–3.
- **Air from tables** (Hillaire 2020). The game's air is already tables. On the gas giant the
  per-step air is 1 ms of 81.
- **The gas giant trial's larger levers** (BACKLOG.md). Half of its 22.7 ms is the light
  march; the next lever there is a baked light volume like the game's (Nubis³'s voxel
  lighting, 10 → 2.2 ms), a design question for the gas giant branch. The two flow layers'
  doubled noise reads cost 3.2 ms; removing them is a look decision. Cheap light once opaque
  was measured not to pay (performance.md §49).
- **Static far jitter** (Nubis³). It is a steadiness change, not a cost change.
