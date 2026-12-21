# Cloud Light Cost, Earlier Far Steps and the Terminator Mismatch — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the raymarch's lighting cheaper, start the far step gain earlier if the look holds, and find and fix the deck's three lightings near the terminator.

**Architecture:**
- **Light (Tasks 2 and 3).** The march lights every cloud sample through `cloudRadianceAt` (`cloud_shading.glsl`), which costs 15-40 % of the march (performance.md §50). First measure its parts with debug bits. Then apply the exact savings: the phase function once per ray, and the sky read fused into the sun read where they read the same texel. Then try two approximations, each behind a gate on look and motion.
- **Far steps (Task 4).** The gain (`farGain`, from §50) starts at `nearReach`, which is past most grazing rays. A knob moves its start to a fraction of `nearReach`.
- **Terminator (Task 1).** Reproduce the user's two-body pose. Take the deck's lighting apart with the existing debug bits, then fix the part that disagrees.

**Tech Stack:** GLSL 4.3 (Panda3D), Python 3.14, pytest, the repo's measuring scripts (`frame_profile.py`, `terrain_shots.py`, `cloud_noise.py`, `--set`).

**Spec:** none. The user's request of 2026-12-21: "Starting the longer far steps earlier", "terminator lighting inconsistency", "investigate cheaper lighting solutions". The sources are:
- BACKLOG.md "Raymarch → Look" (the terminator entry);
- BACKLOG.md "Speed" (the far march without history: what is left);
- performance.md §50-51.

## Global Constraints

- Work in the worktree `/home/joe/development/WorldBuilder-far-clouds`, branch `97-cloud-cost-in-heavy-coverage-scenes`. **Never commit:** the user commits; skip every commit step.
- Ignore branch 96 and `trials/`.
- **Ask the user before every CPU- or GPU-heavy run:** each `frame_profile`, `terrain_shots`, `cloud_noise` or full-suite batch. Give the run and its rough length, wait for a yes, and batch a task's runs into one ask. Single test files need no ask.
- Python: `/home/joe/development/SpaceFlight/.venv/bin/python` with `PYTHONPATH=src`. Without it, the venv's editable install of the main checkout is imported instead.
- Tests: `pytest -n 4` (never `-n auto`). Quality: `PATH=/home/joe/development/SpaceFlight/.venv/bin:$PATH invoke quality`, plus `pre-commit run --files` on untracked files.
- Update `CHANGELOG.md` `## Unreleased` at the end of every task.
- Run GPU timings twice after a GLSL edit (the first run recompiles the shader); CPU noise is ±12 %.
- **Shot comparisons:** `read_image` returns floats in 0-1, so multiply by 255 before counting "pixels more than 4 levels off". The run-to-run floor is 0.005-0.13 %.
- The CPU mirror of a shader function lives in `clouds/march.py` or `clouds/tops.py` and is tested in `tests/test_clouds_march.py`.

**The poses.** Home point (20.91, 30.4) on `planet`, `--sun 210 35`, 2560 x 1440 offscreen:
- graze20: `20.91 30.4 20000 -120 -5`
- graze30: `20.91 30.4 30000 -120 -5`
- limb: `20.91 30.4 600000 -120 -60`
- radii3: `20.91 30.4 1800000 -120 -70`
- ground: `20.91 30.4 800 0 0`
- in_clouds: `20.91 30.4 2700 0 0`
- user: `--start 20.91 30.4 --at 18.76235 33.83702 6326 -97.3 -4.8` (no `--sun`)
- terminator: `--start 20.91 30.4 --at-body ice --at 2.24106 -91.57041 12036 -106.2 -7.4 --cloud-time 222` (no `--sun`)

**Cost** is the `g_march` column of `frame_profile.py --offscreen --mid --pose graze20 graze30 limb ground in_clouds --parts clouds --gpu-passes --frames 60`, at `--quality high` and `--quality ultra`.

**Motion** is `cloud_noise.py --body planet --start-lat 20.91 --start-lon 30.4 --start-alt 30000 --start-heading -120 --start-pitch -5 --at 18.76235 33.83702 6326 -97.3 -4.8 --offscreen`: still_noise, still_flicker and turn_noise.

## Review Focus

- **The night side, eclipses and ring shadows.** `sunlight` is zero or dimmed there. The hoisted phase and the fused reads must not change those pixels (Task 3's shots include the terminator pose).
- **The multi-genus loop** (genera sharing a band, `cloud_march.glsl` ~1190-1270). It lights each genus with its own field, so a hoisted phase is per genus, not per ray.
- **Recipe genera** (stratus and nimbostratus sheets: `localSteps` 0, sun terms from the far table, debug bit 8192). The fused read must take the path where `nearAt == p`, and only that path.
- **The flash pass** (`cloud_flash_march*.frag`). It includes `cloud_march.glsl` with `main` compiled out, so any signature change in `cloud_shading.glsl` must still compile there and in the deck shaders that include it (`grep -l cloud_shading src -r`).
- **A camera inside a cloud** (in_clouds) and rays starting in a cloud, where the first sample is lit at t ≈ 0. The phase computed before the loop must equal the in-loop one.

---

### Task 1: The terminator's three lightings, reproduced and fixed

**Files:**
- Modify: decided by Step 3. The suspects are in `src/world_builder/clouds/shaders/cloud_shading.glsl` (`cloudRadianceFrom`'s far-table mix, `deckLightCosMin`), `cloud_field.glsl` (`LIGHT_LOCAL_FOOTPRINT`, `cloudTwilight`) and `noise.deck_light_table`.
- Test: `tests/test_clouds_march.py`, or the test file that holds `deck_light_table`'s tests (`grep -ln deck_light_table tests`).
- Docs: `docs/source/clouds.md`, BACKLOG.md (move the entry to done), CHANGELOG.

**Interfaces:**
- Consumes: `terrain_shots.py --start/--at-body/--cloud-time/--cloud-debug`.
- Produces: nothing later tasks consume. Task 3 adds the terminator pose to its look gates.

- [ ] **Step 1: Reproduce (ask first: 8 shots, ~4 min).** Take the terminator pose at HIGH, 1600 x 900 (the user's size), plain and with `--cloud-debug` 1024, 512, 16384, 8192, 1, 2048 and 256, into `scratchpad/term/<bits>/`. Expected: the plain shot shows three bands: the near deck grey with orange-pink tops, a flat brighter orange band, and a pale pink horizon. If it does not, try `--cloud-time 0` and the user's game time ×1 (222 s), then stop and report with the shots.
- [ ] **Step 2: Locate the bands.** For each shot, average a 40-pixel-wide vertical strip at the image centre and print the mean colour per 20-row band. Read each band's distance from the march: rerun the plain shot with `--cloud-debug 128` (step view) if needed, or compute it from the pose. Then convert each band's distance to a footprint: pixel angle × distance / feature, with feature 2000 m for convective and 10 000 m for stratus.
- [ ] **Step 3: Rule on the cause.** It is the first of these whose bit removes the band edge, i.e. makes the two bands' mean colours agree within 4 levels:
  - **(a) The far table against the volume** (bit 512 or 1024 changes the near band only; the edge sits at footprint 0.15-0.6). Fix: make the far table's sun term (`noise.deck_light_table`) use the same `deckLightCosMin` mapping and reddened `sunlight` as the volume path at the same cosine. Test: a CPU mirror of `cloudRadianceFrom`'s mix at `shading` 0 and 1 agrees within 2 % at cosines -0.1 to 0.3, against today's measured disagreement.
  - **(b) The local sun steps' switch** (the edge sits at footprint 0.04, `LIGHT_LOCAL_FOOTPRINT`). Fix: ramp the local steps' weight over footprint 0.03-0.06 instead of switching. Test: the CPU mirror of the weight is continuous (step < 0.05 per 1 % of footprint).
  - **(c) The twilight term** (bit 1 or 256 leaves the pink horizon unchanged; the edge follows `cloudTwilight`'s altitude). Fix: decided with the user, with the measurements in hand, as it is a look choice.
  - **(d) The macro cover** (bit 16384 removes the flat band). Fix: decided with the user.
  - **None of them:** stop and report the band table and the shots.

  Ledger the ruling with the band table.
- [ ] **Step 4: Implement the fix of the matched suspect (a or b)**, test first: watch the named test fail, make it pass, and run `pytest -n 4 tests/test_clouds_march.py` and that file.
- [ ] **Step 5: Gate (ask first: ~6 shots and 2 cost runs, ~12 min).**
  - Look: the terminator pose's band edge within 4 levels.
  - Other poses: graze20, graze30, limb and ground under 1 % of pixels more than 4 levels off.
  - Cost: HIGH within ±0.05 ms at ground and in_clouds.
- [ ] **Step 6:** Docs: clouds.md (the part fixed), BACKLOG (the entry's outcome), CHANGELOG.

### Task 2: What the light costs, by part

**Files:**
- Modify: `src/world_builder/clouds/shaders/cloud_field.glsl`. Debug bit 2 (free today): no local sun steps (`localSteps = 0` in `cloudSunDepth`). Add it to the bits comment at ~line 44.
- Modify: `docs/source/clouds.md` (the debug bits list), `docs/source/frame_profile.md` (a section "The light's parts"), `docs/source/performance.md` §52.
- Test: `tests/test_clouds_march.py`.

**Interfaces:**
- Produces: the table Task 3 rules from, and the baselines (`scratchpad/light/base_<pose>/at.png`, `base_fp_<q>_r<n>.txt`, `base_noise.txt`) that Tasks 3 and 4 compare against.

- [ ] **Step 1: Write the failing test** `test_debug_bit_2_drops_the_local_sun_steps`: the text of `cloud_field.glsl` contains `(uCloudDebug & 2) != 0` within `cloudSunDepth`, and the bits comment no longer says "Bit 2 is free". Run it. Expected: FAIL.
- [ ] **Step 2:** Implement the bit and run the test. Expected: PASS.
- [ ] **Step 3: Measure (ask first: 2 qualities × 2 runs of frame_profile with 6 debug values, then the 7 baseline shots and cloud_noise; ~35 min).**
  - Cost: `frame_profile` with `--cloud-debug 256 1 2 1024 512 2048` at HIGH and ULTRA, twice each.
  - Baselines: shots at graze20, graze30, limb, radii3, ground, in_clouds and terminator, and `cloud_noise`, all from the unchanged shader.
- [ ] **Step 4:** Write the table, per pose and quality: the march, and what each bit saves. Bit 256 is the whole light; bit 1 is the sun depth (volume reads and local steps); bit 2 is the local steps alone; bit 1024 is the window read; bit 512 is the volume against the maps; bit 2048 is the diffuse fade. The rest of 256, beyond bit 1, is the shading arithmetic: phase, powder, far table, sky. Docs as listed; CHANGELOG.

### Task 3: Cheaper light: the exact savings, then two gated approximations

**Files:**
- Modify: `src/world_builder/clouds/shaders/cloud_shading.glsl`:
  - `cloudRadianceFrom` and `cloudRadianceAt` take `float phase` (the caller's `phaseFunction(f, dot(sunDir, -V))`) in place of computing it.
  - In `cloud_field.glsl`: `cloudLightSunDepth` sets `cloudSkyDepth`/`cloudSkyHeld` from its own near read when `localSteps == 0` (then `nearAt == p`). `cloudSunDepth` reads the sky separately only when `localSteps > 0`.
- Modify: `src/world_builder/clouds/shaders/cloud_march.glsl`. Both loops compute the phase once per genus per ray: in the single-genus loop before the segment loop (`only`'s field); in the multi-genus loop cached per genus index in a `float phaseOf[MAX_GENERA]` filled at the first sample of each genus. Pass it in.
- Modify: every other caller of `cloudRadianceAt`/`cloudRadianceFrom` (`grep -rn "cloudRadiance" src`): compute the phase at the call.
- Modify: `src/world_builder/clouds/cloud.py`, only if an approximation passes its gate: knob `light_reuse` (bool, "Light reuse", live, default per the gate).
- Test: `tests/test_clouds_march.py`.

**Interfaces:**
- Consumes: Task 2's table and baselines.
- Produces: `cloudRadianceAt(int genus, Field f, vec3 p, float density, float phase, float shading, float farCoverage, vec3 sunlight, vec3 skylight, vec3 twilight, vec3 weather)`. `V` goes: the phase is the only place it was used. Check that first with `grep -n "\bV\b" cloud_shading.glsl`, and if it is used elsewhere, keep `V` and add `phase`.

- [ ] **Step 1: Write the failing tests:**
  - `test_the_phase_is_taken_once_per_ray`: `cloud_shading.glsl`'s `cloudRadianceFrom` body does not contain `phaseFunction(`, and `cloud_march.glsl` contains `phaseFunction(` outside both `while` loops' bodies (count the occurrences between the `alone &&` loop's start and its closing brace: 0).
  - `test_the_sky_rides_on_the_near_read`: `cloud_field.glsl`'s `cloudSunDepth` reads `cloudLightAt(` for the sky only under `localSteps > 0`.

  Run them. Expected: FAIL.
- [ ] **Step 2:** Implement both exact changes and run the tests and `pytest -n 4 tests/test_clouds_march.py tests/test_quality.py`. Expected: PASS.
- [ ] **Step 3: Gate the exact changes (ask first: cost twice at HIGH and ULTRA, 7 shots, cloud_noise; ~30 min).**
  - Shots within the run-to-run floor (under 0.15 % of pixels more than 4 levels off) at all 7 poses, the terminator included.
  - Noise within 2 %.
  - The march no slower at any pose. Record the saving.
- [ ] **Step 4: Approximation A, the sun depth reused within a light texel.** Keep the last sample's `sunDepth` and its position. Reuse them while the new sample is under half a light-volume texel away (`lightSliceSpacing` across, the chart's texel along) and `shading` is 1. Behind debug bit 65536 first (off = today), measured with `--cloud-debug 65536`.
  - Gate: cost at least 0.1 ms lower at HIGH's graze poses; look under 1 % of pixels more than 4 levels off at the 7 poses; noise still_flicker within 10 % and turn_noise within 5 %.
  - If it passes: a knob `light_reuse` (default on), the bit removed, and tests (the knob exists; the uniform is pushed).
  - If it fails: remove it and record the measurements.
- [ ] **Step 5: Approximation B, the far table alone past `shading` 0.5.** In `cloudRadianceAt`, skip `cloudSunDepth` when `shading < 0.5`, taking the far table's sun terms at full weight. That is footprint ~0.35, inside the 0.15-0.6 fade. Behind bit 131072, with the same gate as A. If it passes, apply it without a knob (the fade's midpoint), with a test on the shader text. Otherwise remove it and record.
- [ ] **Step 6:** Docs: clouds.md ("Lighting": phase per ray, fused read, any approximation kept), performance.md §52, CHANGELOG.

### Task 4: The far steps from an earlier distance

**Files:**
- Modify: `src/world_builder/clouds/cloud.py`. Knob `far_step_start: float = knob(1.0, "Far step start", range=(0.1, 1.0), help="Where the raymarch's longer far steps begin, as a share of the distance where the clouds' shapes fade to their mean (nearReach): lower, fewer samples, the shapes there sampled coarser.")` after `far_step_gain`. The presets take the value the gate picks.
- Modify: `src/world_builder/clouds/march.py`. Uniform `uFarStepStart` pushed in `_apply_live` (as `uFarStepGain`).
- Modify: `src/world_builder/clouds/shaders/cloud_march.glsl`. `uniform float uFarStepStart;`; both loops call `farGain(a, skipReach * uFarStepStart)`, and `skipReach` keeps its own role for `emptySkip`.
- Test: `tests/test_clouds_march.py`.

**Interfaces:**
- Consumes: `farGain(t, reach)` and `far_gain(t, reach, gain)` (§50, unchanged).
- Produces: `CloudSettings.far_step_start`, the uniform `uFarStepStart`.

- [ ] **Step 1: Write the failing test** `test_the_far_steps_can_start_earlier`:
  - `CloudSettings().far_step_start == 1.0`;
  - the shader text contains `uniform float uFarStepStart;`;
  - `farGain(a, skipReach * uFarStepStart)` occurs twice.

  Update `test_the_shader_grows_the_far_steps`'s count of `farGain(a, skipReach)` to the new call. Run. Expected: FAIL.
- [ ] **Step 2:** Implement and run `pytest -n 4 tests/test_clouds_march.py tests/test_quality.py tests/test_perf.py tests/test_demo_tools.py`. Expected: PASS.
- [ ] **Step 3: Sweep (ask first: 3 values × cost at HIGH and ULTRA, 7 shots and cloud_noise each; ~60 min).** Try `--set clouds.far_step_start=` 0.5, 0.35 and 0.27; the last is footprint 0.04, where the light is the volume's alone. Measure against Task 2's baselines, or Task 3's if they moved.
- [ ] **Step 4: Rule** on the lowest value that passes all of:
  - graze20, graze30 and limb's march at least 10 % below `far_step_start` 1 at HIGH;
  - look under 2 % of pixels more than 4 levels off at the 7 poses, with no ring in a 4× crop across `skipReach * value` at graze30;
  - still_flicker within 10 % and turn_noise within 5 %.

  Set the default (every preset) to it. If none passes, keep 1.0 and record all three.
- [ ] **Step 5:** Docs: clouds.md (the far gain's start), quality.md (the knob's row), performance.md §52, CHANGELOG.

### Task 5: Wrap-up

- [ ] **Step 1:** BACKLOG "Speed": update the "Far march without history: what is left" entry with what this plan settled.
- [ ] **Step 2:** In the review (`docs/literature/cloud-rendering-review.tex`), add an "Applied (3)" paragraph with the measured gains to §2. Rebuild with `cd docs/literature && latexmk -pdf cloud-rendering-review.tex && latexmk -c`.
- [ ] **Step 3 (ask first: ~5 min of CPU):** `pytest -n 4`, `invoke quality`, and `pre-commit run --files` on the untracked files. Expected: all green.

## Not in this plan (and why)

- **A light volume at a coarser resolution far away, or a second, far volume.** Task 2's table says whether the volume reads are the cost; if they are, it is the next plan.
- **Static far jitter.** It is a steadiness change, not a cost change.
- **The gas giant trial.** It is on branch 96, which the user set aside.
