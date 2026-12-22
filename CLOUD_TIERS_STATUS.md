# Far-planet cloud tiers: the plan and where it stands

Status as of 2026-12-22. Branch `97-cloud-cost-in-heavy-coverage-scenes`,
worktree `../WorldBuilder-far-clouds`. Nothing is committed: every change
below is in the working tree.

## The goal

Before this work, every cloudy body (the home planet, the ice body, the
volcanic planet) ran the full cloud raymarch every frame. That included its
light volume and its cloud shadow maps, however small the body was on
screen.

Now only the body the camera is near runs them. Every other cloudy body
draws its clouds with its **decks**, flat cloud spheres that until now were
drawn only in the sea's reflection, and frees those buffers.

Video memory counts as much as frame time here, because some target
machines have 3 and 4 GB cards.

- **Plan:** `docs/superpowers/plans/2026-12-21-far-planet-cloud-tiers.md`
- **Spec:** the outline `plan_solar_system.txt`, in the main checkout and
  not tracked.
- **Progress ledger:** every ruling, review result and deferred point is in
  `.superpowers/sdd/2026-12-21-far-planet-cloud-tiers/progress.md`. That
  folder is git-ignored and also holds each task's brief and report.

## How it works

- **Near or far.** Each frame, World computes each cloudy body's *footprint*
  at the nearest point of its cloud layer: how coarse the clouds look there,
  in the march's pixel. It is the same measure the shaders use to flatten
  distant clouds.
  - A body comes near below `march_warm` (1.3).
  - It goes far above 1.2 × `march_warm` (1.56).
  - At most one body is near.
  - A 2 s hold, timed on real frame time, stops two bodies that are both in
    range from swapping places.
  - A body leaving or entering range switches at once, so a teleport is
    never delayed.
- **The fade.** Between `deck_fade_start` (0.6) and `deck_fade_end` (1.0),
  the raymarch and the decks cross-fade.
  - Flying in: the raymarch warms up over several frames while the decks are
    still drawn alone. It is ready before the fade starts.
  - Flying out: the clouds go through the fade, and the raymarch, light
    volume and shadow maps are freed only once the decks show alone. They
    are freed one per frame.
  - A teleport keeps the decks drawn until the raymarch is ready, and
    `World.loading` stays true meanwhile.
- **Settings.** The three knobs are on `CloudSettings`. Their ranges cannot
  overlap (0.3-0.9, 0.95-1.25, 1.3-4.0), so no menu move or saved config can
  put them out of order.
- **Far bodies** show no lightning, and shade their ground's cloud shadow
  per pixel (0.01-0.09 ms).
- **Tools:**
  - `World.force_cloud_tier(body, True | False | None)`;
  - `terrain_shots.py --cloud-tier near|far --cloud-tier-body NAME`;
  - `frame_profile.py --space --vram`, with parts `clouds:<body>` and
    `free:<body>`;
  - the `handover` flight in `perf_flights.py`.

## The tasks

| Task | What | State |
|---|---|---|
| 1 | Measure what far bodies cost (gate) | done, reviewed |
| 2 | The near-body choice and the fade (`clouds/tiers.py`, 3 knobs) | done, reviewed |
| 3 | A body switches tier: warm, fade, free (`PlanetClouds.set_tier`) | done, reviewed |
| 3bis | The video memory leak on each free/rebuild | done, reviewed |
| 4 | World runs the tiers | done, reviewed |
| 5 | What a far body still shows (shots) | done, reviewed |
| 6 | Flights, the after table, docs | **almost done**: see below |
| — | Whole-branch final review | **not started** |

## Results

- **Task 1:** freeing the far bodies was worth it on memory alone.
- **Task 3bis:** each handover used to leak about 128 MB at 1440p. That is
  fixed. A fixed +59 MB remains after five handovers; it is the graphics
  driver's own pool, since Panda's object counts stay flat over 10 cycles.
- **Task 5:**
  - Far bodies were still getting lightning flashes; this is fixed.
  - Cloud shadows on a far body's ground: only the shadow edges differ.
  - The air in front is handled the same way by the raymarch and the decks.
- **Task 6:**

  | 2560 × 1440 | Frame time, before → after | Video memory, before → after |
  |---|---|---|
  | HIGH, home planet near | 9.08 → 8.27 ms | 2539 → 2004 MB |
  | HIGH, from the moon | 4.35 → 2.41 ms | 2555 → 1789 MB |
  | ULTRA, home planet near | 13.77 → 12.55 ms | 4383 → 3375 MB |
  | ULTRA, from the moon | 5.28 → 2.83 ms | 4419 → 2978 MB |

  - Per far body, about 100, 105, 260 and 490 MB are freed at LOW, MID,
    HIGH and ULTRA.
  - The whole frame at LOW from a far viewpoint is 1,130 MB (was 1,430).
  - Going near used to cost one 8.25 ms frame; that work is now split over
    three frames.

## Decisions taken with the user

- Memory alone justifies the work.
- The leak hunt was split out of Task 3 into Task 3bis.
- **The seam is accepted.** In the middle of the fade the raymarch and the
  decks differ by 7.9 % of pixels: the decks are sharper, bluer at the limb,
  and pinker and duller at the terminator. This is logged in `BACKLOG.md`.
- **The teleport warm-up is accepted.** For about half a second after a
  teleport to the ground, the decks seen from below look like broken cloud
  where the raymarch shows overcast, at +2.9 ms a frame. This is logged in
  `BACKLOG.md`.

## Where it stopped, and what is left

**Task 6 found a plan defect.** The plan had put the warm-up threshold
*below* the fade (0.45 < 0.6 < 1.0), so the fade was never used: bodies
swapped with a quick cross-fade at 0.54. The spec says the warm-up starts
beyond the fade's end. The fix reorders the thresholds to 0.6 < 1.0 < 1.3.
Its cost is that the one nearest body keeps its raymarch (about 260 MB at
HIGH) out to about twice the distance.

The fix was interrupted on 2026-12-22:

- **Done:**
  - the knobs reordered, with their ranges and their check;
  - the tests updated, plus a new planet test;
  - `clouds.md`, `BACKLOG.md` and the CHANGELOG mostly updated;
  - the tier tests pass (119) and `invoke quality` passes.
- **Not done:**
  1. Rerun the `handover` flight at HIGH and ULTRA (twice, keeping the
     second run) with the new thresholds. Check that no handover frame is
     above the flight's p95 + 2 ms.
  2. Update the handover paragraph in `docs/source/performance.md` §55
     (marked "To redo") and in `frame_profile.md`, then remove the note.
  3. Run the full `pytest -n 4` (last full run: 1971 passed, before the
     reorder).
  4. The Task 6 review, then the whole-branch final review on the most
     capable model, with one fix round if needed.

**Still open, already in the backlog or the ledger:**
- One 12.8 ms frame can appear when Python's garbage collector runs during a
  warm-up.
- Lightning stops a few frames before a body finishes fading out.
- A handful of minor test and encapsulation points.

The game is consistent as it stands: bodies now go through the fade, and
are freed only after the decks show alone. It is safe to commit; only the
re-measurement and the reviews are missing.
