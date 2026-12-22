# Performance sweep: what each knob costs, on any machine

`scripts/perf_sweep.py` measures what every quality knob costs, preset by
preset, in six flights through the solar system world. It writes everything
to **one file** you can carry from machine to machine.
`scripts/perf_report.py` turns that file (or two of them) into a markdown
report.

The target is a **GTX 1060-class GPU with a 4-core CPU, at 1920x1080 and 60
frames a second, with the MID preset**: 16.7 ms of GPU and 16.7 ms of
main-thread CPU a frame.

## Running it on another machine

1. Get the code and its environment:

   ```bash
   git pull
   invoke develop   # poetry install, pre-commit, the native libraries
   ```

2. Close what loads the machine (a browser, a game launcher). Check that the
   GPU is the one you expect, and that it reaches its full clocks under load:

   ```bash
   nvidia-smi --query-gpu=name,pstate,clocks.gr --format=csv
   ```

3. Run the sweep. It takes two to two and a half hours, unattended (80
   minutes on the RTX 3070 machine, 2 h 20 on the GTX 1070 one):

   ```bash
   invoke perf-sweep
   ```

   It prints the plan and its estimated time, then one line per
   measurement. The result is `perf-<host>-<date>.jsonl` in the current
   folder.

4. If it stops (a crash, Ctrl-C, a reboot), carry on where it left off.
   What is already in the file is skipped:

   ```bash
   invoke perf-sweep --resume perf-<host>-<date>.jsonl
   ```

5. Bring the `.jsonl` file back. It is plain text, about 3 MB.

For a quick check (presets only, three flights, a few minutes):
`invoke perf-sweep --quick`.

## Reading it

```bash
python scripts/perf_report.py perf-host-date.jsonl
python scripts/perf_report.py ours.jsonl theirs.jsonl --md report.md
```

The report has these sections:

- **Presets**: each preset in each flight. The wall time is frame to frame;
  the GPU time is the sum of its passes; the CPU time is the main thread's.
  ✓ means GPU and CPU stay within budget on 95 % of frames.
- **Loading**: from launch to `World.ready`, the time taken and the longest
  frames, with what each of them spent.
- **Where the MID frame goes**: the main thread's parts and the GPU's
  passes, per flight.
- **Levers**: what changing one knob from MID saves or costs, averaged over
  the flights it was flown in. The cheapest changes are listed first. Each
  knob is compared with the MID flights flown just before and after it (the
  controls, below), and a noise table gives how far those controls spread:
  a change smaller than its flight's spread is noise.
- **Spikes**: frames over 1.5x the flight's median, and their causes.
- With two files: **the second machine's times over the first's**, per
  flight and per GPU pass. This is the measured ratio that the budgets of
  the first machine should use.

### Budgets per machine

Each file stores raw milliseconds. The budgets are applied when the report
is made, so they can be corrected later without measuring again:

| Profile | GPU speed (x a 1060) | CPU speed (x the target's) | GPU budget | CPU budget |
|---|---|---|---|---|
| `target` | 1 | 1 | 16.7 ms | 16.7 ms |
| `gtx1070` | 1.35 | 1.25 | 12.3 ms | 13.3 ms |
| `rtx3070` | 3 | 1.75 | 5.6 ms | 9.5 ms |

The profile is told from the GPU in the file, or set with `--profile`.
Two files give the measured ratio between their machines. The report prints
the profile that the first machine's budgets should use, given the second's.

## What it does

- **The world**: `solar_system.yaml`, drawn offscreen at 1920x1080, with no
  vsync and no frame cap.
- **CPU cores**: each run uses 4 physical cores, one logical CPU on each
  (`--cpus`; 0 for all). This is a restriction (`os.sched_setaffinity`), not
  added load. The terrain workers size their pool from it: 3 workers.
- **Launches**: every preset, and every value of a knob that only applies
  at launch (texture sizes, cloud genera), gets its own process. Each one
  first records its own loading, frame by frame, until `World.ready`. Then
  it flies.
- **The flights** (`scripts/perf_flights.py`). Each one follows wall-clock
  time, so the path is the same on every machine and only the number of
  frames differs. Each one starts once the world has settled at its start.
  - `ring`: across the ice planet's ring.
  - `low_veg`: 120 m over a forest by the home planet's sea, under clouds.
  - `high`: 30 km over the home planet, with clouds below.
  - `skim`: 2.5 km/s just over the cloud tops.
  - `volcano`: 500 m over a lava river, toward an erupting volcano.
  - `handover`: from 300 km over the home planet to 2,000 km over the moon
    and back in 20 s, looking at the planet: its clouds go to their decks
    on the way out and come back to the raymarch on the way in.
- **The plan**:
  - Every preset in every flight.
  - From MID, each knob set in turn to the values of the presets next to
    MID (LOW and HIGH; `--every-value` adds ULTRA's). Each knob is flown
    only in the flights where its part is drawn: asteroid knobs in `ring`,
    ocean knobs over the sea, and so on.
  - The render knobs follow their presets like the others (render scale
    0.5 / 0.77, MSAA 2x / 8x from MID), and the upscaler is also flown as
    a bilinear stretch (FSR 1 at every preset: `EXTRA_VALUES`).
  - Controls: MID is flown again before every 4 knob values of a part, and
    after its last. A session drifts: compared with one MID flight made at
    the start, every knob of the first sweep seemed to cost about 1 ms in
    the ring, even those that draw nothing there. (The ring costs 1 ms more
    once the camera has been to the home planet: the asteroids' update 0.8
    ms more, the scene's pass 0.9 ms, with the same rocks held. Not
    explained yet.) The presets table shows MID's median flight. A knob
    that needs its own launch is compared with the preset's first flight,
    as fresh as its own.
- **Before a flight** the world is `ready` and settled, and the asteroid
  fields have grown to their whole ranges (`Population.grown`; `ready`
  takes 90 % of them).
- **Reading the GPU times**: a pass's time is its first timestamp to its
  last on the GPU, including the gaps where the GPU waited for the CPU's
  commands. When GPU, CPU and wall time are about equal (the ring), the
  frame is bound by the CPU's draw submission, not by the GPU's shading.
- **Per frame**, it records:
  - the wall time;
  - the main thread's CPU time (`thread_time`; the NVIDIA driver is told to
    sleep, not spin, while it waits: `__GL_YIELD=USLEEP`);
  - the world's parts (the `world_builder.perf` spans);
  - Panda's render submission;
  - Python's garbage collections;
  - the GPU time of each pass, from OpenGL timestamp queries read a few
    frames late. The flights draw offscreen, where no swap chain holds the
    CPU back, so the timer holds it at most that many frames ahead of the
    GPU, as a game's window does (the span `gpu wait`).

  The file keeps statistics (median, p95, p99, max) and the slowest frames'
  causes, not the raw frames.

## The sensors in a game

The sensors are part of the library and can be used anywhere:

```python
from world_builder.perf import SPANS
from world_builder.perf.gpu_timer import GpuTimer

SPANS.enable()                     # the world's parts, per frame
timer = GpuTimer(base.graphicsEngine)
timer.attach()                     # again after a settings change
...
cpu = SPANS.end_frame()            # {"terrain": 0.4, "clouds": 0.6, ...} ms
for frame in timer.take():         # a few frames late
    frame.passes                   # {"reversed_scene:reversed_camera": 3.1, ...} ms
```

They cost nothing while they are off.

## The NVIDIA shader cache

On a machine whose NVIDIA shader cache is full, or turned off, every launch
compiles every shader again on its first draw. Each large shader is one frozen
frame: with an empty cache on the RTX 3070, frames of 12.6, 11.8 and 11.2 s,
and the world ready after 111 s instead of about 30. A single compile cannot be
split over frames. To check, look at whether `~/.cache/nvidia/GLCache` still
grows after a launch. Folders left there by older drivers count against its
size limit.

The first launch after a driver update is cold too. The sweep's flights start
after `ready`, so they are not affected, but its first loading record is: launch
the demo once before a sweep if you want the loading records comparable.
