"""
Performance sensors: what a frame costs, part by part.

Benchmarks (``scripts/perf_sweep.py``) turn them on; a game may too, for an
on-screen profiler. Off (the default) they cost next to nothing.

- :mod:`~world_builder.perf.cpu_spans`: main-thread time per part of
  :meth:`World.update <world_builder.world.World.update>`, Panda's render
  submission and Python's garbage collections, per frame.
- :mod:`~world_builder.perf.gpu_timer`: GPU time per render pass (each
  display region of each output), from OpenGL timestamp queries read a few
  frames late (the CPU held at most that many frames ahead, as a window's
  swap chain holds it).
- :mod:`~world_builder.perf.machine`: what the machine is (CPU, GPU, driver,
  versions), for a result file's header.
- :mod:`~world_builder.perf.affinity`: run on fewer cores (one logical CPU
  per physical core), to measure as a smaller CPU would: a restriction, no
  added load.
"""

from world_builder.perf.cpu_spans import SPANS, Spans, span

__all__ = ["SPANS", "Spans", "span"]
