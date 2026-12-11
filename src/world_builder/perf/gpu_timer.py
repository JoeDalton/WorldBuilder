"""
GPU time per render pass, from OpenGL timestamp queries.

Every display region of every output (the scene, the clouds' march, the
bakes, the post chain, the window) gets a draw callback that writes a
timestamp before and after Panda draws it. A frame's timestamps are read
:data:`LATENCY` frames later, waiting for the GPU if it is still behind
them. That wait is what a window's swap chain does in a game: it lets the
CPU run a few frames ahead and no more. An offscreen output has no swap
chain, and the driver would let the CPU run any number of frames ahead
(timestamps never ready in time, frames whose wall time is the CPU's
alone). The wait is timed as ``gpu wait`` (:data:`~world_builder.perf.SPANS`),
taken out of ``panda render``, where it happens.

A pass that did not draw in a frame (a one-shot bake, an inactive buffer) is
absent from that frame. The frame's total is its first timestamp to its last:
the passes plus the clears and the gaps between them.

    timer = GpuTimer(base.graphicsEngine)
    timer.attach()          # again after anything makes new buffers
    ... frames ...
    for frame in timer.take():
        frame.total_ms, frame.passes   # {"cloud_march": 0.8, ...}
"""

from __future__ import annotations

import ctypes
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from panda3d.core import ClockObject, GraphicsEngine

from world_builder.perf import gl as glcalls
from world_builder.perf.cpu_spans import SPANS

LOGGER = logging.getLogger(__name__)

#: Frames between drawing a frame and reading its timestamps: the most the
#: CPU runs ahead of the GPU (a swap chain's few frames)
LATENCY = 4


@dataclass
class GpuFrame:
    """One frame's GPU time.

    :ivar frame: Panda's frame count when it was drawn
    :ivar total_ms: first timestamp to last
    :ivar passes: pass name -> ms
    """

    frame: int
    total_ms: float
    passes: dict[str, float] = field(default_factory=dict)


class GpuTimer:
    """Per-pass GPU time of every output an engine draws."""

    def __init__(self, engine: GraphicsEngine, gl: glcalls.GL | None = None):
        self._engine = engine
        self._gl = gl if gl is not None else glcalls.load()
        self._clock = ClockObject.get_global_clock()
        self._free: list[int] = []
        self._frame = -1
        self._current: list[tuple[str, int, int]] = []
        self._pending: deque[tuple[int, list[tuple[str, int, int]]]] = deque()
        self._done: list[GpuFrame] = []
        self._wrapped: list[Any] = []
        self._vram_wanted = False
        #: The last (total, free) video memory reading, KB (:meth:`read_vram`)
        self.vram_kb: tuple[int, int] | None = None

    @property
    def frame(self) -> int:
        """Panda's frame count of the last frame drawn (its draws timed):
        what :class:`GpuFrame.frame` will say of it."""
        return self._frame

    @property
    def available(self) -> bool:
        """Whether timestamps can be taken here."""
        return self._gl is not None

    def attach(self) -> int:
        """Time every display region not timed yet (every output's, active
        or not: a one-shot bake is timed when it draws).

        :returns: how many regions it started timing
        """
        if self._gl is None:
            return 0
        added = 0
        for index in range(self._engine.get_num_windows()):
            output = self._engine.get_window(index)
            regions = list(output.get_display_regions())
            for region in regions:
                if region.get_draw_callback() is not None:
                    continue
                region.set_draw_callback(
                    self._callback(self._label(output, region, regions))
                )
                self._wrapped.append(region)
                added += 1
        return added

    def detach(self) -> None:
        """Stop timing (the queries' results still pending are dropped)."""
        for region in self._wrapped:
            region.clear_draw_callback()
        self._wrapped.clear()
        self._pending.clear()
        self._current = []
        self._frame = -1

    def take(self) -> list[GpuFrame]:
        """:returns: the frames read since the last call, oldest first"""
        done, self._done = self._done, []
        return done

    def read_vram(self) -> None:
        """Read the video memory (:attr:`vram_kb`) during the next frame."""
        self._vram_wanted = True

    @staticmethod
    def _label(output: Any, region: Any, regions: list) -> str:
        name = output.get_name()
        if len(regions) <= 1:
            return name
        camera = region.get_camera()
        cam = camera.get_name() if not camera.is_empty() else ""
        return f"{name}:{cam or region.get_sort()}"

    def _callback(self, label: str):
        gl = self._gl

        def draw(cbdata) -> None:
            frame = self._clock.get_frame_count()
            if frame != self._frame:
                self._new_frame(frame)
            begin, end = self._query(), self._query()
            gl.query_counter(begin, glcalls.GL_TIMESTAMP)
            cbdata.upcall()
            gl.query_counter(end, glcalls.GL_TIMESTAMP)
            self._current.append((label, begin, end))

        return draw

    def _query(self) -> int:
        if not self._free:
            ids = (ctypes.c_uint * 64)()
            self._gl.gen_queries(64, ids)
            self._free.extend(ids)
        return self._free.pop()

    def _new_frame(self, frame: int) -> None:
        """At a frame's first draw (the context is current): file the last
        frame's queries, read those old enough."""
        if self._current:
            self._pending.append((self._frame, self._current))
        self._frame = frame
        self._current = []
        if self._vram_wanted:
            self._vram_wanted = False
            self.vram_kb = glcalls.video_memory_kb(self._gl)
        while self._pending and self._pending[0][0] <= frame - LATENCY:
            drawn, queries = self._pending.popleft()
            if not self._ready(queries[-1][2]):
                # The GPU is LATENCY frames behind: wait (a swap chain's wait)
                start = time.perf_counter()
                self._stamp(queries[-1][2])
                waited = (time.perf_counter() - start) * 1e3
                SPANS.add("gpu wait", waited)
                SPANS.add("panda render", -waited)
            self._done.append(self._read(drawn, queries))

    def _ready(self, query: int) -> bool:
        available = ctypes.c_uint64(0)
        self._gl.get_query_object_ui64v(
            query, glcalls.GL_QUERY_RESULT_AVAILABLE, ctypes.byref(available)
        )
        return bool(available.value)

    def _stamp(self, query: int) -> int:
        value = ctypes.c_uint64(0)
        self._gl.get_query_object_ui64v(
            query, glcalls.GL_QUERY_RESULT, ctypes.byref(value)
        )
        return value.value

    def _read(self, drawn: int, queries: list[tuple[str, int, int]]) -> GpuFrame:
        passes: dict[str, float] = {}
        first, last = None, None
        for label, begin, end in queries:
            t0, t1 = self._stamp(begin), self._stamp(end)
            passes[label] = passes.get(label, 0.0) + (t1 - t0) / 1e6
            first = t0 if first is None else min(first, t0)
            last = t1 if last is None else max(last, t1)
        self._release(queries)
        total = (last - first) / 1e6 if first is not None else 0.0
        return GpuFrame(drawn, total, passes)

    def _release(self, queries: list[tuple[str, int, int]]) -> None:
        for _, begin, end in queries:
            self._free.append(begin)
            self._free.append(end)
