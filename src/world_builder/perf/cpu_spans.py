"""
Main-thread time per part of a frame.

The world's update marks its parts with :func:`span`::

    with span("terrain"):
        body.terrain.update(...)

Off (the default), a span is one shared do-nothing context: no clock is read.
On (:meth:`Spans.enable`), each frame's spans add up per name, in
milliseconds, until :meth:`Spans.end_frame` hands the frame's totals over.
Spans may nest; each counts its whole time (a parent includes its children).

Python's garbage collections are timed too (``gc gen0`` ... ``gc gen2``), as
are methods :meth:`Spans.wrap` patches (Panda's render submission, a part no
span marks).
"""

from __future__ import annotations

import gc
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

#: Panda's tasks :meth:`Spans.wrap_panda` times: ShowBase method -> name.
PANDA_TASKS = {
    "_ShowBase__igLoop": "panda render",
    "_ShowBase__garbageCollectStates": "panda state gc",
}


class _Off(AbstractContextManager):
    """The span of a recorder that is off: nothing at all."""

    def __exit__(self, *exc) -> None:
        return None


_OFF = _Off()


class _On(AbstractContextManager):
    __slots__ = ("_totals", "_name", "_start")

    def __init__(self, totals: dict[str, float], name: str):
        self._totals = totals
        self._name = name
        self._start = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self._totals[self._name] += (time.perf_counter() - self._start) * 1e3


class Spans:
    """Per-frame main-thread time by name, in milliseconds."""

    def __init__(self):
        self.enabled = False
        self._frame: dict[str, float] = defaultdict(float)
        self._gc_start = 0.0
        self._wrapped: list[tuple[Any, str, Any]] = []

    def span(self, name: str) -> AbstractContextManager:
        """:returns: a context that adds its time to *name* (nothing when
        off)"""
        if not self.enabled:
            return _OFF
        return _On(self._frame, name)

    def add(self, name: str, ms: float) -> None:
        """Add time measured elsewhere to *name* (nothing when off)."""
        if self.enabled:
            self._frame[name] += ms

    def enable(self) -> None:
        """Start recording (and timing the garbage collector)."""
        if self.enabled:
            return
        self.enabled = True
        self._frame.clear()
        gc.callbacks.append(self._gc)

    def disable(self) -> None:
        """Stop recording, and undo :meth:`wrap`'s patches."""
        if not self.enabled:
            return
        self.enabled = False
        if self._gc in gc.callbacks:
            gc.callbacks.remove(self._gc)
        for owner, method, original in reversed(self._wrapped):
            setattr(owner, method, original)
        self._wrapped.clear()

    def end_frame(self) -> dict[str, float]:
        """:returns: this frame's totals (name -> ms), and start the next"""
        frame = dict(self._frame)
        self._frame.clear()
        return frame

    def wrap(self, owner: Any, method: str, name: str) -> None:
        """Time every call of ``owner.method`` as *name* (patched on the
        class or object until :meth:`disable`). Patch before anything keeps
        the method itself (Panda's tasks hold the bound method they were
        given: wrap ShowBase's before ShowBase is built)."""
        original = getattr(owner, method)
        totals = self._frame

        def timed(*args, **kwargs):
            if not self.enabled:
                return original(*args, **kwargs)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                totals[name] += (time.perf_counter() - start) * 1e3

        self._wrapped.append((owner, method, original))
        setattr(owner, method, timed)

    def wrap_panda(self) -> None:
        """Time Panda's render submission and state collection
        (:data:`PANDA_TASKS`): call before ShowBase is built."""
        from direct.showbase.ShowBase import ShowBase

        for method, name in PANDA_TASKS.items():
            self.wrap(ShowBase, method, name)

    def _gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_start = time.perf_counter()
        else:
            self._frame[f"gc gen{info['generation']}"] += (
                time.perf_counter() - self._gc_start
            ) * 1e3


#: The recorder the world's parts report to.
SPANS = Spans()
#: ``SPANS.span``: ``with span("terrain"): ...``
span: Callable[[str], AbstractContextManager] = SPANS.span
