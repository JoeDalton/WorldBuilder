"""Helpers shared by the features (the ocean, the clouds, the sky, the
terrain, the asteroids...): numbers, filled arrays, work spread over frames.

The submodules hold the rest: :mod:`.maths` (steps, rotations, frames,
spreads of directions), :mod:`.chart` (latitude, longitude, local maps),
:mod:`.cube_map` (cube maps' texels and lookups), :mod:`.display` (the
display transform's CPU twin), :mod:`.panda` (shaders, offscreen buffers,
fullscreen cards, textures, cull bins)."""

import functools
import math
import time
import typing
from collections.abc import Generator, Iterator
from typing import Any

import numpy as np


def clamp(value: float, minimum: float, maximum: float) -> float:
    """
    :return: value clamped to [minimum, maximum] (exactly min(max(value,
        minimum), maximum))
    """
    return min(max(value, minimum), maximum)


@functools.cache
def type_hints(cls: type) -> dict[str, Any]:
    """:returns: a class's type hints (``typing.get_type_hints``), resolved
    once: they never change, and resolving them took ~0.3 ms a settings
    object (the demo's HUD built 18 a refresh: a 6 ms stutter every 16
    frames). Shared: do not change the dict."""
    return typing.get_type_hints(cls)


def compute_next_power_of_2(x: float) -> int:
    """
    Computes the smallest power of two greater than or equal to x

    :param x: The reference number
    :return: That power of 2, as an int (at least 1)
    """
    return 2 ** math.ceil(math.log2(max(x, 1)))


#: A sun moved by less than this (radians) leaves the shadow maps drawn for it
#: as they are: they are not marched or baked again for a step that small
SUN_TOLERANCE = math.radians(0.05)


def sun_moved(drawn: np.ndarray | None, sun: np.ndarray) -> bool:
    """
    :param drawn: the sun a map was drawn for (unit vector), None = none yet
    :param sun: the sun now (unit vector)
    :returns: whether they are more than :data:`SUN_TOLERANCE` apart
    """
    if drawn is None:
        return True
    cosine = float(np.clip(np.dot(drawn, sun), -1.0, 1.0))
    return cosine < math.cos(SUN_TOLERANCE)


def filled(kind, size: int):
    """A Panda shader-input array (``PTA_int``, ``PTA_float``,
    ``PTA_LVecBase4f``, ``PTA_LMatrix4f``, ...) of *size* elements, each set:
    0, zero vectors, identity matrices. Panda's ``empty_array`` does not
    initialise its elements (they hold whatever was in memory), so an
    element a shader reads before it is written would be garbage.

    :param kind: the PTA class
    :returns: ``kind.empty_array(size)``, filled
    """
    array = kind.empty_array(size)
    if size <= 0:
        return array
    # Its class is PointerToArray_<element>, the element's name maybe
    # prefixed Unaligned (PTA_LVecBase4f's: UnalignedLVecBase4f)
    name = kind.__name__.split("_", 1)[1].removeprefix("Unaligned")
    if name == "int":
        value = 0
    elif name in ("float", "double"):
        value = 0.0
    else:
        import panda3d.core as core

        element = getattr(core, name)
        value = element.ident_mat() if hasattr(element, "ident_mat") else element()
    for index in range(size):
        array[index] = value
    return array


class Stages:
    """Work spread over frames: a generator that yields after each stage
    (its name, for the ``world_builder.perf`` spans), :data:`WAIT` to leave
    the rest to the next frame (the pool still at work, or the frame's
    render to do what a stage queued: a texture's upload, a shader's
    compiling).

    :meth:`step` runs stages for at most *budget_ms* a frame (one at
    least); :meth:`finish` runs what is left at once.
    """

    #: What a stage yields to stop for this frame.
    WAIT = ""

    def __init__(self, stages: Iterator[str], label: str, budget_ms: float = 4.0):
        self._stages = stages
        self._label = label
        self._budget_ms = budget_ms
        self.done = False

    def step(self) -> bool:
        """Run this frame's stages. :returns: whether all are done"""
        from world_builder.perf.cpu_spans import SPANS

        start = time.perf_counter()
        while not self.done:
            began = time.perf_counter()
            name = next(self._stages, None)
            if name is None:
                self.done = True
                break
            if name == Stages.WAIT:
                break
            SPANS.add(f"{self._label} {name}", (time.perf_counter() - began) * 1e3)
            if (time.perf_counter() - start) * 1e3 >= self._budget_ms:
                break
        return self.done

    def finish(self) -> None:
        """Run every stage left now (waiting for the pool if need be)."""
        for name in self._stages:
            if name == Stages.WAIT:
                time.sleep(0.001)
        self.done = True


def run_all[T](steps: Generator[Any, None, T]) -> T:
    """:returns: what a staged computation (a generator, a ``yield``
    between two stages) returns, run all at once"""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value
