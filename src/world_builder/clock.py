"""
A game clock for the demos, the scripts and the tests.

The world takes game time from the app (``load_world(clock=...)``): a
callable returning seconds, frozen while the game is paused, as SpaceFlight's
``GameTimeManager.get_current_time``. The clouds move with it (their wind,
their boiling: :mod:`world_builder.clouds.motion`), as a pure function of it.

:class:`RealTimeClock` has that manager's signature (``get_current_time``,
``get_time_step``, ``pause``, ``resume``) for an app without one, plus a time
scale (a time-lapse) and :meth:`~RealTimeClock.set_time` (a shot at a given
time). Pass its bound ``get_current_time`` to :func:`load_world`.
"""

from __future__ import annotations

from typing import Callable


def _frame_time() -> float:
    from panda3d.core import ClockObject

    return ClockObject.get_global_clock().get_frame_time()


def _frame_step() -> float:
    from panda3d.core import ClockObject

    return ClockObject.get_global_clock().get_dt()


class RealTimeClock:
    """Game time: real time times :attr:`scale` from :attr:`start`, frozen
    while paused.

    :param start: the game time now, seconds
    :param scale: game seconds a real second (0: frozen; 60: a minute a
        second)
    :param time_source: real time, seconds (default: Panda's frame time)
    :param step_source: the last frame's real step (default: Panda's)
    """

    def __init__(
        self,
        start: float = 0.0,
        scale: float = 1.0,
        time_source: Callable[[], float] = _frame_time,
        step_source: Callable[[], float] = _frame_step,
    ) -> None:
        if scale < 0.0:
            raise ValueError(f"a clock's scale is >= 0, not {scale}")
        self._real = time_source
        self._step = step_source
        self._scale = float(scale)
        self._paused = False
        self._anchor_real = float(self._real())
        self._anchor_game = float(start)

    def _anchor(self, game: float) -> None:
        """Count from *game* at the real time now."""
        self._anchor_real = float(self._real())
        self._anchor_game = float(game)

    def get_current_time(self) -> float:
        """:returns: the game time, seconds"""
        if self._paused:
            return self._anchor_game
        return (
            self._anchor_game + (float(self._real()) - self._anchor_real) * self._scale
        )

    def get_time_step(self) -> float:
        """:returns: the game time the last frame took, seconds (0 while
        paused)"""
        return 0.0 if self._paused else float(self._step()) * self._scale

    @property
    def is_paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        """Freeze the game time."""
        if not self._paused:
            self._anchor(self.get_current_time())
            self._paused = True

    def resume(self) -> None:
        """Let the game time run on from where it was paused."""
        if self._paused:
            self._paused = False
            self._anchor(self._anchor_game)

    @property
    def scale(self) -> float:
        """Game seconds a real second."""
        return self._scale

    @scale.setter
    def scale(self, value: float) -> None:
        if value < 0.0:
            raise ValueError(f"a clock's scale is >= 0, not {value}")
        self._anchor(self.get_current_time())
        self._scale = float(value)

    def set_time(self, time: float) -> None:
        """Jump to game time *time*, seconds."""
        self._anchor(time)
