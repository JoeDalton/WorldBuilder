"""Which cloudy body runs the raymarch, and how its clouds fade to the decks.

Pure logic, no Panda3D: the world calls it each frame with every cloudy
body's :func:`slab_footprint`. Only the near body (the one :class:`TierChooser`
returns) runs the raymarch, its light volume and its cloud shadow maps; the
others draw their decks. Between :func:`deck_fade`'s ends both draw the same
flat field, so the switch shows no pop.

The footprint is the one the shaders use (``cloud_march.glsl`` and
``cloud.frag``): ``distance * pixel_angle / feature``, a view pixel's share
of the clouds' largest feature, the last to go flat.
"""

from __future__ import annotations

import numpy as np


def slab_footprint(
    camera_planet: np.ndarray,
    radius: float,
    slab: tuple[float, float],
    pixel_angle: float,
    feature: float,
) -> float:
    """The clouds' footprint at the slab's nearest point.

    :param camera_planet: the camera relative to the planet's centre, metres
    :param radius: the planet's radius, metres
    :param slab: ``(base, thickness)`` of the cloud slab above *radius*, metres
    :param pixel_angle: a view pixel's angle, radians
    :param feature: the clouds' largest feature, metres (genus included)
    :returns: the distance to the nearest point of the slab's shell times
        *pixel_angle* over *feature*; 0 inside the slab
    """
    base, thickness = slab
    r = float(np.linalg.norm(camera_planet))
    bottom = radius + base
    top = bottom + thickness
    if r > top:
        distance = r - top
    elif r < bottom:
        distance = bottom - r
    else:
        return 0.0
    return distance * pixel_angle / feature


def deck_fade(footprint: float, start: float, end: float) -> float:
    """The deck's share of a body's clouds.

    :returns: 0 (the march alone) up to *start*, 1 (the deck alone) from
        *end*, a smoothstep between
    """
    if end <= start:
        return 1.0 if footprint >= end else 0.0
    t = min(max((footprint - start) / (end - start), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class TierChooser:
    """The near body among the cloudy ones, with hysteresis and a hold time.

    The hold only stops two candidates in range from swapping back and
    forth; leaving and entering are immediate (a teleport is never held):

    - the near body leaves at once when its footprint exceeds *hysteresis*
      times *warm* (the nearest candidate, if any, taking its place);
    - with no near body, the nearest candidate is taken at once;
    - a rival more than *hysteresis* times nearer replaces a near body still
      in range only *hold_s* after the last change.

    :param warm: a body is a candidate below this footprint
    :param hysteresis: the near body stays until its footprint exceeds this
        times *warm*, or another is this many times nearer
    :param hold_s: the least seconds between a change and a swap between two
        bodies in range
    """

    def __init__(self, warm: float, hysteresis: float = 1.2, hold_s: float = 2.0):
        self.warm = warm
        self.hysteresis = hysteresis
        self.hold_s = hold_s
        self._near: int | None = None
        self._changed_at: float | None = None

    def choose(self, footprints: list[float], now_s: float) -> int | None:
        """:param footprints: each cloudy body's footprint
        :param now_s: the time, seconds (real frame time)
        :returns: the near body's index, or None if none is near enough
        """
        best = None
        for i, f in enumerate(footprints):
            if f < self.warm and (best is None or f < footprints[best]):
                best = i
        cur = self._near
        if cur is None or cur >= len(footprints):
            wanted, held = best, False  # entering: at once
        elif footprints[cur] > self.hysteresis * self.warm:
            wanted, held = best, False  # leaving: at once
        elif best is not None and footprints[best] * self.hysteresis < footprints[cur]:
            wanted, held = best, True  # a swap between two in range
        else:
            wanted, held = cur, False
        if wanted != self._near:
            waited = self._changed_at is None or now_s - self._changed_at >= self.hold_s
            if not held or waited:
                self._near = wanted
                self._changed_at = now_s
        return self._near
