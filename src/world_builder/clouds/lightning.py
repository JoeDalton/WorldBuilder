"""
Lightning in the thunderstorms: where it strikes, when, and the light it
gives the clouds.

The storms are the weather's cumulonimbus whose places are known: a
:class:`~world_builder.clouds.genera.GeneraSpec`'s cumulonimbus features and
its weather's THUNDERSTORMS pins (:func:`storm_sites`). Each holds two kinds
of lightning, after al-ro's "ray marched lightning with a volumetric cloud"
(Shadertoy):

- **bolts**, cloud to ground: a channel from the cloud's base down to the
  ground (:func:`world_builder.plasma.bolt_branches`), drawn by a
  :class:`~world_builder.plasma.PlasmaBolts` (the reusable plasma FX), each
  lighting the cloud's base where it leaves it (the reference's three glows
  at ``0.9 * CLOUD_START``);
- **internal flashes**: a light jumping about the storm's core, flickering
  (the reference's ``internal`` term: a new place five times a second, a
  size pulsing as ``sin(45 t)``, on in a share of the seconds).

Both are a pure function of the time (:class:`LightningScheduler`: the
reference's ``hash(floor(time * speed))`` slots), so a frame at the same
time is the same frame: shots and benches repeat. The flashes reach the
clouds through the composite (``cloud_composite.frag``,
``cloud_flash.glsl``: :meth:`march.CloudMarch.set_flashes`), every frame as
it is, after the march's history.

Not yet: the weather's own convection without a known place (fronts, squall
lines, the ITCZ: its cumulonimbus is only a field, ``genus_fields``' depth
over 0.8), and the bolts' feet on the terrain (they end at sea level).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from world_builder.clouds.genera import (
    PYRO_SHELF_SHARE,
    PYROCUMULUS,
    GeneraSpec,
    _feature_dirs,
)
from world_builder.plasma import BoltBranch, BoltShape, BoltTimeline, bolt_branches

__all__ = [
    "LIGHTNING_REACH_M",
    "MAX_FLASHES",
    "Flash",
    "LightningRates",
    "LightningScheduler",
    "StormSite",
    "Strike",
    "storm_sites",
]

#: The most flashes lit in the clouds at once (march.MAX_FLASHES)
MAX_FLASHES = 4
#: How far from the camera lightning is seen, metres: a storm farther off
#: neither flashes nor strikes (its bolts a speck, its flash lighting
#: clouds the view cannot resolve; from orbit, only the storms below)
LIGHTNING_REACH_M = 2.0e6


def in_reach(point: ArrayLike, camera: ArrayLike) -> bool:
    """Whether lightning at *point* is seen from *camera* (both planet
    frame, metres): within :data:`LIGHTNING_REACH_M`."""
    offset = np.asarray(point, dtype=np.float64) - np.asarray(camera, dtype=np.float64)
    return float(np.linalg.norm(offset)) <= LIGHTNING_REACH_M


#: The genera whose features hold lightning (an erupting volcano's
#: pyrocumulus too: its ash's static)
STORM_GENUS = "cumulonimbus"
STORM_GENERA = (STORM_GENUS, PYROCUMULUS)


@dataclass(frozen=True)
class StormSite:
    """A storm that holds lightning.

    :ivar centre: its centre's direction from the planet's centre (unit)
    :ivar radius_m: its core's radius, metres (where its towers stand)
    :ivar base_m: its cloud base's height above sea level, metres
    :ivar top_m: its tops' height, metres
    :ivar index: its number (its lightning's seed)
    """

    centre: np.ndarray
    radius_m: float
    base_m: float
    top_m: float
    index: int


def storm_sites(genera: GeneraSpec, base_m: float, top_m: float) -> list[StormSite]:
    """The storms of *genera*: its cumulonimbus and pyrocumulus features
    (their core: a feature's depth is 1 to its radius; a pyrocumulus's base
    where its column is full, its bolts down to the volcano's flanks) and its
    weather's THUNDERSTORMS pins
    (a cluster :data:`synoptic.presets.THUNDERSTORM_RADIUS` cyclone radii
    wide).

    :param base_m: the convective clouds' base, metres above sea level
    :param top_m: their tops, metres
    """
    from world_builder.clouds.synoptic.presets import THUNDERSTORM_RADIUS, Preset
    from world_builder.clouds.synoptic.scales import Scales
    from world_builder.terrain.chart import dirs_from_latlon

    sites: list[StormSite] = []
    radius = genera.weather.planet.radius_m
    for feature, centre, _angle in _feature_dirs(genera):
        if feature.genus in STORM_GENERA:
            base = base_m
            if feature.genus == PYROCUMULUS:
                base = feature.base_m + PYRO_SHELF_SHARE * (top_m - feature.base_m)
            sites.append(
                StormSite(np.asarray(centre), feature.radius_m, base, top_m, len(sites))
            )
    pins = [
        pin
        for pin in getattr(genera.weather, "pins", ())
        if pin.preset is Preset.THUNDERSTORMS
    ]
    if pins:
        cluster = (
            THUNDERSTORM_RADIUS
            * Scales.from_planet(genera.weather.planet).cyclone_radius
        )
        for pin in pins:
            centre = dirs_from_latlon(pin.lat_deg, pin.lon_deg)[0]
            sites.append(
                StormSite(
                    centre, min(cluster, 0.05 * radius), base_m, top_m, len(sites)
                )
            )
    return sites


@dataclass(frozen=True)
class LightningRates:
    """How often and how bright.

    :ivar strike_period: a bolt slot's length, seconds (the reference's
        ``1 / speed``)
    :ivar strike_chance: a slot's chance of a bolt (the reference's
        ``strikeFrequency``)
    :ivar channels: slots in step per storm, offset (the reference's three
        bolts, their series a quarter apart)
    :ivar internal_chance: a second's chance of internal flashes (the
        reference's ``internalFrequency``)
    :ivar internal_rate: their jumps a second (``internalSpeed``)
    :ivar internal_size_m: a flash's size, metres (the reference's: a
        quarter of its cloud's half-width; a cell's, not a cluster's)
    :ivar internal_light: its light at its size, before exposure
    :ivar exit_size_m: the glow where a bolt leaves the cloud, metres
    :ivar exit_light: its light, before exposure
    :ivar bolt_light: a lit bolt's light on the scene per metre of it, at
        its brightest, before exposure (lightning_light.glsl: about 2 x this
        / distance on the ground facing it)
    :ivar flash_ambient: the share of a flash's light the scene's sky light
        gains, near it
    :ivar flash_ambient_reach_m: how far from the camera a flash brightens
        it fully (it falls as 1 / distance squared past)
    :ivar colour: the flashes' colour (the bolts')
    """

    strike_period: float = 1.6
    strike_chance: float = 0.12
    channels: int = 3
    internal_chance: float = 0.5
    internal_rate: float = 5.0
    internal_size_m: float = 1500.0
    internal_light: float = 6.0
    exit_size_m: float = 900.0
    exit_light: float = 8.0
    bolt_light: float = 300.0
    flash_ambient: float = 0.05
    flash_ambient_reach_m: float = 8000.0
    colour: tuple[float, float, float] = (0.55, 0.7, 1.0)


@dataclass(frozen=True)
class Strike:
    """A bolt, cloud to ground.

    :ivar key: its slot's (site, channel, slot): the same key, the same bolt
    :ivar start_s: when its leader leaves the cloud, seconds
    :ivar top: where it leaves the cloud, planet frame (at the storm's time
        0: carried by the clouds' wind)
    :ivar bottom: where it strikes the ground, planet frame
    """

    key: tuple[int, int, int]
    start_s: float
    top: np.ndarray
    bottom: np.ndarray

    def branches(self, shape: BoltShape) -> list[BoltBranch]:
        """Its channels, relative to :attr:`top` (:func:`bolt_branches`)."""
        seed = int(_hash(*self.key, 9.0) * 2**31)
        return bolt_branches(np.zeros(3), self.bottom - self.top, shape, seed)


@dataclass(frozen=True)
class Flash:
    """A light in the clouds.

    :ivar position: planet frame, metres
    :ivar size: metres: its light halves that far off, cloud aside
        (``cloud_flash_pass.glsl``)
    :ivar light: linear rgb at its core, before exposure
    """

    position: np.ndarray
    size: float
    light: tuple[float, float, float]


def _hash(*keys: float) -> float:
    """A number in [0, 1) for *keys* (a slot's): stable across runs (not
    Python's salted hash)."""
    x = 0.0
    for k in keys:
        x = math.sin(x * 12.9898 + float(k) * 78.233 + 37.719) * 43758.5453
        x -= math.floor(x)
    return x


def _tangent_frame(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = (
        np.array([0.0, 0.0, 1.0]) if abs(up[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    )
    east = np.cross(helper, up)
    east /= np.linalg.norm(east)
    return east, np.cross(up, east)


class LightningScheduler:
    """The storms' lightning as a pure function of the time.

    :param sites: the storms (:func:`storm_sites`)
    :param planet_radius: metres
    :param rates: how often and how bright
    :param timeline: a bolt's (its exit glow follows its brightness)
    :param ground_m: where the bolts end, metres above sea level
    """

    def __init__(
        self,
        sites: list[StormSite],
        planet_radius: float,
        rates: LightningRates = LightningRates(),
        timeline: BoltTimeline = BoltTimeline(),
        ground_m: float = 0.0,
    ) -> None:
        self.sites = list(sites)
        self.radius = float(planet_radius)
        self.rates = rates
        self.timeline = timeline
        self.ground_m = float(ground_m)
        # Each site's east and north, once; each slot's strike, once (both
        # pure: a frame asks again for the same few)
        self._frames = {id(site): _tangent_frame(site.centre) for site in self.sites}
        self._struck: dict[tuple[int, int, int], Strike | None] = {}  # by id(site)
        self._lit: tuple[float, list[Strike]] | None = None

    # ── bolts ──

    def strikes(self, time_s: float) -> list[Strike]:
        """The bolts lit at *time_s*: struck and not yet over."""
        if self._lit is not None and self._lit[0] == time_s:
            return list(self._lit[1])
        if len(self._struck) > 4096:  # the slots long past
            self._struck.clear()
        out = []
        period = self.rates.strike_period
        span = self.timeline.duration
        for site in self.sites:
            for channel in range(self.rates.channels):
                shift = channel / max(self.rates.channels, 1) * period
                # The slots whose bolt may still be lit: from span back.
                last = math.floor((time_s - shift) / period)
                first = math.floor((time_s - shift - span) / period)
                for slot in range(first, last + 1):
                    strike = self._strike(site, channel, slot, shift)
                    if (
                        strike is not None
                        and strike.start_s <= time_s < strike.start_s + span
                    ):
                        out.append(strike)
        self._lit = (time_s, out)
        return list(out)

    def _strike(
        self, site: StormSite, channel: int, slot: int, shift: float
    ) -> Strike | None:
        key = (id(site), channel, slot)
        if key not in self._struck:
            self._struck[key] = self._make_strike(site, channel, slot, shift)
        return self._struck[key]

    def _make_strike(
        self, site: StormSite, channel: int, slot: int, shift: float
    ) -> Strike | None:
        if _hash(site.index, channel, slot, 1.0) >= self.rates.strike_chance:
            return None
        period = self.rates.strike_period
        # Somewhere in the slot (not all on its beat)
        start = shift + (slot + 0.8 * _hash(site.index, channel, slot, 2.0)) * period
        east, north = self._frames[id(site)]
        angle = 2.0 * math.pi * _hash(site.index, channel, slot, 3.0)
        reach = 0.6 * site.radius_m * math.sqrt(_hash(site.index, channel, slot, 4.0))
        across = reach * (math.cos(angle) * east + math.sin(angle) * north)
        up = site.centre
        top = up * (self.radius + 0.9 * site.base_m) + across
        # Its foot strays from under its top, up to a third of its height.
        height = 0.9 * site.base_m - self.ground_m
        lean = 2.0 * math.pi * _hash(site.index, channel, slot, 5.0)
        stray = height / 3.0 * _hash(site.index, channel, slot, 6.0)
        foot_across = across + stray * (math.cos(lean) * east + math.sin(lean) * north)
        foot_dir = up * self.radius + foot_across
        foot_dir /= np.linalg.norm(foot_dir)
        bottom = foot_dir * (self.radius + self.ground_m)
        return Strike((site.index, channel, slot), start, top, bottom)

    # ── flashes ──

    def flashes(
        self,
        time_s: float,
        camera: ArrayLike | None = None,
        carry: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> list[Flash]:
        """The lights in the clouds at *time_s*: each storm's internal flash
        (in its seconds of them) and each lit bolt's exit glow, the nearest
        :data:`MAX_FLASHES` to *camera* (planet frame) within
        :data:`LIGHTNING_REACH_M` of it, nearest first.

        :param carry: a point at the storms' time 0 to where the clouds'
            wind has carried it now (None: they stand)
        """
        rates = self.rates
        colour = np.asarray(rates.colour)
        out: list[Flash] = []
        for site in self.sites:
            second = math.floor(time_s)
            if _hash(site.index, second, 7.0) < rates.internal_chance:
                jump = math.floor(time_s * rates.internal_rate)
                h = [_hash(site.index, jump, 8.0 + k) for k in range(4)]
                east, north = self._frames[id(site)]
                angle = 2.0 * math.pi * h[0]
                off = 0.5 * site.radius_m * math.sqrt(h[1])
                height = site.base_m + (0.25 + 0.5 * h[2]) * (site.top_m - site.base_m)
                position = site.centre * (self.radius + height) + off * (
                    math.cos(angle) * east + math.sin(angle) * north
                )
                pulse = math.sin(45.0 * (time_s - second)) + 5.0  # 4 to 6
                size = rates.internal_size_m * pulse / 5.0
                light = rates.internal_light * (0.5 + h[3]) * colour
                out.append(Flash(position, size, tuple(light)))
        for strike in self.strikes(time_s):
            _, _, brightness = self.timeline.at(time_s - strike.start_s)
            if brightness <= 0.0:
                continue
            light = rates.exit_light * brightness * colour
            out.append(Flash(strike.top, rates.exit_size_m, tuple(light)))
        if carry is not None:
            out = [Flash(carry(f.position), f.size, f.light) for f in out]
        if camera is not None:
            cam = np.asarray(camera, dtype=np.float64)
            out = [f for f in out if in_reach(f.position, cam)]
            out.sort(key=lambda f: float(np.linalg.norm(f.position - cam)))
        return out[:MAX_FLASHES]
