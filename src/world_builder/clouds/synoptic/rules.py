"""
The cloud genera from the weather: each system's zones (its fronts, warm
sector, comma head, dry slot, cold air; a high's subsidence and its
stratocumulus deck; a tropical cyclone's eye, eyewall and bands) add the
genera the conceptual models put there, over a background of fair-weather
cumulus from the climate.

Coverages add as ``1 - prod(1 - c_i)``. Clearing (a high's subsidence, a
tropical cyclone's eye, a low's dry slot) multiplies what was added before
it; a high's deck, fog and altocumulus are added after.

docs/literature/synoptic-weather-review.tex, section "Genus rules".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from world_builder.clouds.synoptic.fields import DirIndex, local
from world_builder.clouds.synoptic.fronts import (
    FAR,
    front_query,
    fronts_in_radii,
    length,
    overshoot,
)
from world_builder.clouds.synoptic.scales import Scales
from world_builder.clouds.synoptic.systems import (
    Kind,
    intensity,
    position,
    stage,
)
from world_builder.clouds.synoptic.systems import (
    _smoothstep as S,
)
from world_builder.terrain.chart import dirs_from_latlon

#: The genera other than the convective continuum, by their
#: ``genera.GENUS_PRESETS`` names.
LAYERS = (
    "stratus",
    "stratocumulus",
    "nimbostratus",
    "altostratus",
    "altocumulus",
    "cirrus",
    "cirrostratus",
    "cirrocumulus",
)
#: The layers a high's subsidence clears (not the ice cloud above it).
_SUBSIDENCE = (
    "convective",
    "stratus",
    "stratocumulus",
    "nimbostratus",
    "altostratus",
    "altocumulus",
)
#: The warm-front shield, by distance ahead of the front in radii:
#: (genus, start, end, coverage) (carlson1980).
WARM_SHIELD = (
    ("nimbostratus", 0.00, 0.20, 0.95),
    ("altostratus", 0.15, 0.50, 0.85),
    ("cirrostratus", 0.45, 0.85, 0.70),
    ("cirrus", 0.80, 1.20, 0.55),
)
#: How far the warm-front shield's bands fade into each other, in radii.
BAND_EDGE = 0.15
#: A tropical cyclone's spiral bands' pitch, degrees, and their arms: three
#: arms at 15 degrees put a band every factor 1.75 out along a radius (about
#: 30, 55, 95 km round a 10 km eyewall), as satellite pictures show.
BAND_PITCH_DEG = 15.0
BAND_ARMS = 3
#: A tropical cyclone's reach, in its radii (7 radii of maximum wind): its
#: own pattern (eye, eyewall, bands and the gaps between them) replaces the
#: background inside it, fading back over its outer fifth (_tropical).
TC_REACH = 0.8
#: The bands' share of their spiral's turn, by the cosine threshold: whole
#: (the inner core's overcast) out to INNER_CORE radii of maximum wind,
#: narrower out to the reach, with clear gaps between them.
BAND_THRESHOLD = (-1.5, 0.3)
INNER_CORE = 2.0
#: How much the mesoscale texture (in [-1, 1]) bends the bands (radians of
#: their spiral's phase) and thins them, and the principal band's lead:
#: one arm stronger than the others (satellite pictures' one long band).
BAND_BEND = 0.8
BAND_THINNING = 0.5
PRINCIPAL_BAND = 0.35
#: The bands' texture's wavelength, in the storm's radii.
STORM_TEXTURE = 0.3
#: The cover left in a band's gap (a few shallow cumulus), and the gaps' and
#: the bands' convective depth (the bands' falling from near the eyewall to
#: the reach: cumulonimbus to congestus).
TC_GAP_COVER = 0.04
TC_GAP_DEPTH = 0.15
TC_BAND_DEPTH = (0.9, 0.6)
#: The canopy: the cirrostratus over the eyewall and inner bands out to
#: these many radii of maximum wind (fading over the second), its coverage
#: (a thin veil: the bands show through it from orbit), and its outflow
#: arms (anticyclonic flow spreading outward: arms turning the same way as
#: the bands going out, more openly), their pitch, their coverage, and the
#: cirrus on their outer reaches.
CANOPY_RADIUS = (3.0, 5.5)
CANOPY_COVER = 0.8
OUTFLOW_ARMS = 3
OUTFLOW_PITCH_DEG = 35.0
OUTFLOW_COVER = 0.6
OUTFLOW_CIRRUS = 0.6
#: How much stable air (under the warm front's shield, in the warm sector)
#: clears the fair-weather cumulus.
STABLE_CLEARING = 0.8
#: Systems reach this many radii.
REACH = 4.0
#: A front's genera fade out over this many radii past its ends, the broad
#: zones it bounds (the warm sector, the cold air) over this many.
END_FADE = 0.3
ZONE_FADE = 1.0


@dataclass
class GenusFields:
    """The genera at some directions.

    :ivar convective: the cumulus continuum's coverage
    :ivar depth: its convective depth, 0 (humilis) to 1 (cumulonimbus)
    :ivar shelf: a cumulonimbus anvil's spread
    :ivar layers: each other genus's coverage (:data:`LAYERS`)
    :ivar storm: how much a tropical cyclone's own pattern replaces the
        background (:meth:`_Canvas.replace`), 0 elsewhere
    """

    convective: np.ndarray
    depth: np.ndarray
    shelf: np.ndarray
    layers: dict = field(default_factory=dict)
    storm: np.ndarray | None = None


def _gauss(x, x0, sigma):
    return np.exp(-(((x - x0) / sigma) ** 2))


def _bump(x, x0, x1, edge):
    """1 between *x0* and *x1*, falling to 0 over *edge* outside."""
    return S(x0 - edge, x0, x) * (1.0 - S(x1, x1 + edge, x))


class _Canvas:
    """The channels being drawn, with soft additions and clearing. The
    convective background is kept apart: stable air calms it alone
    (:meth:`calm`), not the systems' own convection."""

    def __init__(self, n: int, base: np.ndarray, depth: np.ndarray):
        self.base = np.clip(base, 0.0, 1.0).astype(np.float64)
        self.calmed = np.ones(n)
        self.c = {"convective": np.zeros(n)}
        for g in LAYERS:
            self.c[g] = np.zeros(n)
        self.depth = depth.astype(np.float64)
        self.shelf = np.zeros(n)
        self.clear = {k: np.ones(n) for k in self.c}
        self.storm = np.zeros(n)
        self.post: list = []

    def add(self, name, idx, value):
        v = np.clip(value, 0.0, 1.0)
        self.c[name][idx] = 1.0 - (1.0 - self.c[name][idx]) * (1.0 - v)

    def deepen(self, idx, value):
        self.depth[idx] = np.maximum(self.depth[idx], np.clip(value, 0.0, 1.0))

    def replace(self, idx, weight, cover, depth):
        """A system's own convective *cover* and *depth* in place of the
        background's, by *weight* (1: the system's alone)."""
        w = np.clip(weight, 0.0, 1.0)
        self.calm(idx, 1.0 - w)
        self.add("convective", idx, cover * w)
        self.depth[idx] = self.depth[idx] * (1.0 - w) + np.clip(depth, 0.0, 1.0) * w
        self.storm[idx] = np.maximum(self.storm[idx], w)

    def calm(self, idx, factor):
        """Thin the fair-weather background (stable air)."""
        self.calmed[idx] *= np.clip(factor, 0.0, 1.0)

    def clearing(self, names, idx, factor):
        for name in names:
            self.clear[name][idx] *= np.clip(factor, 0.0, 1.0)

    def later(self, name, idx, value):
        self.post.append((name, idx, value))

    def finish(self) -> GenusFields:
        background = self.base * self.calmed
        self.c["convective"] = 1.0 - (1.0 - background) * (1.0 - self.c["convective"])
        for name, factor in self.clear.items():
            self.c[name] *= factor
        for name, idx, value in self.post:
            self.add(name, idx, value)
        self.shelf = np.maximum(
            self.shelf, S(0.8, 0.95, self.depth) * (self.c["convective"] > 0.05)
        )
        return GenusFields(
            convective=self.c["convective"],
            depth=self.depth,
            shelf=self.shelf,
            layers={g: self.c[g] for g in LAYERS},
            storm=self.storm,
        )


def _low(canvas, idx, x, y, obj, t, sea):
    """An extratropical low: its fronts' genera (x along it, y poleward, in
    its radii)."""
    power = intensity(obj, t)
    s = stage(obj, t)
    f = fronts_in_radii(obj, t)
    pts = np.stack([x, y], axis=-1)

    # The warm front's shield: Ci, Cs, As, Ns as it gets closer.
    d_w, a_w = front_query(pts, f.warm, FAR)
    taper_w = (1.0 - S(0.7 * length(f.warm), length(f.warm), a_w)) * (
        1.0 - S(0.0, END_FADE, overshoot(pts, f.warm))
    )
    overcast = np.zeros(len(idx))
    for genus, lo, hi, cover in WARM_SHIELD:
        layer = cover * _bump(d_w, lo, hi, BAND_EDGE) * taper_w * power
        canvas.add(genus, idx, layer)
        if genus in ("nimbostratus", "altostratus"):
            overcast = np.maximum(overcast, layer)
    # Stable overrunning air: no fair-weather cumulus under the shield.
    canvas.calm(idx, 1.0 - STABLE_CLEARING * overcast)

    # A Shapiro-Keyser low's bent-back front, wrapped in its cloud head.
    if len(f.bent) >= 2:
        d_b, _ = front_query(pts, f.bent, FAR)
        gap = np.abs(d_b)
        fade = 1.0 - S(0.0, END_FADE, overshoot(pts, f.bent))
        canvas.add("nimbostratus", idx, 0.8 * _gauss(gap, 0.0, 0.25) * fade * power)
        canvas.add("altostratus", idx, 0.6 * _gauss(gap, 0.0, 0.5) * fade * power)

    # The cold front: a narrow Cb line, congestus ahead of it.
    d_c, a_c = front_query(pts, f.cold, FAR)
    cold_len = length(f.cold)
    from_triple = cold_len - a_c
    taper_c = (1.0 - S(0.7 * cold_len, cold_len, from_triple)) * (
        1.0 - S(0.0, END_FADE, overshoot(pts, f.cold))
    )
    line = _gauss(d_c, 0.0, 0.08)
    canvas.add("convective", idx, 0.9 * line * taper_c * power)
    canvas.deepen(idx, line * (1.0 - 0.5 * from_triple / max(cold_len, 1e-6)))
    ahead = _bump(-d_c, 0.08, 0.25, 0.05) * taper_c
    if "squall" in obj.variant:
        # A pre-frontal squall line: the band ahead is cumulonimbus.
        canvas.add("convective", idx, 0.85 * ahead * power)
        canvas.deepen(idx, ahead)
    else:
        canvas.add("convective", idx, 0.5 * ahead * power)
        canvas.deepen(idx, 0.5 * ahead)

    # The warm sector: overcast and drizzle near the warm front, Sc
    # elsewhere (mostly over sea).
    rho = np.hypot(x, y)
    # Soft edges: the warm sector's stratus carries on under the warm
    # front's nimbostratus a little way (pre-frontal stratus).
    warm_side = (1.0 - S(-0.25, 0.25, d_w)) * (1.0 - S(-0.25, 0.25, d_c))
    # Broad zones bounded by the fronts fade past the fronts' ends, where
    # which side of them a point is on no longer means anything.
    past_w = 1.0 - S(0.0, ZONE_FADE, overshoot(pts, f.warm))
    past_c = 1.0 - S(0.0, ZONE_FADE, overshoot(pts, f.cold))
    sector = warm_side * (1.0 - S(2.0, 2.5, rho)) * past_w * past_c
    canvas.add("stratus", idx, 0.6 * _gauss(d_w, 0.0, 0.4) * sector * power)
    canvas.add("stratocumulus", idx, (0.35 + 0.3 * sea) * sector * power)
    # The warm sector's moist, stable air: stratus and stratocumulus, not
    # fair-weather cumulus.
    canvas.calm(idx, 1.0 - STABLE_CLEARING * sector * power)

    # The comma head, then the dry slot cutting in behind the cold front.
    # The cloud head outlives the low's deepening: it forms as the low
    # matures and lasts through the occlusion (schultz2011), fading only at
    # the end.
    lasting = float(S(0.3, 0.6, s) * (1.0 - S(0.85, 1.0, s)))
    head = _gauss(x, 0.3, 0.9) * _gauss(y, 0.6, 0.5) * lasting
    canvas.add("nimbostratus", idx, 0.8 * head)
    canvas.add("altostratus", idx, 0.6 * head)
    canvas.add("convective", idx, 0.3 * head)
    canvas.deepen(idx, 0.3 * head)
    slot = _gauss(x, -0.3, 0.4) * _gauss(y, -0.6, 0.5) * float(S(0.2, 0.4, s))
    canvas.clearing(canvas.c.keys(), idx, 1.0 - 0.9 * slot)

    # Cold air behind the cold front over sea: open-cell convection.
    cold_air = _bump(d_c, 0.2, 2.0, 0.2) * sea * power * past_c
    canvas.add("convective", idx, 0.45 * cold_air)
    canvas.deepen(idx, 0.3 * cold_air)
    canvas.add("stratocumulus", idx, 0.3 * cold_air)


def _cutoff(canvas, idx, x, y, obj, t):
    power = intensity(obj, t)
    rho = np.hypot(x, y)
    canvas.add("nimbostratus", idx, 0.5 * _gauss(rho, 0.0, 0.8) * power)
    canvas.add("altostratus", idx, 0.4 * _gauss(rho, 0.0, 1.2) * power)
    showers = _gauss(rho, 0.0, 1.0)
    canvas.add("convective", idx, 0.3 * showers * power)
    canvas.deepen(idx, 0.5 * showers)


def _high(canvas, idx, x, y, obj, t, sea, temperature, elevation):
    """A high: subsidence clears its core; a stratocumulus deck over cold
    sea on its eastern flank (wood2012, klein1993), fog near the coast,
    altocumulus round its edge."""
    power = intensity(obj, t)
    rho = np.hypot(x, y)
    canvas.clearing(
        _SUBSIDENCE,
        idx,
        1.0 - SUBSIDENCE_CLEARING * power * _gauss(rho, 0.0, SUBSIDENCE_WIDTH),
    )
    stable = (
        power * (1.0 - S(14.0, 26.0, temperature)) * sea * (0.5 + 0.5 * S(-0.2, 0.6, x))
    )
    ring = _bump(rho, 0.5, 1.6, 0.3)
    canvas.later("stratocumulus", idx, 0.85 * stable * ring)
    canvas.later("stratus", idx, 0.7 * stable * S(-200.0, -20.0, elevation) * ring)
    canvas.later("altocumulus", idx, 0.35 * power * _bump(rho, 1.0, 1.6, 0.2))


def _spiral(rho, azimuth, arms, pitch_deg, sense, r0):
    """The phase of *arms* logarithmic spirals of *pitch_deg* at polar
    (rho, azimuth counter-clockwise) about the centre, 0 on an arm through
    (r0, 0): with *sense* +1 an arm turns counter-clockwise going in
    (clockwise going out), as a northern cyclone's inflow does."""
    return arms * azimuth + arms * sense * np.log(np.maximum(rho, 1.0) / r0) / math.tan(
        math.radians(pitch_deg)
    )


def tropical_structure(rho, azimuth, r_max, reach, h, texture=None):
    """A tropical cyclone's own pattern at polar (rho metres, azimuth
    radians, counter-clockwise from east) about its eye (hurr_cross.jpg's):
    a clear eye; the eyewall's ring of towers to the tropopause; spiral rain
    bands of towers along the cyclonic inflow (*h*: +1 north, where they
    turn clockwise going out) with clear gaps between them, merging into an
    overcast next to the eyewall; over them the canopy, a thin cirrostratus
    veil with outflow arms (the outflow is anticyclonic but outward: its
    arms turn the same way going out, more openly), cirrus on their outer
    reaches.

    :param texture: the mesoscale texture there, in [-1, 1] (None: 0): it
        bends and thins the bands, so no two arms are alike
    :returns: the convective cover, its depth, the cirrostratus's and the
        cirrus's cover, and the eye's clearing (1 outside it)
    """
    texture = np.zeros_like(rho) if texture is None else np.clip(texture, -1.0, 1.0)
    eye = S(0.3 * r_max, 0.6 * r_max, rho)
    wall = _gauss(rho, r_max, 0.5 * r_max)
    # 0 in the inner core, 1 at the reach
    outward = S(INNER_CORE * r_max, 0.5 * reach, rho)
    threshold = BAND_THRESHOLD[0] + (BAND_THRESHOLD[1] - BAND_THRESHOLD[0]) * outward
    spiral = _spiral(rho, azimuth, BAND_ARMS, BAND_PITCH_DEG, h, r_max)
    phase = np.cos(spiral + BAND_BEND * texture)
    # The principal band: the arm whose turn is nearest the spiral's 0.
    arm = np.cos(spiral / BAND_ARMS)
    lead = 1.0 + PRINCIPAL_BAND * arm
    threshold = threshold + outward * (
        BAND_THINNING * np.maximum(-texture, 0.0) - 0.3 * (lead - 1.0)
    )
    band = S(threshold, threshold + 0.3, phase) * S(0.5 * r_max, r_max, rho)
    cover = np.maximum(wall, np.maximum(band, TC_GAP_COVER))
    band_depth = TC_BAND_DEPTH[0] + (TC_BAND_DEPTH[1] - TC_BAND_DEPTH[0]) * outward
    depth = np.maximum(wall, TC_GAP_DEPTH + (band_depth - TC_GAP_DEPTH) * band)
    depth = np.where(rho < 1.5 * r_max, np.maximum(depth, wall), depth)
    canopy = CANOPY_COVER * (
        1.0 - S(CANOPY_RADIUS[0] * r_max, CANOPY_RADIUS[1] * r_max, rho)
    )
    arms = np.cos(_spiral(rho, azimuth, OUTFLOW_ARMS, OUTFLOW_PITCH_DEG, h, r_max))
    arm = (
        S(0.2, 0.7, arms)
        * S(2.0 * r_max, 4.0 * r_max, rho)
        * (1.0 - S(0.8 * reach, 1.3 * reach, rho))
    )
    cirrostratus = np.maximum(canopy, OUTFLOW_COVER * arm)
    cirrus = OUTFLOW_CIRRUS * arm * S(0.5 * reach, 0.9 * reach, rho)
    return cover, depth, cirrostratus, cirrus, eye


def _tropical(canvas, idx, x, y, obj, t, h, texture=None):
    """A tropical cyclone (x, y in metres east and north of its eye): its
    own pattern (:func:`tropical_structure`) in place of the background
    inside its reach (:data:`TC_REACH`), fading out over its outer half."""
    power = intensity(obj, t)
    r_max = 0.1 * obj.radius
    reach = TC_REACH * obj.radius
    rho = np.hypot(x, y)
    azimuth = np.arctan2(y, x)
    cover, depth, cirrostratus, cirrus, eye = tropical_structure(
        rho, azimuth, r_max, reach, h, texture
    )
    # Whole from half its strength on (a growing or dying storm fades in
    # and out; a mature one is its pattern alone).
    grown = min(1.0, 2.0 * power)
    weight = grown * (1.0 - S(0.5 * reach, reach, rho))
    canvas.replace(idx, weight, cover, depth)
    canvas.clearing(canvas.c.keys(), idx, 1.0 - grown * (1.0 - eye))
    canvas.add("cirrostratus", idx, cirrostratus * grown)
    canvas.add("cirrus", idx, cirrus * grown)


def apply_systems(
    dirs: np.ndarray,
    systems,
    scales: Scales,
    t: float,
    base: np.ndarray,
    sea: np.ndarray,
    temperature: np.ndarray,
    elevation: np.ndarray,
    depth: np.ndarray | None = None,
    texture=None,
) -> GenusFields:
    """The genera at *dirs*: the background (*base* convective coverage and
    *depth*) with every system's zones drawn over it.

    :param sea: share of sea, in [0, 1]
    :param temperature: degrees Celsius
    :param elevation: metres above sea level
    :param texture: ``(idx, wavelength) -> values`` in about [-1, 1] at
        ``dirs[idx]``, a texture a tropical cyclone's bands take
        (:data:`STORM_TEXTURE`; None: smooth)
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    n = len(dirs)
    canvas = _Canvas(n, base, np.zeros(n) if depth is None else depth)
    index = DirIndex(dirs)
    for obj in systems:
        if intensity(obj, t) <= 0.0:
            continue
        lat, lon = position(obj, t)
        centre = dirs_from_latlon(lat, lon)[0]
        idx = index.query(centre, REACH * obj.radius / scales.radius)
        if len(idx) == 0:
            continue
        h = 1.0 if lat >= 0.0 else -1.0
        x_east, y_north, x_along, y_across = local(dirs[idx], obj, t, scales.radius)
        if obj.kind is Kind.TROPICAL:
            _tropical(
                canvas,
                idx,
                x_east,
                y_north,
                obj,
                t,
                h,
                None if texture is None else texture(idx, STORM_TEXTURE * obj.radius),
            )
            continue
        x = x_along / obj.radius
        y = h * y_across / obj.radius  # poleward: the south mirrors the north
        if obj.kind is Kind.LOW:
            _low(canvas, idx, x, y, obj, t, sea[idx])
        elif obj.kind is Kind.CUTOFF:
            _cutoff(canvas, idx, x, y, obj, t)
        else:
            _high(
                canvas,
                idx,
                x_east / obj.radius,
                y_north / obj.radius,
                obj,
                t,
                sea[idx],
                temperature[idx],
                elevation[idx],
            )
    return canvas.finish()


# ── The background ────────────────────────────────────────────────────────────


#: The fair-weather background by latitude (:func:`zonal_cover`): a floor,
#: the equatorial band's peak, the storm tracks' peak; the subtropics in
#: between the floor (the Hadley cells' descending branch: clear).
ZONAL_FLOOR = 0.10
ZONAL_ITCZ = 0.55
ZONAL_TRACK = 0.45
#: A high's subsidence: how much of the cloud under it it clears, and the
#: clearing core's width, its radii (:func:`_high`).
SUBSIDENCE_CLEARING = 0.9
SUBSIDENCE_WIDTH = 0.6


def zonal_cover(lat: np.ndarray, scales: Scales, itcz: float = 0.0) -> np.ndarray:
    """Fair-weather cover by latitude: the wet equatorial band, the storm
    tracks, a floor between."""
    track = 0.5 * (scales.storm_track[0] + scales.storm_track[1])
    return (
        ZONAL_FLOOR
        + ZONAL_ITCZ * _gauss(lat, itcz, scales.hadley_edge / 3.0)
        + ZONAL_TRACK * _gauss(np.abs(lat), track, 12.0)
    )


def instability(humidity: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Air-mass convection's strength: warm and humid air."""
    return S(0.4, 0.8, humidity) * S(20.0, 30.0, temperature)


#: Each kind's swirl of the mesoscale texture at its centre, radians (a
#: high's anticyclonic), and its reach, in its radii.
SWIRL = {Kind.LOW: 3.4, Kind.CUTOFF: 2.0, Kind.TROPICAL: 5.0, Kind.HIGH: -1.0}
SWIRL_REACH = {Kind.LOW: 1.6, Kind.CUTOFF: 1.2, Kind.TROPICAL: 0.8, Kind.HIGH: 1.6}


def swirled(dirs: np.ndarray, systems, scales: Scales, t: float) -> np.ndarray:
    """*dirs* wound by each system's swirl (cyclonic: counter-clockwise in
    the north), most at its centre: the mesoscale texture's coordinates,
    so it curls into spiral arms round the lows."""
    warped = np.array(dirs, dtype=np.float64, copy=True)
    index = DirIndex(dirs)
    for obj in systems:
        power = intensity(obj, t)
        if power <= 0.0:
            continue
        lat, lon = position(obj, t)
        centre = dirs_from_latlon(lat, lon)[0]
        width = SWIRL_REACH[obj.kind] * obj.radius / scales.radius
        idx = index.query(centre, 2.0 * width)
        if len(idx) == 0:
            continue
        angle = np.arccos(np.clip(dirs[idx] @ centre, -1.0, 1.0))
        h = 1.0 if lat >= 0.0 else -1.0
        turn = -h * SWIRL[obj.kind] * power * np.exp(-((angle / width) ** 2))
        p = warped[idx]
        c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
        along = (p @ centre)[:, None] * centre
        warped[idx] = p * c + np.cross(centre, p) * s + along * (1.0 - c)
    return warped
