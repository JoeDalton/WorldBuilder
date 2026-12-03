"""
The clouds' motion: wind, a slow morph, and convective boiling, as a pure
function of the game time (docs/superpowers/specs/2026-12-02-cloud-motion-design.md).

The weather (coverage, depth, the genera's cubes) stays where it is. Only the
noise the clouds are cut from moves through it, so clouds form at the upwind
edges of the covered areas and fade at the downwind ones:

- **the wind** turns the whole noise about the planet's centre (a rotation,
  so the clouds keep their heights everywhere on the sphere): ``spin``, the
  low clouds', and ``high_spin``, the high layer's. The light volume and the
  cloud shadow maps, baked from the two coarse octaves, follow it by turning
  their charts (:func:`turn_chart_rows`), and re-bake past a tolerance;
- **the morph**: octave 2 drifts slowly against octave 1, so the shapes
  change instead of sliding rigidly (the user's reference shaders, cloud_1
  and cloud_2: the base and the detail scrolled at different velocities);
- **the swirls**: round a tropical cyclone, the noise also turns about the
  eye at the weather's own angular speed there (:func:`weather_swirls`),
  the rotation's shear reset by two phases half a period apart and blended
  (:func:`swirl_phases`): the bands stay, the clouds flow round through them;
- **the boiling**: octaves 3 and 4 and the march's billows rise (and churn
  sideways, each its own way) at a rate by genus: cumulus boil, stratus are
  calm.

Each is an offset in the octave's own noise coordinates, wrapped modulo the
noise's tile, so the precision holds for hours. No extra texture fetch: the
shader adds them to the constant octave offsets (``uGenusMotion``) and turns
the point (``uCloudSpin``).

The boil's "up" is the vertical where the winds are read (a fixed
direction: one varying over the sphere would stretch the noise without bound
over time); far from it the boil leans, adding at most its own speed of
sideways drift.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from world_builder.clouds.noise import (
    NOISE_SIZE,
    OCTAVE_TURNS,
    SWIRL_SAMPLES,
    DensityField,
)
from world_builder.terrain.chart import TangentFrame

#: The boil's rate by genus name or cloud type, metres a second (how fast the
#: fine detail rises through the cloud); a key not listed: DEFAULT_BOIL_MPS.
BOIL_MPS = {
    "cumulus": 1.5,
    "convective": 2.0,
    "cumulonimbus": 3.0,
    "stratocumulus": 0.3,
    "altocumulus": 0.3,
    "altostratus": 0.1,
    "stratus": 0.0,
    "nimbostratus": 0.0,
    "cirrus": 0.0,
}
DEFAULT_BOIL_MPS = 0.5
#: Octave 2's drift against octave 1, as a share of the wind's speed, and its
#: direction off the wind's, degrees (clockwise).
MORPH_SHARE = 0.1
MORPH_TURN_DEG = 60.0
#: The boiling's sideways churn, as a share of its rise, and each moving
#: part's churn direction off the wind's (degrees) and speed against the
#: genus's rate: octave 3, octave 4, the billows.
CHURN = 0.5
BOIL_PARTS = ((120.0, 1.0), (-120.0, 1.3), (180.0, 0.8))
#: The billows' turn (cloud_march.glsl's BILLOW_TURN, columns listed): a test
#: reads the shader.
BILLOW_TURN = ((0.36, 0.48, -0.8), (-0.8, 0.6, 0.0), (0.48, 0.64, 0.6))
#: The billows' offsets wrap at this many noise units: a whole number of
#: tiles for both their samples (the finer one's scale, BILLOW_FINER_SCALE
#: 2.3, times it is 23 tiles).
BILLOW_PERIOD = 10.0 * NOISE_SIZE
#: The heights the winds blow at, metres above sea level: the low clouds' and
#: the high layer's (their angular speed about the centre).
LOW_WIND_HEIGHT = 2000.0
HIGH_WIND_HEIGHT = 9000.0
#: Rows of ``uGenusMotion`` a genus (cloud_field.glsl): octave 2's drift,
#: octave 3's, octave 4's and the billows' offsets.
MOTION_ROWS = 4


@dataclass(frozen=True)
class CloudWind:
    """How the clouds move with the game time: their winds are the weather's
    own (:func:`weather_winds`, read at the planet's origin), this says how
    much they morph and boil.

    :ivar boiling_rate_factor: a factor on every genus's boiling rate
        (:data:`BOIL_MPS`; 0: none)
    :ivar morphing_rate_factor: a factor on the slow drift of octave 2
        against octave 1 that morphs the shapes (:data:`MORPH_SHARE`; 0: none)
    """

    boiling_rate_factor: float = 1.0
    morphing_rate_factor: float = 1.0

    def __post_init__(self) -> None:
        for name in ("boiling_rate_factor", "morphing_rate_factor"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"CloudWind.{name} is >= 0")


@dataclass(frozen=True)
class Winds:
    """The winds the clouds move with (:func:`weather_winds`: the weather's
    at a point), and how much they morph and boil.

    :ivar speed_mps: the low clouds' wind, metres a second
    :ivar toward_deg: the compass direction it blows toward, degrees
        clockwise from north (90: toward the east)
    :ivar high_speed_mps: the high layer's (the cirrus's)
    :ivar high_toward_deg: its direction
    :ivar boil: :attr:`CloudWind.boiling_rate_factor`
    :ivar morph: :attr:`CloudWind.morphing_rate_factor`
    """

    speed_mps: float
    toward_deg: float
    high_speed_mps: float
    high_toward_deg: float
    boil: float = 1.0
    morph: float = 1.0

    def __post_init__(self) -> None:
        for name in ("speed_mps", "high_speed_mps", "boil", "morph"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"Winds.{name} is >= 0")


#: No wind, no morph, no boiling.
STILL = Winds(0.0, 90.0, 0.0, 90.0, 0.0, 0.0)


#: The swirls' most (cloud_swirl.glsl's MAX_SWIRLS: a test reads it): the
#: strongest tropical cyclones.
MAX_SWIRLS = 4
#: A swirl's phase's period, seconds: each phase turns the noise for at most
#: about half of it before it fades out and starts again unturned (the
#: shear near an eyewall winds the noise into threads past that).
SWIRL_PERIOD_S = 600.0
#: Each cross-fade of the phases lasts SWIRL_FADE of a period (30 s), two
#: a period: 2 SWIRL_FADE of the time (the shader blends, twice the noise,
#: only then; 0.15 cost about 1 ms more inside a storm 30 % of the time).
SWIRL_FADE = 0.05
#: Directions a ring of the table's wind is averaged over.
_SWIRL_AZIMUTHS = 64


@dataclass(frozen=True)
class Swirl:
    """The clouds' turn about a tropical cyclone's eye.

    :ivar eye: the eye's unit direction (planet frame)
    :ivar reach: how far it reaches, radians (the storm's pattern's:
        :data:`synoptic.rules.TC_REACH` of its radius)
    :ivar omega: the low clouds' angular speed about the eye's axis, rad/s
        (counterclockwise seen from above: cyclonic in the north), at
        :data:`noise.SWIRL_SAMPLES` from the eye to the reach (sample k at
        ``(k / (SWIRL_SAMPLES - 1))**2`` of it). The high layer does not
        swirl (its canopy's streaks follow the local upper wind).
    """

    eye: tuple
    reach: float
    omega: tuple

    @property
    def low(self) -> tuple:
        """``(eye, reach, omega)``: :func:`noise.swirl_points`'s"""
        return (self.eye, self.reach, self.omega)


def _swirl_rings(
    eye: np.ndarray, angles: np.ndarray, azimuths: int = _SWIRL_AZIMUTHS
) -> np.ndarray:
    """(len(angles), azimuths, 3) unit directions on rings about *eye*"""
    east = np.cross([0.0, 0.0, 1.0], eye)
    if np.linalg.norm(east) < 1e-9:  # an eye at a pole
        east = np.cross([1.0, 0.0, 0.0], eye)
    east /= np.linalg.norm(east)
    north = np.cross(eye, east)
    az = np.linspace(0.0, 2.0 * math.pi, azimuths, endpoint=False)
    across = np.cos(az)[:, None] * east + np.sin(az)[:, None] * north
    d = (
        np.cos(angles)[:, None, None] * eye
        + np.sin(angles)[:, None, None] * across[None]
    )
    return d / np.linalg.norm(d, axis=2, keepdims=True)


def _gradient_ring_wind(obj: Any, state: Any, dirs: np.ndarray) -> np.ndarray:
    """The cyclone *obj*'s gradient wind at *dirs*, counterclockwise about
    its eye (m/s; negative: clockwise), the Coriolis parameter floored as
    :func:`synoptic.fields.wind`'s."""
    from world_builder.clouds.synoptic.fields import _gradient_wind, local
    from world_builder.terrain.chart import latlon

    scales = state.scales
    lat, _ = latlon(dirs)
    floor = 2.0 * scales.omega * math.sin(math.radians(5.0))
    f = np.maximum(np.abs(2.0 * scales.omega * np.sin(np.radians(lat))), floor)
    x, y, _, _ = local(dirs, obj, state.t, scales.radius)
    gu, gv = _gradient_wind(obj, state.t, x, y, f, scales)
    rho = np.maximum(np.hypot(x, y), 1.0)
    return (gv * x - gu * y) / rho


@functools.lru_cache(maxsize=8)
def weather_swirls(weather: Any) -> tuple[Swirl, ...]:
    """The swirls of the weather's tropical cyclones at its time, the
    :data:`MAX_SWIRLS` strongest: their angular speeds the low clouds'
    mean tangential wind on rings about the eye (the cyclone's gradient
    wind, :func:`synoptic.fields._gradient_wind`, over the whole reach:
    :func:`synoptic.fields.wind` turns geostrophic past four radii of
    maximum wind, too fast that near the equator), over the distance to the
    eye's axis (tapered to 0 at the reach where they are used:
    :data:`noise.SWIRL_TAPER`).

    :param weather: the :class:`weather.WeatherSpec`
    """
    from world_builder.clouds.synoptic.rules import TC_REACH
    from world_builder.clouds.synoptic.state import synoptic_state
    from world_builder.clouds.synoptic.systems import Kind, intensity, position
    from world_builder.terrain.chart import dirs_from_latlon

    state = synoptic_state(weather)
    storms = [
        o
        for o in state.systems
        if o.kind is Kind.TROPICAL and intensity(o, state.t) > 0.0
    ]
    storms.sort(key=lambda o: -intensity(o, state.t))
    radius = float(weather.planet.radius_m)
    u = np.linspace(0.0, 1.0, SWIRL_SAMPLES) ** 2
    out = []
    for obj in storms[:MAX_SWIRLS]:
        eye = dirs_from_latlon(*position(obj, state.t))[0]
        reach = TC_REACH * obj.radius / radius
        # the eye's own sample: its first ring's (a hair out)
        angles = np.maximum(u, 0.25 * u[1]) * reach
        rings = _swirl_rings(eye, angles)
        flat = rings.reshape(-1, 3)
        low = (
            _gradient_ring_wind(obj, state, flat).reshape(rings.shape[:2]).mean(axis=1)
        )
        low_r = (radius + LOW_WIND_HEIGHT) * np.sin(angles)
        out.append(
            Swirl(
                tuple(float(v) for v in eye),
                float(reach),
                tuple(float(v) for v in low / low_r),
            )
        )
    return tuple(out)


def swirl_phases(time_s: float, period: float = SWIRL_PERIOD_S) -> tuple:
    """The swirl's two phases at *time_s*: ``(tau_a, tau_b, w_a, w_b)``,
    each phase's turning time (within half a period of 0, reset at its
    period's end) and weight (0 at its reset; the two summing to 1; one
    alone but in the fades, :data:`SWIRL_FADE`). At time 0 the second alone,
    unturned."""
    a = (time_s / period) % 1.0
    b = (time_s / period + 0.5) % 1.0
    x = np.clip(
        (abs(2.0 * a - 1.0) - (0.5 - SWIRL_FADE)) / (2.0 * SWIRL_FADE), 0.0, 1.0
    )
    w_a = 1.0 - float(x * x * (3.0 - 2.0 * x))
    return ((a - 0.5) * period, (b - 0.5) * period, w_a, 1.0 - w_a)


def _toward(east: float, north: float) -> tuple[float, float]:
    """:returns: (speed, compass direction toward) of an (east, north) wind"""
    return math.hypot(east, north), math.degrees(math.atan2(east, north)) % 360.0


def weather_winds(wind: CloudWind, weather: Any, frame: TangentFrame) -> Winds:
    """The weather's own winds at *frame*'s point, at its time: the low
    clouds' its geostrophic wind aloft (:func:`synoptic.fields.wind`, the
    pressure systems' steering flow), the high layer's its upper wind (the
    meandering jets, :func:`genera.upper_wind_at`) at the fastest jet's
    speed.

    :param weather: the :class:`weather.WeatherSpec`
    """
    from world_builder.clouds.genera import upper_wind_at
    from world_builder.clouds.synoptic.fields import wind as synoptic_wind
    from world_builder.clouds.synoptic.state import synoptic_state

    state = synoptic_state(weather)
    up = np.asarray(frame.up, dtype=np.float64)
    low = synoptic_wind(up[None], state.systems, state.scales, state.t, surface=False)
    speed, toward = _toward(float(low[0, 0]), float(low[0, 1]))
    jet = max((j.speed for j in state.jets), default=0.0)
    high = upper_wind_at(weather, up) * jet
    high_speed, high_toward = _toward(float(high[0]), float(high[1]))
    return Winds(
        speed,
        toward,
        high_speed,
        high_toward,
        wind.boiling_rate_factor,
        wind.morphing_rate_factor,
    )


def rotation(axis: ArrayLike, angle: float) -> np.ndarray:
    """:returns: the 3 x 3 rotation by *angle* (radians) about unit *axis*"""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def compass(frame: TangentFrame, toward_deg: float) -> np.ndarray:
    """:returns: the unit tangent toward *toward_deg* (clockwise from north)"""
    a = math.radians(toward_deg)
    return math.cos(a) * frame.north + math.sin(a) * frame.east


@functools.lru_cache(maxsize=16)
def _spin_basis(up: tuple, toward: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Rodrigues' K and K @ K about ``up x toward`` (unit): a turn by a is
    ``I + sin(a) K + (1 - cos(a)) K @ K``."""
    a = np.cross(np.asarray(up), np.asarray(toward))
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return k, k @ k


def _spin(
    frame: TangentFrame, toward_deg: float, speed: float, radius: float, time_s: float
) -> np.ndarray:
    """The noise's turn: features at a fixed noise point (``spin @ p``) move
    along the wind, ``spin.T`` turning them by speed t / radius about
    ``up x wind``."""
    if speed == 0.0 or time_s == 0.0:
        return np.eye(3)
    k, k2 = _spin_basis(tuple(frame.up), tuple(compass(frame, toward_deg)))
    angle = -speed * time_s / radius
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * k2


@dataclass(frozen=True)
class CloudMotion:
    """The clouds' motion at one time (:func:`motion_at`).

    :ivar time_s: the game time, seconds
    :ivar wind: the winds
    :ivar frame: the local frame where the winds are read (planet frame)
    :ivar spin: the low clouds' noise turn (3 x 3; noise read at ``spin @ p``)
    :ivar high_spin: the high layer's
    :ivar swirls: the turns about the cyclones' eyes (:func:`weather_swirls`)
    :ivar phases: their phases now (:func:`swirl_phases`)
    """

    time_s: float
    wind: Winds
    frame: TangentFrame
    spin: np.ndarray
    high_spin: np.ndarray
    swirls: tuple = ()
    phases: tuple = (0.0, 0.0, 0.0, 1.0)

    @property
    def swirl_tau(self) -> float:
        """The dominant phase's turning time (a single evaluation's)"""
        tau_a, tau_b, w_a, _ = self.phases
        return tau_a if w_a >= 0.5 else tau_b

    def offsets(
        self, field: DensityField, key: str | None, detail_scale: float
    ) -> np.ndarray:
        """A field's moving offsets, noise units, wrapped: (4, 3) rows
        octave 2's drift, octave 3's, octave 4's and the billows' (the
        march's, at *detail_scale* times octave 1's frequency).

        :param key: its genus's name or cloud type (:data:`BOIL_MPS`)
        """
        if self.time_s == 0.0:
            return np.zeros((MOTION_ROWS, 3))
        frame = self.frame
        velocity = _velocities(
            field,
            key,
            float(detail_scale),
            self.wind,
            tuple(frame.up),
            tuple(frame.east),
            tuple(frame.north),
        )
        out = velocity * self.time_s
        out[:3] = np.mod(out[:3], NOISE_SIZE)
        out[3] = np.mod(out[3], BILLOW_PERIOD)
        return out

    def moved(
        self, field: DensityField, key: str | None, detail_scale: float = 24.0
    ) -> DensityField:
        """*field* as it is at this time, for the CPU's mirrors
        (:func:`noise.field_coords`, :func:`noise.octave_offsets`)."""
        offsets = self.offsets(field, key, detail_scale)
        swirl = (
            (self.swirl_tau, tuple(s.low for s in self.swirls)) if self.swirls else None
        )
        return replace(
            field,
            spin=tuple(float(v) for v in self.spin.ravel()),
            octave_shifts=tuple(tuple(float(v) for v in row) for row in offsets[:3]),
            swirl=swirl,
        )

    def carried(self, earlier: CloudMotion, point: ArrayLike) -> np.ndarray:
        """Where the low clouds at *point* (planet frame) at *earlier*'s time
        are now: ``spin.T @ earlier.spin @ point``."""
        p = np.asarray(point, dtype=np.float64)
        return self.spin.T @ (earlier.spin @ p)


@functools.lru_cache(maxsize=64)
def _velocities(
    field: DensityField,
    key: str | None,
    detail_scale: float,
    wind: Winds,
    up: tuple,
    east: tuple,
    north: tuple,
) -> np.ndarray:
    """:meth:`CloudMotion.offsets` a second, unwrapped (each a constant:
    the motion's offsets are these times the time)."""
    frame = TangentFrame(np.asarray(up), np.asarray(east), np.asarray(north))
    out = np.zeros((MOTION_ROWS, 3))
    scale = np.asarray(field.noise_scale, dtype=np.float64)
    octaves = field.octave_scales
    drift = (
        wind.speed_mps
        * MORPH_SHARE
        * wind.morph
        * compass(frame, wind.toward_deg + MORPH_TURN_DEG)
    )
    out[0] = -drift * scale * octaves[1]
    rate = BOIL_MPS.get(key, DEFAULT_BOIL_MPS) if key else DEFAULT_BOIL_MPS
    rate *= wind.boil
    if rate > 0.0:
        for row, (turn_deg, gain) in enumerate(BOIL_PARTS, start=1):
            side = compass(frame, wind.toward_deg + turn_deg)
            moved = rate * gain * (frame.up + CHURN * side) * scale
            if row < 3:  # octaves 3 and 4, turned
                out[row] = -(moved * octaves[row + 1]) @ np.asarray(
                    OCTAVE_TURNS[row + 1]
                )
            else:  # the billows
                out[row] = -(moved * octaves[0] * detail_scale) @ np.asarray(
                    BILLOW_TURN
                )
    out.setflags(write=False)
    return out


def turned_since(baked: np.ndarray, now: np.ndarray) -> float:
    """:returns: the angle (radians) the noise turned from spin *baked* to
    *now*"""
    relative = np.asarray(now) @ np.asarray(baked).T
    cosine = (float(np.trace(relative)) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, cosine)))


def turn_chart_rows(rows: ArrayLike, baked: np.ndarray, now: np.ndarray) -> np.ndarray:
    """A bake's chart axes (the rows' xyz: up, east, north) turned with the
    clouds since it was baked at spin *baked*: a reader looking a point up
    in the turned chart reads where its clouds were when baked
    (``now.T @ baked @ axis``). The w's are kept.

    :param rows: (4, 4) the chart as baked
    """
    out = np.array(rows, dtype=np.float64)
    turn = np.asarray(now).T @ np.asarray(baked)
    out[:3, :3] = out[:3, :3] @ turn.T
    return out


def motion_at(
    wind: Winds,
    time_s: float,
    frame: TangentFrame,
    radius: float,
    swirls: tuple = (),
) -> CloudMotion:
    """The clouds' motion at *time_s*: a pure function of it.

    :param frame: the frame where the winds are read (:func:`wind_frame`)
    :param radius: the planet's sea-level radius, metres
    :param swirls: the cyclones' (:func:`weather_swirls`)
    """
    t = float(time_s)
    spin = _spin(frame, wind.toward_deg, wind.speed_mps, radius + LOW_WIND_HEIGHT, t)
    high = _spin(
        frame, wind.high_toward_deg, wind.high_speed_mps, radius + HIGH_WIND_HEIGHT, t
    )
    return CloudMotion(t, wind, frame, spin, high, tuple(swirls), swirl_phases(t))


def wind_frame(reference_deg: tuple[float, float]) -> TangentFrame:
    """:returns: the frame where the winds are read and blow as given: the
    planet's *reference_deg* (lat, lon; its origin, or the genera's focus)"""
    lat, lon = reference_deg
    return TangentFrame.at(float(lat), float(lon))


def genus_motion_rows(
    motion: CloudMotion,
    fields: list[tuple[DensityField, str | None]],
    slots: int,
    detail_scale: float,
) -> np.ndarray:
    """``uGenusMotion``'s rows (cloud_field.glsl): :data:`MOTION_ROWS` vec4s
    a genus slot, the fields' in order, the last slot (the deck's) the
    first field's.

    :param fields: each genus's field and key (:data:`BOIL_MPS`)
    :param slots: the slots (``MAX_GENERA + 1``)
    :returns: (slots * MOTION_ROWS, 4)
    """
    rows = np.zeros((slots * MOTION_ROWS, 4))
    for slot in range(slots):
        index = slot if slot < len(fields) else (0 if slot == slots - 1 else None)
        if index is None or index >= len(fields):
            continue
        field, key = fields[index]
        rows[slot * MOTION_ROWS : (slot + 1) * MOTION_ROWS, :3] = motion.offsets(
            field, key, detail_scale
        )
    return rows


#: A bake (the light volume, the cloud shadow maps) is made again once the
#: clouds turned past this since it (radians: the sun's own tolerance, since
#: the field turning under a fixed sun is the sun turning over the field)...
SPIN_TOLERANCE = math.radians(0.05)
#: ... or octave 2 drifted this far against the rest (metres: its features
#: are a kilometre or more), which the bake's turned chart does not follow.
DRIFT_TOLERANCE = 150.0


def stale(baked: CloudMotion | None, now: CloudMotion | None) -> bool:
    """Whether a bake made at motion *baked* no longer holds at *now*,
    turned with the clouds (:func:`turn_chart_rows`), or, with swirls, once
    their dominant phase changes (each half period). None: no motion."""
    if now is None or baked is None:
        return now is not None and baked is None and now.time_s != 0.0
    if turned_since(baked.spin, now.spin) > SPIN_TOLERANCE:
        return True
    if now.swirls != baked.swirls or (
        now.swirls and _swirl_epoch(now.time_s) != _swirl_epoch(baked.time_s)
    ):
        return True
    wind = now.wind
    drift = abs(now.time_s - baked.time_s) * wind.speed_mps * MORPH_SHARE * wind.morph
    return drift > DRIFT_TOLERANCE or wind != baked.wind


def _swirl_epoch(time_s: float) -> int:
    """Which half period *time_s* is in, counted between the dominant
    phase's switches (:func:`swirl_phases`)."""
    return math.floor(time_s / (0.5 * SWIRL_PERIOD_S) + 0.5)


def swirl_rows(motion: CloudMotion | None) -> dict:
    """cloud_swirl.glsl's inputs at *motion*, by name: ``uSwirl``
    (MAX_SWIRLS, 4: the eyes and their reaches' cosines, 2 past the swirls),
    ``uSwirlReach`` (1, 4: the reaches, 0 past them), ``uSwirlOmega``
    (MAX_SWIRLS * SWIRL_SAMPLES / 4, 4: the tables, four a row),
    ``uSwirlPhase`` (1, 4)."""
    swirl = np.zeros((MAX_SWIRLS, 4))
    swirl[:, 3] = 2.0
    reach = np.zeros((1, 4))
    low = np.zeros((MAX_SWIRLS * SWIRL_SAMPLES // 4, 4))
    phase = np.array([[0.0, 0.0, 0.0, 1.0]])
    if motion is not None:
        for k, s in enumerate(motion.swirls[:MAX_SWIRLS]):
            swirl[k] = (*s.eye, math.cos(s.reach))
            reach[0, k] = s.reach
            rows = slice(k * SWIRL_SAMPLES // 4, (k + 1) * SWIRL_SAMPLES // 4)
            low[rows] = np.reshape(s.omega, (-1, 4))
        phase[0] = motion.phases
    return {
        "uSwirl": swirl,
        "uSwirlReach": reach,
        "uSwirlOmega": low,
        "uSwirlPhase": phase,
    }


#: The highest a cloud reaches over the sea-level sphere for
#: :func:`swirls_in_view`, metres (the high layer's top and more).
SWIRL_VIEW_TOP = 20e3


def swirls_in_view(swirls: tuple, camera: ArrayLike, radius: float) -> tuple:
    """The swirls whose reach can be above *camera*'s horizon (planet frame,
    metres): within its horizon and a cloud top's (:data:`SWIRL_VIEW_TOP`)
    of its eye, plus its reach. The march compiles the swirls in only for
    those, and only while one is in its frame (``CLOUD_SWIRL``)."""
    if not swirls:
        return ()
    c = np.asarray(camera, dtype=np.float64)
    distance = float(np.linalg.norm(c))
    altitude = max(distance - radius, 0.0)
    horizon = math.acos(radius / (radius + altitude)) + math.acos(
        radius / (radius + SWIRL_VIEW_TOP)
    )
    up = c / distance
    return tuple(
        s
        for s in swirls
        if math.acos(max(-1.0, min(1.0, float(np.dot(up, s.eye))))) < horizon + s.reach
    )


#: swirl_hull's rings: shares of the reach (1.02: past the polygon's
#: inscribed edge) and their azimuths.
_HULL_RINGS = (0.0, 0.5, 1.02)
_HULL_AZIMUTHS = 24


def swirl_hull(swirls: tuple, radius: float) -> np.ndarray:
    """Points whose convex hull holds every swirl's volume (its reach, from
    sea level to :data:`SWIRL_VIEW_TOP`), planet frame, metres: rings about
    each eye at sea level and over the top (raised by the sphere's bulge
    between the rings' points). The march draws its swirls' variant only
    over their screen rectangle (``march.swirl_screen_rect``).

    :returns: (n, 3), empty without swirls
    """
    if not swirls:
        return np.zeros((0, 3))
    out = []
    for s in swirls:
        eye = np.asarray(s.eye, dtype=np.float64)
        angles = np.asarray(_HULL_RINGS) * s.reach
        # A ring's points' chords and the rings' steps dip below the sphere
        # by at most this (its sagitta at the widest step)
        step = max(s.reach * 0.5, 2.0 * math.pi / _HULL_AZIMUTHS * s.reach)
        top = radius + SWIRL_VIEW_TOP
        top += top * (1.0 - math.cos(0.5 * step))
        dirs = _swirl_rings(eye, angles, _HULL_AZIMUTHS).reshape(-1, 3)
        out.append(dirs * radius)
        out.append(dirs * top)
    return np.concatenate(out)
