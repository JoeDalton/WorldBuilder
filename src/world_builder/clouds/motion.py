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
- **the boiling**: octaves 3 and 4 and the march's billows rise (and churn
  sideways, each its own way) at a rate by genus: cumulus boil, stratus are
  calm.

Each is an offset in the octave's own noise coordinates, wrapped modulo the
noise's tile, so the precision holds for hours. No extra texture fetch: the
shader adds them to the constant octave offsets (``uGenusMotion``) and turns
the point (``uCloudSpin``).

The boil's "up" is the vertical at the wind's reference point (a fixed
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

from world_builder.clouds.noise import NOISE_SIZE, OCTAVE_TURNS, DensityField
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
    own (:func:`weather_winds`), this says how much they morph and boil and
    where the winds are read.

    :ivar boil: a factor on every genus's boiling rate (:data:`BOIL_MPS`;
        0: none)
    :ivar morph: a factor on octave 2's drift (:data:`MORPH_SHARE`; 0: none)
    :ivar at_deg: (lat, lon) where the weather's winds are read (they blow
        so over the whole planet); None = the planet's reference point (the
        genera's focus with genera)
    """

    boil: float = 1.0
    morph: float = 1.0
    at_deg: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("boil", "morph"):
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
    :ivar boil: :attr:`CloudWind.boil`
    :ivar morph: :attr:`CloudWind.morph`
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
    return Winds(speed, toward, high_speed, high_toward, wind.boil, wind.morph)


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
    :ivar frame: the wind's reference point's local frame (planet frame)
    :ivar spin: the low clouds' noise turn (3 x 3; noise read at ``spin @ p``)
    :ivar high_spin: the high layer's
    """

    time_s: float
    wind: Winds
    frame: TangentFrame
    spin: np.ndarray
    high_spin: np.ndarray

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
        return replace(
            field,
            spin=tuple(float(v) for v in self.spin.ravel()),
            octave_shifts=tuple(tuple(float(v) for v in row) for row in offsets[:3]),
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
    wind: Winds, time_s: float, frame: TangentFrame, radius: float
) -> CloudMotion:
    """The clouds' motion at *time_s*: a pure function of it.

    :param frame: the wind's reference point's frame (:func:`wind_frame`)
    :param radius: the planet's sea-level radius, metres
    """
    t = float(time_s)
    spin = _spin(frame, wind.toward_deg, wind.speed_mps, radius + LOW_WIND_HEIGHT, t)
    high = _spin(
        frame, wind.high_toward_deg, wind.high_speed_mps, radius + HIGH_WIND_HEIGHT, t
    )
    return CloudMotion(t, wind, frame, spin, high)


def wind_frame(wind: CloudWind, reference_deg: tuple[float, float]) -> TangentFrame:
    """:returns: the frame where *wind* blows as given: its own point, or the
    planet's *reference_deg* (lat, lon)"""
    lat, lon = wind.at_deg if wind.at_deg is not None else reference_deg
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
    turned with the clouds (:func:`turn_chart_rows`). None: no motion."""
    if now is None or baked is None:
        return now is not None and baked is None and now.time_s != 0.0
    if turned_since(baked.spin, now.spin) > SPIN_TOLERANCE:
        return True
    wind = now.wind
    drift = abs(now.time_s - baked.time_s) * wind.speed_mps * MORPH_SHARE * wind.morph
    return drift > DRIFT_TOLERANCE or wind != baked.wind
