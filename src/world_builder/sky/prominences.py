"""
The star's prominences: magnetic loops of glowing gas over its surface.

Each is a 3D volume made of fine threads: an **arch** (a tube along a
circular arc between two feet on the surface), an **arcade** (several arches
side by side), a **hedgerow** (a sheet of near-vertical threads under an arc).
Some arches **erupt**: half way through their life they lift, swell and twist
as they fade. They are procedural: ``alive_count`` slots, each holding one
prominence at a time, which rises, lives and fades over its lifetime and is
replaced by a new one elsewhere; their feet in the sunspot latitudes (5 to 35
degrees), in the star's own frame (they turn with it). Everything is a
function of the time: no state.

This module holds the look (:class:`ProminenceLook`, world file
``prominences``, beside ``is_star: true``), the lifecycle and geometry
(:func:`instances`), what the shader is given (:func:`pack`) and the NumPy
twins of
``sky/shaders/prominences.glsl`` (:func:`density`, :func:`along`).
"""

from __future__ import annotations

import enum
import functools
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from world_builder.utils import filled

__all__ = [
    "PROMINENCE_MAX",
    "PROMINENCE_VEC4S",
    "Instance",
    "ProminenceKind",
    "ProminenceLook",
    "instances",
    "pack",
]

#: The most prominences alive at once (the shader's arrays)
PROMINENCE_MAX = 12
#: The vec4s each takes in the shader's array (``uProm``)
PROMINENCE_VEC4S = 7
#: The share of its life over which one fades in, and out
FADE = 0.15
#: The share of its life over which an arch grows to its height
GROWTH = 0.3
#: Where in its life an eruption starts, and the share it is gone by
ERUPTION_START = 0.5
ERUPTION_GONE = 0.95
#: An eruption's twist (radians end to end): it nears it as it lifts
#: several times its height
ERUPTION_TWIST = 3.0
#: The noise volume's side (magma.MAGMA_VOLUME_SIZE) and a thread's width in
#: its texels (magma.MAGMA_FEATURE_TEXELS)
VOLUME_TEXELS = 128.0
THREAD_TEXELS = 4.0
#: How many times longer than wide a thread is
THREAD_ELONGATION = 12.0
#: How often the instances are made again (their shapes change over
#: minutes); in between only their threads' flow moves (each frame)
REFRESH_S = 0.25
#: The latitudes of the feet's middle, degrees (the sunspot bands)
LATITUDES = (5.0, 35.0)
#: How far the feet's line turns off east-west, and the arc's lean, degrees
FEET_TILT = 30.0
LEAN = 20.0


class ProminenceKind(enum.IntEnum):
    """A prominence's shape (the shader's code)."""

    ARCH = 0
    ARCADE = 1
    HEDGEROW = 2


@dataclass(frozen=True)
class ProminenceLook:
    """The star's prominences (world file ``prominences``, beside
    ``is_star: true``). Sizes in its radii.

    :ivar alive_count: how many are alive at once (0 to 12)
    :ivar gain_display: their brightness as shown (a radius of full density and
        glow 1 through, before the tonemap: over ~1 they burn yellow to white,
        under it deep red)
    :ivar colour: their glow, linear
    :ivar opacity_per_radius: their optical depth a radius of full density through (how
        much they hide what is behind)
    :ivar single_loop_share: the share of arches (single loops)
    :ivar arcade_share: the share of arcades (several loops side by side)
    :ivar hedgerow_share: the share of hedgerows (sheets of near-vertical threads)
    :ivar eruption_share: the share of arches that erupt (lift, swell, twist, fade)
    :ivar height_radii: their tops over the surface, (least, most)
    :ivar span_heights: their feet apart, in their heights, (least, most): from 2 a
        half circle, under it taller than wide
    :ivar tube_radius_ratio: a loop's tube radius against its height
    :ivar arcade_loops: an arcade's loops, (least, most)
    :ivar arcade_spacing_diameters: its loops apart, in tube diameters
    :ivar threads_per_tube: threads across a tube
    :ivar thread_contrast: how much the threads stand out (0: a smooth tube)
    :ivar foot_brightening: how much brighter at the feet than at the top
    :ivar flow_speed_radii_per_s: the gas streaming down the threads (radii a second)
    :ivar lifetime_s: one's life, seconds, (least, most)
    :ivar eruption_speed_radii_per_s: an eruption's lift, radii a second
    :ivar seed: their seed
    """

    alive_count: int = 6
    gain_display: float = 60.0
    colour: tuple[float, float, float] = (1.0, 0.15, 0.04)
    opacity_per_radius: float = 30.0
    single_loop_share: float = 0.45
    arcade_share: float = 0.35
    hedgerow_share: float = 0.2
    eruption_share: float = 0.3
    height_radii: tuple[float, float] = (0.04, 0.15)
    span_heights: tuple[float, float] = (1.6, 3.0)
    tube_radius_ratio: float = 0.2
    arcade_loops: tuple[int, int] = (3, 6)
    arcade_spacing_diameters: float = 1.6
    threads_per_tube: float = 6.0
    thread_contrast: float = 1.0
    foot_brightening: float = 1.5
    flow_speed_radii_per_s: float = 3e-4
    lifetime_s: tuple[float, float] = (1800.0, 7200.0)
    eruption_speed_radii_per_s: float = 3e-4
    seed: int = 7

    def __post_init__(self) -> None:
        if not 0 <= self.alive_count <= PROMINENCE_MAX:
            raise ValueError(
                f"alive_count: {self.alive_count} is not in [0, {PROMINENCE_MAX}]"
            )
        for name in (
            "gain_display",
            "opacity_per_radius",
            "single_loop_share",
            "arcade_share",
            "hedgerow_share",
            "thread_contrast",
            "foot_brightening",
            "flow_speed_radii_per_s",
            "eruption_speed_radii_per_s",
        ):
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name}: must not be negative")
        if any(not c >= 0.0 for c in self.colour):
            raise ValueError("colour: must not be negative")
        if not self.single_loop_share + self.arcade_share + self.hedgerow_share > 0.0:
            raise ValueError(
                "single_loop_share, arcade_share, hedgerow_share: cannot all be 0"
            )
        if not 0.0 <= self.eruption_share <= 1.0:
            raise ValueError(
                f"eruption_share: {self.eruption_share} is not a share in [0, 1]"
            )
        for name in ("height_radii", "span_heights", "lifetime_s"):
            lo, hi = getattr(self, name)
            if not 0.0 < lo <= hi:
                raise ValueError(f"{name}: needs 0 < least <= most, not {lo}, {hi}")
        lo, hi = self.arcade_loops
        if not 1 <= lo <= hi:
            raise ValueError(f"arcade_loops: needs 1 <= least <= most, not {lo}, {hi}")
        for name in (
            "tube_radius_ratio",
            "arcade_spacing_diameters",
            "threads_per_tube",
        ):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name}: must be positive")
        seed = self.seed
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
            raise ValueError(f"seed: {seed!r} is not an integer in [0, 2^31)")


# ── the lifecycle and the geometry ───────────────────────────────────────────


@dataclass(frozen=True)
class Instance:
    """One prominence at one instant, in the star's frame (radii).

    Its arc: the points ``centre + radius (sin(phi) axis + cos(phi) up)``,
    phi from -foot_angle to foot_angle (the feet), ``up = normal x axis``.
    """

    slot: int
    generation: int
    kind: ProminenceKind
    erupting: bool
    phase: float
    start_s: float
    lifetime_s: float
    envelope: float
    middle: np.ndarray
    height: float
    lean: float
    centre: np.ndarray
    radius: float
    axis: np.ndarray
    up: np.ndarray
    normal: np.ndarray
    foot_angle: float
    tube: float
    loops: int
    spacing: float
    twist: float
    noise: np.ndarray
    flow: float
    flow_rate: float
    sagitta: float
    bound_centre: np.ndarray
    bound_radius: float

    def pack(self) -> np.ndarray:
        """:returns: (PROMINENCE_VEC4S, 4) what the shader reads of it"""
        return np.array(
            [
                [*self.centre, self.radius],
                [*self.axis, self.foot_angle],
                [*self.normal, self.tube],
                [float(self.kind), float(self.loops), self.spacing, self.envelope],
                [*self.bound_centre, self.bound_radius],
                [*self.noise, self.twist],
                [self.flow, self.sagitta, 0.0, 0.0],
            ]
        )


def _smoothstep(e0: float, e1: float, x: ArrayLike) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: *v* turned by *angle* about the unit *axis*."""
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * float(axis @ v) * (1.0 - c)


@functools.lru_cache(maxsize=4096)
def _slot(look: ProminenceLook, slot: int) -> tuple[float, float]:
    """A slot's lifetime and its clock's offset, seconds."""
    rng = np.random.default_rng([look.seed, slot])
    life = float(rng.uniform(*look.lifetime_s))
    return life, float(rng.uniform(0.0, life))


@functools.lru_cache(maxsize=4096)
def _generation(look: ProminenceLook, slot: int, generation: int) -> dict:
    """What a slot's prominence of one generation is drawn as."""
    rng = np.random.default_rng([look.seed, slot, generation & 0xFFFFFFFF, 1])
    shares = np.array([look.single_loop_share, look.arcade_share, look.hedgerow_share])
    kind = ProminenceKind(int(rng.choice(3, p=shares / shares.sum())))
    erupting = bool(kind is ProminenceKind.ARCH and rng.uniform() < look.eruption_share)
    latitude = math.radians(rng.uniform(*LATITUDES)) * (
        1 if rng.uniform() < 0.5 else -1
    )
    longitude = rng.uniform(0.0, 2.0 * math.pi)
    height = float(rng.uniform(*look.height_radii))
    span = float(rng.uniform(*look.span_heights)) * height
    if kind is ProminenceKind.HEDGEROW:
        span *= 1.5
    loops = 1
    if kind is ProminenceKind.ARCADE:
        loops = int(rng.integers(look.arcade_loops[0], look.arcade_loops[1] + 1))
    return {
        "kind": kind,
        "erupting": erupting,
        "latitude": latitude,
        "longitude": longitude,
        "tilt": math.radians(rng.uniform(-FEET_TILT, FEET_TILT)),
        "lean": math.radians(rng.uniform(-LEAN, LEAN)),
        "span": span,
        "height": height,
        "loops": loops,
        "noise": rng.uniform(0.0, VOLUME_TEXELS, 3),
    }


def _instance(look: ProminenceLook, slot: int, time: float) -> Instance:
    life, offset = _slot(look, slot)
    generation = math.floor((time + offset) / life)
    start = generation * life - offset
    phase = (time - start) / life
    g = _generation(look, slot, generation)
    envelope = float(
        _smoothstep(0.0, FADE, phase) * (1.0 - _smoothstep(1.0 - FADE, 1.0, phase))
    )
    grow = float(_smoothstep(0.0, GROWTH, phase))
    height = g["height"] * (0.25 + 0.75 * grow)
    tube = look.tube_radius_ratio * g["height"]
    twist = 0.0
    if g["erupting"] and phase > ERUPTION_START:
        lift = look.eruption_speed_radii_per_s * (phase - ERUPTION_START) * life
        height += lift
        tube *= 1.0 + lift / g["height"]
        twist = ERUPTION_TWIST * (1.0 - math.exp(-lift / (3.0 * g["height"])))
        envelope *= 1.0 - float(_smoothstep(ERUPTION_START, ERUPTION_GONE, phase))
    # The feet: about their middle on the sphere, along a line turned off
    # east-west, half the span each way (exactly on the surface).
    lat, lon = g["latitude"], g["longitude"]
    middle = np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    )
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.cross(middle, east)
    line = math.cos(g["tilt"]) * east + math.sin(g["tilt"]) * north
    turn = np.cross(middle, line)  # the feet turn about it
    half = 0.5 * g["span"]
    foot_a = _rotate(middle, turn, -half)
    foot_b = _rotate(middle, turn, half)
    axis = (foot_b - foot_a) / np.linalg.norm(foot_b - foot_a)
    chord_half = 0.5 * float(np.linalg.norm(foot_b - foot_a))
    chord_middle = 0.5 * (foot_a + foot_b)
    # The arc's plane: the chord and the middle's up, leaned about the chord.
    up = _rotate(middle - float(middle @ axis) * axis, axis, g["lean"])
    up /= np.linalg.norm(up)
    normal = np.cross(axis, up)
    sagitta = 1.0 + height - float(np.linalg.norm(chord_middle))
    radius = (chord_half**2 + sagitta**2) / (2.0 * sagitta)
    centre = chord_middle + (sagitta - radius) * up
    foot_angle = math.atan2(chord_half, radius - sagitta)
    spacing = look.arcade_spacing_diameters * 2.0 * tube
    half_width = chord_half if sagitta <= radius else radius
    bound_radius = (
        math.hypot(half_width, 0.5 * sagitta)
        + 1.5 * tube
        + 0.5 * (g["loops"] - 1) * spacing
    )
    # The threads' flow, in the noise volume's texels along them (wrapped:
    # exact in float32), down from the top toward the feet.
    across = look.threads_per_tube * THREAD_TEXELS / (2.0 * tube)  # texels a radius
    flow_rate = (
        look.flow_speed_radii_per_s * across / THREAD_ELONGATION
    )  # texels a second
    flow = math.fmod(flow_rate * (time - start), VOLUME_TEXELS)
    return Instance(
        slot=slot,
        generation=generation,
        kind=g["kind"],
        erupting=g["erupting"],
        phase=phase,
        start_s=start,
        lifetime_s=life,
        envelope=envelope,
        middle=middle,
        height=height,
        lean=g["lean"],
        centre=centre,
        radius=radius,
        axis=axis,
        up=up,
        normal=normal,
        foot_angle=foot_angle,
        tube=tube,
        loops=g["loops"],
        spacing=spacing,
        twist=twist,
        noise=g["noise"],
        flow=flow,
        flow_rate=flow_rate,
        sagitta=sagitta,
        bound_centre=chord_middle + 0.5 * sagitta * up,
        bound_radius=bound_radius,
    )


def instances(look: ProminenceLook, time: float) -> list[Instance]:
    """:returns: the prominences alive at *time* (seconds), one a slot, in
    the star's frame"""
    return [_instance(look, slot, float(time)) for slot in range(look.alive_count)]


def pack(insts: list[Instance]) -> np.ndarray:
    """:returns: (PROMINENCE_MAX * PROMINENCE_VEC4S, 4) the shader's
    ``uProm`` array: each instance's vec4s, zeros past them"""
    out = np.zeros((PROMINENCE_MAX * PROMINENCE_VEC4S, 4))
    for i, inst in enumerate(insts):
        out[i * PROMINENCE_VEC4S : (i + 1) * PROMINENCE_VEC4S] = inst.pack()
    return out


# ── the threads, the density and the march: prominences.glsl's twins ─────────

#: The GLSL's PROM_THREAD_LO, PROM_THREAD_HI: the noise's height step a
#: thread is
THREAD_LO = 0.50
THREAD_HI = 0.60
#: The GLSL's PROM_MAX_STEPS: a ray takes at most this many times the steps
#: through one (on a grid of distances from the camera)
MAX_STEPS = 8


@functools.cache
def thread_mean() -> float:
    """The threads' mean over the noise volume (``uPromLook.w``)."""
    from world_builder.magma import magma_volume

    h = magma_volume()[..., 3] / 255.0
    return float(_smoothstep(THREAD_LO, THREAD_HI, h).mean())


def shader_look(look: ProminenceLook) -> tuple[float, float, float, float]:
    """``uPromLook``: threads, thread contrast, foot glow, the threads' mean."""
    return (
        float(look.threads_per_tube),
        float(look.thread_contrast),
        float(look.foot_brightening),
        thread_mean(),
    )


def _threads(tex: np.ndarray, kept: ArrayLike, look: ProminenceLook) -> np.ndarray:
    from world_builder.magma import magma_volume, sample_volume

    h = sample_volume(magma_volume(), tex)[..., 3]
    thread = _smoothstep(THREAD_LO, THREAD_HI, h)
    mean = thread_mean()
    t = (mean + (thread - mean) * kept) / mean
    return 1.0 + (t - 1.0) * look.thread_contrast


def density(
    q: ArrayLike, inst: np.ndarray, footprint: ArrayLike, look: ProminenceLook
) -> tuple[np.ndarray, np.ndarray]:
    """``prominenceDensity``: an instance's density at points *q* ((..., 3),
    the star's frame, radii) and its glow there, a pixel *footprint* wide.

    :param inst: (7, 4) the instance's :meth:`Instance.pack`
    :returns: (density, glow), (...) each
    """
    q = np.asarray(q, dtype=np.float64)
    a, b, c, k, _, nz, f = np.asarray(inst, dtype=np.float64)
    axis, normal = b[:3], c[:3]
    up = np.cross(normal, axis)
    foot_angle, w = b[3], c[3]
    footprint = np.asarray(footprint, dtype=np.float64)
    wide = np.maximum(w, 1.5 * footprint)
    thin = w / wide
    rel = q - a[:3]
    d = rel @ normal
    x = rel @ axis
    y = rel @ up
    phi = np.arctan2(x, y)
    across = look.threads_per_tube * THREAD_TEXELS / (2.0 * w)
    along = across / THREAD_ELONGATION
    kept = _smoothstep(
        1.5, 4.0, 2.0 * w / look.threads_per_tube / np.maximum(footprint, 1e-9)
    )
    kind = int(k[0] + 0.5)
    zero = np.zeros(q.shape[:-1])
    if kind == ProminenceKind.HEDGEROW:
        rho = np.hypot(x, y) - a[3]
        height = np.linalg.norm(q, axis=-1) - 1.0
        inside = (rho < 0.0) & (np.abs(phi) < foot_angle) & (height > 0.0)
        shape = 1.0 - _smoothstep(0.0, 1.0, (np.abs(d) - 0.5 * wide) / (0.5 * wide))
        shape = shape * _smoothstep(0.0, 1.0, -rho / (0.2 * f[1]))
        tex = nz[:3] + np.stack(
            [x * across, d * across, height * along + f[0]], axis=-1
        )
        dens = np.where(inside, shape * thin * _threads(tex, kept, look) * k[3], 0.0)
        glow = 1.0 + look.foot_brightening * (1.0 - np.clip(height / f[1], 0.0, 1.0))
        return dens, np.where(inside & (shape > 0.0), glow, 0.0) + zero
    if k[1] > 1.5:
        half = 0.5 * (k[1] - 1.0)
        j = np.clip(np.floor(d / k[2] + half + 0.5), 0.0, k[1] - 1.0) - half
        d = d - j * k[2]
    u = (phi + foot_angle) / (2.0 * foot_angle)
    on = (u > 0.0) & (u < 1.0)
    rho = np.hypot(x, y) - a[3]
    tube = np.hypot(rho, d)
    shape = 1.0 - _smoothstep(0.0, 1.0, (tube - 0.5 * wide) / (0.5 * wide))
    s = np.minimum(u, 1.0 - u)
    twist = nz[3] * (u - 0.5)
    cos, sin = np.cos(twist), np.sin(twist)
    section = np.stack([cos * rho - sin * d, sin * rho + cos * d], axis=-1)
    from_foot = 2.0 * s * foot_angle * a[3]
    tex = nz[:3] + np.concatenate(
        [section * across, (from_foot * along + f[0])[..., None]], -1
    )
    dens = np.where(
        on & (shape > 0.0), shape * thin * _threads(tex, kept, look) * k[3], 0.0
    )
    glow = np.where(
        on & (shape > 0.0), 1.0 + look.foot_brightening * (1.0 - 2.0 * s), 0.0
    )
    return dens, glow


def along(
    o: ArrayLike,
    d: ArrayLike,
    t_end: float,
    pixel_angle: float,
    packed: np.ndarray,
    count: int,
    look: ProminenceLook,
    steps: int,
) -> tuple[float, float]:
    """``prominencesAlong`` for one ray: (light, transmittance)."""
    o = np.asarray(o, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    light, transmittance = 0.0, 1.0
    if steps <= 0:
        return 0.0, 1.0
    for i in range(count):
        inst = packed[i * PROMINENCE_VEC4S : (i + 1) * PROMINENCE_VEC4S]
        if inst[3, 3] <= 0.0:
            continue
        bound = inst[4]
        oc = o - bound[:3]
        half_b = float(oc @ d)
        disc = half_b * half_b - (float(oc @ oc) - bound[3] ** 2)
        if disc <= 0.0:
            continue
        root = math.sqrt(disc)
        t0, t1 = max(-half_b - root, 0.0), min(-half_b + root, t_end)
        if t1 <= t0:
            continue
        wide = max(inst[2, 3], 1.5 * max(t0 * pixel_angle, 1e-7))
        dt = 6.0 * wide / steps
        most = MAX_STEPS * steps
        dt *= 2.0 ** max(math.ceil(math.log2((t1 - t0) / (dt * most))), 0)
        k0 = math.floor(t0 / dt)
        n = math.ceil(t1 / dt) - k0
        t = (k0 + np.arange(n) + 0.5) * dt
        t = t[(t >= t0) & (t <= t1)]
        if t.size == 0:
            continue
        footprint = np.maximum(t * pixel_angle, 1e-7)
        dens, glow = density(o + d * t[:, None], inst, footprint, look)
        for x, g in zip(dens, glow, strict=True):
            light += transmittance * x * g * dt
            transmittance *= math.exp(-x * look.opacity_per_radius * dt)
    return light, transmittance


class ProminenceInputs:
    """A node's prominence inputs (``uProm``, ``uPromCount``, ``uPromLook``,
    ``uPromOpacity``, ``uPromVolume``), written in place (:meth:`set`; per
    frame, :meth:`update`): the shader sees them at its next draw."""

    def __init__(self, node) -> None:
        from panda3d.core import PTA_LVecBase4f

        from world_builder.magma import make_volume_texture

        self._array = filled(PTA_LVecBase4f, PROMINENCE_MAX * PROMINENCE_VEC4S)
        node.set_shader_input("uProm", self._array)
        node.set_shader_input("uPromVolume", make_volume_texture())
        self._node = node
        self._look: ProminenceLook | None = None
        self._made = -math.inf
        self._insts: list[Instance] = []
        self.set(None, [])

    def update(self, look: ProminenceLook | None, time: float) -> None:
        """The prominences of *look* at *time*: made again every
        ``REFRESH_S`` (or when the look changes), their flow moved in
        between."""
        if look is None:
            if self._look is not None:
                self.set(None, [])
            return
        if look is not self._look or abs(time - self._made) >= REFRESH_S:
            self.set(look, instances(look, time))
            self._made = time
            return
        from panda3d.core import LVecBase4f

        for i, inst in enumerate(self._insts):
            row = i * PROMINENCE_VEC4S + 6
            flow = math.fmod(inst.flow_rate * (time - inst.start_s), VOLUME_TEXELS)
            self._array[row] = LVecBase4f(flow, inst.sagitta, 0.0, 0.0)

    def set(self, look: ProminenceLook | None, insts: list[Instance]) -> None:
        """Draw *insts* with *look*'s threads and opacity (None: none)."""
        from panda3d.core import LVecBase4f

        self._look = look
        self._insts = list(insts) if look is not None else []
        packed = pack(self._insts)
        for i, row in enumerate(packed):
            self._array[i] = LVecBase4f(*row)
        look_inputs = shader_look(look) if look is not None else (1.0, 0.0, 0.0, 1.0)
        self._node.set_shader_inputs(
            uPromCount=len(insts) if look is not None else 0,
            uPromLook=LVecBase4f(*look_inputs),
            uPromOpacity=float(look.opacity_per_radius) if look is not None else 0.0,
        )
