"""
What an asteroid field is: its extent, how dense, the rocks' sizes, spins,
shapes and materials, and where it must leave room. Frozen, picklable
dataclasses; :mod:`world_builder.asteroids.scatter` turns one into rocks.

Lengths are metres, angles radians, rates radians per second. Everything is
in the **field frame**: the field's own centre and axes (an
:class:`~world_builder.asteroids.field.AsteroidField` places that frame in the
world).

A rock's ``radius`` is its bounding radius: no part of it reaches farther from
its centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from world_builder.asteroids.distributions import Distribution, interpolate

# ── extent ────────────────────────────────────────────────────────────────


def _smoothstep01(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Box:
    """A box centred on the field's origin.

    :ivar half_size_m: half its extent along x, y and z
    :ivar edge_m: depth over which the density fades to nothing inside the
        faces (0 = a sharp edge)
    """

    half_size_m: tuple[float, float, float]
    edge_m: float = 0.0

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """:returns: the (min, max) corners of where rock centres can be"""
        half = np.asarray(self.half_size_m, dtype=np.float64)
        return -half, half

    def profile(self, p: np.ndarray) -> np.ndarray:
        """:returns: the density profile at field-frame points (n, 3), 0-1
        (scatter.c's arithmetic)"""
        hx, hy, hz = self.half_size_m
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        if self.edge_m > 0.0:
            e = self.edge_m
            sx = _smoothstep01((hx - np.abs(x)) / e)
            sy = _smoothstep01((hy - np.abs(y)) / e)
            sz = _smoothstep01((hz - np.abs(z)) / e)
            return sx * sy * sz
        inside = (np.abs(x) <= hx) & (np.abs(y) <= hy) & (np.abs(z) <= hz)
        return inside.astype(np.float64)

    def volume(self) -> float:
        """:returns: the integral of the profile, cubic metres"""
        return float(np.prod([2.0 * h - self.edge_m for h in self.half_size_m]))


@dataclass(frozen=True)
class Sphere:
    """A ball centred on the field's origin.

    :ivar radius_m: its radius
    :ivar edge_m: depth over which the density fades inside the surface
    """

    radius_m: float
    edge_m: float = 0.0

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return np.full(3, -self.radius_m), np.full(3, self.radius_m)

    def profile(self, p: np.ndarray) -> np.ndarray:
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        d = np.sqrt(x * x + y * y + z * z)
        if self.edge_m > 0.0:
            return _smoothstep01((self.radius_m - d) / self.edge_m)
        return (d <= self.radius_m).astype(np.float64)

    def volume(self) -> float:
        r = np.linspace(0.0, self.radius_m, 4097)
        t = np.clip((self.radius_m - r) / max(self.edge_m, 1e-300), 0.0, 1.0)
        profile = t * t * (3.0 - 2.0 * t) if self.edge_m > 0.0 else np.ones_like(r)
        return float(np.trapezoid(4.0 * math.pi * r * r * profile, r))


@dataclass(frozen=True)
class Annulus:
    """A ring around the field's z axis: planet rings.

    :ivar radius_m: its inner and outer radii, from the axis, [inner, outer]
    :ivar thickness_m: its full thickness, along z, centred on z = 0
    :ivar edge_m: depth over which the density fades inside its faces (z)
    :ivar radial_edge_m: depth over which it fades inside its rims
    :ivar radial_profile: the density across the ring (ringlets and gaps): values
        in [0, 1] evenly spaced from the inner rim to the outer, linearly
        interpolated; empty = even
    """

    radius_m: tuple[float, float]
    thickness_m: float
    edge_m: float = 0.0
    radial_edge_m: float = 0.0
    radial_profile: tuple[float, ...] = ()

    def __post_init__(self):
        if not 0.0 <= self.inner_m < self.outer_m:
            raise ValueError("radius_m: an annulus needs 0 <= inner < outer")
        if len(self.radial_profile) == 1:
            raise ValueError("a radial profile needs at least two values")

    @property
    def inner_m(self) -> float:
        """Its inner radius (``radius_m``'s first)."""
        return float(self.radius_m[0])

    @property
    def outer_m(self) -> float:
        """Its outer radius (``radius_m``'s second)."""
        return float(self.radius_m[1])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        h = 0.5 * self.thickness_m
        return (
            np.array([-self.outer_m, -self.outer_m, -h]),
            np.array([self.outer_m, self.outer_m, h]),
        )

    def profile(self, p: np.ndarray) -> np.ndarray:
        x, y = p[:, 0], p[:, 1]
        return self.vertical(p[:, 2]) * self.radial(np.sqrt(x * x + y * y))

    def radial(self, rho: ArrayLike) -> np.ndarray:
        """:returns: the density across the ring at distances *rho* from the
        axis (rims and profile; scatter.c's arithmetic)"""
        rho = np.asarray(rho, dtype=np.float64)
        if self.radial_edge_m > 0.0:
            e = self.radial_edge_m
            r = _smoothstep01((rho - self.inner_m) / e) * _smoothstep01(
                (self.outer_m - rho) / e
            )
        else:
            r = ((rho >= self.inner_m) & (rho <= self.outer_m)).astype(np.float64)
        if self.radial_profile:
            u = np.clip((rho - self.inner_m) / (self.outer_m - self.inner_m), 0.0, 1.0)
            r = r * interpolate(np.asarray(self.radial_profile, dtype=np.float64), u)
        return r

    def vertical(self, z: ArrayLike) -> np.ndarray:
        """:returns: the density across the ring's thickness at heights *z*"""
        z = np.asarray(z, dtype=np.float64)
        h = 0.5 * self.thickness_m
        if self.edge_m > 0.0:
            return _smoothstep01((h - np.abs(z)) / self.edge_m)
        return (np.abs(z) <= h).astype(np.float64)

    def volume(self) -> float:
        rho = np.linspace(self.inner_m, self.outer_m, 8193)
        area = float(np.trapezoid(2.0 * math.pi * rho * self.radial(rho), rho))
        return area * (self.thickness_m - self.edge_m)


FieldShape = Box | Sphere | Annulus


# ── density ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Clumping:
    """Rocks gather where a 3D noise is high: the field is patchy, with
    clusters and empty stretches.

    :ivar scale_m: the noise's largest wavelength: the clusters' spacing
    :ivar coverage: the share of space populated (0-1); the noise threshold
        is set from it
    :ivar cluster_edge_softness: how gradually the density falls off a cluster's edge,
        in noise units (0.02 sharp, 0.3 very soft)
    :ivar octaves: the noise's octaves (more: more ragged clusters)
    """

    scale_m: float
    coverage: float = 0.5
    cluster_edge_softness: float = 0.1
    octaves: int = 4


@dataclass(frozen=True)
class Density:
    """:ivar count_per_km3: rocks per cubic kilometre where the field is
        densest (at full profile and full clumping), before rocks too close
        to a bigger one are removed
    :ivar clumping: patchiness; None = uniform
    :ivar dust_per_km: optical depth per kilometre, at full profile, of the dust
        and gravel under the smallest rock: never drawn nor solid, only part
        of the haze (:mod:`world_builder.asteroids.haze`). What makes a thin
        ring bright from afar without crowding it with rocks"""

    count_per_km3: float
    clumping: Clumping | None = None
    dust_per_km: float = 0.0


# ── spin ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Isotropic:
    """Spin axes in every direction alike."""


@dataclass(frozen=True)
class AroundAxis:
    """Spin axes gathered around one direction (von Mises-Fisher): a ring's
    rocks turning with its orbit.

    :ivar axis: the direction, field frame
    :ivar axis_concentration: concentration: 0 isotropic, 10 within ~25 degrees, 100
        within ~8
    """

    axis: tuple[float, float, float]
    axis_concentration: float


@dataclass(frozen=True)
class Tumble:
    """Some rocks tumble: free symmetric-top motion, their long axis
    (body z) sweeping a cone around the fixed axis while they turn about it.

    :ivar tumbling_share: the share of rocks that tumble
    :ivar cone_angle_rad: the cone's half-angle
    :ivar precession_ratio: the body's own turn rate over the cone's, divided by
        cos(cone angle): I1 / I3 - 1 for moments of inertia I1 = I2 and I3
        (positive for an elongated body)
    """

    tumbling_share: float
    cone_angle_rad: Distribution
    precession_ratio: Distribution


@dataclass(frozen=True)
class SpinSpec:
    """How the rocks turn: each about its own fixed axis, at a constant rate.

    :ivar rate_rad_per_s: the turn rate of the smallest rocks (radius = the sizes' lo)
    :ivar axis: the axes' directions
    :ivar spin_size_exponent: rate ~ (radius / smallest)^-size_exponent: big rocks
        turn slower
    :ivar tumble: some rocks tumble instead; None = none
    """

    rate_rad_per_s: Distribution
    axis: Isotropic | AroundAxis = Isotropic()
    spin_size_exponent: float = 1.5
    tumble: Tumble | None = None


# ── shapes, materials, keep-outs ──────────────────────────────────────────


@dataclass(frozen=True)
class ShapeSpec:
    """The rocks' shapes (:mod:`world_builder.asteroids.shape`). Every rock
    is one of a few prototypes, turned and scaled; lengths here are in units
    of a rock's radius, angles in radians.

    Prototypes come in families (:meth:`family`): **round** (a lumpy
    ellipsoid with big bulges), and three crooked ones: **binary** (two
    lobes joined by a waist, as Toutatis), **bent** (elongated, bent and
    warped, as 54509 YORP) and **fragment** (a few planes clipping it: an
    angular shard). Small rocks are mostly crooked, big ones mostly round
    (:meth:`round_chance`), as real bodies round under their own gravity.

    :ivar prototype_count: distinct shapes
    :ivar elongation: each round or fragment prototype's shortest axis over
        its longest (body z); the third axis lies between them
    :ivar lump_amplitude: the lumpy noise's amplitude, a share of the radius
    :ivar lump_scale_radii: its largest wavelength
    :ivar ridge_amplitude: ridged noise's amplitude: crests and grooves
    :ivar craters: craters per prototype, on average
    :ivar crater_size_rad: their angular radius
    :ivar crater_depth: a crater's depth over its diameter (0.2 for a fresh
        bowl)
    :ivar round_prototype_share: the share of the prototypes that are round
    :ivar crooked_kind_shares: how the others split: binary, bent, fragment
    :ivar round_chance_by_size: the chance a rock is round, at the smallest size and
        at the largest (log-linear in radius between)
    :ivar bulge_amplitude: a round prototype's big bulges and dents, a share of its
        radius (2 octaves, wavelength 2 radii)
    :ivar crooked_elongation: a bent prototype's shortest axis over its
        longest
    :ivar lobe_ratio: a binary's small lobe over its big one
    :ivar lobe_overlap: how far the lobes overlap at the waist, a share of
        the small lobe's length
    :ivar bend_amount: how far a bent prototype's ends curve aside
    :ivar direction_twist: its directions' large-scale twist
    :ivar fragment_facet_count: a fragment's clipping planes (rounded down)
    :ivar facet_depth: how deep each cuts: its distance from the centre over
        the ellipsoid's radius there
    """

    prototype_count: int = 32
    elongation: Distribution = Distribution.uniform(0.5, 0.9)
    lump_amplitude: float = 0.16
    lump_scale_radii: float = 1.2
    ridge_amplitude: float = 0.02
    craters: float = 10.0
    crater_size_rad: Distribution = Distribution.power_law(2.5, 0.06, 0.5)
    crater_depth: float = 0.2
    round_prototype_share: float = 0.4
    crooked_kind_shares: tuple[float, float, float] = (0.4, 0.35, 0.25)
    round_chance_by_size: tuple[float, float] = (0.15, 0.85)
    bulge_amplitude: float = 0.18
    crooked_elongation: Distribution = Distribution.uniform(0.35, 0.6)
    lobe_ratio: Distribution = Distribution.uniform(0.45, 0.8)
    lobe_overlap: Distribution = Distribution.uniform(0.2, 0.35)
    bend_amount: Distribution = Distribution.uniform(0.3, 0.7)
    direction_twist: float = 0.25
    fragment_facet_count: Distribution = Distribution.uniform(4.0, 7.99)
    facet_depth: Distribution = Distribution.uniform(0.45, 0.75)

    #: The families, in the order of the prototypes' indices
    FAMILIES: ClassVar[tuple[str, ...]] = ("round", "binary", "bent", "fragment")

    def __post_init__(self):
        if not 0.0 <= self.round_prototype_share <= 1.0:
            raise ValueError("round_prototype_share must be a share (0-1)")
        if len(self.crooked_kind_shares) != 3 or min(self.crooked_kind_shares) < 0.0:
            raise ValueError(
                "crooked_kind_shares: three shares, binary, bent, fragment"
            )
        if sum(self.crooked_kind_shares) <= 0.0:
            raise ValueError("crooked_kind_shares must not all be 0")
        if not all(0.0 <= p <= 1.0 for p in self.round_chance_by_size):
            raise ValueError("round_chance_by_size: two chances (0-1)")

    @property
    def round_count(self) -> int:
        """The round prototypes (the first ones)."""
        return min(
            self.prototype_count,
            max(0, int(round(self.prototype_count * self.round_prototype_share))),
        )

    def family(self, index: int) -> str:
        """:returns: prototype *index*'s family: the first
        :attr:`round_count` are round, the others binary, bent and fragment
        in contiguous runs, in the proportions of :attr:`crooked_kind_shares`"""
        if index < self.round_count:
            return "round"
        crooked = self.prototype_count - self.round_count
        x = (index - self.round_count + 0.5) / crooked
        shares = np.asarray(self.crooked_kind_shares, dtype=np.float64)
        bounds = np.cumsum(shares / shares.sum())
        return self.FAMILIES[1 + min(int(np.searchsorted(bounds, x)), 2)]

    def round_chance(self, radius: ArrayLike, lo: float, hi: float) -> np.ndarray:
        """:returns: the chance a rock of *radius* is round, in a field of
        radii *lo* to *hi* (log-linear between :attr:`round_chance_by_size`'s)"""
        r = np.asarray(radius, dtype=np.float64)
        x = np.log(np.maximum(r, lo) / lo) / max(math.log(hi / lo), 1e-12)
        small, large = self.round_chance_by_size
        return small + (large - small) * np.clip(x, 0.0, 1.0)


@dataclass(frozen=True)
class MaterialSpec:
    """:ivar ice_fraction: each rock's share of ice (0 bare rock, 1 all
        ice): that share of its surface is ice, in patches (a few of ice on
        a rocky body, a few of rock on an icy one;
        :class:`~world_builder.asteroids.shape.IcePatches`)
    :ivar patch_scale_radii: the patches' size: their noise's largest
        wavelength, in rock radii (smaller: more and smaller patches)"""

    ice_fraction: Distribution = Distribution.constant(0.0)
    patch_scale_radii: float = 1.5


@dataclass(frozen=True)
class KeepOut:
    """Room no rock may enter: a ball, or a capsule from *centre* to *end*.

    :ivar centre_m: the ball's centre, or one end of the capsule's axis
    :ivar radius_m: the clearance from that point (or axis)
    :ivar end_m: the capsule's other end; None = a ball
    """

    centre_m: tuple[float, float, float]
    radius_m: float
    end_m: tuple[float, float, float] | None = None

    def row(self) -> np.ndarray:
        """:returns: (7,) a, b, radius, as the scatter takes it"""
        end = self.centre_m if self.end_m is None else self.end_m
        return np.array([*self.centre_m, *end, self.radius_m], dtype=np.float64)


# ── the field ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FieldSpec:
    """An asteroid field.

    :ivar shape: where the field is (its density profile)
    :ivar density: how many rocks, and how patchy
    :ivar sizes_m: the rocks' bounding radii
    :ivar spin: how they turn
    :ivar shapes: what they look like
    :ivar material: what they are made of
    :ivar keep_outs: room no rock enters
    :ivar seed: each seed is a different field
    :ivar scatter_cell_factor: the scatter's cell edge over the smallest radius of
        each size class (at least 4). Changes the field; a larger factor
        means fewer, fuller cells
    """

    shape: FieldShape
    density: Density
    sizes_m: Distribution
    spin: SpinSpec = field(
        default_factory=lambda: SpinSpec(Distribution.lognormal(0.05, 0.7, 0.005, 0.5))
    )
    shapes: ShapeSpec = ShapeSpec()
    material: MaterialSpec = MaterialSpec()
    keep_outs: tuple[KeepOut, ...] = ()
    seed: int = 0
    scatter_cell_factor: float = 8.0

    def __post_init__(self):
        if self.sizes_m.lo <= 0.0:
            raise ValueError("rock radii must be positive")
        if self.scatter_cell_factor < 4.0:
            raise ValueError("scatter_cell_factor must be at least 4")
        if self.shapes.prototype_count < 1:
            raise ValueError("at least one prototype")

    def summary(self) -> dict[str, float]:
        """What the spec amounts to, for tuning.

        :returns: expected rock count (before the hard core), the mean
            spacing and volume share filled where densest, and the median,
            mean and largest radius
        """
        coverage = (
            1.0 if self.density.clumping is None else self.density.clumping.coverage
        )
        per_m3 = self.density.count_per_km3 * 1e-9
        mean_volume = 4.0 / 3.0 * math.pi * self.sizes_m.moment(3.0)
        return {
            "expected_count": per_m3 * self.shape.volume() * coverage,
            "mean_spacing_m": per_m3 ** (-1.0 / 3.0) if per_m3 > 0.0 else math.inf,
            "volume_share": per_m3 * mean_volume,
            "median_radius_m": self.sizes_m.median(),
            "mean_radius_m": self.sizes_m.mean(),
            "max_radius_m": self.sizes_m.hi,
        }
