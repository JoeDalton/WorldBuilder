"""
Volcanoes pinned on a planet (:attr:`PlanetSpec.volcanoes`): a cone with
radial gullies and a crater at its summit, laid on the ground at its centre.

The ground's large relief under a volcano (its ranges and hills) is levelled
toward its centre's height (read at full detail, once, so every level of
detail builds the same cone); its small relief (the terrain's ``detail``
band) is kept, softened on the cone (:data:`DETAIL_GAIN`) and faded out in
the crater. Then the cone is added: a concave profile
``height * (1 - x) ** CONE_POWER``
of the distance from its centre over its base radius, furrowed by gullies
running down its flanks. The crater is a bowl cut into the summit, below the
cone's height at its edge, with a rim round it (the asteroids' crater, with
the depth and radius given). A crater narrower than the mesh can carry fades
out with the level of detail, as noise octaves do.

A volcano's kind says what it does beside its shape: ``dormant`` nothing,
``lava_river`` feeds a river from its crater (:mod:`terrain.rivers`),
``erupting`` stands a column of ash over it (a pyrocumulus of the
weather's clouds).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from world_builder.terrain.chart import dirs_from_latlon
from world_builder.terrain.noise import fbm, octave_weight, smoothstep

__all__ = [
    "CONE_POWER",
    "DETAIL_GAIN",
    "Volcano",
    "VolcanoKind",
    "volcano_relief",
]

#: The cone's profile's power: 1 a straight cone, more a concave one (steep
#: summit, long gentle apron), as stratovolcanoes are
CONE_POWER = 1.7
#: The rim's height and width, against the crater's depth and radius
RIM_HEIGHT = 0.12
RIM_WIDTH = 0.22
#: Where the ground under a volcano is wholly levelled to its centre's
#: (a share of its base radius); levelling fades out by the base
LEVEL_INNER = 0.55
#: The gullies' depth against the volcano's height, their count round the
#: cone at its base, how much longer than wide they run, and their octaves
GULLY_DEPTH = 0.07
GULLY_COUNT = 28.0
GULLY_STRETCH = 6.0
GULLY_OCTAVES = 5
#: The ground's small relief on the cone, times its own (a tenth of 2.5, the
#: first try's; 1 at the base, where the cone meets the plain)
DETAIL_GAIN = 0.25
#: The cone's outline (Volcano.outline): its radius varies round it by three
#: harmonics of the angle about its centre, ``outline_lobes`` times round,
#: once more, and twice and once more, sharing ``outline_irregularity`` in
#: these parts, at phases of the volcano's own; round within OUTLINE_CRATER
#: crater radii (its rim and lake stay circles), wholly irregular by twice
#: that
OUTLINE_SHARES = (0.46, 0.35, 0.19)
OUTLINE_CRATER = 1.5
#: The gullies' noise seed, against the planet's
_SEED_GULLY = 7919


class VolcanoKind(enum.Enum):
    """What a volcano does beside its shape."""

    DORMANT = "dormant"
    LAVA_RIVER = "lava_river"
    ERUPTING = "erupting"


@dataclass(frozen=True)
class Volcano:
    """A volcano pinned at a latitude and longitude.

    :ivar lat_deg: its centre's latitude, degrees north
    :ivar lon_deg: its centre's longitude, degrees east
    :ivar base_radius_m: its cone's radius at its base, metres
    :ivar height_m: its cone's height above the ground at its centre, metres
        (the summit before the crater)
    :ivar crater_radius_m: its crater's radius, metres (under the base
        radius)
    :ivar crater_depth_m: its crater's floor under the rim, metres
    :ivar kind: dormant, lava_river (a river of lava from its crater) or
        erupting (a column of ash over it)
    :ivar outline_irregularity: how far its outline wanders from a circle,
        at most, a share of its base radius (0: round)
    :ivar outline_lobes: the bulges round its outline's main harmonic (its
        others: one more, and twice and one more)
    """

    lat_deg: float
    lon_deg: float
    base_radius_m: float
    height_m: float
    crater_radius_m: float
    crater_depth_m: float
    kind: VolcanoKind
    outline_irregularity: float = 0.13
    outline_lobes: int = 2

    def __post_init__(self) -> None:
        if not -90.0 <= self.lat_deg <= 90.0:
            raise ValueError(f"lat_deg: {self.lat_deg!r} is not in [-90, 90]")
        for name in ("base_radius_m", "height_m", "crater_radius_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name}: {getattr(self, name)!r} is not positive")
        if not self.crater_radius_m < 0.5 * self.base_radius_m:
            raise ValueError(
                f"crater_radius_m: {self.crater_radius_m} is not under half the "
                f"base radius {self.base_radius_m}"
            )
        if not 0.0 <= self.crater_depth_m < self.height_m:
            raise ValueError(
                f"crater_depth_m: {self.crater_depth_m!r} is not in [0, height_m)"
            )
        if not 0.0 <= self.outline_irregularity < 0.5:
            raise ValueError(
                f"outline_irregularity: {self.outline_irregularity!r} is not in "
                "[0, 0.5)"
            )
        if not (isinstance(self.outline_lobes, int) and self.outline_lobes >= 1):
            raise ValueError(f"outline_lobes: {self.outline_lobes!r} is not >= 1")
        if not isinstance(self.kind, VolcanoKind):
            object.__setattr__(self, "kind", VolcanoKind(self.kind))

    @property
    def centre(self) -> np.ndarray:
        """(3,) its centre's direction from the planet's centre"""
        return dirs_from_latlon(self.lat_deg, self.lon_deg)[0]

    @property
    def rim_height_m(self) -> float:
        """The crater's rim above the ground at the centre, metres."""
        return self.cone_height(self.crater_radius_m / self.base_radius_m) + (
            RIM_HEIGHT * self.crater_depth_m
        )

    @property
    def floor_height_m(self) -> float:
        """The crater's floor above the ground at the centre, metres."""
        return self.cone_height(self.crater_radius_m / self.base_radius_m) - (
            self.crater_depth_m
        )

    @property
    def peak_m(self) -> float:
        """The highest it rises above the ground at its centre, metres."""
        return max(self.rim_height_m, self.height_m) + GULLY_DEPTH * self.height_m

    def outline(self, theta: np.ndarray) -> np.ndarray:
        """Its outline's radius against the base radius at angles *theta*
        about its centre (radians from east, toward north): 1 plus three
        harmonics (:data:`OUTLINE_SHARES`), at phases of its own."""
        out = np.ones_like(np.asarray(theta, dtype=np.float64))
        lobes = self.outline_lobes
        counts = (lobes, lobes + 1, 2 * lobes + 1)
        for k, (count, share) in enumerate(zip(counts, OUTLINE_SHARES, strict=True)):
            amplitude = share * self.outline_irregularity
            h = math.sin(self.lat_deg * 12.9898 + self.lon_deg * 78.233 + k * 37.719)
            phase = 2.0 * math.pi * ((h * 43758.5453) % 1.0)
            out = out + amplitude * np.cos(count * theta + phase)
        return out

    def cone_height(self, x: np.ndarray | float) -> np.ndarray | float:
        """The cone's height (no crater, no gullies) at *x* base radii."""
        x = np.clip(x, 0.0, 1.0)
        return self.height_m * (1.0 - x) ** CONE_POWER


def volcano_relief(
    volcano: Volcano,
    dirs: np.ndarray,
    elevation: np.ndarray,
    base_m: float,
    radius_m: float,
    seed: int,
    min_wavelength: float | None,
    detail: np.ndarray | None = None,
) -> np.ndarray:
    """*elevation* with *volcano* on it.

    :param dirs: (N, 3) unit vectors
    :param elevation: (N,) the ground, metres above sea level
    :param base_m: the ground at the volcano's centre (full detail, no
        volcano), metres: what it is levelled to
    :param radius_m: the planet's radius, metres
    :param seed: the planet's noise seed
    :param min_wavelength: the shortest wavelength the mesh carries, metres;
        None = all (the crater and the gullies fade under it)
    :param detail: (N,) the small relief in *elevation*, metres: kept under
        the volcano (not levelled), roughened on the cone; None = none (all
        of *elevation* is levelled)
    :returns: (N,) the new elevation
    """
    centre = volcano.centre
    reach = volcano.base_radius_m / radius_m  # radians
    cosine = dirs @ centre
    near = cosine > math.cos(min(reach * (1.0 + volcano.outline_irregularity), math.pi))
    if not np.any(near):
        return elevation
    out = np.array(elevation, dtype=np.float64, copy=True)
    d = dirs[near]
    angle = np.arccos(np.clip(cosine[near], -1.0, 1.0))
    r_crater = angle * radius_m / volcano.crater_radius_m  # crater radii
    # The angle about the centre: the outline's, the gullies'
    east = np.cross((0.0, 0.0, 1.0), centre)
    if np.linalg.norm(east) < 1e-9:  # a pole
        east = np.array([1.0, 0.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    theta = np.arctan2(d @ north, d @ east)
    # Base radii from the centre, against its outline there: round about
    # the crater, irregular down the flanks
    irregular = smoothstep(OUTLINE_CRATER, 2.0 * OUTLINE_CRATER, r_crater)
    x = angle / reach / (1.0 + (volcano.outline(theta) - 1.0) * irregular)
    level = smoothstep(1.0, LEVEL_INNER, x)
    small = np.zeros(len(d)) if detail is None else np.asarray(detail)[near]
    ground = (out[near] - small) * (1.0 - level) + base_m * level
    # The small relief on top, rougher up the cone, none in the crater (its
    # floor stays under its lake)
    rough = 1.0 + (DETAIL_GAIN - 1.0) * smoothstep(1.0, 0.5, x)
    ground = ground + small * rough * smoothstep(0.8, 1.4, r_crater)
    cone = volcano.cone_height(x)

    # Gullies down the flanks: noise round the cone (its angle about the
    # centre), stretched along the radius, deepest mid-flank.
    ring = volcano.base_radius_m
    wavelength = 2.0 * math.pi * ring / GULLY_COUNT
    points = np.stack(
        [
            ring * np.cos(theta),
            ring * np.sin(theta),
            x * ring / GULLY_STRETCH,
        ],
        axis=1,
    )
    gully_weight = octave_weight(
        1.0 / wavelength, None if min_wavelength is None else 1.0 / min_wavelength
    )
    if gully_weight > 0.0:
        furrows = fbm(
            points,
            wavelength,
            GULLY_OCTAVES,
            seed + _SEED_GULLY,
            min_wavelength=min_wavelength,
        )
        flank = smoothstep(0.0, 0.25, x) * smoothstep(1.0, 0.6, x)
        cone = cone - gully_weight * GULLY_DEPTH * volcano.height_m * (
            np.abs(furrows) * flank
        )

    # The crater: a bowl under the cone's height at its edge, a rim round it.
    crater_weight = octave_weight(
        1.0 / (2.0 * volcano.crater_radius_m),
        None if min_wavelength is None else 2.0 / min_wavelength,
    )
    if crater_weight > 0.0 and volcano.crater_depth_m > 0.0:
        r = r_crater
        edge = volcano.cone_height(volcano.crater_radius_m / volcano.base_radius_m)
        bowl = edge - volcano.crater_depth_m * (1.0 - np.minimum(r, 1.0) ** 2)
        inside = r < 1.0
        crater = np.where(inside, bowl, cone)
        rim = (
            RIM_HEIGHT
            * volcano.crater_depth_m
            * np.exp(-(((r - 1.0) / RIM_WIDTH) ** 2))
        )
        cone = cone + crater_weight * (crater - cone + rim)
    out[near] = ground + cone
    return out
