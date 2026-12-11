"""
Planet definition: elevation and climate as pure functions of a sphere direction.

A :class:`PlanetSpec` is a small frozen, picklable description (seed, noise
parameters, climate bias, hand-made stamps). :class:`Planet` evaluates it.

Elevation, in metres above sea level, sums these layers at the sample point
``p = dir * R``:

1. **warp**: displace p by a smooth vector field, which bends coastlines and
   ranges into meanders
2. **continents**: low-frequency fBm, plus the tectonic plates' crust and
   belts (:mod:`plates`), through a smooth curve (abyss, shelf, coast,
   plains, highlands). The sea bias is set so ``ocean_fraction`` of the
   sphere lies below sea level. Plates also add mid-ocean ridges and rifts
3. **mountains**: ridged multifractal through a crest profile, under a
   summit level that varies along each range (massifs), masked into ranges
   (the plates' closing belts, and a few from a noise mask), on land only
4. **hills**, then **detail**: fBm down to the sampling resolution (band
   limited, so coarse samples never alias detail they cannot represent),
   scaled by the region's character (plains to rough country) and, near the
   sea, its coast style (smooth to rugged)
5. **desert landforms** on arid land (:mod:`landforms`): dunes on the
   plains; tablelands (canyons, mesas, buttes, spires, cut into the
   planet's rock strata, :mod:`strata`) in some upland regions
6. **stamps**: hand-made heightmaps, in list order

Planet scale: the radius is the one knob. :class:`ElevationParams` and
:class:`ClimateParams` (its temperature's and humidity's) hold the
planetary-scale lengths (warp, continents, mountains, climate) for a
:data:`REFERENCE_RADIUS_M` planet; :class:`Planet` multiplies them by
``planetary_feature_scale`` (radius / reference unless set), so a bigger planet gets
bigger continents. Ground-level character (hills, detail,
local climate patches) stays in absolute metres at every radius.

Fields with no wavelength below ~10 km (warp, continents, plates, the range
mask, character, coast style, the base climate and the desert masks) are the
"low band". :meth:`Planet.sample_face_grid` evaluates
them on a fixed lattice of each cube face (see :mod:`cubesphere`) and
interpolates (Catmull-Rom), which halves the cost of a fine chunk. The lattice
is global, so every LOD level interpolates the same nodes and the levels agree.
Everything else is evaluated per sample.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from world_builder.noise.native import native_library
from world_builder.noise.simplex import fbm, ridged, warp
from world_builder.terrain import landforms
from world_builder.terrain.biomes import BIOMES, aridity
from world_builder.terrain.cubesphere import face_dirs, grid_for
from world_builder.terrain.plates import PlateFields, make_plates, plate_fields
from world_builder.terrain.rivers import (
    Liquids,
    carve,
    liquid_flow,
    liquid_surface,
    trace_rivers,
)
from world_builder.terrain.strata import Strata, make_strata
from world_builder.terrain.volcanoes import DETAIL_GAIN, volcano_relief
from world_builder.utils.chart import dirs_from_latlon, latlon
from world_builder.utils.maths import smoothstep

#: Default terrain planet radius, metres (a small, Kerbin-like world).
TERRAIN_RADIUS_M = 600e3
#: Radius the planetary-scale lengths in the params are given for, metres.
REFERENCE_RADIUS_M = 600e3
#: Planetary features stop shrinking below this feature scale (a 150 km
#: planet), or they would reach the hills' wavelength.
MIN_FEATURE_SCALE = 0.25
#: Aimed-for spacing of the low-band lattice at feature scale 1, metres. Its
#: shortest field (the warp's top octave, 10 km) gets ~40 nodes per wavelength.
LOW_BAND_TARGET = 300.0
#: Mountain height scales with sqrt(feature scale), within these factors.
MOUNTAIN_SCALE_RANGE = (2000.0 / 4800.0, 7000.0 / 4800.0)
#: Directions sampled to set the sea bias from ``ocean_fraction``.
_SEA_BIAS_SAMPLES = 40000

# Seed offsets, so each field is independent for one planet seed.
_SEED_WARP = 11
_SEED_CONTINENT = 23
_SEED_MOUNTAIN = 37
_SEED_MASK = 41
_SEED_HILLS = 53
_SEED_DETAIL = 67
_SEED_TEMPERATURE = 79
_SEED_HUMIDITY = 83
_SEED_JITTER = 97
_SEED_CHARACTER = 101
_SEED_COAST = 103
_SEED_PLATES = 107
_SEED_MASSIF = 109
_SEED_DUNES = 127
_SEED_TABLES = 131
_SEED_STAGE = 137
_SEED_STACK = 139

# Columns of the low band (:meth:`Planet.low_band`).
LOW_WARP = slice(0, 3)
LOW_CONTINENT = 3
LOW_RANGE = 4
LOW_TEMPERATURE = 5
LOW_HUMIDITY = 6
LOW_CHARACTER = 7
LOW_COAST = 8
LOW_TECTONIC = 9
LOW_ARID = 10
LOW_ERG = 11
LOW_TABLE = 12
LOW_STAGE = 13
LOW_STACK = 14
LOW_CHANNELS = 15

#: Mountain height (fraction of the range's summit level) against the ridged
#: crest field: broad valley floors, steep flanks, sharp crests. The crest
#: field's median is about 0.47, so a range is mostly mountain, not spikes.
MOUNTAIN_PROFILE = (
    (0.0, 0.0),
    (0.1, 0.05),
    (0.3, 0.18),
    (0.5, 0.42),
    (0.7, 0.72),
    (0.9, 0.97),
    (1.0, 1.0),
)

#: Continental-field distance from the coast over which the coast style
#: replaces the inland relief (about 4 km of shelf and shore)
COAST_ZONE = 0.06


@dataclass(frozen=True)
class ElevationParams:
    """Shape of the relief. Lengths in metres.

    The planetary-scale lengths (warp, continents, mountains and their mask)
    and the mountain height are for a :data:`REFERENCE_RADIUS_M` planet and get
    scaled with the radius (see the module docstring). Hills and detail are
    absolute.

    :ivar continent_curve: (c, metres) control points mapping the continental
        field (sea bias removed, about [-1, 1]) to a base height; must pass
        through (0, 0), which is the coastline
    :ivar planetary_feature_scale: multiplier of the planetary-scale lengths; None =
        radius / REFERENCE_RADIUS_M. Set 1.0 to keep the lengths as given
    """

    warp_wavelength_m: float = 70e3
    #: Keep amplitude / wavelength near 0.06: a steeper warp folds space over
    #: itself and every warped field gets a crease line along the fold
    warp_amplitude_m: float = 4.2e3
    continent_wavelength_m: float = 380e3
    continent_octaves: int = 5
    ocean_fraction: float = 0.55
    continent_curve: tuple[tuple[float, float], ...] = (
        (-1.0, -5500.0),
        (-0.35, -4200.0),
        (-0.12, -2000.0),
        (-0.04, -120.0),
        (0.0, 0.0),
        (0.04, 30.0),
        (0.15, 180.0),
        (0.35, 700.0),
        (1.0, 1800.0),
    )
    mountain_wavelength_m: float = 40e3
    mountain_octaves: int = 8
    #: Height of the tallest crests (through :data:`MOUNTAIN_PROFILE`, under
    #: a summit level that varies from massif to massif); scaled by
    #: sqrt(feature scale) within :data:`MOUNTAIN_SCALE_RANGE`
    mountain_height_m: float = 4800.0
    #: At least ~3x the mountain wavelength, or a range is a single ridge
    mountain_mask_wavelength_m: float = 140e3
    #: Raises (positive) or lowers the share of land that is mountain range
    mountain_coverage_bias: float = 0.0
    #: Tectonic plates (:mod:`plates`); 0 = none, the ranges then come from
    #: the noise mask alone
    tectonic_plate_count: int = 14
    #: The warp bending plate edges (scaled); keep the ratio near 0.06
    plate_warp_wavelength_m: float = 500e3
    plate_warp_amplitude_m: float = 30e3
    #: Half-width of the belt along a plate boundary: mountains where plates
    #: close, a ridge or rift where they open (scaled)
    mountain_belt_half_width_m: float = 80e3
    #: Pull of each plate's crust on the continental field, so that some
    #: coasts follow plate edges
    plate_coast_pull: float = 0.2
    #: Rise of the continental field along closing plate edges: their
    #: mountain belts stand on land (island arcs, coastal ranges)
    convergent_edge_uplift: float = 0.15
    #: Mid-ocean ridge height and rift valley depth where plates open, metres
    ridge_height_m: float = 1200.0
    rift_depth_m: float = 500.0
    #: Size of the regions of plains or rough country (scaled)
    roughness_region_wavelength_m: float = 250e3
    #: Size of the stretches of smooth or rugged coast (scaled)
    coast_style_wavelength_m: float = 200e3
    #: Desert landforms on arid land (:mod:`landforms`); each costs only
    #: where it is. Sand seas (ergs) of dunes on every arid plain, at any
    #: height: wherever the ground is otherwise flat (no range, no
    #: tablelands)
    has_dunes: bool = True
    #: Dune size, times Sandastray's (layers 42 m to 1.4 km), and height
    #: scale, metres (Sandastray's 200: 100-150 m from trough to crest)
    dune_size_factor: float = 1.0
    dune_height_m: float = 200.0
    #: Tablelands in some regions of the arid uplands: tables cut into the
    #: rock strata by valleys, from narrow canyons to plains with buttes and
    #: spires as the erosion stage goes on (:func:`landforms.tablelands`)
    has_tablelands: bool = True
    #: Size of the regions that are tablelands or not (scaled), and of the
    #: regions of one erosion stage and one height (scaled)
    table_region_wavelength_m: float = 320e3
    erosion_stage_wavelength_m: float = 120e3
    #: The tables' size and the spires' spacing, metres
    table_spacing_m: float = 4000.0
    spire_spacing_m: float = 1200.0
    #: The tables' height above their valleys, metres, from region to region
    table_height_range_m: tuple[float, float] = (200.0, 700.0)
    #: Gentle hills on the tables' tops, metres
    table_top_relief_m: float = 25.0
    hills_wavelength_m: float = 14e3
    hills_octaves: int = 5
    hills_height_m: float = 320.0
    detail_wavelength_m: float = 900.0
    detail_octaves: int = 8
    detail_height_m: float = 35.0
    planetary_feature_scale: float | None = None


@dataclass(frozen=True)
class TemperatureParams:
    """The planet's temperatures, degrees Celsius: what puts snow, ice,
    deserts and forests where they are.

    :ivar sea_level_mean_c: the planet's mean temperature at sea level
    :ivar regional_variation_c: the amplitude of its regional patches, plus
        or minus
    :ivar equator_to_pole_difference_c: how much colder the poles are than
        the equator
    :ivar altitude_cooling_c_per_m: the cooling per metre of altitude (the
        lapse rate: 0.0065, 6.5 C a km, on Earth); this alone is what puts
        snow on peaks
    :ivar regional_wavelength_m: the regional patches' size, metres (scaled
        with the radius, as the elevation's planetary lengths)
    :ivar regional_octaves: their fractal detail (fbm octaves)
    """

    sea_level_mean_c: float = 14.0
    regional_variation_c: float = 9.0
    equator_to_pole_difference_c: float = 40.0
    altitude_cooling_c_per_m: float = 0.0065
    regional_wavelength_m: float = 140e3
    regional_octaves: int = 4


@dataclass(frozen=True)
class HumidityParams:
    """The planet's humidity, in [0, 1]: wet forests to dry deserts, and the
    weather's cloud cover over land.

    :ivar planet_mean: the planet's mean humidity (0: airless, no weather)
    :ivar regional_variation: the amplitude of its regional patches, plus or
        minus
    :ivar regional_wavelength_m: the regional patches' size, metres (scaled
        with the radius)
    :ivar regional_octaves: their fractal detail (fbm octaves)
    """

    planet_mean: float = 0.5
    regional_variation: float = 0.35
    regional_wavelength_m: float = 105e3
    regional_octaves: int = 4


@dataclass(frozen=True)
class ClimateParams:
    """The terrain's climate: its temperatures and humidity. A world file
    gives them in the body's ``climate`` (beside its weather), not in the
    terrain.

    :ivar temperature: the temperatures
    :ivar humidity: the humidity
    """

    temperature: TemperatureParams = field(default_factory=TemperatureParams)
    humidity: HumidityParams = field(default_factory=HumidityParams)


@dataclass(frozen=True)
class BiomeTints:
    """Per-biome albedo multipliers, linear RGB: one planet's ground recoloured
    without textures of its own (the material set is shared by every body).
    A volcanic world darkens its rock to basalt and its desert to ash.

    :ivar snow: multiplies the snow's albedo
    :ivar rock: the rock's (also the cliffs')
    :ivar grass: the grass's
    :ivar forest: the forest floor's
    :ivar desert: the desert's (a barren world's lowlands)
    :ivar beach: the beach's (the shore band of a sea)
    """

    snow: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rock: tuple[float, float, float] = (1.0, 1.0, 1.0)
    grass: tuple[float, float, float] = (1.0, 1.0, 1.0)
    forest: tuple[float, float, float] = (1.0, 1.0, 1.0)
    desert: tuple[float, float, float] = (1.0, 1.0, 1.0)
    beach: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        for name in BIOMES:
            value = getattr(self, name)
            if len(value) != 3 or min(value) < 0.0:
                raise ValueError(f"{name}: an RGB multiplier, each >= 0 (got {value})")

    def array(self) -> np.ndarray:
        """:returns: (6, 3) the tints in :data:`biomes.BIOMES` order"""
        return np.array([getattr(self, n) for n in BIOMES], dtype=np.float64)


@dataclass(frozen=True)
class PlanetSpec:
    """Everything that defines one planet; frozen and picklable.

    :ivar name: preset name, for display
    :ivar seed: noise seed; each seed is a different planet
    :ivar radius_m: sea-level radius, metres; the planetary-scale features
        follow it (see the module docstring)
    :ivar has_ocean: whether sea level holds water: beaches, a drawn sea
        surface, and the sea counted as solid by queries. Without one the
        lowlands are dry basins. Not in a world file: a body has a sea when
        it has an ``ocean``
    :ivar has_vegetation: False for a barren world (no grass, no forest)
    :ivar day_length_h: sidereal rotation period, hours: with the radius it
        sets the weather's scales (:class:`clouds.synoptic.Scales`)
    :ivar buoyancy_height_product_mps: buoyancy frequency times tropopause height N*H,
        m/s (100 on Earth): with the rotation it sets the cyclones' size
    :ivar stamps: hand-made heightmaps (:class:`stamps.Stamp`), in order
    :ivar paints: biome paint masks (:class:`stamps.Paint`), in order
    :ivar density_paints: vegetation density paint masks
        (:class:`stamps.DensityPaint`), in order, over the procedural density
    :ivar volcanoes: volcanoes pinned on it (:class:`volcanoes.Volcano`), in
        order (optional in a file)
    :ivar rivers: rivers pinned at their sources (:class:`rivers.River`), of
        its liquid: water, or lava with a sea of lava (optional in a file)
    :ivar biome_tints: per-biome albedo multipliers (:class:`BiomeTints`);
        None: the materials' own colours (optional in a file)
    :ivar sea_bias: continental-field offset; None until :meth:`resolved`
    :ivar river_paths: its rivers traced and its craters' lakes
        (:class:`rivers.Liquids`); None until :meth:`resolved`
    """

    name: str
    seed: int = 1
    radius_m: float = TERRAIN_RADIUS_M
    has_ocean: bool = True
    has_vegetation: bool = True
    day_length_h: float = 6.0
    buoyancy_height_product_mps: float = 100.0
    elevation: ElevationParams = field(default_factory=ElevationParams)
    climate: ClimateParams = field(default_factory=ClimateParams)
    stamps: tuple = ()
    paints: tuple = ()
    density_paints: tuple = ()
    volcanoes: tuple = ()
    rivers: tuple = ()
    biome_tints: BiomeTints | None = None
    sea_bias: float | None = None
    river_paths: Liquids | None = None

    @property
    def ground_offset(self) -> float:
        """Metres added to all the ground of a planet without a sea, so its
        lowest ground (the continental curve's lowest point) is at sea level
        or above: the sky, the air and the shadows take the sea-level sphere
        as the ground, and a basin under it showed a black band below the
        horizon (issue #67). 0 with a sea."""
        if self.has_ocean:
            return 0.0
        return max(0.0, -min(h for _, h in self.elevation.continent_curve))

    @property
    def volcano_peak_m(self) -> float:
        """The most its volcanoes rise above their ground, metres (0: none):
        what the highest ground can exceed the relief's bound by."""
        if not self.volcanoes:
            return 0.0
        # The ground's small relief on the cone, if roughened there: up to 3
        # times its height in ranges, times the gain's extra
        rough = max(DETAIL_GAIN - 1.0, 0.0) * 3.0 * self.elevation.detail_height_m
        return max(v.peak_m for v in self.volcanoes) + rough

    def resolved(self) -> PlanetSpec:
        """:returns: this spec with its derived sea bias, then its traced
        rivers (:func:`rivers.trace_rivers`), filled in"""
        spec = self
        if spec.sea_bias is None:
            spec = replace(spec, sea_bias=_sea_bias(spec))
        if spec.river_paths is None:
            spec = replace(spec, river_paths=trace_rivers(spec))
        return spec

    def evaluator(self) -> Planet:
        """:returns: what samples it (the terrain's body protocol)"""
        return Planet(self)


def scaled_params(spec: PlanetSpec) -> tuple[ElevationParams, ClimateParams]:
    """The spec's parameters with the planetary-scale lengths fitted to its radius.

    :param spec: the planet
    :returns: elevation and climate parameters as evaluated, with
        ``planetary_feature_scale`` set to the factor applied
    """
    e, c = spec.elevation, spec.climate
    s = (
        e.planetary_feature_scale
        if e.planetary_feature_scale is not None
        else spec.radius_m / REFERENCE_RADIUS_M
    )
    s = max(float(s), MIN_FEATURE_SCALE)
    lo, hi = MOUNTAIN_SCALE_RANGE
    e = replace(
        e,
        warp_wavelength_m=e.warp_wavelength_m * s,
        warp_amplitude_m=e.warp_amplitude_m * s,
        continent_wavelength_m=e.continent_wavelength_m * s,
        mountain_wavelength_m=e.mountain_wavelength_m * s,
        mountain_mask_wavelength_m=e.mountain_mask_wavelength_m * s,
        plate_warp_wavelength_m=e.plate_warp_wavelength_m * s,
        plate_warp_amplitude_m=e.plate_warp_amplitude_m * s,
        mountain_belt_half_width_m=e.mountain_belt_half_width_m * s,
        roughness_region_wavelength_m=e.roughness_region_wavelength_m * s,
        table_region_wavelength_m=e.table_region_wavelength_m * s,
        erosion_stage_wavelength_m=e.erosion_stage_wavelength_m * s,
        coast_style_wavelength_m=e.coast_style_wavelength_m * s,
        mountain_height_m=e.mountain_height_m * min(max(s**0.5, lo), hi),
        planetary_feature_scale=s,
    )
    c = ClimateParams(
        replace(
            c.temperature,
            regional_wavelength_m=c.temperature.regional_wavelength_m * s,
        ),
        replace(c.humidity, regional_wavelength_m=c.humidity.regional_wavelength_m * s),
    )
    return e, c


@dataclass
class GridSample:
    """Fields sampled on a grid of one cube face (row = v, column = u).

    :ivar dirs: (rows * columns, 3) sphere directions, row-major
    :ivar elevation: (rows, columns) metres above sea level
    :ivar temperature: (rows, columns) degrees Celsius, altitude lapse included
    :ivar humidity: (rows, columns) in [0, 1]
    :ivar weights: (rows, columns, 6) biome weights summing to 1, for a body
        that sets them itself; None = from the climate (biomes.weights)
    :ivar strata: (rows, columns) in [0, 1], where the rock strata tint the
        ground (the tablelands); None = nowhere
    :ivar liquid: (rows, columns) the surface of a river or lake over the
        ground, metres above sea level (:data:`rivers.DRY` elsewhere); None =
        nowhere
    :ivar flow: (rows, columns, 3) the river's flow there, planet axes
        (:func:`rivers.liquid_flow`); None = nowhere
    """

    dirs: np.ndarray
    elevation: np.ndarray
    temperature: np.ndarray
    humidity: np.ndarray
    weights: np.ndarray | None = None
    strata: np.ndarray | None = None
    liquid: np.ndarray | None = None
    flow: np.ndarray | None = None


#: The heights a planet's ground can take, metres above sea level: before a
#: chunk is generated, its ground is assumed anywhere in them.
PLANET_HEIGHT_BOUNDS = (-7000.0, 9000.0)


class Planet:
    """Evaluates a :class:`PlanetSpec`. Cheap to build once the spec is resolved.

    The terrain's **body protocol** (what the chunk pipeline, the LOD pass,
    the queries and the collision ask of a body; ``asteroids.rock.RockBody``
    is another):

    - ``spec``: its spec, with ``radius``, ``has_ocean``, ``has_vegetation``,
      ``paints`` and ``evaluator()``;
    - ``grid``: its :class:`cubesphere.CubeGrid`;
    - ``height_bounds``: (lowest, highest) ground, metres from the radius;
    - ``sample_face_grid(face, ka, kb, step)`` and
      ``sample_dirs(dirs, min_wavelength, apply_stamps)``.
    """

    def __init__(self, spec: PlanetSpec):
        """:param spec: the planet; resolved here if its sea bias is unset"""
        self.spec = spec.resolved()
        #: Metres added to all the ground (:attr:`PlanetSpec.ground_offset`)
        self.ground_offset = self.spec.ground_offset
        #: (lowest, highest) ground, metres above sea level
        self.height_bounds = (
            PLANET_HEIGHT_BOUNDS[0] + self.ground_offset,
            PLANET_HEIGHT_BOUNDS[1] + self.ground_offset + self.spec.volcano_peak_m,
        )
        self.elevation, self.climate = scaled_params(self.spec)
        self.grid = grid_for(self.spec.radius_m)
        #: Level-0 steps between low-band lattice nodes: a power of two, so
        #: coarse chunks' samples land on it; follows the feature scale.
        target = (
            LOW_BAND_TARGET
            * self.elevation.planetary_feature_scale
            / self.grid.spacing0
        )
        self.low_band_step = min(1 << max(0, round(math.log2(target))), self.grid.n0)
        points = np.array(self.elevation.continent_curve)
        self._continent_curve = Pchip(points[:, 0], points[:, 1])
        self._curve_range = (points[0, 0], points[-1, 0])
        profile = np.array(MOUNTAIN_PROFILE)
        self._mountain_profile = Pchip(profile[:, 0], profile[:, 1])
        self._stamp_bases: dict[int, float] = {}
        self._volcano_bases: dict[int, float] = {}

    # ── low band ───────────────────────────────────────────────────────────────

    def low_band(self, dirs: np.ndarray) -> np.ndarray:
        """Fields with no detail below ~10 km, safe to interpolate.

        :param dirs: (N, 3) unit vectors
        :returns: (N, :data:`LOW_CHANNELS`), columns ``LOW_*``: warp
            displacement xyz (metres), continental field (sea bias removed),
            range mask in [0, 1], base temperature, base humidity, character
            (0 plains, 1 rough country), coast style (0 smooth, 1 rugged) and
            the plates' ridges and rifts (metres), arid land, sand seas and
            tableland regions (all three in [0, 1]), erosion stage in [0, 1]
            and the tables' height (metres)
        """
        spec = self.spec
        e, c = self.elevation, self.climate
        seed = spec.seed * 1000
        p, q, continent, plates = self._continental(dirs)
        continent = continent - spec.sea_bias
        mask = fbm(q, e.mountain_mask_wavelength_m, 3, seed + _SEED_MASK)
        character = smoothstep(
            -0.3,
            0.3,
            fbm(q, e.roughness_region_wavelength_m, 2, seed + _SEED_CHARACTER),
        )
        coast = smoothstep(
            -0.25, 0.25, fbm(q, e.coast_style_wavelength_m, 2, seed + _SEED_COAST)
        )
        cover = e.mountain_coverage_bias
        # Massifs: a range's summit level rises and falls along it, so it is
        # a row of mountain groups with lower passes between.
        massif = ridged(q, 2.5 * e.mountain_wavelength_m, 2, seed + _SEED_MASSIF)
        if plates is None:
            ranges = smoothstep(-0.05 - cover, 0.3 - cover, mask)
            tectonic = np.zeros(len(dirs))
        else:
            # Belts along closing plate edges, broken where the mask is low;
            # the mask alone still raises a few ranges inside the plates.
            belts = plates.convergent * smoothstep(-0.45, -0.2, mask + cover)
            ranges = np.maximum(belts, smoothstep(0.25 - cover, 0.5 - cover, mask))
            sea = 1.0 - smoothstep(-0.1, 0.0, continent)
            tectonic = plates.divergent * (
                e.ridge_height_m * sea - e.rift_depth_m * (1.0 - sea)
            )
            # Plates sliding past each other leave long, straight coasts.
            coast = coast * (1.0 - plates.transform)
        ranges = ranges * (0.45 + 0.55 * massif)
        lat, _ = latlon(dirs)
        t, h = c.temperature, c.humidity
        temperature = (
            t.sea_level_mean_c
            + t.regional_variation_c
            * 2.0
            * fbm(
                p, t.regional_wavelength_m, t.regional_octaves, seed + _SEED_TEMPERATURE
            )
            + t.equator_to_pole_difference_c * (np.cos(np.radians(lat)) ** 2 - 0.66)
        )
        humidity = h.planet_mean + h.regional_variation * 2.0 * fbm(
            p, h.regional_wavelength_m, h.regional_octaves, seed + _SEED_HUMIDITY
        )
        # Arid land, from the climate at sea level (the altitude's cooling
        # would make the shape depend on itself), and its sand seas: on every
        # plain, away from ranges (and from tablelands: see _erg).
        arid = aridity(temperature, humidity) * smoothstep(0.0, 0.08, continent)
        erg = arid * smoothstep(0.3, 0.1, character) * smoothstep(0.05, 0.0, ranges)
        # Tablelands (in arid uplands): some regions only, each at its own
        # erosion stage and height.
        tables = smoothstep(
            0.0, 0.2, fbm(q, e.table_region_wavelength_m, 2, seed + _SEED_TABLES)
        )
        stage = smoothstep(
            -0.3, 0.3, fbm(q, e.erosion_stage_wavelength_m, 2, seed + _SEED_STAGE)
        )
        low_stack, high_stack = e.table_height_range_m
        stack = low_stack + (high_stack - low_stack) * smoothstep(
            -0.3, 0.3, fbm(q, e.erosion_stage_wavelength_m, 2, seed + _SEED_STACK)
        )
        return np.column_stack(
            [
                q - p,
                continent,
                ranges,
                temperature,
                humidity,
                character,
                coast,
                tectonic,
                arid,
                erg,
                tables,
                stage,
                stack,
            ]
        )

    def _continental(
        self, dirs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, PlateFields | None]:
        """:returns: the sample points p (metres), the warped points q, the
        continental field at q (sea bias not removed, plate crust included)
        and the plates' fields (None without plates)"""
        e = self.elevation
        seed = self.spec.seed * 1000
        p = dirs * self.spec.radius_m
        q = warp(p, e.warp_wavelength_m, e.warp_amplitude_m, 3, seed + _SEED_WARP)
        continent = fbm(
            q, e.continent_wavelength_m, e.continent_octaves, seed + _SEED_CONTINENT
        )
        if e.tectonic_plate_count <= 0:
            return p, q, continent, None
        x = warp(
            q,
            e.plate_warp_wavelength_m,
            e.plate_warp_amplitude_m,
            2,
            seed + _SEED_PLATES,
        )
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        plates = plate_fields(
            make_plates(seed + _SEED_PLATES, e.tectonic_plate_count),
            x,
            self.spec.radius_m,
            e.mountain_belt_half_width_m,
        )
        continent = (
            continent
            + e.plate_coast_pull * plates.crust
            + e.convergent_edge_uplift * plates.convergent
        )
        return p, q, continent, plates

    # ── full evaluation ────────────────────────────────────────────────────────

    def evaluate(
        self,
        dirs: np.ndarray,
        low: np.ndarray,
        min_wavelength: float | None,
        volcanoes: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Elevation and climate from the low band plus per-sample detail.

        Stamps are not applied here; see :meth:`sample_face_grid`. The
        volcanoes are (:mod:`volcanoes`), unless *volcanoes* is False.

        :param dirs: (N, 3) unit vectors
        :param low: (N, :data:`LOW_CHANNELS`) low band at the same points
            (:meth:`low_band`)
        :param min_wavelength: shortest wavelength to keep, metres; None = all
        :returns: elevation (metres), base temperature, humidity; each (N,)
        """
        spec = self.spec
        e = self.elevation
        seed = spec.seed * 1000
        p = dirs * spec.radius_m
        q = p + low[:, LOW_WARP]
        continent = low[:, LOW_CONTINENT]
        base = self._base(low)
        land = smoothstep(0.0, 0.08, continent)
        range_mask = low[:, LOW_RANGE]

        # Relief of hills and detail: low on plains, high in rough country
        # and ranges; near the coast the coast style takes over, so a smooth
        # coast follows the continental field and a rugged one keeps islets.
        rough = np.maximum(low[:, LOW_CHARACTER], range_mask * land)
        shore = 1.0 - smoothstep(0.0, COAST_ZONE, np.abs(continent))
        coast = low[:, LOW_COAST]
        relief = (0.12 + 1.08 * rough) * (1.0 - shore) + (0.04 + 1.16 * coast) * shore
        fine = (0.3 + 0.7 * rough) * (1.0 - shore) + (0.1 + 0.9 * coast) * shore

        # Under the sand seas and in the tablelands' valleys the ground is
        # otherwise flat.
        erg = self._erg(low, base)
        tables = self._tables(low, base)
        flat = 1.0 - np.maximum(0.85 * erg, 0.7 * tables)

        mountains = np.zeros(len(dirs))
        active = range_mask * land > 1e-4
        if np.any(active):
            crest = ridged(
                q[active],
                e.mountain_wavelength_m,
                e.mountain_octaves,
                seed + _SEED_MOUNTAIN,
                min_wavelength=min_wavelength,
            )
            mountains[active] = (
                e.mountain_height_m
                * self._mountain_profile(np.clip(crest, 0.0, 1.0))
                * (range_mask * land)[active]
            )

        hills = (
            e.hills_height_m
            * fbm(
                q,
                e.hills_wavelength_m,
                e.hills_octaves,
                seed + _SEED_HILLS,
                min_wavelength=min_wavelength,
            )
            * relief
            * flat
        )
        detail = (
            e.detail_height_m
            * fbm(
                q,
                e.detail_wavelength_m,
                e.detail_octaves,
                seed + _SEED_DETAIL,
                min_wavelength=min_wavelength,
            )
            * fine
            * (1.0 + 2.0 * range_mask * land)
            * (1.0 - 0.8 * erg)
            * (1.0 - 0.6 * tables)
        )
        elevation = self._desert(
            base + mountains + hills, q, erg, tables, low, min_wavelength
        )
        elevation = elevation + detail + self.ground_offset
        if volcanoes:
            elevation = self._apply_volcanoes(dirs, elevation, min_wavelength, detail)
        if self.spec.river_paths:
            elevation = carve(
                self.spec.river_paths, dirs, elevation, spec.radius_m, min_wavelength
            )

        # Local climate patches: a few km, so low flight crosses biome edges.
        jitter_t = fbm(p, 5e3, 1, seed + _SEED_JITTER)
        jitter_h = fbm(p, 7e3, 2, seed + _SEED_JITTER + 1)
        temperature = low[:, LOW_TEMPERATURE] + 3.0 * jitter_t
        humidity = np.clip(low[:, LOW_HUMIDITY] + 0.12 * jitter_h, 0.0, 1.0)
        return elevation, temperature, humidity

    def _desert(
        self,
        elevation: np.ndarray,
        q: np.ndarray,
        erg: np.ndarray,
        tables: np.ndarray,
        low: np.ndarray,
        min_wavelength: float | None,
    ) -> np.ndarray:
        """Dunes on sand seas (*erg*, in [0, 1]), tablelands (*tables*, in
        [0, 1]) in some arid uplands. Each is evaluated only where it is, and
        only if the spec has it on.

        :returns: *elevation* with them (a new array)
        """
        e = self.elevation
        seed = self.spec.seed * 1000
        elevation = elevation.copy()
        on = erg > 1e-3
        if e.has_dunes and np.any(on):
            elevation[on] += erg[on] * landforms.dunes(
                q[on],
                e.dune_size_factor,
                e.dune_height_m,
                seed + _SEED_DUNES,
                min_wavelength,
            )
        on = tables > 1e-3
        if e.has_tablelands and np.any(on):
            elevation[on] += landforms.tablelands(
                q[on],
                elevation[on],
                tables[on],
                low[on, LOW_STAGE],
                low[on, LOW_STACK],
                self.strata,
                e.table_spacing_m,
                e.spire_spacing_m,
                e.table_top_relief_m,
                seed + _SEED_TABLES,
                min_wavelength,
            )
        return elevation

    def _base(self, low: np.ndarray) -> np.ndarray:
        """:returns: the continental base height and the plates' ridges and
        rifts, metres: the ground before mountains, hills and detail"""
        lo, hi = self._curve_range
        curve = self._continent_curve(np.clip(low[:, LOW_CONTINENT], lo, hi))
        return curve + low[:, LOW_TECTONIC]

    @classmethod
    def _erg(cls, low: np.ndarray, base: np.ndarray) -> np.ndarray:
        """:returns: the sand seas, in [0, 1]: arid plains at any height,
        but never in the tablelands"""
        return low[:, LOW_ERG] * (1.0 - cls._tables(low, base))

    @staticmethod
    def _tables(low: np.ndarray, base: np.ndarray) -> np.ndarray:
        """:returns: the tablelands, in [0, 1]: arid upland in their regions"""
        upland = low[:, LOW_ARID] * smoothstep(300.0, 500.0, base)
        return upland * low[:, LOW_TABLE]

    @functools.cached_property
    def strata(self) -> Strata:
        """The planet's rock strata (:mod:`strata`)."""
        return make_strata(self.spec.seed * 1000 + _SEED_TABLES)

    def landform_masks(self, dirs: np.ndarray) -> dict[str, np.ndarray]:
        """Where the desert landforms are, whether or not the spec has them on.

        :param dirs: (N, 3) unit vectors
        :returns: {"dunes", "tablelands", "canyons", "mesas"}: (N,) weights
            in [0, 1]; canyons and mesas are tablelands at a young (narrow
            valleys) and an old (plains with mesas, buttes, spires) erosion
            stage
        """
        low = self.low_band(dirs)
        base = self._base(low)
        tables = self._tables(low, base)
        stage = low[:, LOW_STAGE]
        return {
            "dunes": self._erg(low, base),
            "tablelands": tables,
            "canyons": tables * (1.0 - smoothstep(0.25, 0.45, stage)),
            "mesas": tables * smoothstep(0.55, 0.75, stage),
        }

    def lapse(self, temperature: np.ndarray, elevation: np.ndarray) -> np.ndarray:
        """:returns: *temperature* cooled by altitude above sea level"""
        return (
            temperature
            - self.spec.climate.temperature.altitude_cooling_c_per_m
            * np.maximum(elevation, 0.0)
        )

    def sample_dirs(
        self,
        dirs: np.ndarray,
        min_wavelength: float | None = None,
        apply_stamps: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Direct (uninterpolated) evaluation at arbitrary directions.

        :param dirs: (N, 3) unit vectors
        :param min_wavelength: shortest wavelength to keep, metres
        :param apply_stamps: whether to blend the spec's stamps in (their mip
            level follows min_wavelength / 4)
        :returns: elevation, temperature (lapse included), humidity; each (N,)
        """
        dirs = np.atleast_2d(np.asarray(dirs, dtype=np.float64))
        elevation, temperature, humidity = self.evaluate(
            dirs, self.low_band(dirs), min_wavelength
        )
        if apply_stamps:
            spacing = min_wavelength / 4.0 if min_wavelength else 1.0
            elevation = self._apply_stamps(dirs, elevation, spacing)
        return elevation, self.lapse(temperature, elevation), humidity

    def sample_face_grid(
        self,
        face: int,
        ka: np.ndarray,
        kb: np.ndarray,
        step: int,
        apply_stamps: bool = True,
    ) -> GridSample:
        """Sample a grid of one cube face.

        The low band comes from the face lattice when the grid is finer than
        it, and is evaluated directly otherwise. On a coarse chunk, whose
        samples lie on the lattice, both give the same values.

        :param face: cube face, 0-5
        :param ka: (columns,) level-0 indices along u, ascending, evenly spaced
        :param kb: (rows,) level-0 indices along v, same spacing
        :param step: level-0 steps between samples (2**level)
        :param apply_stamps: whether to blend the spec's stamps in
        :returns: the sampled fields
        """
        grid = self.grid
        dirs = face_grid(face, grid.param(ka), grid.param(kb))
        if step >= self.low_band_step:
            low = self.low_band(dirs)
        else:
            low = self._interpolated_low_band(face, ka, kb)
        spacing = grid.spacing0 * step
        elevation, temperature, humidity = self.evaluate(dirs, low, 4.0 * spacing)
        if apply_stamps:
            elevation = self._apply_stamps(dirs, elevation, spacing)
        temperature = self.lapse(temperature, elevation)
        shape = (len(kb), len(ka))
        strata = None
        if self.elevation.has_tablelands:
            strata = self._tables(low, self._base(low)).reshape(shape)
        liquid = flow = None
        if self.spec.river_paths:
            args = (
                self.spec.river_paths,
                dirs,
                elevation,
                self.spec.radius_m,
                4.0 * spacing,
            )
            liquid = liquid_surface(*args).reshape(shape)
            flow = liquid_flow(*args).reshape((*shape, 3))
        return GridSample(
            dirs=dirs,
            elevation=elevation.reshape(shape),
            temperature=temperature.reshape(shape),
            humidity=humidity.reshape(shape),
            strata=strata,
            liquid=liquid,
            flow=flow,
        )

    def stamp_base(self, index: int) -> float:
        """Procedural ground height at a stamp's centre (what ``flatten`` levels to).

        Full detail, no stamps, so every LOD level flattens to the same height.

        :param index: index into the spec's stamps
        :returns: metres above sea level
        """
        if index not in self._stamp_bases:
            placement = self.spec.stamps[index].placement
            dirs = dirs_from_latlon(placement.lat_deg, placement.lon_deg)
            elevation, _, _ = self.evaluate(dirs, self.low_band(dirs), None)
            self._stamp_bases[index] = float(elevation[0])
        return self._stamp_bases[index]

    def volcano_base(self, index: int) -> float:
        """The ground at a volcano's centre without it, at full detail: what
        it is levelled to, the same at every level of detail.

        :param index: index into the spec's volcanoes
        :returns: metres above sea level
        """
        if index not in self._volcano_bases:
            dirs = self.spec.volcanoes[index].centre[None, :]
            elevation, _, _ = self.evaluate(
                dirs, self.low_band(dirs), None, volcanoes=False
            )
            self._volcano_bases[index] = float(elevation[0])
        return self._volcano_bases[index]

    def _apply_volcanoes(
        self,
        dirs: np.ndarray,
        elevation: np.ndarray,
        min_wavelength: float | None,
        detail: np.ndarray | None = None,
    ) -> np.ndarray:
        for index, volcano in enumerate(self.spec.volcanoes):
            elevation = volcano_relief(
                volcano,
                dirs,
                elevation,
                self.volcano_base(index),
                self.spec.radius_m,
                self.spec.seed * 1000,
                min_wavelength,
                detail,
            )
        return elevation

    def _apply_stamps(
        self, dirs: np.ndarray, elevation: np.ndarray, spacing: float
    ) -> np.ndarray:
        for index, stamp in enumerate(self.spec.stamps):
            elevation = stamp.apply(
                dirs, elevation, spacing, self.spec.radius_m, self.stamp_base(index)
            )
        return elevation

    def _interpolated_low_band(
        self, face: int, ka: np.ndarray, kb: np.ndarray
    ) -> np.ndarray:
        """Low band at face grid points, by Catmull-Rom from the face lattice.

        :param face: cube face
        :param ka: (columns,) level-0 indices
        :param kb: (rows,) level-0 indices
        :returns: (rows * columns, 7), row-major
        """
        step = float(self.low_band_step)
        wa, la = _catmull_rom_weights(np.asarray(ka, dtype=np.float64), step)
        wb, lb = _catmull_rom_weights(np.asarray(kb, dtype=np.float64), step)
        nodes = self._lattice_nodes(face, la, lb)  # (len(lb), len(la), 7)
        # rows: wb @ nodes, columns: @ wa.T, per channel
        out = np.einsum("ri,ijc,sj->rsc", wb, nodes, wa, optimize=True)
        return out.reshape(-1, nodes.shape[2])

    def _lattice_nodes(self, face: int, la: np.ndarray, lb: np.ndarray) -> np.ndarray:
        """Low band at the lattice nodes la x lb (level-0 indices; nodes past
        the face edge are points of the extended face, still on the sphere).

        :returns: (len(lb), len(la), 7)
        """
        dirs = face_grid(face, self.grid.param(la), self.grid.param(lb))
        return self.low_band(dirs).reshape(len(lb), len(la), -1)


class Pchip:
    """Monotone piecewise-cubic interpolation (PCHIP), as scipy's
    ``PchipInterpolator`` (the same slopes: Fritsch-Butland, with its
    one-sided end slopes) for inputs within the points' range. Here so that
    every worker process does not import ``scipy.interpolate`` (~0.1 s).

    :param x: (n,) increasing abscissae, n >= 2
    :param y: (n,) values
    """

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        h = np.diff(self.x)
        m = np.diff(self.y) / h
        d = np.zeros_like(self.y)
        if len(m) == 1:
            d[:] = m[0]
        else:
            # Interior: weighted harmonic mean of the neighbouring secants,
            # zero at a local extremum (keeps the curve monotone).
            flat = (np.sign(m[1:]) != np.sign(m[:-1])) | (m[1:] == 0) | (m[:-1] == 0)
            w1, w2 = 2.0 * h[1:] + h[:-1], h[1:] + 2.0 * h[:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = (w1 / m[:-1] + w2 / m[1:]) / (w1 + w2)
                d[1:-1] = np.where(flat, 0.0, 1.0 / mean)
            d[0] = _pchip_end(h[0], h[1], m[0], m[1])
            d[-1] = _pchip_end(h[-1], h[-2], m[-1], m[-2])
        self.slopes = d

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """:returns: the curve at *x* (within the points' range)"""
        x = np.asarray(x, dtype=np.float64)
        k = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, len(self.x) - 2)
        h = self.x[k + 1] - self.x[k]
        t = (x - self.x[k]) / h
        t2, t3 = t * t, t * t * t
        return (
            (2.0 * t3 - 3.0 * t2 + 1.0) * self.y[k]
            + (t3 - 2.0 * t2 + t) * h * self.slopes[k]
            + (3.0 * t2 - 2.0 * t3) * self.y[k + 1]
            + (t3 - t2) * h * self.slopes[k + 1]
        )


def _pchip_end(h0: float, h1: float, m0: float, m1: float) -> float:
    """One-sided three-point slope at an end, kept monotone (scipy's)."""
    d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if np.sign(d) != np.sign(m0):
        return 0.0
    if np.sign(m0) != np.sign(m1) and abs(d) > 3.0 * abs(m0):
        return 3.0 * m0
    return float(d)


def face_grid(face: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """:returns: ``face_dirs`` over the grid a x b, rows along b: in the
    native library when it is built (one tangent per row and column)"""
    native = native_library()
    if native is not None:
        return native.face_grid(face, a, b)
    ga, gb = np.meshgrid(a, b)
    return face_dirs(face, ga, gb)


def _catmull_rom_weights(
    coords: np.ndarray, step: float
) -> tuple[np.ndarray, np.ndarray]:
    """Separable Catmull-Rom weights onto a lattice of multiples of *step*.

    Interpolates exactly at the nodes, so a coarse chunk whose vertices sit on
    the lattice gets the node values.

    :param coords: (n,) sorted sample coordinates
    :param step: lattice spacing
    :returns: (n, m) weights and the (m,) lattice coordinates they apply to
    """
    first = np.floor(coords[0] / step) - 1.0
    last = np.floor(coords[-1] / step) + 2.0
    lattice = step * np.arange(first, last + 1.0)
    u = coords / step - first
    cell = np.floor(u).astype(np.intp)
    t = u - cell
    t2, t3 = t * t, t * t * t
    weights = np.zeros((len(coords), len(lattice)))
    rows = np.arange(len(coords))
    weights[rows, cell - 1] = 0.5 * (-t + 2.0 * t2 - t3)
    weights[rows, cell] = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    weights[rows, cell + 1] = 0.5 * (t + 4.0 * t2 - 3.0 * t3)
    weights[rows, cell + 2] = 0.5 * (-t2 + t3)
    return weights, lattice


@functools.lru_cache(maxsize=16)
def _sea_bias(spec: PlanetSpec) -> float:
    """The continental offset putting ``ocean_fraction`` of the sphere underwater.

    :param spec: the planet (its own sea_bias is ignored)
    :returns: the bias to subtract from the continental field
    """
    rng = np.random.default_rng(spec.seed)
    dirs = rng.normal(size=(_SEA_BIAS_SAMPLES, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    unbiased = Planet.__new__(Planet)
    unbiased.spec = spec
    unbiased.elevation, unbiased.climate = scaled_params(spec)
    # The continental field alone (the low band's other fields cost as much)
    _, _, continent, _ = unbiased._continental(dirs)
    return float(np.quantile(continent, spec.elevation.ocean_fraction))
