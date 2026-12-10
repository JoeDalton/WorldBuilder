"""
The weather over a planet: how much of the sky is cloud, by direction and
by genus, at a time.

The weather is synoptic (:mod:`synoptic`): jets meandering as Rossby waves,
lows with their fronts, highs, cut-off lows and tropical cyclones, each an
analytic object on a closed-form track, so the weather at any
:attr:`WeatherSpec.time_s` is a pure function of the spec. Its cube map
(:func:`synoptic_cube`) holds, per direction:

1. the **convective** continuum's coverage (the share of the slab's columns
   holding cloud), its **depth** (humilis to cumulonimbus) and the anvils'
   **shelf**: a fair-weather background from the climate (the wet tropics,
   the storm tracks, the planet's humidity, deserts cleared, the sea, slopes
   facing the wind lifting cloud, a mesoscale texture curled round the
   systems), with the cold fronts' cumulonimbus lines, the cold air's open
   cells, the tropical cyclones' eyewalls and bands, air-mass convection;
2. every other genus's coverage (:data:`synoptic.rules.LAYERS`): the warm
   fronts' cirrus, cirrostratus, altostratus and nimbostratus, the warm
   sectors' stratus and stratocumulus, the highs' stratocumulus decks and
   fog (:mod:`synoptic.rules`).

Highs, eyes and dry slots clear what lies under them.

The cirrus above (the march's high layer, :mod:`genera`) has a weather of
its own, from the same systems: an **upper wind** (the meandering jets,
swirled round the systems: :func:`upper_stream`), whose stream function
sets the direction of its fibres, and a cube map of its **cover**
(:func:`cirrus_cover_map`): along the jets, over the wet tropics (anvils),
and the systems' own cirrus.

The clouds never see coverage directly: :func:`shift_table` turns it into the
fbm shift that gives that coverage, exactly, from the field's sorted column
peaks over the planet (:func:`noise.sphere_column_peaks` is the inverse of
the coverage function).
The GPU texture holds both (r = coverage for the far deck, g = the shift for
the density), so the near field and the far deck agree by construction.

Pure numpy, deterministic and picklable: the cloud workers rebuild the same
map from a :class:`WeatherSpec` (cached per process).
"""

from __future__ import annotations

import functools
import math
import zlib
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import numpy as np
from panda3d.core import SamplerState, Texture

from world_builder.clouds.synoptic.fields import wind as surface_wind
from world_builder.clouds.synoptic.jets import across_axis, system_rows
from world_builder.clouds.synoptic.jets import upper_stream as jets_upper_stream
from world_builder.clouds.synoptic.presets import thunderstorm_boost
from world_builder.clouds.synoptic.rules import (
    LAYERS,
    TC_REACH,
    GenusFields,
    apply_systems,
    instability,
    swirled,
    zonal_cover,
)
from world_builder.clouds.synoptic.state import synoptic_state
from world_builder.clouds.synoptic.systems import Kind, intensity, position
from world_builder.sky.starfield import (
    CUBE_FACES,
    cube_directions,
    directions_to_texels,
    padded_cube_directions,
)
from world_builder.terrain.chart import dirs_from_latlon, latlon
from world_builder.terrain.noise import fbm
from world_builder.terrain.planet import (
    Planet,
    PlanetSpec,
    scaled_params,
)
from world_builder.utils import run_all

#: Texels per face edge of the weather cube map (~3.7 km on a 600 km planet).
WEATHER_SIZE = 256
#: Texels per face edge the planet's climate is sampled at, then upsampled.
CLIMATE_SIZE = 64
#: Coverages the shift table is tabulated at, evenly over [0, 1].
SHIFT_TABLE_SIZE = 256
#: Texels per face edge of the cirrus cover map (~7 km on a 600 km planet):
#: the cover follows the weather systems; the fibres come from the noise.
CIRRUS_SIZE = 128
#: Latitudes the upper wind's stream function is tabulated at, pole to pole.
STREAM_TABLE_SIZE = 1024

_SEED_MESO = 401
_SEED_CIRRUS = 419
_SEED_STORM = 431


def derived_seed(planet_seed: int, part: str) -> int:
    """A part's seed (the weather's, the clouds' noise) from its planet's, when
    a world file leaves it null: one seed makes a different planet, its
    weather and clouds with it.

    :param part: ``"weather"`` or ``"clouds"`` (any text: a different seed)
    :returns: a non-negative 31-bit seed
    """
    return zlib.crc32(f"{planet_seed}:{part}".encode()) & 0x7FFFFFFF


@dataclass(frozen=True)
class WeatherSpec:
    """Everything that defines a planet's weather; frozen and picklable.

    The weather's scales (the systems' sizes, the belts' latitudes, the
    jets) follow the planet's radius and rotation (:class:`synoptic.Scales`).
    Lengths here are for a :data:`terrain.planet.REFERENCE_RADIUS_M` planet
    and follow its feature scale. Coverages are shares of the sky in [0, 1].

    :ivar planet: the planet whose climate and terrain the weather follows
    :ivar seed: the jets, the weather systems and the mesoscale texture
    :ivar time_s: the time the weather is evaluated at, seconds: the
        systems move and live on closed-form tracks (:mod:`synoptic`), so
        any time is as cheap as any other
    :ivar systems: False for a weather without systems (no lows, highs or
        tropical cyclones: the climate's background alone)
    :ivar pins: local presets (:class:`synoptic.presets.WeatherPin`) pinned
        at coordinates at :attr:`time_s`; the systems form round them
    :ivar zonal: (|latitude| degrees, coverage) control points of the
        fair-weather background, or None for the planet's own
        (:func:`synoptic.rules.zonal_cover`)
    :ivar season_deg: degrees north the equatorial band is moved (it follows
        the sun)
    :ivar meso_wavelength_m: the mesoscale texture's largest feature, metres,
        on any planet: mesoscale cloud organisation (cell clusters, streets,
        the gaps between decks) is 10-200 km whatever the planet's size
        (scaled by the planet's feature scale, it was 1700 km on Earth, and
        its clouds drew as broad brushes from orbit)
    :ivar meso_strength: its amplitude, in coverage
    :ivar dry_floor: what the background is multiplied by with no humidity
    :ivar desert_clearing: share of the cover hot, dry land loses
    :ivar maritime: cover added over the sea
    :ivar orographic: cover added on a steep windward slope of humid land
        (taken in the lee)
    :ivar orographic_slope: the slope along the wind that gives 76 % of it
    :ivar climate_wavelength_m: the shortest relief and climate features the
        weather follows, metres (the mountain ranges, not single peaks)
    :ivar jets: (|latitude| degrees, eastward wind) control points of a
        zonal upper wind replacing the meandering jets, the fastest 1, or
        None for the planet's own (:mod:`synoptic.jets`)
    :ivar jet_vortex: the systems' upper wind at its fastest, relative to
        the fastest jet's (the cirrus fibres bend around them)
    :ivar cirrus_zonal: (|latitude| degrees, cover) control points of the
        cirrus's background, or None for the planet's own: anvils over the
        wet tropics, streaks along the jets
    :ivar cirrus_shield: the share of the systems' own cirrus (the warm
        fronts' shields, the tropical cyclones' outflow) the cirrus keep
    :ivar cirrus_meso: amplitude of the cirrus cover's mesoscale texture
    :ivar cloud_amount: the fair-weather background's bias before its
        contrast (:func:`contrast`, :data:`CLOUD_EDGE`): positive cloudier,
        negative clearer (+-0.1 moves the planet's cloud cover about +-10
        points); the systems' clouds are theirs
    :ivar cloud_contrast: the half-width of the background's threshold
        (:func:`contrast`): small, clear skies and cloud decks with sharp
        edges; large, a softer, more uniform cover
    :ivar cirrus_amount: the cirrus background's bias, as
        :attr:`cloud_amount` (:data:`CIRRUS_EDGE`)
    """

    planet: PlanetSpec
    seed: int = 11
    time_s: float = 0.0
    systems: bool = True
    pins: tuple = ()
    zonal: tuple | None = None
    season_deg: float = 0.0
    meso_wavelength_m: float = 160e3
    meso_strength: float = 0.4
    dry_floor: float = 0.12
    desert_clearing: float = 0.6
    maritime: float = 0.08
    orographic: float = 0.3
    orographic_slope: float = 0.03
    climate_wavelength_m: float = 60e3
    jets: tuple | None = None
    jet_vortex: float = 0.8
    cirrus_zonal: tuple | None = None
    cirrus_shield: float = 1.0
    cirrus_meso: float = 0.3
    cloud_amount: float = 0.0
    cloud_contrast: float = 0.10
    cirrus_amount: float = 0.0


# ── Cube maps ──────────────────────────────────────────────────────────────────


def sample_cube(cube: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Bilinear lookup in a cube map, as the GPU filters within a face.

    Texel centres read their texel; at a face's edge it clamps (the GPU may
    blend across the seam there: only within half a texel of it).

    :param cube: (6, n, n, ...) [face, row (t), column (s)], the layout of
        :func:`sky.starfield.cube_directions`
    :param dirs: (..., 3) directions (any length)
    :returns: (...) or (..., channels)
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    shape = dirs.shape[:-1]
    size = cube.shape[1]
    face, row, column = directions_to_texels(dirs.reshape(-1, 3), size)
    y = np.clip(row - 0.5, 0.0, size - 1.0)
    x = np.clip(column - 0.5, 0.0, size - 1.0)
    y0 = np.minimum(np.floor(y).astype(np.int64), size - 2)
    x0 = np.minimum(np.floor(x).astype(np.int64), size - 2)
    ty, tx = y - y0, x - x0
    if cube.ndim == 4:
        ty, tx = ty[:, None], tx[:, None]
    c00 = cube[face, y0, x0]
    c01 = cube[face, y0, x0 + 1]
    c10 = cube[face, y0 + 1, x0]
    c11 = cube[face, y0 + 1, x0 + 1]
    top = c00 + (c01 - c00) * tx
    bottom = c10 + (c11 - c10) * tx
    value = top + (bottom - top) * ty
    return value.reshape(shape + cube.shape[3:])


def _bspline_weights(t: np.ndarray) -> np.ndarray:
    """The cubic B-spline's four weights at fractions *t*: (..., 4)."""
    t2, t3 = t * t, t * t * t
    return np.stack(
        [
            (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0,
            (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
            (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
            t3 / 6.0,
        ],
        axis=-1,
    )


def sample_cube_smooth(cube: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """A cube map through a cubic B-spline over its texels, as
    cloud_field.glsl's ``cubeBSpline`` reads the convective weather: 4 x 4
    texels about each point, clamped to its face (the GPU's taps past its
    edge read the next face: they differ within two texels of a seam).

    :param cube: (6, n, n, ...) as :func:`sample_cube`'s
    :param dirs: (..., 3) directions (any length)
    :returns: (...) or (..., channels)
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    shape = dirs.shape[:-1]
    size = cube.shape[1]
    face, row, column = directions_to_texels(dirs.reshape(-1, 3), size)
    y, x = row - 0.5, column - 0.5
    y0, x0 = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    wy, wx = _bspline_weights(np.stack((y - y0, x - x0)))
    # The 4 x 4 texels at once (clamped to the face), each tap's weight the
    # product of its row's and its column's; summed tap by tap in the same
    # order (rows, then columns), so the same sums to the last bit
    rows = np.clip(y0[:, None] + _TAPS, 0, size - 1)
    columns = np.clip(x0[:, None] + _TAPS, 0, size - 1)
    taps = cube[face[:, None, None], rows[:, :, None], columns[:, None, :]]
    weights = wy[:, :, None] * wx[:, None, :]
    if cube.ndim == 4:
        weights = weights[..., None]
    terms = (weights * taps).reshape((len(face), 16) + cube.shape[3:])
    # 0 + t0 + t1 + ... one after the other (accumulate is sequential; a sum
    # would add pairwise, not to the same last bit)
    terms = np.concatenate((np.zeros_like(terms[:, :1]), terms), axis=1)
    value = np.add.accumulate(terms, axis=1)[:, -1]
    return value.reshape(shape + cube.shape[3:])


#: The B-spline's taps about a texel: one before, it, two after
_TAPS = np.arange(-1, 3)


def _padded_bilinear(cube: np.ndarray, face, row, column) -> np.ndarray:
    size = cube.shape[1] - 2
    y = np.clip(row + 0.5, 0.0, size + 1.0)
    x = np.clip(column + 0.5, 0.0, size + 1.0)
    y0 = np.minimum(np.floor(y).astype(np.int64), size)
    x0 = np.minimum(np.floor(x).astype(np.int64), size)
    ty, tx = y - y0, x - x0
    if cube.ndim == 4:
        ty, tx = ty[:, None], tx[:, None]
    top = cube[face, y0, x0] + (cube[face, y0, x0 + 1] - cube[face, y0, x0]) * tx
    bottom = (
        cube[face, y0 + 1, x0]
        + (cube[face, y0 + 1, x0 + 1] - cube[face, y0 + 1, x0]) * tx
    )
    return top + (bottom - top) * ty


def sample_padded_cube(cube: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Bilinear lookup in a padded cube map (built on
    :func:`sky.starfield.padded_cube_directions`), continuous across the
    faces' seams: within a texel of an edge, the neighbouring face's own
    lookup (its border texels reach past the seam) is blended in, half and
    half at the edge itself. (Each face's grid interpolates the field a
    little differently: alone, the two sides disagreed at the edge, and a
    sharp threshold downstream drew the seam as a line.)

    :param cube: (6, n + 2, n + 2, ...)
    :param dirs: (..., 3) directions (any length)
    :returns: (...) or (..., channels)
    """
    dirs = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    shape = np.asarray(dirs).shape[:-1]
    size = cube.shape[1] - 2
    face, row, column = directions_to_texels(dirs, size)
    value = _padded_bilinear(cube, face, row, column)
    # Texels from the nearest edge (0 on it).
    edge = np.minimum(np.minimum(row, size - row), np.minimum(column, size - column))
    near = edge < 1.0
    if np.any(near):
        d = dirs[near]
        magnitude = np.abs(d)
        major = np.argmax(magnitude, axis=1)
        rows = np.arange(len(d))
        magnitude[rows, major] = -1.0
        second = np.argmax(magnitude, axis=1)
        face2 = 2 * second + (d[rows, second] < 0.0)
        along = np.abs(d[rows, second])
        s_axis = CUBE_FACES[face2, 1]
        t_axis = CUBE_FACES[face2, 2]
        sc = np.einsum("ij,ij->i", d, s_axis) / along
        tc = np.einsum("ij,ij->i", d, t_axis) / along
        other = _padded_bilinear(
            cube, face2, (tc + 1.0) * 0.5 * size, (sc + 1.0) * 0.5 * size
        )
        weight = 0.5 * (1.0 - edge[near])
        if cube.ndim == 4:
            weight = weight[:, None]
        value[near] = value[near] + (other - value[near]) * weight
    return value.reshape(tuple(shape) + cube.shape[3:])


def build_weather_texture(cube: np.ndarray) -> Texture:
    """The (6, n, n, 2) weather (coverage, shift) as an RG32F cube map, or a
    (6, n, n, 3) one with the convective depth too, or (6, n, n, 4) with the
    anvil shelf's shift too (:mod:`genera`) as an RGBA32F one, linearly
    filtered (:func:`sample_cube` is its CPU copy)."""
    return run_all(weather_texture_pages(cube))


def weather_texture_pages(cube: np.ndarray) -> Generator[None, None, Texture]:
    """:func:`build_weather_texture` a band of rows at a time
    (:func:`_fill_pages`): yields after each, returns the texture."""
    size = cube.shape[1]
    tex = Texture("cloud_weather")
    if cube.shape[-1] == 2:
        tex.setup_cube_map(size, Texture.T_float, Texture.F_rg32)
    else:
        tex.setup_cube_map(size, Texture.T_float, Texture.F_rgba32)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    # Pages in face order, rows bottom-up = t up, as the star field's.
    yield from _fill_pages(tex, cube)
    return tex


def build_coverage_texture(cube: np.ndarray) -> Texture:
    """A (6, n, n, 4) coverage cube (:func:`genera.coverage_cube`) as an
    RGBA16F cube map, linearly filtered: each channel one genus's coverage."""
    return run_all(coverage_texture_pages(cube))


def coverage_texture_pages(cube: np.ndarray) -> Generator[None, None, Texture]:
    """:func:`build_coverage_texture` a band of rows at a time
    (:func:`_fill_pages`): yields after each, returns the texture (a
    512-texel cube took ~40 ms whole)."""
    size = cube.shape[1]
    tex = Texture("cloud_genus_coverage")
    tex.setup_cube_map(size, Texture.T_float, Texture.F_rgba16)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    yield from _fill_pages(tex, cube)
    return tex


def build_high_wind_texture(cube: np.ndarray) -> Texture:
    """The upper wind (:func:`genera.high_wind_cube`: the wind, its stream
    function) as an RGBA32F 2D texture array, a layer per cube face, rows
    t up (``highWind``). Not a cube map: its hardware filter weighs the
    texels in 8 bits, which stepped the stream function by about 30 m; the
    shader blends four texels in float (``highWindAt``, as
    :func:`sample_cube`). 32 bits: the stream function spans hundreds of
    kilometres, and the fibres need it to metres."""
    return run_all(high_wind_texture_pages(cube))


def high_wind_texture_pages(cube: np.ndarray) -> Generator[None, None, Texture]:
    """:func:`build_high_wind_texture` a band of rows at a time
    (:func:`_fill_pages`): yields after each, returns the texture."""
    size = cube.shape[1]
    tex = Texture("cloud_high_wind")
    tex.setup_2d_texture_array(size, size, 6, Texture.T_float, Texture.F_rgba32)
    tex.set_magfilter(SamplerState.FT_nearest)
    tex.set_minfilter(SamplerState.FT_nearest)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    yield from _fill_pages(tex, cube)
    return tex


#: Bytes of texture :func:`_fill_pages` writes between two yields (a face of
#: a 1024 RGBA32F cube is 16 MB: ~12 ms in one)
FILL_BAND_BYTES = 2 << 20


def _fill_pages(tex: Texture, pages: np.ndarray) -> Generator[None, None, None]:
    """Write (pages, n, n, c) floats into *tex*'s float RAM image (RG for 2
    channels, else RGBA: missing channels 0) a band of rows of a page (a
    cube face, an array layer) at a time, :data:`FILL_BAND_BYTES` or so,
    yielding after each. Panda keeps an RGBA texture's RAM image as BGRA."""
    tex.make_ram_image()
    image = np.frombuffer(memoryview(tex.modify_ram_image()), dtype=np.float32)
    channels = 2 if pages.shape[-1] == 2 else 4
    image = image.reshape(pages.shape[:-1] + (channels,))
    row_bytes = image.shape[2] * channels * 4
    rows = max(1, FILL_BAND_BYTES // row_bytes)
    for page in range(pages.shape[0]):
        for top in range(0, image.shape[1], rows):
            band = slice(top, top + rows)
            if channels == 2:
                image[page, band] = pages[page, band]
            else:
                out = image[page, band]
                out[...] = 0.0
                for rgba, bgra in ((0, 2), (1, 1), (2, 0), (3, 3)):
                    if rgba < pages.shape[-1]:
                        out[..., bgra] = pages[page, band][..., rgba]
            yield


def build_shift_texture(tables: list) -> Texture:
    """The genera's coverage-to-shift tables (:func:`shift_table`) as one
    R32F texture, a row each (``genusShift``: x the coverage, linearly
    filtered as :func:`coverage_to_shift` interpolates; y the genus's row,
    read at its centre), :data:`noise.MAX_GENERA` rows, unused ones 0."""
    from world_builder.clouds.noise import MAX_GENERA

    rows = np.zeros((MAX_GENERA, SHIFT_TABLE_SIZE), dtype=np.float32)
    for row, table in enumerate(tables):
        rows[row] = np.asarray(table, dtype=np.float32)
    tex = Texture("cloud_genus_shift")
    tex.setup_2d_texture(SHIFT_TABLE_SIZE, MAX_GENERA, Texture.T_float, Texture.F_r32)
    tex.set_ram_image(rows.tobytes())
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex


# ── Coverage to the field's shift ──────────────────────────────────────────────


def shift_table(
    peaks: np.ndarray, threshold_lo: float, size: int = SHIFT_TABLE_SIZE
) -> np.ndarray:
    """The fbm shift giving each coverage, ``c = i / (size - 1)``.

    A column holds cloud when its peak plus the shift clears the threshold,
    so the shift for coverage c puts the (1 - c) quantile of the peaks on it:
    ``shift(c) = threshold_lo - quantile(peaks, 1 - c)``. The ends go a hair
    past the extreme peaks, so 0 is clear and 1 is overcast.

    :param peaks: :func:`noise.sphere_column_peaks`, sorted
    :param threshold_lo: the field's resolved threshold (lower edge)
    :returns: (size,) float64, increasing
    """
    coverage = np.linspace(0.0, 1.0, size)
    quantile = np.quantile(peaks, 1.0 - coverage)
    shift = threshold_lo - quantile
    margin = 1e-4
    shift[0] -= margin
    shift[-1] += margin
    return shift


def coverage_to_shift(coverage: np.ndarray, table: np.ndarray) -> np.ndarray:
    """:returns: the shift for each *coverage*, linear between table entries"""
    return np.interp(coverage, np.linspace(0.0, 1.0, len(table)), table)


# ── The climate ──────────────────────────────────────────────────────────────


def _feature_scale(spec: WeatherSpec) -> float:
    return scaled_params(spec.planet)[0].planetary_feature_scale


def _wind_east(lat: np.ndarray) -> np.ndarray:
    """Prevailing wind toward the east (+1) or west (-1) by latitude: the
    easterly trades, the westerlies, the polar easterlies (when no wind is
    given)."""
    return np.interp(np.abs(lat), [0, 25, 35, 55, 65, 90], [-1, -1, 1, 1, -1, -1])


def orographic(
    dirs: np.ndarray,
    elevation_at,
    spec: WeatherSpec,
    step: float,
    wind: np.ndarray | None = None,
) -> np.ndarray:
    """Cover from the terrain lifting the wind: more on windward slopes,
    less in the lee.

    :param dirs: (N, 3) unit directions
    :param elevation_at: ``(N, 3) dirs -> (N,)`` metres above sea level
    :param spec: the weather (its orographic gain and slope)
    :param step: metres upwind the slope is measured over
    :param wind: (N, 2) the surface wind (east, north), any speed; None for
        the prevailing wind by latitude
    :returns: (N,) coverage to add (negative in the lee)
    """
    lat, _ = latlon(dirs)
    pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(pole, dirs)
    east /= np.maximum(np.linalg.norm(east, axis=1, keepdims=True), 1e-9)
    if wind is None:
        along = east * _wind_east(lat)[:, None]
    else:
        north = np.cross(dirs, east)
        along = east * wind[:, :1] + north * wind[:, 1:]
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    upwind = dirs - along * (step / spec.planet.radius_m)
    upwind /= np.linalg.norm(upwind, axis=1, keepdims=True)
    # Positive where the ground rises along the wind: the air is lifted.
    slope = (elevation_at(dirs) - elevation_at(upwind)) / step
    return spec.orographic * np.tanh(slope / spec.orographic_slope)


def _wetness(humidity) -> np.ndarray:
    wet = np.clip((humidity - 0.05) / 0.5, 0.0, 1.0)
    return wet * wet * (3.0 - 2.0 * wet)


def climate_factor(
    spec: WeatherSpec, temperature: np.ndarray, humidity: np.ndarray
) -> np.ndarray:
    """What the background cover is multiplied by: humidity, and hot dry
    land cleared (deserts stay clear).

    :param temperature: degrees Celsius, as :meth:`terrain.planet.Planet.sample_dirs`
    :param humidity: in [0, 1], likewise
    """
    moist = spec.dry_floor + (1.0 - spec.dry_floor) * _wetness(humidity)
    hot = np.clip((temperature - 22.0) / 12.0, 0.0, 1.0)
    dry = 1.0 - np.clip((humidity - 0.2) / 0.35, 0.0, 1.0)
    return moist * (1.0 - spec.desert_clearing * hot * dry)


def _sampler(spec, planet):
    """:returns: ``dirs -> (elevation, temperature, humidity)`` band-limited
    to the climate wavelength, and the orographic slope step, metres"""
    scale = _feature_scale(spec)
    wavelength = spec.climate_wavelength_m * scale

    def sample(dirs):
        return planet.sample_dirs(dirs, min_wavelength=wavelength)

    return sample, 0.4 * wavelength


def _climate(spec, planet, dirs):
    """:returns: elevation, temperature, humidity and orographic cover (the
    terrain lifting the systems' surface wind)"""
    sample, step = _sampler(spec, planet)
    elevation, temperature, humidity = sample(dirs)
    wind = None
    if spec.systems:
        state = synoptic_state(spec)
        wind = surface_wind(dirs, state.systems, state.scales, state.t)
    lift = orographic(dirs, lambda d: sample(d)[0], spec, step, wind)
    return elevation, temperature, humidity, lift * _wetness(humidity)


def _climate_direct(spec, planet):
    return lambda dirs: _climate(spec, planet, dirs)


def _climate_gridded(spec, planet):
    """The climate on a coarse cube grid, bilinear in between, seamless
    across the faces' edges (a padded grid: clamped to each face's own edge,
    the climate jumped there, and the cover's sharp edge drew the seam as a
    line through the clouds)."""
    n = CLIMATE_SIZE + 2
    grid = padded_cube_directions(CLIMATE_SIZE).reshape(-1, 3)
    elevation, temperature, humidity, lift = _climate(spec, planet, grid)
    fields = np.stack([elevation, temperature, humidity, lift], axis=-1).reshape(
        6, n, n, 4
    )

    def climate(dirs):
        return tuple(sample_padded_cube(fields, dirs).T)

    return climate


# ── The genera ────────────────────────────────────────────────────────────────

#: How much the mesoscale texture modulates the systems' layers, relative to
#: its share of the cumulus's coverage.
LAYER_TEXTURE = 2.0
#: How far past a tropical cyclone's reach :func:`storm_texels` takes the
#: texels (its outflow arms reach 1.3 times it).
STORM_TEXEL_REACH = 1.35
#: A tropical cyclone's bands' own texture's typical spread, which maps it
#: to about [-1, 1] (:func:`synoptic.rules.tropical_structure`; its
#: wavelength is the storm's). Read unswirled: the swirled coordinates wind
#: tight near the eye, and the texture's stripes across the bands cut them
#: into teeth.
STORM_TEXTURE_SPREAD = 0.5
#: A THUNDERSTORMS pin's cluster's cover at its centre.
THUNDERSTORM_COVER = 0.7
#: The channels of :func:`synoptic_cube`.
SYNOPTIC_CHANNELS = ("convective", "depth", "shelf") + LAYERS


def _background_zonal(spec: WeatherSpec, lat: np.ndarray) -> np.ndarray:
    if spec.zonal is not None:
        points = np.array(spec.zonal, dtype=np.float64)
        return np.interp(np.abs(lat - spec.season_deg), points[:, 0], points[:, 1])
    return zonal_cover(lat, synoptic_state(spec).scales, itcz=spec.season_deg)


#: The fair-weather background's threshold (:func:`contrast`): where its
#: humidity, latitude, sea and mesoscale texture sum past it the sky is
#: cloudy, under it clear. Tuned on the Earth-scale planet to observed cloud
#: fractions (scripts/weather_report.py: a U-shaped distribution, clear
#: subtropics).
CLOUD_EDGE = 0.30
#: The cirrus background's (:func:`_cirrus_compose`), and its floor.
CIRRUS_EDGE = 0.35
CIRRUS_FLOOR = 0.02


def contrast(value: np.ndarray, edge: float, width: float) -> np.ndarray:
    """A cover from a background *value*: ``smoothstep(edge - width, edge +
    width)``, so the sky is clear or cloudy over most of the planet, not a
    thin cover everywhere (the mesoscale texture draws the boundaries).
    *width* 0: a hard step."""
    value = np.asarray(value, dtype=np.float64)
    if width <= 0.0:
        return (value >= edge).astype(np.float64)
    t = np.clip((value - (edge - width)) / (2.0 * width), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def genus_fields(
    spec: WeatherSpec, dirs: np.ndarray, planet: Planet, climate
) -> GenusFields:
    """The genera at *dirs* (:mod:`synoptic.rules`): the climate's
    background of fair-weather cumulus and air-mass convection, with the
    systems drawn over it.

    :param climate: ``dirs -> (elevation, temperature, humidity, lift)``
    """
    state = synoptic_state(spec)
    radius = spec.planet.radius_m
    lat, _ = latlon(dirs)
    elevation, temperature, humidity, lift = climate(dirs)
    sea = np.zeros(len(dirs))
    if spec.planet.has_ocean:
        sea = np.clip(-elevation / 200.0, 0.0, 1.0)
    base = _background_zonal(spec, lat) * climate_factor(spec, temperature, humidity)
    base = base + lift + spec.maritime * sea
    warped = swirled(dirs, state.systems, state.scales, state.t)
    meso = fbm(
        warped * radius,
        spec.meso_wavelength_m,
        3,
        spec.seed * 1000 + _SEED_MESO,
    )
    base = base + spec.meso_strength * meso + spec.cloud_amount
    base = contrast(base, CLOUD_EDGE, spec.cloud_contrast)
    cluster = thunderstorm_boost(spec, state.scales, dirs)
    unstable = np.maximum(instability(humidity, temperature), cluster)
    tropics = 0.5 + 0.5 * np.exp(-(((lat - spec.season_deg) / 6.0) ** 2))
    base = 1.0 - (1.0 - base) * (1.0 - 0.4 * unstable * tropics)
    base = 1.0 - (1.0 - base) * (1.0 - THUNDERSTORM_COVER * cluster)
    out = apply_systems(
        dirs,
        state.systems,
        state.scales,
        state.t,
        base=base,
        sea=sea,
        temperature=temperature,
        elevation=elevation,
        depth=unstable,
        texture=lambda idx, wavelength: (
            fbm(dirs[idx] * radius, wavelength, 2, spec.seed * 1000 + _SEED_STORM)
            / STORM_TEXTURE_SPREAD
        ),
    )
    # The systems' layers carry the mesoscale texture too: decks and shields
    # break up as the cumulus do, with no stencilled edges.
    # Not a tropical cyclone's own: its canopy is drawn whole.
    texture = np.clip(1.0 + LAYER_TEXTURE * spec.meso_strength * meso, 0.0, 2.0)
    if out.storm is not None:
        texture = 1.0 + (texture - 1.0) * (1.0 - out.storm)
    for genus, cover in out.layers.items():
        out.layers[genus] = np.clip(cover * texture, 0.0, 1.0)
    return out


def coverage_at(
    spec: WeatherSpec, dirs: np.ndarray, planet: Planet | None = None
) -> np.ndarray:
    """The weather's convective coverage at arbitrary directions (no cube
    map). The climate is sampled directly here; :func:`synoptic_cube`
    samples it on a coarse grid and upsamples, which is what makes the map
    cheap.

    :param dirs: (N, 3) unit directions
    :param planet: the evaluated planet (built from the spec if None)
    :returns: (N,) in [0, 1]
    """
    planet = planet or Planet(spec.planet)
    return genus_fields(spec, dirs, planet, _climate_direct(spec, planet)).convective


def synoptic_cube(spec: WeatherSpec, size: int = WEATHER_SIZE) -> np.ndarray:
    """The weather's genera as a cube map (cached per process).

    :returns: (6, size, size, len(:data:`SYNOPTIC_CHANNELS`)) float32, the
        layout of :func:`sky.starfield.cube_directions`
    """
    return _synoptic_cube(spec, int(size))


@functools.cache
def _synoptic_cube(spec: WeatherSpec, size: int) -> np.ndarray:
    planet = Planet(spec.planet)
    dirs = cube_directions(size).reshape(-1, 3)
    climate = _climate_gridded(spec, planet)
    out = genus_fields(spec, dirs, planet, climate)
    channels = [out.convective, out.depth, out.shelf] + [out.layers[g] for g in LAYERS]
    values = np.stack(channels, axis=-1)
    # A tropical cyclone's pattern prefiltered to the texels (synoptic_channels)
    idx = storm_texels(spec, dirs)
    if len(idx):
        values[idx] = _storm_channels(
            spec, dirs[idx], SYNOPTIC_CHANNELS, texel_footprint(size), planet, climate
        )
    cube = values.reshape(6, size, size, len(channels))
    return cube.astype(np.float32)


@functools.cache
def _gridded_climate(spec: WeatherSpec):
    """:func:`_climate_gridded` of *spec*'s planet (cached per process)."""
    return _climate_gridded(spec, Planet(spec.planet))


def storm_texels(spec: WeatherSpec, dirs: np.ndarray) -> np.ndarray:
    """The indices of *dirs* within a tropical cyclone's pattern (its
    :data:`synoptic.rules.TC_REACH`, the outflow arms past it), where
    :func:`synoptic_channels` evaluates the weather directly.

    :returns: (M,) int indices
    """
    state = synoptic_state(spec)
    near = np.zeros(len(dirs), dtype=bool)
    for obj in state.systems:
        if obj.kind is not Kind.TROPICAL or intensity(obj, state.t) <= 0.0:
            continue
        centre = dirs_from_latlon(*position(obj, state.t))[0]
        angle = STORM_TEXEL_REACH * TC_REACH * obj.radius / spec.planet.radius_m
        near |= dirs @ centre > math.cos(angle)
    return np.nonzero(near)[0]


def texel_footprint(size: int) -> float:
    """A cube map's widest texel, radians: at a face's centre (2 / size; a
    face's corner's are a third as wide). :func:`synoptic_channels`'s
    footprint for maps of *size* texels a face edge."""
    return 2.0 / size


#: The prefilter of a tropical cyclone's pattern (synoptic_channels): a
#: Gaussian of one texel's deviation, sampled STORM_TAPS x STORM_TAPS at
#: half a texel's spacing in the tangent plane.
STORM_TAPS = 5


def _storm_stencil(dirs: np.ndarray, footprint: float) -> tuple:
    """Each of *dirs* and the points round it the prefilter averages.

    :returns: ((N * STORM_TAPS**2, 3) unit directions, point by point;
        (STORM_TAPS**2,) weights summing to 1)
    """
    k = np.arange(STORM_TAPS) - (STORM_TAPS - 1) / 2.0
    a, b = (v.ravel() * 0.5 for v in np.meshgrid(k, k))  # texels
    weights = np.exp(-0.5 * (a * a + b * b))
    weights /= weights.sum()
    east = np.cross([0.0, 0.0, 1.0], dirs)
    polar = np.linalg.norm(east, axis=1) < 1e-9
    east[polar] = np.cross([1.0, 0.0, 0.0], dirs[polar])
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    north = np.cross(dirs, east)
    out = dirs[:, None, :] + footprint * (
        a[None, :, None] * east[:, None, :] + b[None, :, None] * north[:, None, :]
    )
    out /= np.linalg.norm(out, axis=2, keepdims=True)
    return out.reshape(-1, 3), weights


def _storm_channels(
    spec: WeatherSpec,
    dirs: np.ndarray,
    names: tuple,
    footprint: float,
    planet: Any,
    climate: Any,
) -> np.ndarray:
    """The channels *names* evaluated at *dirs* (:func:`genus_fields`),
    averaged over *footprint* (:func:`_storm_stencil`; 0: at each).

    :returns: (N, len(names)) float64
    """
    points, weights = (
        _storm_stencil(dirs, footprint) if footprint > 0.0 else (dirs, np.ones(1))
    )
    fields = genus_fields(spec, points, planet, climate)
    channels = {
        "convective": fields.convective,
        "depth": fields.depth,
        "shelf": fields.shelf,
        **fields.layers,
    }
    values = np.stack([channels[n] for n in names], axis=-1)
    return np.einsum("ntc,t->nc", values.reshape(len(dirs), len(weights), -1), weights)


def synoptic_channels(
    spec: WeatherSpec, dirs: np.ndarray, names: tuple, footprint: float = 0.0
) -> np.ndarray:
    """The weather's genus channels *names* (:data:`SYNOPTIC_CHANNELS`) at
    *dirs*: bilinear from :func:`synoptic_cube`, but evaluated directly
    within a tropical cyclone's pattern (:func:`storm_texels`), whose eye
    and bands are finer than the cube's texels.

    :param footprint: the texels' width the channels are for, radians: the
        pattern averaged over it first (:func:`_storm_stencil`; its edges
        are sharper than a texel, and a bilinear lookup draws an edge that
        sharp as a staircase along the texels). 0: at each point
    :returns: (N, len(names)) float64
    """
    dirs = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    picks = [SYNOPTIC_CHANNELS.index(n) for n in names]
    out = sample_cube(synoptic_cube(spec)[..., picks], dirs).astype(np.float64)
    idx = storm_texels(spec, dirs)
    if len(idx):
        out[idx] = _storm_channels(
            spec, dirs[idx], names, footprint, None, _gridded_climate(spec)
        )
    return out


@functools.cache
def coverage_map(spec: WeatherSpec, size: int = WEATHER_SIZE) -> np.ndarray:
    """The weather's convective coverage as a cube map (cached per process).

    :returns: (6, size, size) float32 in [0, 1], the layout of
        :func:`sky.starfield.cube_directions`
    """
    return np.ascontiguousarray(synoptic_cube(spec, size)[..., 0])


def weather_cube(
    spec: WeatherSpec, table: np.ndarray, size: int = WEATHER_SIZE
) -> np.ndarray:
    """The weather map the clouds draw from (:func:`build_weather_texture`
    uploads it).

    :param table: the field's shift table (:func:`shift_table`)
    :returns: (6, size, size, 2) float32: coverage, and the fbm shift
        giving it
    """
    cover = coverage_map(spec, size)
    shift = coverage_to_shift(cover, np.asarray(table))
    return np.stack([cover, shift.astype(np.float32)], axis=-1)


# ── The cirrus: the upper wind and the cover ─────────────────────────────────


def upper_wind(spec: WeatherSpec, lat: np.ndarray) -> np.ndarray:
    """The zonal-mean upper wind toward the east by latitude, the fastest
    jet's 1: :attr:`WeatherSpec.jets`, or the planet's jets' profiles at
    their mean latitudes (moved north by the season).

    :param lat: latitudes, degrees
    """
    lat = np.asarray(lat, dtype=np.float64)
    if spec.jets is not None:
        points = np.array(spec.jets, dtype=np.float64)
        return np.interp(np.abs(lat - spec.season_deg), points[:, 0], points[:, 1])
    state = synoptic_state(spec)
    top = max(j.speed for j in state.jets)
    out = np.zeros_like(lat)
    for jet in state.jets:
        y = spec.planet.radius_m * np.radians(
            lat - spec.season_deg - jet.hemisphere * jet.lat0
        )
        out = np.maximum(out, jet.speed / top * np.exp(-((y / jet.width) ** 2)))
    return out


def stream_table(spec: WeatherSpec, size: int = STREAM_TABLE_SIZE) -> np.ndarray:
    """The zonal-mean upper wind's stream function at *size* latitudes
    evenly from -90 to 90 degrees, metres: ``psi = -R * integral(u dlat)``,
    so the wind blows along its contours and ``|grad psi|`` is its speed.

    :returns: (size,) float64
    """
    lat = np.linspace(-90.0, 90.0, size)
    u = upper_wind(spec, lat)
    step = math.radians(180.0 / (size - 1))
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * step)])
    return -spec.planet.radius_m * (integral - integral[size // 2])


def stream_vortices(spec: WeatherSpec, planet: Planet | None = None) -> np.ndarray:
    """The weather systems' share of the upper wind's stream function: one
    Gaussian each, ``a * exp(-|d - c|^2 * k)`` over unit directions d, so
    the wind turns around each low (cyclonic), each high and each tropical
    cyclone's outflow (anticyclonic), at most :attr:`WeatherSpec.jet_vortex`
    of the fastest jet's speed (:func:`synoptic.jets.system_rows`).

    :param planet: unused (the systems are the spec's)
    :returns: (N, 5) float64: centre (3), k, a (metres)
    """
    state = synoptic_state(spec)
    return system_rows(state.systems, state.t, spec.planet.radius_m, spec.jet_vortex)


def stream_function(
    table: np.ndarray, vortex_rows: np.ndarray, dirs: np.ndarray
) -> np.ndarray:
    """The zonal-mean upper wind's stream function at *dirs*, with the
    systems' bumps (the meandering jets are :func:`upper_stream`'s).

    :param table: :func:`stream_table`
    :param vortex_rows: :func:`stream_vortices`
    :param dirs: (N, 3) unit directions
    :returns: (N,) metres
    """
    lat, _ = latlon(dirs)
    psi = np.interp(lat, np.linspace(-90.0, 90.0, len(table)), table)
    for cx, cy, cz, k, a in vortex_rows:
        offset = dirs - np.array([cx, cy, cz])
        psi = psi + a * np.exp(-np.einsum("ij,ij->i", offset, offset) * k)
    return psi


def upper_stream(spec: WeatherSpec, dirs: np.ndarray) -> np.ndarray:
    """The upper wind's stream function at *dirs*, metres (the fastest jet's
    speed is 1): the meandering jets swirled round the systems
    (:func:`synoptic.jets.upper_stream`), or the zonal one of
    :attr:`WeatherSpec.jets`. The wind is ``up x grad psi``.

    :param dirs: (N, 3) unit directions
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    if spec.jets is not None:
        return stream_function(stream_table(spec), stream_vortices(spec), dirs)
    state = synoptic_state(spec)
    return jets_upper_stream(state.jets, state.systems, state.t, dirs, spec.jet_vortex)


def _cirrus_zonal(spec: WeatherSpec, dirs: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """The cirrus's background: anvils over the wet tropics, streaks along
    the meandering jets."""
    if spec.cirrus_zonal is not None:
        points = np.array(spec.cirrus_zonal, dtype=np.float64)
        return np.interp(np.abs(lat - spec.season_deg), points[:, 0], points[:, 1])
    state = synoptic_state(spec)
    _, lon = latlon(dirs)
    tropics = np.exp(
        -(((lat - spec.season_deg) / (0.5 * state.scales.hadley_edge)) ** 2)
    )
    streaks = np.zeros_like(lat)
    for jet in state.jets:
        y = across_axis(jet, lat, lon, state.t)
        streaks = np.maximum(streaks, np.exp(-((y / jet.width) ** 2)))
    return CIRRUS_FLOOR + 0.45 * tropics + 0.3 * streaks


#: The weather's genera the cirrus cover takes (:func:`cirrus_cover_map`);
#: its cirrostratus is the high layer's genus of its own
#: (:data:`genera.WEATHER_GENERA`).
CIRRUS_SHEET_GENERA = ("cirrus", "cirrocumulus")


def _cirrus_compose(spec: WeatherSpec, dirs: np.ndarray, planet: Planet, climate):
    radius = spec.planet.radius_m
    lat, _ = latlon(dirs)
    cover = _cirrus_zonal(spec, dirs, lat)
    # Ice cloud high above the ground cares less for its humidity than the
    # cumulus: jet cirrus streams over deserts too.
    _, _, humidity, _ = climate(dirs)
    cover = cover * (0.4 + 0.6 * _wetness(humidity))
    # The systems' own: the jets' streaks ahead of the warm fronts, the
    # tropical cyclones' outflow (their cirrostratus is a genus of its own).
    cube = synoptic_cube(spec)
    pick = [SYNOPTIC_CHANNELS.index(g) for g in CIRRUS_SHEET_GENERA]
    own = spec.cirrus_shield * sample_cube(cube[..., pick], dirs).max(axis=-1)
    cover = 1.0 - (1.0 - np.clip(cover, 0.0, 1.0)) * (1.0 - np.clip(own, 0.0, 1.0))
    state = synoptic_state(spec)
    warped = swirled(dirs, state.systems, state.scales, state.t)
    meso = fbm(
        warped * radius,
        spec.meso_wavelength_m,
        3,
        spec.seed * 1000 + _SEED_CIRRUS,
    )
    return contrast(
        cover + spec.cirrus_meso * meso + spec.cirrus_amount,
        CIRRUS_EDGE,
        spec.cloud_contrast,
    )


@functools.cache
def cirrus_cover_map(spec: WeatherSpec, size: int = CIRRUS_SIZE) -> np.ndarray:
    """The cirrus's cover as a cube map (cached per process): the share of
    the high layer that holds cirrus (:attr:`genera.GeneraSpec.cirrus_weather`).

    :returns: (6, size, size) float32 in [0, 1], the layout of
        :func:`sky.starfield.cube_directions`
    """
    planet = Planet(spec.planet)
    dirs = cube_directions(size).reshape(-1, 3)
    cover = _cirrus_compose(spec, dirs, planet, _climate_gridded(spec, planet))
    return cover.reshape(6, size, size).astype(np.float32)
