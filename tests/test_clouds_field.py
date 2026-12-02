"""
Unit tests for a planet's cloud field (the planet-mode density in
world_builder.clouds.noise, its set-up in world_builder.clouds.field_setup,
the deck in world_builder.clouds.deck, and the weather map in
world_builder.clouds.weather). The shaders need a window (see
scripts/terrain_shots.py); these check calibration and bookkeeping.
"""

from dataclasses import replace

import numpy as np
import pytest

from world_builder.clouds.cloud import PRESETS, CloudType
from world_builder.clouds.field_setup import (
    OctaveBand,
    _noise,
    octave_offset,
)
from world_builder.clouds.noise import (
    DECK_LIGHT_COS_MIN,
    deck_light_table,
    density_on_sphere,
    fbm_sigma,
    sphere_column_peaks,
    sun_optical_depth_on_sphere,
    with_threshold,
)
from world_builder.clouds.synoptic import Scales
from world_builder.clouds.synoptic.state import synoptic_state
from world_builder.clouds.synoptic.systems import Kind, position, stage
from world_builder.clouds.weather import (
    SYNOPTIC_CHANNELS,
    WeatherSpec,
    coverage_map,
    coverage_to_shift,
    orographic,
    sample_cube,
    shift_table,
    synoptic_cube,
    weather_cube,
)
from world_builder.sky.starfield import cube_directions
from world_builder.terrain.chart import TangentFrame, dirs_from_latlon
from world_builder.terrain.cubesphere import face_dirs
from world_builder.terrain.planet import Planet, PlanetSpec
from world_builder.world_file import load_planet

R = 600e3


RAW = replace(PRESETS[CloudType.CUMULUS].field, slab=(2200.0, 1000.0))


@pytest.fixture(scope="module")
def peaks():
    return sphere_column_peaks(_noise(7), RAW, R)


@pytest.fixture(scope="module")
def field(peaks):
    return with_threshold(RAW, peaks, fbm_sigma(_noise(7), RAW))


@pytest.fixture(scope="module")
def table(peaks, field):
    return shift_table(peaks, field.threshold[0])


@pytest.fixture(scope="module")
def weather():
    return WeatherSpec(load_planet("earthlike"))


@pytest.fixture(scope="module")
def cube(weather, table):
    return weather_cube(weather, table)


def _uniform(coverage: float, table: np.ndarray) -> np.ndarray:
    """A weather cube with the same coverage everywhere."""
    cube = np.empty((6, 4, 4, 2), dtype=np.float32)
    cube[..., 0] = coverage
    cube[..., 1] = coverage_to_shift(coverage, table)
    return cube


def _column_coverage(field, weather, octaves=4, columns=6000, levels=32, seed=0):
    """Share of random radial columns through the slab holding any cloud."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(columns, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    base, thickness = field.slab
    heights = R + base + (np.arange(levels) + 0.5) / levels * thickness
    points = dirs[:, None, :] * heights[None, :, None]
    values = density_on_sphere(_noise(7), weather, field, points, R, octaves)
    return float((values > 0.0).any(axis=1).mean())


# ── The cube map ───────────────────────────────────────────────────────────────


def test_cube_sampler_reads_texel_centres():
    """Bilinear with the half-texel offset: a texel centre reads its texel,
    on every face and in the GPU's face layout."""
    rng = np.random.default_rng(1)
    cube = rng.random((6, 8, 8, 2))
    dirs = cube_directions(8)
    for face, row, column in [(0, 2, 5), (3, 7, 0), (5, 4, 4), (2, 0, 7)]:
        value = sample_cube(cube, dirs[face, row, column])
        np.testing.assert_allclose(value, cube[face, row, column], atol=1e-9)
    # Between two centres, halfway.
    mid = dirs[1, 3, 2] + dirs[1, 3, 3]
    np.testing.assert_allclose(
        sample_cube(cube[..., 0], mid), cube[1, 3, 2:4, 0].mean(), atol=0.01
    )


# ── Coverage to shift, and the density ────────────────────────────────────────


@pytest.mark.parametrize("coverage", [0.1, 0.3, 0.6, 0.9])
def test_shift_table_gives_the_coverage(field, table, coverage):
    """The table is the inverse of the coverage function: shifting the field
    by its entry for c puts cloud in a share c of the columns."""
    measured = _column_coverage(field, _uniform(coverage, table))
    assert measured == pytest.approx(coverage, abs=0.03)


def test_shift_table_ends_are_clear_and_overcast(field, table):
    assert _column_coverage(field, _uniform(0.0, table), columns=1500) == 0.0
    assert _column_coverage(field, _uniform(1.0, table), columns=1500) == 1.0


@pytest.mark.parametrize("coverage", [0.15, 0.35, 0.7])
def test_dropping_octaves_keeps_the_coverage(field, peaks, table, coverage):
    """Far shells evaluate fewer octaves; the dropped ones count as their
    mean, and the shell's threshold offset makes up for the lost spread: the
    share of cloudy columns holds within 2 %."""
    weather = _uniform(coverage, table)
    full = _column_coverage(field, weather, octaves=4)
    for octaves in (3, 2):
        offset = octave_offset(peaks, sphere_column_peaks(_noise(7), RAW, R, octaves))
        shell = OctaveBand(0, (1.0, 1.0), 1.0, octaves, offset)
        measured = _column_coverage(shell.field_of(field), weather, octaves)
        assert measured == pytest.approx(full, abs=0.02), octaves


@pytest.mark.parametrize("octaves", [4, 3, 2])
def test_early_out_changes_nothing(field, cube, octaves):
    """The shader stops after one or two octaves where the rest cannot reach
    the threshold; the CPU mirror of it gives the very same densities."""
    rng = np.random.default_rng(octaves)
    dirs = rng.normal(size=(20000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    base, thickness = field.slab
    points = dirs * (R + base + thickness * rng.uniform(size=20000))[:, None]
    plain = density_on_sphere(_noise(7), cube, field, points, R, octaves)
    early = density_on_sphere(
        _noise(7), cube, field, points, R, octaves, early_out=True
    )
    np.testing.assert_array_equal(early, plain)
    assert 0.02 < (plain > 0.0).mean() < 0.9  # both sides are exercised


def test_density_lives_in_the_slab_above_the_sphere(field, cube):
    up = TangentFrame.at(20.0, 40.0).up
    heights = np.array([0.0, 1500.0, 2700.0, 3500.0, 9000.0])
    points = up[None, :] * (R + heights)[:, None]
    values = density_on_sphere(_noise(7), cube, field, points, R)
    assert values[0] == 0.0 and values[1] == 0.0  # below the base
    assert values[3] == 0.0 and values[4] == 0.0  # above the top
    assert 0.0 <= values[2] <= 1.0


def test_the_weather_opens_and_closes_the_deck(field, cube):
    """Where the map says overcast there is more cloud than where it says
    clear."""
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(20000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    points = dirs * (R + 2700.0)
    cover = sample_cube(cube[..., 0], dirs)
    cloudy = density_on_sphere(_noise(7), cube, field, points, R) > 0.0
    wet, dry = cover > 0.7, cover < 0.15
    assert wet.sum() > 200 and dry.sum() > 200
    assert cloudy[wet].mean() > cloudy[dry].mean() + 0.3


# ── The far deck's lighting ───────────────────────────────────────────────────

OPTICS = PRESETS[CloudType.CUMULUS].optics


def test_the_sun_march_counts_only_the_slab(field, table):
    """Above the slab, looking up, the sun is never shadowed; and with no
    steps, nothing is."""
    up = TangentFrame.at(20.0, 40.0).up
    overcast = coverage_to_shift(1.0, table)
    above = up * (R + sum(field.slab) + 10.0)
    depth = sun_optical_depth_on_sphere(
        _noise(7), field, OPTICS, above[None], up, R, overcast
    )
    assert depth[0] == 0.0
    inside = up * (R + field.slab[0] + 0.5 * field.slab[1])
    none = sun_optical_depth_on_sphere(
        _noise(7), field, replace(OPTICS, sun_steps=0), inside[None], up, R, overcast
    )
    assert none[0] == 0.0


def test_the_sun_march_along_overcast_grows_with_its_steps(field, table):
    """Marching along the middle of an overcast slab, each step adds depth."""
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(500, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    level = np.cross(dirs, [0.0, 0.0, 1.0])
    level /= np.linalg.norm(level, axis=1, keepdims=True)
    points = dirs * (R + field.slab[0] + 0.5 * field.slab[1])
    overcast = coverage_to_shift(1.0, table)
    short, long = (
        sun_optical_depth_on_sphere(
            _noise(7), field, replace(OPTICS, sun_steps=n), points, level, R, overcast
        )
        for n in (2, 4)
    )
    assert (short > 0.0).mean() > 0.9
    assert np.all(long >= short)
    assert long.mean() > 1.5 * short.mean()


@pytest.fixture(scope="module")
def deck_light(field, table):
    return deck_light_table(
        _noise(7), field, OPTICS, R, table, cosines=16, columns=1024
    )


def test_the_deck_light_is_a_shadowing(deck_light):
    """Shares of the sunlight: in [0, 1], the powder only darkens, and a
    clear sky is unshadowed."""
    assert deck_light.shape == (17, 16, 3)
    assert np.all((deck_light >= 0.0) & (deck_light <= 1.0))
    assert np.all(deck_light[..., 0] <= deck_light[..., 1] + 1e-6)
    np.testing.assert_array_equal(deck_light[0], 1.0)


def test_a_low_sun_shadows_the_deck_more(deck_light):
    """Toward the terminator the sun marches along the slab through the
    clouds around: the deck darkens gradually, never to nothing (the far
    deck used to drop its sunlight to black at the sun's horizon)."""
    mu = np.linspace(DECK_LIGHT_COS_MIN, 1.0, deck_light.shape[1])
    low, high = np.argmin(np.abs(mu - 0.05)), -1
    for row in range(4, 11):  # coverage 0.25 to 0.625
        visibility = deck_light[row, :, 1]
        assert visibility[low] < visibility[high] - 0.05, row
        assert visibility[low] > 0.2, row


def test_the_deck_light_is_deterministic(field, table):
    args = (_noise(7), field, OPTICS, R, table)
    first = deck_light_table(*args, cosines=4, columns=256)
    np.testing.assert_array_equal(
        first, deck_light_table(*args, cosines=4, columns=256)
    )


# ── The weather map ────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def earth_map(weather):
    return coverage_map(weather, 64)


def test_weather_map_is_a_deterministic_coverage(weather, earth_map):
    assert earth_map.shape == (6, 64, 64)
    assert earth_map.min() >= 0.0 and earth_map.max() <= 1.0
    again = coverage_map.__wrapped__(weather, 64)
    np.testing.assert_array_equal(again, earth_map)
    assert 0.1 < earth_map.mean() < 0.7


def _band_mean(cover, lat_lo, lat_hi):
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.linspace(-180.0, 180.0, 360, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    values = sample_cube(cover, dirs_from_latlon(la.ravel(), lo.ravel()))
    band = (np.abs(la.ravel()) >= lat_lo) & (np.abs(la.ravel()) < lat_hi)
    return float(values[band].mean())


def test_weather_follows_the_zonal_circulation(weather):
    """Wet tropics, dry subtropical highs at the Hadley cell's edge, cloudy
    storm tracks (the planet's own latitudes: :class:`synoptic.Scales`), in
    every genus (a storm track's warm sectors and shields are stratiform)."""
    scales = Scales.from_planet(weather.planet)
    cube = synoptic_cube(weather, 64)
    picks = [
        SYNOPTIC_CHANNELS.index(n)
        for n in SYNOPTIC_CHANNELS
        if n not in ("depth", "shelf")
    ]
    cloud = np.ascontiguousarray(cube[..., picks].max(axis=-1))
    equator = _band_mean(cloud, 0.0, 6.0)
    edge = scales.hadley_edge
    subtropics = _band_mean(cloud, edge - 3.0, edge + 1.0)
    track = 0.5 * (scales.storm_track[0] + scales.storm_track[1])
    storm_tracks = _band_mean(cloud, track - 5.0, track + 5.0)
    assert equator > subtropics + 0.15
    assert storm_tracks > subtropics + 0.15


def _local_dir(obj, t, along, poleward, radius):
    """The direction at (along its heading, poleward) radii from a system."""
    lat, lon = position(obj, t)
    frame = TangentFrame.at(lat, lon)
    h = 1.0 if lat >= 0.0 else -1.0
    c, s = np.cos(obj.heading), np.sin(obj.heading)
    ahead = c * frame.east + s * frame.north
    left = -s * frame.east + c * frame.north
    d = frame.up + obj.radius / radius * (along * ahead + poleward * h * left)
    return d / np.linalg.norm(d)


def _cloud(cube, dirs):
    """The most of any genus's coverage at *dirs*."""
    picks = [
        SYNOPTIC_CHANNELS.index(n)
        for n in SYNOPTIC_CHANNELS
        if n not in ("depth", "shelf")
    ]
    return sample_cube(cube[..., picks], np.atleast_2d(dirs)).max(axis=-1)


def test_systems_are_cloudier_than_their_surroundings(weather):
    """A mature low's comma head and a tropical cyclone's eyewall against a
    ring four radii out."""
    state = synoptic_state(weather)
    cube = synoptic_cube(weather)
    checked = 0
    for obj in state.systems:
        if obj.kind is Kind.LOW and stage(obj, state.t) > 0.45:
            spot = _local_dir(obj, state.t, 0.3, 0.6, R)
        elif obj.kind is Kind.TROPICAL:
            spot = _local_dir(obj, state.t, 0.1, 0.0, R)
        else:
            continue
        angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        ring = np.array(
            [_local_dir(obj, state.t, 4 * np.cos(a), 4 * np.sin(a), R) for a in angles]
        )
        # The median: the ring may cross a neighbouring system.
        assert _cloud(cube, spot)[0] > np.median(_cloud(cube, ring)) + 0.2, obj
        checked += 1
    assert checked >= 1


def test_tropical_cyclones_form_over_the_sea(weather):
    planet = Planet(weather.planet)
    seen = 0
    for t in np.linspace(0.0, 200.0 * 86400.0, 20):
        state = synoptic_state(replace(weather, time_s=float(t)))
        tropical = [o for o in state.systems if o.kind is Kind.TROPICAL]
        if not tropical:
            continue
        seen += len(tropical)
        genesis = dirs_from_latlon(
            [o.lat0 for o in tropical], [o.lon0 for o in tropical]
        )
        elevation, _, _ = planet.sample_dirs(genesis, min_wavelength=60e3)
        assert np.all(elevation < 0.0)
    assert seen > 0
    dry = synoptic_state(WeatherSpec(load_planet("desert")))
    assert not any(o.kind is Kind.TROPICAL for o in dry.systems)


def test_a_desert_planet_is_clearer(earth_map):
    desert = coverage_map(WeatherSpec(load_planet("desert")), 64)
    assert desert.mean() < 0.6 * earth_map.mean()


def test_windward_slopes_are_cloudier_than_the_lee():
    """A north-south ridge at 45 degrees north under the westerlies: the
    west side is lifted, the east side is in its lee."""
    spec = WeatherSpec(PlanetSpec(name="ridge", radius_m=R))
    centre = dirs_from_latlon(45.0, 0.0)[0]
    east = np.cross([0.0, 0.0, 1.0], centre)
    east /= np.linalg.norm(east)

    def ridge(dirs):
        x = (dirs @ east) * R  # metres east of the crest
        return 2000.0 * np.exp(-((x / 20e3) ** 2))

    west_side = centre - east * (15e3 / R)
    east_side = centre + east * (15e3 / R)
    sides = np.stack([west_side, east_side])
    sides /= np.linalg.norm(sides, axis=1, keepdims=True)
    lift = orographic(sides, ridge, spec, step=10e3)
    assert lift[0] > 0.1 and lift[1] < -0.1


def test_deck_mesh_is_a_sphere():
    from world_builder.clouds.deck import deck_mesh

    node = deck_mesh(R + 2700.0, quads=4)
    vdata = node.get_geom(0).get_vertex_data()
    data = np.frombuffer(bytes(memoryview(vdata.get_array(0))), np.float32).reshape(
        -1, 3
    )
    np.testing.assert_allclose(np.linalg.norm(data, axis=1), R + 2700.0, rtol=1e-6)
    assert len(data) == 6 * 5 * 5
    # Same corners as the terrain's cube-sphere.
    corner = face_dirs(0, np.array([1.0]), np.array([1.0]))[0] * (R + 2700.0)
    assert np.min(np.linalg.norm(data - corner, axis=1)) < 1.0


def test_every_genus_has_a_deck_in_the_reflection():
    """The sea's reflection draws the decks (deck.deck_nodes): one a genus
    at its slab's middle, shaded as that genus (uDeckGenus), the highest
    drawn first (seen from below, the farthest first); the others hang
    under the first, which follows the camera. cloud.frag reads each
    genus's weather, density and far table, and skips a hidden genus."""
    from panda3d.core import NodePath

    from world_builder.clouds.deck import CLOUD_BIN, deck_nodes

    root = NodePath("root")
    slabs = [(600.0, 1600.0), (100.0, 700.0), (4700.0, 1300.0)]
    decks = deck_nodes(root, R, slabs)
    assert len(decks) == 3
    assert decks[1].get_parent() == decks[0] and decks[2].get_parent() == decks[0]
    for genus, (deck, (base, thickness)) in enumerate(zip(decks, slabs)):
        vdata = deck.node().get_geom(0).get_vertex_data()
        vertex = np.frombuffer(bytes(memoryview(vdata.get_array(0))), np.float32)[:3]
        assert np.linalg.norm(vertex) == pytest.approx(R + base + 0.5 * thickness)
        assert not deck.get_shader_input("uDeckGenus").get_blank()
        assert deck.get_bin_name() == CLOUD_BIN
    # The highest (genus 2) first, then genus 0, then the lowest
    assert [d.get_bin_draw_order() for d in decks] == [1, 2, 0]
    from world_builder.clouds.deck import _SHADERS

    frag = (_SHADERS / "cloud.frag").read_text()
    assert "genusWeatherAt(uDeckGenus, up)" in frag
    assert "genusRecipeDensity(f, low" in frag
    assert "cloudRadianceAt(uDeckGenus" in frag
    assert "((uGenusMask >> uDeckGenus) & 1) == 0" in frag


def test_the_second_order_sees_less_of_the_sunward_depth(deck_light):
    """The deck's second order of scattering (CloudOptics.octave_gain): the
    sunward depth times octave_attenuation (< 1), so it is at least the sun
    term's; a clear sky is unshadowed."""
    assert np.all(deck_light[..., 2] >= deck_light[..., 0] - 1e-6)
    assert np.all(deck_light[..., 2] <= 1.0)
    np.testing.assert_array_equal(deck_light[0], 1.0)
    covered = deck_light[8:, :, 2] - deck_light[8:, :, 0]
    assert covered.mean() > 0.01


def test_the_far_table_keeps_its_channels_in_order():
    """RGBA: the sun term, the visibility, the ground's shadow, the second
    order (the shaders read .r .g .b .a); Panda's RAM image is BGRA."""
    from world_builder.clouds.noise import build_deck_light_texture

    table = np.array([[[0.1, 0.2, 0.3, 0.4]]], dtype=np.float32)
    texture = build_deck_light_texture(table)
    assert texture.get_num_components() == 4
    stored = np.frombuffer(texture.get_ram_image(), np.float32)
    np.testing.assert_allclose(stored, [0.3, 0.2, 0.1, 0.4])
