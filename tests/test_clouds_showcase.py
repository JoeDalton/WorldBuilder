"""
The separated-genera showcase (clouds.genera.showcase_features,
GeneraSpec.background; CloudMarch.set_genus_visible): every genus on its own
disc, the cumulus in a row along the northern horizon from the start, the
stratiform and mid-level genera along the southern, each at its real
altitude.
"""

import math
import re
from pathlib import Path

import numpy as np
import pytest

from world_builder.clouds.genera import (
    CONVECTIVE_SPECIES,
    GENUS_DEPTHS,
    HIGH_CHANNELS,
    SHOWCASE_ROW,
    SHOWCASE_SOUTH,
    Feature,
    GeneraSpec,
    genus_coverage,
    genus_planes,
    showcase_features,
)
from world_builder.clouds.weather import WeatherSpec
from world_builder.terrain.planet import PlanetSpec
from world_builder.utils.chart import TangentFrame

R = 600e3
SHADERS = Path(__file__).parent.parent / "src/world_builder/clouds/shaders"


def _reach(feature) -> float:
    """How far a feature's cloud spreads from its centre: a cumulonimbus's
    anvil shelf to 3 radii (its plume longer downwind: 4 to be safe)."""
    return feature.radius_m * (4.0 if feature.genus == "cumulonimbus" else 1.0)


def test_the_showcase_has_every_genus_of_the_march_once():
    names = [f.genus for f in showcase_features()]
    assert sorted(names) == sorted(
        ["humilis", "mediocris", "congestus", "cumulonimbus", "stratus",
         "stratocumulus", "nimbostratus", "altostratus", "altocumulus",
         "cirrus", "cirrostratus", "cirrocumulus"]
    )  # fmt: skip
    # Every genus of the march but the convective one (its species) is there
    for name in GeneraSpec.__dataclass_fields__["genera"].default[1:]:
        assert name in names, name


def _slots(row) -> list[Feature]:
    """Every slot of a showcase row as a feature, those still to come too."""
    return [
        Feature(
            distance * math.sin(math.radians(bearing)),
            distance * math.cos(math.radians(bearing)),
            radius,
            genus,
            coverage,
        )
        for genus, bearing, distance, radius, coverage in row
    ]


def test_the_showcase_is_two_rows_in_view_from_the_start():
    """30-50 km out (near enough to read through the haze), the cumulus
    within 75 degrees of north, the stratiform and mid-level genera of
    south (one sweep of the view each), and no feature's cloud reaching
    another's, the slots of the genera still to come (nimbostratus,
    altostratus, altocumulus) counted."""
    north, south = _slots(SHOWCASE_ROW), _slots(SHOWCASE_SOUTH)
    assert all(f.genus in CONVECTIVE_SPECIES for f in north)
    assert not any(f.genus in CONVECTIVE_SPECIES for f in south)
    assert {"nimbostratus", "altostratus", "altocumulus"} <= {f.genus for f in south}
    for f in north + south:
        distance = math.hypot(f.east_m, f.north_m)
        assert 30e3 <= distance <= 50e3, f
        bearing = math.degrees(math.atan2(f.east_m, f.north_m))
        off = abs(bearing) if f in north else 180.0 - abs(bearing)
        assert off <= 75.0, f
    features = north + south
    for i, a in enumerate(features):
        for b in features[i + 1 :]:
            gap = math.hypot(a.east_m - b.east_m, a.north_m - b.north_m)
            assert gap > _reach(a) + _reach(b), (a.genus, b.genus, gap)
    # The high genera's slots (overhead: test_clouds_high's) and the rows'
    low = {f.genus for f in showcase_features()} - set(HIGH_CHANNELS)
    assert low <= {f.genus for f in features}


def test_the_southern_slots_fit_sheets_15_km_wide():
    """Each southern slot holds a sheet 10-15 km wide (its radius 5-7.5
    km), and sheets 15 km wide in every slot would not touch."""
    south = _slots(SHOWCASE_SOUTH)
    for f in south:
        assert 5e3 <= f.radius_m <= 7.5e3, f
    for i, a in enumerate(south):
        for b in south[i + 1 :]:
            assert math.hypot(a.east_m - b.east_m, a.north_m - b.north_m) > 15e3


def _spec(**kwargs):
    return GeneraSpec(
        WeatherSpec(PlanetSpec(name="clouds", radius_m=R)),
        focus_deg=(10.0, 20.0),
        **kwargs,
    )


def test_without_background_only_the_features_hold_convective_cloud():
    planes = genus_planes(_spec(features=showcase_features(), background=False))
    with_bg = genus_planes(_spec(features=showcase_features()))
    # Most of the planet is far from the features: no fair-weather cumulus
    assert (planes[..., 0] > 0.0).mean() < 0.01
    assert (with_bg[..., 0] > 0.0).mean() > 0.3


def test_each_stratiform_genus_fills_its_own_map():
    """A stratiform feature's coverage is its genus's map alone
    (genera.genus_coverage): its coverage at its centre, nothing in the
    convective coverage or another genus's map."""
    from world_builder.clouds.genera import _feature_dirs
    from world_builder.utils.cube_map import sample_cube

    spec = _spec(features=showcase_features(), background=False)
    planes = genus_planes(spec)
    maps = {
        n: genus_coverage(spec, n)
        for n in (
            "stratus",
            "stratocumulus",
            "nimbostratus",
            "altostratus",
            "altocumulus",
        )
    }
    for feature, centre, _ in _feature_dirs(spec):
        if feature.genus not in maps:
            continue
        for name, plane in maps.items():
            at = float(sample_cube(plane, centre[None])[0])
            expected = feature.coverage if name == feature.genus else 0.0
            assert at == pytest.approx(expected, abs=0.02), (feature.genus, name)
        assert float(sample_cube(planes[..., 0], centre[None])[0]) == 0.0
    np.testing.assert_array_equal(planes[..., 2], maps["stratus"])


def test_the_stratiform_genera_fill_cube_a_a_channel_each():
    """Coverage cube A: the stratus channel 0, the stratocumulus 1, the
    nimbostratus 2, the altostratus 3; cube B: the altocumulus channel 0,
    the showcase's high genera theirs (the cirrus 1, the cirrostratus 2,
    the cirrocumulus 3) (genera.coverage_cube)."""
    from world_builder.clouds.genera import GENUS_PRESETS, coverage_cube

    spec = _spec(features=showcase_features(), background=False)
    cube = coverage_cube(spec, "A")
    for channel, name in enumerate(
        ("stratus", "stratocumulus", "nimbostratus", "altostratus")
    ):
        assert GENUS_PRESETS[name].coverage == ("A", channel)
        np.testing.assert_array_equal(cube[..., channel], genus_coverage(spec, name))
    assert GENUS_PRESETS["altocumulus"].coverage == ("B", 0)
    cube_b = coverage_cube(spec, "B")
    own = genus_coverage(spec, "altocumulus")
    np.testing.assert_array_equal(cube_b[..., 0], own)
    assert own.max() > 0.5
    for name in ("cirrus", "cirrostratus", "cirrocumulus"):
        channel = HIGH_CHANNELS[name]
        np.testing.assert_array_equal(cube_b[..., channel], genus_coverage(spec, name))


def test_each_cumulus_species_has_its_convective_depth():
    from world_builder.clouds.genera import _feature_dirs
    from world_builder.utils.cube_map import sample_cube

    spec = _spec(features=showcase_features(), background=False)
    planes = genus_planes(spec)
    for feature, centre, _ in _feature_dirs(spec):
        if feature.genus in GENUS_DEPTHS:
            depth = float(sample_cube(planes[..., 1], centre[None])[0])
            assert abs(depth - GENUS_DEPTHS[feature.genus]) < 0.05, feature.genus
    assert (
        GENUS_DEPTHS["humilis"] < GENUS_DEPTHS["mediocris"] < GENUS_DEPTHS["congestus"]
    )
    assert np.isclose(GENUS_DEPTHS["congestus"], 0.5)


def test_the_march_skips_a_hidden_genus():
    text = (SHADERS / "cloud_march.glsl").read_text()
    body = text[text.index("float genusDensity(") :]
    body = body[: body.index("\n}\n")]
    assert re.search(r"\(uGenusMask >> g\) & 1\) == 0", body)
    assert "uniform int   uGenusMask;" in text


def test_a_pyrocumulus_is_drawn_as_a_cumulonimbus():
    """The maps hold a pyrocumulus as a cumulonimbus (its funnel is carved in
    the march: cloud_field.glsl's pyroColumn), in a calm (a wind leans it:
    its maps follow its top)."""
    from dataclasses import replace

    from world_builder.clouds.genera import PYROCUMULUS

    storm = Feature(0.0, 0.0, 6e3, "cumulonimbus", 1.0)
    pyro = replace(storm, genus=PYROCUMULUS, base_m=4000.0, vent_radius_m=900.0)
    a = genus_planes(_spec(features=(storm,), background=False, wind=(0.0, 0.0)))
    b = genus_planes(_spec(features=(pyro,), background=False, wind=(0.0, 0.0)))
    np.testing.assert_array_equal(a, b)


def test_pyro_rows_are_the_funnels():
    from world_builder.clouds.genera import (
        MAX_PYRO,
        PYRO_LEAN,
        PYRO_SHELF_SHARE,
        PYROCUMULUS,
        _feature_dirs,
        pyro_rows,
    )

    pyros = tuple(
        Feature(
            20e3 * k, 0.0, 6e3, PYROCUMULUS, 1.0, base_m=3000.0 + k, vent_radius_m=800.0
        )
        for k in range(MAX_PYRO + 1)
    )
    spec = _spec(features=(Feature(0.0, 9e4, 5e3, "cumulonimbus", 1.0), *pyros))
    rows = pyro_rows(spec, 12e3)
    assert len(rows) == MAX_PYRO
    dirs = [c for f, c, _ in _feature_dirs(spec) if f.genus == PYROCUMULUS]
    for k, (site, shape, lean) in enumerate(rows):
        assert site[:3] == pytest.approx(tuple(dirs[k]))
        assert site[3] == 3000.0 + k
        base = 3000.0 + k
        assert shape == pytest.approx(
            (800.0, 6e3, 12e3, base + PYRO_SHELF_SHARE * (12e3 - base))
        )
        # Its lean: along the ground, downwind, at most PYRO_LEAN radii
        assert np.dot(lean[:3], dirs[k]) == pytest.approx(0.0, abs=1e-6)
        assert np.linalg.norm(lean[:3]) <= PYRO_LEAN * 6e3 + 1e-6


def test_a_pyrocumulus_leans_downwind():
    from world_builder.clouds.genera import (
        PYRO_LEAN,
        PYROCUMULUS,
        _feature_dirs,
        pyro_rows,
    )

    pyro = Feature(0.0, 0.0, 6e3, PYROCUMULUS, 1.0, base_m=3000.0, vent_radius_m=800.0)
    spec = _spec(features=(pyro,), wind=(0.6, -0.8))  # the jets' fastest, to the SE
    ((_site, _shape, lean),) = pyro_rows(spec, 12e3)
    frame = TangentFrame.of(_feature_dirs(spec)[0][1])
    east, north = np.asarray(frame.east), np.asarray(frame.north)
    expected = PYRO_LEAN * 6e3 * (0.6 * east - 0.8 * north)
    assert np.asarray(lean[:3]) == pytest.approx(expected)
    calm = pyro_rows(_spec(features=(pyro,), wind=(0.0, 0.0)), 12e3)[0][2]
    assert np.asarray(calm) == pytest.approx(0.0)


def test_a_pyrocumulus_anvil_is_centred_over_its_leaning_top():
    from world_builder.clouds.genera import (
        GENUS_SIZE,
        PYROCUMULUS,
        _feature_dirs,
        genus_planes,
        pyro_rows,
    )
    from world_builder.utils.cube_map import cube_directions

    pyro = Feature(0.0, 0.0, 6e3, PYROCUMULUS, 1.0, base_m=3000.0, vent_radius_m=800.0)
    calm, windy = (
        _spec(features=(pyro,), background=False, wind=wind)
        for wind in ((0.0, 0.0), (0.6, -0.8))
    )
    dirs = cube_directions(GENUS_SIZE).reshape(-1, 3)
    centre = _feature_dirs(windy)[0][1]
    lean = np.asarray(pyro_rows(windy, 12e3)[0][2][:3])
    radius = windy.weather.planet.radius_m
    near = dirs @ centre > math.cos(4 * 6e3 / radius)

    def shelf_centroid(spec):
        cover = genus_planes(spec).reshape(-1, 4)[:, 0]
        w = cover[near]
        return (dirs[near] * w[:, None]).sum(0) / w.sum()

    shift = (shelf_centroid(windy) - shelf_centroid(calm)) * radius
    # The core moved downwind by the lean, its vent still under it
    assert shift @ lean / np.linalg.norm(lean) == pytest.approx(
        np.linalg.norm(lean), rel=0.25
    )
    # (the march's column needs its vent covered and deep: pyroColumn sets
    # its bias)
    at_vent = genus_planes(windy).reshape(-1, 4)[np.argmax(dirs @ centre)]
    assert at_vent[0] > 0.5
    assert at_vent[1] == pytest.approx(1.0)
