"""The old weather syntax: refused with where each key went, and converted by
scripts/migrate_world.py (every shipped file as it was before the change
loads after it, its comments kept)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from world_builder.config import RENAMED, ConfigError, load_yaml, parse_yaml
from world_builder.world_file import WORLDS_PATH, parse_world

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import migrate_world  # noqa: E402

ROOT = Path(__file__).parents[1]
#: The shipped files before the climate's syntax
OLD_COMMIT = "ff13faf"


def _old(name: str) -> str | None:
    """:returns: a shipped file's text before the change (None: not there)"""
    done = subprocess.run(
        ["git", "show", f"{OLD_COMMIT}:src/world_builder/worlds/{name}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return done.stdout if done.returncode == 0 else None


def _body(**keys) -> dict:
    body = load_yaml(WORLDS_PATH / "moon.yaml")
    body.pop("mass_kg")
    return {
        "bodies": [{"name": "m", "position_m": [0, 0, 0], "mass_kg": 1.0} | body | keys]
    }


@pytest.mark.parametrize(
    ("world", "message"),
    [
        (lambda: _body(clouds=None), r"clouds: now climate\.weather\.clouds"),
        (
            lambda: _body(
                terrain=load_yaml(WORLDS_PATH / "moon.yaml")["terrain"]
                | {"has_ocean": False}
            ),
            r"has_ocean: the body has a sea when it has an ocean",
        ),
        (
            lambda: _body(
                terrain=load_yaml(WORLDS_PATH / "moon.yaml")["terrain"]
                | {"reference_lat_deg": 1.0}
            ),
            r"reference_lat_deg: gone: the origin is lat 0, lon 0",
        ),
        (
            lambda: _body(
                terrain=load_yaml(WORLDS_PATH / "moon.yaml")["terrain"]
                | {"climate": {}}
            ),
            r"terrain\.climate: now the body's climate\.temperature",
        ),
    ],
)
def test_old_keys_name_their_new_home(world, message):
    with pytest.raises(ConfigError, match=message) as error:
        parse_world(world())
    assert "scripts/migrate_world.py" in str(error.value)


def test_compass_turns_old_headings():
    assert migrate_world.compass(None) is None
    assert migrate_world.compass(0.0) == 90.0  # east
    assert migrate_world.compass(90.0) == 0.0  # north
    assert migrate_world.compass(30.0) == 60.0


def test_features_become_towers_where_the_genera_put_them():
    """A feature 40 km north of the focus lands 40 km north of it."""
    lat, lon = migrate_world.feature_lat_lon((42.0, 10.0), 0.0, 40e3, 600e3)
    assert lon == pytest.approx(10.0, abs=1e-9)
    assert lat == pytest.approx(
        42.0 + 40e3 / 600e3 * 180.0 / 3.141592653589793, abs=1e-5
    )


def test_genera_and_pins_migrate_into_one_list():
    old = {
        "altitude_m": 2000.0,
        "cloud_type": "stratus",
        "cirrus": False,
        "weather": {
            "pins": [
                {
                    "lat_deg": 15,
                    "lon_deg": 150,
                    "preset": "hurricane",
                    "heading_deg": 0.0,
                }
            ]
        },
        "seed": 3,
        "exposure": 1.0,
        "genera": {
            "focus_deg": [0.0, 0.0],
            "features": [
                {
                    "east_m": 0.0,
                    "north_m": 0.0,
                    "radius_m": 5000.0,
                    "genus": "cumulonimbus",
                    "coverage": 1.0,
                }
            ],
            "stratus_altitude_m": 700.0,
            "wind": [1.0, 0.0],
        },
        "wind": {"boil": 2.0, "morph": 0.5, "at_deg": [1.0, 2.0]},
    }
    report: list[str] = []
    climate = migrate_world.climate_of(old, 0.9, 600e3, report)
    weather = climate["weather"]
    system, tower = weather["pins"]
    assert system == {
        "type": "system_pin",
        "lat_deg": 15,
        "lon_deg": 150,
        "preset": "hurricane",
        "long_axis_heading_deg": 90.0,
    }
    assert tower["type"] == "tower_pin" and (tower["lat_deg"], tower["lon_deg"]) == (
        0.0,
        0.0,
    )
    clouds = weather["clouds"]
    assert clouds["noise_seed"] == 3 and weather["seed"] is None
    assert clouds["convective_base_altitude_m"] == 2000.0
    assert clouds["stratus_base_altitude_m"] == 700.0
    assert clouds["motion"] == {
        "boiling_rate_factor": 2.0,
        "morphing_rate_factor": 0.5,
    }
    assert tower["core_coverage"] == 1.0
    text = "\n".join(report)
    for said in (
        "cloud_type 'stratus'",
        "cirrus was off",
        "exposure 1.0",
        "anvils' wind",
        "at_deg",
    ):
        assert said in text


SHIPPED = sorted(p.name for p in WORLDS_PATH.glob("*.yaml"))


@pytest.mark.parametrize("name", SHIPPED)
def test_migrate_keeps_comments_and_loads(name, tmp_path):
    old = _old(name)
    if old is None:
        pytest.skip(f"{name} is newer than the change")
    for other in SHIPPED:  # the links, migrated too
        text = _old(other)
        if text is not None:
            (tmp_path / other).write_text(migrate_world.migrate_text(text)[0])
    (tmp_path / "stamps").symlink_to(WORLDS_PATH / "stamps")
    new = (tmp_path / name).read_text()
    lines = new.splitlines()
    # The lines outside the replaced block keep their text
    kept = [
        line
        for line in old.splitlines()
        if "clouds" not in line and not migrate_world._DROPPED.match(line)
    ]
    assert kept[:3] == [line for line in lines if line in kept][:3]
    # Every key of the climate block is commented
    inside = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("climate:") and len(line) - len(stripped) in (0, 4):
            inside = not stripped.startswith("climate: null")
            indent = len(line) - len(stripped)
            assert "#" in line
            continue
        if inside:
            if stripped and len(line) - len(stripped) <= indent:
                inside = False
            elif stripped:
                assert "  # " in line, line
    data = load_yaml(tmp_path / name)
    if isinstance(data, dict) and ("bodies" in data or "fields" in data):
        parse_world(tmp_path / name)
    elif isinstance(data, dict) and "terrain" in data:
        link = {"name": "b", "file": name, "position_m": [0, 0, 0]}
        (tmp_path / "w.yaml").write_text(f"bodies: [{link}]\n".replace("'", ""))
        parse_world(tmp_path / "w.yaml")


def test_convective_clouds_above_the_cirrus_are_reported():
    """An old high cumulus base (the ice planet's 7.7 km) is fine for the
    cumulus, not for the convective genus: said, with what to do."""
    report: list[str] = []
    high = migrate_world.climate_of(
        {"altitude_m": 7700.0, "cirrus": True}, 0.9, 3e6, report
    )
    cirrus = high["weather"]["clouds"]["cirrus_family"]
    assert (cirrus["base_altitude_m"], cirrus["thickness_m"]) == (16500.0, 1500.0)
    assert any("base_altitude_m raised to 16500" in line for line in report)
    report = []
    low = migrate_world.climate_of(
        {"altitude_m": 2200.0, "cirrus": True}, 0.9, 3e6, report
    )
    assert low["weather"]["clouds"]["cirrus_family"]["base_altitude_m"] == 11000.0
    assert not any("base_altitude_m" in line for line in report)


def test_a_world_s_linked_body_files_are_migrated_too(tmp_path):
    for name in (
        "three_planets.yaml",
        "planet.yaml",
        "moon.yaml",
        "ice.yaml",
        "ring.yaml",
        "sky.yaml",
    ):
        (tmp_path / name).write_text(_old(name))
    (tmp_path / "stamps").symlink_to(WORLDS_PATH / "stamps")
    done = migrate_world.migrate_file(tmp_path / "three_planets.yaml")
    assert {p.name for p in done} == {
        "three_planets.yaml",
        "planet.yaml",
        "moon.yaml",
        "ice.yaml",
        "ring.yaml",
        "sky.yaml",
    }
    assert "climate:" in (tmp_path / "planet.yaml").read_text()
    parse_world(tmp_path / "three_planets.yaml")


def test_a_flat_sea_without_an_ocean_is_reported():
    text = "terrain:\n  name: a\n  has_ocean: true\nclouds: null\nocean: null\n"
    _, report = migrate_world.migrate_text(text)
    assert any("flat sea" in line for line in report)
    text = text.replace("has_ocean: true", "has_ocean: false")
    _, report = migrate_world.migrate_text(text)
    assert not any("flat sea" in line for line in report)


def test_an_empty_genera_block_s_default_towers_are_reported():
    report: list[str] = []
    migrate_world.climate_of({"genera": {}}, 0.9, 6e5, report)
    assert any("give tower pins by hand" in line for line in report)


def test_a_tower_at_the_antipode_lands_there():
    from world_builder.climate import TowerPin, tower_feature

    feature = tower_feature(TowerPin(0.0, 180.0, "cumulonimbus", 5000.0), 6e5)
    lat, lon = migrate_world.feature_lat_lon(
        (0.0, 0.0), feature.east_m, feature.north_m, 6e5
    )
    assert abs(lat) < 1e-6 and abs(abs(lon) - 180.0) < 1e-6


OLD_BODY = """\
radius_m: 600000.0
terrain:                          # its terrain
  name: a
  has_ocean: true
  climate:                        # the climate's bias
    # a note kept
    temperature_mean_c: 5.0       # sea-level temperature
    humidity_mean: 0.3            # planet mean humidity
  stamps: []                      # stamps
mass_kg: 1.0
clouds: {CLOUDS}
ocean: {}
"""


@pytest.mark.parametrize("clouds", ["null", "{}"])
def test_the_terrain_s_climate_moves_into_the_body_s(clouds):
    text, report = migrate_world.migrate_text(OLD_BODY.replace("{CLOUDS}", clouds))
    data = parse_yaml(text)
    assert "climate" not in data["terrain"]
    climate = data["climate"]
    assert climate["temperature"]["sea_level_mean_c"] == 5.0
    assert climate["temperature"]["altitude_cooling_c_per_m"] == 0.0065  # default
    assert climate["humidity"]["planet_mean"] == 0.3
    assert (climate["weather"] is None) == (clouds == "null")
    assert "  # a note kept" in text  # its comment lines, above the temperatures
    assert any("terrain.climate moved" in line for line in report)


# ── the keys renamed to say what they are ────────────────────────────────────


def _moon_terrain(**elevation) -> dict:
    terrain = load_yaml(WORLDS_PATH / "moon.yaml")["terrain"]
    return terrain | {"elevation": terrain["elevation"] | elevation}


@pytest.mark.parametrize(
    ("world", "message"),
    [
        (
            lambda: _body(ambient=[0.0, 0.0, 0.0]),
            r"bodies\[0\]\.ambient: renamed to ground_ambient_light",
        ),
        (
            lambda: _body(terrain=_moon_terrain(plates=3)),
            r"elevation\.plates: renamed to tectonic_plate_count",
        ),
        (
            lambda: _body() | {"sky": {"stars": {"red": 0.1}}},
            r"sky\.stars\.red: renamed to red_star_share",
        ),
    ],
)
def test_renamed_keys_name_their_new_name(world, message):
    with pytest.raises(ConfigError, match=message) as error:
        parse_world(world())
    assert "scripts/migrate_world.py" in str(error.value)


def test_the_migration_renames_what_the_reader_refuses():
    pairs = {
        (old, new)
        for names in migrate_world.RENAMES.values()
        for old, new in names.items()
    }
    assert pairs == set((old, new) for (_, old), new in RENAMED.items())


def test_a_key_is_renamed_by_its_block():
    """The same old key becomes what its block makes of it; its value and
    comment stay, the comment at its column."""
    corona = """star:
  corona:
    warp: 0.15                    # how far the sheet folds
  prominences:
    count: 6                      # how many are alive at once
"""
    text, report = migrate_world.rename_keys(corona)
    assert (
        text
        == """star:
  corona:
    streamer_sheet_fold: 0.15     # how far the sheet folds
  prominences:
    alive_count: 6                # how many are alive at once
"""
    )
    assert report == ["renamed 2 keys to explicit names"]
    shapes = "spec:\n  shapes:\n    warp: 0.25\nambient: null\nhaze: true\n"
    text, _ = migrate_world.rename_keys(shapes)
    assert text == (
        "spec:\n  shapes:\n    direction_twist: 0.25\nrock_ambient_light: null\n"
        "draw_far_rocks_as_haze: true\n"
    )
    body = "terrain: null\nambient: [0.0, 0.0, 0.0]\n"
    assert migrate_world.rename_keys(body)[0] == (
        "terrain: null\nground_ambient_light: [0.0, 0.0, 0.0]\n"
    )
    world = "bodies:\n  - name: sun\n    ambient: [0, 0, 0]\n"
    assert "    ground_ambient_light: [0, 0, 0]" in migrate_world.rename_keys(world)[0]
    already = "spec:\n  shapes:\n    direction_twist: 0.25\n"
    assert migrate_world.rename_keys(already) == (already, [])


def test_the_corona_s_rays_keys_are_dropped():
    """The rays option is gone: its keys, old names and new, leave the
    corona (the dipole field alone)."""
    old = """star:
  corona:
    field: rays                   # rays or dipole
    streamers: 0.5
    magnetic_field_shape: dipole
    ray_contrast: 0.5
    helmet: 1.5
"""
    text, report = migrate_world.rename_keys(old)
    assert text == "star:\n  corona:\n    helmet_brightening: 1.5\n"
    assert any("dipole field alone" in line for line in report)
