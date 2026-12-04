"""
Config files (world_builder.config): the looks' fields read from and written
to YAML, every knob exposed, strictly; and the links between files.
"""

import math
from dataclasses import replace

import pytest
import yaml

from world_builder.asteroids.distributions import Distribution
from world_builder.asteroids.spec import Annulus, FieldSpec
from world_builder.atmosphere import AtmosphereParams
from world_builder.climate import ClimateLook, SystemPin, WeatherLook
from world_builder.clouds.genera import GeneraSpec
from world_builder.clouds.synoptic.presets import Preset, WeatherPin
from world_builder.clouds.weather import WeatherSpec
from world_builder.config import (
    ConfigError,
    Context,
    dump_yaml,
    expand,
    from_config,
    parse_yaml,
    to_config,
)
from world_builder.terrain.stamps import Paint, Placement, Stamp
from world_builder.world import OceanLook, SkyLook
from world_builder.world_file import load_field, load_planet

#: Every planet and field file of the shipped worlds folder.
PLANET_FILES = (
    "planet",
    "earthlike",
    "earth",
    "desert",
    "forest",
    "moon",
    "ice",
    "tiny",
    "volcanic",
)
FIELD_FILES = ("asteroid_cube", "asteroid_icy_ball", "ring")
PLANET = load_planet("earthlike")
CUBE = load_field("asteroid_cube")
ANNULUS = Annulus((1.0, 2.0), 3.0)
PLACE = {"lat_deg": 0, "lon_deg": 0, "width_m": 1, "height_m": 1}


def whole(obj, **given):
    """The config of *obj* (a file has no defaults), with *given* on top."""
    return {**to_config(obj), **given}


def through_yaml(cls, obj, **kwargs):
    """*obj* written as YAML text and read back."""
    text = dump_yaml(to_config(obj, **kwargs))
    return from_config(cls, parse_yaml(text), **kwargs)


@pytest.mark.parametrize("name", PLANET_FILES)
def test_every_shipped_planet_round_trips(name):
    spec = load_planet(name)
    assert through_yaml(type(spec), spec) == spec


def test_an_optional_feature_left_out_is_off_and_not_written():
    """A top-level feature's key may be left out (off); one that is on is
    written, and every key inside it is required."""
    assert PLANET.biome_tints is None
    assert "biome_tints" not in to_config(PLANET)
    volcanic = load_planet("volcanic")
    assert volcanic.biome_tints is not None
    config = to_config(volcanic)
    assert config["biome_tints"]["rock"] == list(volcanic.biome_tints.rock)
    del config["biome_tints"]["snow"]
    with pytest.raises(ConfigError, match="biome_tints.snow: is required"):
        from_config(type(volcanic), config)


@pytest.mark.parametrize("name", FIELD_FILES)
def test_every_shipped_field_round_trips(name):
    spec = load_field(name)
    assert through_yaml(FieldSpec, spec) == spec


@pytest.mark.parametrize("obj", [AtmosphereParams(), OceanLook(), SkyLook()])
def test_looks_round_trip(obj):
    assert through_yaml(type(obj), obj) == obj


def test_weather_and_genera_specs_round_trip_in_code_configs():
    """The engine's specs still read and write (code-level configs): the
    weather's planet and the genera's weather come from the context."""
    weather = WeatherSpec(
        PLANET,
        seed=4,
        pins=(WeatherPin(10.0, 20.0, Preset.HURRICANE, 30.0),),
        zonal=((0.0, 0.5), (60.0, 0.2)),
    )
    ctx = Context(planet=PLANET)
    config = to_config(weather, ctx=Context(planet=PLANET))
    assert "planet" not in config
    assert from_config(WeatherSpec, parse_yaml(dump_yaml(config)), ctx=ctx) == weather
    genera = GeneraSpec(weather=WeatherSpec(PLANET))
    config = to_config(genera, ctx=Context(planet=PLANET))
    assert "weather" not in config
    assert from_config(GeneraSpec, parse_yaml(dump_yaml(config)), ctx=ctx) == genera


def test_a_climate_round_trips():
    climate = ClimateLook(
        weather=WeatherLook(pins=(SystemPin(10.0, 20.0, Preset.HURRICANE, 30.0),))
    )
    assert through_yaml(ClimateLook, climate) == climate


def test_stamps_and_paints_keep_their_images_relative_to_the_file(tmp_path):
    spec = replace(
        PLANET,
        stamps=(Stamp(str(tmp_path / "s" / "a.png"), Placement(1.0, 2.0, 3.0, 4.0)),),
        paints=(
            Paint(
                str(tmp_path / "s" / "m.png"),
                Placement(1.0, 2.0, 3.0, 4.0, 15.0),
                (("#808080", "rock"),),
            ),
        ),
    )
    config = to_config(spec, tmp_path)
    assert config["stamps"][0]["heightmap"] == "s/a.png"
    assert from_config(PLANET.__class__, config, tmp_path) == spec


def test_numbers_may_be_written_as_yaml_reads_them_as_text():
    """PyYAML reads 1e6 (no dot, no sign) as a string."""
    assert parse_yaml("1e6") == "1e6"
    config = whole(Annulus((1.0, 2.0), 3.0), radius_m=["5e6", 1e7], thickness_m=4000)
    assert from_config(Annulus, config) == replace(
        Annulus((1.0, 2.0), 3.0), radius_m=(5e6, 1e7), thickness_m=4000.0
    )


def test_no_field_has_a_default_in_a_file():
    """Every field of a block is written; the dataclass' defaults are for code."""
    config = whole(OceanLook())
    assert from_config(OceanLook, config) == OceanLook()
    for key in config:
        short = {k: v for k, v in config.items() if k != key}
        with pytest.raises(ConfigError, match=f"{key}: is required"):
            from_config(OceanLook, short)


@pytest.mark.parametrize(
    "cls,config,message",
    [
        (OceanLook, whole(OceanLook(), swel_amplitude=1.0), "unknown.*swel_amplitude"),
        (Annulus, {"radius_m": [1.0, 2.0]}, "thickness_m: is required"),
        (Annulus, whole(ANNULUS, radius_m=[3.0, 2.0]), "radius_m"),
        (OceanLook, whole(OceanLook(), swell_amplitude_m="big"), "not a number"),
        (OceanLook, whole(OceanLook(), wave_wind_direction=[1.0]), "needs 2 values"),
        (
            SystemPin,
            {
                "lat_deg": 0,
                "lon_deg": 0,
                "preset": "plasma",
                "long_axis_heading_deg": None,
            },
            "not one of",
        ),
        (PLANET.__class__, whole(PLANET, sea_bias=1.0), "computed"),
        (
            Stamp,
            {
                "heightmap": "a.png",
                "placement": {**PLACE, "rotation_deg": 0.0},
                "height_scale_m": 1.0,
                "height_offset_m": 0.0,
                "blend": "melt",
                "falloff_m": 0.0,
            },
            "blend",
        ),
        (FieldSpec, whole(CUBE, shape={"type": "cube"}), "type 'cube'"),
        (FieldSpec, whole(CUBE, shape={"radius_m": [1, 2]}), "needs a type"),
        (FieldSpec, whole(CUBE, sizes_m={"kind": "zipf"}), "kind 'zipf'"),
    ],
)
def test_errors_say_where(cls, config, message):
    with pytest.raises(ConfigError, match=message):
        from_config(cls, config)


def test_errors_are_value_errors():
    assert issubclass(ConfigError, ValueError)


def test_a_union_is_chosen_by_its_type_key():
    base = whole(CUBE)
    field = from_config(
        FieldSpec,
        {
            **base,
            "shape": {**base["shape"], "type": "box", "half_size_m": [1, 2, 3]},
            "sizes_m": {"kind": "uniform", "range": [1, 2]},
            "spin": {
                **base["spin"],
                "rate_rad_per_s": {"kind": "uniform", "range": [0.1, 0.2]},
                "axis": {
                    "type": "around_axis",
                    "axis": [0, 0, 1],
                    "axis_concentration": 4,
                },
            },
        },
    )
    assert field.shape.half_size_m == (1.0, 2.0, 3.0)
    assert field.spin.axis.axis_concentration == 4.0
    assert field.sizes_m == Distribution.uniform(1.0, 2.0)


# ── links ────────────────────────────────────────────────────────────────────


def test_a_file_link_is_the_file_with_the_keys_beside_it_on_top(tmp_path):
    (tmp_path / "sea.yaml").write_text(
        yaml.safe_dump(whole(OceanLook(), swell_amplitude_m=5, foam_depth_m=1))
    )
    data = {"ocean": {"file": "sea.yaml", "foam_depth_m": 2}}
    ocean = from_config(OceanLook, expand(data, tmp_path)["ocean"], tmp_path)
    assert (ocean.swell_amplitude_m, ocean.foam_depth_m) == (5.0, 2.0)


def test_links_nest(tmp_path):
    (tmp_path / "a.yaml").write_text("x: {file: b.yaml}\n")
    (tmp_path / "b.yaml").write_text("y: 1\n")
    assert expand({"file": "a.yaml"}, tmp_path) == {"x": {"y": 1}}


@pytest.mark.parametrize("name", ["../a.yaml", "sub/a.yaml", "/etc/a.yaml", ""])
def test_a_link_is_a_file_of_the_same_folder(tmp_path, name):
    with pytest.raises(ConfigError, match="plain file name"):
        expand({"file": name}, tmp_path)


def test_a_missing_link_and_a_circle_are_errors(tmp_path):
    with pytest.raises(ConfigError, match="gone.yaml"):
        expand({"file": "gone.yaml"}, tmp_path)
    (tmp_path / "a.yaml").write_text("x: {file: b.yaml}\n")
    (tmp_path / "b.yaml").write_text("x: {file: a.yaml}\n")
    with pytest.raises(ConfigError, match="circle"):
        expand({"file": "a.yaml"}, tmp_path)


def test_distribution_round_trips_every_kind():
    for d in (
        Distribution.uniform(1.0, 2.0),
        Distribution.normal(1.5, 0.2, 1.0, 2.0),
        Distribution.lognormal(1.5, 0.2, 1.0, 2.0),
        Distribution.power_law(3.0, 1.0, 2.0),
        Distribution.u_shaped(0.5, 1.0, 2.0, log=False),
        Distribution.table([1.0, 2.0, 3.0], [1.0, 0.5, 0.1]),
    ):
        assert from_config(Distribution, to_config(d)) == d
    assert math.isfinite(Distribution.power_law(3.0, 1.0, 2.0).hi)


def test_every_yaml_read_refuses_a_key_given_twice(tmp_path):
    """parse_yaml and load_yaml (the library's only YAML readers) are
    yaml.safe_load but for a key given twice, named with its line."""
    from world_builder.config import load_yaml

    assert parse_yaml("a: {b: 1}\nc: [1, 2]\n") == {"a": {"b": 1}, "c": [1, 2]}
    with pytest.raises(ConfigError, match=r"<text>: key 'b' given twice.*line 3"):
        parse_yaml("a:\n  b: 1\n  b: 2\n")
    path = tmp_path / "file.yaml"
    path.write_text("x: 1\ny: 2\nx: 3\n")
    with pytest.raises(ConfigError, match=r"file\.yaml: key 'x' given twice.*line 3"):
        load_yaml(path)
