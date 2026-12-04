"""
Config files: the library's frozen dataclasses, read from and written to YAML.

A world file (:mod:`world_builder.world_file`) is made of these. Every field
of every look is a key of the same name (so every knob is exposed, and a
new field of a look is a new key with no code here); the one-line rules::

    key: value                    a number, string, bool or null
    key: [a, b, c]                a tuple (lists become tuples, recursively)
    key: {field: value, ...}      a dataclass (every field is written: there are
                                  no defaults in a file, a missing or unknown
                                  key is an error naming where it is; null
                                  says "none" for an optional field)
    key: {file: other.yaml}       the content of other.yaml, which sits in the
                                  same folder as the world file; keys beside
                                  ``file`` replace the file's own

The few types that are not plain dataclasses have a convention:

- a union of dataclasses (a field shape, a spin axis) is chosen by a ``type``
  key: ``box``, ``sphere``, ``annulus``, ``isotropic``, ``around_axis``;
- a :class:`Distribution` is ``{kind: power_law, q: 3.0, range: [50, 2000]}``
  (the factory of that name, with its arguments);
- an Enum is its value (``preset: hurricane``);
- ``sky.stars`` is the arguments of a :class:`Starfield`, or null for the
  default one; ``nebula.palette`` is a list of colours or a palette name;
- image paths (a stamp's ``heightmap``, a paint's ``mask``) are relative to
  the world file's folder;
- what a body gives its parts is not written in them: the weather's planet,
  the genera's weather (the cloud's own, else the default for its seed),
  its terrain's sea (its ``ocean`` given or not) and climate (the body's
  ``climate.temperature`` and ``climate.humidity``).

``from_config`` reads, ``to_config`` writes the same thing back
(``from_config(to_config(x)) == x``), and ``dump_yaml`` prints it.
"""

from __future__ import annotations

import enum
import os
import re
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from world_builder.asteroids.distributions import Distribution
from world_builder.clouds.synoptic.presets import WeatherPin
from world_builder.clouds.weather import WeatherSpec
from world_builder.sky.starfield import NEBULA_PALETTES, Starfield
from world_builder.terrain.planet import ClimateParams, PlanetSpec
from world_builder.terrain.stamps import DensityPaint, Paint, Stamp


class ConfigError(ValueError):
    """A config that is not valid; the message says where."""


# ── what the types do not say ────────────────────────────────────────────────

_PAIRS = typing.Optional[tuple[tuple[float, float], ...]]  # noqa: UP045
#: Fields annotated with a bare ``tuple``: what their elements are.
_FIELD_TYPES: dict[tuple[str, str], Any] = {
    ("PlanetSpec", "stamps"): tuple[Stamp, ...],
    ("PlanetSpec", "paints"): tuple[Paint, ...],
    ("PlanetSpec", "density_paints"): tuple[DensityPaint, ...],
    ("WeatherSpec", "pins"): tuple[WeatherPin, ...],
    ("WeatherSpec", "zonal"): _PAIRS,
    ("WeatherSpec", "jets"): _PAIRS,
    ("WeatherSpec", "cirrus_zonal"): _PAIRS,
}
#: Image paths: relative to the world file's folder in a file.
_PATHS = {("Stamp", "heightmap"), ("Paint", "mask"), ("DensityPaint", "mask")}
#: Fields a body hands to its parts: never in a file.
_INJECTED = {
    ("WeatherSpec", "planet"),
    ("GeneraSpec", "weather"),
    ("PlanetSpec", "has_ocean"),
    ("PlanetSpec", "climate"),
}
#: Injected fields a bare terrain (read outside a body) gives itself
_BODY_GIVES = {("PlanetSpec", "has_ocean"), ("PlanetSpec", "climate")}
#: Keys a file once had, and where they went: refused with that.
MIGRATE = "scripts/migrate_world.py converts old files"
_MOVED: dict[tuple[str, str], str] = {
    ("PlanetSpec", "has_ocean"): "the body has a sea when it has an ocean",
    ("PlanetSpec", "climate"): (
        "now the body's climate.temperature and climate.humidity, with explicit names"
    ),
    ("PlanetSpec", "reference_lat_deg"): "gone: the origin is lat 0, lon 0",
    ("PlanetSpec", "reference_lon_deg"): "gone: the origin is lat 0, lon 0",
    **{
        ("CoronaLook", key): "gone: the corona is always the dipole field's"
        for key in ("field", "streamers", "magnetic_field_shape", "ray_contrast")
    },
    ("BodyLook", "clouds"): (
        "now climate.weather.clouds, the weather climate.weather, the genera's "
        "keys in the clouds (cloud_type and cirrus gone: the weather decides)"
    ),
}
#: Keys renamed to say what they are: refused with their new name.
RENAMED: dict[tuple[str, str], str] = {
    ("BodyLook", "ambient"): "ground_ambient_light",
    ("FieldLook", "ambient"): "rock_ambient_light",
    ("FieldLook", "haze"): "draw_far_rocks_as_haze",
    ("StarLook", "gain_points"): "brightness_curve_points",
    ("AtmosphereParams", "sun_intensity"): "scattered_sunlight_gain",
    ("AtmosphereParams", "multiple_scattering"): "multiple_scattering_gain",
    ("AtmosphereParams", "mie_g"): "mie_anisotropy",
    ("AtmosphereParams", "sunset_radius_m"): "sunlight_slant_radius_m",
    ("OceanLook", "ripple_strength"): "reflection_ripple_strength",
    ("OceanLook", "wind_dir"): "wave_wind_direction",
    ("OceanLook", "wind_strength"): "wave_wind_alignment",
    ("OceanLook", "swell_scale_per_m"): "swell_frequency_per_m",
    ("OceanLook", "fm_depth_rad"): "swell_phase_modulation_rad",
    ("OceanLook", "foam_strength"): "foam_opacity",
    ("OceanLook", "near_band_m"): "near_look_fade_altitudes_m",
    ("OceanLook", "anchor_range_m"): "wave_reanchor_distance_m",
    ("PlanetSpec", "stratification_mps"): "buoyancy_height_product_mps",
    ("ElevationParams", "plates"): "tectonic_plate_count",
    ("ElevationParams", "plate_crust"): "plate_coast_pull",
    ("ElevationParams", "plate_uplift"): "convergent_edge_uplift",
    ("ElevationParams", "belt_width_m"): "mountain_belt_half_width_m",
    ("ElevationParams", "character_wavelength_m"): "roughness_region_wavelength_m",
    ("ElevationParams", "coast_wavelength_m"): "coast_style_wavelength_m",
    ("ElevationParams", "mountain_coverage"): "mountain_coverage_bias",
    ("ElevationParams", "dunes"): "has_dunes",
    ("ElevationParams", "tablelands"): "has_tablelands",
    ("ElevationParams", "dune_scale"): "dune_size_factor",
    ("ElevationParams", "stage_wavelength_m"): "erosion_stage_wavelength_m",
    ("ElevationParams", "table_cell_m"): "table_spacing_m",
    ("ElevationParams", "spire_cell_m"): "spire_spacing_m",
    ("ElevationParams", "stack_height_m"): "table_height_range_m",
    ("ElevationParams", "feature_scale"): "planetary_feature_scale",
    ("Stamp", "blend"): "blend_mode",
    ("Paint", "strength"): "paint_opacity",
    ("Paint", "tolerance"): "colour_match_tolerance",
    ("DensityPaint", "strength"): "paint_opacity",
    ("StarSurfaceLook", "limb_u"): "limb_darkening_linear",
    ("StarSurfaceLook", "limb_v"): "limb_darkening_quadratic",
    ("StarSurfaceLook", "spot_cover"): "sunspot_coverage",
    ("MagmaLook", "flow_scale"): "steering_noise_scale",
    ("CoronaLook", "falloff"): "falloff_exponent",
    ("CoronaLook", "helmet"): "helmet_brightening",
    ("CoronaLook", "holes"): "polar_hole_light",
    ("CoronaLook", "plumes"): "polar_plume_contrast",
    ("CoronaLook", "sheet_width"): "streamer_sheet_half_width",
    ("CoronaLook", "warp"): "streamer_sheet_fold",
    ("ProminenceLook", "count"): "alive_count",
    ("ProminenceLook", "arch"): "single_loop_share",
    ("ProminenceLook", "arcade"): "arcade_share",
    ("ProminenceLook", "hedgerow"): "hedgerow_share",
    ("ProminenceLook", "erupt"): "eruption_share",
    ("ProminenceLook", "thickness"): "tube_radius_ratio",
    ("ProminenceLook", "threads"): "threads_per_tube",
    ("ProminenceLook", "foot_glow"): "foot_brightening",
    ("SkyLook", "star_intensity"): "painted_map_radiance",
    ("SkyLook", "star_brightness"): "procedural_star_flux",
    ("SkyLook", "star_adaptation"): "star_dimming_by_sky",
    ("Starfield", "stars"): "star_count",
    ("Starfield", "red"): "red_star_share",
    ("Starfield", "blue"): "blue_star_share",
    ("ShapeSpec", "prototypes"): "prototype_count",
    ("ShapeSpec", "lumps"): "lump_amplitude",
    ("ShapeSpec", "ridges"): "ridge_amplitude",
    ("ShapeSpec", "bulges"): "bulge_amplitude",
    ("ShapeSpec", "bend"): "bend_amount",
    ("ShapeSpec", "warp"): "direction_twist",
    ("ShapeSpec", "facets"): "fragment_facet_count",
    ("ShapeSpec", "round_prototypes"): "round_prototype_share",
    ("ShapeSpec", "round_share"): "round_chance_by_size",
    ("ShapeSpec", "crooked_shares"): "crooked_kind_shares",
    ("SpinSpec", "size_exponent"): "spin_size_exponent",
    ("AroundAxis", "kappa"): "axis_concentration",
    ("Tumble", "fraction"): "tumbling_share",
    ("Tumble", "ratio"): "precession_ratio",
    ("Clumping", "softness"): "cluster_edge_softness",
    ("FieldSpec", "cell_factor"): "scatter_cell_factor",
}
#: Fields computed from the others: never in a file.
_DERIVED = {("PlanetSpec", "sea_bias")}
#: Fields a dataclass cannot give a type for (read by hand, below).
_HAND_READ = {("SkyLook", "stars")}


@dataclass
class Context:
    """What a read knows besides the text: the world file's folder, and the
    body being read (its planet and weather go to the parts that need them).

    :ivar base_dir: the world file's folder (links and image paths)
    :ivar planet: the planet of the body being read
    :ivar weather: the weather of its clouds, once read (None: the default
        weather for its planet)
    :ivar has_ocean: whether the body has an ``ocean`` (its terrain's
        :attr:`PlanetSpec.has_ocean`); None: not read inside a body
    :ivar climate: the body's temperatures and humidity (its terrain's
        :attr:`PlanetSpec.climate`); None: not read inside a body
    """

    base_dir: Path | None = None
    planet: PlanetSpec | None = None
    weather: WeatherSpec | None = None
    has_ocean: bool | None = None
    climate: ClimateParams | None = None

    def injected_weather(self) -> WeatherSpec:
        """:returns: the weather the genera use when not given their own"""
        if self.weather is not None:
            return self.weather
        if self.planet is None:
            raise ConfigError("weather needs a planet (it is read inside a body)")
        return WeatherSpec(self.planet)


# ── links ────────────────────────────────────────────────────────────────────


def expand(data: Any, base_dir: Path | None, stack: tuple[str, ...] = ()) -> Any:
    """Replace every ``{file: name.yaml, ...}`` by that file's content, the
    other keys on top, throughout *data*.

    :param base_dir: the folder the files are in (the world file's)
    :raises ConfigError: a file that is not a plain name in that folder, is
        missing, is not a mapping, or links back to itself
    """
    if isinstance(data, Mapping):
        if "file" in data:
            name = data["file"]
            if (
                not isinstance(name, str)
                or not name
                or Path(name).name != name
                or name in (".", "..")
            ):
                raise ConfigError(
                    f"file: {name!r} must be a plain file name in the folder "
                    "of the world file"
                )
            if base_dir is None:
                raise ConfigError(f"file: {name} needs a folder to look in")
            if name in stack:
                raise ConfigError(f"files link in a circle: {[*stack, name]}")
            try:
                loaded = load_yaml(base_dir / name)
            except OSError as error:
                raise ConfigError(f"file: {name}: {error.strerror}") from None
            if not isinstance(loaded, Mapping):
                raise ConfigError(f"file: {name} must hold a mapping")
            merged = {**loaded, **{k: v for k, v in data.items() if k != "file"}}
            return expand(merged, base_dir, (*stack, name))
        return {k: expand(v, base_dir, stack) for k, v in data.items()}
    if isinstance(data, list):
        return [expand(v, base_dir, stack) for v in data]
    return data


class _StrictLoader(yaml.SafeLoader):
    """YAML's safe loader, refusing a key given twice in a mapping (YAML
    keeps the last one without a word: a world file's exposure given twice
    went unseen)."""

    def construct_mapping(self, node, deep=False):
        seen: set = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                line = key_node.start_mark.line + 1
                raise ConfigError(
                    f"{self.name}: key {key!r} given twice (again on line {line})"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def parse_yaml(text: str, name: str = "<text>") -> Any:
    """Every YAML the library reads goes through here: :func:`yaml.safe_load`,
    but a key given twice in a mapping is a :class:`ConfigError`.

    :param name: what the error calls the text (a file's name)
    :returns: the document
    """
    loader = _StrictLoader(text)
    loader.name = name
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def load_yaml(path: Path | str) -> Any:
    """:returns: the YAML document in *path* (:func:`parse_yaml`), no links
    expanded (:func:`load_document` expands them)
    :raises OSError: the file cannot be read"""
    path = Path(path)
    return parse_yaml(path.read_text(), path.name)


def load_document(path: Path | str) -> dict:
    """:returns: the YAML mapping in *path*, its links expanded"""
    path = Path(path)
    data = load_yaml(path)
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: must hold a mapping")
    return expand(data, path.parent, (path.name,))


# ── reading ──────────────────────────────────────────────────────────────────


def from_config(
    cls: Any, data: Any, base_dir: Path | str | None = None, ctx: Context | None = None
) -> Any:
    """Build a *cls* from its config.

    :param cls: a dataclass (or any type this module reads)
    :param data: the parsed YAML
    :param base_dir: the world file's folder (links, image paths)
    :param ctx: what the surrounding body gives (see :class:`Context`)
    :raises ConfigError: on an unknown key, a missing or ill-typed value, or
        anything the dataclass itself refuses
    """
    ctx = ctx or Context(Path(base_dir) if base_dir is not None else None)
    return build(cls, expand(data, ctx.base_dir), ctx, cls.__name__)


def build(tp: Any, value: Any, ctx: Context, path: str) -> Any:
    """Read *value* as a *tp* (the recursion of :func:`from_config`; *path*
    names the place for errors)."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        members = [a for a in typing.get_args(tp) if a is not type(None)]
        if value is None:
            if len(members) < len(typing.get_args(tp)):
                return None
            raise ConfigError(f"{path}: needs a value")
        if len(members) == 1:
            return build(members[0], value, ctx, path)
        return _build_union(members, value, ctx, path)
    if tp is Any:
        return value
    if origin is tuple:
        return _build_tuple(typing.get_args(tp), value, ctx, path)
    if tp is tuple:
        return _plain(value, path)
    if not isinstance(tp, type):
        raise ConfigError(f"{path}: cannot read a {tp}")
    if isinstance(value, tp) and not isinstance(value, bool | int | float | str):
        return value  # already built (a body's planet)
    if issubclass(tp, enum.Enum):
        try:
            return tp(value)
        except ValueError:
            options = [m.value for m in tp]
            raise ConfigError(f"{path}: {value!r} is not one of {options}") from None
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: {value!r} is not true or false")
        return value
    if tp is int:
        return _int(value, path)
    if tp is float:
        return _float(value, path)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: {value!r} is not text")
        return value
    if tp is Distribution:
        return _build_distribution(value, path)
    if is_dataclass(tp):
        return _build_dataclass(tp, value, ctx, path)
    raise ConfigError(f"{path}: cannot read a {tp.__name__}")


def _float(value: Any, path: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{path}: {value!r} is not a number")
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):  # PyYAML reads 1e6 (no dot, no sign) as text
        try:
            return float(value)
        except ValueError:
            pass
    raise ConfigError(f"{path}: {value!r} is not a number")


def _int(value: Any, path: str) -> int:
    number = _float(value, path)
    if number != int(number):
        raise ConfigError(f"{path}: {value!r} is not a whole number")
    return int(number)


def _plain(value: Any, path: str) -> Any:
    """Lists to tuples, recursively (specs are hashable cache keys)."""
    if isinstance(value, list | tuple):
        return tuple(_plain(v, path) for v in value)
    return value


def _build_tuple(args: tuple, value: Any, ctx: Context, path: str) -> tuple:
    if not isinstance(value, list | tuple):
        raise ConfigError(f"{path}: {value!r} is not a list")
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(
            build(args[0], v, ctx, f"{path}[{i}]") for i, v in enumerate(value)
        )
    if len(args) != len(value):
        raise ConfigError(f"{path}: needs {len(args)} values, not {len(value)}")
    return tuple(
        build(a, v, ctx, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, value))
    )


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _build_union(members: list, value: Any, ctx: Context, path: str) -> Any:
    tags = {_snake(m.__name__): m for m in members if is_dataclass(m)}
    if len(tags) != len(members):
        raise ConfigError(f"{path}: cannot read a union of {members}")
    if not isinstance(value, Mapping) or "type" not in value:
        raise ConfigError(f"{path}: needs a type, one of {sorted(tags)}")
    kind = value["type"]
    if kind not in tags:
        raise ConfigError(f"{path}: type {kind!r} is not one of {sorted(tags)}")
    rest = {k: v for k, v in value.items() if k != "type"}
    return build(tags[kind], rest, ctx, path)


def _factories() -> dict[str, tuple[Any, tuple[str, ...]]]:
    d = Distribution
    return {
        "uniform": (d.uniform, ("lo", "hi")),
        "normal": (d.normal, ("mean", "sd", "lo", "hi")),
        "lognormal": (d.lognormal, ("median", "sigma", "lo", "hi")),
        "power_law": (d.power_law, ("q", "lo", "hi")),
        "u_shaped": (d.u_shaped, ("a", "lo", "hi", "log")),
        "table": (d.table, ("xs", "pdf")),
    }


def _build_distribution(value: Any, path: str) -> Distribution:
    if not isinstance(value, Mapping) or "kind" not in value:
        raise ConfigError(f"{path}: needs a kind, one of {sorted(_factories())}")
    kind = value["kind"]
    factories = _factories()
    if kind not in factories:
        raise ConfigError(f"{path}: kind {kind!r} is not one of {sorted(factories)}")
    factory, names = factories[kind]
    value = dict(value)
    if "range" in value:  # a file's [lo, hi]: the factory's lo and hi
        bounds = value.pop("range")
        if not isinstance(bounds, list | tuple) or len(bounds) != 2:
            raise ConfigError(f"{path}.range: needs [least, most]")
        value["lo"], value["hi"] = bounds
    elif "lo" in names and ("lo" in value or "hi" in value):
        raise ConfigError(f"{path}: give its bounds as range: [least, most]")
    unknown = set(value) - set(names) - {"kind"}
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)} for {kind}")
    required = names[:-1] if kind == "u_shaped" else names
    missing = [n for n in required if n not in value]
    if missing:
        missing = ["range" if n in ("lo", "hi") else n for n in missing]
        raise ConfigError(f"{path}: a {kind} needs {sorted(set(missing))}")
    args = {}
    for name in names:
        if name in value:
            v = value[name]
            if name == "log":
                args[name] = bool(v)
            elif name in ("xs", "pdf"):
                args[name] = [_float(x, f"{path}.{name}") for x in v]
            else:
                args[name] = _float(v, f"{path}.{name}")
    try:
        return factory(**args)
    except (ValueError, IndexError) as error:
        raise ConfigError(f"{path}: {error}") from None


def _stars(value: Any, path: str) -> Starfield | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: stars are a mapping of a Starfield's arguments")
    known = {
        "seed": int,
        "star_count": int,
        "galactic_pole": None,
        "glow_size": int,
        "nebula_scale": float,
        "nebula_coverage": float,
        "red_star_share": float,
        "blue_star_share": float,
    }
    for key in sorted(value):
        renamed = RENAMED.get(("Starfield", key))
        if renamed is not None:
            raise ConfigError(f"{path}.{key}: renamed to {renamed} ({MIGRATE})")
    unknown = set(value) - set(known)
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    args = {}
    for k, v in value.items():
        if k == "galactic_pole":
            args[k] = tuple(_float(x, f"{path}.{k}") for x in v)
        elif known[k] is int:
            args[k] = _int(v, f"{path}.{k}")
        else:
            args[k] = _float(v, f"{path}.{k}")
    stars = Starfield(**args)
    stars.config = args  # what it was made from, to write it back
    return stars


def _build_dataclass(cls: type, value: Any, ctx: Context, path: str) -> Any:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: needs a mapping of {cls.__name__}'s fields")
    name = cls.__name__
    value = dict(value)
    if name == "NebulaStyle" and isinstance(value.get("palette"), str):
        palette = value["palette"]
        if palette not in NEBULA_PALETTES:
            raise ConfigError(
                f"{path}.palette: {palette!r} is not one of {sorted(NEBULA_PALETTES)}"
            )
        value["palette"] = NEBULA_PALETTES[palette]
    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in fields(cls) if f.init}
    for key in sorted(value):
        moved = _MOVED.get((name, key))
        if (name, key) in _BODY_GIVES and ctx.has_ocean is None:
            moved = None  # a bare terrain (no body) gives its own
        if moved is not None:
            raise ConfigError(f"{path}.{key}: {moved} ({MIGRATE})")
        renamed = RENAMED.get((name, key))
        if renamed is not None:
            raise ConfigError(f"{path}.{key}: renamed to {renamed} ({MIGRATE})")
    unknown = set(value) - set(known)
    if unknown:
        raise ConfigError(
            f"{path}: unknown keys {sorted(unknown)} (a {name} has {sorted(known)})"
        )
    kwargs = {}
    for fname, f in known.items():
        key = (name, fname)
        where = f"{path}.{fname}"
        if key in _DERIVED:
            if fname in value:
                raise ConfigError(f"{where}: is computed, not given")
            continue
        if key in _INJECTED and not (key in _BODY_GIVES and fname in value):
            if fname in value and not (name == "GeneraSpec"):
                raise ConfigError(f"{where}: comes from the body, not the file")
            if fname not in value:
                kwargs[fname] = _injected(key, ctx, where)
                continue
        if fname in value:
            if key in _HAND_READ:
                kwargs[fname] = _stars(value[fname], where)
                continue
            tp = _FIELD_TYPES.get(key, hints[fname])
            read = build(tp, value[fname], ctx, where)
            if key in _PATHS:
                read = _resolve_path(read, ctx)
            kwargs[fname] = read
        else:
            raise ConfigError(f"{where}: is required")
    try:
        obj = cls(**kwargs)
    except (ValueError, TypeError) as error:
        raise ConfigError(f"{path}: {error}") from None
    return obj


def _injected(key: tuple[str, str], ctx: Context, where: str) -> Any:
    if key == ("PlanetSpec", "has_ocean"):
        # Outside a body (a bare PlanetSpec config, without the key): the
        # field's default
        return True if ctx.has_ocean is None else ctx.has_ocean
    if key == ("PlanetSpec", "climate"):
        return ClimateParams() if ctx.climate is None else ctx.climate
    if key == ("WeatherSpec", "planet"):
        if ctx.planet is None:
            raise ConfigError(f"{where}: weather is read inside a body, with a planet")
        return ctx.planet
    return ctx.injected_weather()


def _resolve_path(value: str, ctx: Context) -> str:
    if ctx.base_dir is None:
        return value
    return str((ctx.base_dir / value).resolve())


# ── writing ──────────────────────────────────────────────────────────────────


def to_config(obj: Any, base_dir: Path | str | None = None, ctx: Context | None = None):
    """The config of *obj*: what :func:`from_config` reads back to an equal
    object. Plain dicts, lists, numbers, strings, bools and None.

    :param base_dir: image paths are written relative to this folder
    :param ctx: the body *obj* is in (its planet and weather are not written)
    """
    ctx = ctx or Context(Path(base_dir) if base_dir is not None else None)
    return _dump(obj, ctx, "")


def _dump(obj: Any, ctx: Context, path: str) -> Any:
    if obj is None or isinstance(obj, bool | str):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, int | float):
        return obj
    if isinstance(obj, list | tuple):
        return [_dump(v, ctx, path) for v in obj]
    if isinstance(obj, dict):
        return {k: _dump(v, ctx, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, Distribution):
        return _dump_distribution(obj)
    if is_dataclass(obj):
        return _dump_dataclass(obj, ctx, path)
    raise ConfigError(f"{path}: cannot write a {type(obj).__name__}")


def _dump_distribution(d: Distribution) -> dict:
    p = d.params
    out: dict[str, Any] = {"kind": d.kind}
    bounds = {"range": [d.lo, d.hi]}
    if d.kind == "uniform":
        out |= bounds
    elif d.kind == "normal":
        out |= {"mean": p[0], "sd": p[1], **bounds}
    elif d.kind == "lognormal":
        out |= {"median": p[0], "sigma": p[1], **bounds}
    elif d.kind == "power_law":
        out |= {"q": p[0], **bounds}
    elif d.kind == "u_shaped":
        out |= {"a": p[0], **bounds, "log": bool(p[1])}
    else:
        out |= {"xs": list(p[0]), "pdf": list(p[1])}
    return out


def _union_tagged(hint: Any) -> bool:
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        members = [a for a in typing.get_args(hint) if is_dataclass(a)]
        return len(members) > 1
    return False


def _dump_dataclass(obj: Any, ctx: Context, path: str) -> dict:
    cls = type(obj)
    name = cls.__name__
    hints = typing.get_type_hints(cls)
    out: dict[str, Any] = {}
    for f in fields(cls):
        if not f.init:
            continue
        key = (name, f.name)
        if key in _DERIVED:
            continue
        value = getattr(obj, f.name)
        if key == ("WeatherSpec", "planet"):
            continue
        if key in _BODY_GIVES and ctx.planet is obj:
            continue  # the body's (its ocean, its climate)
        if key == ("GeneraSpec", "weather") and value == ctx.injected_weather():
            continue
        if key in _HAND_READ:
            if value is not None and not hasattr(value, "config"):
                raise ConfigError(
                    f"{path}.{f.name}: only a Starfield read from a config can be "
                    "written"
                )
            out[f.name] = None if value is None else _dump(value.config, ctx, path)
            continue
        dumped = _dump(value, ctx, f"{path}.{f.name}")
        if key in _PATHS:
            dumped = _relative(dumped, ctx)
        out[f.name] = dumped
        hint = hints[f.name]
        if _union_tagged(hint):
            out[f.name] = {"type": _snake(type(value).__name__), **dumped}
        elif _union_tagged_items(hint):
            out[f.name] = [
                {"type": _snake(type(v).__name__), **d}
                for v, d in zip(value, dumped, strict=True)
            ]
    return out


def _union_tagged_items(hint: Any) -> bool:
    """Whether *hint* is ``tuple[A | B, ...]`` of dataclasses (each item
    tagged with its type)."""
    if typing.get_origin(hint) is not tuple:
        return False
    args = typing.get_args(hint)
    return len(args) == 2 and args[1] is Ellipsis and _union_tagged(args[0])


def _relative(value: str, ctx: Context) -> str:
    if ctx.base_dir is None:
        return value
    # Forward slashes whatever the platform: a world file reads the same on all
    return Path(os.path.relpath(value, ctx.base_dir)).as_posix()


# ── printing ─────────────────────────────────────────────────────────────────


class _Dumper(yaml.SafeDumper):
    """Short lists of numbers on one line, one key per line otherwise."""

    def represent_sequence(self, tag, sequence, flow_style=None):
        flat = all(not isinstance(v, list | dict) for v in sequence)
        return super().represent_sequence(tag, sequence, flow_style=flat)


def dump_yaml(config: Any) -> str:
    """:returns: *config* (from :func:`to_config`) as YAML text"""
    return yaml.dump(
        config, Dumper=_Dumper, sort_keys=False, default_flow_style=False, width=88
    )
