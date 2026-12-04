"""Shared cloud test fixtures: a plain field (2 km isotropic
features over a 1 km slab, no depth, no anvil, no cells) for the tests of
the field's and the march's maths, and the clouds of the convective genus
alone on a weather's cover (``CloudSettings.genera`` "convective")."""

from dataclasses import replace

from world_builder.clouds.genera import GeneraSpec
from world_builder.clouds.noise import (
    MIE_ASYMMETRY_WATER,
    CloudOptics,
    DensityField,
    delta_eddington,
    field_offset,
)
from world_builder.clouds.weather import WeatherSpec

#: Scattered fair-weather puffs, well below the percolation point
TEST_FIELD = DensityField(
    slab=(1000.0, 1000.0),
    noise_scale=(0.002, 0.002, 0.002),
    coverage=0.3,
    edge_softness=1.3,
    base_ramp=6.0,
    offset=field_offset(0),
)
TEST_OPTICS = CloudOptics(
    shadow_strength=0.3,
    forward_gain=8.0,
    forward_anisotropy=delta_eddington(MIE_ASYMMETRY_WATER),
)


def convective_only(weather: WeatherSpec, **changes) -> GeneraSpec:
    """The convective genus alone on *weather*'s cover, no feature (*changes*
    over it: ``cirrus_weather=True`` for the weather's cirrus above)."""
    return replace(GeneraSpec(weather, features=(), genera=("convective",)), **changes)
