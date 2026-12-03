"""The looks the tests share: the shipped sun's magma (the library has no
default for it)."""

from world_builder.magma import MagmaLook, MagmaScale
from world_builder.sky.sun import StarSurfaceLook

#: The sun's magma, fiery (red to white, the cool end's brightness
#: compressed): granules, supergranules, finer granules, in priority order
SOLAR_MAGMA = MagmaLook(
    temperature_k=(800.0, 5500.0),
    contrast=0.12,
    scales=(
        MagmaScale(size_radii=0.0015, weight=1.0, period_s=20.0),
        MagmaScale(size_radii=0.045, weight=0.6, period_s=600.0),
        MagmaScale(size_radii=0.0007, weight=0.4, period_s=10.0),
    ),
    flow_texels=2.0,
    steering_noise_scale=10.0,
    seed=7,
)

#: The shipped sun's surface (every other knob its default)
SOLAR_SURFACE = StarSurfaceLook(magma=SOLAR_MAGMA)
