"""The looks the tests share: the shipped sun's magma (the library has no
default for it)."""

from world_builder.magma import MagmaLook, MagmaScale
from world_builder.sky.sun import SunSurfaceLook

#: The sun's magma, physical (a narrow range): granules, supergranules,
#: finer granules, in priority order
SOLAR_MAGMA = MagmaLook(
    t_min=5550.0,
    t_max=6300.0,
    scales=(
        MagmaScale(size=0.0015, weight=1.0, period_s=600.0),
        MagmaScale(size=0.045, weight=0.2, period_s=86400.0),
        MagmaScale(size=0.0007, weight=0.4, period_s=300.0),
    ),
    flow=0.6,
    flow_scale=10.0,
    seed=7,
)

#: The shipped sun's surface (every other knob its default)
SOLAR_SURFACE = SunSurfaceLook(magma=SOLAR_MAGMA)
