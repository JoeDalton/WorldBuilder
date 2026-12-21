"""The clouds' light along a view ray (CloudSettings.light_refresh_*,
cloud_march.glsl's lightStale): taken again as the ray goes on, so a far
cloud behind a near one gets its own light (its sunset colour), not the
near one's; tuned by quality preset, cycled in the demo (L)."""

import math
import sys
from pathlib import Path

import pytest

from world_builder.clouds.cloud import CloudSettings
from world_builder.clouds.march import LIGHT_REFRESH_RADIUS
from world_builder.quality import LIVE, QualityLevel

SHADERS = Path(__file__).parents[1] / "src/world_builder/clouds/shaders"
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


def _takes(growth: float, least: float, first: float, last: float) -> int:
    """How many times lightStale takes the light along a ray of cloud
    samples every metre from *first* to *last* (its CPU twin)."""
    takes, lit_at, t = 1, first, first
    while t < last:
        t += 1.0
        if growth > 0.0 and t > max(growth * lit_at, lit_at + least):
            takes += 1
            lit_at = t
    return takes


def test_the_presets_go_from_coarse_to_fine():
    growth = {
        level: CloudSettings.preset(level).light_refresh_growth
        for level in QualityLevel
    }
    assert growth[QualityLevel.LOW] == 2.0 and growth[QualityLevel.MID] == 1.6
    assert growth[QualityLevel.HIGH] == 1.4 and growth[QualityLevel.ULTRA] == 1.25
    knobs = dict(CloudSettings.knobs())
    assert knobs["light_refresh_growth"].apply == LIVE
    assert 0.0 in knobs["light_refresh_growth"].choices.values()  # once a pixel
    assert LIGHT_REFRESH_RADIUS == 600e3


@pytest.mark.parametrize("growth", [2.0, 1.4, 1.25])
def test_the_takes_along_a_ray_are_bounded_by_its_distances_ratio(growth):
    """However much cloud a grazing ray crosses, the takes grow with the
    log of its far/near distance ratio, not its length."""
    takes = _takes(growth, 2000.0, 2000.0, 300e3)
    assert takes <= math.log(300e3 / 2000.0) / math.log(growth) + 2
    assert _takes(0.0, 2000.0, 2000.0, 300e3) == 1  # once a pixel


def test_the_shader_takes_the_light_again_in_both_loops():
    march = (SHADERS / "cloud_march.glsl").read_text()
    stale = march[march.index("bool lightStale(") :]
    stale = stale[: stale.index("\n}\n")]
    assert "uLightRefresh.y <= 0.0" in stale  # once a pixel
    assert "max(uLightRefresh.y * litAt, litAt + uLightRefresh.x)" in stale
    assert march.count("if (!lit || lightStale(t, litAt, p, litPlace))") == 2
    assert march.count("litAt = t;") == 2
    assert march.count("litPlace = lightPlace(p);") == 2


#: cloud_march.glsl's: the terminator's band of sun cosines, the steps of
#: the sun's cosine and of the height that make the light stale in it
BAND, COS_STEP, HEIGHT_STEP = 0.3, 0.01, 500.0


def _takes_across(cosines, heights, growth=1.4, least=2000.0, spacing=1000.0):
    """How many times lightStale takes the light along a ray whose samples,
    spacing metres apart from 100 km, see these sun cosines and heights."""
    t0 = 100e3
    takes, lit_at, lit = 1, t0, (cosines[0], heights[0])
    for i in range(1, len(cosines)):
        t = t0 + i * spacing
        moved = min(abs(cosines[i]), abs(lit[0])) < BAND and (
            abs(cosines[i] - lit[0]) > COS_STEP
            or abs(heights[i] - lit[1]) > HEIGHT_STEP
        )
        if t > max(growth * lit_at, lit_at + least) or moved:
            takes += 1
            lit_at, lit = t, (cosines[i], heights[i])
    return takes


def test_the_light_is_taken_again_across_the_terminator():
    """Near the terminator the light changes over kilometres (the planet's
    shadow, the reddening, twilight): a ray crossing it takes it again as the
    sun's cosine or the height moves, where the distance alone kept the
    entry's (arcs at the user's ice terminator pose)."""
    n = 30
    crossing = [0.05 - 0.004 * i for i in range(n)]  # 0.05 to -0.07
    level = [12e3] * n
    assert _takes_across(crossing, level) >= 10
    assert _takes_across([0.05] * n, [12e3 - 100.0 * i for i in range(n)]) >= 5


def test_far_from_the_terminator_the_distance_alone_takes_it():
    n = 30
    day = [0.8 - 0.004 * i for i in range(n)]
    falling = [12e3 - 100.0 * i for i in range(n)]
    assert _takes_across(day, falling) == 1


def test_the_shader_takes_the_terminator_band():
    march = (SHADERS / "cloud_march.glsl").read_text()
    stale = march[march.index("bool lightStale(") :]
    stale = stale[: stale.index("\n}\n")]
    assert f"const float LIGHT_REFRESH_BAND = {BAND};" in march
    assert f"const float LIGHT_REFRESH_COS = {COS_STEP};" in march
    assert f"const float LIGHT_REFRESH_HEIGHT = {HEIGHT_STEP};" in march
    assert "LIGHT_REFRESH_BAND" in stale and "LIGHT_REFRESH_COS" in stale
    assert "LIGHT_REFRESH_HEIGHT" in stale
