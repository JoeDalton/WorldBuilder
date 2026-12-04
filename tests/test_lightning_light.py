"""
Lightning's light on the scene (world_builder.lightning_light,
shaders/lightning_light.glsl): the line light's closed forms against the
integrals they close, the shared inputs, and the receivers' shaders.
"""

import re
from pathlib import Path

import numpy as np
import pytest
from panda3d.core import NodePath

from world_builder.lightning_light import (
    MAX_BOLT_LIGHTS,
    BoltLight,
    bind_lightning_light,
    clear_lightning_light,
    lightning_light_state,
    segment_fluence,
    segment_irradiance,
    set_lightning_light,
)

SRC = Path(__file__).resolve().parent.parent / "src" / "world_builder"


def _quadrature(x, n, a, b, samples=200_000):
    """The irradiance integral, by the midpoint rule: (n . l) / r^2 along
    the line, the parts behind the surface counted negative (as the closed
    form does), clamped at 0."""
    s = (np.arange(samples) + 0.5) / samples
    p = a + s[:, None] * (b - a)
    v = p - x
    r = np.linalg.norm(v, axis=1)
    ds = np.linalg.norm(b - a) / samples
    return max(float(np.sum((v @ n) / r**3) * ds), 0.0)


@pytest.mark.parametrize(
    "x, n",
    [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # under the bolt's foot, facing up
        ((800.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # off to the side
        ((800.0, 300.0, 0.0), (-0.6, 0.0, 0.8)),  # a slope toward it
        ((3000.0, 0.0, 500.0), (-1.0, 0.0, 0.0)),  # a wall facing it
    ],
)
def test_irradiance_closes_its_integral(x, n):
    a, b = np.array([50.0, 0.0, 3000.0]), np.array([0.0, 0.0, 20.0])
    x, n = np.array(x), np.array(n) / np.linalg.norm(n)
    assert float(segment_irradiance(x, n, a, b)) == pytest.approx(
        _quadrature(x, n, a, b), rel=1e-3
    )


def test_irradiance_falls_as_one_over_distance_from_a_long_line():
    a, b = np.array([0.0, -1e6, 0.0]), np.array([0.0, 1e6, 0.0])
    n = np.array([-1.0, 0.0, 0.0])
    near = float(segment_irradiance(np.array([100.0, 0.0, 0.0]), n, a, b))
    far = float(segment_irradiance(np.array([200.0, 0.0, 0.0]), n, a, b))
    assert near == pytest.approx(2.0 / 100.0, rel=1e-6)  # 2 I / h
    assert far == pytest.approx(near / 2.0, rel=1e-6)


def test_no_light_on_a_surface_facing_away():
    a, b = np.array([0.0, 0.0, 3000.0]), np.array([0.0, 0.0, 10.0])
    assert (
        float(segment_irradiance(np.zeros(3), np.array([0.0, 0.0, -1.0]), a, b)) == 0.0
    )


def test_radius_holds_the_light_near_the_line():
    a, b = np.array([0.0, 0.0, 3000.0]), np.array([0.0, 0.0, 0.0])
    x, n = np.array([0.01, 0.0, 1500.0]), np.array([-1.0, 0.0, 0.0])
    assert np.isfinite(segment_irradiance(x, n, a, b, radius=5.0))
    assert float(segment_irradiance(x, n, a, b, radius=5.0)) <= 2.0 / 5.0 + 1e-9


def test_fluence_closes_its_integral():
    a, b = np.array([50.0, 0.0, 3000.0]), np.array([0.0, 0.0, 20.0])
    x = np.array([700.0, 200.0, 5.0])
    s = (np.arange(200_000) + 0.5) / 200_000
    p = a + s[:, None] * (b - a)
    r2 = np.sum((p - x) ** 2, axis=1)
    expected = float(np.sum(1.0 / r2) * np.linalg.norm(b - a) / len(s))
    assert float(segment_fluence(x, a, b)) == pytest.approx(expected, rel=1e-4)


def test_inputs_set_and_cleared():
    node = NodePath("lit")
    bind_lightning_light(node)
    bolts = [BoltLight((0, 0, 1000), (0, 0, 0), (300, 300, 300)) for _ in range(3)]
    set_lightning_light(bolts, ambient=(0.1, 0.2, 0.3))
    count, ambient = lightning_light_state()
    assert count == MAX_BOLT_LIGHTS  # the rest dropped
    np.testing.assert_allclose(ambient, (0.1, 0.2, 0.3), rtol=1e-6)
    clear_lightning_light()
    count, ambient = lightning_light_state()
    assert count == 0 and not ambient.any()


def test_shaders_take_the_light():
    glsl = (SRC / "shaders" / "lightning_light.glsl").read_text()
    shader = int(re.search(r"const int MAX_BOLT_LIGHTS = (\d+);", glsl).group(1))
    assert shader == MAX_BOLT_LIGHTS
    terrain = SRC / "terrain" / "shaders"
    assert "lightning_light.glsl" in (terrain / "terrain_light.glsl").read_text()
    assert (
        "lightningDiffuse(vRelPos, surfaceN, lightUp)"
        in (terrain / "terrain_frag.glsl").read_text()
    )
    for tree in ("tree_mesh.vert", "tree_impostor.vert"):
        assert "vSky += lightningOmni(relPos);" in (terrain / tree).read_text()
    model = (SRC / "objects" / "shaders" / "model_main.glsl").read_text()
    assert "lightning_light.glsl" in model
    assert model.count("lightningDiffuse(vRelPos, N, up)") == 2  # PBR and simple
    assert "lightningGlint(" in model
