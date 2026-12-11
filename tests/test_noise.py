"""world_builder.noise's shared pieces: the corner blend and the fade every
value noise uses, the 2-D slice of value_noise (the forest's), the
lightning's key hash, the shaders' float hash (hash_float.glsl, read back
from the GPU), the 2-D value noise of the sea and the heat shimmer
(noise_2d.glsl), the one volume sampler, and two reasons the package's
docstring gives for keeping copies apart."""

from pathlib import Path

import numpy as np
import pytest
from test_atmosphere_tables import _evaluate

from world_builder.atmosphere import Atmospheres
from world_builder.noise import hashing
from world_builder.noise.value import lattice_blend, quintic_fade, value_noise
from world_builder.noise.volumes import sample_volume

SRC = Path(__file__).resolve().parents[1] / "src" / "world_builder"
SHADERS = SRC / "shaders"


# ── the blend and the fade ───────────────────────────────────────────────────


def test_the_quintic_fade_is_flat_at_its_ends_and_keeps_the_dtype():
    f = np.linspace(0.0, 1.0, 101, dtype=np.float32)
    w = quintic_fade(f)
    assert w.dtype == np.float32
    assert w[0] == 0.0 and w[-1] == 1.0 and w[50] == pytest.approx(0.5)
    assert np.all(np.diff(w) >= 0.0)
    slope = np.gradient(w.astype(np.float64), f.astype(np.float64))
    assert abs(slope[0]) < 1e-3 and abs(slope[-1]) < 1e-3  # C1 (and C2)


def test_the_lattice_blend_is_the_gpu_s_nested_mix():
    rng = np.random.default_rng(1)
    corners = rng.random((2, 2, 2, 50))
    t = rng.random((3, 50))

    def at(dx, dy, dz):
        return corners[dx, dy, dz]

    def mix(a, b, w):
        return a + (b - a) * w

    want = mix(
        mix(
            mix(at(0, 0, 0), at(1, 0, 0), t[0]),
            mix(at(0, 1, 0), at(1, 1, 0), t[0]),
            t[1],
        ),
        mix(
            mix(at(0, 0, 1), at(1, 0, 1), t[0]),
            mix(at(0, 1, 1), at(1, 1, 1), t[0]),
            t[1],
        ),
        t[2],
    )
    np.testing.assert_array_equal(lattice_blend(at, tuple(t)), want)
    # at a corner, that corner's value
    zero, one = np.zeros(50), np.ones(50)
    np.testing.assert_array_equal(lattice_blend(at, (one, zero, one)), at(1, 0, 1))


# ── value noise in 2-D (the forest's groves) ─────────────────────────────────


def test_2d_value_noise_is_the_z_0_slice_of_the_3d_noise():
    p = np.random.default_rng(2).uniform(-500.0, 500.0, size=(4000, 2))
    flat = value_noise(p, 977)
    slice_ = value_noise(np.concatenate([p, np.zeros((len(p), 1))], axis=1), 977)
    np.testing.assert_array_equal(flat, slice_)  # bit for bit
    assert flat.min() >= 0.0 and flat.max() <= 1.0
    assert flat.mean() == pytest.approx(0.5, abs=0.02)
    assert not np.array_equal(flat, value_noise(p, 978))  # its own per seed


# ── the lightning's key hash ─────────────────────────────────────────────────


def test_the_key_hash_is_uniform_stable_and_tells_keys_apart():
    keys = [(a, b, 3.0) for a in range(60) for b in range(60)]
    h = np.array([hashing.key_hash(*k) for k in keys])
    assert h.min() >= 0.0 and h.max() < 1.0
    assert h.mean() == pytest.approx(0.5, abs=0.02)
    assert len(np.unique(h)) == len(keys)  # no two slots alike
    assert hashing.key_hash(4, 7, 3.0) == hashing.key_hash(4.0, 7.0, 3)
    assert hashing.key_hash(4, 7, 3.0) != hashing.key_hash(7, 4, 3.0)  # ordered
    assert hashing.key_hash(4, 7) != hashing.key_hash(4, 7, 0.0)  # by length


# ── the shaders' float hash and 2-D value noise, on the CPU ──────────────────


def _value_noise_2d(p):
    """noise_2d.glsl's valueNoise2D in float32 (no runtime twin: nothing on
    the CPU reads the sea's or the shimmer's texture)."""
    p = np.asarray(p, dtype=np.float32)
    i = np.floor(p)
    f = p - i
    u = f * f * (np.float32(3.0) - np.float32(2.0) * f)

    def at(dx, dy):
        c = i + np.array([dx, dy], dtype=np.float32)
        return hashing.hash_float(c[..., [0, 1, 0]])

    return lattice_blend(at, (u[..., 0], u[..., 1]))


def test_the_float_hash_is_uniform_in_float32():
    cells = np.stack(np.meshgrid(np.arange(-150, 150), np.arange(-150, 150)), -1)
    h = hashing.hash_float(cells.reshape(-1, 2)[:, [0, 1, 0]].astype(np.float32))
    assert h.dtype == np.float32
    assert h.min() >= 0.0 and h.max() < 1.0
    assert h.mean() == pytest.approx(0.5, abs=0.01)
    counts, _ = np.histogram(h, bins=10, range=(0.0, 1.0))
    assert counts.min() > 0.9 * counts.mean()  # flat


def test_the_2d_value_noise_s_mean_is_the_sea_s_noise_mean():
    """sea.glsl fades its streaks and foam to NOISE_MEAN once sub-pixel: the
    mean of its two octaves of valueNoise2D (0.6 and 0.4), over any span."""
    sea = (SRC / "ocean" / "shaders" / "sea.glsl").read_text()
    mean = float(sea.split("#define NOISE_MEAN")[1].split()[0])
    rng = np.random.default_rng(4)
    for span in (1e2, 1e4):
        p = rng.uniform(-span, span, size=(400_000, 2)).astype(np.float32)
        q = p * np.float32(2.1) + np.array([5.3, 1.7], dtype=np.float32)
        fbm = _value_noise_2d(p) * 0.6 + _value_noise_2d(q) * 0.4
        assert fbm.mean() == pytest.approx(mean, abs=0.005)


def test_the_shaders_share_one_float_hash_and_one_2d_noise():
    noise_1d = (SHADERS / "noise_1d.glsl").read_text()
    noise_2d = (SHADERS / "noise_2d.glsl").read_text()
    for text in (noise_1d, noise_2d):
        assert '#pragma include "hash_float.glsl"' in text
    assert "float hashFloat(vec3 p3)" in (SHADERS / "hash_float.glsl").read_text()
    assert "float valueNoise2D(vec2 p)" in noise_2d
    sea = (SRC / "ocean" / "shaders" / "sea.glsl").read_text()
    shimmer = (SRC / "post" / "shaders" / "heat_shimmer.frag").read_text()
    for text in (sea, shimmer):
        assert '#pragma include "../../shaders/noise_2d.glsl"' in text
        assert "valueNoise2D(" in text
        assert "Hash(" not in text  # no hash of their own any more


# ── on the GPU ───────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def window(showbase):
    """The session's ShowBase with an offscreen window; skipped where none
    can be opened."""
    if showbase.win is None:
        try:
            showbase.openMainWindow(type="offscreen", size=(64, 64))
        except Exception as error:  # no GL context here
            pytest.skip(f"no offscreen window: {error}")
    if showbase.win is None:
        pytest.skip("no offscreen window")
    return showbase


def _gpu(window, tmp_path, expression, inputs):
    rows = np.zeros((len(inputs), 4))
    rows[:, : np.shape(inputs)[1]] = inputs
    prelude = f'#pragma include "{SHADERS}/noise_2d.glsl"\n'
    return _evaluate(window, tmp_path, Atmospheres(), expression, rows, prelude)


def _wrapped(a, b):
    """|a - b| on the unit circle: a hash's fract may wrap the other way on
    the GPU (its own rounding of the last product)."""
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def test_the_gpu_s_float_hash_is_the_twin(window, tmp_path):
    cells = np.random.default_rng(5).integers(-2000, 2000, size=(256, 3))
    got = _gpu(window, tmp_path, "vec3(hashFloat(q.xyz), 0.0, 0.0)", cells)
    want = hashing.hash_float(cells.astype(np.float32))
    assert _wrapped(got[:, 0], want).max() < 2e-3


def test_the_gpu_s_2d_value_noise_is_the_reference(window, tmp_path):
    p = np.random.default_rng(6).uniform(-300.0, 300.0, size=(256, 2))
    got = _gpu(window, tmp_path, "vec3(valueNoise2D(q.xy), 0.0, 0.0)", p)
    np.testing.assert_allclose(got[:, 0], _value_noise_2d(p), atol=2e-3)


# ── the one volume sampler ───────────────────────────────────────────────────


def test_one_sampler_reads_float_and_8_bit_volumes_alike():
    rng = np.random.default_rng(7)
    rgba = rng.integers(0, 256, size=(8, 8, 8, 4), dtype=np.uint8)
    coords = rng.uniform(-2.0, 2.0, size=(500, 3))
    as_bytes = sample_volume(rgba, coords)
    as_floats = sample_volume(rgba.astype(np.float64) / 255.0, coords)
    assert as_bytes.shape == (500, 4)
    np.testing.assert_allclose(as_bytes, as_floats, atol=1e-12)
    # a texel's centre (coords in texels, x y z) reads that texel ([z, y, x])
    centre = np.array([[3.5, 5.5, 2.5]])
    np.testing.assert_allclose(sample_volume(rgba, centre)[0], rgba[2, 5, 3] / 255.0)
    # one channel, float32: the clouds' volume, repeat-wrapped
    cloud = rng.random((8, 8, 8), dtype=np.float32)
    np.testing.assert_allclose(
        sample_volume(cloud, coords), sample_volume(cloud, coords + 8.0), atol=1e-6
    )


# ── why copies stay apart (the package's docstring) ──────────────────────────


def test_the_lattice_hash_collides_where_the_cell_hash_does_not():
    """cell_hash exists because lattice_hash's xor of products gives cells
    (-1, 1, 0) and (1, -1, 0) one hash: a scatter would repeat them."""
    i, j, k = np.array([-1, 1]), np.array([1, -1]), np.array([0, 0])
    seed = hashing.mix_seed(3)
    lattice = hashing.lattice_hash(i, j, k, seed)
    assert lattice[0] == lattice[1]
    cells = np.stack([i, j, k], axis=1)
    cell = hashing.cell_hash(cells, seed)
    assert cell[0] != cell[1]


def test_the_swell_keeps_its_own_hash_in_its_three_copies():
    """The swell's hash is not pcg3d, on purpose (the merge was dropped):
    the GPU's and C's copies carry the same constants as the numpy one."""
    glsl = (SHADERS / "noise_swell.glsl").read_text()
    c = (SRC / "terrain" / "native" / "swell.h").read_text()
    for constant in ("8da6b343", "d8163841", "cb1ab31f", "7feb352d", "846ca68b"):
        assert constant in glsl.lower() and constant in c.lower()
    cells = np.arange(-4, 4)
    h = hashing.swell_lattice(cells, cells * 3, cells * 7)
    assert h.min() >= 0.0 and h.max() < 1.0 and len(np.unique(h)) == len(cells)
