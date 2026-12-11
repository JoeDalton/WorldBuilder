"""
Tileable 3-D noise volumes, built once on the CPU and drawn from textures,
and their CPU samplers (the twins of the GPU's trilinear, repeat-wrapped
reads): the clouds' value noise (:func:`value_noise_volume`, the density's
octaves), curl noise (:func:`curl_noise_volume`, the billows' bend) and
Worley cells (:func:`worley_volume`, the recipe genera's), and the magma's
RGBA volume read (:func:`sample_rgba_volume`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import SamplerState, Texture

from world_builder.noise.native import native_library

# Volume resolution, and the random lattice it is upsampled from. NOISE_SIZE must be
# a multiple of NOISE_LATTICE so the result tiles.
NOISE_SIZE = 64
NOISE_LATTICE = 16

#: One octave of weight 1 at scale 1, unshifted: :func:`sample_volume` through
#: the native fbm (``x * 1.0 + 0.0`` is ``x``: the same samples).
_ONE = (1.0,)
_ZERO = ((0.0, 0.0, 0.0),)


def _axis_weights(size: int, lattice: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:returns: (i0, i1, t) wrapping lattice indices and smoothstep weights."""
    coord = np.arange(size, dtype=np.float64) * (lattice / size)
    i0 = np.floor(coord).astype(np.int64) % lattice
    frac = coord - np.floor(coord)
    # Smoothstep keeps the field C1 across lattice cells: a narrow threshold window
    # would show every crease of a plain linear upsample.
    return i0, (i0 + 1) % lattice, (frac * frac * (3.0 - 2.0 * frac)).astype(np.float32)


def value_noise_volume(
    size: int = NOISE_SIZE, lattice: int = NOISE_LATTICE, seed: int = 0
) -> np.ndarray:
    """One tileable octave of 3D value noise, normalised to [0,1].

    Value noise, as the reference shader uses: the lattice's blobbiness is what the
    low octaves carry the formations with.

    :returns: (size, size, size) float32, indexed [z, y, x]
    """
    if size % lattice != 0:
        raise ValueError(f"size {size} must be a whole multiple of lattice {lattice}")

    rng = np.random.default_rng(seed)
    grid = rng.random((lattice, lattice, lattice), dtype=np.float32)
    i0, i1, t = _axis_weights(size, lattice)

    # Separable lerps, x then y then z: identical arithmetic to a per-corner blend.
    gx = grid[:, :, i0] + (grid[:, :, i1] - grid[:, :, i0]) * t[None, None, :]
    gy = gx[:, i0, :] + (gx[:, i1, :] - gx[:, i0, :]) * t[None, :, None]
    volume = gy[i0] + (gy[i1] - gy[i0]) * t[:, None, None]

    # Span the full [0,1]: the threshold window is absolute, and the upload is 8-bit.
    lo, hi = float(volume.min()), float(volume.max())
    return ((volume - lo) / max(hi - lo, 1e-9)).astype(np.float32)


#: The curl noise's texels per side, and its value-noise lattice per side.
CURL_SIZE = 32
CURL_LATTICE = 4


def curl_noise_volume(
    size: int = CURL_SIZE, lattice: int = CURL_LATTICE, seed: int = 11
) -> np.ndarray:
    """A tileable 3D curl noise: the curl of three value-noise potentials
    (periodic central differences), each component scaled by the largest
    so it spans [-1, 1]. Divergence-free, so the billows it bends swirl
    without bunching or thinning: their mean and spread hold (EVE-Redux bends
    its detail noise by one).

    :returns: (size, size, size, 3) float32 (x, y, z), indexed [z, y, x]
    """
    potential = [value_noise_volume(size, lattice, seed + k) for k in range(3)]

    def d(field: np.ndarray, axis: int) -> np.ndarray:
        return 0.5 * (np.roll(field, -1, axis) - np.roll(field, 1, axis))

    # Axes of a volume [z, y, x]: x is 2, y 1, z 0.
    px, py, pz = potential
    curl = np.stack(
        [d(pz, 1) - d(py, 0), d(px, 0) - d(pz, 2), d(py, 2) - d(px, 1)], axis=-1
    )
    return (curl / max(float(np.abs(curl).max()), 1e-9)).astype(np.float32)


def build_curl_texture(curl: np.ndarray) -> Texture:
    """A :func:`curl_noise_volume` as a repeat-wrapped, linearly filtered RGB8 3D
    texture: each component as ``(c + 1) / 2``."""
    size = curl.shape[0]
    texture = Texture("cloud_curl")
    texture.setup_3d_texture(size, size, size, Texture.T_unsigned_byte, Texture.F_rgb)
    texels = np.round((curl[..., ::-1] + 1.0) * 127.5).clip(0, 255)  # RAM is BGR
    texture.set_ram_image(np.ascontiguousarray(texels, np.uint8).tobytes())
    for set_wrap in (texture.set_wrap_u, texture.set_wrap_v, texture.set_wrap_w):
        set_wrap(Texture.WM_repeat)
    texture.set_magfilter(SamplerState.FT_linear)
    texture.set_minfilter(SamplerState.FT_linear)
    return texture


def quantise(volume: np.ndarray) -> np.ndarray:
    """:returns: *volume* rounded to the 8 bits per texel the GPU copy stores, so
    CPU placement and GPU drawing cannot drift apart at the silhouette."""
    return (np.round(volume * 255.0) / 255.0).astype(np.float32)


def build_noise_texture(volume: np.ndarray) -> Texture:
    """Wrap a noise volume in a repeat-wrapped, linearly filtered 3D texture.

    Needs no graphics context. A 3D RAM image is page-major, i.e. numpy's [z, y, x].

    :param volume: a (n, n, n) volume in [0,1], quantised or not
    """
    size = volume.shape[0]
    texture = Texture("cloud_noise")
    texture.setup_3d_texture(size, size, size, Texture.T_unsigned_byte, Texture.F_red)
    texture.set_ram_image(
        np.ascontiguousarray(np.round(volume * 255.0), np.uint8).tobytes()
    )
    for set_wrap in (texture.set_wrap_u, texture.set_wrap_v, texture.set_wrap_w):
        set_wrap(Texture.WM_repeat)
    texture.set_magfilter(SamplerState.FT_linear)
    # NOT mipmapped: a 3D mip chain averages the 16x octave away to a constant.
    texture.set_minfilter(SamplerState.FT_linear)
    return texture


def sample_volume(volume: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Sample *volume* as ``texture(cloudNoise, coord / NOISE_SIZE)`` does:
    trilinear and repeat-wrapped, including hardware linear's half-texel offset
    (coordinate u addresses texel centre u*size - 0.5). Getting that wrong shifts
    every octave by half its texel (250 m for the lowest cumulus octave), moving
    placement off the drawn cloud.

    :param volume: (n, n, n) float array indexed [z, y, x]
    :param coords: (..., 3) sample positions in noise coords
    """
    native = native_library()
    if native is not None and volume.dtype == np.float32:
        return native.volume_fbm(volume, coords, _ONE, _ONE, _ZERO, 1, 0.0)
    size = volume.shape[0]
    coords = np.asarray(coords, dtype=np.float64)
    texel = coords - 0.5
    base = np.floor(texel)
    frac = texel - base
    i0 = base.astype(np.int64) % size
    i1 = (i0 + 1) % size
    x0, y0, z0 = i0[..., 0], i0[..., 1], i0[..., 2]
    x1, y1, z1 = i1[..., 0], i1[..., 1], i1[..., 2]
    tx, ty, tz = frac[..., 0], frac[..., 1], frac[..., 2]

    c000, c100 = volume[z0, y0, x0], volume[z0, y0, x1]
    c010, c110 = volume[z0, y1, x0], volume[z0, y1, x1]
    c001, c101 = volume[z1, y0, x0], volume[z1, y0, x1]
    c011, c111 = volume[z1, y1, x0], volume[z1, y1, x1]
    c00 = c000 + (c100 - c000) * tx
    c01 = c010 + (c110 - c010) * tx
    c10 = c001 + (c101 - c001) * tx
    c11 = c011 + (c111 - c011) * tx
    c0 = c00 + (c01 - c00) * ty
    c1 = c10 + (c11 - c10) * ty
    return c0 + (c1 - c0) * tz


#: The Worley volume's texels per side and cells per side (8 texels a cell),
#: and its seed. MUST match WORLEY_CELLS in cloud_field.glsl.
WORLEY_SIZE = 64
WORLEY_CELLS = 8
WORLEY_SEED = 23


def worley_points(cells: int = WORLEY_CELLS, seed: int = WORLEY_SEED) -> np.ndarray:
    """The Worley volume's feature points: one per cell, jittered anywhere in
    it, in cell units.

    :returns: (cells, cells, cells, 3) float64 (x, y, z), indexed [z, y, x]
    """
    rng = np.random.default_rng(seed)
    index = np.indices((cells, cells, cells)).transpose(1, 2, 3, 0)[..., ::-1]
    return index + rng.random((cells, cells, cells, 3))


def worley_volume(
    size: int = WORLEY_SIZE, cells: int = WORLEY_CELLS, seed: int = WORLEY_SEED
) -> np.ndarray:
    """A tileable Worley (cellular) noise: at each texel's centre the distance
    to the nearest feature point (F1) and the second nearest (F2), one point
    per cell (:func:`worley_points`), the volume wrapping, in cells (about
    [0, 1] for F1). ``1 - F1`` is closed cells, bright at their points.

    :returns: (size, size, size, 2) float32 (F1, F2), indexed [z, y, x]
    """
    if size % cells != 0:
        raise ValueError(f"size {size} must be a whole multiple of cells {cells}")
    points = worley_points(cells, seed)
    centre = (np.arange(size) + 0.5) * (cells / size)
    z, y, x = np.meshgrid(centre, centre, centre, indexing="ij")
    at = np.stack([x, y, z], axis=-1)
    home = np.floor(at).astype(np.int64)
    f1 = np.full(at.shape[:-1], np.inf)
    f2 = np.full(at.shape[:-1], np.inf)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cell = home + np.array([dx, dy, dz])
                wrapped = cell % cells
                point = points[wrapped[..., 2], wrapped[..., 1], wrapped[..., 0]]
                d = np.linalg.norm(point + (cell - wrapped) - at, axis=-1)
                f2 = np.where(d < f1, f1, np.minimum(f2, d))
                f1 = np.minimum(f1, d)
    return np.stack([f1, f2], axis=-1).astype(np.float32)


def build_cells_texture(volume: np.ndarray) -> Texture:
    """A :func:`worley_volume` as a repeat-wrapped, linearly filtered RG32F
    3D texture (``cloudCells``): r F1, g F2."""
    size = volume.shape[0]
    texture = Texture("cloud_cells")
    texture.setup_3d_texture(size, size, size, Texture.T_float, Texture.F_rg32)
    texture.set_ram_image(np.ascontiguousarray(volume, np.float32).tobytes())
    for set_wrap in (texture.set_wrap_u, texture.set_wrap_v, texture.set_wrap_w):
        set_wrap(Texture.WM_repeat)
    texture.set_magfilter(SamplerState.FT_linear)
    texture.set_minfilter(SamplerState.FT_linear)
    return texture


def sample_cells(cells: np.ndarray, at: np.ndarray) -> np.ndarray:
    """F1 of a :func:`worley_volume` at positions in cells, as the shader's
    ``texture(cloudCells, at / WORLEY_CELLS).r`` (trilinear, repeat-wrapped).

    :param at: (..., 3) positions, in cells
    """
    size = cells.shape[0]
    per = size / WORLEY_CELLS
    f1 = np.ascontiguousarray(cells[..., 0], dtype=np.float32)
    return sample_volume(f1, np.asarray(at, dtype=np.float64) * per)


def sample_cell_edges(cells: np.ndarray, at: np.ndarray) -> np.ndarray:
    """``F2 - F1`` of a :func:`worley_volume` at positions in cells (the
    shader's ``recipeCellEdges``: both trilinear, then their difference)."""
    size = cells.shape[0]
    per = size / WORLEY_CELLS
    edges = np.ascontiguousarray(cells[..., 1] - cells[..., 0], dtype=np.float32)
    return sample_volume(edges, np.asarray(at, dtype=np.float64) * per)


def sample_rgba_volume(volume: np.ndarray, coords: ArrayLike) -> np.ndarray:
    """An RGBA volume (the magma's, (n, n, n, 4)) as
    ``texture(sampler3D, coords / size)`` (linear, repeat, no
    mipmaps): *coords* (..., 3) in texels (x, y, z), texel i's centre at
    i + 0.5.

    :returns: (..., 4) in [0, 1]
    """
    size = volume.shape[0]
    c = np.asarray(coords, dtype=np.float64) - 0.5
    base = np.floor(c)
    t = c - base
    i0 = base.astype(np.int64) % size
    i1 = (i0 + 1) % size
    out = 0.0
    for dz in (0, 1):
        z = i1[..., 2] if dz else i0[..., 2]
        wz = t[..., 2] if dz else 1.0 - t[..., 2]
        for dy in (0, 1):
            y = i1[..., 1] if dy else i0[..., 1]
            wy = t[..., 1] if dy else 1.0 - t[..., 1]
            for dx in (0, 1):
                x = i1[..., 0] if dx else i0[..., 0]
                wx = t[..., 0] if dx else 1.0 - t[..., 0]
                out = out + (wz * wy * wx)[..., None] * volume[z, y, x]
    return out / 255.0
