"""
noise.py — The cloud density field, as data.

A cloud type's shape is ONE continuous world-space density function that every
billboard fragment of that type samples (shaders/cloud_field.glsl, included by
cloud.frag). This module owns that function: the tileable noise octave it is built
from, the per-type parameters that shape it (:class:`DensityField`), and a NumPy
evaluator that reproduces the shader's result exactly over a planet
(:func:`density_on_sphere`), so placement can be driven by the very field that is
drawn. It also owns the coverage calibration (:func:`sphere_column_peaks`), the
phase function and the packing of a type into the shaders' ``layerParams``
(:func:`pack_layer_params`).

Density must be a function of world position ALONE — never per cloud — or
overlapping billboards disagree about where the boundary is. Design notes:
docs/source/clouds.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike
from panda3d.core import SamplerState, Texture

from world_builder.terrain.noise import native_library
from world_builder.utils import clamp

# Volume resolution, and the random lattice it is upsampled from. NOISE_SIZE must be
# a multiple of NOISE_LATTICE so the result tiles.
NOISE_SIZE = 64
NOISE_LATTICE = 16

# Noise units per lattice cell: one feature of one octave. Divide by noise_scale
# for metres.
NOISE_FEATURE = NOISE_SIZE / NOISE_LATTICE

# Per-octave offsets, so the octaves never re-align into a grid. MUST match
# OCTAVE_n_OFFSET in cloud_field.glsl (a test reads the shader), or billboards get
# placed where the shader draws no cloud.
OCTAVE_OFFSETS = (
    (0.0, 0.0, 0.0),
    (0.31, 0.73, 0.19),
    (-0.57, 0.11, 0.83),
    (0.67, -0.29, 0.41),
)
# The two finest octaves are turned off the noise's axes (rotations, columns
# listed, applied to the scaled coords before the offset). Value noise has its
# lattice's planes in it, flat spots and creases; at their few hundred metres
# they drew stacked slices and interference lines across a tower's face seen
# at a grazing angle (the billows are turned for the same reason). MUST match
# OCTAVE_n_TURN in cloud_field.glsl (a test reads the shader).
OCTAVE_TURNS = (
    None,
    None,
    ((0.36, 0.48, -0.8), (-0.8, 0.6, 0.0), (0.48, 0.64, 0.6)),
    ((0.6, 0.0, 0.8), (0.64, 0.6, -0.48), (-0.48, 0.8, 0.36)),
)


def _turned(coords: np.ndarray, index: int) -> np.ndarray:
    """An octave's coords turned (:data:`OCTAVE_TURNS`): the shader's
    ``mat3(columns) * coord``."""
    turn = OCTAVE_TURNS[index] if index < len(OCTAVE_TURNS) else None
    if turn is None:
        return coords
    return np.asarray(coords, dtype=np.float64) @ np.asarray(turn)


#: Samples of a swirl's angular speed, from its eye to its reach
#: (cloud_swirl.glsl's SWIRL_SAMPLES: a test reads it).
SWIRL_SAMPLES = 16
#: A swirl's angular speed tapers to 0 from this share of its reach to the
#: reach (cloud_swirl.glsl's SWIRL_TAPER).
SWIRL_TAPER = (0.6, 1.0)


def swirl_points(points: ArrayLike, swirl: tuple | None) -> np.ndarray:
    """*points* (planet frame) turned about the eyes of tropical cyclones
    (cloud_swirl.glsl's ``swirlPoint``): where a swirling cloud's noise is
    read. A point at angle a from an eye, within its reach, turns about the
    eye's axis by ``-omega(a / reach) tau`` (the noise read there, the clouds
    carried the other way: counterclockwise for omega > 0, seen from above),
    omega tapering to 0 at the reach from :data:`SWIRL_TAPER` of it (no seam
    with the rigid wind outside).

    :param swirl: ``(tau, swirls)``, *tau* the phase's time (seconds) and
        each swirl ``(eye, reach, omega)``: the eye's unit direction, the
        reach (radians), the angular speeds (rad/s) at :data:`SWIRL_SAMPLES`
        from the eye to the reach, sample k at ``(k / (SWIRL_SAMPLES - 1))**2``
        of the reach (dense near the eyewall); None: none
    """
    points = np.array(points, dtype=np.float64)
    if not swirl:
        return points
    tau, swirls = swirl
    flat = points.reshape(-1, 3)
    grid = np.linspace(0.0, 1.0, SWIRL_SAMPLES) ** 2
    for eye, reach, omega in swirls:
        e = np.asarray(eye, dtype=np.float64)
        n = flat / np.linalg.norm(flat, axis=1, keepdims=True)
        u = np.arccos(np.clip(n @ e, -1.0, 1.0)) / reach
        inside = u < 1.0
        if not inside.any():
            continue
        x = np.clip((u[inside] - SWIRL_TAPER[0]) / (1.0 - SWIRL_TAPER[0]), 0.0, 1.0)
        taper = 1.0 - x * x * (3.0 - 2.0 * x)
        angle = -np.interp(u[inside], grid, np.asarray(omega)) * taper * tau
        q = flat[inside]
        c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
        along = (q @ e)[:, None] * e
        flat[inside] = q * c + np.cross(e, q) * s + along * (1.0 - c)
    return flat.reshape(points.shape)


def hp_blend(
    a: ArrayLike, b: ArrayLike, w_a: float, w_b: float, mean: float
) -> np.ndarray:
    """Two samples of one noise blended keeping its spread (Heitz and
    Neyret's histogram-preserving blend: cloud_swirl.glsl's ``swirlBlend``):
    the swirl's two phases, so the coverage holds through the fades."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    norm = math.hypot(w_a, w_b)
    return mean + (w_a * (a - mean) + w_b * (b - mean)) / norm


def field_coords(points: ArrayLike, spec: "DensityField") -> np.ndarray:
    """The noise coordinates of planet-frame *points* (metres) in *spec*'s
    field: swirled about the cyclones' eyes (:attr:`DensityField.swirl`),
    turned by its wind (:attr:`DensityField.spin`), scaled, offset
    (cloud_field.glsl's ``noiseCoord``)."""
    points = swirl_points(points, spec.swirl)
    if spec.spin is not None:
        points = points @ np.asarray(spec.spin, dtype=np.float64).reshape(3, 3).T
    return points * np.asarray(spec.noise_scale) + np.asarray(spec.offset)


def spun(points: ArrayLike, spec: "DensityField") -> np.ndarray:
    """*points* swirled and turned by *spec*'s wind
    (:attr:`DensityField.swirl`, :attr:`DensityField.spin`): where its noise
    is read (the recipe genera's positions)."""
    points = swirl_points(points, spec.swirl)
    if spec.spin is None:
        return points
    return points @ np.asarray(spec.spin, dtype=np.float64).reshape(3, 3).T


def octave_offsets(spec: "DensityField") -> tuple:
    """Each octave's noise-space offset: :data:`OCTAVE_OFFSETS`, octaves 2-4
    moved by :attr:`DensityField.octave_shifts` (the shader's
    ``OCTAVE_n_OFFSET`` plus ``uGenusMotion``'s)."""
    if not spec.octave_shifts:
        return OCTAVE_OFFSETS
    out = [OCTAVE_OFFSETS[0]]
    for index in range(1, len(OCTAVE_OFFSETS)):
        shift = (
            spec.octave_shifts[index - 1]
            if index - 1 < len(spec.octave_shifts)
            else (0, 0, 0)
        )
        out.append(
            tuple(float(a) + float(b) for a, b in zip(OCTAVE_OFFSETS[index], shift))
        )
    return tuple(out)


#: One octave of weight 1 at scale 1, unshifted: :func:`sample_volume` through
#: the native fbm (``x * 1.0 + 0.0`` is ``x``: the same samples).
_ONE = (1.0,)
_ZERO = ((0.0, 0.0, 0.0),)

#: Coverage calibration resolution (see :func:`sphere_column_peaks`): columns
#: (COVERAGE_GRID squared) and levels through the slab.
COVERAGE_GRID = 96
COVERAGE_LEVELS = 32

#: vec4s of a field's parameters in the layerParams uniform array (a genus's
#: first rows: GENUS_VEC4S). Must match cloud_field.glsl.
LAYER_VEC4S = 13

#: A convective field's cell octave (:attr:`DensityField.cell_weight`): its
#: scale over the first octave's (four times its features: 8 km for cumulus),
#: and its offset. MUST match CELL_SCALE / CELL_OFFSET in cloud_field.glsl.
CELL_SCALE = 0.25
CELL_OFFSET = (0.13, 0.59, 0.37)


@dataclass(frozen=True)
class DensityField:
    """The density field of ONE cloud type: a slab of sky and how it is carved.

    Frozen, because the GPU copy is packed once and must not drift from it.

    slab            (base_z, thickness) metres, shared by every cloud of the type
    density         optical density per metre of fully-dense cloud
    noise_scale     world metres → noise coords, per axis (anisotropy → cirrus)
    octave_scales   the four fbm octave frequencies
    octave_weights  the four octave amplitudes
    coverage        fraction of the slab's columns (zenith-projected) that hold
                    cloud at any height — the authored amount of cloud
    edge_softness   smoothstep window width, in standard deviations of this field's
                    fbm (see :func:`fbm_sigma`); narrow = crisp cauliflower edge
    threshold       (lo, hi) window DERIVED from coverage and edge_softness against
                    a noise volume; None until :func:`with_threshold`
    base_ramp       how abruptly density fills in above the base (flat undersides)
    top_erosion     how far the threshold rises by the slab top (bulging tops)
    top_exponent    the curve of that rise
    offset          noise-space translation decorrelating types that share one
                    volume (see :func:`field_offset`)

    A convective field's clouds grow with the weather's convective DEPTH (0
    to 1, a cube map: :mod:`genera`), from fair-weather cumulus to
    cumulonimbus; the three are neutral by default (no depth):

    min_top         the clouds' top at depth 0, as a share of the slab; the
                    top rises with depth to the slab's (the profile above,
                    lift and base, follows the local top: :func:`top_fraction`)
    anvil           at depth 1, how far the threshold falls just under the
                    top, in fbm units: the cloud spreads there, an anvil;
                    above 0, the anvil's shelf too: a smooth lens under the
                    top (:data:`SHELF_BAND`), spread past its tower by the
                    weather's fourth channel (:func:`shelf_lift`)
    cell_weight     at depth 1, the weight of a cell octave :data:`CELL_SCALE`
                    of the first: towers kilometres wide
    shelf_shift     the shelf's fbm shift, DERIVED like the threshold
                    (:func:`with_shelf`)
    deep_exponent   the threshold's rise's exponent at depth 1 (linear in
                    depth from ``top_exponent``); None = ``top_exponent``.
                    Higher: the threshold stays low up the column and rises
                    late, so the clouds reach their local top (towers)
    deep_erosion    the threshold's rise at depth 1 (linear from
                    ``top_erosion``); None = ``top_erosion``
    cell_power      the cell octave's weight grows as depth ** this (1:
                    linear); below 1, a congestus is gathered into towers

    Its motion at a time (:mod:`motion`: :func:`motion.moved_field`), none
    by default; the GPU takes it from uniforms (``uCloudSpin``,
    ``uGenusMotion``), not from the packed parameters:

    spin            the wind's turn, a 3 x 3 rotation (row-major, 9 floats):
                    the noise is read at ``spin @ p``, the weather at ``p``
                    (:func:`field_coords`); None = none
    octave_shifts   extra noise-space offsets of octaves 2, 3 and 4, added to
                    :data:`OCTAVE_OFFSETS` (:func:`octave_offsets`): octave
                    2's drift and the fine octaves' boiling; () = none
    swirl           the turn about tropical cyclones' eyes at one phase
                    (:func:`swirl_points`; ``uSwirl``...): None = none
                    nearly as a cumulonimbus is
    """

    slab: tuple = (1000.0, 600.0)
    density: float = 0.03
    noise_scale: tuple = (0.001, 0.001, 0.001)
    octave_scales: tuple = (1.0, 2.0, 7.0, 16.0)
    octave_weights: tuple = (0.5, 0.25, 0.125, 0.0625)
    coverage: float = 0.29
    edge_softness: float = 0.48
    threshold: tuple | None = None
    base_ramp: float = 5.0
    top_erosion: float = 0.40
    top_exponent: float = 3.0
    offset: tuple = (0.0, 0.0, 0.0)
    min_top: float = 1.0
    anvil: float = 0.0
    cell_weight: float = 0.0
    shelf_shift: float = 0.0
    deep_exponent: float | None = None
    deep_erosion: float | None = None
    cell_power: float = 1.0
    spin: tuple | None = None
    octave_shifts: tuple = ()
    swirl: tuple | None = None

    @property
    def feature_size(self) -> tuple:
        """:returns: per-axis world size in metres of the field's largest feature."""
        return tuple(NOISE_FEATURE / s for s in self.noise_scale)


@dataclass(frozen=True)
class CloudOptics:
    """How light travels through ONE cloud type. Per-fragment only, so unlike the
    field it can be changed live.

    sun_steps           steps of the per-fragment sun march (0 = no self-shadow)
    sun_step_length     metres per step; steps x length ≈ one cloud's depth
    shadow_strength     scales the sunward optical depth (1 = physical)
    multiple_scattering sky-coloured, NOT phase-weighted fill for shadowed cloud
    powder_strength     empirical darkening of optically thin cloud (0 = off)
    powder_length       metres turning LOCAL density into the powder's optical depth
    max_optical_depth   cap on what one billboard contributes, so a quad never
                        becomes a hard-edged opaque blob
    forward_gain        brightness looking into the sun, relative to side-on (1)
    backward_gain       brightness with the sun behind you, relative to side-on
    forward_anisotropy  forward lobe's Henyey-Greenstein g: the falloff SHAPE only;
                        the gains are pinned by :func:`phase_weights`
    octave_gain         a second order of scattering (Wrenninge's octaves, the
                        multiple-scattering lobe EVE-Redux's clouds add): the
                        share of the sunlight it takes from the first order
                        (0 = none; side-lit in full sun keeps its brightness)
    octave_attenuation  the share of the sunward optical depth the second order
                        sees (light scattered on its way goes deeper); its
                        phase is half-way to isotropic
    """

    sun_steps: int = 4
    sun_step_length: float = 160.0
    shadow_strength: float = 1.0
    multiple_scattering: float = 0.12
    powder_strength: float = 0.6
    powder_length: float = 200.0
    max_optical_depth: float = 1.5
    forward_gain: float = 4.72
    backward_gain: float = 1.52
    forward_anisotropy: float = 0.4
    octave_gain: float = 0.3
    octave_attenuation: float = 0.5


#: Anisotropy of the phase function's fixed backward lobe.
BACKWARD_ANISOTROPY = -0.4
#: The HG peak diverges as g → 1. The CLAMPED value is what gets packed, so the
#: shader evaluates the same basis the weights were solved against.
FORWARD_ANISOTROPY_MAX = 0.95
#: Single-scattering Mie asymmetry of cloud droplets (OPAC); see delta_eddington.
MIE_ASYMMETRY_WATER = 0.85
MIE_ASYMMETRY_ICE = 0.80


def delta_eddington(asymmetry: float, applicability: float = 1.0) -> float:
    """The delta-Eddington similarity scaling, ``g -> g / (1 + g)``.

    Raw Mie asymmetry fed to a single-scattering shader saturates the sunward sky;
    the scaled value stands in for the flatter phase function multiple scattering
    produces (water 0.85 → 0.46). Thin cloud is near single scattering, so
    *applicability* (1 = thick, 0 = thin) blends back toward the raw value.
    """
    scaled = asymmetry / (1.0 + asymmetry)
    return asymmetry + (scaled - asymmetry) * applicability


def henyey_greenstein(cos_angle: ArrayLike, anisotropy: float) -> np.ndarray | float:
    """The Henyey-Greenstein phase function, matching the shader's ``hgPhase``.

    :param cos_angle: cosine between the light and the view ray (1 = into the light)
    :param anisotropy: the lobe's g; positive scatters forward
    """
    g = anisotropy
    g2 = g * g
    return 0.25 * (1.0 - g2) * (1.0 + g2 - 2.0 * g * np.asarray(cos_angle)) ** -1.5


def clamped_anisotropy(optics: CloudOptics) -> float:
    """:returns: the forward anisotropy in force, shared by solve, pack and CPU."""
    return clamp(optics.forward_anisotropy, 0.0, FORWARD_ANISOTROPY_MAX)


def _basis(g: float, cos_angle: ArrayLike) -> np.ndarray:
    """:returns: (..., 3) forward-lobe, backward-lobe and isotropic phase terms."""
    cos_angle = np.asarray(cos_angle, dtype=np.float64)
    return np.stack(
        [
            henyey_greenstein(cos_angle, g),
            henyey_greenstein(cos_angle, BACKWARD_ANISOTROPY),
            np.full_like(cos_angle, 0.25),
        ],
        axis=-1,
    )


def phase_weights(optics: CloudOptics) -> tuple[float, ...]:
    """Solve the three lobe weights that hit this type's gains exactly.

    Two lobes alone leave one degree of freedom for two observables, so the forward
    and backward brightness fight each other. The isotropic term makes it an exact
    3x3 solve pinning 0° → forward_gain, 180° → backward_gain, 90° → 1.

    :returns: (forward, backward, isotropic) weights
    :raises ValueError: if the phase would go negative anywhere (a dark hole)
    """
    g = clamped_anisotropy(optics)
    weights = np.linalg.solve(
        _basis(g, [1.0, -1.0, 0.0]),
        np.array([optics.forward_gain, optics.backward_gain, 1.0]),
    )
    # Check the whole range: a dip would fall between the pinned angles.
    sweep = _basis(g, np.linspace(-1.0, 1.0, 361)) @ weights
    if sweep.min() < 0.0:
        raise ValueError(
            f"forward_gain={optics.forward_gain} with "
            f"backward_gain={optics.backward_gain} makes the phase function go "
            f"negative ({sweep.min():.3f}) at some angle, which renders as a dark "
            "hole. Move the gains closer together, or raise forward_anisotropy to "
            "concentrate the forward lobe."
        )
    return tuple(float(w) for w in weights)


def phase(optics: CloudOptics, cos_angle: ArrayLike) -> np.ndarray | float:
    """The shader's phase function on the CPU; 1 when side-lit (90°).

    :param cos_angle: cosine between the sun and the view ray (1 = into the sun)
    """
    basis = _basis(clamped_anisotropy(optics), cos_angle)
    forward, backward, isotropic = phase_weights(optics)
    return (
        basis[..., 0] * forward + basis[..., 1] * backward + basis[..., 2] * isotropic
    )


def field_offset(seed: int) -> tuple[float, float, float]:
    """:returns: a decorrelating (x, y, z) noise-space offset for a cloud type.

    A shifted copy of the stationary, repeat-wrapped volume is an independent field
    with identical statistics, for the cost of one add.
    """
    rng = np.random.default_rng(0x51EED ^ int(seed))
    return tuple(float(v) for v in rng.uniform(0.0, NOISE_SIZE, 3))


# ── The noise volume ───────────────────────────────────────────────────────────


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


# ── The field, evaluated on the CPU exactly as the shader evaluates it ─────────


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


def fbm(
    volume: np.ndarray,
    coords: np.ndarray,
    spec: DensityField,
    octaves: int = 4,
    octave_mean: float | None = None,
) -> np.ndarray:
    """The four-octave fbm of the shader (cloud_field.glsl's two coarse
    octaves and ``highOctaves``).

    :param volume: the noise octave, indexed [z, y, x]
    :param coords: (..., 3) noise coords (world * noise_scale + offset)
    :param spec: the field (its octave scales and weights)
    :param octaves: octaves evaluated (2-4); the finer ones count as their
        mean, so dropping them keeps the fbm's mean (the far shells' saving;
        see :func:`sphere.octave_offset` for the spread)
    :param octave_mean: the noise's mean; None = *volume*'s
    :returns: (...) raw fbm, in [0, sum of the weights]
    """
    if octave_mean is None:
        octave_mean = float(volume.mean())
    # zip() below: as many octaves as the shortest of the three
    offsets = octave_offsets(spec)
    count = min(len(spec.octave_scales), len(spec.octave_weights), len(offsets))
    native = native_library()
    if native is not None and volume.dtype == np.float32:
        # The unturned octaves in one call, each turned one in its own, on
        # its turned coords (a rotation commutes with the scale).
        plain = min(count, 2)
        total = native.volume_fbm(
            volume,
            coords,
            spec.octave_scales[:plain],
            spec.octave_weights[:plain],
            offsets[:plain],
            min(octaves, plain),
            octave_mean,
        )
        for index in range(plain, count):
            weight = spec.octave_weights[index]
            if index >= octaves:
                total = total + octave_mean * weight
                continue
            total = total + native.volume_fbm(
                volume,
                _turned(coords, index),
                spec.octave_scales[index : index + 1],
                (weight,),
                offsets[index : index + 1],
                1,
                octave_mean,
            )
        return total
    total = np.zeros(np.shape(coords)[:-1], dtype=np.float64)
    for index, (scale, weight, offset) in enumerate(
        zip(spec.octave_scales, spec.octave_weights, offsets)
    ):
        if index < octaves:
            turned = _turned(coords, index) * scale
            sample = sample_volume(volume, turned + np.asarray(offset))
            total += sample * weight
        else:
            total += octave_mean * weight
    return total


def top_fraction(spec: DensityField, depth: ArrayLike = 0.0) -> np.ndarray | float:
    """The clouds' local top, as a share of the slab, at convective *depth*
    (:attr:`DensityField.min_top`: 1 for a field with no depth)."""
    return spec.min_top + (1.0 - spec.min_top) * np.clip(depth, 0.0, 1.0)


def _smoothstep(lo: float, hi: float, x: ArrayLike) -> np.ndarray:
    t = np.clip((np.asarray(x) - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


#: The anvil (:attr:`DensityField.anvil`): the convective depth it grows
#: over, and the band under the local top it spreads in. MUST match
#: cloud_field.glsl's thresholdLift.
ANVIL_DEPTH = (0.6, 1.0)
ANVIL_BAND = (0.7, 0.95)
#: How much wider the threshold's window is deep in the anvil
#: (:func:`anvil_weight` 1), in windows: its edges soft. MUST match
#: cloud_field.glsl.
ANVIL_SOFTEN = 1.0
#: The band under the local top the anvil smooths over (:func:`anvil_weight`),
#: a share of it: ahead of :data:`ANVIL_BAND`, so the cloud is already smooth
#: where it starts to spread (over the same band, the spread's underside kept
#: the tower's lumps). MUST match cloud_field.glsl's anvilWeight.
ANVIL_SMOOTH_BAND = (0.5, 0.75)
#: The anvil's (and its shelf's) two coarse octaves are read at this share of
#: the field's frequency, from an offset decorrelating them from the cell
#: octave's (which reads the same volume at :data:`CELL_SCALE`): features
#: four times wider, ~8 km for the convective field. Smooth anvils are
#: smooth over kilometres; at the tower's own scale both stayed lumpy.
#: MUST match cloud_field.glsl.
ANVIL_SCALE = 0.25
ANVIL_OFFSET = (0.71, 0.29, 0.53)


def deep_profile(spec: DensityField, depth: ArrayLike = 0.0) -> tuple:
    """The threshold's rise's (exponent, erosion) at convective *depth*:
    ``top_exponent`` and ``top_erosion`` at depth 0, linear to
    :attr:`DensityField.deep_exponent` and ``deep_erosion`` at 1 (each the
    depth-0 value when None). MUST match cloud_field.glsl's thresholdLift."""
    d = np.clip(depth, 0.0, 1.0)
    exponent = spec.top_exponent
    if spec.deep_exponent is not None:
        exponent = exponent + (spec.deep_exponent - exponent) * d
    erosion = spec.top_erosion
    if spec.deep_erosion is not None:
        erosion = erosion + (spec.deep_erosion - erosion) * d
    return exponent, erosion


def threshold_lift(
    spec: DensityField, h: np.ndarray, depth: ArrayLike = 0.0
) -> np.ndarray:
    """How far the threshold has risen at normalised slab height *h*.

    Raising the THRESHOLD, not fading density, is what makes tops bulge: strong
    columns keep clearing the rising bar and tower, weak ones stop short. Fading
    density could only slice every cloud off at one altitude. Once the lift passes
    the fbm's maximum nothing is cloud, which bounds the slab with no hard clamp.

    The profile follows the local top at convective *depth*
    (:func:`top_fraction`); above it nothing is cloud (an infinite lift). A
    deep cloud's threshold falls again just under its top: the anvil.
    """
    local = np.asarray(h) / top_fraction(spec, depth)
    exponent, erosion = deep_profile(spec, depth)
    lift = erosion * np.clip(local, 0.0, 1.0) ** exponent
    if spec.anvil:
        lift = lift - spec.anvil * _smoothstep(*ANVIL_DEPTH, depth) * _smoothstep(
            *ANVIL_BAND, local
        )
    if spec.min_top < 1.0:
        lift = np.where(local < 1.0, lift, np.inf)
    return lift


def anvil_weight(
    spec: DensityField, h: ArrayLike, depth: ArrayLike = 0.0
) -> np.ndarray:
    """How far into its anvil a point is, 0 to 1: the share of the anvil's
    threshold fall (:data:`ANVIL_DEPTH`, :data:`ANVIL_BAND`) at slab height
    *h* and convective *depth*; 0 everywhere for a field without an anvil.
    The fine octaves (and the raymarch's billows) fade to their means by it,
    so the anvil is smooth, not the tower's cauliflower spread sideways.
    MUST match cloud_field.glsl's anvilWeight."""
    h = np.asarray(h, dtype=np.float64)
    if not spec.anvil:
        return np.zeros(np.broadcast(h, np.asarray(depth)).shape)
    local = h / top_fraction(spec, depth)
    return _smoothstep(*ANVIL_DEPTH, depth) * _smoothstep(*ANVIL_SMOOTH_BAND, local)


def anvil_fbm(
    volume: np.ndarray,
    coords: np.ndarray,
    spec: DensityField,
    octaves: int,
    weight: ArrayLike,
) -> np.ndarray:
    """:func:`fbm` with its fine octaves faded to their means by *weight*
    (:func:`anvil_weight`): the two coarse octaves, plus (1 - weight) of
    what the fine ones add about their mean."""
    weight = np.asarray(weight)
    if not np.any(weight > 0.0):
        return fbm(volume, coords, spec, octaves)
    mean = float(volume.mean())
    full = fbm(volume, coords, spec, octaves, mean)
    return full + weight * (anvil_coarse(volume, coords, spec, mean) - full)


def anvil_coarse(
    volume: np.ndarray, coords: np.ndarray, spec: DensityField, octave_mean: float
) -> np.ndarray:
    """The anvil's fbm: its two coarse octaves at :data:`ANVIL_SCALE` of the
    field's frequency, the fine ones their mean (*octave_mean*; 0 for a
    march's bare two-octave sum)."""
    low = np.asarray(coords) * ANVIL_SCALE + np.asarray(ANVIL_OFFSET)
    return fbm(volume, low, spec, 2, octave_mean)


def march_pairs(volume: np.ndarray, coords: np.ndarray, spec: DensityField) -> tuple:
    """A march's two-octave sums (the fine octaves 0): the field's, and the
    anvil's (:func:`anvil_coarse`; the field's again without an anvil).
    :func:`mix_pairs` blends them by the anvil's weight."""
    pair = fbm(volume, coords, spec, octaves=2, octave_mean=0.0)
    if not spec.anvil:
        return pair, pair
    return pair, anvil_coarse(volume, coords, spec, 0.0)


def mix_pairs(
    spec: DensityField, h: np.ndarray, depth: ArrayLike, pairs: tuple
) -> tuple:
    """(the column's two-octave sum, the shelf's) from :func:`march_pairs`:
    the column's faded into the anvil's by :func:`anvil_weight`, the shelf's
    the anvil's."""
    pair, low = pairs
    weight = anvil_weight(spec, np.clip(h, 0.0, 1.0), depth)
    return pair + weight * (low - pair), low


#: The anvil's shelf (:attr:`DensityField.anvil`), a smooth lens under the
#: slab's top. At spread 1 (the weather's fourth channel), the slab heights
#: it rises in over (the first two; none below), its threshold falling by
#: :data:`SHELF_CLEAR`, and its DENSITY fades out over (the last two): a
#: flat top cut by the threshold would cut every billboard along one line.
#: Its underside rises as the spread falls, to :data:`SHELF_EDGE` at 0
#: (the slab's top: gone): thick by the tower, thin at its rim. Of its
#: middle at spread 1, :data:`SHELF_COVERAGE` is cloud (:func:`with_shelf`).
#: MUST match cloud_field.glsl.
SHELF_BAND = (0.6, 0.72, 0.76, 1.0)
SHELF_EDGE = 1.0
SHELF_CLEAR = 0.6
SHELF_COVERAGE = 0.97


def shelf_underside(spread: ArrayLike) -> np.ndarray:
    """:returns: the anvil shelf's underside at *spread*, a slab height"""
    return SHELF_EDGE + (SHELF_BAND[0] - SHELF_EDGE) * np.clip(spread, 0.0, 1.0)


def shelf_weight(h: ArrayLike, spread: ArrayLike = 1.0) -> np.ndarray:
    """:returns: how far the anvil shelf has risen in at slab height *h* and
    *spread*: 0 at its underside, 1 a rise of :data:`SHELF_BAND` over it"""
    under = shelf_underside(spread)
    rise = SHELF_BAND[1] - SHELF_BAND[0]
    return _smoothstep(0.0, 1.0, (np.asarray(h) - under) / rise)


def shelf_lift(spec: DensityField, h: ArrayLike, spread: ArrayLike = 1.0) -> np.ndarray:
    """How far the anvil shelf's threshold has risen at slab height *h* and
    *spread*: a deep column's (:func:`threshold_lift` at depth 1) in its
    lens, more toward its edges, infinite under it (no cloud). The shelf is
    a deep column's top, spread past the tower, its shift its own
    (:attr:`DensityField.shelf_shift`)."""
    lift = threshold_lift(spec, h, 1.0) + SHELF_CLEAR * (1.0 - shelf_weight(h, spread))
    return np.where(np.asarray(h) > shelf_underside(spread), lift, np.inf)


def shelf_fbm(
    volume: np.ndarray, spec: DensityField, coords: np.ndarray, octave_mean: float
) -> np.ndarray:
    """The shelf's fbm: the two coarse octaves, the others their mean
    (smooth, not cauliflower), its shift added."""
    return anvil_coarse(volume, coords, spec, octave_mean) + spec.shelf_shift


def _shelf_density(spec: DensityField, h: ArrayLike, value: np.ndarray) -> np.ndarray:
    """cloud_field.glsl's ``shelfDensity`` at slab height *h*: *value* the
    shelf's fbm less its lift, through the field's window, its density
    fading out over the top of :data:`SHELF_BAND`."""
    lo, hi = spec.threshold
    # The anvil's soft edge (ANVIL_SOFTEN): its window that much wider.
    t = np.clip((value - lo) / max((hi - lo) * (1.0 + ANVIL_SOFTEN), 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t) * (1.0 - _smoothstep(*SHELF_BAND[2:], h))


def with_shelf(spec: DensityField, volume: np.ndarray, radius: float) -> DensityField:
    """:returns: a resolved field with its anvil shelf's shift: of the
    shelf's middle at spread 1, :data:`SHELF_COVERAGE` is cloud (the share of
    its sheet, not of its columns: those left a sheet of separate puffs).
    *spec* unchanged without an anvil."""
    _require_resolved(spec)
    if not spec.anvil:
        return spec
    middle = 0.5 * (SHELF_BAND[1] + SHELF_BAND[2])
    dirs = _fibonacci_dirs(COVERAGE_GRID * COVERAGE_GRID)
    points = dirs * (radius + spec.slab[0] + middle * spec.slab[1])
    coords = field_coords(points, spec)
    values = anvil_coarse(volume, coords, spec, float(volume.mean())) - shelf_lift(
        spec, middle
    )
    shift = spec.threshold[0] - np.quantile(values, 1.0 - SHELF_COVERAGE)
    return replace(spec, shelf_shift=float(shift))


def cell_shift(
    volume: np.ndarray,
    spec: DensityField,
    coords: np.ndarray,
    depth: ArrayLike,
    octave_mean: float | None = None,
) -> np.ndarray | float:
    """What the cell octave adds to the fbm at convective *depth*
    (:attr:`DensityField.cell_weight`): its noise about its mean, so the
    coverage barely moves. 0 for a field without one.

    :param coords: (..., 3) noise coords (world * noise_scale + offset)
    """
    if not spec.cell_weight:
        return 0.0
    if octave_mean is None:
        octave_mean = float(volume.mean())
    cell = sample_volume(
        volume, np.asarray(coords) * CELL_SCALE + np.asarray(CELL_OFFSET)
    )
    growth = np.clip(depth, 0.0, 1.0) ** spec.cell_power
    return spec.cell_weight * growth * (cell - octave_mean)


def fbm_sigma(volume: np.ndarray, spec: DensityField) -> float:
    """Standard deviation of the field's fbm, the unit of ``edge_softness``.

    Treating octaves as independent samples: std(volume) * sqrt(sum(w²)). Derived
    so retuning the octave weights does not silently change edge crispness.
    """
    weights = np.asarray(spec.octave_weights, dtype=np.float64)
    return float(volume.std() * np.sqrt((weights**2).sum()))


def sphere_column_peaks(
    volume: np.ndarray,
    spec: DensityField,
    radius: float,
    octaves: int = 4,
    columns: int = COVERAGE_GRID * COVERAGE_GRID,
    levels: int = COVERAGE_LEVELS,
    depth: float = 0.0,
) -> np.ndarray:
    """The per-column peak of ``fbm - threshold_lift``, SORTED ascending:
    radial columns through the slab above a sphere, spread evenly over it (a
    Fibonacci lattice).

    A column holds cloud exactly when its peak exceeds threshold_lo, so this
    sorted array is the inverse of the coverage function: the (1 - coverage)
    quantile IS the threshold. (base_ramp scales density, never whether a
    column is cloud, so it drops out.) Columns cross the noise volume at every
    phase and angle; the levels must resolve the finest octave (~125 m
    features at the cumulus scale against a 1000 m slab), or thin peaks are
    missed and the coverage comes out low.

    :param radius: sea-level radius, metres
    :param octaves: octaves evaluated (see :func:`fbm`)
    :param depth: a convective field's depth, the same everywhere: the levels
        span its local top, as many more as it is taller than at depth 0 (so
        they still resolve the finest octave)
    :returns: (columns,) sorted peaks, in raw fbm units
    """
    dirs = _fibonacci_dirs(columns)
    base, thickness = spec.slab
    top = top_fraction(spec, depth)
    levels = int(math.ceil(levels * top / top_fraction(spec, 0.0)))
    h = (np.arange(levels) + 0.5) / levels * top
    lift = threshold_lift(spec, h, depth)
    points = dirs[:, None, :] * (radius + base + h * thickness)[None, :, None]
    coords = field_coords(points, spec)
    weight = anvil_weight(spec, h, depth)[None, :]
    raw = anvil_fbm(volume, coords, spec, octaves, weight) + cell_shift(
        volume, spec, coords, depth
    )
    peaks = (raw - lift[None, :]).max(axis=1)
    peaks.sort()
    return peaks


def threshold_from_peaks(
    peaks: np.ndarray, coverage: float, edge_softness: float, sigma: float
) -> tuple[float, float]:
    """Read the (lo, hi) threshold window off measured, sorted column peaks.

    The peaks never change for a field, so caching them makes a coverage change an
    array index — which is what lets coverage be swept live.

    :param peaks: sorted column peaks (:func:`sphere_column_peaks`)
    :param coverage: the share of columns to hold cloud, in [0, 1]
    :param edge_softness: the window's width, in *sigma*
    :param sigma: the fbm's standard deviation (:func:`fbm_sigma`)
    :returns: (lo, hi) raw fbm values
    """
    width = float(edge_softness) * float(sigma)
    # Exact endpoints: a 0/1 quantile lands ON an observed peak, and the test is
    # strict, so "everything" would miss the strongest column.
    if coverage >= 1.0:
        lo = float(peaks[0]) - width
    elif coverage <= 0.0:
        lo = float(peaks[-1]) + width
    else:
        index = (1.0 - coverage) * (len(peaks) - 1)
        low = int(np.floor(index))
        frac = index - low
        lo = float(
            peaks[low] * (1.0 - frac) + peaks[min(low + 1, len(peaks) - 1)] * frac
        )
    return lo, lo + width


def with_threshold(spec: DensityField, peaks: np.ndarray, sigma: float) -> DensityField:
    """:returns: *spec* with its threshold derived from already-measured peaks."""
    return replace(
        spec,
        threshold=threshold_from_peaks(peaks, spec.coverage, spec.edge_softness, sigma),
    )


def _require_resolved(spec: DensityField):
    """Fail loudly: a None threshold would otherwise surface far away, or read as 0
    and turn the whole slab into solid cloud."""
    if spec.threshold is None:
        raise ValueError(
            "this DensityField's threshold is still derived-but-unresolved; derive "
            "it with noise.with_threshold(spec, sphere_column_peaks(...), "
            "fbm_sigma(...)) first (the threshold for a given coverage depends on "
            "the noise volume, so a field alone cannot know it)"
        )


def shadow_calibration(spec: DensityField, octave_mean: float) -> tuple[float, float]:
    """Affine correction making the sun march's 2-octave fbm match the full field.

    The two lowest octaves correlate with the full fbm at 0.97 but have the wrong
    mean and spread, so uncorrected the march sees 1.65x the cloud (grey tops in
    full sun). Treating octaves as independent (mean m, sd s): the gain matches the
    spreads sqrt(Σw²)/sqrt(w0²+w1²), the bias then matches the means.

    :returns: (gain, bias) for ``gain * two_octave_sum + bias``
    """
    weights = np.asarray(spec.octave_weights, dtype=np.float64)
    full_sd = np.sqrt((weights**2).sum())
    pair_sd = np.sqrt((weights[:2] ** 2).sum())
    gain = full_sd / max(pair_sd, 1e-9)
    bias = octave_mean * (weights.sum() - gain * weights[:2].sum())
    return float(gain), float(bias)


def pack_layer_params(
    spec: DensityField,
    extinction: float,
    octave_mean: float = 0.5,
    optics: CloudOptics = CloudOptics(),
    fade_in: tuple | None = None,
    fade_out: tuple | None = None,
    octaves: int = 4,
) -> np.ndarray:
    """Flatten one type into its LAYER_VEC4S rows of the layerParams array.

    The row layout IS the contract with cloud_field.glsl's getField; change
    them together. Row 10's first component is free (the billboards' aspect).

    :param spec: a resolved field
    :param extinction: optical depth per metre of path at density 1 (the
        march's and the deck's)
    :param octave_mean: noise volume mean, for :func:`shadow_calibration` and the
        octaves not evaluated
    :param optics: the type's optics (phase weights are solved here)
    :param fade_in: (lo, hi) camera distances the layer fades in over, None = none
    :param fade_out: (lo, hi) it fades out over, None = never (the deck; the
        air hazes it)
    :param octaves: octaves evaluated (the rest count as *octave_mean*; see
        :func:`fbm`)
    :returns: a (LAYER_VEC4S, 4) float32 array
    :raises ValueError: for an unresolved field, or gains with no valid phase
    """
    _require_resolved(spec)
    gain, bias = shadow_calibration(spec, octave_mean)
    forward, backward, isotropic = phase_weights(optics)
    # "No fade" sentinels make the shader's smoothsteps degenerate to 1 branch-free.
    fade_in = fade_in if fade_in is not None else (-1.0, 0.0)
    fade_out = fade_out if fade_out is not None else (1e9, 2e9)
    o = optics
    return np.array(
        [
            (*spec.noise_scale, spec.threshold[0]),
            spec.octave_scales,
            spec.octave_weights,
            (*spec.offset, spec.threshold[1]),
            (spec.slab[0], spec.slab[1], spec.base_ramp, spec.top_erosion),
            # Two extinctions: the billboard sum's, and the FIELD's for the sun
            # march, a continuous integral that must not be scaled by 1/phi.
            (extinction, spec.density, o.octave_gain, o.octave_attenuation),
            (spec.top_exponent, gain, bias, o.max_optical_depth),
            (o.sun_steps, o.sun_step_length, o.shadow_strength, o.multiple_scattering),
            (o.powder_strength, o.powder_length, forward, backward),
            (isotropic, clamped_anisotropy(o), octaves, octave_mean),
            (0.0, spec.shelf_shift, *deep_profile(spec, 1.0)),
            (*fade_in, *fade_out),
            (spec.min_top, spec.anvil, spec.cell_weight, spec.cell_power),
        ],
        dtype=np.float32,
    )


#: The union march's genera (clouds.march): at most this many, each one
#: entry of the layer parameters (:func:`pack_genus_params`, this many vec4s;
#: :data:`LAYER_VEC4S` of the field's, then its coverage row), plus the
#: deck's. MUST match cloud_field.glsl.
MAX_GENERA = 10
GENUS_VEC4S = 16
#: The march's detail levels (its octave bands by distance, then the far
#: one): a threshold offset each per genus.
DETAIL_LEVELS = 8
#: Where a genus's coverage comes from: the primary genus's weather cube
#: (coverage, shift, depth, spread), or a channel of a coverage cube.
COVERAGE_SOURCES = {"weather": 0, "A": 1, "B": 2}
#: The deck's entry of the layer parameters (after the genera's), as the
#: layer index the shaders' ``getField`` reads it by: its level baked in.
DECK_LAYER = MAX_GENERA * DETAIL_LEVELS


#: A recipe genus's flags (row 14's x, :func:`pack_genus_params`): the
#: recipe on, its base Worley cells, its lens profile, its cells closed
#: (``F2 - F1``, not ``1 - F1``). MUST match cloud_field.glsl's RECIPE_* bits.
RECIPE_ON = 1
RECIPE_WORLEY = 2
RECIPE_LENS = 4
RECIPE_CELLS = 8
#: A family of genera in one recipe genus (:attr:`GenusField.family`): its
#: weather's depth slot (``genusWeatherAt``'s z) holds the share of its
#: thick end, read from the channel after its coverage's.
RECIPE_FAMILY = 16

#: The stratus's family (:attr:`GenusField.family`, :func:`family_range`):
#: stratus at share 0, nimbostratus at 1, in one slab 300 m under the
#: stratus's base and 1550 m thick (0.6-2.15 km for its 900 m: under the
#: convective clouds' 2.2 km base, so the two keep bands of their own,
#: march.sky_bands). At share 0 the cloud lies from FAMILY_THIN_BASE to
#: FAMILY_THIN_TOP of the slab (the stratus's 0.9-1.4 km) at
#: FAMILY_THIN_DENSITY of the density (the stratus's 0.05 against the
#: nimbostratus's 0.08); at 1 over the whole slab. MUST match
#: cloud_field.glsl's FAMILY_* constants.
FAMILY_THIN_BASE = 0.1935
FAMILY_THIN_TOP = 0.5161
FAMILY_THIN_DENSITY = 0.625
#: The coverage cube channel (cube A's 2, the plain nimbostratus's) that
#: holds a family's thick end's share. MUST match cloud_field.glsl's.
FAMILY_SHARE_CHANNEL = 2


@dataclass(frozen=True)
class GenusField:
    """One genus of the union march: a density field over its own slab (which
    may overlap another genus's), its optics, where its coverage comes from,
    and how much of the light volume's depth beyond its sun window shades it.

    A genus with :attr:`recipe` set is a **recipe genus** (cloud_field.glsl's
    ``genusRecipeDensity``, :func:`recipe_density_on_sphere`): its base value
    is its field's fbm and/or Worley cells, read at coordinates stretched
    horizontally and vertically, thresholded by its field's window and lift,
    times a vertical profile, its edge eroded in a skin. The recipe's knobs
    are neutral by default (and packed as zeros for a genus without the
    recipe: the convective clouds, the stratus).

    :ivar name: the genus's name (:data:`genera.GENUS_PRESETS`' key)
    :ivar field: its resolved density field (slab, noise, profile)
    :ivar optics: its optics
    :ivar coverage: (source, channel): ``("weather", 0)`` for the primary
        genus (the weather cube's coverage, shift, depth and spread), else a
        coverage cube's channel (``"A"`` or ``"B"``, 0-3), its shift from a
        table row of its own
    :ivar far_shadow: the share of the clouds' depth beyond its sun window
        (the light volume's, toward the sun) that shades it: 1 for a genus
        under deep clouds (the stratus under a cumulonimbus), 0 for the
        convective clouds (their own window carries their form)
    :ivar noise_kind: its base noise: ``"value"`` the field's fbm alone,
        ``"worley"`` the fbm and Worley cells (``1 - F1``: round blobs about
        the cells' points, merging as the coverage rises) mixed by
        :attr:`cell_fill`, ``"cells"`` the fbm and closed cells (``F2 -
        F1``: 0 on the walls between cells, highest at their points, so a
        high coverage keeps them apart: a tessellation)
    :ivar recipe: whether it is a recipe genus
    :ivar cell_size: a Worley cell's side, metres (the erosion's cells are
        :data:`RECIPE_EROSION_SCALE` times smaller, for either kind)
    :ivar cell_fill: the cells' weight in the base value, 0 to 1 (the fbm's
        ``1 - cell_fill``)
    :ivar stretch: horizontal anisotropy (>= 1): features this many times
        longer along :attr:`east` (the local east of the genera's focus,
        :class:`terrain.chart.TangentFrame`) than across it
    :ivar vertical_stretch: features this many times taller (> 0)
    :ivar profile: (bottom softness, top softness, lens): the density fades
        in over the slab's lowest share and out over its highest (0: a hard
        edge), times ``4h(1 - h)`` with lens
    :ivar erosion: (amount, skin): the edge's erosion by small Worley cells,
        in threshold windows (> 0 billowy, < 0 wispy), over a skin of this
        many windows past the window's top (the core within it untouched)
    :ivar erosion_base: the erosion only near the base: full at the slab's
        base, gone by this share of it (a stratus's fractus); 0 = at every
        height
    :ivar east: the stretch's axis, a unit vector in the planet frame (the
        march sets the focus's east; the GPU reads the genera's shared one,
        :func:`pack_recipe_frame`)
    :ivar family: a family of genera (:data:`RECIPE_FAMILY`): its cloud
        spans the part of its slab its thick end's share sets, its profile,
        lift and erosion over that part, its density scaled
        (:func:`family_range`), the share read from coverage cube A's
        :data:`FAMILY_SHARE_CHANNEL` (the stratus thickening into
        nimbostratus)
    """

    name: str
    field: DensityField
    optics: CloudOptics
    coverage: tuple = ("weather", 0)
    far_shadow: float = 0.0
    noise_kind: str = "value"
    recipe: bool = False
    cell_size: float = 1500.0
    cell_fill: float = 0.0
    stretch: float = 1.0
    vertical_stretch: float = 1.0
    profile: tuple = (0.0, 0.0, False)
    erosion: tuple = (0.0, 1.0)
    erosion_base: float = 0.0
    east: tuple = (0.0, 1.0, 0.0)
    family: bool = False

    def __post_init__(self):
        if self.noise_kind not in ("value", "worley", "cells"):
            raise ValueError(
                f"noise_kind {self.noise_kind!r}: 'value', 'worley' or 'cells'"
            )
        if not 0.0 <= self.cell_fill <= 1.0:
            raise ValueError(f"cell_fill {self.cell_fill} not in [0, 1]")
        if self.stretch < 1.0 or self.vertical_stretch <= 0.0 or self.cell_size <= 0:
            raise ValueError("stretch >= 1, vertical_stretch > 0, cell_size > 0")
        if not 0.0 <= self.erosion_base <= 1.0:
            raise ValueError(f"erosion_base {self.erosion_base} not in [0, 1]")
        if self.recipe and self.field.cell_weight:
            # Its row 12's w carries the erosion's base (pack_genus_params).
            raise ValueError("a recipe genus's field has no cell octave")

    @property
    def worley(self) -> bool:
        """Whether its base value reads the Worley cells."""
        return self.noise_kind in ("worley", "cells") and self.cell_fill > 0.0


def recipe_flags(genus: GenusField) -> int:
    """:returns: row 14's x for *genus* (:data:`RECIPE_ON` and the rest), 0
    without the recipe"""
    if not genus.recipe:
        return 0
    return (
        RECIPE_ON
        | (RECIPE_WORLEY if genus.worley else 0)
        | (RECIPE_LENS if genus.profile[2] else 0)
        | (RECIPE_CELLS if genus.worley and genus.noise_kind == "cells" else 0)
        | (RECIPE_FAMILY if genus.family else 0)
    )


def pack_genus_params(
    genus: GenusField,
    extinction: float,
    octave_mean: float = 0.5,
    octaves: int = 4,
    shift_row: int = 0,
) -> np.ndarray:
    """One genus's :data:`GENUS_VEC4S` rows of the layer parameters: its
    field's (:func:`pack_layer_params`), then (coverage source, channel, its
    shift table's row, far shadow), then its recipe's two rows:

    * row 14: (flags: :func:`recipe_flags`, cell size, cell fill, stretch);
    * row 15: (vertical stretch, bottom softness, top softness, erosion);
    * row 10's free x: the erosion's skin; row 12's w (the cell octave's
      power, unused without a cell octave, which a recipe genus has not): the
      erosion's base (:attr:`GenusField.erosion_base`).

    All zero for a genus without the recipe. The stretch's axis is the
    genera's shared one, in the deck entry's row 15 (:func:`pack_recipe_frame`).

    :returns: a (GENUS_VEC4S, 4) float32 array
    """
    rows = np.zeros((GENUS_VEC4S, 4), dtype=np.float32)
    field = pack_layer_params(
        genus.field, extinction, octave_mean=octave_mean, optics=genus.optics,
        octaves=octaves,
    )  # fmt: skip
    rows[: len(field)] = field
    source, channel = genus.coverage
    rows[LAYER_VEC4S] = (COVERAGE_SOURCES[source], channel, shift_row, genus.far_shadow)
    if genus.recipe:
        bottom, top, _ = genus.profile
        amount, skin = genus.erosion
        rows[LAYER_VEC4S + 1] = (
            recipe_flags(genus),
            genus.cell_size,
            genus.cell_fill,
            genus.stretch,
        )
        rows[LAYER_VEC4S + 2] = (genus.vertical_stretch, bottom, top, amount)
        rows[10, 0] = skin
        rows[12, 3] = genus.erosion_base
    return rows


def cell_means(cells: np.ndarray) -> tuple[float, float]:
    """A :func:`worley_volume`'s means of ``F1`` and of ``F2 - F1`` (what the
    cells fade to where a footprint does not resolve them)."""
    return float(cells[..., 0].mean()), float((cells[..., 1] - cells[..., 0]).mean())


def cell_spreads(cells: np.ndarray) -> tuple[float, float]:
    """A :func:`worley_volume`'s standard deviations of ``F1`` and of
    ``F2 - F1``: what a far pixel's faded cells widen a recipe genus's edge
    by in the march (cloud_march.glsl's edgeWidening)."""
    return float(cells[..., 0].std()), float((cells[..., 1] - cells[..., 0]).std())


def pack_recipe_cells(
    edges_mean: float, f1_sigma: float = 0.0, edges_sigma: float = 0.0
) -> np.ndarray:
    """The deck entry's row 14 (free: the deck has no recipe): the Worley
    volume's mean ``F2 - F1`` (:func:`cell_means`), the closed cells'
    mean, then the spreads of ``F1`` and ``F2 - F1`` (:func:`cell_spreads`).

    :returns: (4,) float32
    """
    return np.array([edges_mean, f1_sigma, edges_sigma, 0.0], dtype=np.float32)


def pack_recipe_frame(east: ArrayLike, cells_mean: float) -> np.ndarray:
    """The deck entry's row 15 (its rows 14-15 are otherwise free): the recipe
    genera's shared stretch axis (the genera's focus's east, planet frame)
    and the Worley volume's mean F1 (:func:`worley_volume`), which the
    cells and the erosion fade to.

    :returns: (4,) float32
    """
    east = np.asarray(east, dtype=np.float64)
    east = east / max(float(np.linalg.norm(east)), 1e-12)
    return np.array([*east, cells_mean], dtype=np.float32)


# ── The recipe genera's cells (Worley noise) ─────────────────────────────────

#: The Worley volume's texels per side and cells per side (8 texels a cell),
#: and its seed. MUST match WORLEY_CELLS in cloud_field.glsl.
WORLEY_SIZE = 64
WORLEY_CELLS = 8
WORLEY_SEED = 23
#: The erosion's cells: this many times smaller than the base's
#: (:attr:`GenusField.cell_size`; the research's L/6), from this offset in
#: cells. MUST match cloud_field.glsl's RECIPE_EROSION_*.
RECIPE_EROSION_SCALE = 6.0
RECIPE_EROSION_OFFSET = (0.21, 0.67, 0.43)
#: What a pixel resolves (cloud_march.frag's RESOLVED): a feature spanning
#: fewer footprints than the first fades to its mean, by the second whole.
RECIPE_RESOLVED = (2.0, 4.0)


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


def recipe_resolved(feature: float, footprint: ArrayLike) -> np.ndarray:
    """How much of a feature *feature* metres wide a footprint resolves, 0 to 1
    (cloud_field.glsl's ``recipeResolved``)."""
    ratio = feature / np.maximum(np.asarray(footprint, dtype=np.float64), 1e-3)
    return _smoothstep(*RECIPE_RESOLVED, ratio)


def recipe_position(genus: GenusField, points: np.ndarray, radius: float) -> np.ndarray:
    """The recipe's coordinates, metres (cloud_field.glsl's
    ``recipePosition``): the points squeezed along :attr:`GenusField.east`
    by its stretch, their height in the slab by its vertical stretch (about
    the slab's base: the horizontal scale holds), then moved by the field's
    offset (its noise origin, in metres).

    :param points: (..., 3) planet frame, metres
    """
    p = spun(points, genus.field)
    r = np.linalg.norm(p, axis=-1, keepdims=True)
    q = p
    if genus.stretch > 1.0:
        axis = np.asarray(genus.east, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        q = q - (q @ axis)[..., None] * (1.0 - 1.0 / genus.stretch) * axis
    base = radius + genus.field.slab[0]
    q = q * (
        (base + (r - base) / genus.vertical_stretch)
        / np.linalg.norm(q, axis=-1, keepdims=True)
    )
    spec = genus.field
    return q + np.asarray(spec.offset) / np.asarray(spec.noise_scale)


def recipe_profile(genus: GenusField, h: ArrayLike) -> np.ndarray:
    """The recipe's vertical profile at slab height *h* (cloud_field.glsl's
    ``recipeProfile``): the soft bottom, the soft top, the lens."""
    h = np.asarray(h, dtype=np.float64)
    bottom, top, lens = genus.profile
    out = np.ones_like(h)
    if bottom > 0.0:
        out = out * _smoothstep(0.0, bottom, h)
    if top > 0.0:
        out = out * (1.0 - _smoothstep(1.0 - top, 1.0, h))
    if lens:
        out = out * 4.0 * h * (1.0 - h)
    return out


def sky_light_fade(
    radius: ArrayLike, mu: ArrayLike, ground: float, scale_height: float
) -> np.ndarray:
    """The share of the sky's light a cloud keeps (cloud_shading.glsl's
    ``cloudSkyFade``) at *radius* from the planet's centre, the sun's
    cosine *mu* there: ``smoothstep(-0.3, 0.1, mu)``, times, with the sun
    below the horizon, the sunlit share of the air above it,
    ``exp(-(ground / sqrt(1 - mu^2) - radius) / scale_height)`` (the air is
    sunlit above the planet's shadow; *scale_height* the Rayleigh one)."""
    r = np.asarray(radius, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    fade = _smoothstep(-0.3, 0.1, mu)
    lit = ground / np.sqrt(np.maximum(1.0 - mu * mu, 1e-6))
    shadow = np.exp(-np.maximum(lit - r, 0.0) / scale_height)
    return fade * np.where(mu < 0.0, shadow, 1.0)


def family_range(share: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A family genus's cloud at its thick end's share *share* (0 to 1;
    cloud_field.glsl's ``genusRecipeDensity``): the slab heights it spans,
    from (:data:`FAMILY_THIN_BASE`, :data:`FAMILY_THIN_TOP`) at 0 to the
    whole slab at 1, and its density factor, from
    :data:`FAMILY_THIN_DENSITY` to 1 (geometrically).

    :returns: (base, top, factor), each broadcast from *share*
    """
    s = np.clip(np.asarray(share, dtype=np.float64), 0.0, 1.0)
    base = FAMILY_THIN_BASE * (1.0 - s)
    top = FAMILY_THIN_TOP + (1.0 - FAMILY_THIN_TOP) * s
    factor = np.exp2(np.log2(FAMILY_THIN_DENSITY) * (1.0 - s))
    return base, top, factor


def family_height(h: ArrayLike, share: ArrayLike) -> np.ndarray:
    """A family genus's slab height *h* as a height in the cloud it holds at
    *share* (:func:`family_range`): 0 at its base, 1 at its top, outside
    [0, 1] outside it (no cloud). Its profile, lift and erosion take it, so
    each end keeps its genus's own vertical shape."""
    base, top, _ = family_range(share)
    return (np.asarray(h, dtype=np.float64) - base) / (top - base)


def recipe_value(
    volume: np.ndarray,
    cells: np.ndarray,
    genus: GenusField,
    m: np.ndarray,
    octaves: int = 4,
    footprint: ArrayLike = 0.0,
    octave_mean: float | None = None,
    cells_mean: float | None = None,
) -> np.ndarray:
    """The recipe's base value at recipe coordinates *m* (:func:`recipe_position`):
    the field's fbm (each octave faded to the mean where *footprint* metres
    cannot resolve it; those past *octaves* the mean), mixed with the cells'
    ``1 - F1`` (``F2 - F1`` for closed cells; faded to its mean the same
    way) by the cell fill.
    """
    spec = genus.field
    if octave_mean is None:
        octave_mean = float(volume.mean())
    coords = np.asarray(m, dtype=np.float64) * np.asarray(spec.noise_scale)
    unit = NOISE_FEATURE / spec.noise_scale[0]
    total = 0.0
    for index, (scale, weight, offset) in enumerate(
        zip(spec.octave_scales, spec.octave_weights, octave_offsets(spec))
    ):
        kept = recipe_resolved(unit / scale, footprint) if index < octaves else 0.0
        if np.all(np.asarray(kept) <= 0.0):
            total = total + octave_mean * weight
            continue
        sample = sample_volume(
            volume, _turned(coords, index) * scale + np.asarray(offset)
        )
        total = total + weight * (octave_mean + (sample - octave_mean) * kept)
    if not genus.worley:
        return np.asarray(total)
    at = np.asarray(m) / genus.cell_size
    if genus.noise_kind == "cells":
        cell = sample_cell_edges(cells, at)
        mean = cell_means(cells)[1]
    else:
        if cells_mean is None:
            cells_mean = float(cells[..., 0].mean())
        cell = 1.0 - sample_cells(cells, at)
        mean = 1.0 - cells_mean
    kept = recipe_resolved(genus.cell_size, footprint)
    cell = mean + (cell - mean) * kept
    return total + (cell - total) * genus.cell_fill


def recipe_erosion_weight(genus: GenusField, h: ArrayLike) -> np.ndarray:
    """How much of the erosion a recipe genus keeps at slab height *h*
    (cloud_field.glsl's ``recipeErosionBase``): 1, or with
    :attr:`GenusField.erosion_base`, 1 at the base fading to 0 by that share
    of the slab."""
    h = np.asarray(h, dtype=np.float64)
    if genus.erosion_base <= 0.0:
        return np.ones_like(h)
    return 1.0 - _smoothstep(0.0, genus.erosion_base, h)


def recipe_terms(
    volume: np.ndarray,
    cells: np.ndarray,
    genus: GenusField,
    points: np.ndarray,
    radius: float,
    octaves: int = 4,
    footprint: ArrayLike = 0.0,
    share: ArrayLike = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """What a recipe genus's density at *points* takes before the weather
    (which only shifts it): their slab heights, the base value less the
    threshold lift (:func:`recipe_value`), and the erosion's deviation (the
    small cells about their mean, signed by the erosion's kind, resolved by
    the footprint, times :func:`recipe_erosion_weight`; None without
    erosion). :func:`recipe_density_from` finishes it for a shift. A
    family's heights are its cloud's at *share* (:func:`family_height`).

    :returns: (h, value, deviation), each (...)
    """
    spec = genus.field
    points = np.asarray(points, dtype=np.float64)
    base, thickness = spec.slab
    h = (np.linalg.norm(points, axis=-1) - radius - base) / max(thickness, 1e-3)
    if genus.family:
        h = family_height(h, share)
    m = recipe_position(genus, points, radius)
    cells_mean = float(cells[..., 0].mean())
    value = recipe_value(volume, cells, genus, m, octaves, footprint, None, cells_mean)
    value = value - threshold_lift(spec, np.clip(h, 0.0, 1.0))
    amount = genus.erosion[0]
    if not amount:
        return h, value, None
    offset = np.asarray(RECIPE_EROSION_OFFSET)
    e = sample_cells(cells, m * (RECIPE_EROSION_SCALE / genus.cell_size) + offset)
    kept = recipe_resolved(genus.cell_size / RECIPE_EROSION_SCALE, footprint)
    deviation = (e - cells_mean if amount > 0.0 else cells_mean - e) * kept
    deviation = deviation * recipe_erosion_weight(genus, np.clip(h, 0.0, 1.0))
    return h, value, deviation


def recipe_density_from(
    genus: GenusField,
    h: np.ndarray,
    value: np.ndarray,
    deviation: np.ndarray | None,
    shift: ArrayLike,
    share: ArrayLike = 0.0,
) -> np.ndarray:
    """A recipe genus's density from :func:`recipe_terms` and the weather's
    *shift* (broadcast): eroded at its edge, through its window, times its
    profile, 0 outside its slab (a family's: its cloud at *share*, its
    density times :func:`family_range`'s factor; *h* from
    :func:`recipe_terms` at the same share)."""
    spec = genus.field
    _require_resolved(spec)
    raw = value + np.asarray(shift, dtype=np.float64)
    lo, hi = spec.threshold
    window = hi - lo
    amount, skin = genus.erosion
    if deviation is not None:
        t = (raw - lo) / window
        w = np.clip(1.0 - (t - 1.0) / max(skin, 1e-3), 0.0, 1.0)
        raw = raw - abs(amount) * window * w * deviation
    t = np.clip((raw - lo) / max(window, 1e-9), 0.0, 1.0)
    density = t * t * (3.0 - 2.0 * t) * recipe_profile(genus, np.clip(h, 0.0, 1.0))
    if genus.family:
        density = density * family_range(share)[2]
    return np.where((h > 0.0) & (h < 1.0), density, 0.0)


def recipe_density_on_sphere(
    volume: np.ndarray,
    cells: np.ndarray,
    weather: np.ndarray,
    genus: GenusField,
    points: np.ndarray,
    radius: float,
    octaves: int = 4,
    footprint: ArrayLike = 0.0,
    share: ArrayLike = 0.0,
) -> np.ndarray:
    """A recipe genus's density (cloud_field.glsl's ``genusRecipeDensity``):
    its base value (:func:`recipe_value`) plus the weather's shift, less its
    field's threshold lift, eroded at its edge (the threshold moved by small
    Worley cells about their mean, in a skin past the window's top: the core
    and, on average, the coverage hold; near the base only with
    :attr:`GenusField.erosion_base`), through its field's threshold window,
    times its profile (:func:`recipe_profile`).

    :param volume: the noise octave (quantised, to match the GPU)
    :param cells: the Worley volume (:func:`worley_volume`)
    :param weather: (6, n, n, k) cube with the shift in channel 1, or its
        (6, n, n) shift plane alone
    :param genus: a recipe genus, its field resolved
    :param points: (..., 3) planet frame, metres
    :param radius: sea-level radius, metres
    :param octaves: the fbm's octaves (the level's)
    :param footprint: what a pixel spans, metres (0: everything resolved)
    :param share: a family's thick end's share at *points* (broadcast;
        :attr:`GenusField.family`)
    :returns: (...) density in [0, 1]
    """
    from world_builder.clouds.weather import sample_cube

    _require_resolved(genus.field)
    points = np.asarray(points, dtype=np.float64)
    plane = weather[..., 1] if weather.ndim == 4 else weather
    shift = sample_cube(plane, points)
    h, value, deviation = recipe_terms(
        volume, cells, genus, points, radius, octaves, footprint, share
    )
    return recipe_density_from(genus, h, value, deviation, shift, share)


def recipe_window(volume: np.ndarray, cells: np.ndarray, genus: GenusField) -> float:
    """A recipe genus's threshold window: its field's resolved one, else the
    one it will resolve to (``edge_softness`` of :func:`recipe_sigma`)."""
    if genus.field.threshold is not None:
        lo, hi = genus.field.threshold
        return float(hi - lo)
    return float(genus.field.edge_softness) * recipe_sigma(volume, cells, genus)


def recipe_column_peaks(
    volume: np.ndarray,
    cells: np.ndarray,
    genus: GenusField,
    radius: float,
    octaves: int = 4,
    columns: int = COVERAGE_GRID * COVERAGE_GRID,
    levels: int = COVERAGE_LEVELS,
) -> np.ndarray:
    """:func:`sphere_column_peaks` for a recipe genus: each column's peak of
    its base value (:func:`recipe_value`, everything resolved) less its
    field's threshold lift, its erosion in it, sorted, so
    :func:`weather.shift_table` and :func:`threshold_from_peaks` calibrate
    its coverage. The profile scales density, never whether a column is
    cloud (0 only at the slab's ends). The erosion is whole where a column's
    cloud begins (under the window's top: :func:`recipe_density_from`'s
    skin), a window's share (:func:`recipe_window`) of the cells' deviation:
    left out, its noise lifts each column's peak and the coverage came out
    high (the stratus's wispy erosion: +5 % at coverage 0.3, +4 % at 0.75;
    the stratocumulus's billowy one, under 1 %).

    :returns: (columns,) sorted peaks
    """
    dirs = _fibonacci_dirs(columns)
    base, thickness = genus.field.slab
    h = (np.arange(levels) + 0.5) / levels
    points = dirs[:, None, :] * (radius + base + h * thickness)[None, :, None]
    h, value, deviation = recipe_terms(volume, cells, genus, points, radius, octaves)
    if deviation is not None:
        window = recipe_window(volume, cells, genus)
        value = value - abs(genus.erosion[0]) * window * deviation
    # A family's levels outside its cloud (at share 0: recipe_terms) hold
    # none: left in, they lifted the peaks and the coverage came out low
    value = np.where((h > 0.0) & (h < 1.0), value, -np.inf)
    peaks = value.max(axis=1)
    peaks.sort()
    return peaks


def recipe_sigma(volume: np.ndarray, cells: np.ndarray, genus: GenusField) -> float:
    """The spread of a recipe genus's base value, the unit of its field's
    ``edge_softness``: the fbm's (:func:`fbm_sigma`) and the cells' ``1 - F1``
    mixed by the cell fill, as independent."""
    fbm = fbm_sigma(volume, genus.field)
    if not genus.worley:
        return fbm
    c = genus.cell_fill
    cell = (
        cells[..., 1] - cells[..., 0] if genus.noise_kind == "cells" else cells[..., 0]
    )
    return float(np.hypot((1.0 - c) * fbm, c * float(cell.std())))


# ── On a planet ────────────────────────────────────────────────────────────────


def density_on_sphere(
    volume: np.ndarray,
    weather: np.ndarray,
    spec: DensityField,
    points: np.ndarray,
    radius: float,
    octaves: int = 4,
    early_out: bool = False,
) -> np.ndarray:
    """The shader's ``cloudDensity`` (cloud_field.glsl): the slab
    is a height above the sea-level sphere, the noise is sampled in 3D at the
    planet-frame position (seamless on a sphere), and the weather map shifts
    the fbm up (overcast) or down (clear) by direction.

    :param volume: the noise octave (quantised, to match the GPU)
    :param weather: (6, n, n, 2) cube map of coverage and shift
        (:func:`weather.weather_cube`), (6, n, n, 3) with the convective
        depth too, (6, n, n, 4) with the anvil shelf's spread too
        (:mod:`genera`), or its (6, n, n) shift plane alone (depth 0)
    :param spec: a resolved field (a shell's: :meth:`sphere.OctaveBand.field_of`)
    :param points: (..., 3) planet-frame positions, metres
    :param radius: sea-level radius, metres
    :param octaves: octaves evaluated (the shell's; see :func:`fbm`)
    :param early_out: evaluate as the shader does, stopping where the octaves
        still to come cannot reach the threshold (the same result, which a
        test checks; on the CPU only slower)
    :returns: (...) density in [0, 1]
    """
    from world_builder.clouds.weather import sample_cube

    _require_resolved(spec)
    points = np.asarray(points, dtype=np.float64)
    r = np.linalg.norm(points, axis=-1)
    base, thickness = spec.slab
    h = (r - radius - base) / max(thickness, 1e-3)
    coords = field_coords(points, spec)
    plane = weather[..., 1] if weather.ndim == 4 else weather
    shift = sample_cube(plane, points)
    depth = 0.0
    if weather.ndim == 4 and weather.shape[-1] > 2:
        depth = sample_cube(weather[..., 2], points)
    cell = cell_shift(volume, spec, coords, depth)
    shelf = None
    if spec.anvil and weather.ndim == 4 and weather.shape[-1] > 3:
        spread = sample_cube(weather[..., 3], points)
        shelf = (spread, shelf_fbm(volume, spec, coords, float(volume.mean())) + cell)
    shift = shift + cell
    weight = anvil_weight(spec, np.clip(h, 0.0, 1.0), depth)
    raw = anvil_fbm(volume, coords, spec, octaves, weight) + shift
    if early_out:
        # cloud_field.glsl's cloudDensity: what is still to come at most.
        mean = float(volume.mean())
        w = spec.octave_weights
        rest = sum((1.0 if k < octaves else mean) * w[k] for k in (2, 3))
        first = sample_volume(volume, coords * spec.octave_scales[0]) * w[0]
        second = (
            sample_volume(
                volume,
                coords * spec.octave_scales[1] + np.asarray(octave_offsets(spec)[1]),
            )
            * w[1]
        )
        # The column's only: in its anvil (low-frequency octaves the first
        # two do not bound) it goes on; the shelf (its own octaves) is
        # always evaluated whole.
        lo = spec.threshold[0] + threshold_lift(spec, h, depth)
        first = first + shift
        alive = (first + w[1] + rest > lo) & (first + second + rest > lo)
        raw = np.where(alive | (weight > 0.0), raw, -np.inf)
    return _slab_density(spec, h, raw, depth, shelf)


def _slab_density(
    spec: DensityField,
    h: np.ndarray,
    raw: np.ndarray,
    depth: ArrayLike = 0.0,
    shelf: tuple | None = None,
) -> np.ndarray:
    """cloud_field.glsl's density over ``fieldBias``, zero outside the
    slab: the threshold window raised by :func:`threshold_lift`, times the
    base's fill, both following the local top at convective *depth*; or the
    anvil shelf's (:func:`shelf_lift`, ``shelfDensity``), whichever is
    denser.

    :param h: normalised slab height
    :param raw: the fbm, shift included
    :param shelf: (the shelf's spread, its fbm: :func:`shelf_fbm`, the cell
        octave's shift included); None = no shelf
    """
    lift = threshold_lift(spec, h, depth)
    above = np.isinf(lift)  # over the local top: no cloud
    lift = np.where(above, 0.0, lift)
    lo, hi = spec.threshold[0] + lift, spec.threshold[1] + lift
    # In the anvil the window widens (ANVIL_SOFTEN): a soft edge, not the
    # tower's crisp one; its low end, hence the coverage, stays.
    hi = hi + ANVIL_SOFTEN * anvil_weight(spec, np.clip(h, 0.0, 1.0), depth) * (
        spec.threshold[1] - spec.threshold[0]
    )
    t = np.clip((raw - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)
    t = np.where(above, 0.0, t)
    coverage = t * t * (3.0 - 2.0 * t)
    local = np.clip(h / top_fraction(spec, depth), 0.0, 1.0)
    base_fill = 1.0 - np.exp2(-spec.base_ramp * local)
    density = coverage * base_fill
    inside = (h > 0.0) & (h < 1.0)
    if shelf is not None and spec.anvil:
        spread, value = shelf
        lift = shelf_lift(spec, np.where(inside, h, 0.0), spread)
        under = np.isinf(lift)  # under its lens: no shelf
        sheet = _shelf_density(spec, h, value - np.where(under, 0.0, lift))
        density = np.maximum(density, np.where(under, 0.0, sheet))
    return np.where(inside, density, 0.0)


def _sun_march_samples(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The sun march's steps before the weather and the calibration: their
    slab heights, (..., sun_steps), and their :func:`march_pairs`."""
    steps = np.arange(optics.sun_steps) + 0.5
    positions = points[..., None, :] + sun_dirs[..., None, :] * (
        steps[:, None] * optics.sun_step_length
    )
    base, thickness = spec.slab
    h = (np.linalg.norm(positions, axis=-1) - radius - base) / max(thickness, 1e-3)
    coords = field_coords(positions, spec)
    return h, march_pairs(volume, coords, spec)


def _march_density(
    spec: DensityField,
    h: np.ndarray,
    pair: np.ndarray,
    shift: ArrayLike,
    octave_mean: float,
    depth: ArrayLike = 0.0,
    shelf: tuple | None = None,
) -> np.ndarray:
    """The density at a march's samples (..., steps), from their slab
    heights and :func:`march_pairs`: the column's calibrated onto the full
    field, the shelf's its own (cloud_field.glsl's
    ``slabOpticalDepthCell``). *shift*, *depth* and *shelf* are the
    march's, one per march (...)."""
    gain, bias = shadow_calibration(spec, octave_mean)
    shift = np.asarray(shift, dtype=np.float64)[..., None]
    depth = np.asarray(depth, dtype=np.float64)[..., None]
    pair, low = mix_pairs(spec, h, depth, pair)
    if shelf is not None:
        # The shelf's two octaves are its own, the rest their mean.
        spread, cell = (np.asarray(v, dtype=np.float64)[..., None] for v in shelf)
        w = spec.octave_weights
        value = low + octave_mean * (w[2] + w[3]) + cell + spec.shelf_shift
        shelf = (spread, value)
    raw = pair * gain + shift + bias
    return _slab_density(spec, h, raw, depth, shelf)


def _sun_depth(
    spec: DensityField,
    optics: CloudOptics,
    h: np.ndarray,
    pair: np.ndarray,
    shift: ArrayLike,
    octave_mean: float,
    depth: ArrayLike = 0.0,
    shelf: tuple | None = None,
) -> np.ndarray:
    """:func:`sun_optical_depth_on_sphere` from :func:`_sun_march_samples`."""
    density = _march_density(spec, h, pair, shift, octave_mean, depth, shelf)
    return (
        density.sum(axis=-1)
        * optics.sun_step_length
        * spec.density
        * optics.shadow_strength
    )


def sun_optical_depth_on_sphere(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
    shift: ArrayLike = 0.0,
    octave_mean: float | None = None,
    depth: ArrayLike = 0.0,
    shelf: tuple | None = None,
) -> np.ndarray:
    """The shader's ``sunOpticalDepthAt`` in planet mode: *sun_steps* steps of
    *sun_step_length* toward the sun, from half a step out, through the two
    lowest octaves calibrated onto the full field (:func:`shadow_calibration`).
    Its early-out is exact, so it is left out.

    :param volume: the noise octave (quantised, to match the GPU)
    :param spec: a resolved field (the layer's)
    :param optics: the layer's optics (its steps, step length and strength)
    :param points: (..., 3) planet-frame positions the march starts from
    :param sun_dirs: (..., 3) unit directions toward the sun
    :param radius: sea-level radius, metres
    :param shift: the weather's fbm shift at *points* (broadcast), the cell
        octave's there included (:func:`cell_shift`)
    :param octave_mean: the noise's mean; None = *volume*'s
    :param depth: the convective depth at *points* (broadcast): the march
        keeps it, as it keeps the shift
    :param shelf: (the anvil shelf's spread, the cell octave's shift) at
        *points* (broadcast), None = no shelf
    :returns: (...) optical depth toward the sun
    """
    _require_resolved(spec)
    points = np.asarray(points, dtype=np.float64)
    if optics.sun_steps <= 0:
        return np.zeros(points.shape[:-1])
    if octave_mean is None:
        octave_mean = float(volume.mean())
    sun_dirs = np.broadcast_to(np.asarray(sun_dirs, dtype=np.float64), points.shape)
    h, pair = _sun_march_samples(volume, spec, optics, points, sun_dirs, radius)
    return _sun_depth(spec, optics, h, pair, shift, octave_mean, depth, shelf)


#: The ground shadow's march steps, in the layer's ``sun_step_length``
#: (cloud_field.glsl's CLOUD_SHADOW_STEP_SCALE): twice the clouds' own, within
#: 0.004 of the sun's share of a 10 m march on average.
CLOUD_SHADOW_STEP_SCALE = 2.0


def cloud_shadow_on_sphere(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
    max_steps: int,
    shift_at: Callable[[np.ndarray], np.ndarray] | None = None,
    octave_mean: float | None = None,
    depth_at: Callable[[np.ndarray], np.ndarray] | None = None,
    spread_at: Callable[[np.ndarray], np.ndarray] | None = None,
    levels: bool = False,
) -> np.ndarray:
    """The shader's ``cloudShadowDepth``: the planet's clouds between points
    (below or in the slab) and the sun, along the chord the ray cuts through
    the slab's shell, in steps of about ``sun_step_length`` (at most
    *max_steps*; :data:`CLOUD_SHADOW_STEP_SCALE`), through the sun march's
    calibrated two octaves. Its shadow is ``exp2(-depth)``. The weather is
    taken where each chord enters the slab, as the sun march takes it where
    it starts (and the cell octave with it).

    :param volume: the noise octave (quantised, to match the GPU)
    :param spec: a resolved field (the deck layer's)
    :param optics: its optics (step length and shadow strength)
    :param points: (..., 3) planet-frame positions
    :param sun_dirs: (..., 3) unit directions toward the sun (broadcast)
    :param radius: sea-level radius, metres
    :param max_steps: the most steps a chord takes (0: no shadow)
    :param shift_at: the weather's fbm shift at planet-frame positions
        ((m, 3) -> (m,)), taken where each chord enters the slab; None = none
    :param octave_mean: the noise's mean; None = *volume*'s
    :param depth_at: the convective depth there, the same way; None = 0
    :param spread_at: the anvil shelf's spread there, the same way; None =
        no shelf
    :param levels: also the depth a quarter, a half and three quarters of
        the way along each chord (``skyShadowLevels`` of one genus: what a
        cloud shadow map's texel holds)
    :returns: (...) optical depth, 0 above the slab; with *levels*, (..., 4):
        that, then the three levels
    """
    _require_resolved(spec)
    points = np.asarray(points, dtype=np.float64)
    depth = np.zeros(points.shape[:-1] + ((4,) if levels else ()))
    if max_steps <= 0:
        return depth
    if octave_mean is None:
        octave_mean = float(volume.mean())
    dirs = np.broadcast_to(np.asarray(sun_dirs, dtype=np.float64), points.shape)
    # Only what lies under the slab's top (the rest is never shaded): a
    # camera or a ship above the clouds costs nothing.
    under = np.linalg.norm(points, axis=-1) < radius + sum(spec.slab)
    if not under.any():
        return depth
    march = _cloud_shadow_samples(
        volume,
        spec,
        optics,
        points[under],
        dirs[under],
        radius,
        max_steps,
        depth_at,
        spread_at,
    )
    start = march[-1]

    def at(sample):
        if sample is None:
            return np.zeros(start.shape[:-1])
        return np.reshape(sample(start.reshape(-1, 3)), start.shape[:-1])

    convective = at(depth_at)
    coords = field_coords(start, spec)
    cell = cell_shift(volume, spec, coords, convective, octave_mean)
    shelf = None
    if spec.anvil and spread_at is not None:
        shelf = (at(spread_at), cell)
    shift = at(shift_at) + cell
    if levels:
        depth[under] = _cloud_shadow_levels(
            spec, optics, march, shift, octave_mean, convective, shelf
        )
    else:
        depth[under] = _cloud_shadow_depth(
            spec, optics, march, shift, octave_mean, convective, shelf
        )
    return depth


def _chord_to_top(
    spec: DensityField,
    radius: float,
    start: np.ndarray,
    dirs: np.ndarray,
    chord: np.ndarray,
    depth_at: Callable[[np.ndarray], np.ndarray],
    spread_at: Callable[[np.ndarray], np.ndarray] | None,
) -> np.ndarray:
    """The shader's ``cloudChordToTop``: a chord from *start* cut at the
    clouds' own top there (the slab's top where an anvil's shelf spreads)."""
    depth = np.reshape(depth_at(start.reshape(-1, 3)), start.shape[:-1])
    fraction = top_fraction(spec, depth)
    if spec.anvil and spread_at is not None:
        spread = np.reshape(spread_at(start.reshape(-1, 3)), start.shape[:-1])
        fraction = np.where(spread > 0.0, 1.0, fraction)
    base, thickness = spec.slab
    outer = radius + base + thickness * fraction
    r = np.linalg.norm(start, axis=-1)
    b = np.sum(start * dirs, axis=-1)
    leave = -b + np.sqrt(np.maximum((outer - r) * (outer + r) + b * b, 0.0))
    return np.minimum(chord, leave)


def _cloud_shadow_samples(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
    max_steps: int,
    depth_at: Callable[[np.ndarray], np.ndarray] | None = None,
    spread_at: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, ...]:
    """:func:`cloud_shadow_on_sphere`'s samples before the weather and the
    calibration: their slab heights and two-octave sums (..., max_steps),
    which steps count, each chord's step length and whether it crosses the
    slab, and where it enters it (..., 3). A convective field's chord is cut
    at the clouds' own top where it enters (*depth_at*, *spread_at*: the
    weather's convective depth and anvil spread there; the shader's
    ``cloudChordToTop``)."""
    positions, counted, step_length, alive, start = _shadow_chords(
        spec, optics, points, sun_dirs, radius, max_steps, depth_at, spread_at
    )
    base, thickness = spec.slab
    h = (np.linalg.norm(positions, axis=-1) - radius - base) / max(thickness, 1e-3)
    coords = field_coords(positions, spec)
    pair = march_pairs(volume, coords, spec)
    return h, pair, counted, step_length, alive, start


def _shadow_chords(
    spec: DensityField,
    optics: CloudOptics,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
    max_steps: int,
    depth_at: Callable[[np.ndarray], np.ndarray] | None = None,
    spread_at: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, ...]:
    """The chords of :func:`_cloud_shadow_samples` (``cloudShadowChord``):
    their samples' positions (..., max_steps, 3), which steps count, each
    chord's step length, whether it crosses the slab, where it enters it."""
    dirs = np.broadcast_to(np.asarray(sun_dirs, dtype=np.float64), points.shape)
    base, thickness = spec.slab
    inner, outer = radius + base, radius + base + thickness
    r = np.linalg.norm(points, axis=-1)
    b = np.sum(points * dirs, axis=-1)
    leave = -b + np.sqrt(np.maximum((outer - r) * (outer + r) + b * b, 0.0))
    enter = np.where(
        r < inner,
        -b + np.sqrt(np.maximum((inner - r) * (inner + r) + b * b, 0.0)),
        0.0,
    )
    chord = leave - enter
    if spec.min_top < 1.0 and depth_at is not None:
        chord = _chord_to_top(
            spec, radius, points + dirs * enter[..., None], dirs, chord, depth_at,
            spread_at,
        )  # fmt: skip
    alive = (r < outer) & (chord > 0.0)
    target = max(optics.sun_step_length * CLOUD_SHADOW_STEP_SCALE, 1.0)
    steps = np.clip(np.ceil(chord / target), 1, max_steps).astype(np.int64)
    step_length = np.where(alive, chord, 0.0) / steps
    start = points + dirs * enter[..., None]
    k = np.arange(max_steps)
    positions = (
        start[..., None, :]
        + dirs[..., None, :] * ((k + 0.5) * step_length[..., None])[..., None]
    )
    counted = k < steps[..., None]
    return positions, counted, step_length, alive, start


def _cloud_shadow_depth(
    spec: DensityField,
    optics: CloudOptics,
    march: tuple[np.ndarray, ...],
    shift: ArrayLike,
    octave_mean: float,
    depth: ArrayLike = 0.0,
    shelf: tuple | None = None,
) -> np.ndarray:
    """:func:`cloud_shadow_on_sphere` from :func:`_cloud_shadow_samples`
    (*shift* with the cell octave's in it, *shelf* as
    :func:`_sun_depth`'s)."""
    h, pair, counted, step_length, alive, _ = march
    density = _march_density(spec, h, pair, shift, octave_mean, depth, shelf)
    density = np.where(counted, density, 0.0).sum(axis=-1)
    depth = density * step_length * spec.density * optics.shadow_strength
    return np.where(alive, depth, 0.0)


def _cloud_shadow_levels(
    spec: DensityField,
    optics: CloudOptics,
    march: tuple[np.ndarray, ...],
    shift: ArrayLike,
    octave_mean: float,
    depth: ArrayLike = 0.0,
    shelf: tuple | None = None,
) -> np.ndarray:
    """:func:`_cloud_shadow_depth`, and the depth a quarter, a half and three
    quarters of the way along each chord (``skyShadowLevels``: the
    steps' densities spread evenly over their lengths): (..., 4)."""
    h, pair, counted, step_length, alive, _ = march
    density = _march_density(spec, h, pair, shift, octave_mean, depth, shelf)
    scale = np.where(alive, step_length, 0.0) * spec.density * optics.shadow_strength
    per_step = np.where(counted, density, 0.0) * scale[..., None]
    after = np.cumsum(per_step, axis=-1)
    before = after - per_step
    steps = counted.sum(axis=-1)
    out = np.zeros(per_step.shape[:-1] + (4,))
    out[..., 0] = after[..., -1]
    for k in range(3):
        boundary = 0.25 * (k + 1) * steps
        i = np.minimum(np.floor(boundary).astype(np.int64), per_step.shape[-1] - 1)
        at = lambda a: np.take_along_axis(a, i[..., None], axis=-1)[..., 0]  # noqa: E731
        out[..., k + 1] = at(before) + at(per_step) * (boundary - i)
    return np.where(alive[..., None], out, 0.0)


def sun_depth_from_map(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
    max_steps: int,
    local_steps: int,
    shift_at: Callable[[np.ndarray], np.ndarray] | None = None,
    octave_mean: float | None = None,
    depth_at: Callable[[np.ndarray], np.ndarray] | None = None,
    spread_at: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """The shader's ``cloudMapSunDepth``: the optical depth toward the sun from
    points in the slab, as a cloud's lighting takes it from a cloud shadow
    map: the sun march's first *local_steps* steps through the field itself
    (the nearby clouds' shape), then the rest of the chord from the map's
    levels (:func:`cloud_shadow_on_sphere` with ``levels``, at the point where
    the sun's line enters the slab's base): the depth the chord accumulates
    from where the local march ended to where the sun march (``optics.sun_steps``)
    would have, linearly between the levels. 0 where that
    line does not enter the base (a low sun), which the shader leaves to the
    full sun march.

    :param points: (m, 3) planet-frame positions inside the slab
    :param sun_dirs: (m, 3) unit directions toward the sun (broadcast)
    :param max_steps: the map's most steps a chord takes
    :param local_steps: the local march's steps of ``optics.sun_step_length``
    :returns: (m,) optical depth
    """
    points = np.asarray(points, dtype=np.float64)
    dirs = np.broadcast_to(np.asarray(sun_dirs, dtype=np.float64), points.shape)
    inner = radius + spec.slab[0]
    outer = inner + spec.slab[1]
    r = np.linalg.norm(points, axis=-1)
    b = np.sum(points * dirs, axis=-1)
    # Back along the line to where it left the base's sphere (a negative
    # distance for a point in the slab under a sun above the horizon).
    root = (inner - r) * (inner + r) + b * b
    back = -b + np.sqrt(np.maximum(root, 0.0))
    valid = (root > 0.0) & (back < 0.0) & (r > inner) & (r < outer)
    entry = points + dirs * back[..., None]
    levels = cloud_shadow_on_sphere(
        volume, spec, optics, entry, dirs, radius, max_steps,
        shift_at=shift_at, octave_mean=octave_mean, levels=True,
        depth_at=depth_at, spread_at=spread_at,
    )  # fmt: skip
    # The chord from the entry to the slab's top
    r_e = np.linalg.norm(entry, axis=-1)
    b_e = np.sum(entry * dirs, axis=-1)
    chord = -b_e + np.sqrt(np.maximum((outer - r_e) * (outer + r_e) + b_e * b_e, 0.0))
    if spec.min_top < 1.0 and depth_at is not None:
        chord = _chord_to_top(spec, radius, entry, dirs, chord, depth_at, spread_at)
    reach = local_steps * optics.sun_step_length
    # Out to where the sun march would have reached (its steps), no farther
    window = max(optics.sun_steps - local_steps, 0) * optics.sun_step_length
    xs = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ys = np.stack(
        [np.zeros_like(levels[..., 0]), *(levels[..., k] for k in (1, 2, 3, 0))], -1
    ).reshape(-1, 5)
    safe = np.maximum(chord, 1e-9).ravel()

    def accumulated(distance):
        """The depth up to *distance* along the chord, linearly between the
        levels (the shader's ``cloudLevelDepth``)."""
        u = np.clip(distance.ravel() / safe, 0.0, 1.0)
        return np.array([np.interp(f, xs, y) for f, y in zip(u, ys)])

    tail = (accumulated(-back + reach + window) - accumulated(-back + reach)).reshape(
        back.shape
    )
    local = sun_optical_depth_on_sphere(
        volume,
        spec,
        replace(optics, sun_steps=local_steps),
        points,
        dirs,
        radius,
        shift=0.0 if shift_at is None else shift_at(entry),
        octave_mean=octave_mean,
    )
    return np.where(valid, local + tail, 0.0)


#: cloud_field.glsl's CLOUD_FAR_STEP and CLOUD_FAR_STEPS: the far segment's
#: steps (:func:`far_cloud_depth`), metres, and their most.
CLOUD_FAR_STEP = 600.0
CLOUD_FAR_STEPS = 12


def far_cloud_depth(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
    reach: float,
    shift_at: Callable[[np.ndarray], np.ndarray] | None = None,
    octave_mean: float | None = None,
    depth_at: Callable[[np.ndarray], np.ndarray] | None = None,
    spread_at: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """The shader's ``cloudFarDepth``: the clouds along the sun's ray from
    points (in or under the slab) past their own march (``sun_steps`` of
    ``sun_step_length``) out to *reach* metres, or to where the ray leaves
    the slab's top, in steps of about :data:`CLOUD_FAR_STEP`, the weather
    (and the cell octave) taken where the segment starts.

    :param volume: the noise octave (quantised, to match the GPU)
    :param spec: a resolved field (the billboards' layer's)
    :param optics: its optics (its march, step and shadow strength)
    :param points: (..., 3) planet-frame positions
    :param sun_dirs: (..., 3) unit directions toward the sun (broadcast)
    :param radius: sea-level radius, metres
    :param reach: how far along the ray, metres (0: nothing)
    :param shift_at: the weather's fbm shift at planet-frame positions
        ((m, 3) -> (m,)), taken where the segment starts; None = none
    :param octave_mean: the noise's mean; None = *volume*'s
    :param depth_at: the convective depth there, the same way; None = 0
    :param spread_at: the anvil shelf's spread there, the same way; None =
        no shelf
    :returns: (...) optical depth
    """
    _require_resolved(spec)
    points = np.asarray(points, dtype=np.float64)
    dirs = np.broadcast_to(np.asarray(sun_dirs, dtype=np.float64), points.shape)
    if octave_mean is None:
        octave_mean = float(volume.mean())
    near = max(optics.sun_steps, 0) * optics.sun_step_length
    base, thickness = spec.slab
    outer = radius + base + thickness
    r = np.linalg.norm(points, axis=-1)
    b = np.sum(points * dirs, axis=-1)
    leave = -b + np.sqrt(np.maximum((outer - r) * (outer + r) + b * b, 0.0))
    end = np.minimum(reach, leave)
    alive = (r < outer) & (end > near) & (reach > near)
    steps = np.clip(np.ceil((end - near) / CLOUD_FAR_STEP), 1, CLOUD_FAR_STEPS)
    step_length = np.where(alive, end - near, 0.0) / steps
    start = points + dirs * near
    k = np.arange(CLOUD_FAR_STEPS)
    positions = (
        start[..., None, :]
        + dirs[..., None, :] * ((k + 0.5) * step_length[..., None])[..., None]
    )
    h = (np.linalg.norm(positions, axis=-1) - radius - base) / max(thickness, 1e-3)
    coords = field_coords(positions, spec)
    pair = march_pairs(volume, coords, spec)

    def at(sample):
        if sample is None:
            return np.zeros(points.shape[:-1])
        return np.reshape(sample(start.reshape(-1, 3)), points.shape[:-1])

    convective = at(depth_at)
    origin = field_coords(start, spec)
    cell = cell_shift(volume, spec, origin, convective, octave_mean)
    shelf = None
    if spec.anvil and spread_at is not None:
        shelf = (at(spread_at), cell)
    density = _march_density(
        spec, h, pair, at(shift_at) + cell, octave_mean, convective, shelf
    )
    density = np.where(k < steps[..., None], density, 0.0).sum(axis=-1)
    depth = density * step_length * spec.density * optics.shadow_strength
    return np.where(alive, depth, 0.0)


def ground_shadow_table(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    radius: float,
    shift_table: ArrayLike,
    max_steps: int = 8,
    octave_mean: float | None = None,
    cosines: int = 32,
    coverages: int = 17,
    columns: int = 1024,
    seed: int = 0,
) -> np.ndarray:
    """What the clouds' shadow on the ground (:func:`cloud_shadow_on_sphere`)
    is on average, by the sun's elevation and the weather's coverage: where
    a pixel of ground spans several clouds, the shadow is this, not its
    detail (which would sparkle). The axes are :func:`deck_light_table`'s.

    :param volume: the noise octave (quantised, to match the GPU)
    :param spec: the deck's resolved field
    :param optics: the deck's optics
    :param radius: sea-level radius, metres
    :param shift_table: coverage to fbm shift (:func:`weather.shift_table`)
    :param max_steps: the march's most steps
    :param octave_mean: the noise's mean; None = *volume*'s
    :param cosines: sun cosines at the ground, evenly over
        [:data:`DECK_LIGHT_COS_MIN`, 1] (none below the horizon)
    :param coverages: weather coverages, evenly over [0, 1]
    :param columns: ground points averaged, spread over the planet
    :param seed: the sun's azimuth at each point
    :returns: (coverages, cosines) float32: the mean of ``exp2(-depth)``
    """
    from world_builder.clouds.weather import coverage_to_shift

    _require_resolved(spec)
    if octave_mean is None:
        octave_mean = float(volume.mean())
    up = _fibonacci_dirs(columns)
    reference = np.where(
        (np.abs(up[:, 2]) < 0.9)[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]
    )
    east = np.cross(reference, up)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    north = np.cross(up, east)
    azimuth = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, columns)
    level = np.cos(azimuth)[:, None] * east + np.sin(azimuth)[:, None] * north
    mu = np.linspace(DECK_LIGHT_COS_MIN, 1.0, cosines)
    lit = np.maximum(mu, 0.0)  # the sun at the horizon at most
    side = np.sqrt(1.0 - lit * lit)
    sun = lit[:, None, None] * up[None] + side[:, None, None] * level[None]
    ground = np.broadcast_to(up * radius, sun.shape)
    march = _cloud_shadow_samples(volume, spec, optics, ground, sun, radius, max_steps)
    shifts = coverage_to_shift(
        np.linspace(0.0, 1.0, coverages), np.asarray(shift_table)
    )
    table = np.empty((coverages, cosines), dtype=np.float32)
    for row, shift in enumerate(shifts):
        depth = _cloud_shadow_depth(spec, optics, march, shift, octave_mean)
        table[row] = np.exp2(-depth).mean(axis=1)
    table[:, mu < 0.0] = 0.0  # below the horizon: the planet's shadow
    return table


#: The lowest sun cosine (at the cloud) of :func:`deck_light_table`: below
#: it the planet's shadow has taken the sunlight at any cloud height.
DECK_LIGHT_COS_MIN = -0.3


def _fibonacci_dirs(count: int) -> np.ndarray:
    """:returns: (count, 3) unit directions spread evenly over the sphere"""
    index = np.arange(count) + 0.5
    z = 1.0 - 2.0 * index / count
    angle = np.pi * (1.0 + 5.0**0.5) * index
    ring = np.sqrt(1.0 - z * z)
    return np.stack([ring * np.cos(angle), ring * np.sin(angle), z], axis=1)


def deck_light_table(
    volume: np.ndarray,
    spec: DensityField,
    optics: CloudOptics,
    radius: float,
    shift_table: ArrayLike,
    octaves: int = 4,
    octave_mean: float | None = None,
    cosines: int = 32,
    coverages: int = 17,
    columns: int = 2048,
    seed: int = 0,
) -> np.ndarray:
    """What the planet's deck shows on average where its pixels are too big
    for the clouds' self-shadowing (cloud.frag, ``shading`` 0): the mean of
    its own close-up lighting, by the sun's elevation and the weather's
    coverage.

    Close up, a deck pixel is lit by ``vis = exp2(-sunOpticalDepthAt)`` at
    mid-slab, its sun term scaled by the powder term as well. Averaged over
    columns, weighted by their alpha seen from overhead, those make the far
    deck the blur of the near one: a low sun marches along the slab through
    the neighbouring clouds, which darkens it gradually to the terminator,
    in the sunlight's own (reddened) colour.

    :param volume: the noise octave (quantised, to match the GPU)
    :param spec: the deck's resolved field (its shell's
        :meth:`sphere.OctaveBand.field_of`)
    :param optics: the deck's optics (its ``max_optical_depth`` caps the alpha)
    :param radius: sea-level radius, metres
    :param shift_table: coverage to fbm shift (:func:`weather.shift_table`)
    :param octaves: octaves the deck evaluates
    :param octave_mean: the noise's mean; None = *volume*'s
    :param cosines: sun cosines, evenly over [:data:`DECK_LIGHT_COS_MIN`, 1]
    :param coverages: weather coverages, evenly over [0, 1]
    :param columns: columns averaged, spread over the planet
    :param seed: the sun's azimuth at each column
    :returns: (coverages, cosines, 3) float32: the mean of ``vis * powder
        term`` (the sun term's), of ``vis`` (the multiple-scattering
        fill's) and of ``vis ** octave_attenuation * powder term`` (the
        second order of scattering's, ``CloudOptics.octave_gain``); 1 where
        there is no cloud
    """
    from world_builder.clouds.weather import coverage_to_shift

    _require_resolved(spec)
    if octave_mean is None:
        octave_mean = float(volume.mean())
    up = _fibonacci_dirs(columns)
    base, thickness = spec.slab
    reference = np.where(
        (np.abs(up[:, 2]) < 0.9)[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]
    )
    east = np.cross(reference, up)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    north = np.cross(up, east)
    azimuth = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, columns)
    level = np.cos(azimuth)[:, None] * east + np.sin(azimuth)[:, None] * north

    # The deck's sample: its density is the mean of two through the slab,
    # its sun march starts at mid-slab.
    heights = np.array([0.3, 0.7])
    layers = up[:, None, :] * (radius + base + heights * thickness)[None, :, None]
    coords = field_coords(layers, spec)
    view_raw = fbm(volume, coords, spec, octaves, octave_mean)
    mid = up * (radius + base + 0.5 * thickness)
    mu = np.linspace(DECK_LIGHT_COS_MIN, 1.0, cosines)
    sun = (
        mu[:, None, None] * up[None]
        + np.sqrt(1.0 - mu * mu)[:, None, None] * level[None]
    )
    if optics.sun_steps > 0:
        march = _sun_march_samples(volume, spec, optics, mid[None], sun, radius)

    table = np.ones((coverages, cosines, 3), dtype=np.float32)
    shifts = coverage_to_shift(
        np.linspace(0.0, 1.0, coverages), np.asarray(shift_table)
    )
    for row, shift in enumerate(shifts):
        density = _slab_density(spec, heights, view_raw + shift).mean(axis=1)
        alpha = 1.0 - np.exp2(
            -np.minimum(spec.density * density * thickness, optics.max_optical_depth)
        )
        # Plus one clear, unshadowed column: an almost clear row would
        # otherwise rest on its few wisps (the far deck shows next to none
        # of them, but filters between the rows).
        total = alpha.sum() + 1.0
        if total <= 1.0 + 1e-9:
            continue
        if optics.sun_steps > 0:
            vis = np.exp2(-_sun_depth(spec, optics, *march, shift, octave_mean))
        else:
            vis = np.ones((cosines, columns))
        powder = 1.0 - np.exp2(-spec.density * density * optics.powder_length * 2.0)
        powder_term = 1.0 + optics.powder_strength * (powder - 1.0)
        table[row, :, 0] = ((vis * (alpha * powder_term)).sum(axis=1) + 1.0) / total
        table[row, :, 1] = ((vis * alpha).sum(axis=1) + 1.0) / total
        octave = vis**optics.octave_attenuation
        table[row, :, 2] = ((octave * (alpha * powder_term)).sum(axis=1) + 1.0) / total
    return table


# ── A recipe genus's shadow and far averages, from its own density ───────────


def recipe_shadow_on_sphere(
    volume: np.ndarray,
    cells: np.ndarray,
    genus: GenusField,
    points: np.ndarray,
    sun_dirs: np.ndarray,
    radius: float,
    max_steps: int,
    shift_at: Callable[[np.ndarray], np.ndarray] | None = None,
    octaves: int = 4,
    share_at: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """A recipe genus's optical depth toward the sun from points (below or
    in its slab): :func:`cloud_shadow_on_sphere`'s chord and steps, the
    density its recipe's (:func:`recipe_density_on_sphere`, the footprint
    one ``sun_step_length``), the weather where the chord enters the slab.
    This is the bakes' march (``skyShadowLevels`` with
    ``CLOUD_RECIPE_SHADOWS``: the shadow maps and the light volume), so the
    CPU's shade agrees with the maps'.

    :param genus: the recipe genus, its field the far level's (resolved) and
        its optics the deck's (step length, shadow strength)
    :param octaves: the far level's octaves
    :param share_at: a family's thick end's share at points (taken where the
        chord enters, as the shift); None = 0
    :returns: (...) optical depth
    """
    spec, optics = genus.field, genus.optics
    _require_resolved(spec)
    points = np.asarray(points, dtype=np.float64)
    depth = np.zeros(points.shape[:-1])
    if max_steps <= 0:
        return depth
    dirs = np.broadcast_to(np.asarray(sun_dirs, dtype=np.float64), points.shape)
    under = np.linalg.norm(points, axis=-1) < radius + sum(spec.slab)
    if not under.any():
        return depth
    positions, counted, step_length, alive, start = _shadow_chords(
        spec, optics, points[under], dirs[under], radius, max_steps
    )
    shift = np.zeros(start.shape[:-1])
    if shift_at is not None:
        shift = np.reshape(shift_at(start.reshape(-1, 3)), start.shape[:-1])
    share = np.zeros(start.shape[:-1])
    if share_at is not None:
        share = np.reshape(share_at(start.reshape(-1, 3)), start.shape[:-1])
    terms = recipe_terms(
        volume,
        cells,
        genus,
        positions,
        radius,
        octaves,
        optics.sun_step_length,
        share[..., None],
    )
    density = recipe_density_from(genus, *terms, shift[..., None], share[..., None])
    density = np.where(counted, density, 0.0).sum(axis=-1)
    total = density * step_length * spec.density * optics.shadow_strength
    depth[under] = np.where(alive, total, 0.0)
    return depth


def _table_frame(columns: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The far tables' columns (a Fibonacci lattice) and, at each, a level
    direction at a random azimuth (the sun's): (columns, 3) each."""
    up = _fibonacci_dirs(columns)
    reference = np.where(
        (np.abs(up[:, 2]) < 0.9)[:, None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]
    )
    east = np.cross(reference, up)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    north = np.cross(up, east)
    azimuth = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, columns)
    level = np.cos(azimuth)[:, None] * east + np.sin(azimuth)[:, None] * north
    return up, level


def recipe_deck_light_table(
    volume: np.ndarray,
    cells: np.ndarray,
    genus: GenusField,
    radius: float,
    shift_table: ArrayLike,
    octaves: int = 4,
    max_steps: int = 8,
    cosines: int = 32,
    coverages: int = 17,
    columns: int = 2048,
    ground_columns: int = 1024,
    seed: int = 0,
) -> np.ndarray:
    """:func:`deck_light_table` and :func:`ground_shadow_table` for a recipe
    genus, from its recipe's own density (:func:`recipe_terms`) rather than
    its field's fbm: the far view's lighting (the mean of its close-up
    light, a sun march of ``sun_steps`` from mid-slab, weighted by the
    columns' alpha from overhead), and the mean of its shadow on the ground
    (:func:`recipe_shadow_on_sphere`), so the far shading and the ground's
    mean shadow are the genus's (its cells, profile and erosion).

    :param genus: the recipe genus, its field the far level's (resolved) and
        its optics the deck's
    :param octaves: the far level's octaves
    :param max_steps: the ground shadow's most steps
    :returns: (coverages, cosines, 4) float32: :func:`deck_light_table`'s
        three channels with the ground's mean shadow third (the deck light
        texture's layout, field_setup's ``_deck_light``)
    """
    from world_builder.clouds.weather import coverage_to_shift

    spec, optics = genus.field, genus.optics
    _require_resolved(spec)
    base, thickness = spec.slab
    shifts = coverage_to_shift(
        np.linspace(0.0, 1.0, coverages), np.asarray(shift_table)
    )
    mu = np.linspace(DECK_LIGHT_COS_MIN, 1.0, cosines)
    out = np.ones((coverages, cosines, 4), dtype=np.float32)

    # The view's: two samples through the slab, the sun march from mid-slab.
    up, level = _table_frame(columns, seed)
    heights = np.array([0.3, 0.7])
    layers = up[:, None, :] * (radius + base + heights * thickness)[None, :, None]
    view = recipe_terms(volume, cells, genus, layers, radius, octaves)
    sun = (
        mu[:, None, None] * up[None]
        + np.sqrt(1.0 - mu * mu)[:, None, None] * level[None]
    )
    march = None
    if optics.sun_steps > 0:
        mid = up * (radius + base + 0.5 * thickness)
        steps = np.arange(optics.sun_steps) + 0.5
        positions = mid[None, :, None, :] + sun[..., None, :] * (
            steps[:, None] * optics.sun_step_length
        )
        march = recipe_terms(
            volume, cells, genus, positions, radius, octaves, optics.sun_step_length
        )

    # The ground's: chords from sea level toward the sun.
    g_up, g_level = _table_frame(ground_columns, seed)
    lit = np.maximum(mu, 0.0)
    g_sun = (
        lit[:, None, None] * g_up[None]
        + np.sqrt(1.0 - lit * lit)[:, None, None] * g_level[None]
    )
    ground = np.broadcast_to(g_up * radius, g_sun.shape)
    positions, counted, step_length, alive, _ = _shadow_chords(
        spec, optics, ground, g_sun, radius, max_steps
    )
    chords = recipe_terms(
        volume, cells, genus, positions, radius, octaves, optics.sun_step_length
    )
    scale = np.where(alive, step_length, 0.0) * spec.density * optics.shadow_strength

    for row, shift in enumerate(shifts):
        density = recipe_density_from(genus, *view, shift).mean(axis=1)
        alpha = 1.0 - np.exp2(
            -np.minimum(spec.density * density * thickness, optics.max_optical_depth)
        )
        total = alpha.sum() + 1.0  # one clear column (deck_light_table's)
        if total > 1.0 + 1e-9:
            if march is not None:
                along = recipe_density_from(genus, *march, shift).sum(axis=-1)
                vis = np.exp2(
                    -along
                    * optics.sun_step_length
                    * spec.density
                    * optics.shadow_strength
                )
            else:
                vis = np.ones((cosines, columns))
            powder = 1.0 - np.exp2(-spec.density * density * optics.powder_length * 2.0)
            powder_term = 1.0 + optics.powder_strength * (powder - 1.0)
            weight = alpha * powder_term
            out[row, :, 0] = ((vis * weight).sum(axis=1) + 1.0) / total
            out[row, :, 1] = ((vis * alpha).sum(axis=1) + 1.0) / total
            octave = vis**optics.octave_attenuation
            out[row, :, 3] = ((octave * weight).sum(axis=1) + 1.0) / total
        shade = recipe_density_from(genus, *chords, shift)
        depth = np.where(counted, shade, 0.0).sum(axis=-1) * scale
        out[row, :, 2] = np.exp2(-depth).mean(axis=1)
    out[:, mu < 0.0, 2] = 0.0  # below the horizon: the planet's shadow
    return out


def build_deck_light_texture(table: np.ndarray) -> Texture:
    """The far clouds' averages as a 2D float texture (x: the sun's cosine, y:
    the coverage), linearly filtered and clamped: RG32F for a
    :func:`deck_light_table`'s first two channels, RGB32F with the ground's
    shadow (:func:`ground_shadow_table`) third, RGBA32F with the second order
    of scattering's mean fourth (sphere's ``_deck_light``)."""
    coverages, cosines, channels = table.shape
    tex = Texture("cloud_deck_light")
    layout = {2: Texture.F_rg32, 3: Texture.F_rgb32, 4: Texture.F_rgba32}[channels]
    tex.setup_2d_texture(cosines, coverages, Texture.T_float, layout)
    # Panda keeps an RGB(A) texture's RAM image as BGR(A)
    if channels == 3:
        table = table[..., ::-1]
    elif channels == 4:
        table = table[..., [2, 1, 0, 3]]
    tex.set_ram_image(np.ascontiguousarray(table, dtype=np.float32).tobytes())
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex


def build_deck_light_array(tables: list) -> Texture:
    """The genera's far averages (:func:`deck_light_table`, four channels
    each, the same shape) as one RGBA32F 2D array texture, a page per genus
    (``genusDeckLight``), linearly filtered and clamped."""
    coverages, cosines, _ = np.shape(tables[0])
    tex = Texture("cloud_genus_deck_light")
    tex.setup_2d_texture_array(
        cosines, coverages, len(tables), Texture.T_float, Texture.F_rgba32
    )
    data = np.stack([np.asarray(t, dtype=np.float32) for t in tables])
    # Panda keeps an RGBA texture's RAM image as BGRA
    tex.set_ram_image(np.ascontiguousarray(data[..., [2, 1, 0, 3]]).tobytes())
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex
