"""
The native noise library (``terrain/native/noise.c``, ``libwb_noise``): its
ctypes binding, loaded once. :mod:`world_builder.noise.simplex` sums its
octaves there, and the terrain's chunks, the clouds' noise volume, the swell
and the asteroids' scatter run their loops there. ``invoke native`` builds it
in a source checkout; the wheels ship it. ``WORLD_BUILDER_NO_NATIVE_NOISE``
forces numpy, ``WORLD_BUILDER_REQUIRE_NATIVE`` makes a missing library an
error.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from world_builder.noise.simplex import _Plan

LOGGER = logging.getLogger(__name__)

#: Interface version of the native library (``WB_NOISE_ABI`` in noise.c).
_NATIVE_ABI = 15
_SUFFIX = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
#: Where the native noise library is built and shipped. Found by path: the
#: ``native`` package's own imports lead back here.
NATIVE_LIBRARY = (
    Path(__file__).parents[1] / "terrain" / "native" / f"libwb_noise{_SUFFIX}"
)


class _NativeNoise:
    """ctypes binding of ``terrain/native/noise.c``."""

    def __init__(self, lib: ctypes.CDLL):
        ptr, i64, i32, f64 = (
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_double,
        )
        lib.wb_simplex3.argtypes = [ptr, i64, ctypes.c_uint64, ptr]
        lib.wb_fbm.argtypes = [ptr, i64, i32, ptr, ptr, ptr, ptr]
        lib.wb_ridged.argtypes = [ptr, i64, i32, ptr, ptr, ptr, f64, f64, ptr]
        lib.wb_volume_fbm.argtypes = [
            ptr,
            i64,
            ptr,
            i64,
            i32,
            i32,
            ptr,
            ptr,
            ptr,
            f64,
            ptr,
        ]
        lib.wb_swell_heights.argtypes = [ptr, ptr, ptr, ptr, i64, ptr]
        lib.wb_swell_heights.restype = None
        for function in (lib.wb_simplex3, lib.wb_fbm, lib.wb_ridged, lib.wb_volume_fbm):
            function.restype = None
        # The LOD selection (lod.c; world_builder.terrain.quadtree).
        lib.wb_lod_new.argtypes = [f64, i32, i64, f64]
        lib.wb_lod_new.restype = ptr
        lib.wb_lod_free.argtypes = [ptr]
        lib.wb_lod_set_params.argtypes = [ptr, f64, f64, f64, f64, i32, f64, f64]
        lib.wb_lod_reset.argtypes = [ptr]
        lib.wb_lod_set_bounds.argtypes = [ptr, ptr, ptr, i64]
        lib.wb_lod_set_ready.argtypes = [ptr, ptr, i32, i64]
        lib.wb_lod_select.argtypes = [ptr, ptr, ptr]
        lib.wb_lod_result.argtypes = [ptr, i32, ctypes.POINTER(i64)]
        lib.wb_lod_result.restype = ctypes.POINTER(i32)
        # A chunk's geometry (chunk.c; world_builder.terrain.chunkgen).
        lib.wb_face_grid.argtypes = [i32, ptr, i64, ptr, i64, ptr]
        lib.wb_chunk_surface.argtypes = [ptr, ptr, i64, i32, i32, f64, ptr, ptr]
        lib.wb_chunk_pack.argtypes = [
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            f64,
            f64,
            i32,
            ptr,
            ptr,
            ptr,
        ]
        for function in (
            lib.wb_face_grid,
            lib.wb_chunk_surface,
            lib.wb_chunk_pack,
            lib.wb_lod_free,
            lib.wb_lod_set_params,
            lib.wb_lod_reset,
            lib.wb_lod_set_bounds,
            lib.wb_lod_set_ready,
            lib.wb_lod_select,
        ):
            function.restype = None
        self._lib = lib

    @property
    def lib(self) -> ctypes.CDLL:
        """The loaded library, its signatures set (for the other native
        modules: ``quadtree.NativeLodSelector``)"""
        return self._lib

    def simplex3(self, points: np.ndarray, seed: np.uint64) -> np.ndarray:
        points = np.ascontiguousarray(points, dtype=np.float64)
        out = np.empty(len(points))
        self._lib.wb_simplex3(
            points.ctypes.data, len(points), int(seed), out.ctypes.data
        )
        return out

    def fbm(self, points: np.ndarray, plan: _Plan) -> np.ndarray:
        """:returns: the plan's weighted sum of octaves, not normalised"""
        points = np.ascontiguousarray(points, dtype=np.float64)
        out = np.empty(len(points))
        self._lib.wb_fbm(
            points.ctypes.data,
            len(points),
            len(plan.weights),
            plan.frames.ctypes.data,
            plan.seeds.ctypes.data,
            plan.weights.ctypes.data,
            out.ctypes.data,
        )
        return out

    def ridged(
        self, points: np.ndarray, plan: _Plan, offset: float, gain: float
    ) -> np.ndarray:
        """:returns: the ridged sum over the plan's octaves, not normalised"""
        points = np.ascontiguousarray(points, dtype=np.float64)
        out = np.empty(len(points))
        self._lib.wb_ridged(
            points.ctypes.data,
            len(points),
            len(plan.weights),
            plan.frames.ctypes.data,
            plan.seeds.ctypes.data,
            plan.weights.ctypes.data,
            offset,
            gain,
            out.ctypes.data,
        )
        return out

    def volume_fbm(
        self,
        volume: np.ndarray,
        coords: np.ndarray,
        scales: np.ndarray,
        weights: np.ndarray,
        offsets: np.ndarray,
        evaluated: int,
        octave_mean: float,
    ) -> np.ndarray:
        """``clouds.noise.volume_fbm``: see ``wb_volume_fbm`` in noise.c.

        :param volume: (n, n, n) float32, indexed [z, y, x]
        :param coords: (..., 3) noise coords
        :returns: (...) float64
        """
        volume = np.ascontiguousarray(volume, dtype=np.float32)
        coords = np.asarray(coords, dtype=np.float64)
        shape = coords.shape[:-1]
        flat = np.ascontiguousarray(coords.reshape(-1, 3))
        scales = np.ascontiguousarray(scales, dtype=np.float64)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        offsets = np.ascontiguousarray(offsets, dtype=np.float64)
        out = np.empty(len(flat))
        self._lib.wb_volume_fbm(
            volume.ctypes.data,
            volume.shape[0],
            flat.ctypes.data,
            len(flat),
            len(weights),
            evaluated,
            scales.ctypes.data,
            weights.ctypes.data,
            offsets.ctypes.data,
            octave_mean,
            out.ctypes.data,
        )
        return out.reshape(shape)

    def face_grid(self, face: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``cubesphere.face_dirs(face, *np.meshgrid(a, b))``: (len(b) *
        len(a), 3) unit vectors, rows along *b*"""
        a = np.ascontiguousarray(a, dtype=np.float64)
        b = np.ascontiguousarray(b, dtype=np.float64)
        out = np.empty((len(b) * len(a), 3))
        self._lib.wb_face_grid(
            int(face), a.ctypes.data, len(a), b.ctypes.data, len(b), out.ctypes.data
        )
        return out

    def chunk_surface(
        self,
        dirs: np.ndarray,
        elevation: np.ndarray,
        border: int,
        step: int,
        radius: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """A chunk's normals and slope (``wb_chunk_surface`` in chunk.c).

        :param dirs: (n, n, 3) the sampled grid's directions
        :param elevation: (n, n) its heights, metres
        :returns: the inner grid's normals (VERTS^2, 3) and slope in degrees
            (VERTS^2,), from the normals at +-*step* samples
        """
        dirs = np.ascontiguousarray(dirs, dtype=np.float64)
        elevation = np.ascontiguousarray(elevation, dtype=np.float64)
        count = (elevation.shape[0] - 2 * border) ** 2
        normals = np.empty((count, 3))
        slope = np.empty(count)
        self._lib.wb_chunk_surface(
            dirs.ctypes.data,
            elevation.ctypes.data,
            elevation.shape[0],
            int(border),
            int(step),
            float(radius),
            normals.ctypes.data,
            slope.ctypes.data,
        )
        return normals, slope

    def chunk_pack(
        self,
        out: np.ndarray,
        dirs: np.ndarray,
        elevation: np.ndarray,
        normals: np.ndarray,
        weights: np.ndarray,
        centre: np.ndarray,
        radius: float,
        skirt_depth: float,
        sea: bool,
        liquid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fill a chunk's vertex buffer (``wb_chunk_pack`` in chunk.c).

        :param out: the buffer, ``chunkgen.VERTEX_DTYPE``, grid then skirt
        :param dirs: (VERTS^2, 3) the inner grid's directions
        :param elevation: (VERTS^2,) its heights
        :param normals: (VERTS^2, 3)
        :param weights: (VERTS^2, 10) uint8: the six biome bytes, then the
            far forest's four
        :param sea: the box holds the water the shader lifts the seabed to
        :param liquid: (VERTS^2,) a river's or lake's surface over each
            vertex (``rivers.DRY``: none); None = none anywhere
        :returns: the drawn vertices' box (min, max), centre-relative float32
        """
        assert out.dtype.itemsize == 48 and out.flags.c_contiguous
        assert weights.shape[1] == 10
        dirs = np.ascontiguousarray(dirs, dtype=np.float64)
        elevation = np.ascontiguousarray(elevation, dtype=np.float64)
        normals = np.ascontiguousarray(normals, dtype=np.float64)
        weights = np.ascontiguousarray(weights, dtype=np.uint8)
        centre = np.ascontiguousarray(centre, dtype=np.float64)
        if liquid is not None:
            liquid = np.ascontiguousarray(liquid, dtype=np.float64)
        box_min = np.empty(3, dtype=np.float32)
        box_max = np.empty(3, dtype=np.float32)
        self._lib.wb_chunk_pack(
            dirs.ctypes.data,
            elevation.ctypes.data,
            normals.ctypes.data,
            weights.ctypes.data,
            None if liquid is None else liquid.ctypes.data,
            centre.ctypes.data,
            float(radius),
            float(skirt_depth),
            int(sea),
            out.ctypes.data,
            box_min.ctypes.data,
            box_max.ctypes.data,
        )
        return box_min, box_max

    def swell_heights(
        self, swell: Any, points: np.ndarray, depths: np.ndarray, max_freqs: np.ndarray
    ) -> np.ndarray:
        """``wb_swell_heights`` (world_builder.ocean.swell): the water's
        height at (n, 3) sea-level points, metres

        :param swell: a ``WbSwell`` ctypes structure
        """
        points = np.ascontiguousarray(points, dtype=np.float64)
        depths = np.ascontiguousarray(depths, dtype=np.float64)
        max_freqs = np.ascontiguousarray(max_freqs, dtype=np.float64)
        out = np.empty(len(points))
        self._lib.wb_swell_heights(
            ctypes.addressof(swell),
            points.ctypes.data,
            depths.ctypes.data,
            max_freqs.ctypes.data,
            len(points),
            out.ctypes.data,
        )
        return out


def native_library() -> _NativeNoise | None:
    """:returns: the native noise library's binding, or None (numpy runs);
    for the other noise modules (``clouds.noise``)"""
    return _native()


@functools.cache
def _native() -> _NativeNoise | None:
    """:returns: the native noise library, or None to use numpy"""
    if os.environ.get("WORLD_BUILDER_NO_NATIVE_NOISE"):
        return None
    if not NATIVE_LIBRARY.exists():
        problem = f"{NATIVE_LIBRARY.name} is not built"
    else:
        try:
            lib = ctypes.CDLL(str(NATIVE_LIBRARY))
        except OSError as error:
            problem = f"cannot load {NATIVE_LIBRARY.name}: {error}"
        else:
            if lib.wb_noise_abi() == _NATIVE_ABI:
                return _NativeNoise(lib)
            problem = f"{NATIVE_LIBRARY.name} is out of date"
    message = (
        f"{problem}: noise runs in numpy, terrain generation is about 3x "
        "slower. Build it with `invoke native` (docs/source/native_build.md)."
    )
    if os.environ.get("WORLD_BUILDER_REQUIRE_NATIVE"):
        raise RuntimeError(message)
    LOGGER.warning(message)
    return None


def native_noise() -> bool:
    """:returns: whether the native noise library is in use"""
    return _native() is not None
