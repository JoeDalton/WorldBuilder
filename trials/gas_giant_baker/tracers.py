"""The dye's four tracers and the palette that colours them (shared by sim.py, gpu_sim.py, the demo).

Channels (RGBA, each 0..1 except chromophore 0..CHROMO_MAX, stored /CHROMO_MAX):
    r  ammonia      thickness of the NH3 ice deck (white, high): zones and anticyclones ~1, belts ~0
    g  chromophore  the red-brown colourant, tinting whichever deck is on top (stored / CHROMO_MAX)
    b  clearing     thinning of the NH4SH deck (dark blue-grey holes); also darkens
    a  plume        freshness of moist convection (1 fresh, decays over tau_plume)

Palette, in the bake's display space (the old dye's: sRGB-ish 0..1), at latitude sin s:
    deck   = mix(TAN, WHITE, ammonia)                      the top deck's own colour
    colour = mix(deck * exp(-chromophore * K), DEEP, clearing) * mix(1, HAZE, polar(s))
    polar(s) = smoothstep(POLAR_LO, POLAR_HI, |s|)         the polar haze's share

The constants and the tracer tables (bands by latitude, vortices) live in palette.json, written by
fit_palette.py, which fits them to the old colour tables (sim.BANDS, sim.VORTICES).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PALETTE_JSON = HERE / "palette.json"
PALETTE_GLSL = HERE / "gpu" / "palette.glsl"
CHROMO_MAX = 3.0
POLAR_LO, POLAR_HI = 0.64, 1.0  # |sin lat| of 40 deg and the pole
PLUME = (1.0, 0.0, 0.0, 1.0)  # a fresh plume: thick white ammonia, no colourant, fresh
DESCRIPTION = "tracers r=ammonia g=chromophore/3 b=clearing a=plume"

# the constants fit_palette.py starts from (and the fallback before it has run)
DEFAULT = dict(white=[0.97, 0.95, 0.91], tan=[0.62, 0.52, 0.42], k=[0.10, 0.80, 1.40],
               deep=[0.30, 0.32, 0.36], haze=[0.70, 0.70, 0.65])


def load(path: Path = PALETTE_JSON) -> dict:
    """palette.json: constants (white, tan, k, deep, haze), bands [[lat_deg, a, c, h], ...],
    vortices [[a, c, h], ...] (sim.VORTICES' order)."""
    if path.exists():
        return json.loads(path.read_text())
    return dict(DEFAULT, bands=None, vortices=None)


def polar(sin_lat):
    x = np.clip((np.abs(sin_lat) - POLAR_LO) / (POLAR_HI - POLAR_LO), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def colour(t: np.ndarray, sin_lat, pal: dict) -> np.ndarray:
    """Display colour of tracers t (..., >=3: ammonia, chromophore (unscaled, 0..CHROMO_MAX), clearing)."""
    a, c, h = t[..., 0:1], t[..., 1:2], t[..., 2:3]
    white, tan, k, deep, haze = (np.asarray(pal[n], float) for n in ("white", "tan", "k", "deep", "haze"))
    deck = tan + (white - tan) * a
    col = deck * np.exp(-c * k)
    col = col + (deep - col) * h
    w = polar(np.asarray(sin_lat, float))[..., None]
    return col * (1.0 + (haze - 1.0) * w)


def invert(rgb: np.ndarray, sin_lat, pal: dict, iters: int = 40, reg_h: float = 0.02,
           fixed_a: np.ndarray | None = None, x0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Tracers (ammonia, chromophore, clearing) whose colour is nearest rgb (..., 3), by projected
    Gauss-Newton within the bounds, a small penalty on clearing (it only explains what the others
    cannot). fixed_a: hold ammonia at these values; x0: the start (..., 3). Returns (tracers (..., 3), residual rgb)."""
    rgb = np.asarray(rgb, float)
    shape = rgb.shape[:-1]
    s = np.broadcast_to(np.asarray(sin_lat, float), shape)
    t = np.stack([np.full(shape, 0.5), np.full(shape, 0.3), np.zeros(shape)], -1)
    if x0 is not None:
        t = np.array(np.broadcast_to(x0, shape + (3,)), float)
    if fixed_a is not None:
        t[..., 0] = np.broadcast_to(fixed_a, shape)
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([1.0, CHROMO_MAX, 1.0])
    free = np.array([fixed_a is None, True, True])
    eps = 1e-4
    for _ in range(iters):
        f0 = colour(t, s, pal) - rgb
        J = np.empty(shape + (3, 3))
        for j in range(3):
            dt = np.zeros(3)
            dt[j] = eps
            J[..., :, j] = (colour(t + dt, s, pal) - rgb - f0) / eps if free[j] else 0.0
        # rows: 3 colour residuals + the clearing penalty
        A = np.concatenate([J, np.zeros(shape + (1, 3))], -2)
        A[..., 3, 2] = reg_h
        r = np.concatenate([f0, reg_h * t[..., 2:3]], -1)
        AtA = np.einsum("...ki,...kj->...ij", A, A) + 1e-6 * np.eye(3)
        Atr = np.einsum("...ki,...k->...i", A, r)
        grad = Atr  # d(|r|^2/2)/dt
        # active set: a variable on a bound whose descent leads out of it is held, the rest solved for
        held = ((t <= lo + 1e-9) & (grad > 0)) | ((t >= hi - 1e-9) & (grad < 0)) | ~free
        keep = (~held).astype(float)
        M = AtA * keep[..., :, None] * keep[..., None, :] + np.eye(3) * (1.0 - keep)[..., None, :]
        step = np.linalg.solve(M, -(Atr * keep)[..., None])[..., 0] * keep
        t = np.clip(t + step, lo, hi)
    return t, colour(t, s, pal) - rgb


def band_tracers(phi: np.ndarray, pal: dict) -> np.ndarray:
    """(n, 4) band targets at latitudes phi (rad): the fitted table, interpolated; plume 0."""
    b = np.asarray(pal["bands"], float)
    lat = np.degrees(phi)
    out = np.zeros((len(phi), 4))
    for k in range(3):
        out[:, k] = np.interp(lat, b[:, 0], b[:, k + 1])
    return out


def vortex_tracers(pal: dict) -> list[np.ndarray]:
    return [np.array([*v, 0.0]) for v in pal["vortices"]]


def pack(t: np.ndarray) -> np.ndarray:
    """Tracers (unscaled chromophore) -> stored (all channels 0..1)."""
    out = np.array(t, float, copy=True)
    out[..., 1] /= CHROMO_MAX
    return out


def glsl_defines(pal: dict) -> str:
    """#defines for gpu/palette.glsl."""
    v = lambda x: "vec3({:.5f}, {:.5f}, {:.5f})".format(*x)  # noqa: E731
    return (f"#define PAL_WHITE {v(pal['white'])}\n#define PAL_TAN {v(pal['tan'])}\n#define PAL_K {v(pal['k'])}\n"
            f"#define PAL_DEEP {v(pal['deep'])}\n#define PAL_HAZE {v(pal['haze'])}\n"
            f"#define PAL_CHROMO_MAX {CHROMO_MAX:.5f}\n#define PAL_POLAR vec2({POLAR_LO:.5f}, {POLAR_HI:.5f})\n")


def glsl(pal: dict) -> str:
    """The palette as GLSL: defines + gpu/palette.glsl."""
    return glsl_defines(pal) + PALETTE_GLSL.read_text()
