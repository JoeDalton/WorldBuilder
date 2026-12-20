"""Fit the tracer palette (tracers.py) to the old colour tables and write palette.json.

    python trials/gas_giant_baker/fit_palette.py [--out palette.json]

Held by hand (else the fit buys exactness with a green TAN and a pure blue DEEP): WHITE (a fresh plume),
TAN (the NH4SH deck: dull tan, darker, lying deeper), DEEP (a clearing: dark blue-grey). Unknowns: the
chromophore's absorption K, the polar haze's tint HAZE, each band knot's tracers (ammonia, chromophore,
clearing), each vortex's chromophore and clearing (its ammonia held: the anticyclones are high,
thick-capped). Least squares on the colour, a small penalty on clearing.

The band table written is dense (every BAND_STEP_DEG): the old colour profile, interpolated, inverted
latitude by latitude with the palette fixed; tracers interpolated between knots would not give the
colours interpolated (the palette is not linear). Prints the residual per knot, per vortex and over the
dense table. CPU only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tracers  # noqa: E402

# sim.py imports world_builder; only its tables are needed here
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sim  # noqa: E402

VORTEX_AMMONIA = [0.85, 1.0, 1.0, 1.0, 0.8, 0.95]  # sim.VORTICES' order: GRS, 3 white ovals, small red, north
REG_H = 0.05
BAND_STEP_DEG = 0.25
TAN = [0.60, 0.50, 0.40]
DEEP = [0.28, 0.31, 0.36]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=tracers.PALETTE_JSON)
    a = ap.parse_args()
    lat_b = np.array([b[0] for b in sim.BANDS], float)
    col_b = np.array([b[1] for b in sim.BANDS], float)
    col_v = np.array([v[4] for v in sim.VORTICES], float)
    s_b = np.sin(np.radians(lat_b))
    s_v = np.sin(np.radians([v[0] for v in sim.VORTICES]))
    nb, nv = len(lat_b), len(col_v)
    d = tracers.DEFAULT
    white = np.array(d["white"])

    def unpack(x):
        g = x[:6].reshape(2, 3)
        pal = dict(white=white, tan=np.array(TAN), k=g[0], deep=np.array(DEEP), haze=g[1])
        tb = x[6:6 + 3 * nb].reshape(nb, 3)
        cv = x[6 + 3 * nb:].reshape(nv, 2)
        tv = np.concatenate([np.array(VORTEX_AMMONIA)[:, None], cv], 1)
        return pal, tb, tv

    def resid(x):
        pal, tb, tv = unpack(x)
        rb = tracers.colour(tb, s_b, pal) - col_b
        rv = tracers.colour(tv, s_v, pal) - col_v
        return np.concatenate([rb.ravel(), rv.ravel(), REG_H * tb[:, 2], REG_H * tv[:, 2]])

    x0 = np.concatenate([d["k"], d["haze"], np.tile([0.5, 0.3, 0.0], nb), np.tile([0.3, 0.0], nv)])
    lo = np.concatenate([[0.0] * 3, [0.3] * 3, np.tile([0, 0, 0], nb), np.tile([0, 0], nv)])
    hi = np.concatenate([[3.0] * 3, [1.0] * 3, np.tile([1, tracers.CHROMO_MAX, 1], nb),
                         np.tile([tracers.CHROMO_MAX, 1], nv)])
    fit = least_squares(resid, np.clip(x0, lo, hi), bounds=(lo, hi), max_nfev=20000)
    pal, tb, tv = unpack(fit.x)

    # the report: per knot, per vortex, and between knots
    print(f"palette: tan {np.round(pal['tan'], 3)}  k {np.round(pal['k'], 3)}  deep {np.round(pal['deep'], 3)}"
          f"  haze {np.round(pal['haze'], 3)}")
    print(f"{'lat':>6} {'target':>20} {'fitted':>20} {'ammonia':>8} {'chromo':>7} {'clear':>6} {'|err|':>6}")
    fb = tracers.colour(tb, s_b, pal)
    for i in range(nb):
        print(f"{lat_b[i]:6.0f} {str(np.round(col_b[i], 2)):>20} {str(np.round(fb[i], 2)):>20} "
              f"{tb[i, 0]:8.2f} {tb[i, 1]:7.2f} {tb[i, 2]:6.2f} {np.abs(fb[i] - col_b[i]).max():6.3f}")
    fv = tracers.colour(tv, s_v, pal)
    for i in range(nv):
        print(f"vortex {i} {str(np.round(col_v[i], 2)):>20} {str(np.round(fv[i], 2)):>20} "
              f"{tv[i, 0]:8.2f} {tv[i, 1]:7.2f} {tv[i, 2]:6.2f} {np.abs(fv[i] - col_v[i]).max():6.3f}")
    lat = np.arange(-90.0, 90.0 + 1e-9, BAND_STEP_DEG)
    want = np.stack([np.interp(lat, lat_b, col_b[:, k]) for k in range(3)], -1)
    start = np.stack([np.interp(lat, lat_b, tb[:, k]) for k in range(3)], -1)  # warm start: the knots'
    tl, r = tracers.invert(want, np.sin(np.radians(lat)), pal, iters=100, reg_h=REG_H, x0=start)
    err = np.abs(r).max(-1)
    print(f"dense table ({BAND_STEP_DEG} deg): max |err| {err.max():.3f} at lat {lat[err.argmax()]:.1f}, "
          f"mean {err.mean():.4f}  (8-bit step 0.004)")

    out = dict(white=list(map(float, white)), tan=list(map(float, pal["tan"])), k=list(map(float, pal["k"])),
               deep=list(map(float, pal["deep"])), haze=list(map(float, pal["haze"])),
               bands=[[float(lat[i]), *map(float, tl[i])] for i in range(len(lat))],
               vortices=[list(map(float, tv[i])) for i in range(nv)],
               fit=dict(max_err_knots=float(np.abs(fb - col_b).max()), max_err_vortices=float(np.abs(fv - col_v).max()),
                        max_err_between=float(err.max())))
    a.out.write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
