"""Throwaway spike: a gas giant's cloud tops from a 2D flow on a sphere.

Equivalent-barotropic (one-layer quasi-geostrophic) potential vorticity on a
lat-lon grid, unit radius, Omega = 1 (time unit 1/Omega; Jupiter: 1.58 h).
  q = lap(psi) - psi / Ld(lat)^2 + f,   Dq/Dt = forcing - hyperviscosity
Jets: the zonal mean u relaxed to a Jupiter-like profile. Vortices: Gaussian
PV stamps nudged where the vortex is. Dye: four tracers carried by the flow (tracers.py: ammonia,
chromophore, clearing, plume), relaxed slowly to the bands' tracers, with fresh convective plumes
popping in belts; colour from the tracers through the palette (palette.json, fit_palette.py).
Advection: semi-Lagrangian, cubic, clamped to the cell's corners (monotone).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))
from world_builder.terrain.pngio import write_png  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracers  # noqa: E402

OMEGA_A_MPS = 1.76e-4 * 7.1e7  # Jupiter's Omega * a: 12,500 m/s per unit speed
PAD = 3

# Jets: (latitude deg, peak m/s, half width deg); roughly Jupiter's (Porco 2003).
JETS = [
    (-72, 25, 2.5), (-66, -15, 2.0), (-61, 30, 2.0), (-56, -15, 2.0), (-50, 40, 2.0),
    (-45, -15, 1.8), (-40, 35, 1.8), (-35, -20, 1.8), (-31, 45, 1.8),
    (-26.5, 60, 2.0), (-19.5, -55, 2.0), (-7, 100, 5.0), (7, 100, 5.0),
    (16.5, -35, 1.8), (23.7, 165, 1.6), (29, -25, 1.8), (35, 35, 1.8), (40, -15, 1.8),
    (45, 30, 1.8), (50, -15, 2.0), (55, 30, 2.0), (61, -15, 2.0), (66, 25, 2.5),
]
# Band colours by latitude (deg, linear-ish sRGB 0..1), interpolated: the far look the tracers' palette
# is fitted to (fit_palette.py), no longer used by the model itself.
BANDS = [
    (-90, (0.42, 0.40, 0.33)), (-62, (0.52, 0.47, 0.38)), (-45, (0.70, 0.60, 0.48)),
    (-38, (0.86, 0.80, 0.70)), (-30, (0.66, 0.52, 0.40)), (-26, (0.92, 0.88, 0.80)),
    (-20, (0.94, 0.92, 0.88)), (-18, (0.62, 0.42, 0.30)), (-10, (0.70, 0.50, 0.36)),
    (-7, (0.93, 0.88, 0.78)), (0, (0.96, 0.92, 0.84)), (6, (0.90, 0.84, 0.74)),
    (8, (0.62, 0.30, 0.20)), (16, (0.70, 0.38, 0.26)), (18, (0.92, 0.84, 0.72)),
    (22, (0.86, 0.68, 0.52)), (25, (0.95, 0.90, 0.82)), (30, (0.74, 0.58, 0.44)),
    (38, (0.88, 0.80, 0.68)), (45, (0.70, 0.60, 0.46)), (60, (0.56, 0.50, 0.40)),
    (90, (0.42, 0.40, 0.34)),
]
# Vortices: (lat, lon deg, radius rad, strength (rel. PV, units of Omega), colour: fit_palette.py's target)
VORTICES = [
    (-22.0, 60.0, 0.11, 0.15, (0.80, 0.28, 0.14)),   # the big red oval
    (-33.0, 140.0, 0.035, 0.30, (0.97, 0.95, 0.92)),  # white ovals
    (-33.0, 200.0, 0.030, 0.30, (0.97, 0.95, 0.92)),
    (-33.0, 280.0, 0.032, 0.30, (0.97, 0.95, 0.92)),
    (-20.0, 230.0, 0.05, 0.20, (0.85, 0.45, 0.25)),   # a smaller red one
    (41.0, 100.0, 0.03, 0.25, (0.92, 0.86, 0.76)),
]
# Convective plume belts: (lat lo, lat hi, pops per unit time)
PLUME_BELTS = [(-18, -9, 0.05), (9, 17, 0.04), (-34, -27, 0.015), (27, 33, 0.015)]


class Grid:
    def __init__(self, nlat: int):
        self.nlat, self.nlon = nlat, 2 * nlat
        self.dphi = np.pi / nlat
        self.dlam = 2 * np.pi / self.nlon
        self.phi = -np.pi / 2 + (np.arange(nlat) + 0.5) * self.dphi
        self.lam = np.arange(self.nlon) * self.dlam
        self.cos = np.cos(self.phi)
        self.sin = np.sin(self.phi)
        self.cos_face = np.cos(-np.pi / 2 + np.arange(nlat + 1) * self.dphi)
        self.cos_face[[0, -1]] = 0.0
        P, L = np.meshgrid(self.phi, self.lam, indexing="ij")
        self.P, self.L = P, L
        self.xyz = np.stack([np.cos(P) * np.cos(L), np.cos(P) * np.sin(L), np.sin(P)], -1)
        self.east = np.stack([-np.sin(L), np.cos(L), np.zeros_like(L)], -1)
        self.north = np.stack([-np.sin(P) * np.cos(L), -np.sin(P) * np.sin(L), np.cos(P)], -1)
        self.area = np.repeat(self.cos[:, None], self.nlon, 1)
        self.area /= self.area.sum()


def pad(grid: Grid, a: np.ndarray) -> np.ndarray:
    """Rows past the poles are the rows on the other side, half a turn round."""
    h = grid.nlon // 2
    south = np.roll(a[:PAD][::-1], h, axis=1)
    north = np.roll(a[-PAD:][::-1], h, axis=1)
    a = np.concatenate([south, a, north], 0)
    return np.concatenate([a[:, -PAD:], a, a[:, :PAD]], 1)


def coords(grid: Grid, p: np.ndarray) -> np.ndarray:
    """Unit vectors -> fractional (row, column) of the padded array."""
    lat = np.arcsin(np.clip(p[..., 2], -1, 1))
    lon = np.mod(np.arctan2(p[..., 1], p[..., 0]), 2 * np.pi)
    j = (lat + np.pi / 2) / grid.dphi - 0.5 + PAD
    i = lon / grid.dlam + PAD
    return np.stack([j, i])


def sample(grid: Grid, a: np.ndarray, c: np.ndarray, order: int = 3, clamp: bool = True):
    pa = pad(grid, a)
    out = ndimage.map_coordinates(pa, c, order=order, mode="nearest")
    if clamp and order > 1:
        j0 = np.clip(np.floor(c[0]).astype(int), 0, pa.shape[0] - 2)
        i0 = np.clip(np.floor(c[1]).astype(int), 0, pa.shape[1] - 2)
        corners = np.stack([pa[j0, i0], pa[j0 + 1, i0], pa[j0, i0 + 1], pa[j0 + 1, i0 + 1]])
        out = np.clip(out, corners.min(0), corners.max(0))
    return out


class Model:
    def __init__(self, nlat: int, ld0: float, seed: int, tau_jet: float, tau_dye: float,
                 tau_vortex: float, hyper_steps: float, dt: float, plume_scale: float, tau_drag: float = 300.0,
                 tau_ls: float = 50.0, ls_m: int = 6, tau_q: float = 1e12,
                 k_relax: float = 12.0):
        self.g = g = Grid(nlat)
        self.rng = np.random.default_rng(seed)
        self.dt, self.tau_jet, self.tau_dye, self.tau_vortex = dt, tau_jet, tau_dye, tau_vortex
        self.plume_scale = plume_scale
        self.tau_drag = tau_drag
        self.tau_ls, self.ls_m = tau_ls, ls_m
        self.tau_q = tau_q
        self.tau_plume = 30.0
        self.k_relax = k_relax
        self.t = 0.0
        # 1/Ld^2: Ld = ld0 / |sin lat|, capped near the equator
        self.inv_ld2 = (np.maximum(np.abs(g.sin), 0.2) / ld0) ** 2
        self.f = 2.0 * g.sin
        self.U = self.jet_profile(g.phi)
        self.pal = tracers.load()
        self.band = self.band_tracers(g.phi, self.pal)  # (nlat, 4), stored units
        self._build_poisson()
        self._build_filters(hyper_steps)
        # start: the jets' PV, plus noise
        psi_bar = self.psi_of_u(self.U)
        zeta_bar = self.zeta_of_u(self.U)
        self.q_jets = zeta_bar - self.inv_ld2 * psi_bar
        q = np.repeat(self.q_jets[:, None], g.nlon, 1)
        q += 2e-4 * ndimage.gaussian_filter(self.rng.standard_normal(q.shape), 1.5 * nlat / 256, mode="wrap") * (nlat / 256)
        self.qr = q  # relative PV (q - f)
        self.vort = [dict(lat=np.radians(v[0]), lon=np.radians(v[1]), r=v[2],
                          s=v[3] * (1 if v[0] < 0 else -1), col=tracers.pack(tv))
                     for v, tv in zip(VORTICES, tracers.vortex_tracers(self.pal))]
        for v in self.vort:
            self.qr += v["s"] * self.gauss(v)
        # dye: band tracers with mottling (ammonia and chromophore), and the vortices' tracers
        dye = np.repeat(self.band[:, None, :], g.nlon, 1)
        mott = ndimage.gaussian_filter(self.rng.standard_normal((g.nlat, g.nlon)), 2.0, mode="wrap")
        dye[..., :2] *= (1 + 0.06 * mott / mott.std())[..., None]
        for v in self.vort:
            w = self.gauss(v)[..., None]
            dye = dye * (1 - w) + v["col"] * w
        self.dye = np.clip(dye, 0, 1)
        self.solve()

    # --- profiles --------------------------------------------------------------------
    @staticmethod
    def jet_profile(phi):
        lat = np.degrees(phi)
        u = np.zeros_like(lat)
        for c, amp, w in JETS:
            u += amp * np.exp(-0.5 * ((lat - c) / w) ** 2)
        return u / OMEGA_A_MPS * np.cos(phi) ** 0.5

    @staticmethod
    def band_colour(phi):
        """The old colour table, interpolated (fit_palette.py's target)."""
        lat = np.degrees(phi)
        ks = np.array([b[0] for b in BANDS], float)
        cs = np.array([b[1] for b in BANDS], float)
        return np.stack([np.interp(lat, ks, cs[:, k]) for k in range(3)], -1)

    @staticmethod
    def band_tracers(phi, pal):
        """The bands' tracers (stored units, plume 0) at latitudes phi; the old colours inverted through
        the palette if palette.json has no table yet."""
        if pal.get("bands"):
            return tracers.pack(tracers.band_tracers(phi, pal))
        t, _ = tracers.invert(Model.band_colour(phi), np.sin(phi), pal)
        return tracers.pack(np.concatenate([t, np.zeros((len(phi), 1))], 1))

    def zeta_of_u(self, u):
        """zeta of a zonal flow u(lat): -1/cos d(u cos)/dphi."""
        g = self.g
        uc = u * g.cos
        face = np.zeros(g.nlat + 1)
        face[1:-1] = 0.5 * (uc[1:] + uc[:-1])
        return -(face[1:] - face[:-1]) / g.dphi / g.cos

    def psi_of_u(self, u):
        """psi of a zonal flow: u = -dpsi/dphi, area mean 0."""
        g = self.g
        psi = -np.cumsum(u) * g.dphi
        return psi - (psi * g.cos).sum() / g.cos.sum()

    def gauss(self, v):
        g = self.g
        c = np.array([np.cos(v["lat"]) * np.cos(v["lon"]), np.cos(v["lat"]) * np.sin(v["lon"]),
                      np.sin(v["lat"])])
        d = np.arccos(np.clip(g.xyz @ c, -1, 1))
        return np.exp(-((d / v["r"]) ** 2))

    # --- the PV inversion ------------------------------------------------------------
    def _build_poisson(self):
        g = self.g
        m = np.fft.rfftfreq(g.nlon, 1.0 / g.nlon)  # integer wavenumbers
        cf, c = g.cos_face, g.cos
        lo = cf[:-1] / (c * g.dphi**2)
        up = cf[1:] / (c * g.dphi**2)
        diag = -(lo + up)[None, :] - (m[:, None] ** 2) / c[None, :] ** 2 - self.inv_ld2[None, :]
        self.tri = (lo, up, diag)  # (nlat,), (nlat,), (nm, nlat)

    def invert(self, qr):
        """(lap - 1/Ld^2) psi = qr, by FFT in longitude and Thomas in latitude."""
        lo, up, diag = self.tri
        rhs = np.fft.rfft(qr, axis=1).T  # (nm, nlat)
        n = rhs.shape[1]
        cp = np.zeros_like(diag)
        dp = np.zeros_like(rhs)
        cp[:, 0] = up[0] / diag[:, 0]
        dp[:, 0] = rhs[:, 0] / diag[:, 0]
        for j in range(1, n):
            den = diag[:, j] - lo[j] * cp[:, j - 1]
            cp[:, j] = up[j] / den
            dp[:, j] = (rhs[:, j] - lo[j] * dp[:, j - 1]) / den
        x = np.zeros_like(rhs)
        x[:, -1] = dp[:, -1]
        for j in range(n - 2, -1, -1):
            x[:, j] = dp[:, j] - cp[:, j] * x[:, j + 1]
        return np.fft.irfft(x.T, n=self.g.nlon, axis=1)

    def solve(self):
        g = self.g
        psi = self.invert(self.qr)
        self.psi = psi
        dpsi_dphi = np.gradient(psi, g.dphi, axis=0)
        dpsi_dlam = (np.roll(psi, -1, 1) - np.roll(psi, 1, 1)) / (2 * g.dlam)
        self.u = -dpsi_dphi
        self.v = dpsi_dlam / g.cos[:, None]
        self.vel = self.u[..., None] * g.east + self.v[..., None] * g.north

    # --- hyperviscosity as spectral filters --------------------------------------------
    def _build_filters(self, steps):
        g = self.g
        kmax = g.nlat
        m = np.fft.rfftfreq(g.nlon, 1.0 / g.nlon)
        keff = np.minimum(m[None, :] / g.cos[:, None] / kmax, 4.0)
        self.f_lon = np.exp(-(keff**8) / steps)
        k = np.fft.rfftfreq(2 * g.nlat, 1.0 / (2 * g.nlat)) / kmax
        self.f_lat = np.exp(-(k**8) / steps)
        kc = self.k_relax / kmax
        self.l_lon = np.exp(-((m[None, :] / g.cos[:, None] / kmax / kc) ** 2))
        self.l_lat = np.exp(-((k / kc) ** 2))

    def lowpass(self, a):
        g = self.g
        a = np.fft.irfft(np.fft.rfft(a, axis=1) * self.l_lon, n=g.nlon, axis=1)
        h = g.nlon // 2
        circ = np.concatenate([a[:, :h], a[::-1, h:]], 0)
        circ = np.fft.irfft(np.fft.rfft(circ, axis=0) * self.l_lat[:, None], n=2 * g.nlat, axis=0)
        out = np.empty_like(a)
        out[:, :h] = circ[: g.nlat]
        out[:, h:] = circ[g.nlat :][::-1]
        return out

    def smooth(self, a):
        g = self.g
        a = np.fft.irfft(np.fft.rfft(a, axis=1) * self.f_lon, n=g.nlon, axis=1)
        h = g.nlon // 2
        circ = np.concatenate([a[:, :h], a[::-1, h:]], 0)  # meridian great circles
        circ = np.fft.irfft(np.fft.rfft(circ, axis=0) * self.f_lat[:, None], n=2 * g.nlat, axis=0)
        out = np.empty_like(a)
        out[:, :h] = circ[: g.nlat]
        out[:, h:] = circ[g.nlat :][::-1]
        return out

    # --- one step -------------------------------------------------------------------------
    def step(self):
        g, dt = self.g, self.dt
        # departure points (midpoint rule on the sphere)
        p = g.xyz
        mid = p - 0.5 * dt * self.vel
        mid /= np.linalg.norm(mid, axis=-1, keepdims=True)
        cm = coords(g, mid)
        vm = np.stack([sample(g, self.vel[..., k], cm, order=1) for k in range(3)], -1)
        dep = p - dt * vm
        dep /= np.linalg.norm(dep, axis=-1, keepdims=True)
        cd = coords(g, dep)
        f_dep = 2.0 * dep[..., 2]
        qr = sample(g, self.qr, cd) + f_dep - self.f[:, None]
        dye = np.stack([sample(g, self.dye[..., k], cd) for k in range(4)], -1)
        # jets: relax the zonal mean u
        du = (self.U - self.u.mean(1)) * (dt / self.tau_jet)
        qr += (self.zeta_of_u(du) - self.inv_ld2 * self.psi_of_u(du))[:, None]
        # vortices: follow each one; the target PV holds the jets and their stamps
        target = np.repeat(self.q_jets[:, None], g.nlon, 1)
        for v in self.vort:
            self.track(v, qr)
            w = self.gauss(v)
            target = target * (1 - w) + (self.q_jets[:, None] + v["s"]) * w
            dye += (v["col"] - dye) * (w**2 * dt / self.tau_vortex)[..., None]
        qr += self.lowpass(target - qr) * (dt / self.tau_q)
        # convective plumes: white puffs with a little cyclonic spin
        for lo, hi, rate in PLUME_BELTS:
            n = self.rng.poisson(rate * dt * self.plume_scale)
            for _ in range(n):
                lat = np.radians(self.rng.uniform(lo, hi))
                pv = dict(lat=lat, lon=self.rng.uniform(0, 2 * np.pi), r=self.rng.uniform(0.008, 0.02))
                w = self.gauss(pv)
                dye += (tracers.pack(tracers.PLUME) - dye) * (0.8 * w)[..., None]
                qr += self.rng.choice([-1.0, 1.0]) * 0.15 * w
        # eddy drag: the eddies lose their energy over tau_drag
        qr -= (qr - qr.mean(1, keepdims=True)) * (dt / self.tau_drag)
        # large-scale drag: planet-sized eddies (m = 1..ls_m) die over tau_ls
        Q = np.fft.rfft(qr, axis=1)
        Q[:, 1 : self.ls_m + 1] *= 1 - dt / self.tau_ls
        qr = np.fft.irfft(Q, n=g.nlon, axis=1)
        # dye: slowly back to its bands; the plumes' freshness fades
        dye += (self.band[:, None, :] - dye) * (dt / self.tau_dye)
        dye[..., 3] *= 1.0 - dt / self.tau_plume
        self.qr = self.smooth(qr)
        self.dye = np.clip(dye, 0, 1)
        self.solve()
        self.t += dt

    def track(self, v, qr):
        """Move the vortex to its PV extremum near where it was."""
        g = self.g
        j = int((v["lat"] + np.pi / 2) / g.dphi)
        i = int(v["lon"] / g.dlam)
        rad = max(2, int(0.6 * v["r"] / g.dphi))
        js = np.clip(np.arange(j - rad, j + rad + 1), 0, g.nlat - 1)
        is_ = np.arange(i - 2 * rad, i + 2 * rad + 1) % g.nlon
        win = (qr - self.q_jets[:, None])[np.ix_(js, is_)] * np.sign(v["s"])
        win = ndimage.gaussian_filter(win, 1.0)
        a, b = np.unravel_index(np.argmax(win), win.shape)
        v["lon"] = g.lam[is_[b]]


# --- views -----------------------------------------------------------------------------
def to_srgb8(c):
    return (np.clip(c, 0, 1) ** (1 / 1.0) * 255 + 0.5).astype(np.uint8)


def dye_colour(model: "Model", dye: np.ndarray, sin_lat) -> np.ndarray:
    """Stored tracers -> display colour (the palette)."""
    t = np.array(dye[..., :3], float)
    t[..., 1] *= tracers.CHROMO_MAX
    return tracers.colour(t, sin_lat, model.pal)


def disc(model: Model, size: int, lon0: float, sun=(-0.5, 0.25, 0.83)):
    """Orthographic view from the equator at lon0, lit by a sun (view frame)."""
    g = model.g
    y, x = np.mgrid[1:-1:size * 1j, -1:1:size * 1j]
    r2 = x**2 + y**2
    inside = r2 < 1
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    # view frame -> planet: x east, y north, z toward the viewer at lon0
    c0, s0 = np.cos(lon0), np.sin(lon0)
    P = np.stack([z * c0 - x * s0, z * s0 + x * c0, y], -1)
    c = coords(g, P)
    col = dye_colour(model, np.stack([sample(g, model.dye[..., k], c) for k in range(3)], -1), P[..., 2])
    s = np.array(sun) / np.linalg.norm(sun)
    mu_s = np.clip(x * s[0] + y * s[1] + z * s[2], 0, 1)
    light = mu_s**0.8 * (0.35 + 0.65 * z**0.35)
    img = col * light[..., None]
    img[~inside] = 0
    return to_srgb8(img)


def close_view(model: Model, w: int, h: int, lat0: float, lon0: float, alt: float, pitch: float,
               fov: float = 60.0):
    """A perspective camera alt above (lat0, lon0) looking east, pitched down."""
    g = model.g
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    up = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
    east = np.array([-np.sin(lon0), np.cos(lon0), 0.0])
    north = np.cross(up, east)
    pt = np.radians(pitch)
    fwd = np.cos(pt) * east - np.sin(pt) * up
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cup = np.cross(right, fwd)
    tf = np.tan(np.radians(fov) / 2)
    yy, xx = np.mgrid[1:-1:h * 1j, -1:1:w * 1j]
    d = fwd + xx[..., None] * tf * right + yy[..., None] * tf * (h / w) * cup
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = up * (1 + alt)
    b = d @ o
    disc_ = b**2 - (o @ o - 1)
    hit = (disc_ > 0) & (-b - np.sqrt(np.maximum(disc_, 0)) > 0)
    t = -b - np.sqrt(np.maximum(disc_, 0))
    P = o + t[..., None] * d
    P /= np.linalg.norm(P, axis=-1, keepdims=True)
    c = coords(g, P)
    col = dye_colour(model, np.stack([sample(g, model.dye[..., k], c) for k in range(3)], -1), P[..., 2])
    sun = up * 0.6 + east * 0.3 + north * 0.4
    sun /= np.linalg.norm(sun)
    light = np.clip(P @ sun, 0, 1) ** 0.8
    img = col * light[..., None]
    img[~hit] = 0
    return to_srgb8(img), north


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlat", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--dt", type=float, default=1.2)
    ap.add_argument("--ld0", type=float, default=0.03)
    ap.add_argument("--tau-jet", type=float, default=400.0)
    ap.add_argument("--tau-dye", type=float, default=4000.0)
    ap.add_argument("--tau-vortex", type=float, default=60.0)
    ap.add_argument("--hyper", type=float, default=4.0)
    ap.add_argument("--plumes", type=float, default=1.0)
    ap.add_argument("--tau-drag", type=float, default=2000.0)
    ap.add_argument("--tau-ls", type=float, default=50.0)
    ap.add_argument("--ls-m", type=int, default=6)
    ap.add_argument("--tau-q", type=float, default=150.0)
    ap.add_argument("--k-relax", type=float, default=12.0)
    ap.add_argument("--snap-every", type=int, default=250)
    ap.add_argument("--frames", type=int, default=0, help="disc frames at the end, 1 per 4 steps")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = Model(a.nlat, a.ld0, a.seed, a.tau_jet, a.tau_dye, a.tau_vortex, a.hyper, a.dt, a.plumes, a.tau_drag, a.tau_ls, a.ls_m, a.tau_q, a.k_relax)
    t0 = time.perf_counter()
    times = []
    frame_from = a.steps - 4 * a.frames
    for n in range(1, a.steps + 1):
        s = time.perf_counter()
        m.step()
        times.append(time.perf_counter() - s)
        if n % a.snap_every == 0 or n == a.steps:
            write_png(a.out / f"eq_{n:05d}.png", to_srgb8(dye_colour(m, m.dye, m.g.sin[:, None])[::-1]))
            umax = np.abs(m.u).max() * OMEGA_A_MPS
            print(f"step {n} t={m.t:.0f} ({m.t / (2 * np.pi):.1f} days) "
                  f"{np.mean(times[-50:]) * 1e3:.0f} ms/step |u|max={umax:.0f} m/s", flush=True)
            if not np.isfinite(m.qr).all():
                print("blew up")
                return
        if a.frames and n > frame_from and (n - frame_from) % 4 == 0:
            k = (n - frame_from) // 4
            write_png(a.out / f"frame_{k:03d}.png", disc(m, 512, m.vort[0]["lon"] + np.radians(25)))
    np.savez_compressed(a.out / "state.npz", dye=m.dye.astype(np.float32),
                        u=m.u.astype(np.float32), v=m.v.astype(np.float32), qr=m.qr)
    grs = m.vort[0]
    write_png(a.out / "disc.png", disc(m, 1400, grs["lon"] + np.radians(25)))
    write_png(a.out / "disc_back.png", disc(m, 1400, grs["lon"] + np.radians(205)))
    img, _ = close_view(m, 1600, 700, -30, np.degrees(grs["lon"]) - 30, 0.03, 20)
    write_png(a.out / "close.png", img)
    json.dump(dict(vars(a), out=str(a.out), seconds=time.perf_counter() - t0,
                   ms_per_step=1e3 * float(np.median(times))), open(a.out / "run.json", "w"), indent=1)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
