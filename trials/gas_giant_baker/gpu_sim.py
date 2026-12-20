"""Throwaway spike, GPU version of sim.py: GLSL compute passes through Panda3D.

Flow (PV, psi, velocity) on an NLON x NLAT lat-lon grid; dye on a finer DLON x DLAT grid: four tracers
(tracers.py: ammonia, chromophore / 3, clearing, plume), exported raw as RGBA cube faces; the previews
(disc, zooms) colour them through the palette (gpu/palette.glsl, constants from palette.json).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from panda3d.core import (
    LVecBase2i,
    LVecBase3f,
    LVecBase4f,
    NodePath,
    PTA_float,
    PTA_int,
    PTA_LVecBase4f,
    SamplerState,
    Shader,
    ShaderAttrib,
    Texture,
    load_prc_file_data,
)

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import sim  # noqa: E402
import tracers  # noqa: E402
from world_builder.terrain.pngio import write_png  # noqa: E402

load_prc_file_data("", "window-type offscreen\naudio-library-name null\nwin-size 64 64\nsync-video false\ngl-check-errors true\ngl-enable-memory-barriers true")
from direct.showbase.ShowBase import ShowBase  # noqa: E402

GPU = HERE / "gpu"
MAX_VORT, MAX_PLUMES, N_STIR = 16, 64, 48
CW, CH = 256, 128
CLEAR_AFTER_READ = False
SAMPLERS = {"uVel", "uVelPrev", "uBand", "uQJets", "uCoarseTex"}


def pta4(rows, n):
    a = PTA_LVecBase4f.empty_array(n)
    for i, r in enumerate(rows):
        a[i] = LVecBase4f(*[float(x) for x in r])
    return a


def ptaf(vals, n):
    a = PTA_float.empty_array(n)
    for i, v in enumerate(vals):
        a[i] = float(v)
    return a


class Stir:
    """Band-limited random stirring of the PV: N plane waves restricted to the sphere, total wavenumber
    in [k_lo, k_hi], each fading in and out over its own life (~tau). Rate amplitude `amp` (rms, per unit time).
    A continuous function of position and time: the same forcing at any resolution and time step."""

    def __init__(self, rng, amp, k_lo, k_hi, tau):
        self.rng, self.amp, self.k, self.tau = rng, amp, (k_lo, k_hi), tau
        self.waves = [self._new(age=rng.uniform(0, 1)) for _ in range(N_STIR)]

    def _new(self, age=0.0):
        d = self.rng.standard_normal(3)
        d *= self.rng.uniform(*self.k) / np.linalg.norm(d)
        life = self.tau * self.rng.uniform(0.5, 1.5)
        return dict(k=d, phase=self.rng.uniform(0, 2 * math.pi), life=life, age=age * life,
                    sign=self.rng.choice([-1.0, 1.0]))

    def uniforms(self, dt):
        rows, amps = [], []
        norm = self.amp * math.sqrt(4.0 / N_STIR)  # cos^2 and the sin envelope each average 1/2
        for i, w in enumerate(self.waves):
            w["age"] += dt
            if w["age"] >= w["life"]:
                w = self.waves[i] = self._new()
            rows.append((*w["k"], w["phase"]))
            amps.append(norm * w["sign"] * math.sin(math.pi * w["age"] / w["life"]))
        return pta4(rows, N_STIR), ptaf(amps, N_STIR)


def ptai(v):
    a = PTA_int.empty_array(1)
    a[0] = int(v)
    return a


def _gl_memory_barrier():
    """glMemoryBarrier from libGL (Panda's own barrier tracking misses some pass-to-pass hazards)."""
    import ctypes
    gl = ctypes.CDLL("libGL.so.1")
    gl.glXGetProcAddressARB.restype = ctypes.c_void_p
    gl.glXGetProcAddressARB.argtypes = [ctypes.c_char_p]
    fn = ctypes.CFUNCTYPE(None, ctypes.c_uint)(gl.glXGetProcAddressARB(b"glMemoryBarrier"))
    return lambda: fn(0xFFFFFFFF)


class _Pacer:
    """Caps how far the CPU runs ahead of the GPU: a fence after each step, and a wait on the fence from
    `lag` steps back. With seconds of compute queued the driver silently drops or corrupts the work
    (no GL error, no Xid); a host readback every few steps also avoided it, but drained the GPU."""

    def __init__(self, lag=8):
        import ctypes
        gl = ctypes.CDLL("libGL.so.1")
        gl.glXGetProcAddressARB.restype = ctypes.c_void_p
        gl.glXGetProcAddressARB.argtypes = [ctypes.c_char_p]
        p = lambda n, t: t(gl.glXGetProcAddressARB(n))  # noqa: E731
        self.fence = p(b"glFenceSync", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint))
        self.wait = p(b"glClientWaitSync", ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint,
                                                            ctypes.c_uint64))
        self.delete = p(b"glDeleteSync", ctypes.CFUNCTYPE(None, ctypes.c_void_p))
        self.lag, self.pending = lag, []

    def step(self):
        """Call once per step: at most `lag` steps queued (8 x 35 ms at the 16384 dye)."""
        self.pending.append(self.fence(0x9117, 0))  # GL_SYNC_GPU_COMMANDS_COMPLETE
        while len(self.pending) > self.lag:
            f = self.pending.pop(0)
            r = self.wait(f, 1, 60_000_000_000)  # GL_SYNC_FLUSH_COMMANDS_BIT, 60 s
            assert r in (0x911A, 0x911C), hex(r)  # ALREADY_SIGNALED, CONDITION_SATISFIED
            self.delete(f)


BARRIER_EVERY_DISPATCH = True
NO_PACE = os.environ.get("NO_PACE") == "1"
SKIP_DYE = os.environ.get('SKIP_DYE') == '1'


class Gpu:
    def __init__(self):
        self.base = ShowBase()
        self.gsg = self.base.win.get_gsg()
        self.barrier = _gl_memory_barrier()
        self.pacer = _Pacer()

    def set_sizes(self, nlat: int, dlat: int):
        self.nlat, self.nlon, self.dlat, self.dlon = nlat, 2 * nlat, dlat, 2 * dlat
        self.defines = (f"#define NLON {self.nlon}\n#define NLAT {nlat}\n#define DLON {self.dlon}\n"
                        f"#define DLAT {dlat}\n#define CW {CW}\n#define CH {CH}\n"
                        f"#define LOGN {int(math.log2(self.nlon))}\n")
        self.nodes: dict[str, NodePath] = {}

    def shader(self, name: str, extra: str = "", key: str | None = None) -> NodePath:
        key = key or name
        if key not in self.nodes:
            body = (GPU / f"{name}.comp").read_text()
            parts = ["#version 430\n", self.defines, extra, (GPU / "common.glsl").read_text()]
            if name in ("advect_q", "advect_dye", "centres"):
                parts.append((GPU / "advect.glsl").read_text())
            if name in ("render", "export"):
                parts.append((GPU / "dye_sample.glsl").read_text())
            if name == "render":
                parts.append(tracers.glsl(tracers.load()))
            sh = Shader.make_compute(Shader.SL_GLSL, "".join(parts) + body)
            np_ = NodePath(key)
            np_.set_shader(sh)
            self.nodes[key] = np_
        return self.nodes[key]

    def run(self, np_: NodePath, groups, **inputs):
        for k, v in inputs.items():
            if isinstance(v, int) and not isinstance(v, bool):
                v = ptai(v)
            if isinstance(v, Texture) and k not in SAMPLERS:
                np_.set_shader_input(k, v, True, True)  # an image: Panda then orders the passes
            else:
                np_.set_shader_input(k, v)
        self.base.graphicsEngine.dispatch_compute(groups, np_.get_attrib(ShaderAttrib), self.gsg)
        if BARRIER_EVERY_DISPATCH:
            self.barrier()

    @staticmethod
    def tex(name, w, h, fmt, ctype=Texture.T_float, linear=False, wrap_u=False, clear=True):
        t = Texture(name)
        t.setup_2d_texture(w, h, ctype, fmt)
        if clear:
            t.set_clear_color(LVecBase4f(0, 0, 0, 0))
        f = SamplerState.FT_linear if linear else SamplerState.FT_nearest
        t.set_minfilter(f)
        t.set_magfilter(f)
        t.set_wrap_u(SamplerState.WM_repeat if wrap_u else SamplerState.WM_clamp)
        t.set_wrap_v(SamplerState.WM_clamp)
        return t

    def read(self, t: Texture, comps="RGBA", dtype=np.uint8):
        self.base.graphicsEngine.extract_texture_data(t, self.gsg)
        a = np.frombuffer(t.get_ram_image_as(comps), dtype).copy()
        if CLEAR_AFTER_READ:
            t.clear_ram_image()
        return a.reshape(t.get_y_size(), t.get_x_size(), len(comps))


class GpuModel:
    def __init__(self, a, gpu, nlat, dlat, dt, prev=None):
        self.a = a
        self.dt = dt
        g = self.gpu = gpu
        g.set_sizes(nlat, dlat)
        nlon = g.nlon
        self.nlat = nlat
        # CPU-side setup from the spike's model (jets, initial PV, vortices)
        cpu = sim.Model(nlat, a.ld0, a.seed, 1e12, a.tau_dye, a.tau_vortex, a.hyper, dt, 0.0,
                        a.tau_drag, 1e12, 0, a.tau_q, a.k_relax)
        self.rng = prev.rng if prev else np.random.default_rng(a.seed + 1)
        self.stir = prev.stir if prev else Stir(np.random.default_rng(a.seed + 7), getattr(a, "stir", 0.0),
                                                 *getattr(a, "stir_k", (30.0, 60.0)), getattr(a, "stir_tau", 2.0))
        qr0 = cpu.qr if prev is None else self.upsample_q(prev, nlat)
        self.vort = cpu.vort
        T = Texture
        self.qa = g.tex("qa", nlon, nlat, T.F_r32)
        self.qa.set_ram_image(qr0.astype(np.float32).tobytes())
        self.qb = g.tex("qb", nlon, nlat, T.F_r32)
        self.psi = g.tex("psi", nlon, nlat, T.F_r32)
        self.nu = g.tex("nu", nlon, nlat, T.F_r32)
        nm = nlon // 2 + 1
        self.spec = g.tex("spec", nm, nlat, T.F_rg32)
        self.psispec = g.tex("psispec", nm, nlat, T.F_rg32)
        self.cp = g.tex("cp", nm, nlat, T.F_r32)
        self.dp = g.tex("dp", nm, nlat, T.F_rg32)
        self.vel = g.tex("vel", nlon, nlat, T.F_rgba32, linear=True, wrap_u=True)
        self.vel_prev = g.tex("vel_prev", nlon, nlat, T.F_rgba32, linear=True, wrap_u=True)
        self.c1 = g.tex("c1", CW, CH, T.F_r32, linear=True, wrap_u=True)
        self.c2 = g.tex("c2", CW, CH, T.F_r32)
        self.dye_a = g.tex("dye_a", g.dlon, g.dlat, T.F_rgba16, T.T_half_float, clear=False)
        self.dye_b = g.tex("dye_b", g.dlon, g.dlat, T.F_rgba16, T.T_half_float, clear=False)
        self.qjets = g.tex("qjets", nlat, 1, T.F_r32)
        self.qjets.set_ram_image(cpu.q_jets.astype(np.float32).tobytes())
        lat = np.linspace(-np.pi / 2, np.pi / 2, 1024)
        band = sim.Model.band_tracers(lat, cpu.pal).astype(np.float32)  # stored tracers, plume 0
        self.band = g.tex("band", 1024, 1, T.F_rgba32, linear=True)
        self.band.set_ram_image_as(band.tobytes(), "RGBA")
        cen = np.zeros((MAX_VORT, 4), np.float32)
        for k, v in enumerate(self.vort):
            cen[k, :3] = sim.np.array([math.cos(v["lat"]) * math.cos(v["lon"]),
                                       math.cos(v["lat"]) * math.sin(v["lon"]), math.sin(v["lat"])])
        if prev is not None:
            cen = prev.gpu.read(prev.centres, dtype=np.float32)[0].copy()
        self.centres = g.tex("centres", MAX_VORT, 1, T.F_rgba32)
        self.centres.set_ram_image_as(cen.tobytes(), "RGBA")
        nv = len(self.vort)
        self.u_vortex = pta4([(v["r"], v["s"], 0, 0) for v in self.vort], MAX_VORT)
        self.u_vortex_col = pta4([tuple(v["col"]) for v in self.vort], MAX_VORT)  # stored tracers
        self.u_vortex_lat = pta4([(v["lat"], 0, 0, 0) for v in self.vort], MAX_VORT)
        self.nv = nv
        self.t = prev.t if prev else 0.0
        self.groups_q = ((nlon + 15) // 16, (nlat + 15) // 16, 1)
        self.groups_d = ((g.dlon + 15) // 16, (g.dlat + 15) // 16, 1)
        self.groups_c = (CW // 16, CH // 16, 1)
        if prev is None:
            g.run(g.shader("init_dye"), self.groups_d, uDyeOut=self.dye_b, uCentres=self.centres,
                  uBand=self.band, uVortex=self.u_vortex, uVortexCol=self.u_vortex_col, uVortexCount=nv)
        else:
            up = g.shader("upsample_dye", f"#define SLON {prev.dlon}\n#define SLAT {prev.dlat}\n",
                          key=f"upsample_{prev.dlat}")
            g.run(up, self.groups_d, uSrc=prev.dye_a, uDyeOut=self.dye_b)
            prev.release()
        self.dlon, self.dlat = g.dlon, g.dlat
        self.dye_a, self.dye_b = self.dye_b, self.dye_a
        self.solve(self.qa)
        self.vel, self.vel_prev = self.vel_prev, self.vel
        self.gpu.run(self.gpu.shader("velocity"), self.groups_q, uPsi=self.psi, uVelOut=self.vel)  # prev = now

    @staticmethod
    def upsample_q(prev, nlat):
        from scipy import ndimage
        g0 = prev.gpu
        prev.gpu.base.graphicsEngine.extract_texture_data(prev.qa, g0.gsg)
        q = np.frombuffer(prev.qa.get_ram_image(), np.float32).reshape(prev.nlat, 2 * prev.nlat).copy()
        r = nlat / prev.nlat
        qp = np.concatenate([q[:, -3:], q, q[:, :3]], 1).astype(np.float64)
        jj, ii = np.meshgrid((np.arange(nlat) + 0.5) / r - 0.5, np.arange(2 * nlat) / r + 3, indexing="ij")
        return ndimage.map_coordinates(qp, [jj, ii], order=3, mode="nearest")

    def release(self):
        """Free this model's GPU textures. Panda deletes released GL objects only at the start of a frame,
        and a compute-only tool never renders one: without the empty frame, VRAM fills up stage by stage."""
        g = self.gpu
        for k, t in list(vars(self).items()):
            if isinstance(t, Texture):
                t.release_all()
        g.base.graphicsEngine.render_frame()

    def solve(self, q_in):
        """q_in -> filtered q (into qa), psi, velocity."""
        g, a = self.gpu, self.a
        g.run(g.shader("fft"), (g.nlat, 1, 1), uIn=q_in, uSpec=self.spec,
              uHyper=1.0 / a.hyper, uDrag=self.dt / a.tau_drag,
              uQJets=self.qjets, uJetRelax=self.dt / a.tau_jet)
        g.run(g.shader("thomas"), ((g.nlon // 2 + 1 + 63) // 64, 1, 1), uSpec=self.spec, uCp=self.cp,
              uDp=self.dp, uPsiSpec=self.psispec, uLd0=a.ld0, uLdFloor=0.2)
        inv = g.shader("fft", "#define INVERSE\n", key="ifft_q")
        g.run(inv, (g.nlat, 1, 1), uSpec=self.spec, uOut=self.qa)
        inv2 = g.shader("fft", "#define INVERSE\n", key="ifft_psi")
        g.run(inv2, (g.nlat, 1, 1), uSpec=self.psispec, uOut=self.psi)
        self.vel, self.vel_prev = self.vel_prev, self.vel
        g.run(g.shader("velocity"), self.groups_q, uPsi=self.psi, uVelOut=self.vel)

    def plumes(self):
        rows, spins = [], []
        for lo, hi, rate in sim.PLUME_BELTS:
            for _ in range(self.rng.poisson(rate * self.dt * self.a.plumes)):
                lat = math.radians(self.rng.uniform(lo, hi))
                lon = self.rng.uniform(0, 2 * math.pi)
                r = self.rng.uniform(*self.a.plume_r)
                r_eff = max(r, 2.0 * math.pi / self.nlat)  # at least 2 cells; same circulation
                rows.append((math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat), r_eff))
                spins.append(self.rng.choice([-1.0, 1.0]) * self.a.plume_spin * (r / r_eff) ** 2)
        rows, spins = rows[:MAX_PLUMES], spins[:MAX_PLUMES]
        return pta4(rows, MAX_PLUMES), ptaf(spins, MAX_PLUMES), len(rows)

    def dye_relax(self, dt):
        """The band relaxation, applied every k steps (k dt / tau >= 2e-3): smaller steps round away in half floats."""
        k = max(1, math.ceil(2e-3 * self.a.tau_dye / dt))
        self.n_steps = getattr(self, "n_steps", 0) + 1
        return k * dt / self.a.tau_dye if self.n_steps % k == 0 else 0.0

    def step(self):
        g, a = self.gpu, self.a
        dt = self.dt
        plume, spin, npl = self.plumes()
        stir_w, stir_a = self.stir.uniforms(dt)
        g.run(g.shader("advect_q"), self.groups_q, uQIn=self.qa, uQOut=self.qb, uVel=self.vel, uVelPrev=self.vel_prev, uDt=dt)
        if not SKIP_DYE: g.run(g.shader("advect_dye"), self.groups_d, uDyeIn=self.dye_a, uDyeOut=self.dye_b, uVel=self.vel,
              uVelPrev=self.vel_prev, uDt=dt, uCentres=self.centres, uBand=self.band, uVortex=self.u_vortex,
              uVortexCol=self.u_vortex_col, uVortexCount=self.nv, uPlume=plume, uPlumeCount=npl,
              uDyeRates=LVecBase4f(self.dye_relax(dt), dt / a.tau_vortex, dt / getattr(a, "tau_plume", 30.0), 0),
              uPlumeTracer=LVecBase4f(*tracers.pack(tracers.PLUME)))
        self.dye_a, self.dye_b = self.dye_b, self.dye_a
        g.run(g.shader("centres"), (1, 1, 1), uCentres=self.centres, uVel=self.vel, uVelPrev=self.vel_prev, uDt=dt,
              uVortexLat=self.u_vortex_lat, uVortexCount=self.nv)
        g.run(g.shader("residual"), self.groups_c, uQ=self.qb, uCoarse=self.c1, uCentres=self.centres,
              uQJets=self.qjets, uVortex=self.u_vortex, uVortexCount=self.nv)
        sigma = math.sqrt(2.0) / a.k_relax
        blur = g.shader("blur")
        g.run(blur, self.groups_c, uIn=self.c1, uOut=self.c2, uAxis=0, uSigma=sigma)
        g.run(blur, self.groups_c, uIn=self.c2, uOut=self.c1, uAxis=1, uSigma=sigma)
        g.run(g.shader("apply_force"), self.groups_q, uQIn=self.qb, uQOut=self.qa, uCoarseTex=self.c1,
              uRelax=dt / a.tau_q, uPlume=plume, uPlumeSpin=spin, uPlumeCount=npl,
              uStirWave=stir_w, uStirAmp=stir_a, uDt=dt)
        g.run(g.shader("les_nu"), self.groups_q, uPsi=self.psi, uNu=self.nu, uCs=a.cs)
        g.run(g.shader("les_apply"), self.groups_q, uQIn=self.qa, uQOut=self.qb, uPsi=self.psi, uNu=self.nu,
              uDt=dt, uLd0=a.ld0, uLdFloor=0.2)
        self.solve(self.qb)
        self.t += dt
        if not NO_PACE: g.pacer.step()

    def sync(self):
        self.gpu.read(self.centres, dtype=np.float32)

    def grs_lon(self):
        c = self.gpu.read(self.centres, dtype=np.float32)[0, 0]
        return math.atan2(c[1], c[0])

    def render(self, mode, w, h, **kw):
        g = self.gpu
        img = g.tex("img", w, h, Texture.F_rgba8, Texture.T_unsigned_byte)
        g.run(g.shader("render"), ((w + 15) // 16, (h + 15) // 16, 1), uImage=img, uDyeIn=self.dye_a,
              uMode=mode, uSize=LVecBase2i(w, h), uLon0=kw.get("lon0", 0.0),
              uCamPos=kw.get("pos", LVecBase3f(0, 0, 2)), uCamFwd=kw.get("fwd", LVecBase3f(0, 0, -1)),
              uCamRight=kw.get("right", LVecBase3f(1, 0, 0)), uCamUp=kw.get("up", LVecBase3f(0, 1, 0)),
              uSun=kw.get("sun", LVecBase3f(0, 0, 1)), uTanHalf=kw.get("tan_half", 0.5))
        return g.read(img)[::-1].copy()

    def close(self, w, h, lat0, lon0, alt, pitch, fov=60.0):
        lat0, lon0 = math.radians(lat0), math.radians(lon0)
        up = np.array([math.cos(lat0) * math.cos(lon0), math.cos(lat0) * math.sin(lon0), math.sin(lat0)])
        east = np.array([-math.sin(lon0), math.cos(lon0), 0.0])
        north = np.cross(up, east)
        pt = math.radians(pitch)
        fwd = math.cos(pt) * east - math.sin(pt) * up
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        cup = np.cross(right, fwd)
        sun = up * 0.6 + east * 0.3 + north * 0.4
        sun /= np.linalg.norm(sun)
        v3 = lambda x: LVecBase3f(*map(float, x))  # noqa: E731
        return self.render(1, w, h, pos=v3(up * (1 + alt)), fwd=v3(fwd), right=v3(right), up=v3(cup),
                           sun=v3(sun), tan_half=math.tan(math.radians(fov) / 2))

    def export(self, n, out: Path):
        g = self.gpu
        img = g.tex("face", n, n, Texture.F_rgba8, Texture.T_unsigned_byte)
        total = 0
        for f in range(6):
            g.run(g.shader("export"), ((n + 15) // 16, (n + 15) // 16, 1), uImage=img, uDyeIn=self.dye_a,
                  uFace=f, uN=n)
            p = out / f"cube{n}_{f}.png"
            write_png(p, g.read(img, "RGBA")[::-1].copy())  # the raw tracers
            total += p.stat().st_size
        return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="256:1024:1.2:1200,512:2048:0.6:400,1024:4096:0.3:400",
                    help="nlat:dlat:dt:steps per stage, coarse to fine; each starts from the last")
    ap.add_argument("--ld0", type=float, default=0.03)
    ap.add_argument("--tau-dye", type=float, default=4000.0)
    ap.add_argument("--tau-vortex", type=float, default=60.0)
    ap.add_argument("--tau-plume", type=float, default=30.0, help="the plumes' freshness fades over this")
    ap.add_argument("--tau-drag", type=float, default=1000.0)
    ap.add_argument("--tau-jet", type=float, default=100)
    ap.add_argument("--tau-q", type=float, default=30.0)
    ap.add_argument("--k-relax", type=float, default=24)
    ap.add_argument("--hyper", type=float, default=4.0, help="unused since the LES")
    ap.add_argument("--cs", type=float, default=0.15, help="Smagorinsky constant")
    ap.add_argument("--plumes", type=float, default=10.0)
    ap.add_argument("--plume-r", type=float, nargs=2, default=(0.008, 0.02))
    ap.add_argument("--plume-spin", type=float, default=0.15)
    ap.add_argument("--stir", type=float, default=1.0e-3, help="rms PV forcing rate of the random stirring")
    ap.add_argument("--stir-k", type=float, nargs=2, default=(30.0, 60.0))
    ap.add_argument("--stir-tau", type=float, default=2.0)
    ap.add_argument("--snap-every", type=int, default=400)
    ap.add_argument("--frames", type=int, default=0, help="disc frames at the end, 1 per 8 steps")
    ap.add_argument("--export", type=int, nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stages = [tuple(x.split(":")) for x in a.stages.split(",")]
    gpu = Gpu()
    t0 = time.perf_counter()
    m = None
    timings = []
    for si, (nlat, dlat, dt, steps) in enumerate(stages):
        nlat, dlat, dt, steps = int(nlat), int(dlat), float(dt), int(steps)
        ts = time.perf_counter()
        m = GpuModel(a, gpu, nlat, dlat, dt, m)
        m.sync()
        print(f"stage {si}: flow {2 * nlat}x{nlat}, dye {2 * dlat}x{dlat}, dt {dt}, "
              f"setup {time.perf_counter() - ts:.1f} s", flush=True)
        last = si == len(stages) - 1
        frame_from = steps - 8 * a.frames if last else steps + 1
        t1 = time.perf_counter()
        for n in range(1, steps + 1):
            m.step()  # paced inside: no host sync needed
            if n % a.snap_every == 0 or n == steps:
                m.sync()
                el = time.perf_counter() - t1
                write_png(a.out / f"eq_s{si}_{n:05d}.png", m.render(2, 2048, 1024))
                vel = m.gpu.read(m.vel, "RGB", np.float32)
                umax = float(np.sqrt((vel.astype(np.float64) ** 2).sum(-1)).max()) * sim.OMEGA_A_MPS
                print(f"  step {n} t={m.t:.0f} ({m.t / (2 * np.pi):.1f} days) {el / n * 1e3:.1f} ms/step "
                      f"|u|max={umax:.0f} m/s", flush=True)
                if not np.isfinite(umax) or umax > 2000:
                    print("blew up")
                    return
            if n > frame_from and (n - frame_from) % 8 == 0:
                k = (n - frame_from) // 8
                write_png(a.out / f"frame_{k:03d}.png", m.render(0, 720, 720, lon0=m.grs_lon() + 0.45))
        m.sync()
        timings.append(dict(nlat=nlat, dlat=dlat, dt=dt, steps=steps, seconds=time.perf_counter() - ts))
        write_png(a.out / f"disc_s{si}.png", m.render(0, 1600, 1600, lon0=m.grs_lon() + math.radians(25)))
    lon = m.grs_lon()
    write_png(a.out / "disc.png", m.render(0, 1600, 1600, lon0=lon + math.radians(25)))
    write_png(a.out / "disc_back.png", m.render(0, 1600, 1600, lon0=lon + math.radians(205)))
    write_png(a.out / "close.png", m.close(1600, 700, -30, math.degrees(lon) - 30, 0.03, 20))
    cen = m.gpu.read(m.centres, dtype=np.float32)[0, 0]
    glat, glon = math.degrees(math.asin(cen[2])), math.degrees(math.atan2(cen[1], cen[0]))
    write_png(a.out / "zoom_grs.png", m.close(1600, 1000, glat, glon - 6, 0.12, 80, 40))
    write_png(a.out / "zoom_belt.png", m.close(1600, 1000, 12, glon + 40, 0.06, 80, 40))
    write_png(a.out / "oblique_belt.png", m.close(1600, 700, 8, glon + 20, 0.02, 15, 60))
    sizes = {n: m.export(n, a.out) / 2**20 for n in a.export}
    # for the demo: the final flow's velocity (3D, planet frame, units of Omega a), lat-lon rows from the south
    vel = m.gpu.read(m.vel, "RGB", np.float32)
    np.save(a.out / "velocity.npy", vel.astype(np.float16))
    cen = m.gpu.read(m.centres, dtype=np.float32)[0, 0]
    pal = tracers.load()
    json.dump(dict(cube_sizes=a.export, dye=tracers.DESCRIPTION,
                   palette={k: pal[k] for k in ("white", "tan", "k", "deep", "haze")},
                   omega_a_mps=sim.OMEGA_A_MPS, velocity_shape=list(vel.shape),
                   velocity_grid="column i: lon = i 2pi/w; row j: lat = -pi/2 + (j + 1/2) pi/h",
                   cube_faces="face f, texel (x, y): a = (y+.5)/n*2-1, b = (x+.5)/n*2-1; "
                              "d = (1,b,-a) (-1,b,a) (a,1,-b) (a,-1,b) (a,b,1) (-a,b,-1); PNG row = n-1-y",
                   red_spot_lat_deg=math.degrees(math.asin(float(cen[2]))),
                   red_spot_lon_deg=math.degrees(math.atan2(float(cen[1]), float(cen[0]))),
                   vortices_lat_lon_deg=[[math.degrees(math.asin(float(c[2]))),
                                          math.degrees(math.atan2(float(c[1]), float(c[0])))]
                                         for c in m.gpu.read(m.centres, dtype=np.float32)[0, :m.nv]]),
              open(a.out / "bake.json", "w"), indent=1)
    for n, s in sizes.items():
        print(f"cube 6x{n}^2 PNG: {s:.1f} MiB")
    json.dump(dict({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                   stages=timings, export_mib=sizes), open(a.out / "run.json", "w"), indent=1)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
