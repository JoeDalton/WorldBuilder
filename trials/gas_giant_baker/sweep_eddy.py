"""Rows: tau_drag; columns: stir. Each cell: disc over a belt-edge crop, after the default staged bake."""
import json, math, sys, time
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import gpu_sim
from world_builder.terrain.pngio import write_png
base = dict(ld0=0.03, tau_dye=4000., tau_vortex=60., tau_drag=1000., tau_jet=100., tau_q=30., k_relax=24., cs=0.15,
            hyper=4., plumes=10., plume_r=(0.008, 0.02), plume_spin=0.15, seed=3, stir=0.0, stir_k=(30., 60.), stir_tau=2.)
drags, stirs, out = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
stages = [(256, 1024, 1.2, 1200), (512, 2048, 0.6, 400), (1024, 4096, 0.3, 400)]
g = gpu_sim.Gpu(); rows = []
def eke(m):
    v = g.read(m.vel, "RGB", np.float32).astype(np.float64); nl = v.shape[0]
    lon = (np.arange(2*nl)+0.5)*np.pi/nl; lat = -np.pi/2 + (np.arange(nl)+0.5)*np.pi/nl
    u = (v * np.stack([-np.sin(lon), np.cos(lon), 0*lon], -1)[None]).sum(-1)
    vv = v[..., 2] / np.maximum(np.cos(lat), 1e-3)[:, None]
    e = (((u - u.mean(1, keepdims=True))**2 + vv**2) * np.cos(lat)[:, None]).sum() / (np.cos(lat).sum() * 2*nl)
    return math.sqrt(e) * gpu_sim.sim.OMEGA_A_MPS
for d in drags:
    cells = []
    for s in stirs:
        t0 = time.perf_counter()
        a = SimpleNamespace(**{**base, "tau_drag": d, "stir": s})
        m = None
        for nlat, dlat, dt, steps in stages:
            m2 = gpu_sim.GpuModel(a, g, nlat, dlat, dt, m)
            if m: m.release()
            m = m2
            for n in range(steps):
                m.step()
                if n % 25 == 0: m.sync()
        cen = g.read(m.centres, dtype=np.float32)[0, 0]
        glon = math.degrees(math.atan2(cen[1], cen[0]))
        print(f"tau_drag={d} stir={s} eke={eke(m):.1f} m/s ({time.perf_counter()-t0:.0f} s)", flush=True)
        disc = m.render(0, 520, 520, lon0=math.radians(glon) + math.radians(25))[..., :3]
        crop = m.close(520, 520, 14, glon + 40, 0.3, 88, 40)[..., :3]
        cells.append(np.concatenate([disc, crop], 0))
        m.release()
    rows.append(np.concatenate(cells, 1))
write_png(out, np.concatenate(rows, 0))
