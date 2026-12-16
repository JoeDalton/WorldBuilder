"""One resolution, several override sets (each may set dt): umax and a tile each."""
import json, sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import gpu_sim
from world_builder.terrain.pngio import write_png
base = dict(ld0=0.03, tau_dye=4000., tau_vortex=60., tau_drag=1000., tau_jet=100., tau_q=30., k_relax=12., cs=0.15,
            hyper=4., plumes=10., plume_r=(0.008, 0.02), plume_spin=0.15, seed=3)
nlat, t_end, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
sets = json.loads(sys.argv[4])
g = gpu_sim.Gpu(); tiles = []
for s in sets:
    s = dict(s); dt = s.pop("dt", 1.2 * 256 / nlat)
    a = SimpleNamespace(**{**base, **s})
    m = gpu_sim.GpuModel(a, g, nlat, 2 * nlat, dt)
    for n in range(int(round(t_end / dt))):
        m.step()
        if n % 25 == 0: m.sync()
    vel = g.read(m.vel, "RGB", np.float32)
    umax = float(np.sqrt((vel.astype(np.float64) ** 2).sum(-1)).max()) * gpu_sim.sim.OMEGA_A_MPS
    v = vel.astype(np.float64); nl = v.shape[0]
    lon = (np.arange(2*nl)+0.5)*np.pi/nl
    u = (v * np.stack([-np.sin(lon), np.cos(lon), 0*lon], -1)[None]).sum(-1) * gpu_sim.sim.OMEGA_A_MPS
    lat = -np.pi/2 + (np.arange(nl)+0.5)*np.pi/nl
    vv = v[..., 2] / np.maximum(np.cos(lat), 1e-3)[:, None] * gpu_sim.sim.OMEGA_A_MPS
    ek = np.sqrt((((u - u.mean(1, keepdims=True))**2 + vv**2) * np.cos(lat)[:, None]).sum() / (np.cos(lat).sum() * 2*nl))
    print(s, f"dt={dt}", f"umax={umax:.0f}", f"eke={ek:.1f}", flush=True)
    tiles.append(m.render(0, 400, 400, lon0=m.grs_lon() + 0.45)[..., :3]); m.release()
write_png(out, np.concatenate(tiles, 1))
