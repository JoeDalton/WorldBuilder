"""Rows: a parameter's values; columns: resolutions (one stage each, same physical time). Contact sheet."""
import json, sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import gpu_sim
from world_builder.terrain.pngio import write_png

base = dict(ld0=0.03, tau_dye=4000., tau_vortex=60., tau_drag=1000., tau_jet=400., tau_q=30., k_relax=12., cs=0.15,
            hyper=4., plumes=10., plume_r=(0.008, 0.02), plume_spin=0.15, seed=3)
base.update(json.loads(sys.argv[1]))           # fixed overrides
key, values = sys.argv[2], json.loads(sys.argv[3])
t_end = float(sys.argv[4])
out = sys.argv[5]
g = gpu_sim.Gpu()
tiles = []
for v in values:
    for nlat in (256, 512, 1024):
        a = SimpleNamespace(**{**base, key: v})
        dt = 1.2 * 256 / nlat
        m = gpu_sim.GpuModel(a, g, nlat, 2 * nlat, dt)
        for n in range(int(round(t_end / dt))):
            m.step()
            if n % 25 == 0:
                m.sync()
        vel = g.read(m.vel, "RGB", np.float32)
        umax = float(np.sqrt((vel.astype(np.float64) ** 2).sum(-1)).max()) * gpu_sim.sim.OMEGA_A_MPS
        print(f"{key}={v} nlat={nlat} umax={umax:.0f}", flush=True)
        tiles.append(m.render(0, 560, 560, lon0=m.grs_lon() + 0.45)[..., :3])
        m.release()
rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)]
write_png(out, np.concatenate(rows, 0))
