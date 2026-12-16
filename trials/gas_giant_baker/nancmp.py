"""Same final stage, synced every S steps vs never: compare the end state."""
import sys, time, json, os
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import gpu_sim
base = dict(ld0=0.03, tau_dye=4000., tau_vortex=60., tau_drag=1000., tau_jet=100., tau_q=30., k_relax=24., cs=0.15,
            hyper=4., plumes=10., plume_r=(0.008, 0.02), plume_spin=0.15, seed=3, stir=1.5e-3, stir_k=(30., 60.), stir_tau=2.)
nlat, dlat, K, syncs = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), json.loads(sys.argv[4])
g = gpu_sim.Gpu(); res = {}
import ctypes
_gl = ctypes.CDLL("libGL.so.1"); _gl.glGetError.restype = ctypes.c_uint
_gl.glXGetProcAddressARB.restype = ctypes.c_void_p; _gl.glXGetProcAddressARB.argtypes = [ctypes.c_char_p]
_reset = ctypes.CFUNCTYPE(ctypes.c_uint)(_gl.glXGetProcAddressARB(b"glGetGraphicsResetStatus"))
def gl_errors():
    e = []
    for _ in range(10):
        x = _gl.glGetError()
        if not x: break
        e.append(hex(x))
    return e, hex(_reset())
for S in syncs:
    a = SimpleNamespace(**base); m = None
    for nl, dl, st in [(256, 1024, 300), (512, 2048, 100)]:
        m2 = gpu_sim.GpuModel(a, g, nl, dl, 1.2 * 256 / nl, m)
        if m: m.release()
        m = m2
        for n in range(st):
            m.step()
            if n % 25 == 0: m.sync()
    m2 = gpu_sim.GpuModel(a, g, nlat, dlat, 1.2 * 256 / nlat, m); m.release(); m = m2
    m.sync()
    po = g.gsg.get_prepared_objects()
    names = ["qa", "qb", "psi", "vel", "vel_prev", "dye_a", "dye_b", "nu", "centres"]
    prep = lambda: {k: (int(getattr(m, k).is_prepared(po)), int(getattr(m, k).has_ram_image())) for k in names}
    print("  before:", prep(), "tex mem", po.get_graphics_memory_limit(), flush=True)
    q0 = g.read(m.qa, "R", np.float32)[..., 0].astype(np.float64); print("  q0 rms", np.sqrt((q0**2).mean()))
    t0 = time.perf_counter()
    flush = os.environ.get("FLUSH") == "1"
    for n in range(K):
        m.step()
        if flush: _gl.glFlush()
        if S and n % S == S - 1: m.sync()
    print("  after submit: gl errors", gl_errors(), prep(), flush=True)
    q = g.read(m.qa, "R", np.float32)[..., 0].astype(np.float64)
    print("  after read: gl errors", gl_errors(), flush=True)
    print(f"S={S} {time.perf_counter()-t0:.1f}s nonfinite={int((~np.isfinite(q)).sum())} rms={np.sqrt(np.nanmean(q**2)):.5f}", flush=True)
    res[len(res)] = (S, q); m.release()
    import subprocess; print("  vram after release:", subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), flush=True)
ref = res[0][1]
for i, (S, q) in res.items():
    d = np.abs(q - ref); print(f"S={S} vs S={syncs[0]}: max|dq|={np.nanmax(d):.2e} frac cells >1e-3: {(d > 1e-3).mean():.4f}")
