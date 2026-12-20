"""
Minimal gas giant demo: a baked Jupiter-like flow, drawn as layered clouds.

    python trials/demo_gas_giant.py [--bake trials/gas_giant_baker/bakes/jupiter] [options]

Throwaway trial, not wired into the codebase. The bake (trials/gas_giant_baker/gpu_sim.py
--export 4096 --out DIR) gives four tracers of the cloud tops (6 cube faces, RGBA:
trials/gas_giant_baker/tracers.py: ammonia, chromophore, clearing, plume) and the wind
(velocity.npy). An older bake of colours (RGB) is turned into tracers at load, through the
palette's inverse (no plumes then).

The layers, kilometres above the 1 bar level (Jupiter's three decks span ~70 km):

    30-60     the upper haze (the air's)
    6 to 10-37  the NH3 ice deck: white, as thick as the ammonia tracer; domed over anticyclones,
              hollow over cyclones (the vorticity anomaly of the baked wind)
   -20 to -5  the NH4SH deck: tan, tinted by the chromophore, thinned by the clearing tracer
    to 42     convective towers where the plume tracer is fresh, anvils where it has aged
   below -20  a dark murk (the water deck, unresolved), the floor at -60

Two ways of drawing them, crossfaded between 60 and 100 km from the camera (--vol-far):

* near: a raymarch through the decks' densities (a separate pass at --vol-scale of the
  resolution), the noise's octaves fading in by pixel footprint down to ~150 m features, so
  the lower you fly the finer the turbulence. The baked wind's features shape the noise:
  streaks and Kelvin-Helmholtz crests on the jets' sheared flanks, thin filaments where the
  strain beats the rotation (Okubo-Weiss > 0), smooth banded domes over anticyclones;
* far: the decks' visible top traced as a height field and shaded as a surface.

The colours, the tops and the noise drift with the baked winds (a two-phase flow map; the near
noise with the wind under the camera). One directional light, no sun disc.

Options: ``--size "W H"``, ``--scale S`` (render scale of the raymarch, default 1),
``--vol-scale`` (the near volume's share of that, default 0.5), ``--vol-far`` (km),
``--vol-steps`` (the near march's budget), ``--no-vol`` (surface only: the old look),
``--lat --lon --alt --heading --pitch`` (start, degrees and km; default: north-west of
the red spot, looking at it), ``--light-az --light-el`` (degrees, at the start point),
``--time-scale``, ``--frames N --shot FILE.png`` (quit after N frames, saving a picture).
Debug: GIANT_DEFINES="NO_SHADOW NO_AIR DEBUG_FX ..." (DEBUG_FX: the flow features on the tops,
red anticyclones, green sheared jets, blue filaments, magenta cyclones).

Controls (AZERTY, as demo_world)::

    arrows     forward / back, slide right / left     W / X   up / down
    S / Z      pitch up / down     D / Q   roll     A / E   yaw
    SHIFT      x5 speed (speed grows with the height above the cloud tops)
    J / K      swing the light round (its azimuth at the point under the camera)
    I / U      raise / lower it
    PAGE UP/DN double / halve the speed
    Y          level the roll
    HOME       3 radii above the planet, looking down
    R / END    back to the start
    + / -      the game clock twice / half as fast (the winds' time-lapse)
    O          pause / resume the game clock     BACKSPACE   the clock back to 0
    F          print the camera pose in the --lat/--lon/--alt form
    ESC        quit
"""

from __future__ import annotations

import argparse
import json
import os
import math
import sys
import time
from pathlib import Path

import numpy as np
from panda3d.core import load_prc_file_data

HERE = Path(__file__).resolve().parent.parent  # trials/ (archived one level down)
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE / "gas_giant_baker"))
from world_builder.utils.chart import TangentFrame, latlon  # noqa: E402
import tracers  # noqa: E402

RADIUS_KM = 69911.0
CLOUD_TOP_KM = 40.0  # "the ground" for the speed: a mid cloud top
FLOOR_KM = -60.0
SPEED = 300.0  # metres/second near the cloud tops
BOOST = 5.0
ORBIT_RADII = 3.0
HUD_PERIOD = 0.2
FLOW_PERIOD = 300.0  # game seconds of one flow-map cycle (+-22 km of drift in a 150 m/s jet)
NOISE_WRAP_KM = 4096.0  # the near noise's anchor wraps at this (a multiple of every octave's period)
# the flow features (flow_features): the anticyclonicity sums the vorticity anomaly blurred at two widths
# (cells: a plume's small vortex, the red spot whole), each over the anomaly that makes a full dome alone
DOME_SCALES = ((4.0, 0.04), (12.0, 0.025))
DOME_DEAD = 0.35  # weaker than this, no dome nor hollow (the sim's background eddies)
EQUATOR_FADE_DEG = 10.0  # anticyclone and cyclone mean little nearer the equator

_ROTATIONS = (("s", "z", "pitch", 40.0), ("d", "q", "roll", 60.0), ("a", "e", "yaw", 40.0))
_TRANSLATIONS = (("arrow_up", "arrow_down", 1), ("arrow_right", "arrow_left", 0), ("w", "x", 2))
_LIGHT_KEYS = (("j", "k", 0, 45.0), ("i", "u", 1, 25.0))
_CONTROLS = ("shift", *(k for row in (*_ROTATIONS, *_TRANSLATIONS, *_LIGHT_KEYS) for k in row[:2]))

VERT = """
#version 330
in vec4 p3d_Vertex;
out vec2 vNdc;
void main() { vNdc = p3d_Vertex.xz; gl_Position = vec4(p3d_Vertex.xz, 0.0, 1.0); }
"""

# The fragment shader: the modules of trials/gas_giant_shaders, in order. Two passes: VOLPASS (the near
# volume, into its own buffer) and the main pass (the field's far tops, composited behind the near volume).
SHADER_DIR = Path(__file__).resolve().parent / "shaders"
SHADER_MODULES = ("common", "air", "giant_field", "lighting", "volume", "surface")
FRAG_HEAD = """#version 330
//DEFINES
in vec2 vNdc;
out vec4 oColor;
const float R = %r;
"""


COPY_FRAG = """
#version 330
in vec2 vNdc;
out vec4 oColor;
uniform sampler2D uSrc;
void main() { oColor = texture(uSrc, vNdc * 0.5 + 0.5); }
"""


def frag(defines: str, pal: dict) -> str:
    """The fragment shader with these #defines (and GIANT_DEFINES') and the palette."""
    extra = "\n".join(f"#define {d}" for d in os.environ.get("GIANT_DEFINES", "").split())
    body = "\n".join((SHADER_DIR / f"{m}.glsl").read_text() for m in SHADER_MODULES)
    src = FRAG_HEAD % RADIUS_KM + body
    return src.replace("//DEFINES", defines + "\n" + extra).replace("//PALETTE", tracers.glsl(pal))


def quat_from_axes(x, y, z):
    from panda3d.core import LMatrix3f, LQuaternionf, Vec3

    q = LQuaternionf()
    q.set_from_matrix(LMatrix3f(Vec3(*x), Vec3(*y), Vec3(*z)))
    return q


def local_light(azimuth: float, elevation: float, frame: TangentFrame) -> np.ndarray:
    az, el = math.radians(azimuth), math.radians(elevation)
    return math.cos(el) * math.sin(az) * frame.east + math.cos(el) * math.cos(az) * frame.north + math.sin(el) * frame.up


def noise_volume(n: int = 128, seed: int = 11) -> np.ndarray:
    """A tileable band-pass noise volume in [0, 1], billowy (folded)."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    out = np.zeros((n, n, n))
    for lo, hi, w in ((2, 4, 0.55), (4, 8, 0.3), (8, 14, 0.15)):
        spec = np.fft.fftn(rng.standard_normal((n, n, n)))
        spec *= np.exp(-0.5 * ((kk - 0.5 * (lo + hi)) / (0.35 * (hi - lo))) ** 2)
        f = np.real(np.fft.ifftn(spec))
        out += w * (1.0 - np.abs(f / f.std()) / 2.0)  # billows: rounded tops, creases between
    out = (out - out.min()) / (out.max() - out.min())
    return out.astype(np.float32)


def face_sin_lat(f: int, n: int) -> np.ndarray:
    """sin(latitude) (the direction's z) of face f's n x n texels, rows as stored (y from 0)."""
    a = (np.arange(n) + 0.5) / n * 2.0 - 1.0  # by row y
    b = (np.arange(n) + 0.5) / n * 2.0 - 1.0  # by column x
    A, B = np.meshgrid(a, b, indexing="ij")
    one = np.ones_like(A)
    d = [(one, B, -A), (-one, B, A), (A, one, -B), (A, -one, B), (A, B, one), (-A, B, -one)][f]
    return d[2] / np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)


def legacy_tracers(rgb: np.ndarray, pal: dict, levels: int = 48, lat_bins: int = 10) -> np.ndarray:
    """An old bake's colours (6, n, n, 3) uint8 -> stored tracers (6, n, n, 4) uint8, by a lookup table
    of the palette's inverse (tracers.invert) over quantised colours and |sin lat| bins; plume 0."""
    g = (np.arange(levels) + 0.5) / levels
    s = (np.arange(lat_bins) + 0.5) / lat_bins
    S, Rr, G, B = np.meshgrid(s, g, g, g, indexing="ij")
    t, _ = tracers.invert(np.stack([Rr, G, B], -1), S, pal, iters=30)
    lut = np.round(255.0 * tracers.pack(t)).astype(np.uint8)  # (lat, r, g, b, 3)
    n = rgb.shape[1]
    out = np.zeros(rgb.shape[:3] + (4,), np.uint8)
    for f in range(6):
        q = (rgb[f].astype(np.int32) * levels) // 256
        sb = np.minimum((np.abs(face_sin_lat(f, n)) * lat_bins).astype(np.int32), lat_bins - 1)
        out[f, ..., :3] = lut[sb, q[..., 0], q[..., 1], q[..., 2]]
    return out


def load_cube(bake: Path, size: int | None, pal: dict):
    """The tracers' cube (a 2D texture array, 6 faces, RGBA) and its raw data (6, n, n, 4) uint8."""
    from panda3d.core import PNMImage, SamplerState, Texture

    sizes = sorted(int(p.stem[4:].split("_")[0]) for p in bake.glob("cube*_0.png"))
    if not sizes:
        raise SystemExit(f"no cube*_0.png in {bake}: bake with --export 4096")
    n = size if size in sizes else sizes[-1]
    data = np.empty((6, n, n, 4), np.uint8)
    legacy = False
    rgb = None
    for f in range(6):
        im = PNMImage(str(bake / f"cube{n}_{f}.png"))
        t = Texture()
        t.load(im)
        if im.get_num_channels() == 4:
            data[f] = np.frombuffer(t.get_ram_image_as("RGBA"), np.uint8).reshape(n, n, 4)[::-1]
        else:
            legacy = True
            if rgb is None:
                rgb = np.empty((6, n, n, 3), np.uint8)
            rgb[f] = np.frombuffer(t.get_ram_image_as("RGB"), np.uint8).reshape(n, n, 3)[::-1]
    if legacy:
        # GIANT_CACHE=DIR keeps the conversion (per bake, cube size and palette) for the next runs
        cache_dir = os.environ.get("GIANT_CACHE")
        import hashlib

        key = hashlib.sha1(json.dumps([str(bake.resolve()), n, [pal[k] for k in ("white", "tan", "k", "deep", "haze")]])
                           .encode()).hexdigest()[:12]
        cache = Path(cache_dir) / f"tracers_{key}.npy" if cache_dir else None
        if cache is not None and cache.exists():
            data = np.load(cache)
            print(f"an old bake of colours: its tracers from {cache}")
        else:
            t0 = time.perf_counter()
            data = legacy_tracers(rgb, pal)
            print(f"an old bake of colours: turned into tracers in {time.perf_counter() - t0:.1f} s (no plumes)")
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, data)
    tex = Texture("dye")
    tex.setup_2d_texture_array(n, n, 6, Texture.T_unsigned_byte, Texture.F_rgba8)
    tex.set_ram_image(np.ascontiguousarray(data[..., [2, 1, 0, 3]]).tobytes())  # Panda keeps BGRA
    tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_anisotropic_degree(8)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex, n, data


def height_texture(data: np.ndarray, n_out: int = 2048):
    """The tracers again at n_out per face (box-filtered): small, so the trace's many lookups stay in cache."""
    from panda3d.core import SamplerState, Texture

    n = data.shape[1]
    k = max(1, n // n_out)
    m = n // k
    out = np.empty((6, m, m, 4), np.uint8)
    for f in range(6):  # a face at a time, in float32: the whole cube in float64 would take ~3 GB
        out[f] = data[f].reshape(m, k, m, k, 4).mean((1, 3), dtype=np.float32).round().astype(np.uint8)
    tex = Texture("height")
    tex.setup_2d_texture_array(m, m, 6, Texture.T_unsigned_byte, Texture.F_rgba8)
    tex.set_ram_image(np.ascontiguousarray(out[..., [2, 1, 0, 3]]).tobytes())
    tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex, m


def flow_features(vel: np.ndarray) -> np.ndarray:
    """The baked wind's features on its lat-lon grid (rows from the south, column i at lon = i 2pi/w):
    (h, w, 4) float32, Omega units:

        r  relative vorticity      zeta = (d(v)/d(lambda) - d(u cos phi)/d(phi)) / cos phi
        g  normal strain           s_n  = d(u)/d(lambda) / cos phi - d(v)/d(phi)
        b  shear strain            s_s  = d(v)/d(lambda) / cos phi + d(u)/d(phi)
        a  anticyclonicity         -(zeta - its zonal mean) sign(sin phi), blurred at each DOME_SCALES
                                   width and divided by its anomaly, summed, less DOME_DEAD (its sign
                                   kept), clamped to +-1.5, faded out within EQUATOR_FADE_DEG

    u east, v north (the wind is in units of Omega a, the sphere of unit radius). Each derivative central,
    smoothed over 1 cell. The curvature terms of the strain (u tan phi, ...) are left out."""
    from scipy import ndimage

    v = vel.astype(np.float64)
    h, w, _ = v.shape
    phi = -np.pi / 2 + (np.arange(h) + 0.5) * np.pi / h
    lam = np.arange(w) * 2 * np.pi / w
    P, L = np.meshgrid(phi, lam, indexing="ij")
    east = np.stack([-np.sin(L), np.cos(L), np.zeros_like(L)], -1)
    north = np.stack([-np.sin(P) * np.cos(L), -np.sin(P) * np.sin(L), np.cos(P)], -1)
    u = (v * east).sum(-1)
    vn = (v * north).sum(-1)
    cos = np.maximum(np.cos(P), 0.05)
    d_lam = lambda f: (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * 2 * np.pi / w)  # noqa: E731
    d_phi = lambda f: np.gradient(f, np.pi / h, axis=0)  # noqa: E731
    smooth = lambda f, s=1.0: ndimage.gaussian_filter(f, s, mode=("nearest", "wrap"))  # noqa: E731
    zeta = smooth((d_lam(vn) - d_phi(u * np.cos(P))) / cos)
    s_n = smooth(d_lam(u) / cos - d_phi(vn))
    s_s = smooth(d_lam(vn) / cos + d_phi(u))
    anomaly = zeta - zeta.mean(1, keepdims=True)
    hemi = np.sign(np.sin(P)) * np.clip(np.abs(np.sin(P)) / math.sin(math.radians(EQUATOR_FADE_DEG)), 0.0, 1.0)
    anti = -sum(smooth(anomaly, w) / z for w, z in DOME_SCALES) * hemi
    anti = np.clip(np.sign(anti) * np.maximum(np.abs(anti) - DOME_DEAD, 0.0) / (1.0 - DOME_DEAD), -1.5, 1.5)
    return np.stack([zeta, s_n, s_s, anti], -1).astype(np.float32)


def flow_texture(fx: np.ndarray):
    from panda3d.core import SamplerState, Texture

    h, w, _ = fx.shape
    tex = Texture("flow_fx")
    tex.setup_2d_texture(w, h, Texture.T_float, Texture.F_rgba32)
    tex.set_ram_image(np.ascontiguousarray(fx[..., [2, 1, 0, 3]]).tobytes())
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_repeat)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex


def load_velocity(bake: Path):
    from panda3d.core import SamplerState, Texture

    v = np.load(bake / "velocity.npy").astype(np.float32)  # (h, w, 3), rows from the south
    h, w, _ = v.shape
    tex = Texture("vel")
    tex.setup_2d_texture(w, h, Texture.T_float, Texture.F_rgb32)
    tex.set_ram_image(np.ascontiguousarray(v[..., ::-1]).tobytes())
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_repeat)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex, w, v


def noise_texture():
    from panda3d.core import SamplerState, Texture

    vol = noise_volume()
    n = vol.shape[0]
    tex = Texture("noise")
    tex.setup_3d_texture(n, n, n, Texture.T_unsigned_byte, Texture.F_red)
    tex.set_ram_image((vol * 255).astype(np.uint8).tobytes())
    tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    for setter in (tex.set_wrap_u, tex.set_wrap_v, tex.set_wrap_w):
        setter(SamplerState.WM_repeat)
    return tex


class GasGiantDemo:
    def __init__(self, args: argparse.Namespace) -> None:
        from direct.showbase.ShowBase import ShowBase
        from panda3d.core import CardMaker, ClockObject, LQuaternionf, LVecBase2f, Shader

        self.args = args
        self.base = base = ShowBase()
        base.setFrameRateMeter(True)
        base.disable_mouse()
        base.set_background_color(0, 0, 0, 1)
        self.clock = ClockObject.get_global_clock()
        bake = Path(args.bake)
        meta = json.loads((bake / "bake.json").read_text())
        pal = dict(tracers.load(), **meta.get("palette", {}))  # the bake's own palette if it has one
        self.pal = pal
        self.omega_a_kms = meta["omega_a_mps"] / 1000.0
        t0 = time.perf_counter()
        dye, self.cube_n, data = load_cube(bake, args.cube, pal)
        vel, vel_w, self.vel = load_velocity(bake)
        fx = flow_texture(flow_features(self.vel))
        noise = noise_texture()
        height, height_n = height_texture(data)
        del data
        print(f"loaded {bake} (cube {self.cube_n}) in {time.perf_counter() - t0:.1f} s")

        cm = CardMaker("screen")
        cm.set_frame(-1, 1, -1, 1)
        self.quad = base.render2d.attach_new_node(cm.generate())
        defines = "#define NO_VOL\n" if args.no_vol else ""
        self.quad.set_shader(Shader.make(Shader.SL_GLSL, VERT, frag(defines, pal)))
        self.quads = [self.quad]
        if args.scale != 1.0:
            self._render_scaled(args.scale)
        if not args.no_vol:
            self._add_volume_pass()
        for quad in self.quads:
            quad.set_depth_test(False)
            quad.set_depth_write(False)
            quad.set_shader_input("uDye", dye)
            quad.set_shader_input("uVel", vel)
            quad.set_shader_input("uFlowFx", fx)
            quad.set_shader_input("uNoise", noise)
            quad.set_shader_input("uTexelKm", 2.0 * RADIUS_KM / self.cube_n)
            quad.set_shader_input("uOmegaA", self.omega_a_kms)
            quad.set_shader_input("uVelW", float(vel_w))
            quad.set_shader_input("FLOW_T", FLOW_PERIOD)
            quad.set_shader_input("uHeight", height)
            quad.set_shader_input("uHeightTexelKm", 2.0 * RADIUS_KM / height_n)
            quad.set_shader_input("uVolFar", LVecBase2f(0.6 * args.vol_far, args.vol_far))
            quad.set_shader_input("uVolSteps", float(args.vol_steps))

        self.fov = 70.0
        self.speed = SPEED
        self.game_time = 0.0
        self.time_scale = args.time_scale
        self.paused = False
        self.cam = np.zeros(3)  # metres, planet frame
        self.noise_origin = np.zeros(3)  # km: camera - local wind x time, accumulated in float64, wrapped
        self._cam_prev = None
        self.orientation = LQuaternionf()
        self.start = dict(lat=args.lat, lon=args.lon if args.lon is not None else meta["red_spot_lon_deg"] - 12.0,
                          alt=args.alt, heading=args.heading, pitch=args.pitch)
        self.reset_camera()
        frame = self._frame_under()
        self.light = local_light(args.light_az, args.light_el, frame)
        self.keys = dict.fromkeys(_CONTROLS, False)
        self._bind_keys()
        from direct.gui.OnscreenText import OnscreenText

        self.hud = [OnscreenText(text="", pos=(-1.3, 0.92 - 0.05 * i), scale=0.04, fg=(1, 1, 1, 1),
                                 align=0, mayChange=True, parent=base.aspect2d) for i in range(4)]
        for t in self.hud:
            t.setPos(-base.getAspectRatio() + 0.05, t.getPos()[1])
        self._hud_time = -1.0
        self.frames = 0
        base.taskMgr.add(self._update, "giant_update")

    def _render_scaled(self, scale: float) -> None:
        """Draw the raymarch into a smaller offscreen buffer, shown stretched."""
        from panda3d.core import CardMaker, FrameBufferProperties, NodePath, Texture

        base = self.base
        w, h = int(base.win.get_x_size() * scale), int(base.win.get_y_size() * scale)
        tex = Texture()
        fbp = FrameBufferProperties()
        fbp.set_rgb_color(True)
        fbp.set_rgba_bits(8, 8, 8, 0)
        buf = base.win.make_texture_buffer("giant", w, h, tex, False, fbp)
        buf.set_sort(-10)
        scene = NodePath("giant_scene")
        self.quad.reparent_to(scene)
        cam = base.make_camera2d(buf)
        cam.reparent_to(scene)
        cm = CardMaker("shown")
        cm.set_frame(-1, 1, -1, 1)
        card = base.render2d.attach_new_node(cm.generate())
        card.set_texture(tex)
        card.set_bin("background", 0)

    def _offscreen_pass(self, name: str, w: int, h: int, defines: str, sort: int, linear: bool,
                        source: str | None = None):
        """A fullscreen pass of the same shader with these defines (or of source), into a float texture of w x h."""
        from panda3d.core import CardMaker, FrameBufferProperties, NodePath, SamplerState, Shader, Texture

        base = self.base
        tex = Texture(name)
        fbp = FrameBufferProperties()
        fbp.set_float_color(True)
        fbp.set_rgba_bits(32, 32, 32, 32)
        buf = base.win.make_texture_buffer(name, max(1, w), max(1, h), tex, False, fbp)
        buf.set_sort(sort)
        f = SamplerState.FT_linear if linear else SamplerState.FT_nearest
        tex.set_minfilter(f)
        tex.set_magfilter(f)
        tex.set_wrap_u(SamplerState.WM_clamp)
        tex.set_wrap_v(SamplerState.WM_clamp)
        scene = NodePath(name + "_scene")
        cm = CardMaker(name)
        cm.set_frame(-1, 1, -1, 1)
        card = scene.attach_new_node(cm.generate())
        card.set_shader(Shader.make(Shader.SL_GLSL, VERT, source or frag(defines, self.pal)))
        cam = base.make_camera2d(buf)
        cam.reparent_to(scene)
        self.quads.append(card)
        return tex, card

    def _add_volume_pass(self) -> None:
        """The near volume at --vol-scale of the main pass's size, bilinearly stretched by the composite."""
        base, scale = self.base, self.args.scale * self.args.vol_scale
        w = int(base.win.get_x_size() * scale)
        h = int(base.win.get_y_size() * scale)
        tex, card = self._offscreen_pass("giant_vol", w, h, "#define VOLPASS", -30, linear=True)
        self.vol_card = card
        self.quad.set_shader_input("uVol", tex)
        # the history: a copy of this frame's volume, read by the next frame's
        prev, copy = self._offscreen_pass("giant_vol_prev", w, h, "", -25, linear=True, source=COPY_FRAG)
        self.quads.remove(copy)
        copy.set_shader_input("uSrc", tex)
        card.set_shader_input("uVolPrev", prev)
        self._pose_prev = None

    # ── camera ─────────────────────────────────────────────────────────────

    def place_camera(self, lat, lon, alt_km, heading, pitch) -> None:
        from panda3d.core import LQuaternionf

        frame = TangentFrame.at(lat, lon)
        self.cam = frame.up * (RADIUS_KM + alt_km) * 1000.0
        local = LQuaternionf()
        local.set_hpr((heading, pitch, 0.0))
        self.orientation = local * quat_from_axes(frame.east, frame.north, frame.up)

    def reset_camera(self) -> None:
        s = self.start
        self.place_camera(s["lat"], s["lon"], s["alt"], s["heading"], s["pitch"])

    def _alt_km(self) -> float:
        return float(np.linalg.norm(self.cam)) / 1000.0 - RADIUS_KM

    def _up(self) -> np.ndarray:
        return self.cam / np.linalg.norm(self.cam)

    def _frame_under(self) -> TangentFrame:
        lat, lon = latlon(self._up()[None, :])
        return TangentFrame.at(float(lat[0]), float(lon[0]))

    def _forward(self) -> np.ndarray:
        f = self.orientation.get_forward()
        return np.array([f.x, f.y, f.z])

    def _wind_under(self) -> np.ndarray:
        """The baked wind under the camera, km/s, planet frame (the nearest cell)."""
        up = self._up()
        h, w, _ = self.vel.shape
        lat = math.asin(float(np.clip(up[2], -1, 1)))
        lon = math.atan2(float(up[1]), float(up[0])) % (2 * math.pi)
        j = min(h - 1, max(0, int((lat + math.pi / 2) / math.pi * h)))
        i = int(round(lon / (2 * math.pi) * w)) % w
        return self.vel[j, i].astype(np.float64) * self.omega_a_kms

    def _fly(self, dt: float) -> None:
        from panda3d.core import LQuaternionf, Vec3

        axes = {"pitch": Vec3(1, 0, 0), "roll": Vec3(0, 1, 0), "yaw": Vec3(0, 0, 1)}
        for plus, minus, kind, rate in _ROTATIONS:
            sign = self.keys[plus] - self.keys[minus]
            if sign:
                q = LQuaternionf()
                q.set_from_axis_angle(sign * rate * dt, axes[kind])
                self.orientation = q * self.orientation
                self.orientation.normalize()
        above = abs(self._alt_km() - CLOUD_TOP_KM) * 1000.0
        speed = self.speed * max(1.0, above / 300.0) * (BOOST if self.keys["shift"] else 1.0)
        move = np.zeros(3)
        for plus, minus, axis in _TRANSLATIONS:
            move[axis] = self.keys[plus] - self.keys[minus]
        if move.any():
            moved = self.orientation.xform(Vec3(*move))
            self.cam = self.cam + np.array(moved) * speed * dt
        low = (RADIUS_KM + FLOOR_KM + 0.05) * 1000.0
        rho = float(np.linalg.norm(self.cam))
        if rho < low:
            self.cam *= low / rho

    def _swing_light(self, dt: float) -> None:
        turn = [0.0, 0.0]
        for plus, minus, axis, rate in _LIGHT_KEYS:
            turn[axis] += (self.keys[plus] - self.keys[minus]) * rate * dt
        if not any(turn):
            return
        frame = self._frame_under()
        el = math.degrees(math.asin(float(np.clip(self.light @ frame.up, -1, 1))))
        az = math.degrees(math.atan2(float(self.light @ frame.east), float(self.light @ frame.north)))
        el = min(max(el + turn[1], -89.0), 89.0)
        self.light = local_light(az + turn[0], el, frame)

    def _advance_noise(self, game_dt: float) -> np.ndarray:
        """The near noise's anchor: it follows the camera (its coordinates stay small, so precise) and
        drifts with the wind under it; returns the local wind (km/s)."""
        cam_km = self.cam / 1000.0
        wind = self._wind_under()
        if self._cam_prev is None:
            self.noise_origin = np.mod(cam_km, NOISE_WRAP_KM)
        else:
            self.noise_origin = np.mod(self.noise_origin + (cam_km - self._cam_prev) - wind * game_dt, NOISE_WRAP_KM)
        self._cam_prev = cam_km
        return wind

    # ── per frame ──────────────────────────────────────────────────────────

    def _update(self, task):
        from panda3d.core import LVecBase2f, LVecBase3f

        if self.args.finish:  # wait for the last frame's GPU work: honest GPU timings offscreen
            if not hasattr(self, "_gl_finish"):
                import ctypes

                self._gl_finish = ctypes.CDLL("libGL.so.1").glFinish
            self._gl_finish()
        dt = min(self.clock.get_dt(), 0.1)
        game_dt = 0.0 if self.paused else dt * self.time_scale
        self.game_time += game_dt
        self._fly(dt)
        self._swing_light(dt)
        wind = self._advance_noise(game_dt)
        east = self._frame_under().east
        base, q = self.base, self.orientation
        win_w, win_h = base.win.get_x_size(), base.win.get_y_size()
        tan_x = math.tan(math.radians(self.fov) / 2.0)
        tan_y = tan_x * win_h / win_w
        v3 = lambda a: LVecBase3f(*map(float, a))  # noqa: E731
        for s in self.quads:  # every pass takes the main pass's footprints: they trace the same tops
            s.set_shader_input("uCamPos", v3(self.cam / 1000.0))
            s.set_shader_input("uCamUp", v3(self._up()))
            s.set_shader_input("uCamAlt", float(self._alt_km()))
            s.set_shader_input("uRight", v3(q.get_right()))
            s.set_shader_input("uFwd", v3(q.get_forward()))
            s.set_shader_input("uUp", v3(q.get_up()))
            s.set_shader_input("uTan", LVecBase2f(tan_x, tan_y))
            s.set_shader_input("uLight", v3(self.light / np.linalg.norm(self.light)))
            s.set_shader_input("uTime", float(self.game_time % 1.0e5))
            s.set_shader_input("uPixel", 2.0 * tan_x / (win_w * self.args.scale))
            s.set_shader_input("uNoiseOrigin", v3(self.noise_origin))
            s.set_shader_input("uWindLocal", v3(wind))
            s.set_shader_input("uFrame", float(self.frames))
        self.quad.set_shader_input("uExposure", math.exp(max(0.0, CLOUD_TOP_KM + 5.0 - self._alt_km()) / 18.0))
        if not self.args.no_vol:  # the volume's own (coarser) pixels: its octaves fade by them
            self.vol_card.set_shader_input("uPixel", 2.0 * tan_x / (win_w * self.args.scale * self.args.vol_scale))
            pose = np.concatenate([self.cam, [q.get_r(), q.get_i(), q.get_j(), q.get_k()], self.light])
            still = self._pose_prev is not None and np.abs(pose - self._pose_prev).max() < 1e-4 and self.frames > 2
            self.vol_card.set_shader_input("uHistory", 0.2 if still else 1.0)
            self._pose_prev = pose
        now = self.clock.get_frame_time()
        if now - self._hud_time >= HUD_PERIOD:
            self._hud_time = now
            self._update_hud()
        self.frames += 1
        if self.frames == 10:
            self._t10 = time.perf_counter()
        if self.args.frames and self.frames >= self.args.frames:
            if self.frames > 10:
                print(f"{(time.perf_counter() - self._t10) / (self.frames - 10) * 1e3:.1f} ms/frame")
            if self.args.shot:
                base.graphicsEngine.render_frame()
                base.win.save_screenshot(self.args.shot)
                print("saved", self.args.shot)
            sys.exit(0)
        return task.cont

    def _update_hud(self) -> None:
        lat, lon = latlon(self._up()[None, :])
        f = self._forward()
        frame = self._frame_under()
        heading = math.degrees(math.atan2(-(f @ frame.east), f @ frame.north))
        pitch = math.degrees(math.asin(float(np.clip(f @ frame.up, -1, 1))))
        lines = [
            f"altitude {self._alt_km():.2f} km above 1 bar   (tops ~10-80 km at relief x2, NH4SH -20 to -5)",
            f"lat {float(lat[0]):.3f}  lon {float(lon[0]):.3f}   heading {heading:.0f}  pitch {pitch:.0f}",
            f"speed x{self.speed / SPEED:g}   clock x{self.time_scale:g}{' (paused)' if self.paused else ''}"
            f"   t {self.game_time:.0f} s",
            f"cube {self.cube_n}   scale {self.args.scale:g}"
            + ("   surface only" if self.args.no_vol else f"   volume x{self.args.vol_scale:g} to {self.args.vol_far:g} km"),
        ]
        for t, line in zip(self.hud, lines):
            t.setText(line)

    # ── keys ───────────────────────────────────────────────────────────────

    def _bind_keys(self) -> None:
        b = self.base
        for key in _CONTROLS:
            b.accept(key, self._set_key, [key, True])
            b.accept(f"{key}-up", self._set_key, [key, False])
        for key, fn, extra in (
            ("y", self._level_roll, []),
            ("page_up", self._scale_speed, [2.0]),
            ("page_down", self._scale_speed, [0.5]),
            ("home", self._jump_to_orbit, []),
            ("end", self.reset_camera, []),
            ("r", self.reset_camera, []),
            ("f", self._print_pose, []),
            ("+", self._scale_time, [2.0]),
            ("-", self._scale_time, [0.5]),
            ("o", self._pause, []),
            ("backspace", self._reset_time, []),
            ("escape", sys.exit, []),
        ):
            b.accept(key, fn, extraArgs=extra)

    def _set_key(self, key, pressed) -> None:
        self.keys[key] = pressed

    def _scale_speed(self, factor) -> None:
        self.speed = max(10.0, min(SPEED * 64, self.speed * factor))

    def _scale_time(self, factor) -> None:
        self.time_scale = min(max(self.time_scale * factor, 0.125), 4096.0)

    def _pause(self) -> None:
        self.paused = not self.paused

    def _reset_time(self) -> None:
        self.game_time = 0.0

    def _level_roll(self) -> None:
        forward = self._forward()
        right = np.cross(forward, self._up())
        norm = np.linalg.norm(right)
        if norm < 1e-6:
            return
        right /= norm
        self.orientation = quat_from_axes(right, forward, np.cross(right, forward))

    def _jump_to_orbit(self) -> None:
        lat, lon = latlon(self._up()[None, :])
        self.place_camera(float(lat[0]), float(lon[0]), ORBIT_RADII * RADIUS_KM, 0.0, -89.9)

    def _print_pose(self) -> None:
        lat, lon = latlon(self._up()[None, :])
        f = self._forward()
        frame = self._frame_under()
        heading = math.degrees(math.atan2(-(f @ frame.east), f @ frame.north))
        pitch = math.degrees(math.asin(float(np.clip(f @ frame.up, -1, 1))))
        print(f"--lat {float(lat[0]):.4f} --lon {float(lon[0]):.4f} --alt {self._alt_km():.3f} "
              f"--heading {heading:.1f} --pitch {pitch:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bake", default=str(HERE / "gas_giant_baker" / "bakes" / "jupiter_tracers"))
    ap.add_argument("--cube", type=int, default=None, help="cube size to load (default: the largest)")
    ap.add_argument("--size", default="1600 900")
    ap.add_argument("--scale", type=float, default=1.0, help="render scale of the raymarch")
    ap.add_argument("--vol-scale", type=float, default=0.5, help="the near volume's resolution, a share of --scale's")
    ap.add_argument("--vol-far", type=float, default=100.0, help="km: the near volume fades out from 0.6 of this to it")
    ap.add_argument("--vol-steps", type=int, default=96, help="the near march's step budget")
    ap.add_argument("--no-vol", action="store_true", help="the far tops only, as before (the near volume off)")
    ap.add_argument("--finish", action="store_true", help="glFinish every frame (GPU timings, with --offscreen)")
    ap.add_argument("--lat", type=float, default=-17.0)
    ap.add_argument("--lon", type=float, default=None, help="default: 12 degrees west of the red spot")
    ap.add_argument("--alt", type=float, default=95.0, help="km above the 1 bar level")
    ap.add_argument("--heading", type=float, default=-120.0, help="degrees counter-clockwise from north")
    ap.add_argument("--pitch", type=float, default=-8.0)
    ap.add_argument("--light-az", type=float, default=200.0)
    ap.add_argument("--light-el", type=float, default=15.0)
    ap.add_argument("--time-scale", type=float, default=20.0, help="game clock speed (the winds' time-lapse)")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--shot", default=None)
    ap.add_argument("--offscreen", action="store_true")
    args = ap.parse_args()
    w, h = args.size.split()
    load_prc_file_data("", f"win-size {w} {h}\nwindow-title Gas giant\nsync-video false\n"
                       f"textures-power-2 none\naudio-library-name null\n" + ("window-type offscreen\n" if args.offscreen else ""))
    GasGiantDemo(args)
    import builtins

    builtins.base.run()


if __name__ == "__main__":
    main()
