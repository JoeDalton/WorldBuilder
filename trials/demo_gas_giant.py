"""
Minimal gas giant demo: a baked Jupiter-like flow, drawn as volumetric clouds.

    python trials/demo_gas_giant.py [--bake trials/gas_giant_baker/bakes/jupiter_tracers] [options]

Throwaway trial, not wired into the codebase. The bake (trials/gas_giant_baker/gpu_sim.py
--export 4096 --out DIR) gives four tracers of the cloud tops (6 cube faces, RGBA: ammonia,
chromophore, clearing, plume; the colour from their palette, gas_giant_baker/tracers.py) and
the wind (velocity.npy). One full-screen pass raymarches a shell round the planet (kilometres
above the 1 bar level), through a clear atmosphere (Rayleigh + haze, single scattering):

   160 km   top of the air
    60 km   top of the clouds' shell
    0-50    the cloud deck's tops: higher where the ammonia is thick (the zones' ice), lower
            in clearings, towering in fresh plumes; eroded by 3D noise into billows
     0      the deck's base; below it, a brown murk thickening toward
   -60      the floor (solid, dark)

The colours and the noise drift with the baked winds (a two-phase flow map). One
directional light, no sun disc, no atmosphere scattering beyond the haze.

Options: ``--size "W H"``, ``--scale S`` (render scale of the raymarch, default 0.5),
``--lat --lon --alt --heading --pitch`` (start, degrees and km; default: north-west of
the red spot, looking at it), ``--light-az --light-el`` (degrees, at the start point),
``--time-scale``, ``--frames N --shot FILE.png`` (quit after N frames, saving a picture).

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
import math
import sys
import time
from pathlib import Path

import numpy as np
from panda3d.core import load_prc_file_data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE / "gas_giant_baker"))
from world_builder.utils.chart import TangentFrame, latlon  # noqa: E402
import tracers  # noqa: E402

RADIUS_KM = 69911.0
CLOUD_TOP_KM = 25.0  # "the ground" for the speed: a mid cloud top
FLOOR_KM = -60.0
SPEED = 300.0  # metres/second near the cloud tops
BOOST = 5.0
ORBIT_RADII = 3.0
HUD_PERIOD = 0.2
FLOW_PERIOD = 300.0  # game seconds of one flow-map cycle (+-22 km of drift in a 150 m/s jet)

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

FRAG = """
#version 330
in vec2 vNdc;
out vec4 oColor;
uniform sampler2DArray uDye;   // 6 cube faces (the bake's layout): tracers r ammonia, g chromophore/3, b clearing, a plume
uniform sampler2D uVel;        // lat-lon, 3D wind in the planet frame, units of Omega a
uniform sampler3D uNoise;      // tileable band-pass noise in [0, 1]
uniform vec3 uCamPos;          // km, planet frame
uniform vec3 uCamUp;
uniform float uCamAlt;         // km above the 1 bar level
uniform vec3 uRight, uFwd, uUp;
uniform vec2 uTan;             // tan of the half field of view, x and y
uniform vec3 uLight;           // toward the light
uniform float uTime;           // game seconds
uniform float uPixel;          // radians per pixel
uniform float uTexelKm;        // a cube texel, km
uniform float uOmegaA;         // km/s per velocity unit
uniform float uVelW;           // velocity texture width

const float R = 69911.0;
const float FLOOR = -60.0, HAZE_TOP = 60.0, AIR_TOP = 160.0;
// A ray stops at this transmittance (the game's OPAQUE): the last 4 % of a
// deck's light took a fifth of its steps. A step holds at most OD_CAP optical
// depth: 0.35 cost 1.2 ms more for 0.5 % of the pixels 4 levels off.
const float T_EXIT = 0.04;
const float OD_CAP = 0.7;
const float PI = 3.14159265;
uniform float FLOW_T;          // game seconds of one flow-map cycle

vec3 cubeCoord(vec3 d) {
    vec3 a = abs(d);
    float f, A, B;
    if (a.x >= a.y && a.x >= a.z) {
        if (d.x > 0.0) { f = 0.0; B = d.y / a.x; A = -d.z / a.x; } else { f = 1.0; B = d.y / a.x; A = d.z / a.x; }
    } else if (a.y >= a.z) {
        if (d.y > 0.0) { f = 2.0; A = d.x / a.y; B = -d.z / a.y; } else { f = 3.0; A = d.x / a.y; B = d.z / a.y; }
    } else {
        if (d.z > 0.0) { f = 4.0; A = d.x / a.z; B = d.y / a.z; } else { f = 5.0; A = -d.x / a.z; B = d.y / a.z; }
    }
    return vec3(B * 0.5 + 0.5, 0.5 - A * 0.5, f);  // the bake's PNG rows run from y = n-1 down
}
vec4 tracersAt(vec3 n, float lod) { return textureLod(uDye, cubeCoord(n), lod); }
//PALETTE
vec3 windAt(vec3 n) {  // km/s
    float lon = atan(n.y, n.x);
    float lat = asin(clamp(n.z, -1.0, 1.0));
    vec2 uv = vec2(lon / (2.0 * PI) + 0.5 / uVelW, (lat + 0.5 * PI) / PI);
    return textureLod(uVel, uv, 0.0).xyz * uOmegaA;
}
float noiseAt(vec3 q, float period) { return textureLod(uNoise, q / period, 0.0).r; }
// amplitude of a noise octave seen at a footprint (fades out before it aliases)
float octave(float period, float fp) { return clamp(1.5 - 4.0 * fp / period, 0.0, 1.0); }

float hash(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }  // interleaved gradient noise

// the flow map: two layers half a cycle apart, each displaced by the wind, crossfaded
void flowPhases(out float d0, out float d1, out float w0) {
    float p0 = fract(uTime / FLOW_T), p1 = fract(uTime / FLOW_T + 0.5);
    d0 = (p0 - 0.5) * FLOW_T;
    d1 = (p1 - 0.5) * FLOW_T;
    w0 = 1.0 - abs(2.0 * p0 - 1.0);
}

// extinction (per km) and albedo (linear) at p (km), altitude h, footprint fp (km)
float cloud(vec3 p, float h, float fp, out vec3 albedo, out float topOut) {
    float d0, d1, w0;
    flowPhases(d0, d1, w0);
    vec3 n = p / (R + h);
    vec3 v = windAt(n);
    vec3 q0 = p - v * d0, q1 = p - v * d1;
    float lod = log2(max(fp, 0.01) / uTexelKm);
    vec4 tr = w0 * tracersAt(normalize(q0), lod) + (1.0 - w0) * tracersAt(normalize(q1), lod);
    vec3 c = paletteColour(tr, n.z);  // the bake's colour (sRGB-ish)
    // noise octaves, each from both flow layers
    float aL = octave(150.0, fp), aM = octave(40.0, fp), aS = octave(12.0, fp);
    float nL = mix(noiseAt(q1, 150.0), noiseAt(q0, 150.0), w0);
    float nM = aM > 0.0 ? mix(noiseAt(q1, 40.0), noiseAt(q0, 40.0), w0) : 0.5;
    float nS = aS > 0.0 ? mix(noiseAt(q1, 12.0), noiseAt(q0, 12.0), w0) : 0.5;
    // the tops from the tracers: thick ammonia high (the zones' ice), clearings low (hot spots), plumes towering
    float top = 10.0 + 24.0 * smoothstep(0.45, 0.95, tr.r) - 12.0 * smoothstep(0.05, 0.3, tr.b)
              + 16.0 * smoothstep(0.01, 0.08, tr.a) + 10.0 * aL * (nL - 0.5);
    topOut = top;
    float erosion = 1.6 * aM * (nM - 0.5) + 0.9 * aS * (nS - 0.5);
    float cover = clamp((top - h) / 4.0 + erosion, 0.0, 1.0);
    float sigma = 0.5 * cover;
    vec3 lin = pow(c, vec3(2.2));
    albedo = lin;
    if (h < 0.0) {  // the murk under the deck
        float m = 0.02 + 0.03 * clamp(-h / 60.0, 0.0, 1.0);
        albedo = mix(albedo, vec3(0.25, 0.16, 0.1), clamp(m / max(sigma + m, 1e-4), 0.0, 1.0));
        sigma += m;
    }
    float haze = 0.0012 * exp(-max(h - top, 0.0) / 10.0) * step(0.0, h - top + 2.0);
    if (haze > 0.0) {
        albedo = mix(albedo, vec3(0.85, 0.8, 0.72), haze / max(sigma + haze, 1e-4));
        sigma += haze;
    }
    return sigma;
}

// the deck's extinction toward the light: the sample's cloud top kept, only the detail noise read
float deckAt(vec3 p, float h, float top, float fp) {
    float aM = octave(40.0, fp), aS = octave(12.0, fp);
    float nM = aM > 0.0 ? noiseAt(p, 40.0) : 0.5;
    float nS = aS > 0.0 ? noiseAt(p, 12.0) : 0.5;
    float cover = clamp((top - h) / 4.0 + 1.6 * aM * (nM - 0.5) + 0.9 * aS * (nS - 0.5), 0.0, 1.0);
    return 0.5 * cover + (h < 0.0 ? 0.02 + 0.03 * clamp(-h / 60.0, 0.0, 1.0) : 0.0);
}

// stable ray / sphere of altitude ha: (near, far), far < near when missed
vec2 sphere(vec3 d, float ha) {
    float b = (R + uCamAlt) * dot(uCamUp, d);
    float c = (uCamAlt - ha) * (2.0 * R + uCamAlt + ha);
    float disc = b * b - c;
    if (disc < 0.0) return vec2(1.0, -1.0);
    float s = sqrt(disc);
    return vec2(-b - s, -b + s);
}

float hg(float c, float g) { float g2 = g * g; return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5)); }

// ── the clear atmosphere: Rayleigh (H2, blue) and an upper haze, single scattering ──
const vec3 BETA_R = vec3(0.17, 0.40, 1.0) * 0.012;  // Rayleigh at altitude 0, per km
const float H_R = 27.0;
const vec3 BETA_M = vec3(0.0035);                   // the upper haze, per km at 30 km
const float H_M = 9.0;
const float AIR_GAIN = 1.6;                         // the air's in-scattered light, brightened
float hazeDensity(float h) { return exp(-max(h - 30.0, 0.0) / H_M) * smoothstep(0.0, 20.0, h); }
// the air's transmittance from altitude h toward the light (a slant column), and the terminator
vec3 sunThrough(float h, float mu) {
    vec3 column = BETA_R * H_R * exp(-h / H_R) + BETA_M * H_M * hazeDensity(h);
    return exp(-column / max(mu + 0.12, 0.06)) * smoothstep(-0.12, 0.02, mu);
}
// the air over a step ds at p (altitude h), behind the clouds' transmittance Tc: in-scatter into col, extinction into Ta
void airStep(vec3 p, float h, float ds, float pr, float pm, float Tc, inout vec3 col, inout vec3 Ta) {
    float rr = exp(-h / H_R), rm = hazeDensity(h);
    vec3 ext = BETA_R * rr + BETA_M * rm;
    vec3 tstep = exp(-ext * ds);
    col += Tc * Ta * AIR_GAIN * (BETA_R * rr * pr + BETA_M * rm * pm) * sunThrough(max(h, 0.0), dot(p, uLight) / (R + h))
         * (1.0 - tstep) / max(ext, 1e-6);
    Ta *= tstep;
}
// the air from t0 to t1 along d, in 12 steps
void air(vec3 d, float t0, float t1, float pr, float pm, float Tc, inout vec3 col, inout vec3 Ta) {
    if (t1 <= t0) return;
    float ds = (t1 - t0) / 12.0;
    for (int i = 0; i < 12; i++) {
        vec3 p = uCamPos + d * (t0 + (float(i) + 0.5) * ds);
        airStep(p, length(p) - R, ds, pr, pm, Tc, col, Ta);
    }
}

void main() {
    vec3 d = normalize(uFwd + vNdc.x * uTan.x * uRight + vNdc.y * uTan.y * uUp);
    vec2 atm = sphere(d, AIR_TOP);
    vec3 col = vec3(0.0), Ta = vec3(1.0);  // the colour so far; the air's transmittance
    float T = 1.0;                         // the clouds' (grey)
    if (atm.y > 0.0) {
        float cosL = dot(d, uLight);
        float pr = 3.0 / (16.0 * PI) * (1.0 + cosL * cosL), pm = hg(cosL, 0.7);
        vec2 fl = sphere(d, FLOOR);
        bool hitsFloor = fl.y >= fl.x && fl.x > 0.0;
        float tA = max(atm.x, 0.0);
        vec2 outer = sphere(d, HAZE_TOP);
        bool shell = outer.y > 0.0 && outer.y >= outer.x;
        float t0 = shell ? max(outer.x, 0.0) : atm.y;  // the clouds' shell along the ray
        float t1 = shell ? (hitsFloor ? fl.x : outer.y) : atm.y;
        air(d, tA, t0, pr, pm, 1.0, col, Ta);  // the clear air down to the shell
        if (shell) {
            float phase = 4.0 * PI * mix(hg(cosL, 0.6), hg(cosL, -0.25), 0.35);
            float jitter = hash(gl_FragCoord.xy);  // static: no history to average a moving one
            float t = t0;
            vec3 albedo;
            float sigPrev = 0.0;
            bool backed = false;
            for (int i = 0; i < 256 && t < t1 && T > T_EXIT; i++) {
                float fp = max(t, 0.05) * uPixel;
                float dt = clamp(max(fp * 1.5, 0.15 + 0.02 * (t - t0)), 0.15, 40.0);
                dt = min(dt, max(OD_CAP / max(sigPrev, 1e-3), fp * 0.75));  // at most ~OD_CAP optical depth a step
                float vz = abs(dot(d, normalize(uCamPos + d * t)));
                dt = min(dt, max(1.5 / max(vz, 1e-3), 0.15));  // never more than 1.5 km of altitude a step
                dt = min(dt, t1 - t + 1e-3);
                float ts = t + dt * jitter;
                vec3 p = uCamPos + d * ts;
                float h = length(p) - R;
                float top;
                float sigma = cloud(p, h, fp, albedo, top);
                if (sigma > 0.05 && sigPrev < 0.05 && dt > 0.4 && !backed) {
                    backed = true;  // into the deck with a long step: back, and in again with short ones
                    sigPrev = sigma;
                    continue;
                }
                if (sigma < 0.01) backed = false;
                sigPrev = sigma;
                vec3 n = p / (R + h);
                if (sigma > 1e-4) {
                    float mu = dot(n, uLight);
                    float day = smoothstep(-0.06, 0.06, mu);
                    vec3 sunT = sunThrough(max(h, 0.0), mu);  // the air's reddening, and the terminator
                    // light march toward the light
                    float od = 0.0, s = 0.0, ls = 0.5 + fp;
                    for (int k = 0; k < 5; k++) {
                        s += ls;
                        vec3 pl = p + uLight * s;
                        od += deckAt(pl, length(pl) - R, top, fp + ls) * ls;
                        ls *= 2.0;
                    }
                    float tl = exp(-od);
                    float ms = 0.35 * exp(-0.25 * od);  // light scattered many times in the deck
                    float amb = (0.10 * day + 0.01) * mix(0.15, 1.0, exp(-max(30.0 - h, 0.0) / 12.0));
                    vec3 S = albedo * (1.8 * (tl * phase + ms) * sunT + amb);
                    float a = 1.0 - exp(-sigma * dt);
                    col += T * Ta * a * S;
                    T *= 1.0 - a;
                } else {
                    dt = min(dt * 2.0, max(3.0 / max(vz, 1e-3), 0.15));  // empty: stride on
                    dt = min(dt, t1 - t + 1e-3);
                }
                airStep(p, h, dt, pr, pm, T, col, Ta);
                t += dt;
            }
            if (T > T_EXIT && hitsFloor && t >= t1) {
                float dayF = smoothstep(-0.06, 0.06, dot(normalize(uCamPos + d * t1), uLight));
                col += T * Ta * vec3(0.30, 0.20, 0.12) * (0.06 * dayF + 0.004);
                T = 0.0;
            }
            // out of the shell, upward (the limb): the clear air beyond
            if (!hitsFloor && T > T_EXIT) air(d, max(t1, t0), atm.y, pr, pm, T, col, Ta);
        }
    }
    col = 1.0 - exp(-col * 1.1);
    oColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}
"""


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


def load_cube(bake: Path, size: int | None):
    from panda3d.core import PNMImage, SamplerState, Texture

    sizes = sorted(int(p.stem[4:].split("_")[0]) for p in bake.glob("cube*_0.png"))
    if not sizes:
        raise SystemExit(f"no cube*_0.png in {bake}: bake with --export 4096")
    n = size if size in sizes else sizes[-1]
    data = np.empty((6, n, n, 4), np.uint8)
    for f in range(6):
        im = PNMImage(str(bake / f"cube{n}_{f}.png"))
        if im.get_num_channels() != 4:
            raise SystemExit(f"{bake} is a bake of colours (RGB): this demo needs tracers (RGBA), e.g. bakes/jupiter_tracers")
        t = Texture()
        t.load(im)
        data[f] = np.frombuffer(t.get_ram_image_as("RGBA"), np.uint8).reshape(n, n, 4)[::-1]
    tex = Texture("dye")
    tex.setup_2d_texture_array(n, n, 6, Texture.T_unsigned_byte, Texture.F_rgba8)
    tex.set_ram_image(np.ascontiguousarray(data[..., [2, 1, 0, 3]]).tobytes())  # Panda keeps BGRA
    tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_anisotropic_degree(8)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex, n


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
    return tex, w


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
        from panda3d.core import CardMaker, ClockObject, LQuaternionf, Shader

        self.args = args
        self.base = base = ShowBase()
        base.setFrameRateMeter(True)
        base.disable_mouse()
        base.set_background_color(0, 0, 0, 1)
        self.clock = ClockObject.get_global_clock()
        bake = Path(args.bake)
        meta = json.loads((bake / "bake.json").read_text())
        t0 = time.perf_counter()
        dye, self.cube_n = load_cube(bake, args.cube)
        vel, vel_w = load_velocity(bake)
        noise = noise_texture()
        print(f"loaded {bake} (cube {self.cube_n}) in {time.perf_counter() - t0:.1f} s")

        cm = CardMaker("screen")
        cm.set_frame(-1, 1, -1, 1)
        self.quad = base.render2d.attach_new_node(cm.generate())
        pal = dict(tracers.load(), **meta.get("palette", {}))  # the bake's own palette if it has one
        self.quad.set_shader(Shader.make(Shader.SL_GLSL, VERT, FRAG.replace("//PALETTE", tracers.glsl(pal))))
        self.quad.set_depth_test(False)
        self.quad.set_depth_write(False)
        self.quad.set_shader_input("uDye", dye)
        self.quad.set_shader_input("uVel", vel)
        self.quad.set_shader_input("uNoise", noise)
        self.quad.set_shader_input("uTexelKm", 2.0 * RADIUS_KM / self.cube_n)
        self.quad.set_shader_input("uOmegaA", meta["omega_a_mps"] / 1000.0)
        self.quad.set_shader_input("uVelW", float(vel_w))
        self.quad.set_shader_input("FLOW_T", FLOW_PERIOD)
        if args.scale != 1.0:
            self._render_scaled(args.scale)

        self.fov = 70.0
        self.speed = SPEED
        self.game_time = 0.0
        self.time_scale = args.time_scale
        self.paused = False
        self.cam = np.zeros(3)  # metres, planet frame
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

    # ── per frame ──────────────────────────────────────────────────────────

    def _update(self, task):
        from panda3d.core import LVecBase2f, LVecBase3f

        dt = min(self.clock.get_dt(), 0.1)
        if not self.paused:
            self.game_time += dt * self.time_scale
        self._fly(dt)
        self._swing_light(dt)
        base, q = self.base, self.orientation
        win_w, win_h = base.win.get_x_size(), base.win.get_y_size()
        tan_x = math.tan(math.radians(self.fov) / 2.0)
        tan_y = tan_x * win_h / win_w
        v3 = lambda a: LVecBase3f(*map(float, a))  # noqa: E731
        s = self.quad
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
            f"altitude {self._alt_km():.2f} km above 1 bar   (cloud tops ~0-50 km, air to 160 km, floor {FLOOR_KM:.0f} km)",
            f"lat {float(lat[0]):.3f}  lon {float(lon[0]):.3f}   heading {heading:.0f}  pitch {pitch:.0f}",
            f"speed x{self.speed / SPEED:g}   clock x{self.time_scale:g}{' (paused)' if self.paused else ''}"
            f"   t {self.game_time:.0f} s",
            f"cube {self.cube_n}   scale {self.args.scale:g}",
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
    ap.add_argument("--scale", type=float, default=0.5, help="render scale of the raymarch")
    ap.add_argument("--lat", type=float, default=-17.0)
    ap.add_argument("--lon", type=float, default=None, help="default: 12 degrees west of the red spot")
    ap.add_argument("--alt", type=float, default=55.0, help="km above the 1 bar level")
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
                       f"textures-power-2 none\n" + ("window-type offscreen\n" if args.offscreen else ""))
    GasGiantDemo(args)
    import builtins

    builtins.base.run()


if __name__ == "__main__":
    main()
