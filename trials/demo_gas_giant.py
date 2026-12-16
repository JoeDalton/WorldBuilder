"""
Minimal gas giant demo: a baked Jupiter-like flow, drawn as volumetric clouds.

    python trials/demo_gas_giant.py [--bake trials/gas_giant_baker/bakes/jupiter] [options]

Throwaway trial, not wired into the codebase. The bake (trials/gas_giant_baker/gpu_sim.py
--export 4096 --out DIR) gives the colour of the cloud tops (6 cube faces) and the wind
(velocity.npy). One full-screen pass raymarches a shell round the planet (kilometres above
the 1 bar level):

    60 km   top of the upper haze
    10-40   the cloud deck's tops: higher where the bake is bright (the zones' ammonia ice),
            eroded by 3D noise into billows
     0      the deck's base; below it, a brown murk thickening toward
   -60      the floor (solid, dark)

The colours and the noise drift with the baked winds (a two-phase flow map). One
directional light, no sun disc, no atmosphere scattering beyond the haze.

Options: ``--size "W H"``, ``--scale S`` (render scale of the raymarch, default 1),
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
import os
import math
import sys
import time
from pathlib import Path

import numpy as np
from panda3d.core import load_prc_file_data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from world_builder.utils.chart import TangentFrame, latlon  # noqa: E402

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

FRAG_SRC = """
#version 330
//DEFINES
in vec2 vNdc;
out vec4 oColor;
uniform sampler2DArray uDye;   // 6 cube faces (the bake's layout), sRGB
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
uniform float FLOW_T;          // game seconds of one flow-map cycle
uniform vec2 uWhite;           // the bake's whiteness range (low, high percentiles)
uniform sampler2DArray uHeight;  // the tops baked from the dye: r = height share (0 brown, 1 white), g = billows
uniform float uHeightTexelKm;
#if !defined(PREPASS) && !defined(NO_PRE)
uniform sampler2D uPre;        // the half-resolution pre-pass: a safe distance to start the trace from (1e9: missed)
#endif

const float R = 69911.0;
const float TOP_LO = 4.0, TOP_HI = 46.0;  // cloud tops, km above 1 bar: brown low, white high
const float DOME_KM = 80.0;               // the domes' smoothing width
const float MARGIN = 7.5;                 // the most the detail relief adds or takes, km
const float SLOPE = 0.8;                  // the steepest the tops get (km per km): the trace's safe step
const float AIR_TOP = 160.0;
const float PI = 3.14159265;
const vec3 BETA_R = vec3(0.17, 0.40, 1.0) * 0.012;  // Rayleigh at 1 bar, per km (H2: blue)
const float H_R = 27.0;
const vec3 BETA_M = vec3(0.0035);                   // the upper haze, per km at 30 km
const float H_M = 9.0;
const vec3 SKY = vec3(0.55, 0.68, 1.0);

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
vec3 windAt(vec3 n) {  // km/s
    float lon = atan(n.y, n.x);
    float lat = asin(clamp(n.z, -1.0, 1.0));
    return textureLod(uVel, vec2(lon / (2.0 * PI) + 0.5 / uVelW, (lat + 0.5 * PI) / PI), 0.0).xyz * uOmegaA;
}
float noiseAt(vec3 q, float period) { return textureLod(uNoise, q / period, 0.0).r; }
float octave(float period, float fp) { return clamp(2.0 - 12.0 * fp / period, 0.0, 1.0); }
float hash(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

float whiteness(vec3 c) {
    float mx = max(c.r, max(c.g, c.b)), mn = min(c.r, min(c.g, c.b));
    float sat = (mx - mn) / max(mx, 1e-3);
    float lum = dot(c, vec3(0.3, 0.55, 0.15));
    return clamp((lum * (1.0 - 0.9 * sat) - uWhite.x) / (uWhite.y - uWhite.x), 0.0, 1.0);
}

// the flow map: two layers half a cycle apart, each displaced by the wind, crossfaded
float gD0, gD1, gW0;
void flowPhases() {
    float p0 = fract(uTime / FLOW_T), p1 = fract(uTime / FLOW_T + 0.5);
    gD0 = (p0 - 0.5) * FLOW_T;
    gD1 = (p1 - 0.5) * FLOW_T;
    gW0 = 1.0 - abs(2.0 * p0 - 1.0);
}

// the tops (km above 1 bar) and the albedo (linear) at the unit direction n, seen at footprint fp (km);
// detail: the noise relief too (else the tops without it: within MARGIN)
float gQ0x; vec3 gQ0, gQ1;  // the last height lookup's two flow-displaced points (for the albedo at the hit)
// the tops (km above 1 bar) at the unit direction n, seen at footprint fp (km): a smooth dome from the
// baked whiteness (blurred over ~DOME_KM), plus noise relief when detail (else within MARGIN of it)
float topAt(vec3 n, float fp, bool detail) {
    vec3 p = n * R;
    vec3 v = windAt(n);
    vec3 q0 = p - v * gD0, q1 = p - v * gD1;
    gQ0 = q0; gQ1 = q1;
    float lodH = max(log2(max(fp, 0.01) / uHeightTexelKm), log2(DOME_KM / uHeightTexelKm));
    vec2 hw = gW0 * textureLod(uHeight, cubeCoord(normalize(q0)), lodH).rg
            + (1.0 - gW0) * textureLod(uHeight, cubeCoord(normalize(q1)), lodH).rg;
    float top = TOP_LO + (TOP_HI - TOP_LO) * hw.r;
#ifdef NO_DETAIL
    detail = false;
#endif
    if (detail) {
        float aM = octave(60.0, fp), aS = octave(14.0, fp);
        float puff = hw.g;  // the whitest tops boil: convective billows
        if (aM > 0.0) top += aM * (mix(noiseAt(q1, 60.0), noiseAt(q0, 60.0), gW0) - 0.5) * (2.0 + 6.0 * puff);
        if (aS > 0.0) top += aS * (mix(noiseAt(q1, 14.0), noiseAt(q0, 14.0), gW0) - 0.5) * (0.4 + 1.5 * puff);
    }
    return top;
}
float topOnly(vec3 n, float fp, bool detail) { return topAt(n, fp, detail); }
// the dye's colour (linear) at the last topAt's points
vec3 albedoAt(float fp) {
    float lod = log2(max(fp, 0.01) / uTexelKm);
    vec3 c = gW0 * textureLod(uDye, cubeCoord(normalize(gQ0)), lod).rgb
           + (1.0 - gW0) * textureLod(uDye, cubeCoord(normalize(gQ1)), lod).rgb;
    return pow(c, vec3(2.2));
}
float deckTop(vec3 n, float fp, bool detail, out vec3 albedo, out float white) {
    float top = topAt(n, fp, detail);
    albedo = albedoAt(fp);
    white = 0.0;
    return top;
}

// stable ray / sphere of altitude ha from the camera: (near, far), far < near when missed
vec2 sphere(vec3 d, float ha) {
    float b = (R + uCamAlt) * dot(uCamUp, d);
    float c = (uCamAlt - ha) * (2.0 * R + uCamAlt + ha);
    float disc = b * b - c;
    if (disc < 0.0) return vec2(1.0, -1.0);
    float s = sqrt(disc);
    return vec2(-b - s, -b + s);
}
float hg(float c, float g) { float g2 = g * g; return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5)); }

float hazeDensity(float h) { return exp(-max(h - 30.0, 0.0) / H_M) * smoothstep(0.0, 20.0, h); }
// transmittance of the air from altitude h toward the light (a Chapman-like slant column), and the terminator
vec3 sunThrough(float h, float mu) {
    vec3 column = BETA_R * H_R * exp(-h / H_R) + BETA_M * H_M * hazeDensity(h);
    return exp(-column / max(mu + 0.12, 0.06)) * smoothstep(-0.12, 0.02, mu);
}

// the air between the camera and t1 along d: (in-scattered light, transmittance)
void air(vec3 d, float t0, float t1, out vec3 inscatter, out vec3 trans) {
    inscatter = vec3(0.0);
    trans = vec3(1.0);
    if (t1 <= t0) return;
    float c = dot(d, uLight);
    float pr = 3.0 / (16.0 * PI) * (1.0 + c * c), pm = hg(c, 0.7);
    const int N = 12;
    float ds = (t1 - t0) / float(N);
    for (int i = 0; i < N; i++) {
        vec3 p = uCamPos + d * (t0 + (float(i) + 0.5) * ds);
        float h = length(p) - R;
        float rr = exp(-h / H_R), rm = hazeDensity(h);
        vec3 ext = BETA_R * rr + BETA_M * rm;
        vec3 tstep = exp(-ext * ds);
        vec3 sun = sunThrough(h, dot(p / (R + h), uLight));
        inscatter += trans * (BETA_R * rr * pr + BETA_M * rm * pm) * sun * (1.0 - tstep) / max(ext, 1e-6);
        trans *= tstep;
    }
}

void main() {
#ifdef TRIVIAL
    oColor = vec4(vNdc, 0.0, 1.0); return;
#endif
    flowPhases();
    vec3 d = normalize(uFwd + vNdc.x * uTan.x * uRight + vNdc.y * uTan.y * uUp);
    vec2 atm = sphere(d, AIR_TOP);
    vec3 col = vec3(0.0);
    if (atm.y <= 0.0) { oColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
    float t = max(atm.x, 0.0);
    float tEnd = atm.y;
    vec3 fogCol = vec3(0.0);
    float fogT = 1.0;

    // inside a cloud mass: fog until out of it (the depths below are not resolved: analytic murk)
#ifndef PREPASS
    {
#else
    if (false) {
#endif
        float h = uCamAlt;
        float top = topOnly(uCamUp, 0.05, true);
        if (h < top) {
            vec3 alb; float w;
            float s = 0.0;
            for (int i = 0; i < 48 && fogT > 0.02; i++) {
                vec3 p = uCamPos + d * s;
                float hp = length(p) - R;
                float tp = deckTop(p / (R + hp), 0.05, true, alb, w);
                if (hp > tp) break;
                float depth = tp - hp;
                float lit = exp(-depth / 6.0) * smoothstep(-0.05, 0.08, dot(uCamUp, uLight));
                vec3 S = alb * (0.9 * lit + 0.05) + vec3(0.02, 0.015, 0.01);
                float sigma = 0.6 + 0.05 * depth;
                float a = 1.0 - exp(-sigma * 0.35);
                fogCol += fogT * a * S;
                fogT *= 1.0 - a;
                s += 0.35;
            }
            if (fogT <= 0.02) { col = fogCol / (1.0 - fogT); t = tEnd; }
            t = max(t, s);
        }
    }

    // the tops: traced as a height field, safe steps (gap / (descent + slope)), detail only near them
    bool hit = false;
    float tPrev = t;
    vec2 low = sphere(d, TOP_LO - MARGIN);
    if (low.x > 0.0 && low.y >= low.x) tEnd = min(tEnd, low.x + 1.0);
#if !defined(PREPASS) && !defined(NO_PRE)
    {   // start where the pre-pass's nearest neighbour was still above the tops, a little before it
        ivec2 c = ivec2(gl_FragCoord.xy) / 2, top = textureSize(uPre, 0) - 1;
        float tm = 1e9;
        for (int k = 0; k < 9; k++)
            tm = min(tm, texelFetch(uPre, clamp(c + ivec2(k % 3 - 1, k / 3 - 1), ivec2(0), top), 0).r);
        if (tm < 1e8 && tm > t) {
            float t0 = t;
            float back = 1.5 / max(-dot(d, normalize(uCamPos + d * tm)), 0.05);
            t = max(t0, tm - back);
            for (int k = 0; k < 3; k++) {  // already under the tops (a peak between the pre-pass's rays): back off
                vec3 p = uCamPos + d * t;
                float h = length(p) - R;
                if (h > topOnly(p / (R + h), max(t, 0.05) * uPixel, true)) break;
                back *= 4.0;
                t = max(t0, tm - back);
            }
            tPrev = t;
        }
#ifdef DEBUG_PRE
        oColor = vec4(vec3(tm < 1e8 ? tm / 2000.0 : 0.0), 1.0); return;
#endif
    }
#endif
    bool jumped = false;
    int iters = 0;
    for (int i = 0; i < 160 && t < tEnd; i++) {
        iters = i;
        vec3 p = uCamPos + d * t;
        float h = length(p) - R;
        if (!jumped && h > TOP_HI + MARGIN) {  // once: float rounding may leave the ray a hair above  // above everything: on to the highest tops' sphere
            vec2 s = sphere(d, TOP_HI + MARGIN);
            if (s.y < s.x || s.y < t) break;
            jumped = true;
            if (s.x > t) { tPrev = t; t = s.x; continue; }
        }
        vec3 n = p / (R + h);
        float fp = max(t, 0.05) * uPixel;
        float gap = h - topOnly(n, fp, false);
        if (gap < MARGIN) gap = h - topOnly(n, fp, true);
        if (gap < 0.0) { hit = true; break; }
        tPrev = t;
        if (t >= tEnd - 0.02) break;
        // never past the clip sphere: just above it every top is above the ray, so the last test there hits
        // over-relaxed (the bisection below repairs an overshoot): a grazing ray closes its gap in a few steps
        t = min(t + max(1.6 * max(gap, 0.0) / (max(-dot(d, n), 0.0) + SLOPE), max(0.05, 1.5 * fp)), tEnd - 0.01);
    }

#ifdef DEBUG_ITERS
    oColor = vec4(float(iters) / 40.0, float(iters) / 160.0, hit ? 0.0 : 1.0, 1.0); return;
#endif
#ifdef PREPASS
    oColor = vec4(hit ? tPrev : 1e9);  // the last point found above the tops
    return;
#endif
    vec3 albedo = vec3(0.0);
    float tHit = tEnd;
    vec3 surf = vec3(0.0);
    if (hit) {
        float a = tPrev, b = t;  // bisect the crossing
        for (int k = 0; k < 8; k++) {
            float m = 0.5 * (a + b);
            vec3 p = uCamPos + d * m;
            float h = length(p) - R;
            if (h < topOnly(p / (R + h), max(m, 0.05) * uPixel, true)) b = m; else a = m;
        }
        tHit = b;
        vec3 p = uCamPos + d * tHit;
        float h = length(p) - R;
        vec3 n = p / (R + h);
        float fp = max(tHit, 0.05) * uPixel;
        float white;
        float top = deckTop(n, fp, true, albedo, white);
        // the normal from the tops' slope
        vec3 east = normalize(cross(vec3(0.0, 0.0, 1.0), n) + vec3(1e-6, 0.0, 0.0));
        vec3 north = cross(n, east);
        float e = max(2.0 * fp, 0.25);
#ifndef NO_NORMAL
        float tE = topOnly(normalize(n + east * (e / R)), fp, true);
        float tN = topOnly(normalize(n + north * (e / R)), fp, true);
#else
        float tE = top, tN = top;
#endif
        vec3 N = normalize(n - east * ((tE - top) / e) - north * ((tN - top) / e));
        // soft shadow: a march toward the light over the tops
        float mu = dot(n, uLight);
        float sh = 1.0;
#ifndef NO_SHADOW
        if (mu > -0.1 && fp < 40.0) {
            float s = max(e, 4.0 * fp);
            for (int k = 0; k < 8 && sh > 0.02; k++) {
                vec3 q = p + uLight * s;
                float hq = length(q) - R;
                if (hq > TOP_HI + MARGIN) break;
                float tq = topOnly(q / (R + hq), max(fp, 0.05 * s), s < 12.0);  // the hit's own relief near it: no self-shadow
                sh = min(sh, smoothstep(-0.6, 1.0, (hq - tq) / (0.12 * s + 2.0 * fp)));  // penumbra no sharper than the pixel
                s *= 2.0;
            }
        }
#endif
        // ambient occlusion: lower than the neighbourhood's tops = darker
        float lodB = log2(max(fp, 60.0) / uTexelKm) + 1.0;
        float topB = TOP_LO + (TOP_HI - TOP_LO) * textureLod(uHeight, cubeCoord(n), lodB - log2(uHeightTexelKm / uTexelKm)).r;
        float ao = clamp(1.0 - (topB - top) / 22.0, 0.35, 1.0);
        vec3 sun = sunThrough(top, mu);
        sh = mix(sh, 1.0, smoothstep(15.0, 40.0, fp));  // wider than the domes: no shadows to resolve
        float diff = max(dot(N, uLight) + 0.35, 0.0) / 1.35;  // wrapped: light diffuses into the cloud
        float day = smoothstep(-0.12, 0.05, mu);
        vec3 amb = SKY * (0.22 * day + 0.006) * (0.6 + 0.4 * dot(N, n)) * ao;
        float rim = 0.35 * hg(dot(d, uLight), 0.75) * 4.0 * PI * pow(1.0 - abs(dot(N, d)), 3.0);
        surf = albedo * (sun * (diff + rim) * sh + amb);
    }
    vec3 ins, tr;
#ifndef NO_AIR
    air(d, max(atm.x, 0.0), tHit, ins, tr);
#else
    ins = vec3(0.0); tr = vec3(1.0);
#endif
    col = mix(col, (surf * tr + ins * 1.6), fogT);
    if (fogT < 1.0) col = fogCol + fogT * col;
    col = 1.0 - exp(-col * 1.2);
    oColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}
"""
# debug switches, e.g. GIANT_DEFINES="NO_SHADOW NO_AIR"
_DEFINES = os.environ.get("GIANT_DEFINES", "").split()
FRAG = FRAG_SRC.replace("//DEFINES", "\n".join(f"#define {d}" for d in os.environ.get("GIANT_DEFINES", "").split()) + "\n//DEFINES")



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
    data = np.empty((6, n, n, 3), np.uint8)
    for f in range(6):
        im = PNMImage(str(bake / f"cube{n}_{f}.png"))
        t = Texture()
        t.load(im)
        data[f] = np.frombuffer(t.get_ram_image_as("RGB"), np.uint8).reshape(n, n, 3)[::-1]
    tex = Texture("dye")
    tex.setup_2d_texture_array(n, n, 6, Texture.T_unsigned_byte, Texture.F_rgb8)
    tex.set_ram_image(np.ascontiguousarray(data[..., ::-1]).tobytes())  # Panda keeps BGR
    tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_anisotropic_degree(8)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex, n


def whiteness_range(tex):
    """The bake's whiteness (bright and unsaturated: the shader's) at its 3rd and 99.5th percentiles."""
    from panda3d.core import LVecBase2f

    n = tex.get_x_size()
    c = np.frombuffer(tex.get_ram_image(), np.uint8).reshape(6, n, n, 3)[:, ::8, ::8, ::-1] / 255.0
    mx, mn = c.max(-1), c.min(-1)
    w = (c @ np.array([0.3, 0.55, 0.15])) * (1.0 - 0.9 * (mx - mn) / np.maximum(mx, 1e-3))
    lo, hi = np.percentile(w, [3.0, 99.5])
    return LVecBase2f(float(lo), float(hi))


def height_texture(dye, white, n_out: int = 2048):
    """The tops baked from the dye, at n_out per face: r = smoothstep of the whiteness (0 brown low, 1 white
    high), g = billows (the whitest). Small and single-purpose, so the trace's many lookups stay in cache."""
    from panda3d.core import SamplerState, Texture

    n = dye.get_x_size()
    k = max(1, n // n_out)
    m = n // k
    rgb = np.frombuffer(dye.get_ram_image(), np.uint8).reshape(6, n, n, 3)
    out = np.empty((6, m, m, 2), np.uint8)
    for f in range(6):
        c = rgb[f, ..., ::-1].astype(np.float32) / 255.0
        mx, mn = c.max(-1), c.min(-1)
        w = (c @ np.array([0.3, 0.55, 0.15], np.float32)) * (1.0 - 0.9 * (mx - mn) / np.maximum(mx, 1e-3))
        w = np.clip((w - white[0]) / (white[1] - white[0]), 0.0, 1.0)
        w = w.reshape(m, k, m, k).mean((1, 3))
        out[f, ..., 0] = np.round(255.0 * w * w * (3.0 - 2.0 * w))
        b = np.clip((w - 0.75) / 0.25, 0.0, 1.0)
        out[f, ..., 1] = np.round(255.0 * b * b * (3.0 - 2.0 * b))
    tex = Texture("height")
    tex.setup_2d_texture_array(m, m, 6, Texture.T_unsigned_byte, Texture.F_rg)
    tex.set_ram_image(np.ascontiguousarray(out[..., ::-1]).tobytes())  # Panda keeps BG(R)
    tex.set_minfilter(SamplerState.FT_linear_mipmap_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    return tex, m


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
        frag = FRAG if args.prepass else FRAG.replace("//DEFINES", "#define NO_PRE", 1)
        self.quad.set_shader(Shader.make(Shader.SL_GLSL, VERT, frag))
        self.quads = [self.quad]
        if args.scale != 1.0:
            self._render_scaled(args.scale)
        if args.prepass:
            self._add_prepass()
        white = whiteness_range(dye)
        t0 = time.perf_counter()
        height, height_n = height_texture(dye, white)
        print(f"baked the tops ({height_n}) in {time.perf_counter() - t0:.1f} s")
        for quad in self.quads:
            quad.set_depth_test(False)
            quad.set_depth_write(False)
            quad.set_shader_input("uDye", dye)
            quad.set_shader_input("uVel", vel)
            quad.set_shader_input("uNoise", noise)
            quad.set_shader_input("uTexelKm", 2.0 * RADIUS_KM / self.cube_n)
            quad.set_shader_input("uOmegaA", meta["omega_a_mps"] / 1000.0)
            quad.set_shader_input("uVelW", float(vel_w))
            quad.set_shader_input("FLOW_T", FLOW_PERIOD)
            quad.set_shader_input("uWhite", white)
            quad.set_shader_input("uHeight", height)
            quad.set_shader_input("uHeightTexelKm", 2.0 * RADIUS_KM / height_n)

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

    def _add_prepass(self) -> None:
        """Trace the tops at half resolution first: the full pass starts each ray where its neighbours hit."""
        from panda3d.core import CardMaker, FrameBufferProperties, NodePath, SamplerState, Shader, Texture

        base = self.base
        scale = self.args.scale
        w = max(1, int(base.win.get_x_size() * scale) // 2)
        h = max(1, int(base.win.get_y_size() * scale) // 2)
        tex = Texture("prepass")
        fbp = FrameBufferProperties()
        fbp.set_float_color(True)
        fbp.set_rgba_bits(32, 32, 32, 32)
        buf = base.win.make_texture_buffer("giant_pre", w, h, tex, False, fbp)
        buf.set_sort(-20)
        tex.set_minfilter(SamplerState.FT_nearest)
        tex.set_magfilter(SamplerState.FT_nearest)
        scene = NodePath("giant_pre_scene")
        cm = CardMaker("pre")
        cm.set_frame(-1, 1, -1, 1)
        pre = scene.attach_new_node(cm.generate())
        pre.set_shader(Shader.make(Shader.SL_GLSL, VERT, FRAG_SRC.replace("//DEFINES", "#define PREPASS", 1)))
        cam = base.make_camera2d(buf)
        cam.reparent_to(scene)
        self.quad.set_shader_input("uPre", tex)
        self.quads.append(pre)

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

        if self.args.finish:  # wait for the last frame's GPU work: honest GPU timings offscreen
            if not hasattr(self, "_gl_finish"):
                import ctypes

                self._gl_finish = ctypes.CDLL("libGL.so.1").glFinish
            self._gl_finish()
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
        for s in self.quads:  # the pre-pass takes the full pass's footprints: it traces the same tops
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
            f"altitude {self._alt_km():.2f} km above 1 bar   (cloud tops 4-46 km: white high, brown low)",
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
    ap.add_argument("--bake", default=str(HERE / "gas_giant_baker" / "bakes" / "jupiter"))
    ap.add_argument("--cube", type=int, default=None, help="cube size to load (default: the largest)")
    ap.add_argument("--size", default="1600 900")
    ap.add_argument("--scale", type=float, default=1.0, help="render scale of the raymarch")
    ap.add_argument("--finish", action="store_true", help="glFinish every frame (GPU timings, with --offscreen)")
    ap.add_argument("--prepass", action="store_true", help="a half-res pre-pass finds where to start each ray")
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
